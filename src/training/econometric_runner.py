"""Stage 1 causal econometric & tabular baselines runner (QR-Ridge, GJR-GARCH, GARCH-X, CAViaR-AS, LightGBM-QR)."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from src.data.selective_norm import (
    RobustExoScaler,
    compute_causal_prefix_vol_panel,
    precompute_frozen_gjr_anchor_panel,
    selective_revin_stage1,
)
from src.data.stage1_cache import (
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.evaluation.asymmetric_cqr_aci import calibrate_panel_asymmetric_cqr_aci
from src.evaluation.stage1_scoring import evaluate_stage1_scores
from src.features.orthogonal_basis import (
    EXO_IDX_VIX_LOG_LEVEL,
    EXO_MACRO_COLUMNS,
    EXO_TECH_COLUMNS,
)
from src.models.baselines_econometric import (
    AsymHARSkewTBaseline,
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    GJRGARCHTelemetry,
    GJRGARCHXSkewTBaseline,
    QRRidgeBaseline,
    _check_gjr_skewt_params,
    _clean_returns_1d,
    _empirical_sqrt_h_fallback,
    build_asym_har_v2_features,
)
from src.models.baselines_tabular import (
    LightGBMQRBaseline,
    build_causal_volmacro_features,
    extract_causal_daily_text_and_news_panel,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles
from src.utils.run_summary import (
    classify_exception_status,
    sanitize_flat_metrics,
    write_run_summary,
)

log = logging.getLogger(__name__)

ECONOMETRIC_MODELS: tuple[str, ...] = (
    "qr_ridge", "gjr_garch", "garch_x", "asym_har_skew_t", "caviar_as", "lgbm_qr_volmacro", "lgbm_qr_multimodal",
)
EconometricModelName = Literal[
    "qr_ridge", "gjr_garch", "garch_x", "asym_har_skew_t", "caviar_as", "lgbm_qr_volmacro", "lgbm_qr_multimodal",
]
ECONOMETRIC_FIT_MODES: frozenset[str] = frozenset({"rolling", "frozen"})
EconometricFitMode = Literal["rolling", "frozen"]


def _validate_model_name(model_name: str) -> EconometricModelName:
    clean = str(model_name).strip().lower()
    if clean not in ECONOMETRIC_MODELS:
        raise ValueError(f"Unsupported econometric model {model_name!r}; expected {sorted(ECONOMETRIC_MODELS)}")
    return cast(EconometricModelName, clean)


def _validate_fit_mode(fit_mode: str) -> EconometricFitMode:
    clean = str(fit_mode).strip().lower()
    if clean not in ECONOMETRIC_FIT_MODES:
        raise ValueError(f"Unsupported fit_mode {fit_mode!r}; expected {sorted(ECONOMETRIC_FIT_MODES)}")
    return cast(EconometricFitMode, clean)


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a string")
    clean = run_id.strip()
    if not clean or "/" in clean or "\\" in clean or clean in {".", ".."}:
        raise ValueError(f"Invalid run_id {run_id!r}; expected a single non-empty directory name")
    return clean


def _cap_indices(indices: np.ndarray, limit: int | None, *, name: str) -> np.ndarray:
    arr = np.asarray(indices, dtype=np.int64)
    if limit is None:
        return arr
    if int(limit) < 1:
        raise ValueError(f"{name} must be >= 1 when set, got {limit}")
    return arr[: int(limit)]


def _exo_feature_names(n_exo: int) -> list[str]:
    canonical = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    return canonical if n_exo == len(canonical) else [f"exo_{idx}" for idx in range(n_exo)]


def _is_nan_exc(exc: BaseException) -> bool:
    if isinstance(exc, FloatingPointError):
        return True
    msg = str(exc).lower()
    return ("non-finite" in msg or "nonfinite" in msg) or bool(set(re.findall(r"[a-z0-9_]+", msg)) & {"nan", "inf"})


def _build_garch_x_exo_var(endo_panel: np.ndarray, exo_panel: np.ndarray) -> np.ndarray:
    endo_f = np.nan_to_num(np.asarray(endo_panel, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    exo_f = np.nan_to_num(np.asarray(exo_panel, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    pk = endo_f[:, :, 1] if endo_f.shape[2] >= 2 else np.abs(endo_f[:, :, 0])
    gk = endo_f[:, :, 2] if endo_f.shape[2] >= 3 else pk
    range_var = np.maximum(0.5 * (pk * pk + gk * gk), 0.0)
    v_idx = EXO_IDX_VIX_LOG_LEVEL if exo_f.shape[2] > EXO_IDX_VIX_LOG_LEVEL else max(exo_f.shape[2] - 1, 0)
    vix_var = ((np.exp(np.clip(exo_f[:, :, v_idx], -10.0, 6.0)) / (100.0 * np.sqrt(252.0))) ** 2) if exo_f.shape[2] >= 1 else np.zeros_like(range_var)
    return np.stack([range_var, vix_var], axis=-1)


def _validate_panel_and_indices(
    endo_panel: np.ndarray, exo_panel: np.ndarray, close_panel: np.ndarray, is_tradable_panel: np.ndarray,
    eval_indices: np.ndarray, lookback: int, horizon: int, min_history: int, max_history: int | None, refit_every: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if int(lookback) < 1 or int(horizon) < 1 or int(min_history) < 1 or int(refit_every) < 1:
        raise ValueError("lookback, horizon, min_history, and refit_every must be >= 1")
    if max_history is not None and int(max_history) < 1:
        raise ValueError(f"max_history must be >= 1 when set, got {max_history}")
    endo, exo = np.asarray(endo_panel, dtype=np.float32), np.asarray(exo_panel, dtype=np.float32)
    close, trad = np.asarray(close_panel, dtype=np.float64), np.asarray(is_tradable_panel, dtype=bool)
    if endo.ndim != 3 or endo.shape[2] < 1:
        raise ValueError(f"endo_panel must have shape [T, N, d_endo>=1], got {endo.shape}")
    n_dates, n_tickers, _ = endo.shape
    if exo.ndim != 3 or exo.shape[:2] != (n_dates, n_tickers) or close.shape != (n_dates, n_tickers) or trad.shape != (n_dates, n_tickers):
        raise ValueError("Panel leading dimensions [T, N] mismatch across endo/exo/close/tradable")
    if n_dates < int(lookback) + int(horizon):
        raise ValueError(f"Panel length {n_dates} < lookback + horizon ({int(lookback) + int(horizon)})")
    eval_idx = np.asarray(eval_indices, dtype=np.int64)
    if eval_idx.ndim != 1 or eval_idx.size == 0 or int(eval_idx.min()) < int(lookback) or int(eval_idx.max()) > n_dates - int(horizon):
        raise ValueError(f"eval_indices empty or out of valid range [{int(lookback)}, {n_dates - int(horizon)}]")
    return endo, exo, close, trad, eval_idx


def _extract_targets_and_masks(close_panel: np.ndarray, is_tradable_panel: np.ndarray, indices: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract cumulative log-return targets ``[T, N, H]``, causal ``valid_mask`` ``[T, N]``, and 2D-per-bar ``target_valid_mask`` ``[T, N, H]``."""
    t_len, n_tickers = int(indices.shape[0]), int(close_panel.shape[1])
    targets = np.zeros((t_len, n_tickers, horizon), dtype=np.float64)
    valid_mask = np.zeros((t_len, n_tickers), dtype=bool)
    target_valid_mask = np.zeros((t_len, n_tickers, horizon), dtype=bool)
    for i, raw_end in enumerate(indices):
        end_idx = int(raw_end)
        valid_mask[i] = is_tradable_panel[end_idx - 1]
        for k in range(n_tickers):
            p0 = float(close_panel[end_idx - 1, k])
            if not (np.isfinite(p0) and p0 > 0.0):
                valid_mask[i, k] = False
            elif valid_mask[i, k]:
                p_fut = close_panel[end_idx : end_idx + horizon, k]
                fut_ok = np.isfinite(p_fut) & (p_fut > 0.0)
                target_valid_mask[i, k] = fut_ok
                if bool(fut_ok.any()):
                    safe_p_fut = np.where(fut_ok, p_fut, p0)
                    targets[i, k] = np.where(fut_ok, np.log(safe_p_fut / p0), 0.0)
    return targets, valid_mask, target_valid_mask


def _build_revin_window_features(endo_panel: np.ndarray, exo_scaled: np.ndarray, indices: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    t_len, n_tickers = int(indices.shape[0]), int(endo_panel.shape[1])
    features = np.empty((t_len, n_tickers, lookback, int(endo_panel.shape[2]) + int(exo_scaled.shape[2])), dtype=np.float64)
    sigmas = np.empty((t_len, n_tickers), dtype=np.float64)
    for i, raw_end in enumerate(indices):
        end_idx = int(raw_end)
        for k in range(n_tickers):
            re = np.nan_to_num(endo_panel[end_idx - lookback : end_idx, k, :], nan=0.0, posinf=0.0, neginf=0.0)
            rx = np.nan_to_num(exo_scaled[end_idx - lookback : end_idx, k, :], nan=0.0, posinf=0.0, neginf=0.0)
            en, ep, _, sig = selective_revin_stage1(re, rx, endo_ret_idx=0, std_floor=1e-6)
            features[i, k] = np.concatenate((en, ep), axis=-1)
            sigmas[i, k] = max(float(sig), 1e-6)
    return features, sigmas


def _validate_train_indices(train_indices: np.ndarray, lookback: int, n_dates: int, horizon: int, max_train_windows: int | None) -> np.ndarray:
    tr = _cap_indices(train_indices, max_train_windows, name="max_train_windows")
    if tr.ndim != 1 or tr.size == 0 or int(tr.min()) < int(lookback) or int(tr.max()) > int(n_dates) - int(horizon):
        raise ValueError("train_indices empty or out of valid [lookback, n_dates - horizon] range")
    return tr


def _compute_cross_sectional_sigma(endo_panel: np.ndarray, valid_mask: np.ndarray, eval_indices: np.ndarray, lookback: int, *, std_floor: float = 1e-6) -> np.ndarray:
    sigma_out = np.zeros(int(eval_indices.shape[0]), dtype=np.float32)
    for i, raw_end in enumerate(eval_indices):
        end_idx = int(raw_end)
        vals = [max(float(np.std(np.nan_to_num(np.asarray(endo_panel[end_idx - int(lookback) : end_idx, k, 0], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), ddof=0)), std_floor) for k in range(int(endo_panel.shape[1])) if valid_mask[i, k]]
        if vals:
            sigma_out[i] = np.float32(sum(vals) / len(vals))
    return sigma_out


@dataclass(frozen=True)
class _FrozenGJRGARCHTickerState:
    params: Any | None
    z_q: np.ndarray | None
    fallback: np.ndarray
    std_tr: float = 0.0


@dataclass(frozen=True)
class _FrozenCAViaRASTickerState:
    horizon_params: tuple[tuple[tuple[float, float, float, float, float], ...] | None, ...] | None
    fallback: np.ndarray


def _fit_frozen_gjr_garch(endo_panel: np.ndarray, is_tradable_panel: np.ndarray, train_end: int, horizon: int, quantiles: tuple[float, ...], min_history: int, telemetry: GJRGARCHTelemetry) -> list[_FrozenGJRGARCHTickerState]:
    from arch import arch_model  # type: ignore[import-untyped]

    returns_panel, taus_arr = np.asarray(endo_panel[:, :, 0], dtype=np.float64), np.asarray(quantiles, dtype=np.float64)
    states: list[_FrozenGJRGARCHTickerState] = []
    for k in range(int(endo_panel.shape[1])):
        telemetry.total_fits += 1
        r_tr = _clean_returns_1d(returns_panel[:train_end, k][is_tradable_panel[:train_end, k]])
        fb = _empirical_sqrt_h_fallback(r_tr, horizon, taus_arr)
        std_r = float(np.std(r_tr)) if r_tr.size >= min_history else 0.0
        if r_tr.size < min_history or np.allclose(r_tr, r_tr[0]) or not np.isfinite(std_r) or std_r < 1e-8:
            telemetry.fallback_sqrt_h_count += 1
            states.append(_FrozenGJRGARCHTickerState(None, None, fb, max(std_r, 0.0)))
            continue
        try:
            am = arch_model(r_tr * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)
            if int(getattr(res, "convergence_flag", 0)) != 0:
                telemetry.convergence_failures += 1
            omega = float(res.params["omega"]) / 10000.0
            alpha, gamma, beta = float(res.params["alpha[1]"]), float(res.params["gamma[1]"]), float(res.params["beta[1]"])
            eta, lam = float(res.params["eta"]), float(res.params["lambda"])
            params_ok, pers_bad = _check_gjr_skewt_params(omega, alpha, gamma, beta, eta, lam)
            if pers_bad:
                telemetry.stationarity_clips += 1
            assert am.distribution is not None
            z_q = np.asarray(am.distribution.ppf(list(quantiles), [eta, lam]), dtype=np.float64) if params_ok else np.full(len(quantiles), np.nan, dtype=np.float64)
            ok = (
                params_ok
                and bool(np.isfinite(z_q).all())
                and float(np.max(np.abs(z_q))) <= 50.0
                and bool(np.isfinite(np.asarray(res.params, dtype=np.float64)).all())
            )
            if not ok:
                telemetry.fallback_sqrt_h_count += 1
            states.append(_FrozenGJRGARCHTickerState(res.params if ok else None, np.sort(z_q) if ok else None, fb, std_r))
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, KeyError, IndexError):
            telemetry.convergence_failures += 1
            telemetry.fallback_sqrt_h_count += 1
            states.append(_FrozenGJRGARCHTickerState(None, None, fb, max(std_r, 0.0)))
    return states


def _predict_frozen_gjr_garch_with_fitted(states: Sequence[_FrozenGJRGARCHTickerState], *, endo_panel: np.ndarray, close_panel: np.ndarray, is_tradable_panel: np.ndarray, eval_indices: np.ndarray, horizon: int, n_quantiles: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from arch import arch_model  # type: ignore[import-untyped]

    t_eval, n_tickers = int(eval_indices.shape[0]), int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    preds = np.empty((t_eval, n_tickers, horizon, n_quantiles), dtype=np.float64)
    targets, valid_mask, _ = _extract_targets_and_masks(close_panel, is_tradable_panel, eval_indices, horizon)
    sqrt_h = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))
    order = np.argsort(eval_indices, kind="stable")
    for k in range(n_tickers):
        st = states[k]
        if st.params is None or st.z_q is None:
            preds[:, k, :, :] = st.fallback[None, :, :]
            continue
        valid_ret = is_tradable_panel[:, k] & np.isfinite(returns_panel[:, k])
        last_len, last_q = -1, None
        for pos in order:
            r_pre = returns_panel[: int(eval_indices[pos]), k][valid_ret[: int(eval_indices[pos])]]
            if r_pre.size == 0:
                preds[pos, k] = st.fallback
                continue
            if int(r_pre.size) == last_len and last_q is not None:
                preds[pos, k] = last_q
                continue
            try:
                am_p = arch_model(r_pre * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fc = am_p.fix(st.params).forecast(horizon=horizon, reindex=False)
                std_ref = max(st.std_tr, float(np.std(r_pre)) if r_pre.size > 1 else st.std_tr, 1e-4)
                var_cap = (10.0 * std_ref) ** 2
                mean_p = fc.mean.values[-1].astype(np.float64) / 100.0
                var_p = fc.variance.values[-1].astype(np.float64) / 1e4
                if not (np.isfinite(mean_p).all() and np.isfinite(var_p).all()):
                    q_hat = st.fallback
                else:
                    mu_c = np.cumsum(mean_p)
                    sig_c = np.sqrt(np.cumsum(np.clip(var_p, 1e-12, var_cap)))
                    sig_cap = 10.0 * sqrt_h * std_ref
                    cand = mu_c[:, None] + sig_c[:, None] * st.z_q[None, :]
                    q_hat = (
                        np.sort(cand, axis=-1)
                        if (np.isfinite(cand).all() and (sig_c > 0.0).all() and (sig_c <= sig_cap).all())
                        else st.fallback
                    )
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                q_hat = st.fallback
            last_len, last_q, preds[pos, k] = int(r_pre.size), q_hat, q_hat
    return preds, targets, valid_mask


def _fit_frozen_garch_x(endo_panel: np.ndarray, exo_var: np.ndarray, is_tradable_panel: np.ndarray, train_end: int, horizon: int, quantiles: tuple[float, ...], min_history: int, telemetry: GJRGARCHTelemetry) -> list[GJRGARCHXSkewTBaseline]:
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    models: list[GJRGARCHXSkewTBaseline] = []
    for k in range(int(endo_panel.shape[1])):
        mk = is_tradable_panel[:train_end, k]
        m = GJRGARCHXSkewTBaseline(horizon=horizon, quantiles=quantiles, min_history=min_history).fit(returns_panel[:train_end, k][mk], exo_var[:train_end, k][mk])
        telemetry.merge(m.telemetry)
        models.append(m)
    return models


def _predict_frozen_garch_x_with_fitted(models: Sequence[GJRGARCHXSkewTBaseline], *, endo_panel: np.ndarray, exo_var: np.ndarray, close_panel: np.ndarray, is_tradable_panel: np.ndarray, eval_indices: np.ndarray, horizon: int, n_quantiles: int, telemetry: GJRGARCHTelemetry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_eval, n_tickers = int(eval_indices.shape[0]), int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    preds = np.empty((t_eval, n_tickers, horizon, n_quantiles), dtype=np.float64)
    targets, valid_mask, _ = _extract_targets_and_masks(close_panel, is_tradable_panel, eval_indices, horizon)
    order = np.argsort(eval_indices, kind="stable")
    for k in range(n_tickers):
        mod, last_len, last_q, fb_before = models[k], -1, None, models[k].telemetry.fallback_sqrt_h_count
        for pos in order:
            end_idx = int(eval_indices[pos])
            mk = is_tradable_panel[:end_idx, k]
            r_pre, x_pre = returns_panel[:end_idx, k][mk], exo_var[:end_idx, k][mk]
            if int(r_pre.size) != last_len or last_q is None:
                last_len, last_q = int(r_pre.size), mod.predict(r_pre, x_pre)
            preds[pos, k] = last_q
        telemetry.fallback_sqrt_h_count += models[k].telemetry.fallback_sqrt_h_count - fb_before
    return preds, targets, valid_mask


def _fit_frozen_caviar_as(
    endo_panel: np.ndarray, is_tradable_panel: np.ndarray, train_end: int, horizon: int, quantiles: tuple[float, ...],
    *, n_jobs: int | None = None,
) -> list[_FrozenCAViaRASTickerState]:
    returns_panel = np.asarray(endo_panel[:train_end, :, 0], dtype=np.float64)
    trad_slice = np.asarray(is_tradable_panel[:train_end], dtype=bool)
    model = CAViaRASBaseline(horizon=horizon, quantiles=quantiles, n_jobs=n_jobs).fit(returns_panel, is_tradable=trad_slice)
    assert model._fitted_states_ is not None
    return [_FrozenCAViaRASTickerState(hp, fb) for hp, fb in model._fitted_states_]


def _predict_frozen_caviar_with_fitted(states: Sequence[_FrozenCAViaRASTickerState], endo_panel: np.ndarray, close_panel: np.ndarray, is_tradable_panel: np.ndarray, eval_indices: np.ndarray, horizon: int, n_quantiles: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_eval, n_tickers = int(eval_indices.shape[0]), int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    preds = np.empty((t_eval, n_tickers, horizon, n_quantiles), dtype=np.float64)
    targets, valid_mask, _ = _extract_targets_and_masks(close_panel, is_tradable_panel, eval_indices, horizon)
    max_eval = int(eval_indices.max())
    for k in range(n_tickers):
        st = states[k]
        if st.horizon_params is None:
            preds[:, k, :, :] = st.fallback[None, :, :]
            continue
        valid_ret = is_tradable_panel[:max_eval, k] & np.isfinite(returns_panel[:max_eval, k])
        cum_cnt, r_all = np.cumsum(valid_ret, dtype=np.int64), returns_panel[:max_eval, k][valid_ret]
        rp, rn = np.maximum(r_all, 0.0), np.maximum(-r_all, 0.0)
        h_q_seqs: list[list[np.ndarray] | None] = []
        for h_idx in range(horizon):
            qp = st.horizon_params[h_idx]
            if qp is None:
                h_q_seqs.append(None)
            else:
                h_q_seqs.append([CAViaRASBaseline._caviar_as_recursion(b0, b1, b2, b3, qi, rp, rn) for b0, b1, b2, b3, qi in qp])
        for i, raw_end in enumerate(eval_indices):
            m = int(cum_cnt[int(raw_end) - 1]) if int(raw_end) > 0 else 0
            if m == 0:
                preds[i, k] = st.fallback
                continue
            q_mat = np.empty((horizon, n_quantiles), dtype=np.float64)
            for h_idx in range(horizon):
                qp = st.horizon_params[h_idx]
                q_seqs = h_q_seqs[h_idx]
                if qp is None or q_seqs is None:
                    q_mat[h_idx] = st.fallback[h_idx]
                    continue
                qh = np.array([float(q_seqs[qi][m - 1]) if np.isfinite(q_seqs[qi][m - 1]) else q_i for qi, (*_, q_i) in enumerate(qp)], dtype=np.float64)
                q_mat[h_idx] = np.sort(qh) if np.isfinite(qh).all() else st.fallback[h_idx]
            preds[i, k] = np.sort(q_mat, axis=-1) if np.isfinite(q_mat).all() else st.fallback
    return preds, targets, valid_mask


def _predict_rolling_series_multi(
    model_name: Literal["gjr_garch", "garch_x", "caviar_as"], endo_panel: np.ndarray, exo_var: np.ndarray | None,
    close_panel: np.ndarray, is_tradable_panel: np.ndarray, eval_splits: Sequence[np.ndarray], horizon: int,
    quantiles: tuple[float, ...], min_history: int, max_history: int | None, refit_every: int, telemetry: GJRGARCHTelemetry,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n_tickers, n_q = int(endo_panel.shape[1]), len(quantiles)
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    split_lens = [int(ev.shape[0]) for ev in eval_splits]
    all_idx = np.concatenate([np.asarray(ev, dtype=np.int64) for ev in eval_splits]) if eval_splits else np.empty(0, dtype=np.int64)
    preds_all = np.empty((int(all_idx.shape[0]), n_tickers, horizon, n_q), dtype=np.float64)
    cached_q: list[np.ndarray | None] = [None] * n_tickers
    cached_gx: list[GJRGARCHXSkewTBaseline | None] = [None] * n_tickers
    cap = int(max_history) if max_history is not None else None
    gjr_b = GJRGARCHSkewTBaseline(horizon=horizon, quantiles=quantiles, min_history=min_history) if model_name == "gjr_garch" else None
    cav_b = CAViaRASBaseline(horizon=horizon, quantiles=quantiles) if model_name == "caviar_as" else None
    for step, pos in enumerate(np.argsort(all_idx, kind="stable")):
        end_idx = int(all_idx[pos])
        need_refit = (step % refit_every == 0)
        for k in range(n_tickers):
            if model_name == "garch_x":
                assert exo_var is not None
                mk = is_tradable_panel[:end_idx, k]
                hr = returns_panel[:end_idx, k][mk]
                hx = exo_var[:end_idx, k][mk]
                hr_c = hr[-cap:] if cap is not None else hr
                hx_c = hx[-cap:] if cap is not None else hx
                mod_k = cached_gx[k]
                if need_refit or mod_k is None:
                    mod_k = GJRGARCHXSkewTBaseline(horizon=horizon, quantiles=quantiles, min_history=min_history)
                    mod_k.fit(hr_c, hx_c)
                    cached_gx[k] = mod_k
                    preds_all[pos, k] = mod_k.predict(hr_c, hx_c)
                else:
                    preds_all[pos, k] = mod_k.predict(hr_c, hx_c)
            else:
                if need_refit or cached_q[k] is None:
                    mk = is_tradable_panel[:end_idx, k]
                    hr = returns_panel[:end_idx, k][mk]
                    hr_c = hr[-cap:] if cap is not None else hr
                    if gjr_b is not None:
                        cached_q[k] = gjr_b.fit_predict(hr_c)
                    else:
                        assert cav_b is not None
                        cached_q[k] = cav_b.fit_predict(hr_c)
                assert cached_q[k] is not None
                preds_all[pos, k] = cached_q[k]  # type: ignore[assignment]
    if gjr_b is not None:
        telemetry.merge(gjr_b.telemetry)
    if model_name == "garch_x":
        for mod_k in cached_gx:
            if mod_k is not None:
                telemetry.merge(mod_k.telemetry)
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    offset = 0
    for ev, slen in zip(eval_splits, split_lens, strict=True):
        targets, valid_mask, _ = _extract_targets_and_masks(close_panel, is_tradable_panel, ev, horizon)
        out.append((preds_all[offset : offset + slen], targets, valid_mask))
        offset += slen
    return out


def _fit_and_predict_splits(
    model_name: EconometricModelName, fit_mode: EconometricFitMode, *, endo: np.ndarray, exo: np.ndarray,
    close: np.ndarray, trad: np.ndarray, train_indices: np.ndarray, eval_splits: Sequence[np.ndarray],
    lookback: int, horizon: int, taus: tuple[float, ...], l2_alpha: float, qr_max_iter: int,
    min_history: int, max_history: int | None, refit_every: int, max_train_windows: int | None,
    telemetry: GJRGARCHTelemetry, text_cache: Mapping[str, Any] | np.ndarray | None = None,
    val_indices: np.ndarray | None = None, extra_metrics: dict[str, float] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n_q = len(taus)
    if model_name in ("qr_ridge", "asym_har_skew_t", "lgbm_qr_volmacro", "lgbm_qr_multimodal"):
        tr_idx = _validate_train_indices(train_indices, lookback, int(endo.shape[0]), horizon, max_train_windows)
        tr_mask = np.zeros(int(endo.shape[0]), dtype=bool)
        tr_mask[: int(tr_idx.max())] = True
        exo_sc = RobustExoScaler().fit(exo, _exo_feature_names(int(exo.shape[2])), tr_mask, is_tradable=trad).transform(exo)
        y_tr, v_tr, ok_tr = _extract_targets_and_masks(close, trad, tr_idx, horizon)
        keep = v_tr & np.all(ok_tr, axis=-1)
        if not np.any(keep):
            raise ValueError(f"No valid tradable training windows available for {model_name}")
        sqrt_h = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))
        if model_name == "qr_ridge":
            x_tr_win, sig_tr_win = _build_revin_window_features(endo, exo_sc, tr_idx, lookback)
            y_tr_std = np.clip(y_tr[keep] / (np.maximum(sig_tr_win[keep], 1e-6)[:, None] * sqrt_h[None, :]), -25.0, 25.0)
            qr_mod = QRRidgeBaseline(horizon=horizon, quantiles=taus, l2_alpha=l2_alpha, max_iter=qr_max_iter).fit(x_tr_win[keep], y_tr_std)
            out_qr: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for ev_idx in eval_splits:
                xe, sig_ev = _build_revin_window_features(endo, exo_sc, ev_idx, lookback)
                q_std = qr_mod.predict(xe.reshape(xe.shape[0] * xe.shape[1], lookback, -1)).reshape(xe.shape[0], xe.shape[1], horizon, n_q)
                q_ev = np.sort(np.nan_to_num(q_std * (np.maximum(sig_ev, 1e-6)[:, :, None, None] * sqrt_h[None, None, :, None]), nan=0.0, posinf=0.0, neginf=0.0), axis=-1).astype(np.float64)
                out_qr.append((q_ev, *_extract_targets_and_masks(close, trad, ev_idx, horizon)[:2]))
            return out_qr

        sig_panel = compute_causal_prefix_vol_panel(endo, trad, mode="ewma_full", ewma_span=20, std_floor=1e-4)
        if model_name == "asym_har_skew_t":
            x_har_tr, sig_tr = build_asym_har_v2_features(endo, exo_sc, tr_idx, lookback), sig_panel[tr_idx - 1]
            har_mod = AsymHARSkewTBaseline(horizon=horizon, quantiles=taus).fit(x_har_tr[keep], y_tr[keep], sig_tr[keep])
            out_har: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for ev_idx in eval_splits:
                x_ev, sig_ev = build_asym_har_v2_features(endo, exo_sc, ev_idx, lookback), sig_panel[ev_idx - 1]
                m_ev = int(ev_idx.shape[0]) * int(endo.shape[1])
                p_ev = har_mod.predict(x_ev.reshape(m_ev, -1), sig_ev.reshape(m_ev)).reshape(int(ev_idx.shape[0]), int(endo.shape[1]), horizon, n_q)
                out_har.append((p_ev, *_extract_targets_and_masks(close, trad, ev_idx, horizon)[:2]))
            return out_har

        x_tab_tr, sig_tr = build_causal_volmacro_features(endo, exo_sc, tr_idx, lookback), sig_panel[tr_idx - 1]
        y_std_tr = y_tr[keep] / (np.maximum(sig_tr[keep], 1e-6)[:, None] * sqrt_h[None, :])
        variant: Literal["volmacro", "multimodal"] = "multimodal" if model_name == "lgbm_qr_multimodal" else "volmacro"
        daily_txt, news_4d = extract_causal_daily_text_and_news_panel(text_cache, int(endo.shape[0]), int(endo.shape[1])) if variant == "multimodal" else (None, None)

        x_val_arg: np.ndarray | None = None
        y_val_arg: np.ndarray | None = None
        txt_val_arg: np.ndarray | None = None
        nf_val_arg: np.ndarray | None = None
        if val_indices is not None and np.asarray(val_indices).size > 0:
            v_idx = np.asarray(val_indices, dtype=np.int64)
            y_v, vv_m, ok_v = _extract_targets_and_masks(close, trad, v_idx, horizon)
            keep_v = vv_m & np.all(ok_v, axis=-1)
            if np.any(keep_v):
                x_tab_v, sig_v = build_causal_volmacro_features(endo, exo_sc, v_idx, lookback), sig_panel[v_idx - 1]
                x_val_arg = x_tab_v[keep_v]
                y_val_arg = y_v[keep_v] / (np.maximum(sig_v[keep_v], 1e-6)[:, None] * sqrt_h[None, :])
                txt_val_arg = daily_txt[v_idx - 1][keep_v] if daily_txt is not None else None
                nf_val_arg = news_4d[v_idx - 1][keep_v] if news_4d is not None else None

        lgbm_mod = LightGBMQRBaseline(horizon=horizon, quantiles=taus, variant=variant).fit(
            x_tab_tr[keep], y_std_tr,
            text_train=daily_txt[tr_idx - 1][keep] if daily_txt is not None else None,
            news_feats_train=news_4d[tr_idx - 1][keep] if news_4d is not None else None,
            x_val=x_val_arg, y_std_val=y_val_arg, text_val=txt_val_arg, news_feats_val=nf_val_arg,
        )
        if extra_metrics is not None and lgbm_mod._best_iterations_:
            extra_metrics["lgbm_mean_best_iter"] = float(np.mean(lgbm_mod._best_iterations_))
        out_lgbm: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for ev_idx in eval_splits:
            x_ev, sig_ev = build_causal_volmacro_features(endo, exo_sc, ev_idx, lookback), sig_panel[ev_idx - 1]
            m_ev = int(ev_idx.shape[0]) * int(endo.shape[1])
            p_ev = lgbm_mod.predict(
                x_ev.reshape(m_ev, -1), sig_ev.reshape(m_ev),
                text_eval=daily_txt[ev_idx - 1].reshape(m_ev, -1) if daily_txt is not None else None,
                news_feats_eval=news_4d[ev_idx - 1].reshape(m_ev, 4) if news_4d is not None else None,
            ).reshape(int(ev_idx.shape[0]), int(endo.shape[1]), horizon, n_q)
            out_lgbm.append((p_ev, *_extract_targets_and_masks(close, trad, ev_idx, horizon)[:2]))
        return out_lgbm

    exo_var = _build_garch_x_exo_var(endo, exo) if model_name == "garch_x" else None
    if fit_mode == "rolling":
        roll_mod: Literal["gjr_garch", "garch_x", "caviar_as"] = cast(Literal["gjr_garch", "garch_x", "caviar_as"], model_name)
        return _predict_rolling_series_multi(roll_mod, endo, exo_var, close, trad, eval_splits, horizon, taus, min_history, max_history, refit_every, telemetry)

    tr_end = int(_validate_train_indices(train_indices, lookback, int(endo.shape[0]), horizon, max_train_windows).max())
    if model_name == "gjr_garch":
        gs = _fit_frozen_gjr_garch(endo, trad, tr_end, horizon, taus, min_history, telemetry)
        return [_predict_frozen_gjr_garch_with_fitted(gs, endo_panel=endo, close_panel=close, is_tradable_panel=trad, eval_indices=ev, horizon=horizon, n_quantiles=n_q) for ev in eval_splits]
    if model_name == "garch_x":
        assert exo_var is not None
        gxs = _fit_frozen_garch_x(endo, exo_var, trad, tr_end, horizon, taus, min_history, telemetry)
        return [_predict_frozen_garch_x_with_fitted(gxs, endo_panel=endo, exo_var=exo_var, close_panel=close, is_tradable_panel=trad, eval_indices=ev, horizon=horizon, n_quantiles=n_q, telemetry=telemetry) for ev in eval_splits]
    cs = _fit_frozen_caviar_as(endo, trad, tr_end, horizon, taus)
    return [_predict_frozen_caviar_with_fitted(cs, endo, close, trad, ev, horizon, n_q) for ev in eval_splits]


def predict_econometric_split(
    model_name: EconometricModelName, *, endo_panel: np.ndarray, exo_panel: np.ndarray,
    close_panel: np.ndarray, is_tradable_panel: np.ndarray, train_indices: np.ndarray, eval_indices: np.ndarray,
    lookback: int = 60, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, l2_alpha: float = 1e-2,
    qr_max_iter: int = 100, min_history: int = 120, max_history: int | None = None, refit_every: int = 1,
    max_train_windows: int | None = None, fit_mode: EconometricFitMode = "rolling",
    text_bag_cache: Mapping[str, Any] | np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly causal ``[T_eval, N, H, Q]`` econometric/tabular quantile predictions."""
    res_mod, res_fit, taus = _validate_model_name(model_name), _validate_fit_mode(fit_mode), _validate_quantiles(quantiles)
    endo, exo, close, trad, ev_idx = _validate_panel_and_indices(endo_panel, exo_panel, close_panel, is_tradable_panel, eval_indices, lookback, horizon, min_history, max_history, refit_every)
    preds, targets, valid_mask = _fit_and_predict_splits(
        res_mod, res_fit, endo=endo, exo=exo, close=close, trad=trad, train_indices=np.asarray(train_indices, dtype=np.int64),
        eval_splits=[ev_idx], lookback=int(lookback), horizon=int(horizon), taus=taus, l2_alpha=float(l2_alpha),
        qr_max_iter=int(qr_max_iter), min_history=int(min_history), max_history=max_history,
        refit_every=int(refit_every), max_train_windows=max_train_windows, telemetry=GJRGARCHTelemetry(),
        text_cache=text_bag_cache, val_indices=val_indices,
    )[0]
    assert np.isfinite(preds).all() and np.all(preds[..., :-1] <= preds[..., 1:])
    return preds, targets, valid_mask


def _resolve_text_cache(
    model_name: EconometricModelName, text_bag_cache: Path | str | Mapping[str, Any] | np.ndarray | None,
    data_root: Path, ticker_set: str, fold_id: int,
) -> tuple[Mapping[str, Any] | np.ndarray | None, dict[str, float]]:
    if model_name != "lgbm_qr_multimodal":
        return None, {}
    if isinstance(text_bag_cache, (Mapping, np.ndarray)):
        return text_bag_cache, {"lgbm_text_cache_loaded": 1.0}
    if text_bag_cache is not None:
        return load_stage1_text_bag_cache(Path(text_bag_cache)), {"lgbm_text_cache_loaded": 1.0}
    auto_p = stage1_text_bag_cache_path(data_root, ticker_set, fold_id)
    if auto_p.is_file():
        return load_stage1_text_bag_cache(auto_p), {"lgbm_text_cache_loaded": 1.0}
    log.info("No text-bag cache found at %s; falling back to zero text vectors for lgbm_qr_multimodal.", auto_p)
    return None, {"lgbm_text_cache_loaded": 0.0}


def run_stage1_econometric_fold(
    model_name: EconometricModelName, *, data_root: Path | str, output_dir: Path | str,
    run_id: str, runs_dir: Path | str = Path("artifacts/runs"), ticker_set: str = "paper", fold_id: int = 3,
    lookback: int = 60, horizon: int = 10, embargo_bars: int = 14, quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10, gamma: float = 0.005, window_size: int = 250, l2_alpha: float = 1e-2, qr_max_iter: int = 100,
    min_history: int = 120, max_history: int | None = None, refit_every: int = 1, max_train_windows: int | None = None,
    max_eval_windows: int | None = None, fit_mode: EconometricFitMode = "rolling",
    text_bag_cache: Path | str | Mapping[str, Any] | np.ndarray | None = None,
    panel_cache: Path | str | None = None,
) -> dict[str, float]:
    """Run one Stage 1 walk-forward fold for an econometric/tabular baseline and emit OOS + summary artifacts."""
    clean_run_id, resolved_runs_dir = _validate_run_id(run_id), Path(runs_dir)
    last_metrics: dict[str, float] = {}
    try:
        res_mod, res_fit, taus = _validate_model_name(model_name), _validate_fit_mode(fit_mode), _validate_quantiles(quantiles)
        if int(fold_id) < 1 or int(fold_id) > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported Stage 1 fold {fold_id}; expected 1..{len(DEFAULT_FOLDS)}")
        data_root_p = Path(data_root)
        cache_path = Path(panel_cache) if panel_cache is not None else stage1_panel_cache_path(data_root_p, ticker_set, int(fold_id))
        if not cache_path.is_file():
            raise FileNotFoundError(f"Stage 1 panel cache not found at {cache_path}")

        panel = load_stage1_panel_cache(cache_path)
        calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
        endo_p, exo_p = panel["endo_panel"].astype(np.float32), panel["exo_panel"].astype(np.float32)
        close_p, trad_p = panel["close_panel"].astype(np.float64), panel["is_tradable_panel"].astype(bool)
        resolved_txt, extra_metrics = _resolve_text_cache(res_mod, text_bag_cache, data_root_p, ticker_set, int(fold_id))

        fw = stage1_walk_forward_splits(calendar, horizon=int(horizon), embargo=int(embargo_bars), lookback=int(lookback), folds=(DEFAULT_FOLDS[int(fold_id) - 1],))[0]
        tr_idx = _cap_indices(fw.train_end_idx, max_train_windows, name="max_train_windows")
        v1_idx = _cap_indices(fw.val1_end_idx, max_eval_windows, name="max_eval_windows")
        v2_idx = _cap_indices(fw.val2_end_idx, max_eval_windows, name="max_eval_windows")
        te_idx = _cap_indices(fw.test_end_idx, max_eval_windows, name="max_eval_windows")
        emb_start, emb_stop = int(fw.val2_end_idx[-1]) + 1, int(fw.test_end_idx[0])
        emb_idx = np.arange(emb_start, emb_stop, dtype=np.int64) if emb_stop > emb_start else np.empty(0, dtype=np.int64)

        endo_v, exo_v, close_v, trad_v, v1_v = _validate_panel_and_indices(endo_p, exo_p, close_p, trad_p, v1_idx, int(lookback), int(horizon), int(min_history), max_history, int(refit_every))
        _, _, _, _, v2_v = _validate_panel_and_indices(endo_v, exo_v, close_v, trad_v, v2_idx, int(lookback), int(horizon), int(min_history), max_history, int(refit_every))
        _, _, _, _, te_v = _validate_panel_and_indices(endo_v, exo_v, close_v, trad_v, te_idx, int(lookback), int(horizon), int(min_history), max_history, int(refit_every))
        eval_splits: list[np.ndarray] = [v1_v, v2_v, te_v]
        if emb_idx.size > 0:
            _, _, _, _, emb_v = _validate_panel_and_indices(endo_v, exo_v, close_v, trad_v, emb_idx, int(lookback), int(horizon), int(min_history), max_history, int(refit_every))
            eval_splits.insert(1, emb_v)
        else:
            emb_v = np.empty(0, dtype=np.int64)

        telemetry = GJRGARCHTelemetry()
        split_results = _fit_and_predict_splits(
            res_mod, res_fit, endo=endo_v, exo=exo_v, close=close_v, trad=trad_v, train_indices=tr_idx,
            eval_splits=eval_splits, lookback=int(lookback), horizon=int(horizon), taus=taus,
            l2_alpha=float(l2_alpha), qr_max_iter=int(qr_max_iter), min_history=int(min_history),
            max_history=max_history, refit_every=int(refit_every), max_train_windows=max_train_windows,
            telemetry=telemetry, text_cache=resolved_txt, val_indices=v1_v, extra_metrics=extra_metrics,
        )
        emb_preds: np.ndarray | None = None
        emb_targets: np.ndarray | None = None
        emb_valid: np.ndarray | None = None
        if emb_v.size > 0:
            (val1_preds, val1_targets, val1_valid), (emb_preds, emb_targets, emb_valid), (val2_preds, val2_targets, val2_valid), (test_preds, test_targets, test_valid) = split_results
        else:
            (val1_preds, val1_targets, val1_valid), (val2_preds, val2_targets, val2_valid), (test_preds, test_targets, test_valid) = split_results
        if res_mod in ("gjr_garch", "garch_x"):
            extra_metrics.update(telemetry.to_dict("gjr_"))

        _, _, val1_tvm = _extract_targets_and_masks(close_v, trad_v, v1_v, int(horizon))
        _, _, val2_tvm = _extract_targets_and_masks(close_v, trad_v, v2_v, int(horizon))
        _, _, test_tvm = _extract_targets_and_masks(close_v, trad_v, te_v, int(horizon))
        emb_tvm = _extract_targets_and_masks(close_v, trad_v, emb_v, int(horizon))[2] if emb_v.size > 0 else None

        val1_scores = evaluate_stage1_scores(val1_preds, val1_targets, quantiles=taus, alpha=float(alpha), valid_mask=val1_tvm)
        val2_scores = evaluate_stage1_scores(val2_preds, val2_targets, quantiles=taus, alpha=float(alpha), valid_mask=val2_tvm)
        test_raw = evaluate_stage1_scores(test_preds, test_targets, quantiles=taus, alpha=float(alpha), valid_mask=test_tvm)
        val2_targets_cal = np.where(val2_tvm, val2_targets, np.nan)
        test_targets_cal = np.where(test_tvm, test_targets, np.nan)
        cal_res = calibrate_panel_asymmetric_cqr_aci(val2_preds, val2_targets_cal, test_preds, test_targets_cal, quantiles=taus, alpha=float(alpha), gamma=float(gamma), window_size=int(window_size), valid_cal=val2_valid, valid_test=test_valid)
        assert cal_res.quantiles_cal is not None
        cal_scores = evaluate_stage1_scores(cal_res.quantiles_cal, test_targets, quantiles=taus, alpha=float(alpha), valid_mask=test_tvm)

        tr_anchor = _validate_train_indices(tr_idx, int(lookback), int(endo_p.shape[0]), int(horizon), max_train_windows)
        tr_mask = np.zeros(int(endo_p.shape[0]), dtype=bool)
        tr_mask[: int(tr_anchor.max())] = True
        anchor_p = precompute_frozen_gjr_anchor_panel(endo_p, trad_p, tr_mask, horizon=int(horizon), quantiles=taus)
        v1_sig_p = np.ascontiguousarray(np.maximum(anchor_p.anchor_gjr_sigma[v1_v - 1], np.float32(1e-6)), dtype=np.float32)
        v2_sig_p = np.ascontiguousarray(np.maximum(anchor_p.anchor_gjr_sigma[v2_v - 1], np.float32(1e-6)), dtype=np.float32)
        te_sig_p = np.ascontiguousarray(np.maximum(anchor_p.anchor_gjr_sigma[te_v - 1], np.float32(1e-6)), dtype=np.float32)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        qt = torch.tensor(taus, dtype=torch.float64)

        def _bundle(p: np.ndarray, y: np.ndarray, v: np.ndarray, tvm: np.ndarray, idx_a: np.ndarray, sp: np.ndarray) -> dict[str, torch.Tensor]:
            return {
                "preds": torch.from_numpy(p), "targets": torch.from_numpy(y), "valid_mask": torch.from_numpy(v),
                "target_valid_mask": torch.from_numpy(np.ascontiguousarray(tvm, dtype=bool)),
                "quantiles": qt.clone(), "sigma": torch.from_numpy(_compute_cross_sectional_sigma(endo_p, v, idx_a, int(lookback))),
                "sigma_h": torch.from_numpy(sp), "sigma_panel": torch.from_numpy(sp),
                "date_idx": torch.from_numpy(np.ascontiguousarray(idx_a, dtype=np.int64)),
            }

        torch.save(_bundle(val1_preds, val1_targets, val1_valid, val1_tvm, v1_v, v1_sig_p), out_dir / "val1_predictions.pt")
        if emb_v.size > 0 and emb_preds is not None and emb_targets is not None and emb_valid is not None and emb_tvm is not None:
            emb_sig_p = np.ascontiguousarray(np.maximum(anchor_p.anchor_gjr_sigma[emb_v - 1], np.float32(1e-6)), dtype=np.float32)
            torch.save(_bundle(emb_preds, emb_targets, emb_valid, emb_tvm, emb_v, emb_sig_p), out_dir / "embargo_predictions.pt")

        val2_pt, val2_compat = out_dir / "val2_predictions.pt", out_dir / "val_2_predictions.pt"
        torch.save(_bundle(val2_preds, val2_targets, val2_valid, val2_tvm, v2_v, v2_sig_p), val2_pt)
        val2_compat.unlink(missing_ok=True)
        try:
            os.link(val2_pt, val2_compat)
        except OSError:
            shutil.copyfile(val2_pt, val2_compat)
        torch.save(_bundle(test_preds, test_targets, test_valid, test_tvm, te_v, te_sig_p), out_dir / "test_predictions.pt")
        torch.save({"quantiles_cal": torch.from_numpy(cal_res.quantiles_cal), "lower_cal": torch.from_numpy(cal_res.lower_cal), "upper_cal": torch.from_numpy(cal_res.upper_cal), "es_cal": torch.from_numpy(cal_res.es_cal) if cal_res.es_cal is not None else None}, out_dir / "calibrated_predictions.pt")

        combined: dict[str, float] = {
            **{f"val1_{k}": float(v) for k, v in val1_scores.items()},
            **{f"val2_{k}": float(v) for k, v in val2_scores.items()},
            **{f"test_raw_{k}": float(v) for k, v in test_raw.items()},
            **{f"cal_{k}": float(v) for k, v in cal_scores.items()},
            **{f"aci_{k}": float(v) for k, v in cal_res.summary.items()},
            **extra_metrics,
        }
        last_metrics = dict(combined)
        clean_combined, has_non_finite = sanitize_flat_metrics(combined)
        meta = {"model": res_mod, "fit_mode": res_fit, "ticker_set": str(ticker_set), "fold": int(fold_id), "lookback": int(lookback), "horizon": int(horizon), "panel_cache": str(cache_path), **clean_combined}
        (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_run_summary(clean_run_id, combined, status="ok", nan_detected=has_non_finite, runs_dir=resolved_runs_dir)
        return combined
    except BaseException as exc:
        _, has_non_finite = sanitize_flat_metrics(last_metrics)
        write_run_summary(clean_run_id, last_metrics, status=classify_exception_status(exc), nan_detected=bool(has_non_finite or _is_nan_exc(exc)), runs_dir=resolved_runs_dir)
        raise


run_econometric_baseline_fold = run_stage1_econometric_fold
