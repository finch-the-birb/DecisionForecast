"""Stage 1 causal econometric baselines runner (QR-Ridge, GJR-GARCH Skew-t, CAViaR-AS).

Grounded in:
- [Articles/text/Диплом_v2.md | Section 5.1.3 Table 5.1] (QR-Ridge, GJR-GARCH(1,1) Skew-t, CAViaR-AS)
- [Articles/models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf | p. 9, 33 | Eq. 5]
- [.agent/skills/05-remote-experiments/references/metrics-contract.md | Minimal Envelope Schema]
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
from scipy import optimize

from src.data.selective_norm import (
    RobustExoScaler,
    precompute_frozen_gjr_anchor_panel,
    selective_revin_stage1,
)
from src.data.stage1_cache import load_stage1_panel_cache, stage1_panel_cache_path
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.evaluation.asymmetric_cqr_aci import calibrate_panel_asymmetric_cqr_aci
from src.evaluation.stage1_scoring import evaluate_stage1_scores
from src.features.orthogonal_basis import EXO_MACRO_COLUMNS, EXO_TECH_COLUMNS
from src.models.baselines_econometric import (
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    QRRidgeBaseline,
    _clean_returns_1d,
    _empirical_sqrt_h_fallback,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles
from src.utils.run_summary import (
    classify_exception_status,
    sanitize_flat_metrics,
    write_run_summary,
)

log = logging.getLogger(__name__)

ECONOMETRIC_MODELS: frozenset[str] = frozenset({"qr_ridge", "gjr_garch", "caviar_as"})
EconometricModelName = Literal["qr_ridge", "gjr_garch", "caviar_as"]
ECONOMETRIC_FIT_MODES: frozenset[str] = frozenset({"rolling", "frozen"})
EconometricFitMode = Literal["rolling", "frozen"]


def _validate_model_name(model_name: str) -> EconometricModelName:
    clean = str(model_name).strip().lower()
    if clean not in ECONOMETRIC_MODELS:
        raise ValueError(
            f"Unsupported econometric model {model_name!r}; expected one of {sorted(ECONOMETRIC_MODELS)}"
        )
    return cast(EconometricModelName, clean)


def _validate_fit_mode(fit_mode: str) -> EconometricFitMode:
    clean = str(fit_mode).strip().lower()
    if clean not in ECONOMETRIC_FIT_MODES:
        raise ValueError(
            f"Unsupported fit_mode {fit_mode!r}; expected one of {sorted(ECONOMETRIC_FIT_MODES)}"
        )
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
    cap = int(limit)
    if cap < 1:
        raise ValueError(f"{name} must be >= 1 when set, got {cap}")
    return arr[:cap]


def _exo_feature_names(n_exo: int) -> list[str]:
    canonical = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    if n_exo == len(canonical):
        return canonical
    return [f"exo_{idx}" for idx in range(n_exo)]


def _has_non_finite_metric(metrics: dict[str, float]) -> bool:
    _, has_non_finite = sanitize_flat_metrics(metrics)
    return has_non_finite


def _exception_indicates_nan(exc: BaseException) -> bool:
    if isinstance(exc, FloatingPointError):
        return True
    msg = str(exc).lower()
    if "non-finite" in msg or "nonfinite" in msg:
        return True
    tokens = set(re.findall(r"[a-z0-9_]+", msg))
    return bool(tokens & {"nan", "inf"})


def _validate_panel_and_indices(
    *,
    endo_panel: np.ndarray,
    exo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    eval_indices: np.ndarray,
    lookback: int,
    horizon: int,
    min_history: int,
    max_history: int | None,
    refit_every: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if int(lookback) < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    if int(horizon) < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if int(min_history) < 1:
        raise ValueError(f"min_history must be >= 1, got {min_history}")
    if max_history is not None and int(max_history) < 1:
        raise ValueError(f"max_history must be >= 1 when set, got {max_history}")
    if int(refit_every) < 1:
        raise ValueError(f"refit_every must be >= 1, got {refit_every}")

    endo = np.asarray(endo_panel, dtype=np.float32)
    exo = np.asarray(exo_panel, dtype=np.float32)
    close = np.asarray(close_panel, dtype=np.float64)
    tradable = np.asarray(is_tradable_panel, dtype=bool)

    if endo.ndim != 3 or endo.shape[2] < 1:
        raise ValueError(f"endo_panel must have shape [T, N, d_endo>=1], got {endo.shape}")
    n_dates, n_tickers, _ = endo.shape
    if exo.ndim != 3 or exo.shape[:2] != (n_dates, n_tickers):
        raise ValueError(
            f"exo_panel must have shape ({n_dates}, {n_tickers}, C_exo), got {exo.shape}"
        )
    if close.shape != (n_dates, n_tickers):
        raise ValueError(
            f"close_panel must have shape ({n_dates}, {n_tickers}), got {close.shape}"
        )
    if tradable.shape != (n_dates, n_tickers):
        raise ValueError(
            f"is_tradable_panel must have shape ({n_dates}, {n_tickers}), got {tradable.shape}"
        )
    if n_dates < int(lookback) + int(horizon):
        raise ValueError(
            f"Panel length {n_dates} < lookback + horizon ({int(lookback) + int(horizon)})"
        )

    eval_idx = np.asarray(eval_indices, dtype=np.int64)
    if eval_idx.ndim != 1 or eval_idx.size == 0:
        raise ValueError(f"eval_indices must be a non-empty 1D array, got shape {eval_idx.shape}")
    min_eval, max_eval = int(eval_idx.min()), int(eval_idx.max())
    if min_eval < int(lookback) or max_eval > n_dates - int(horizon):
        raise ValueError(
            f"eval_indices [{min_eval}, {max_eval}] out of valid range "
            f"[{int(lookback)}, {n_dates - int(horizon)}]"
        )
    return endo, exo, close, tradable, eval_idx


def _extract_targets_and_masks(
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    indices: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_len = int(indices.shape[0])
    n_tickers = int(close_panel.shape[1])
    targets = np.zeros((t_len, n_tickers, horizon), dtype=np.float64)
    valid_mask = np.zeros((t_len, n_tickers), dtype=bool)
    target_ok = np.zeros((t_len, n_tickers), dtype=bool)

    for i, raw_end in enumerate(indices):
        end_idx = int(raw_end)
        t_origin = end_idx - 1
        valid_mask[i] = is_tradable_panel[t_origin]
        for k in range(n_tickers):
            p0 = float(close_panel[t_origin, k])
            p_fut = close_panel[end_idx : end_idx + horizon, k]
            if np.isfinite(p0) and p0 > 0.0 and np.isfinite(p_fut).all() and (p_fut > 0.0).all():
                targets[i, k] = np.log(p_fut / p0)
                target_ok[i, k] = True

    return targets, valid_mask, target_ok


def _build_revin_window_features(
    endo_panel: np.ndarray,
    exo_scaled: np.ndarray,
    indices: np.ndarray,
    lookback: int,
) -> np.ndarray:
    t_len = int(indices.shape[0])
    n_tickers = int(endo_panel.shape[1])
    d_total = int(endo_panel.shape[2]) + int(exo_scaled.shape[2])
    features = np.empty((t_len, n_tickers, lookback, d_total), dtype=np.float64)

    for i, raw_end in enumerate(indices):
        end_idx = int(raw_end)
        start_idx = end_idx - lookback
        for k in range(n_tickers):
            raw_endo = endo_panel[start_idx:end_idx, k, :]
            raw_exo = exo_scaled[start_idx:end_idx, k, :]
            if not np.isfinite(raw_endo).all():
                raw_endo = np.nan_to_num(raw_endo, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(raw_exo).all():
                raw_exo = np.nan_to_num(raw_exo, nan=0.0, posinf=0.0, neginf=0.0)
            endo_norm, exo_pass, _, _ = selective_revin_stage1(
                raw_endo,
                raw_exo,
                endo_ret_idx=0,
                std_floor=1e-6,
            )
            features[i, k] = np.concatenate((endo_norm, exo_pass), axis=-1).astype(
                np.float64, copy=False
            )

    return features


def _validate_train_indices(
    train_indices: np.ndarray,
    *,
    lookback: int,
    n_dates: int,
    horizon: int,
    max_train_windows: int | None,
    context: str,
) -> np.ndarray:
    train_idx = _cap_indices(train_indices, max_train_windows, name="max_train_windows")
    if train_idx.ndim != 1 or train_idx.size == 0:
        raise ValueError(f"train_indices must be non-empty 1D for {context}, got {train_idx.shape}")
    min_tr, max_tr = int(train_idx.min()), int(train_idx.max())
    if min_tr < int(lookback) or max_tr > int(n_dates) - int(horizon):
        raise ValueError(
            f"train_indices [{min_tr}, {max_tr}] out of valid range "
            f"[{int(lookback)}, {int(n_dates) - int(horizon)}]"
        )
    return train_idx


def _compute_cross_sectional_sigma(
    endo_panel: np.ndarray,
    valid_mask: np.ndarray,
    eval_indices: np.ndarray,
    lookback: int,
    *,
    std_floor: float = 1e-6,
) -> np.ndarray:
    """Compute per-date cross-sectional mean lookback return std over valid tickers [T_split]."""
    t_eval = int(eval_indices.shape[0])
    n_tickers = int(endo_panel.shape[1])
    sigma_out = np.zeros(t_eval, dtype=np.float32)

    for i, raw_end in enumerate(eval_indices):
        end_idx = int(raw_end)
        start_idx = end_idx - int(lookback)
        valid_row = valid_mask[i]
        if not np.any(valid_row):
            continue
        total = 0.0
        count = 0
        for k in range(n_tickers):
            if not valid_row[k]:
                continue
            ret_win = np.asarray(endo_panel[start_idx:end_idx, k, 0], dtype=np.float64)
            if not np.isfinite(ret_win).all():
                ret_win = np.nan_to_num(ret_win, nan=0.0, posinf=0.0, neginf=0.0)
            total += max(float(np.std(ret_win, ddof=0)), std_floor)
            count += 1
        if count > 0:
            sigma_out[i] = np.float32(total / float(count))

    assert sigma_out.shape == (t_eval,)
    assert sigma_out.dtype == np.float32
    assert np.isfinite(sigma_out).all()
    return sigma_out


def _fit_qr_ridge_model(
    *,
    endo_panel: np.ndarray,
    exo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    train_indices: np.ndarray,
    lookback: int,
    horizon: int,
    quantiles: tuple[float, ...],
    l2_alpha: float,
    qr_max_iter: int,
    max_train_windows: int | None,
) -> tuple[RobustExoScaler, QRRidgeBaseline]:
    n_dates = int(endo_panel.shape[0])
    train_idx = _validate_train_indices(
        train_indices,
        lookback=lookback,
        n_dates=n_dates,
        horizon=horizon,
        max_train_windows=max_train_windows,
        context="qr_ridge",
    )
    max_tr = int(train_idx.max())

    train_mask = np.zeros(n_dates, dtype=bool)
    train_mask[:max_tr] = True
    exo_names = _exo_feature_names(int(exo_panel.shape[2]))
    scaler = RobustExoScaler().fit(exo_panel, exo_names, train_mask)
    exo_scaled = scaler.transform(exo_panel)

    x_train_panel = _build_revin_window_features(endo_panel, exo_scaled, train_idx, lookback)
    y_train_panel, valid_train, target_ok = _extract_targets_and_masks(
        close_panel, is_tradable_panel, train_idx, horizon
    )
    keep = valid_train & target_ok
    if not np.any(keep):
        raise ValueError("No valid tradable training windows available for qr_ridge")

    x_flat = x_train_panel[keep]  # [M_train, L, C_total]
    y_flat = y_train_panel[keep]  # [M_train, H]
    model = QRRidgeBaseline(
        horizon=horizon,
        quantiles=quantiles,
        l2_alpha=l2_alpha,
        max_iter=qr_max_iter,
    ).fit(x_flat, y_flat)
    return scaler, model


def _predict_qr_ridge_with_fitted(
    scaler: RobustExoScaler,
    model: QRRidgeBaseline,
    *,
    endo_panel: np.ndarray,
    exo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    eval_indices: np.ndarray,
    lookback: int,
    horizon: int,
    n_quantiles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    exo_scaled = scaler.transform(exo_panel)
    x_eval_panel = _build_revin_window_features(endo_panel, exo_scaled, eval_indices, lookback)
    targets, valid_mask, _ = _extract_targets_and_masks(
        close_panel, is_tradable_panel, eval_indices, horizon
    )

    t_eval, n_tickers, _, _ = x_eval_panel.shape
    raw_preds = model.predict(x_eval_panel.reshape(t_eval * n_tickers, lookback, -1))
    preds = raw_preds.reshape(t_eval, n_tickers, horizon, n_quantiles).astype(
        np.float64, copy=False
    )
    assert preds.shape == (t_eval, n_tickers, horizon, n_quantiles)
    assert targets.shape == (t_eval, n_tickers, horizon)
    assert valid_mask.shape == (t_eval, n_tickers)
    return preds, targets, valid_mask


def _predict_causal_univariate_panel(
    model_name: Literal["gjr_garch", "caviar_as"],
    *,
    endo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    eval_indices: np.ndarray,
    horizon: int,
    quantiles: tuple[float, ...],
    min_history: int,
    max_history: int | None,
    refit_every: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_eval = int(eval_indices.shape[0])
    n_tickers = int(endo_panel.shape[1])
    n_q = len(quantiles)

    if model_name == "gjr_garch":
        baseline: GJRGARCHSkewTBaseline | CAViaRASBaseline = GJRGARCHSkewTBaseline(
            horizon=horizon,
            quantiles=quantiles,
            min_history=min_history,
        )
    else:
        baseline = CAViaRASBaseline(horizon=horizon, quantiles=quantiles)

    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    preds = np.empty((t_eval, n_tickers, horizon, n_q), dtype=np.float64)
    targets, valid_mask, _ = _extract_targets_and_masks(
        close_panel, is_tradable_panel, eval_indices, horizon
    )

    # Process in chronological order so refit_every > 1 never reads future bars.
    order = np.argsort(eval_indices, kind="stable")
    cached: list[np.ndarray | None] = [None] * n_tickers
    hist_cap = int(max_history) if max_history is not None else None

    for step, orig_pos in enumerate(order):
        end_idx = int(eval_indices[orig_pos])
        should_refit = step % refit_every == 0
        for k in range(n_tickers):
            if should_refit or cached[k] is None:
                hist_raw = returns_panel[:end_idx, k]
                hist_mask = is_tradable_panel[:end_idx, k]
                hist = hist_raw[hist_mask]
                if hist_cap is not None:
                    hist = hist[-hist_cap:]
                cached[k] = baseline.fit_predict(hist)
            cached_k = cached[k]
            assert cached_k is not None
            preds[orig_pos, k] = cached_k

    assert preds.shape == (t_eval, n_tickers, horizon, n_q)
    assert targets.shape == (t_eval, n_tickers, horizon)
    assert valid_mask.shape == (t_eval, n_tickers)
    return preds, targets, valid_mask


@dataclass(frozen=True)
class _FrozenGJRGARCHTickerState:
    params: Any | None
    z_q: np.ndarray | None  # [Q]
    fallback: np.ndarray  # [H, Q]


@dataclass(frozen=True)
class _FrozenCAViaRASTickerState:
    quantile_params: tuple[tuple[float, float, float, float, float], ...] | None
    fallback: np.ndarray  # [H, Q]


def _fit_frozen_gjr_garch(
    *,
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    train_end: int,
    horizon: int,
    quantiles: tuple[float, ...],
    min_history: int,
) -> list[_FrozenGJRGARCHTickerState]:
    from arch import arch_model

    n_tickers = int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    taus_arr = np.asarray(quantiles, dtype=np.float64)
    states: list[_FrozenGJRGARCHTickerState] = []

    for k in range(n_tickers):
        train_mask_k = is_tradable_panel[:train_end, k]
        r_train = _clean_returns_1d(returns_panel[:train_end, k][train_mask_k])
        fallback = _empirical_sqrt_h_fallback(r_train, horizon, taus_arr)

        if r_train.size < min_history or np.allclose(r_train, r_train[0]):
            states.append(_FrozenGJRGARCHTickerState(params=None, z_q=None, fallback=fallback))
            continue
        std_r = float(np.std(r_train))
        if not np.isfinite(std_r) or std_r < 1e-8:
            states.append(_FrozenGJRGARCHTickerState(params=None, z_q=None, fallback=fallback))
            continue

        try:
            am = arch_model(
                r_train * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt"
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res_tr = am.fit(disp="off", show_warning=False)

            eta = float(res_tr.params["eta"])
            lam = float(res_tr.params["lambda"])
            z_q = np.asarray(
                am.distribution.ppf(list(quantiles), [eta, lam]), dtype=np.float64
            )
            params_arr = np.asarray(res_tr.params, dtype=np.float64)
            if not (np.isfinite(z_q).all() and np.isfinite(params_arr).all()):
                states.append(_FrozenGJRGARCHTickerState(params=None, z_q=None, fallback=fallback))
            else:
                states.append(
                    _FrozenGJRGARCHTickerState(params=res_tr.params, z_q=z_q, fallback=fallback)
                )
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            states.append(_FrozenGJRGARCHTickerState(params=None, z_q=None, fallback=fallback))

    return states


def _predict_frozen_gjr_garch_with_fitted(
    states: Sequence[_FrozenGJRGARCHTickerState],
    *,
    endo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    eval_indices: np.ndarray,
    horizon: int,
    n_quantiles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from arch import arch_model

    t_eval = int(eval_indices.shape[0])
    n_tickers = int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    preds = np.empty((t_eval, n_tickers, horizon, n_quantiles), dtype=np.float64)
    targets, valid_mask, _ = _extract_targets_and_masks(
        close_panel, is_tradable_panel, eval_indices, horizon
    )
    order = np.argsort(eval_indices, kind="stable")

    for k in range(n_tickers):
        state = states[k]
        if state.params is None or state.z_q is None:
            preds[:, k, :, :] = state.fallback[None, :, :]
            continue

        valid_ret_mask = is_tradable_panel[:, k] & np.isfinite(returns_panel[:, k])
        last_len = -1
        last_q_hat: np.ndarray | None = None

        for orig_pos in order:
            end_idx = int(eval_indices[orig_pos])
            # Slice [:end_idx] per step so arch's backcast/bounds never see future bars even when len < 75.
            r_up_to_t = returns_panel[:end_idx, k][valid_ret_mask[:end_idx]]
            if r_up_to_t.size == 0:
                preds[orig_pos, k] = state.fallback
                continue
            if r_up_to_t.size == last_len and last_q_hat is not None:
                preds[orig_pos, k] = last_q_hat
                continue

            try:
                am_prefix = arch_model(
                    r_up_to_t * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt"
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res_prefix = am_prefix.fix(state.params)
                    fc = res_prefix.forecast(horizon=horizon, reindex=False)

                mean_proj = fc.mean.values[-1].astype(np.float64) / 100.0  # [H]
                var_proj = np.maximum(
                    fc.variance.values[-1].astype(np.float64) / 10000.0, 1e-12
                )  # [H]
                mu_cum = np.cumsum(mean_proj)  # [H]
                sigma_cum = np.sqrt(np.cumsum(var_proj))  # [H]
                q_hat = mu_cum[:, None] + sigma_cum[:, None] * state.z_q[None, :]  # [H, Q]
                if not np.isfinite(q_hat).all():
                    q_hat = state.fallback
                else:
                    q_hat = np.sort(q_hat, axis=-1)
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                q_hat = state.fallback

            last_len = int(r_up_to_t.size)
            last_q_hat = q_hat
            preds[orig_pos, k] = q_hat

    assert preds.shape == (t_eval, n_tickers, horizon, n_quantiles)
    assert targets.shape == (t_eval, n_tickers, horizon)
    assert valid_mask.shape == (t_eval, n_tickers)
    return preds, targets, valid_mask


def _fit_caviar_as_single_quantile_params(
    *,
    tau: float,
    r_pos: np.ndarray,
    r_neg: np.ndarray,
    y_target: np.ndarray,
    q_init: float,
    std_r: float,
) -> tuple[float, float, float, float]:
    """Fit Engle & Manganelli (2004) CAViaR-AS [Eq. 5] parameters once on training returns."""
    b0_bound = max(10.0 * std_r, 0.2)
    bounds = [(-b0_bound, b0_bound), (0.0, 0.995), (-5.0, 5.0), (-5.0, 5.0)]
    delta = max(1e-4 * std_r, 1e-6)
    inv_delta = 1.0 / delta

    def _pinball_objective(theta: np.ndarray) -> float:
        b0, b1, b2, b3 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        q_seq = CAViaRASBaseline._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
        u = y_target - q_seq
        loss = np.where(u >= 0.0, tau * u, (tau - 1.0) * u)
        return float(np.mean(loss))

    def _smooth_objective(theta: np.ndarray) -> float:
        b0, b1, b2, b3 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        q_seq = CAViaRASBaseline._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
        u = y_target - q_seq
        abs_u = np.abs(u)
        huber = np.where(abs_u <= delta, 0.5 * (u * u) * inv_delta, abs_u - 0.5 * delta)
        asym = np.abs(tau - (u < 0.0))
        return float(np.mean(asym * huber))

    slope_sign = -1.0 if tau < 0.5 else 1.0
    candidates = [
        np.array([0.15 * q_init, 0.85, 0.0, 0.0], dtype=np.float64),
        np.array([0.15 * q_init, 0.85, 0.05 * slope_sign, 0.15 * slope_sign], dtype=np.float64),
        np.array([q_init, 0.0, 0.0, 0.0], dtype=np.float64),
    ]

    best_theta = candidates[0]
    best_val = _pinball_objective(best_theta)
    for init_theta in candidates:
        res_lbfgs = optimize.minimize(
            _smooth_objective,
            init_theta,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 60},
        )
        cand_theta = np.asarray(res_lbfgs.x, dtype=np.float64)
        cand_val = _pinball_objective(cand_theta)
        if np.isfinite(cand_val) and cand_val < best_val:
            best_val = cand_val
            best_theta = cand_theta

    res_nm = optimize.minimize(
        _pinball_objective,
        best_theta,
        method="Nelder-Mead",
        bounds=bounds,
        options={"maxiter": 120},
    )
    nm_theta = np.asarray(res_nm.x, dtype=np.float64)
    nm_val = _pinball_objective(nm_theta)
    if np.isfinite(nm_val) and nm_val < best_val:
        best_theta = nm_theta

    return (
        float(best_theta[0]),
        float(best_theta[1]),
        float(best_theta[2]),
        float(best_theta[3]),
    )


def _fit_frozen_caviar_as(
    *,
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    train_end: int,
    horizon: int,
    quantiles: tuple[float, ...],
) -> list[_FrozenCAViaRASTickerState]:
    n_tickers = int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    taus_arr = np.asarray(quantiles, dtype=np.float64)
    states: list[_FrozenCAViaRASTickerState] = []

    for k in range(n_tickers):
        train_mask_k = is_tradable_panel[:train_end, k]
        r_train = _clean_returns_1d(returns_panel[:train_end, k][train_mask_k])
        fallback = _empirical_sqrt_h_fallback(r_train, horizon, taus_arr)

        if r_train.size < 30 or np.allclose(r_train, r_train[0]):
            states.append(_FrozenCAViaRASTickerState(quantile_params=None, fallback=fallback))
            continue
        std_r = float(np.std(r_train))
        if not np.isfinite(std_r) or std_r < 1e-8:
            states.append(_FrozenCAViaRASTickerState(quantile_params=None, fallback=fallback))
            continue

        r_pos = np.maximum(r_train[:-1], 0.0)
        r_neg = np.maximum(-r_train[:-1], 0.0)
        y_target = r_train[1:]
        warmup_len = min(50, max(10, r_train.size // 4))
        warmup_q = np.quantile(r_train[:warmup_len], taus_arr)

        q_params: list[tuple[float, float, float, float, float]] = []
        for q_idx, tau in enumerate(quantiles):
            q_init = float(warmup_q[q_idx])
            b0, b1, b2, b3 = _fit_caviar_as_single_quantile_params(
                tau=float(tau),
                r_pos=r_pos,
                r_neg=r_neg,
                y_target=y_target,
                q_init=q_init,
                std_r=std_r,
            )
            q_params.append((b0, b1, b2, b3, q_init))

        states.append(
            _FrozenCAViaRASTickerState(quantile_params=tuple(q_params), fallback=fallback)
        )

    return states


def _predict_frozen_caviar_as_with_fitted(
    states: Sequence[_FrozenCAViaRASTickerState],
    *,
    endo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    eval_indices: np.ndarray,
    horizon: int,
    n_quantiles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_eval = int(eval_indices.shape[0])
    n_tickers = int(endo_panel.shape[1])
    returns_panel = np.asarray(endo_panel[:, :, 0], dtype=np.float64)
    preds = np.empty((t_eval, n_tickers, horizon, n_quantiles), dtype=np.float64)
    targets, valid_mask, _ = _extract_targets_and_masks(
        close_panel, is_tradable_panel, eval_indices, horizon
    )
    sqrt_h = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))  # [H]
    max_eval = int(eval_indices.max())

    for k in range(n_tickers):
        state = states[k]
        if state.quantile_params is None:
            preds[:, k, :, :] = state.fallback[None, :, :]
            continue

        valid_ret_mask = is_tradable_panel[:max_eval, k] & np.isfinite(returns_panel[:max_eval, k])
        cum_counts = np.cumsum(valid_ret_mask, dtype=np.int64)
        r_all = returns_panel[:max_eval, k][valid_ret_mask]
        r_pos_all = np.maximum(r_all, 0.0)
        r_neg_all = np.maximum(-r_all, 0.0)

        q_seqs = [
            CAViaRASBaseline._caviar_as_recursion(
                b0, b1, b2, b3, q_init, r_pos_all, r_neg_all
            )
            for (b0, b1, b2, b3, q_init) in state.quantile_params
        ]

        for i, raw_end in enumerate(eval_indices):
            end_idx = int(raw_end)
            m = int(cum_counts[end_idx - 1]) if end_idx > 0 else 0
            if m == 0:
                preds[i, k] = state.fallback
                continue

            q1 = np.empty(n_quantiles, dtype=np.float64)
            for q_idx, (_, _, _, _, q_init) in enumerate(state.quantile_params):
                q_val = float(q_seqs[q_idx][m - 1])
                q1[q_idx] = q_val if np.isfinite(q_val) else q_init

            q_hat = sqrt_h[:, None] * q1[None, :]  # [H, Q]
            if not np.isfinite(q_hat).all():
                preds[i, k] = state.fallback
            else:
                preds[i, k] = np.sort(q_hat, axis=-1)

    assert preds.shape == (t_eval, n_tickers, horizon, n_quantiles)
    assert targets.shape == (t_eval, n_tickers, horizon)
    assert valid_mask.shape == (t_eval, n_tickers)
    return preds, targets, valid_mask


def predict_econometric_split(
    model_name: Literal["qr_ridge", "gjr_garch", "caviar_as"],
    *,
    endo_panel: np.ndarray,
    exo_panel: np.ndarray,
    close_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    train_indices: np.ndarray,
    eval_indices: np.ndarray,
    lookback: int = 96,
    horizon: int = 10,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    l2_alpha: float = 1e-2,
    qr_max_iter: int = 100,
    min_history: int = 120,
    max_history: int | None = None,
    refit_every: int = 1,
    max_train_windows: int | None = None,
    fit_mode: EconometricFitMode = "rolling",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly causal ``[T_eval, N, H, Q]`` econometric quantile predictions."""
    resolved_model = _validate_model_name(model_name)
    resolved_fit_mode = _validate_fit_mode(fit_mode)
    taus = _validate_quantiles(quantiles)
    endo, exo, close, tradable, eval_idx = _validate_panel_and_indices(
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable_panel,
        eval_indices=eval_indices,
        lookback=lookback,
        horizon=horizon,
        min_history=min_history,
        max_history=max_history,
        refit_every=refit_every,
    )

    if resolved_model == "qr_ridge":
        scaler, fitted_model = _fit_qr_ridge_model(
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            train_indices=np.asarray(train_indices, dtype=np.int64),
            lookback=int(lookback),
            horizon=int(horizon),
            quantiles=taus,
            l2_alpha=float(l2_alpha),
            qr_max_iter=int(qr_max_iter),
            max_train_windows=max_train_windows,
        )
        preds, targets, valid_mask = _predict_qr_ridge_with_fitted(
            scaler,
            fitted_model,
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            eval_indices=eval_idx,
            lookback=int(lookback),
            horizon=int(horizon),
            n_quantiles=len(taus),
        )
    elif resolved_fit_mode == "rolling":
        preds, targets, valid_mask = _predict_causal_univariate_panel(
            resolved_model,
            endo_panel=endo,
            close_panel=close,
            is_tradable_panel=tradable,
            eval_indices=eval_idx,
            horizon=int(horizon),
            quantiles=taus,
            min_history=int(min_history),
            max_history=max_history,
            refit_every=int(refit_every),
        )
    else:
        train_idx = _validate_train_indices(
            np.asarray(train_indices, dtype=np.int64),
            lookback=int(lookback),
            n_dates=int(endo.shape[0]),
            horizon=int(horizon),
            max_train_windows=max_train_windows,
            context=f"{resolved_model} (fit_mode='frozen')",
        )
        train_end = int(train_idx.max())
        if resolved_model == "gjr_garch":
            garch_states = _fit_frozen_gjr_garch(
                endo_panel=endo,
                is_tradable_panel=tradable,
                train_end=train_end,
                horizon=int(horizon),
                quantiles=taus,
                min_history=int(min_history),
            )
            preds, targets, valid_mask = _predict_frozen_gjr_garch_with_fitted(
                garch_states,
                endo_panel=endo,
                close_panel=close,
                is_tradable_panel=tradable,
                eval_indices=eval_idx,
                horizon=int(horizon),
                n_quantiles=len(taus),
            )
        else:
            caviar_states = _fit_frozen_caviar_as(
                endo_panel=endo,
                is_tradable_panel=tradable,
                train_end=train_end,
                horizon=int(horizon),
                quantiles=taus,
            )
            preds, targets, valid_mask = _predict_frozen_caviar_as_with_fitted(
                caviar_states,
                endo_panel=endo,
                close_panel=close,
                is_tradable_panel=tradable,
                eval_indices=eval_idx,
                horizon=int(horizon),
                n_quantiles=len(taus),
            )

    assert preds.dtype == np.float64 and np.isfinite(preds).all()
    assert np.all(preds[..., :-1] <= preds[..., 1:])
    assert targets.dtype == np.float64 and np.isfinite(targets).all()
    assert valid_mask.dtype == np.bool_
    return preds, targets, valid_mask


def run_stage1_econometric_fold(
    model_name: Literal["qr_ridge", "gjr_garch", "caviar_as"],
    *,
    data_root: Path | str,
    output_dir: Path | str,
    run_id: str,
    runs_dir: Path | str = Path("artifacts/runs"),
    ticker_set: str = "paper",
    fold_id: int = 3,
    lookback: int = 96,
    horizon: int = 10,
    embargo_bars: int = 14,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window_size: int = 250,
    l2_alpha: float = 1e-2,
    qr_max_iter: int = 100,
    min_history: int = 120,
    max_history: int | None = None,
    refit_every: int = 1,
    max_train_windows: int | None = None,
    max_eval_windows: int | None = None,
    fit_mode: EconometricFitMode = "rolling",
) -> dict[str, float]:
    """Run one Stage 1 walk-forward fold for an econometric baseline and emit OOS + summary artifacts."""
    clean_run_id = _validate_run_id(run_id)
    resolved_runs_dir = Path(runs_dir)
    last_metrics: dict[str, float] = {}
    nan_detected = False

    try:
        resolved_model = _validate_model_name(model_name)
        resolved_fit_mode = _validate_fit_mode(fit_mode)
        taus = _validate_quantiles(quantiles)
        if int(fold_id) < 1 or int(fold_id) > len(DEFAULT_FOLDS):
            raise ValueError(
                f"Unsupported Stage 1 fold {fold_id}; expected 1..{len(DEFAULT_FOLDS)}"
            )

        cache_path = stage1_panel_cache_path(Path(data_root), ticker_set, int(fold_id))
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Stage 1 panel cache not found at {cache_path}. "
                "Prepare the FNSPID synchronized panel cache before running econometric baselines."
            )

        panel = load_stage1_panel_cache(cache_path)
        calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
        endo_panel = panel["endo_panel"].astype(np.float32)
        exo_panel = panel["exo_panel"].astype(np.float32)
        close_panel = panel["close_panel"].astype(np.float64)
        is_tradable_panel = panel["is_tradable_panel"].astype(bool)

        fw = stage1_walk_forward_splits(
            calendar,
            horizon=int(horizon),
            embargo=int(embargo_bars),
            lookback=int(lookback),
            folds=(DEFAULT_FOLDS[int(fold_id) - 1],),
        )[0]
        train_idx = _cap_indices(fw.train_end_idx, max_train_windows, name="max_train_windows")
        val2_idx = _cap_indices(fw.val2_end_idx, max_eval_windows, name="max_eval_windows")
        test_idx = _cap_indices(fw.test_end_idx, max_eval_windows, name="max_eval_windows")

        if resolved_model == "qr_ridge":
            endo_v, exo_v, close_v, tradable_v, val2_idx_v = _validate_panel_and_indices(
                endo_panel=endo_panel,
                exo_panel=exo_panel,
                close_panel=close_panel,
                is_tradable_panel=is_tradable_panel,
                eval_indices=val2_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                min_history=int(min_history),
                max_history=max_history,
                refit_every=int(refit_every),
            )
            _, _, _, _, test_idx_v = _validate_panel_and_indices(
                endo_panel=endo_v,
                exo_panel=exo_v,
                close_panel=close_v,
                is_tradable_panel=tradable_v,
                eval_indices=test_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                min_history=int(min_history),
                max_history=max_history,
                refit_every=int(refit_every),
            )
            scaler, fitted_model = _fit_qr_ridge_model(
                endo_panel=endo_v,
                exo_panel=exo_v,
                close_panel=close_v,
                is_tradable_panel=tradable_v,
                train_indices=train_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                quantiles=taus,
                l2_alpha=float(l2_alpha),
                qr_max_iter=int(qr_max_iter),
                max_train_windows=max_train_windows,
            )
            val2_preds, val2_targets, val2_valid = _predict_qr_ridge_with_fitted(
                scaler,
                fitted_model,
                endo_panel=endo_v,
                exo_panel=exo_v,
                close_panel=close_v,
                is_tradable_panel=tradable_v,
                eval_indices=val2_idx_v,
                lookback=int(lookback),
                horizon=int(horizon),
                n_quantiles=len(taus),
            )
            test_preds, test_targets, test_valid = _predict_qr_ridge_with_fitted(
                scaler,
                fitted_model,
                endo_panel=endo_v,
                exo_panel=exo_v,
                close_panel=close_v,
                is_tradable_panel=tradable_v,
                eval_indices=test_idx_v,
                lookback=int(lookback),
                horizon=int(horizon),
                n_quantiles=len(taus),
            )
        elif resolved_fit_mode == "frozen":
            endo_v, _, close_v, tradable_v, val2_idx_v = _validate_panel_and_indices(
                endo_panel=endo_panel,
                exo_panel=exo_panel,
                close_panel=close_panel,
                is_tradable_panel=is_tradable_panel,
                eval_indices=val2_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                min_history=int(min_history),
                max_history=max_history,
                refit_every=int(refit_every),
            )
            _, _, _, _, test_idx_v = _validate_panel_and_indices(
                endo_panel=endo_v,
                exo_panel=exo_panel,
                close_panel=close_v,
                is_tradable_panel=tradable_v,
                eval_indices=test_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                min_history=int(min_history),
                max_history=max_history,
                refit_every=int(refit_every),
            )
            train_idx_v = _validate_train_indices(
                train_idx,
                lookback=int(lookback),
                n_dates=int(endo_v.shape[0]),
                horizon=int(horizon),
                max_train_windows=max_train_windows,
                context=f"{resolved_model} (fit_mode='frozen')",
            )
            train_end = int(train_idx_v.max())
            if resolved_model == "gjr_garch":
                garch_states = _fit_frozen_gjr_garch(
                    endo_panel=endo_v,
                    is_tradable_panel=tradable_v,
                    train_end=train_end,
                    horizon=int(horizon),
                    quantiles=taus,
                    min_history=int(min_history),
                )
                val2_preds, val2_targets, val2_valid = _predict_frozen_gjr_garch_with_fitted(
                    garch_states,
                    endo_panel=endo_v,
                    close_panel=close_v,
                    is_tradable_panel=tradable_v,
                    eval_indices=val2_idx_v,
                    horizon=int(horizon),
                    n_quantiles=len(taus),
                )
                test_preds, test_targets, test_valid = _predict_frozen_gjr_garch_with_fitted(
                    garch_states,
                    endo_panel=endo_v,
                    close_panel=close_v,
                    is_tradable_panel=tradable_v,
                    eval_indices=test_idx_v,
                    horizon=int(horizon),
                    n_quantiles=len(taus),
                )
            else:
                caviar_states = _fit_frozen_caviar_as(
                    endo_panel=endo_v,
                    is_tradable_panel=tradable_v,
                    train_end=train_end,
                    horizon=int(horizon),
                    quantiles=taus,
                )
                val2_preds, val2_targets, val2_valid = _predict_frozen_caviar_as_with_fitted(
                    caviar_states,
                    endo_panel=endo_v,
                    close_panel=close_v,
                    is_tradable_panel=tradable_v,
                    eval_indices=val2_idx_v,
                    horizon=int(horizon),
                    n_quantiles=len(taus),
                )
                test_preds, test_targets, test_valid = _predict_frozen_caviar_as_with_fitted(
                    caviar_states,
                    endo_panel=endo_v,
                    close_panel=close_v,
                    is_tradable_panel=tradable_v,
                    eval_indices=test_idx_v,
                    horizon=int(horizon),
                    n_quantiles=len(taus),
                )
        else:
            val2_preds, val2_targets, val2_valid = predict_econometric_split(
                resolved_model,
                endo_panel=endo_panel,
                exo_panel=exo_panel,
                close_panel=close_panel,
                is_tradable_panel=is_tradable_panel,
                train_indices=train_idx,
                eval_indices=val2_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                quantiles=taus,
                l2_alpha=float(l2_alpha),
                qr_max_iter=int(qr_max_iter),
                min_history=int(min_history),
                max_history=max_history,
                refit_every=int(refit_every),
                max_train_windows=max_train_windows,
                fit_mode=resolved_fit_mode,
            )
            test_preds, test_targets, test_valid = predict_econometric_split(
                resolved_model,
                endo_panel=endo_panel,
                exo_panel=exo_panel,
                close_panel=close_panel,
                is_tradable_panel=is_tradable_panel,
                train_indices=train_idx,
                eval_indices=test_idx,
                lookback=int(lookback),
                horizon=int(horizon),
                quantiles=taus,
                l2_alpha=float(l2_alpha),
                qr_max_iter=int(qr_max_iter),
                min_history=int(min_history),
                max_history=max_history,
                refit_every=int(refit_every),
                max_train_windows=max_train_windows,
                fit_mode=resolved_fit_mode,
            )

        val2_scores = evaluate_stage1_scores(
            val2_preds,
            val2_targets,
            quantiles=taus,
            alpha=float(alpha),
            valid_mask=val2_valid,
        )
        test_raw_scores = evaluate_stage1_scores(
            test_preds,
            test_targets,
            quantiles=taus,
            alpha=float(alpha),
            valid_mask=test_valid,
        )
        cal_res = calibrate_panel_asymmetric_cqr_aci(
            val2_preds,
            val2_targets,
            test_preds,
            test_targets,
            quantiles=taus,
            alpha=float(alpha),
            gamma=float(gamma),
            window_size=int(window_size),
            valid_cal=val2_valid,
            valid_test=test_valid,
        )
        assert cal_res.quantiles_cal is not None
        cal_scores = evaluate_stage1_scores(
            cal_res.quantiles_cal,
            test_targets,
            quantiles=taus,
            alpha=float(alpha),
            valid_mask=test_valid,
        )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        quantiles_t = torch.tensor(taus, dtype=torch.float64)
        val2_sigma = _compute_cross_sectional_sigma(
            endo_panel, val2_valid, val2_idx, int(lookback)
        )
        test_sigma = _compute_cross_sectional_sigma(
            endo_panel, test_valid, test_idx, int(lookback)
        )
        train_idx_for_anchor = _validate_train_indices(
            train_idx,
            lookback=int(lookback),
            n_dates=int(endo_panel.shape[0]),
            horizon=int(horizon),
            max_train_windows=max_train_windows,
            context=resolved_model,
        )
        train_mask = np.zeros(int(endo_panel.shape[0]), dtype=bool)
        train_mask[: int(train_idx_for_anchor.max())] = True
        anchor_panel = precompute_frozen_gjr_anchor_panel(
            endo_panel,
            is_tradable_panel,
            train_mask,
            horizon=int(horizon),
            quantiles=taus,
        )
        val2_sigma_panel = np.ascontiguousarray(
            np.maximum(anchor_panel.anchor_gjr_sigma[val2_idx - 1], np.float32(1e-6)),
            dtype=np.float32,
        )
        test_sigma_panel = np.ascontiguousarray(
            np.maximum(anchor_panel.anchor_gjr_sigma[test_idx - 1], np.float32(1e-6)),
            dtype=np.float32,
        )

        torch.save(
            {
                "preds": torch.from_numpy(val2_preds),
                "targets": torch.from_numpy(val2_targets),
                "valid_mask": torch.from_numpy(val2_valid),
                "quantiles": quantiles_t.clone(),
                "sigma": torch.from_numpy(val2_sigma),
                "sigma_panel": torch.from_numpy(val2_sigma_panel),
            },
            out_dir / "val2_predictions.pt",
        )
        torch.save(
            {
                "preds": torch.from_numpy(test_preds),
                "targets": torch.from_numpy(test_targets),
                "valid_mask": torch.from_numpy(test_valid),
                "quantiles": quantiles_t.clone(),
                "sigma": torch.from_numpy(test_sigma),
                "sigma_panel": torch.from_numpy(test_sigma_panel),
            },
            out_dir / "test_predictions.pt",
        )
        torch.save(
            {
                "quantiles_cal": torch.from_numpy(cal_res.quantiles_cal),
                "lower_cal": torch.from_numpy(cal_res.lower_cal),
                "upper_cal": torch.from_numpy(cal_res.upper_cal),
                "es_cal": torch.from_numpy(cal_res.es_cal) if cal_res.es_cal is not None else None,
            },
            out_dir / "calibrated_predictions.pt",
        )

        combined: dict[str, float] = {
            **{f"val2_{k}": float(v) for k, v in val2_scores.items()},
            **{f"test_raw_{k}": float(v) for k, v in test_raw_scores.items()},
            **{f"cal_{k}": float(v) for k, v in cal_scores.items()},
            **{f"aci_{k}": float(v) for k, v in cal_res.summary.items()},
        }
        if _has_non_finite_metric(combined):
            nan_detected = True
        last_metrics = dict(combined)

        clean_combined, _ = sanitize_flat_metrics(combined)
        metrics_payload: dict[str, Any] = {
            "model": resolved_model,
            "fit_mode": resolved_fit_mode,
            "ticker_set": str(ticker_set),
            "fold": int(fold_id),
            "lookback": int(lookback),
            "horizon": int(horizon),
            **clean_combined,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        summary_path = write_run_summary(
            clean_run_id,
            combined,
            status="ok",
            nan_detected=nan_detected,
            runs_dir=resolved_runs_dir,
        )
        log.info("Wrote econometric run summary to %s", summary_path)
        return combined
    except BaseException as exc:
        exc_status = classify_exception_status(exc)
        exc_nan = (
            nan_detected
            or _exception_indicates_nan(exc)
            or _has_non_finite_metric(last_metrics)
        )
        write_run_summary(
            clean_run_id,
            last_metrics,
            status=exc_status,
            nan_detected=exc_nan,
            runs_dir=resolved_runs_dir,
        )
        raise
