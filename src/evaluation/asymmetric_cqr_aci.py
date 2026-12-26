"""Per-ticker, fold-isolated, h-lagged Asymmetric CQR + Online ACI calibrator.

Grounded in [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5] and [models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)].
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.models.quantile_losses import STAGE1_QUANTILES

CALIBRATION_MODES: frozenset[str] = frozenset({"raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"})
ScoreScaleMode = Literal["none", "spread", "sigma"]
_SCORE_SCALE_MODES: frozenset[str] = frozenset({"none", "spread", "sigma"})
TailShiftMode = Literal["flat", "proportional", "endpoint_only", "left_tail_smooth"]
_TAIL_SHIFT_MODES: tuple[str, ...] = ("flat", "proportional", "endpoint_only", "left_tail_smooth")
UnifiedCalScaleMode = Literal["model_native", "ewma_shared"]
UNIFIED_CAL_SCALE_MODES: tuple[str, ...] = ("model_native", "ewma_shared")


@dataclass(frozen=True)
class AsymmetricCQRACIResult:
    lower_cal: np.ndarray
    upper_cal: np.ndarray
    eta_left: np.ndarray
    eta_right: np.ndarray
    alpha_left_traj: np.ndarray
    alpha_right_traj: np.ndarray
    es_cal: np.ndarray | None
    quantiles_cal: np.ndarray | None
    summary: dict[str, float]


def finite_sample_conformal_quantile(scores: np.ndarray, alpha_tail: float) -> float:
    """Finite-sample inflated empirical quantile [Romano_2019_CQR.pdf | pp. 5, 18]."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(alpha_tail) or not (0.0 <= float(alpha_tail) <= 1.0):
        raise ValueError(f"Invalid scores shape {arr.shape} or alpha_tail={alpha_tail}")
    finite = arr[np.isfinite(arr)]
    m = int(finite.size)
    if m == 0:
        raise ValueError("scores must contain at least one finite value")
    k_raw = math.ceil((1.0 - float(alpha_tail)) * (m + 1))
    level = min(1.0, k_raw / m)
    order_idx = 0 if level <= 0.0 else (m - 1 if level >= 1.0 else min(m, max(1, k_raw)) - 1)
    return float(np.partition(finite, order_idx)[order_idx])


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    taus = tuple(float(q) for q in quantiles)
    if not taus:
        raise ValueError("quantiles must be non-empty")
    for idx, tau in enumerate(taus):
        if not np.isfinite(tau) or not (0.0 < tau < 1.0) or (idx > 0 and tau <= taus[idx - 1]):
            raise ValueError(f"quantiles must be strictly increasing in (0, 1), got {taus}")
    return taus


def _find_quantile_index(taus: tuple[float, ...], target: float) -> int:
    for idx, tau in enumerate(taus):
        if math.isclose(tau, target, rel_tol=0.0, abs_tol=1e-9):
            return idx
    raise ValueError(f"Target quantile {target} not found in quantiles {taus}")


def _trapezoidal_left_tail_es(q_preds: np.ndarray, taus: tuple[float, ...], beta: float) -> np.ndarray:
    tau_arr = np.asarray(taus, dtype=np.float64)
    tail_idx = np.nonzero(tau_arr <= beta + 1e-9)[0]
    if tail_idx.size == 0:
        raise ValueError(f"No quantiles <= beta={beta} in {taus}")
    q_tail, t_tail = np.asarray(q_preds[..., tail_idx], dtype=np.float64), tau_arr[tail_idx]
    integral = t_tail[0] * q_tail[..., 0]
    if tail_idx.size > 1:
        integral = integral + np.sum(0.5 * (q_tail[..., :-1] + q_tail[..., 1:]) * np.diff(t_tail), axis=-1)
    return -integral / float(beta)


def _compute_summary(
    *, q_low: np.ndarray, q_high: np.ndarray, y_true: np.ndarray, lower_cal: np.ndarray, upper_cal: np.ndarray,
    eta_left: np.ndarray, eta_right: np.ndarray, alpha_left_traj: np.ndarray, alpha_right_traj: np.ndarray,
    valid_mask: np.ndarray, alpha: float, gamma: float, gamma_eff: float | None = None, horizon: int | None = None,
    es_raw: np.ndarray | None = None, es_cal: np.ndarray | None = None, extra: dict[str, float] | None = None,
) -> dict[str, float]:
    mask = valid_mask & np.isfinite(q_low) & np.isfinite(q_high) & np.isfinite(y_true) & np.isfinite(lower_cal) & np.isfinite(upper_cal)
    eff_g = float(gamma if gamma_eff is None else gamma_eff)
    n_valid = int(np.sum(mask))
    if n_valid == 0:
        summary: dict[str, float] = {
            "picp_raw": 0.0, "picp_cal": 0.0, "left_miscoverage_raw": 0.0, "right_miscoverage_raw": 0.0,
            "left_miscoverage_cal": 0.0, "right_miscoverage_cal": 0.0, "mpiw_raw": 0.0, "mpiw_cal": 0.0,
            "mean_eta_left": 0.0, "mean_eta_right": 0.0, "mean_alpha_left": float(alpha / 2.0), "mean_alpha_right": float(alpha / 2.0),
            "alpha_target": float(alpha), "gamma": float(gamma), "gamma_eff": eff_g, "n_valid_test": 0.0,
        }
    else:
        ql, qh, yt, lc, uc = q_low[mask], q_high[mask], y_true[mask], lower_cal[mask], upper_cal[mask]
        summary = {
            "picp_raw": float(np.mean((yt >= ql) & (yt <= qh))), "picp_cal": float(np.mean((yt >= lc) & (yt <= uc))),
            "left_miscoverage_raw": float(np.mean(yt < ql)), "right_miscoverage_raw": float(np.mean(yt > qh)),
            "left_miscoverage_cal": float(np.mean(yt < lc)), "right_miscoverage_cal": float(np.mean(yt > uc)),
            "mpiw_raw": float(np.mean(qh - ql)), "mpiw_cal": float(np.mean(uc - lc)),
            "mean_eta_left": float(np.mean(eta_left[mask])), "mean_eta_right": float(np.mean(eta_right[mask])),
            "mean_alpha_left": float(np.mean(alpha_left_traj[mask])), "mean_alpha_right": float(np.mean(alpha_right_traj[mask])),
            "alpha_target": float(alpha), "gamma": float(gamma), "gamma_eff": eff_g, "n_valid_test": float(n_valid),
        }
    if horizon is not None:
        summary["horizon"] = float(horizon)
    if es_raw is not None and es_cal is not None:
        em = mask & np.isfinite(es_raw) & np.isfinite(es_cal)
        summary["mean_es_raw"] = float(np.mean(es_raw[em])) if np.any(em) else 0.0
        summary["mean_es_cal"] = float(np.mean(es_cal[em])) if np.any(em) else 0.0
    if extra:
        summary.update(extra)
    return summary


def _left_tail_es_shift_coef(
    tail_mode: TailShiftMode, taus: tuple[float, ...] | None = None, idx_low: int | None = None,
) -> float:
    """Linear coefficient ``c`` such that ``ES_cal ≈ ES_raw + c * eta_left`` for negative ``eta_left``."""
    if tail_mode in ("flat", "proportional"):
        return 1.0
    if taus is None or idx_low is None:
        return 0.5 if tail_mode == "left_tail_smooth" else 0.15
    tau_arr = np.asarray(taus[: idx_low + 1], dtype=np.float64)
    beta = max(float(taus[idx_low]), 1e-8)
    if tail_mode == "left_tail_smooth":
        w_left = tau_arr / beta
    else:  # endpoint_only
        w_left = np.zeros_like(tau_arr)
        w_left[-1] = 1.0
    num = float(tau_arr[0] * w_left[0])
    if tau_arr.size > 1:
        num += float(np.sum(0.5 * (w_left[:-1] + w_left[1:]) * np.diff(tau_arr)))
    return max(float(num / beta), 1e-8)


def _guard_negative_eta_left(
    eta_l: float, q_low_raw: float, es_raw: float | None, *,
    tail_mode: TailShiftMode = "flat", es_shift_coef: float | None = None,
) -> float:
    if not np.isfinite(eta_l) or not np.isfinite(q_low_raw):
        return eta_l
    lower_ceil = -1e-4
    min_eta, needs_guard = q_low_raw - lower_ceil, (q_low_raw - eta_l) > lower_ceil
    if es_raw is not None and np.isfinite(es_raw):
        c = _left_tail_es_shift_coef(tail_mode) if es_shift_coef is None else max(float(es_shift_coef), 1e-8)
        es_floor = min(es_raw, max(1e-4, 0.05 * es_raw)) if es_raw > 0.0 else 1e-4
        if (es_raw + c * eta_l) < es_floor:
            min_eta = max(min_eta, (es_floor - es_raw) / c)
            needs_guard = True
    return max(eta_l, min_eta) if needs_guard else eta_l


def compute_shared_ewma_calibration_scale(
    returns_2d: np.ndarray, *, horizon: int = 10, ewma_span: int = 20, scale_floor: float = 1e-4,
) -> np.ndarray:
    """Causal EWMA-span daily vol broadcast to ``[T, N, H]`` as ``sqrt(h) * sigma_EWMA`` (zero future lookahead)."""
    rets = np.asarray(returns_2d, dtype=np.float64)
    h_int, span_int, floor = int(horizon), int(ewma_span), float(scale_floor)
    if rets.ndim != 2 or rets.shape[0] == 0 or rets.shape[1] == 0 or h_int < 1 or span_int < 1 or not np.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"Invalid returns_2d shape {rets.shape}, horizon={horizon}, ewma_span={ewma_span}, or scale_floor={scale_floor}")
    t_len, n_tickers = rets.shape
    alpha_ewma = 2.0 / (float(span_int) + 1.0)
    init, v_curr = np.zeros(n_tickers, dtype=bool), np.zeros(n_tickers, dtype=np.float64)
    sigma_2d = np.empty((t_len, n_tickers), dtype=np.float64)
    for t in range(t_len):
        vt = np.isfinite(rets[t])
        if np.any(vt):
            rsq = np.where(vt, rets[t] * rets[t], 0.0)
            v_curr = np.where(vt & (~init), rsq, np.where(vt & init, (1.0 - alpha_ewma) * v_curr + alpha_ewma * rsq, v_curr))
            init = init | vt
        sigma_2d[t] = np.where(init, np.sqrt(np.maximum(v_curr, 0.0)), 0.0)
    h_sqrt = np.sqrt(np.arange(1, h_int + 1, dtype=np.float64))
    out = np.maximum(sigma_2d[:, :, None] * h_sqrt[None, None, :], floor)
    assert out.shape == (t_len, n_tickers, h_int)
    return np.ascontiguousarray(out, dtype=np.float64)


def _validate_modes(score_scale_mode: str, scale_floor: float, tail_mode: str = "flat", pool_shrink_lambda: float = 0.0) -> float:
    if score_scale_mode not in _SCORE_SCALE_MODES:
        raise ValueError(f"Unsupported score_scale_mode {score_scale_mode!r}")
    if not np.isfinite(scale_floor) or float(scale_floor) <= 0.0:
        raise ValueError(f"scale_floor must be finite and > 0, got {scale_floor}")
    if tail_mode not in _TAIL_SHIFT_MODES:
        raise ValueError(f"Unsupported tail_mode {tail_mode!r}")
    lam = float(pool_shrink_lambda)
    if not np.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"pool_shrink_lambda must lie in [0.0, 1.0], got {pool_shrink_lambda}")
    return lam


def _clip_positive_scale(arr: np.ndarray, scale_floor: float) -> np.ndarray:
    f = float(scale_floor)
    return np.where(np.isfinite(arr), np.maximum(arr, f), f)


def _resolve_1d_scale(qh: np.ndarray, ql: np.ndarray, scale_arr: np.ndarray | None, *, t_len: int, name: str, use_sigma: bool, scale_floor: float) -> np.ndarray:
    if scale_arr is not None:
        arr = np.asarray(scale_arr, dtype=np.float64)
        if arr.shape != (t_len,):
            raise ValueError(f"{name} must have shape ({t_len},), got {arr.shape}")
        if use_sigma:
            return _clip_positive_scale(arr, scale_floor)
    return _clip_positive_scale(qh - ql, scale_floor)


def _broadcast_panel_scale(scale: np.ndarray | None, *, t_len: int, n_tickers: int, n_horizons: int, name: str) -> np.ndarray | None:
    if scale is None:
        return None
    arr = np.asarray(scale, dtype=np.float64)
    if arr.shape == (t_len,):
        return np.broadcast_to(arr[:, None, None], (t_len, n_tickers, n_horizons))
    if arr.shape == (t_len, n_tickers):
        return np.broadcast_to(arr[:, :, None], (t_len, n_tickers, n_horizons))
    if arr.shape == (t_len, n_tickers, n_horizons):
        return arr
    raise ValueError(f"{name} shape {arr.shape} incompatible with ({t_len}, {n_tickers}, {n_horizons})")


def _resolve_panel_scales(
    q_cal_arr: np.ndarray, q_test_arr: np.ndarray, idx_low: int, idx_high: int,
    score_scale_mode: ScoreScaleMode, scale_cal: np.ndarray | None, scale_test: np.ndarray | None, scale_floor: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    t_cal, n_tickers, n_horizons, _ = q_cal_arr.shape
    t_test = int(q_test_arr.shape[0])
    sc_3d = _broadcast_panel_scale(scale_cal, t_len=t_cal, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_cal")
    st_3d = _broadcast_panel_scale(scale_test, t_len=t_test, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_test")
    if score_scale_mode == "none":
        return None, None
    if score_scale_mode == "sigma" and sc_3d is not None and st_3d is not None:
        return _clip_positive_scale(sc_3d, scale_floor), _clip_positive_scale(st_3d, scale_floor)
    return (
        _clip_positive_scale(q_cal_arr[..., idx_high] - q_cal_arr[..., idx_low], scale_floor),
        _clip_positive_scale(q_test_arr[..., idx_high] - q_test_arr[..., idx_low], scale_floor),
    )


def _resolve_end_idx_all(
    cal_end_idx: np.ndarray | None, test_end_idx: np.ndarray | None, *, t_cal: int, t_test: int,
) -> np.ndarray | None:
    if cal_end_idx is None and test_end_idx is None:
        return None
    if cal_end_idx is None or test_end_idx is None:
        raise ValueError("cal_end_idx and test_end_idx must both be provided or both be None")
    c_arr, t_arr = np.asarray(cal_end_idx), np.asarray(test_end_idx)
    if c_arr.shape != (t_cal,) or t_arr.shape != (t_test,):
        raise ValueError(f"Expected cal_end_idx ({t_cal},) and test_end_idx ({t_test},), got {c_arr.shape} and {t_arr.shape}")
    if not (np.issubdtype(c_arr.dtype, np.integer) and np.issubdtype(t_arr.dtype, np.integer)):
        raise ValueError("cal_end_idx and test_end_idx must be integer arrays")
    all_idx = np.concatenate((c_arr.astype(np.int64), t_arr.astype(np.int64)), axis=0)
    if all_idx.size > 1 and np.any(np.diff(all_idx) < 0):
        raise ValueError("Concatenated (cal_end_idx, test_end_idx) must be monotonically non-decreasing")
    return all_idx


def _guard_and_bound_point(
    ql_r: float, qh_r: float, eta_l: float, eta_r: float, es_g: float | None, *,
    tail_mode: TailShiftMode = "flat", es_shift_coef: float | None = None,
    q_med_r: float | None = None, eps: float = 1e-6,
) -> tuple[float, float, float, bool, bool]:
    rl0, ru0 = ql_r - eta_l, qh_r + eta_r
    is_inv = bool(np.isfinite(rl0) and np.isfinite(ru0) and rl0 > ru0)
    c_eff = _left_tail_es_shift_coef(tail_mode) if es_shift_coef is None else max(float(es_shift_coef), 1e-8)
    es_delta = (c_eff * eta_l) if (np.isfinite(eta_l) and eta_l < 0.0) else eta_l
    is_neg_es = bool(es_g is not None and np.isfinite(es_g) and np.isfinite(eta_l) and (es_g + es_delta <= 0.0))
    eta_l = _guard_negative_eta_left(eta_l, ql_r, es_g, tail_mode=tail_mode, es_shift_coef=c_eff)
    rl, ru = ql_r - eta_l, qh_r + eta_r
    if q_med_r is not None and np.isfinite(q_med_r):
        med = float(q_med_r)
        gap = max(float(eps), 0.0)
        if np.isfinite(eta_l) and eta_l < 0.0 and np.isfinite(ql_r) and np.isfinite(rl):
            l_ceil = (med - gap) if ql_r <= (med - gap) else med
            if rl > l_ceil:
                rl = l_ceil
                eta_l = ql_r - rl
        if np.isfinite(eta_r) and eta_r < 0.0 and np.isfinite(qh_r) and np.isfinite(ru):
            u_floor = (med + gap) if qh_r >= (med + gap) else med
            ru = max(ru, u_floor)
    if np.isfinite(rl) and np.isfinite(ru) and rl > ru:
        mid = 0.5 * (rl + ru)
        return mid, mid, eta_l, is_inv, is_neg_es
    return rl, ru, eta_l, is_inv, is_neg_es


def _calibrate_panel_horizon_core(
    ql_cal: np.ndarray, qh_cal: np.ndarray, y_cal: np.ndarray, v_cal: np.ndarray,
    ql_test: np.ndarray, qh_test: np.ndarray, y_test: np.ndarray, v_test: np.ndarray, *,
    horizon: int, alpha: float, gamma: float, window_size: int, alpha_bounds: tuple[float, float],
    es_raw_test: np.ndarray | None, scale_gamma_by_horizon: bool,
    s_cal: np.ndarray | None, s_test: np.ndarray | None,
    pool_shrink_lambda: float = 0.0, non_overlapping_blocks: bool = False,
    tail_mode: TailShiftMode = "flat", es_shift_coef: float | None = None,
    cal_end_idx: np.ndarray | None = None, test_end_idx: np.ndarray | None = None,
    q_med_cal: np.ndarray | None = None, q_med_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float]:
    alpha_min, alpha_max = float(alpha_bounds[0]), float(alpha_bounds[1])
    if horizon < 1 or not (0.0 < alpha < 1.0) or gamma < 0.0 or window_size < 1 or not (0.0 < alpha_min <= alpha_max < 1.0):
        raise ValueError("Invalid calibration hyperparameters")
    t_cal, n_tickers = ql_cal.shape
    t_test, t_total = ql_test.shape[0], t_cal + ql_test.shape[0]
    end_idx_all = _resolve_end_idx_all(cal_end_idx, test_end_idx, t_cal=t_cal, t_test=t_test)
    ql_all, qh_all = np.concatenate((ql_cal, ql_test), axis=0), np.concatenate((qh_cal, qh_test), axis=0)
    y_all, v_all = np.concatenate((y_cal, y_test), axis=0), np.concatenate((v_cal, v_test), axis=0)
    s_all = np.concatenate((s_cal, s_test), axis=0) if (s_cal is not None and s_test is not None) else None
    e_left_all = (ql_all - y_all) / s_all if s_all is not None else (ql_all - y_all)
    e_right_all = (y_all - qh_all) / s_all if s_all is not None else (y_all - qh_all)
    valid_score = v_all & np.isfinite(e_left_all) & np.isfinite(e_right_all)

    lower_all, upper_all = np.empty((t_total, n_tickers), dtype=np.float64), np.empty((t_total, n_tickers), dtype=np.float64)
    elt, ert = np.empty((t_test, n_tickers), dtype=np.float64), np.empty((t_test, n_tickers), dtype=np.float64)
    alt, art = np.empty((t_test, n_tickers), dtype=np.float64), np.empty((t_test, n_tickers), dtype=np.float64)
    pre_inv_test, pre_neg_es_test = np.zeros((t_test, n_tickers), dtype=bool), np.zeros((t_test, n_tickers), dtype=bool)

    gamma_eff = float(gamma) / float(horizon) if scale_gamma_by_horizon else float(gamma)
    target_tail, lam = 0.5 * float(alpha), float(pool_shrink_lambda)
    c_es = _left_tail_es_shift_coef(tail_mode) if es_shift_coef is None else max(float(es_shift_coef), 1e-8)
    p_alpha = float(np.clip(target_tail, alpha_min, alpha_max))
    a_left, a_right = np.full(n_tickers, p_alpha, dtype=np.float64), np.full(n_tickers, p_alpha, dtype=np.float64)
    raw_el, raw_er, has_buf = np.zeros(n_tickers, dtype=np.float64), np.zeros(n_tickers, dtype=np.float64), np.zeros(n_tickers, dtype=bool)
    prev_matured_end = -1

    for g in range(0 if gamma_eff > 0.0 else t_cal, t_total):
        if end_idx_all is None:
            matured_end = g - horizon
        else:
            # Target at origin_end_idx uses prices up to origin_end_idx + horizon - 1;
            # at forecast origin current_end_idx, prices are observed up to current_end_idx - 1.
            # Thus maturity holds iff origin_end_idx + horizon <= current_end_idx.
            matured_end = min(g - 1, int(np.searchsorted(end_idx_all, int(end_idx_all[g]) - horizon, side="right")) - 1)
        if gamma_eff > 0.0 and matured_end >= 0:
            for j in range(prev_matured_end + 1, matured_end + 1):
                for k in range(n_tickers):
                    if valid_score[j, k]:
                        ll, ul, yl = lower_all[j, k], upper_all[j, k], y_all[j, k]
                        if np.isfinite(ll) and np.isfinite(ul) and np.isfinite(yl):
                            a_left[k] = float(np.clip(a_left[k] + gamma_eff * (target_tail - (1.0 if yl < ll else 0.0)), alpha_min, alpha_max))
                            a_right[k] = float(np.clip(a_right[k] + gamma_eff * (target_tail - (1.0 if yl > ul else 0.0)), alpha_min, alpha_max))
            prev_matured_end = max(prev_matured_end, matured_end)
        pool_l: list[np.ndarray] = []
        pool_r: list[np.ndarray] = []
        if matured_end >= 0:
            ws = max(0, matured_end - window_size + 1)
            for k in range(n_tickers):
                wm = valid_score[ws : matured_end + 1, k]
                if np.any(wm):
                    bl, br = e_left_all[ws : matured_end + 1, k][wm], e_right_all[ws : matured_end + 1, k][wm]
                    if non_overlapping_blocks and bl.size >= 2:
                        bl, br = bl[::-horizon][::-1], br[::-horizon][::-1]
                    raw_el[k], raw_er[k], has_buf[k] = finite_sample_conformal_quantile(bl, float(a_left[k])), finite_sample_conformal_quantile(br, float(a_right[k])), True
                    if lam > 0.0:
                        pool_l.append(bl)
                        pool_r.append(br)
                else:
                    raw_el[k] = raw_er[k] = 0.0
                    has_buf[k] = False
            if lam > 0.0 and pool_l:
                sorted_pl = np.sort(np.concatenate(pool_l))
                sorted_pr = np.sort(np.concatenate(pool_r))
                ml, mr = int(sorted_pl.size), int(sorted_pr.size)
                il = np.clip(np.ceil((1.0 - a_left) * (ml + 1)).astype(np.int64) - 1, 0, ml - 1)
                ir = np.clip(np.ceil((1.0 - a_right) * (mr + 1)).astype(np.int64) - 1, 0, mr - 1)
                raw_el[:] = (1.0 - lam) * raw_el + lam * sorted_pl[il]
                raw_er[:] = (1.0 - lam) * raw_er + lam * sorted_pr[ir]
        else:
            raw_el.fill(0.0)
            raw_er.fill(0.0)
            has_buf.fill(False)

        has_pool = lam > 0.0 and bool(pool_l)
        for k in range(n_tickers):
            scale_gk = float(s_all[g, k]) if s_all is not None else 1.0
            eta_l, eta_r = (float(raw_el[k]) * scale_gk, float(raw_er[k]) * scale_gk) if (has_buf[k] or has_pool) else (0.0, 0.0)
            if g >= t_cal:
                ti = g - t_cal
                es_g = float(es_raw_test[ti, k]) if es_raw_test is not None else None
                qm_g = float(q_med_test[ti, k]) if q_med_test is not None else None
                lower_all[g, k], upper_all[g, k], eta_l, pre_inv_test[ti, k], pre_neg_es_test[ti, k] = _guard_and_bound_point(
                    float(ql_all[g, k]), float(qh_all[g, k]), eta_l, eta_r, es_g,
                    tail_mode=tail_mode, es_shift_coef=c_es, q_med_r=qm_g,
                )
                elt[ti, k], ert[ti, k], alt[ti, k], art[ti, k] = eta_l, eta_r, a_left[k], a_right[k]
            else:
                rl, ru = ql_all[g, k] - eta_l, qh_all[g, k] + eta_r
                if q_med_cal is not None and np.isfinite(q_med_cal[g, k]):
                    qm_c = float(q_med_cal[g, k])
                    gap = 1e-6
                    if np.isfinite(eta_l) and eta_l < 0.0 and np.isfinite(ql_all[g, k]) and np.isfinite(rl):
                        rl = min(rl, (qm_c - gap) if ql_all[g, k] <= (qm_c - gap) else qm_c)
                    if np.isfinite(eta_r) and eta_r < 0.0 and np.isfinite(qh_all[g, k]) and np.isfinite(ru):
                        ru = max(ru, (qm_c + gap) if qh_all[g, k] >= (qm_c + gap) else qm_c)
                lower_all[g, k], upper_all[g, k] = (0.5 * (rl + ru), 0.5 * (rl + ru)) if (np.isfinite(rl) and np.isfinite(ru) and rl > ru) else (rl, ru)

    es_cal_out = (es_raw_test + np.where(elt < 0.0, c_es * elt, elt)) if es_raw_test is not None else None
    return lower_all[t_cal:], upper_all[t_cal:], elt, ert, alt, art, es_cal_out, pre_inv_test, pre_neg_es_test, gamma_eff


def _calibrate_series_core(
    q_low_cal: np.ndarray, q_high_cal: np.ndarray, y_cal: np.ndarray,
    q_low_test: np.ndarray, q_high_test: np.ndarray, y_test: np.ndarray, *,
    horizon: int, alpha: float = 0.10, gamma: float = 0.005, window_size: int = 250,
    alpha_bounds: tuple[float, float] = (0.001, 0.499), es_raw_test: np.ndarray | None = None,
    valid_cal: np.ndarray | None = None, valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True, score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None, scale_test: np.ndarray | None = None, scale_floor: float = 1e-4,
    tail_mode: TailShiftMode = "flat",
    cal_end_idx: np.ndarray | None = None, test_end_idx: np.ndarray | None = None,
) -> tuple[AsymmetricCQRACIResult, np.ndarray, np.ndarray]:
    _validate_modes(score_scale_mode, scale_floor, tail_mode)
    ql_cal, qh_cal, y_cal_arr = np.asarray(q_low_cal, dtype=np.float64), np.asarray(q_high_cal, dtype=np.float64), np.asarray(y_cal, dtype=np.float64)
    ql_test, qh_test, y_test_arr = np.asarray(q_low_test, dtype=np.float64), np.asarray(q_high_test, dtype=np.float64), np.asarray(y_test, dtype=np.float64)
    if not (ql_cal.ndim == qh_cal.ndim == y_cal_arr.ndim == ql_test.ndim == qh_test.ndim == y_test_arr.ndim == 1):
        raise ValueError("Series calibration inputs must be 1D")
    t_cal, t_test = int(y_cal_arr.shape[0]), int(y_test_arr.shape[0])
    if ql_cal.shape[0] != t_cal or qh_cal.shape[0] != t_cal or ql_test.shape[0] != t_test or qh_test.shape[0] != t_test:
        raise ValueError("Mismatched 1D lengths in series calibration")
    v_cal = np.ones(t_cal, dtype=bool) if valid_cal is None else np.asarray(valid_cal, dtype=bool)
    v_test = np.ones(t_test, dtype=bool) if valid_test is None else np.asarray(valid_test, dtype=bool)
    if v_cal.shape != (t_cal,) or v_test.shape != (t_test,):
        raise ValueError("valid_cal / valid_test shape mismatch")
    es_raw_arr = None if es_raw_test is None else np.asarray(es_raw_test, dtype=np.float64)
    if es_raw_arr is not None and es_raw_arr.shape != (t_test,):
        raise ValueError(f"es_raw_test must have shape ({t_test},), got {es_raw_arr.shape}")

    sc_2d = st_2d = None
    if score_scale_mode != "none":
        use_sig = score_scale_mode == "sigma" and scale_cal is not None and scale_test is not None
        sc_2d = _resolve_1d_scale(qh_cal, ql_cal, scale_cal, t_len=t_cal, name="scale_cal", use_sigma=use_sig, scale_floor=scale_floor)[:, None]
        st_2d = _resolve_1d_scale(qh_test, ql_test, scale_test, t_len=t_test, name="scale_test", use_sigma=use_sig, scale_floor=scale_floor)[:, None]

    lt2, ut2, el2, er2, al2, ar2, esc2, pinv2, pneg2, gamma_eff = _calibrate_panel_horizon_core(
        ql_cal[:, None], qh_cal[:, None], y_cal_arr[:, None], v_cal[:, None],
        ql_test[:, None], qh_test[:, None], y_test_arr[:, None], v_test[:, None],
        horizon=horizon, alpha=alpha, gamma=gamma, window_size=window_size, alpha_bounds=alpha_bounds,
        es_raw_test=es_raw_arr[:, None] if es_raw_arr is not None else None,
        scale_gamma_by_horizon=scale_gamma_by_horizon, s_cal=sc_2d, s_test=st_2d,
        tail_mode=tail_mode, cal_end_idx=cal_end_idx, test_end_idx=test_end_idx,
    )
    lt, ut, elt, ert, alt, art = lt2[:, 0], ut2[:, 0], el2[:, 0], er2[:, 0], al2[:, 0], ar2[:, 0]
    es_cal = esc2[:, 0] if esc2 is not None else None
    pre_inv_test, pre_neg_es_test = pinv2[:, 0], pneg2[:, 0]
    alpha_min = float(alpha_bounds[0])
    em = v_test & np.isfinite(ql_test) & np.isfinite(qh_test) & np.isfinite(y_test_arr) & np.isfinite(lt) & np.isfinite(ut)
    if np.any(em):
        inv_cnt, inv_rate = float(np.sum(pre_inv_test[em])), float(np.mean(pre_inv_test[em]))
        at_fl = float(np.mean(((alt <= alpha_min + 1e-12) | (art <= alpha_min + 1e-12))[em]))
        neg_es = float(np.mean(pre_neg_es_test[em & np.isfinite(es_raw_arr)])) if (es_raw_arr is not None and np.any(em & np.isfinite(es_raw_arr))) else 0.0
    else:
        inv_cnt = inv_rate = at_fl = neg_es = 0.0

    summary = _compute_summary(
        q_low=ql_test, q_high=qh_test, y_true=y_test_arr, lower_cal=lt, upper_cal=ut,
        eta_left=elt, eta_right=ert, alpha_left_traj=alt, alpha_right_traj=art, valid_mask=v_test,
        alpha=alpha, gamma=gamma, gamma_eff=gamma_eff, horizon=horizon, es_raw=es_raw_arr, es_cal=es_cal,
        extra={"inversion_count": inv_cnt, "inversion_rate_pre_fix": inv_rate, "neg_es_rate": neg_es, "frac_alpha_at_floor": at_fl},
    )
    return AsymmetricCQRACIResult(lt, ut, elt, ert, alt, art, es_cal, None, summary), pre_inv_test, pre_neg_es_test


def calibrate_series_asymmetric_cqr_aci(
    q_low_cal: np.ndarray, q_high_cal: np.ndarray, y_cal: np.ndarray,
    q_low_test: np.ndarray, q_high_test: np.ndarray, y_test: np.ndarray, *,
    horizon: int, alpha: float = 0.10, gamma: float = 0.005, window_size: int = 250,
    alpha_bounds: tuple[float, float] = (0.001, 0.499), es_raw_test: np.ndarray | None = None,
    valid_cal: np.ndarray | None = None, valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True, score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None, scale_test: np.ndarray | None = None, scale_floor: float = 1e-4,
    tail_mode: TailShiftMode = "flat",
    cal_end_idx: np.ndarray | None = None, test_end_idx: np.ndarray | None = None,
) -> AsymmetricCQRACIResult:
    """Calibrate one univariate 1D quantile forecast series with h-lagged asymmetric CQR+ACI."""
    return _calibrate_series_core(
        q_low_cal, q_high_cal, y_cal, q_low_test, q_high_test, y_test,
        horizon=horizon, alpha=alpha, gamma=gamma, window_size=window_size, alpha_bounds=alpha_bounds,
        es_raw_test=es_raw_test, valid_cal=valid_cal, valid_test=valid_test,
        scale_gamma_by_horizon=scale_gamma_by_horizon, score_scale_mode=score_scale_mode,
        scale_cal=scale_cal, scale_test=scale_test, scale_floor=scale_floor,
        tail_mode=tail_mode, cal_end_idx=cal_end_idx, test_end_idx=test_end_idx,
    )[0]


def _validate_panel_inputs(
    q_arr: np.ndarray, y_arr: np.ndarray, valid: np.ndarray | None, *, n_q: int, expected_nh: tuple[int, int] | None = None, valid_name: str = "valid"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q, y = np.asarray(q_arr, dtype=np.float64), np.asarray(y_arr, dtype=np.float64)
    if q.ndim != 4 or y.ndim != 3 or q.shape[-1] != n_q or y.shape != q.shape[:3]:
        raise ValueError(f"Expected q [T, N, H, {n_q}] and y [T, N, H], got {q.shape} and {y.shape}")
    if expected_nh is not None and q.shape[1:3] != expected_nh:
        raise ValueError(f"Panel dims {q.shape[1:3]} != expected {expected_nh}")
    v = np.ones(q.shape[:2], dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if v.shape != q.shape[:2]:
        raise ValueError(f"{valid_name} must have shape {q.shape[:2]}, got {v.shape}")
    return q, y, v


def _resolve_median_index(taus: tuple[float, ...]) -> int:
    tau_arr = np.asarray(taus, dtype=np.float64)
    med_m = np.flatnonzero(np.isclose(tau_arr, 0.50, rtol=0.0, atol=1e-9))
    return int(med_m[0]) if med_m.size > 0 else int(np.argmin(np.abs(tau_arr - 0.50)))


def _clamp_narrowed_bounds_around_median(
    q_raw: np.ndarray,
    idx_low: int,
    idx_high: int,
    med_idx: int,
    lower_t: np.ndarray,
    upper_t: np.ndarray,
    eta_left: np.ndarray,
    eta_right: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Prevent extreme negative-``eta`` narrowing from crossing past the median."""
    if not (idx_low < med_idx < idx_high):
        return lower_t, upper_t
    q_med = q_raw[..., med_idx]
    gap = max(float(eps), 0.0)
    l_ceil = np.where(q_raw[..., idx_low] <= (q_med - gap), q_med - gap, q_med)
    u_floor = np.where(q_raw[..., idx_high] >= (q_med + gap), q_med + gap, q_med)
    clamped_l = np.where(eta_left < 0.0, np.minimum(lower_t, l_ceil), lower_t)
    clamped_u = np.where(eta_right < 0.0, np.maximum(upper_t, u_floor), upper_t)
    return clamped_l, clamped_u


def _compress_interior_toward_median(
    quantiles_cal: np.ndarray, q_raw: np.ndarray, taus: tuple[float, ...],
    idx_low: int, idx_high: int, lower_t: np.ndarray, upper_t: np.ndarray,
    eta_left: np.ndarray, eta_right: np.ndarray, *, eps: float = 1e-6,
) -> None:
    """Monotone affine compression of interior quantiles toward q_0.50 when narrowing (eta < 0)."""
    med_idx = _resolve_median_index(taus)
    if not (idx_low < med_idx < idx_high):
        return
    eff_lower, eff_upper = _clamp_narrowed_bounds_around_median(
        q_raw, idx_low, idx_high, med_idx, lower_t, upper_t, eta_left, eta_right, eps=eps,
    )
    q_med = q_raw[..., med_idx]
    if med_idx > idx_low + 1:
        span_l = q_med - q_raw[..., idx_low]
        new_span_l = np.maximum(q_med - eff_lower, 0.0)
        frac_l = np.clip((q_med[..., None] - q_raw[..., idx_low + 1 : med_idx]) / np.maximum(span_l[..., None], 1e-12), 0.0, 1.0)
        comp_l = q_med[..., None] - new_span_l[..., None] * frac_l
        quantiles_cal[..., idx_low + 1 : med_idx] = np.where(
            (eta_left < 0.0)[..., None],
            np.where(span_l[..., None] > 1e-12, comp_l, q_med[..., None]),
            quantiles_cal[..., idx_low + 1 : med_idx],
        )
    if idx_high > med_idx + 1:
        span_r = q_raw[..., idx_high] - q_med
        new_span_r = np.maximum(eff_upper - q_med, 0.0)
        frac_r = np.clip((q_raw[..., med_idx + 1 : idx_high] - q_med[..., None]) / np.maximum(span_r[..., None], 1e-12), 0.0, 1.0)
        comp_r = q_med[..., None] + new_span_r[..., None] * frac_r
        quantiles_cal[..., med_idx + 1 : idx_high] = np.where(
            (eta_right < 0.0)[..., None],
            np.where(span_r[..., None] > 1e-12, comp_r, q_med[..., None]),
            quantiles_cal[..., med_idx + 1 : idx_high],
        )


def _apply_tail_calibration_shifts(
    q_raw: np.ndarray, taus: tuple[float, ...], idx_low: int, idx_high: int,
    eta_left: np.ndarray, eta_right: np.ndarray, *, alpha: float, tail_mode: TailShiftMode = "flat",
    eps: float = 1e-6,
) -> np.ndarray:
    quantiles_cal = q_raw.copy()
    med_idx = _resolve_median_index(taus)
    raw_lower_t, raw_upper_t = q_raw[..., idx_low] - eta_left, q_raw[..., idx_high] + eta_right
    lower_t, upper_t = _clamp_narrowed_bounds_around_median(
        q_raw, idx_low, idx_high, med_idx, raw_lower_t, raw_upper_t, eta_left, eta_right, eps=eps,
    )
    eff_eta_l = q_raw[..., idx_low] - lower_t
    eff_eta_r = upper_t - q_raw[..., idx_high]
    if tail_mode == "flat":
        tau_arr = np.asarray(taus, dtype=np.float64)
        quantiles_cal[..., tau_arr <= (alpha / 2.0 + 1e-9)] -= eff_eta_l[..., None]
        quantiles_cal[..., tau_arr >= (1.0 - alpha / 2.0 - 1e-9)] += eff_eta_r[..., None]
        _compress_interior_toward_median(quantiles_cal, q_raw, taus, idx_low, idx_high, lower_t, upper_t, eff_eta_l, eff_eta_r, eps=eps)
        return quantiles_cal
    quantiles_cal[..., idx_low], quantiles_cal[..., idx_high] = lower_t, upper_t
    if tail_mode in ("endpoint_only", "left_tail_smooth"):
        if tail_mode == "left_tail_smooth":
            tau_low, denom = float(taus[idx_low]), max(float(taus[idx_low]), 1e-8)
            tau_left = np.asarray(taus[: idx_low + 1], dtype=np.float64)
            w_left = np.where(eff_eta_l[..., None] >= 0.0, 1.0 + 0.35 * ((tau_low - tau_left) / denom), tau_left / denom)
            quantiles_cal[..., : idx_low + 1] = q_raw[..., : idx_low + 1] - w_left * eff_eta_l[..., None]
        if idx_low > 0:
            quantiles_cal[..., :idx_low] = np.minimum(quantiles_cal[..., :idx_low], lower_t[..., None])
        if idx_high + 1 < q_raw.shape[-1]:
            quantiles_cal[..., idx_high + 1 :] = np.maximum(q_raw[..., idx_high + 1 :], upper_t[..., None])
        _compress_interior_toward_median(quantiles_cal, q_raw, taus, idx_low, idx_high, lower_t, upper_t, eff_eta_l, eff_eta_r, eps=eps)
        return quantiles_cal
    med_m = np.flatnonzero(np.isclose(np.asarray(taus, dtype=np.float64), 0.50, rtol=0.0, atol=1e-9))
    q_med = q_raw[..., int(med_m[0])] if med_m.size > 0 else 0.5 * (q_raw[..., idx_low] + q_raw[..., idx_high])
    if idx_low > 0:
        gap_l = np.maximum(q_raw[..., idx_low : idx_low + 1] - q_raw[..., :idx_low], 0.0)
        ratio_l = np.clip((q_med - lower_t) / np.maximum(q_med - q_raw[..., idx_low], 1e-6), 0.25, 4.0)
        quantiles_cal[..., :idx_low] = lower_t[..., None] - ratio_l[..., None] * gap_l
    if idx_high + 1 < q_raw.shape[-1]:
        gap_r = np.maximum(q_raw[..., idx_high + 1 :] - q_raw[..., idx_high : idx_high + 1], 0.0)
        ratio_r = np.clip((upper_t - q_med) / np.maximum(q_raw[..., idx_high] - q_med, 1e-6), 0.25, 4.0)
        quantiles_cal[..., idx_high + 1 :] = upper_t[..., None] + ratio_r[..., None] * gap_r
    _compress_interior_toward_median(quantiles_cal, q_raw, taus, idx_low, idx_high, lower_t, upper_t, eff_eta_l, eff_eta_r, eps=eps)
    return quantiles_cal


def _finalize_panel_result(
    *, q_test_arr: np.ndarray, y_test_arr: np.ndarray, v_test: np.ndarray, taus: tuple[float, ...],
    idx_low: int, idx_high: int, alpha: float, gamma: float, lower_cal: np.ndarray, upper_cal: np.ndarray,
    eta_left: np.ndarray, eta_right: np.ndarray, alpha_left_traj: np.ndarray, alpha_right_traj: np.ndarray,
    es_raw_panel: np.ndarray, es_cal: np.ndarray, gamma_eff: float | None = None, alpha_min: float = 0.001,
    rearrange_quantiles: bool = True, pre_fix_inversion_mask: np.ndarray | None = None,
    pre_guard_neg_es_mask: np.ndarray | None = None, tail_mode: TailShiftMode = "flat",
    pool_shrink_lambda: float | None = None, non_overlapping_blocks: bool | None = None,
) -> AsymmetricCQRACIResult:
    t_test, n_tickers, n_horizons, _ = q_test_arr.shape
    valid_3d = np.broadcast_to(v_test[:, :, None], (t_test, n_tickers, n_horizons))
    em = valid_3d & np.isfinite(q_test_arr[..., idx_low]) & np.isfinite(q_test_arr[..., idx_high]) & np.isfinite(y_test_arr) & np.isfinite(lower_cal) & np.isfinite(upper_cal)
    if np.any(em):
        inv_arr = np.asarray(pre_fix_inversion_mask, dtype=bool) if pre_fix_inversion_mask is not None else (lower_cal > upper_cal)
        inv_rate = float(np.mean(inv_arr[em]))
        es_m = em & np.isfinite(es_cal)
        neg_es = float(np.mean((np.asarray(pre_guard_neg_es_mask, dtype=bool) if pre_guard_neg_es_mask is not None else (es_cal <= 0.0))[es_m])) if np.any(es_m) else 0.0
        at_fl = float(np.mean(((alpha_left_traj <= float(alpha_min) + 1e-12) | (alpha_right_traj <= float(alpha_min) + 1e-12))[em]))
    else:
        inv_rate = neg_es = at_fl = 0.0

    quantiles_cal = _apply_tail_calibration_shifts(q_test_arr, taus, idx_low, idx_high, eta_left, eta_right, alpha=alpha, tail_mode=tail_mode)
    if rearrange_quantiles:
        quantiles_cal = np.sort(quantiles_cal, axis=-1)
        lower_cal, upper_cal = quantiles_cal[..., idx_low].copy(), quantiles_cal[..., idx_high].copy()
        es_cal = _trapezoidal_left_tail_es(quantiles_cal, taus, beta=alpha / 2.0)
        eta_left = np.where(lower_cal != (q_test_arr[..., idx_low] - eta_left), q_test_arr[..., idx_low] - lower_cal, eta_left)
        eta_right = np.where(upper_cal != (q_test_arr[..., idx_high] + eta_right), upper_cal - q_test_arr[..., idx_high], eta_right)

    extra_d: dict[str, float] = {"n_tickers": float(n_tickers), "n_horizons": float(n_horizons), "inversion_rate_pre_fix": inv_rate, "neg_es_rate": neg_es, "frac_alpha_at_floor": at_fl}
    if pool_shrink_lambda is not None:
        extra_d["pool_shrink_lambda"] = float(pool_shrink_lambda)
    if non_overlapping_blocks is not None:
        extra_d["non_overlapping_blocks"] = float(bool(non_overlapping_blocks))
    q25_m = [i for i, t in enumerate(taus) if math.isclose(t, 0.25, rel_tol=0.0, abs_tol=1e-9)]
    q75_m = [i for i, t in enumerate(taus) if math.isclose(t, 0.75, rel_tol=0.0, abs_tol=1e-9)]
    if q25_m and q75_m:
        r25, r75, c25, c75 = q_test_arr[..., q25_m[0]], q_test_arr[..., q75_m[0]], quantiles_cal[..., q25_m[0]], quantiles_cal[..., q75_m[0]]
        im = valid_3d & np.isfinite(y_test_arr) & np.isfinite(r25) & np.isfinite(r75) & np.isfinite(c25) & np.isfinite(c75)
        extra_d["iqr_50_coverage_raw"] = float(np.mean((y_test_arr[im] >= r25[im]) & (y_test_arr[im] <= r75[im]))) if np.any(im) else 0.0
        extra_d["iqr_50_coverage_cal"] = float(np.mean((y_test_arr[im] >= c25[im]) & (y_test_arr[im] <= c75[im]))) if np.any(im) else 0.0
        extra_d["iqr_50_width_raw"] = float(np.mean(r75[im] - r25[im])) if np.any(im) else 0.0
        extra_d["iqr_50_width_cal"] = float(np.mean(c75[im] - c25[im])) if np.any(im) else 0.0

    summary = _compute_summary(
        q_low=q_test_arr[..., idx_low], q_high=q_test_arr[..., idx_high], y_true=y_test_arr, lower_cal=lower_cal, upper_cal=upper_cal,
        eta_left=eta_left, eta_right=eta_right, alpha_left_traj=alpha_left_traj, alpha_right_traj=alpha_right_traj, valid_mask=valid_3d,
        alpha=alpha, gamma=gamma, gamma_eff=gamma_eff, es_raw=es_raw_panel, es_cal=es_cal, extra=extra_d,
    )
    return AsymmetricCQRACIResult(lower_cal, upper_cal, eta_left, eta_right, alpha_left_traj, alpha_right_traj, es_cal, quantiles_cal, summary)


def calibrate_panel_raw_passthrough(
    test_preds: np.ndarray, test_targets: np.ndarray, *, quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10, test_valid_mask: np.ndarray | None = None,
) -> AsymmetricCQRACIResult:
    """Axis 4 C0 (Cal-0 Raw QR): zero conformal shift in the AsymmetricCQRACIResult contract."""
    taus = _validate_quantiles(quantiles)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    idx_low, idx_high = _find_quantile_index(taus, alpha / 2.0), _find_quantile_index(taus, 1.0 - alpha / 2.0)
    q_test_arr, y_test_arr, v_test = _validate_panel_inputs(test_preds, test_targets, test_valid_mask, n_q=len(taus), valid_name="test_valid_mask")
    shape_3d, es_raw = q_test_arr.shape[:3], _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)
    zeros, a_traj = np.zeros(shape_3d, dtype=np.float64), np.full(shape_3d, 0.5 * float(alpha), dtype=np.float64)
    return _finalize_panel_result(
        q_test_arr=q_test_arr, y_test_arr=y_test_arr, v_test=v_test, taus=taus, idx_low=idx_low, idx_high=idx_high,
        alpha=alpha, gamma=0.0, gamma_eff=0.0, rearrange_quantiles=False, lower_cal=q_test_arr[..., idx_low].copy(), upper_cal=q_test_arr[..., idx_high].copy(),
        eta_left=zeros, eta_right=zeros.copy(), alpha_left_traj=a_traj, alpha_right_traj=a_traj.copy(), es_raw_panel=es_raw, es_cal=es_raw.copy(), tail_mode="flat",
    )


def calibrate_panel_static_split_cqr(
    val_preds: np.ndarray, val_targets: np.ndarray, test_preds: np.ndarray, test_targets: np.ndarray, *,
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10,
    val_valid_mask: np.ndarray | None = None, test_valid_mask: np.ndarray | None = None,
    score_scale_mode: ScoreScaleMode = "none", scale_cal: np.ndarray | None = None,
    scale_test: np.ndarray | None = None, scale_floor: float = 1e-4, tail_mode: TailShiftMode = "flat",
    pool_shrink_lambda: float = 0.0, non_overlapping_blocks: bool = False,
) -> AsymmetricCQRACIResult:
    """Axis 4 C1 (Cal-1 Static Split-CQR, Romano et al. 2019 Eq. 9-11) with optional panel shrinkage."""
    lam, taus = _validate_modes(score_scale_mode, scale_floor, tail_mode, pool_shrink_lambda), _validate_quantiles(quantiles)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    idx_low, idx_high = _find_quantile_index(taus, alpha / 2.0), _find_quantile_index(taus, 1.0 - alpha / 2.0)
    q_test_arr, y_test_arr, v_test = _validate_panel_inputs(test_preds, test_targets, test_valid_mask, n_q=len(taus), valid_name="test_valid_mask")
    t_test, n_tickers, n_horizons, n_q = q_test_arr.shape
    q_val_arr, y_val_arr, v_val = _validate_panel_inputs(val_preds, val_targets, val_valid_mask, n_q=n_q, expected_nh=(n_tickers, n_horizons), valid_name="val_valid_mask")
    s_val_3d, s_test_3d = _resolve_panel_scales(q_val_arr, q_test_arr, idx_low, idx_high, score_scale_mode, scale_cal, scale_test, scale_floor)

    es_raw, alpha_tail = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0), 0.5 * float(alpha)
    eta_l_stat, eta_r_stat = np.zeros((n_tickers, n_horizons), dtype=np.float64), np.zeros((n_tickers, n_horizons), dtype=np.float64)
    for h_idx in range(n_horizons):
        stride = (h_idx + 1) if non_overlapping_blocks else 1
        pool_l: list[np.ndarray] = []
        pool_r: list[np.ndarray] = []
        for k in range(n_tickers):
            el, er = q_val_arr[:, k, h_idx, idx_low] - y_val_arr[:, k, h_idx], y_val_arr[:, k, h_idx] - q_val_arr[:, k, h_idx, idx_high]
            if s_val_3d is not None:
                el, er = el / s_val_3d[:, k, h_idx], er / s_val_3d[:, k, h_idx]
            vk = v_val[:, k] & np.isfinite(el) & np.isfinite(er)
            if np.any(vk):
                elk, erk = el[vk][::stride], er[vk][::stride]
                eta_l_stat[k, h_idx], eta_r_stat[k, h_idx] = finite_sample_conformal_quantile(elk, alpha_tail), finite_sample_conformal_quantile(erk, alpha_tail)
                if lam > 0.0:
                    pool_l.append(elk)
                    pool_r.append(erk)
        if lam > 0.0 and pool_l:
            eta_l_stat[:, h_idx] = (1.0 - lam) * eta_l_stat[:, h_idx] + lam * finite_sample_conformal_quantile(np.concatenate(pool_l), alpha_tail)
            eta_r_stat[:, h_idx] = (1.0 - lam) * eta_r_stat[:, h_idx] + lam * finite_sample_conformal_quantile(np.concatenate(pool_r), alpha_tail)

    eta_left = (s_test_3d * eta_l_stat[None, :, :]) if s_test_3d is not None else np.broadcast_to(eta_l_stat[None, :, :], (t_test, n_tickers, n_horizons)).copy()
    eta_right = (s_test_3d * eta_r_stat[None, :, :]) if s_test_3d is not None else np.broadcast_to(eta_r_stat[None, :, :], (t_test, n_tickers, n_horizons)).copy()
    lower_cal, upper_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64), np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    pre_inv, pre_neg_es = np.zeros((t_test, n_tickers, n_horizons), dtype=bool), np.zeros((t_test, n_tickers, n_horizons), dtype=bool)

    es_coef = _left_tail_es_shift_coef(tail_mode, taus, idx_low)
    med_idx = _resolve_median_index(taus)
    use_med_guard = idx_low < med_idx < idx_high
    for t in range(t_test):
        for k in range(n_tickers):
            for h_idx in range(n_horizons):
                qm_tk = float(q_test_arr[t, k, h_idx, med_idx]) if use_med_guard else None
                lower_cal[t, k, h_idx], upper_cal[t, k, h_idx], eta_left[t, k, h_idx], pre_inv[t, k, h_idx], pre_neg_es[t, k, h_idx] = _guard_and_bound_point(
                    float(q_test_arr[t, k, h_idx, idx_low]), float(q_test_arr[t, k, h_idx, idx_high]),
                    float(eta_left[t, k, h_idx]), float(eta_right[t, k, h_idx]), float(es_raw[t, k, h_idx]),
                    tail_mode=tail_mode, es_shift_coef=es_coef, q_med_r=qm_tk,
                )

    a_traj = np.full((t_test, n_tickers, n_horizons), alpha_tail, dtype=np.float64)
    return _finalize_panel_result(
        q_test_arr=q_test_arr, y_test_arr=y_test_arr, v_test=v_test, taus=taus, idx_low=idx_low, idx_high=idx_high,
        alpha=alpha, gamma=0.0, gamma_eff=0.0, rearrange_quantiles=True,
        pre_fix_inversion_mask=pre_inv, pre_guard_neg_es_mask=pre_neg_es,
        lower_cal=lower_cal, upper_cal=upper_cal, eta_left=eta_left, eta_right=eta_right,
        alpha_left_traj=a_traj, alpha_right_traj=a_traj.copy(), es_raw_panel=es_raw, es_cal=es_raw + eta_left,
        tail_mode=tail_mode, pool_shrink_lambda=lam, non_overlapping_blocks=bool(non_overlapping_blocks),
    )


def calibrate_panel_asymmetric_cqr_aci(
    q_cal: np.ndarray, y_cal: np.ndarray, q_test: np.ndarray, y_test: np.ndarray, *,
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10, gamma: float = 0.005,
    window_size: int = 250, alpha_bounds: tuple[float, float] = (0.001, 0.499),
    valid_cal: np.ndarray | None = None, valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True, score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None, scale_test: np.ndarray | None = None,
    scale_floor: float = 1e-4, tail_mode: TailShiftMode = "flat",
    pool_shrink_lambda: float = 0.0, non_overlapping_blocks: bool = False,
    cal_end_idx: np.ndarray | None = None, test_end_idx: np.ndarray | None = None,
) -> AsymmetricCQRACIResult:
    """Calibrate a panel ``[T, N, H, Q]`` with causal h-lagged Asymmetric CQR+ACI and optional panel shrinkage."""
    lam, taus = _validate_modes(score_scale_mode, scale_floor, tail_mode, pool_shrink_lambda), _validate_quantiles(quantiles)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    idx_low, idx_high = _find_quantile_index(taus, alpha / 2.0), _find_quantile_index(taus, 1.0 - alpha / 2.0)
    q_test_arr, y_test_arr, v_test = _validate_panel_inputs(q_test, y_test, valid_test, n_q=len(taus), valid_name="valid_test")
    t_test, n_tickers, n_horizons, n_q = q_test_arr.shape
    q_cal_arr, y_cal_arr, v_cal = _validate_panel_inputs(q_cal, y_cal, valid_cal, n_q=n_q, expected_nh=(n_tickers, n_horizons), valid_name="valid_cal")
    s_cal_3d, s_test_3d = _resolve_panel_scales(q_cal_arr, q_test_arr, idx_low, idx_high, score_scale_mode, scale_cal, scale_test, scale_floor)
    es_coef = _left_tail_es_shift_coef(tail_mode, taus, idx_low)
    med_idx = _resolve_median_index(taus)
    use_med_guard = idx_low < med_idx < idx_high

    es_raw, shape_3d = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0), (t_test, n_tickers, n_horizons)
    lower_cal, upper_cal = np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64)
    eta_left, eta_right = np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64)
    alpha_l, alpha_r, es_cal = np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64)
    pre_inv, pre_neg_es = np.zeros(shape_3d, dtype=bool), np.zeros(shape_3d, dtype=bool)
    gamma_effs: list[float] = []

    for h_idx in range(n_horizons):
        lt, ut, el, er, al, ar, esc, pinv, pneg, geff = _calibrate_panel_horizon_core(
            q_cal_arr[:, :, h_idx, idx_low], q_cal_arr[:, :, h_idx, idx_high], y_cal_arr[:, :, h_idx], v_cal,
            q_test_arr[:, :, h_idx, idx_low], q_test_arr[:, :, h_idx, idx_high], y_test_arr[:, :, h_idx], v_test,
            horizon=h_idx + 1, alpha=alpha, gamma=gamma, window_size=window_size, alpha_bounds=alpha_bounds,
            es_raw_test=es_raw[:, :, h_idx], scale_gamma_by_horizon=scale_gamma_by_horizon,
            s_cal=s_cal_3d[:, :, h_idx] if s_cal_3d is not None else None,
            s_test=s_test_3d[:, :, h_idx] if s_test_3d is not None else None,
            pool_shrink_lambda=lam, non_overlapping_blocks=bool(non_overlapping_blocks),
            tail_mode=tail_mode, es_shift_coef=es_coef,
            cal_end_idx=cal_end_idx, test_end_idx=test_end_idx,
            q_med_cal=q_cal_arr[:, :, h_idx, med_idx] if use_med_guard else None,
            q_med_test=q_test_arr[:, :, h_idx, med_idx] if use_med_guard else None,
        )
        assert esc is not None
        lower_cal[:, :, h_idx], upper_cal[:, :, h_idx], eta_left[:, :, h_idx], eta_right[:, :, h_idx] = lt, ut, el, er
        alpha_l[:, :, h_idx], alpha_r[:, :, h_idx], es_cal[:, :, h_idx], pre_inv[:, :, h_idx], pre_neg_es[:, :, h_idx] = al, ar, esc, pinv, pneg
        gamma_effs.append(geff)

    return _finalize_panel_result(
        q_test_arr=q_test_arr, y_test_arr=y_test_arr, v_test=v_test, taus=taus, idx_low=idx_low, idx_high=idx_high,
        alpha=alpha, gamma=gamma, gamma_eff=float(np.mean(gamma_effs)), alpha_min=float(alpha_bounds[0]),
        rearrange_quantiles=True, pre_fix_inversion_mask=pre_inv, pre_guard_neg_es_mask=pre_neg_es,
        lower_cal=lower_cal, upper_cal=upper_cal, eta_left=eta_left, eta_right=eta_right,
        alpha_left_traj=alpha_l, alpha_right_traj=alpha_r, es_raw_panel=es_raw, es_cal=es_cal,
        tail_mode=tail_mode, pool_shrink_lambda=lam, non_overlapping_blocks=bool(non_overlapping_blocks),
    )


def evaluate_aci_gamma_grid(
    q_cal: np.ndarray, y_cal: np.ndarray, q_test: np.ndarray, y_test: np.ndarray, *,
    gammas: Sequence[float] = (0.0, 0.002, 0.005, 0.01), **cal_kwargs: Any,
) -> dict[str, dict[str, float]]:
    """Evaluate Asymmetric CQR+ACI across an ACI learning-rate ``gamma`` ablation grid."""
    g_vals = [float(g) for g in gammas]
    if not g_vals or any((not np.isfinite(g)) or g < 0.0 for g in g_vals):
        raise ValueError(f"gammas must be a non-empty sequence of finite non-negative floats, got {gammas}")
    kw, y_te = {k: v for k, v in cal_kwargs.items() if k != "gamma"}, np.asarray(y_test, dtype=np.float64)
    v_te_raw = kw.get("valid_test")
    out: dict[str, dict[str, float]] = {}
    for g in g_vals:
        res = calibrate_panel_asymmetric_cqr_aci(q_cal, y_cal, q_test, y_test, gamma=g, **kw)
        vm = np.ones(res.lower_cal.shape[:2], dtype=bool) if v_te_raw is None else np.asarray(v_te_raw, dtype=bool)
        mask = np.broadcast_to(vm[:, :, None], res.lower_cal.shape) & np.isfinite(res.lower_cal) & np.isfinite(res.upper_cal) & np.isfinite(y_te)
        widths = (res.upper_cal - res.lower_cal)[mask]
        out[str(g)] = {
            "gamma": g, "empirical_coverage": float(res.summary["picp_cal"]), "mean_width": float(res.summary["mpiw_cal"]),
            "width_std": float(np.std(widths)) if widths.size > 0 else 0.0,
            "es_cal_mean": float(res.summary.get("mean_es_cal", 0.0)), "inversion_rate_pre_fix": float(res.summary["inversion_rate_pre_fix"]),
        }
    return out
