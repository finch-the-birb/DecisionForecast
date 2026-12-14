"""Per-ticker, fold-isolated, h-lagged Asymmetric CQR + Online ACI calibrator.

Grounded in [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5] and [models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)].
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.models.quantile_losses import STAGE1_QUANTILES

CALIBRATION_MODES: frozenset[str] = frozenset({"raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"})
ScoreScaleMode = Literal["none", "spread", "sigma"]
_SCORE_SCALE_MODES: frozenset[str] = frozenset({"none", "spread", "sigma"})
TailShiftMode = Literal["flat", "proportional", "endpoint_only"]
_TAIL_SHIFT_MODES: frozenset[str] = frozenset({"flat", "proportional", "endpoint_only"})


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


def _guard_negative_eta_left(eta_l: float, q_low_raw: float, es_raw: float | None) -> float:
    if not np.isfinite(eta_l) or not np.isfinite(q_low_raw):
        return eta_l
    lower_ceil = -1e-4
    min_eta, needs_guard = q_low_raw - lower_ceil, (q_low_raw - eta_l) > lower_ceil
    if es_raw is not None and np.isfinite(es_raw):
        es_floor = min(es_raw, max(1e-4, 0.05 * es_raw)) if es_raw > 0.0 else 1e-4
        min_eta = max(min_eta, es_floor - es_raw)
        if (es_raw + eta_l) < es_floor:
            needs_guard = True
    return max(eta_l, min_eta) if needs_guard else eta_l


def _validate_modes(score_scale_mode: str, scale_floor: float, tail_mode: str = "flat") -> None:
    if score_scale_mode not in _SCORE_SCALE_MODES:
        raise ValueError(f"Unsupported score_scale_mode {score_scale_mode!r}")
    if not np.isfinite(scale_floor) or float(scale_floor) <= 0.0:
        raise ValueError(f"scale_floor must be finite and > 0, got {scale_floor}")
    if tail_mode not in _TAIL_SHIFT_MODES:
        raise ValueError(f"Unsupported tail_mode {tail_mode!r}")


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


def _calibrate_series_core(
    q_low_cal: np.ndarray, q_high_cal: np.ndarray, y_cal: np.ndarray,
    q_low_test: np.ndarray, q_high_test: np.ndarray, y_test: np.ndarray, *,
    horizon: int, alpha: float = 0.10, gamma: float = 0.005, window_size: int = 250,
    alpha_bounds: tuple[float, float] = (0.001, 0.499), es_raw_test: np.ndarray | None = None,
    valid_cal: np.ndarray | None = None, valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True, score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None, scale_test: np.ndarray | None = None, scale_floor: float = 1e-4,
) -> tuple[AsymmetricCQRACIResult, np.ndarray, np.ndarray]:
    alpha_min, alpha_max = float(alpha_bounds[0]), float(alpha_bounds[1])
    if horizon < 1 or not (0.0 < alpha < 1.0) or gamma < 0.0 or window_size < 1 or not (0.0 < alpha_min <= alpha_max < 1.0):
        raise ValueError("Invalid calibration hyperparameters")
    _validate_modes(score_scale_mode, scale_floor)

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

    t_total = t_cal + t_test
    ql_all, qh_all = np.concatenate((ql_cal, ql_test)), np.concatenate((qh_cal, qh_test))
    y_all, v_all = np.concatenate((y_cal_arr, y_test_arr)), np.concatenate((v_cal, v_test))

    s_all: np.ndarray | None = None
    if score_scale_mode != "none":
        use_sig = score_scale_mode == "sigma" and scale_cal is not None and scale_test is not None
        s_all = np.concatenate((
            _resolve_1d_scale(qh_cal, ql_cal, scale_cal, t_len=t_cal, name="scale_cal", use_sigma=use_sig, scale_floor=scale_floor),
            _resolve_1d_scale(qh_test, ql_test, scale_test, t_len=t_test, name="scale_test", use_sigma=use_sig, scale_floor=scale_floor),
        ))
        e_left_all, e_right_all = (ql_all - y_all) / s_all, (y_all - qh_all) / s_all
    else:
        e_left_all, e_right_all = ql_all - y_all, y_all - qh_all
    valid_score = v_all & np.isfinite(e_left_all) & np.isfinite(e_right_all)

    lower_all, upper_all = np.empty(t_total, dtype=np.float64), np.empty(t_total, dtype=np.float64)
    eta_left_all, eta_right_all = np.empty(t_total, dtype=np.float64), np.empty(t_total, dtype=np.float64)
    alpha_left_all, alpha_right_all = np.empty(t_total, dtype=np.float64), np.empty(t_total, dtype=np.float64)
    pre_inv_test, pre_neg_es_test = np.zeros(t_test, dtype=bool), np.zeros(t_test, dtype=bool)

    gamma_eff = float(gamma) / float(horizon) if scale_gamma_by_horizon else float(gamma)
    target_tail = 0.5 * float(alpha)
    a_left = a_right = float(np.clip(target_tail, alpha_min, alpha_max))

    for g in range(t_total):
        lag = g - horizon
        if gamma_eff > 0.0 and lag >= 0 and valid_score[lag]:
            ll, ul, yl = lower_all[lag], upper_all[lag], y_all[lag]
            if np.isfinite(ll) and np.isfinite(ul) and np.isfinite(yl):
                a_left = float(np.clip(a_left + gamma_eff * (target_tail - (1.0 if yl < ll else 0.0)), alpha_min, alpha_max))
                a_right = float(np.clip(a_right + gamma_eff * (target_tail - (1.0 if yl > ul else 0.0)), alpha_min, alpha_max))
        if lag >= 0:
            ws = max(0, lag - window_size + 1)
            wm = valid_score[ws : lag + 1]
            if np.any(wm):
                eta_l = finite_sample_conformal_quantile(e_left_all[ws : lag + 1][wm], a_left)
                eta_r = finite_sample_conformal_quantile(e_right_all[ws : lag + 1][wm], a_right)
                if s_all is not None:
                    eta_l, eta_r = eta_l * float(s_all[g]), eta_r * float(s_all[g])
            else:
                eta_l = eta_r = 0.0
        else:
            eta_l = eta_r = 0.0

        if g >= t_cal:
            ti = g - t_cal
            rl0, ru0 = ql_all[g] - eta_l, qh_all[g] + eta_r
            if np.isfinite(rl0) and np.isfinite(ru0) and rl0 > ru0:
                pre_inv_test[ti] = True
            es_g: float | None = None
            if es_raw_arr is not None:
                es_g = float(es_raw_arr[ti])
                if np.isfinite(es_g) and np.isfinite(eta_l) and (es_g + eta_l <= 0.0):
                    pre_neg_es_test[ti] = True
            eta_l = _guard_negative_eta_left(eta_l, float(ql_all[g]), es_g)

        rl, ru = ql_all[g] - eta_l, qh_all[g] + eta_r
        if np.isfinite(rl) and np.isfinite(ru) and rl > ru:
            lower_all[g] = upper_all[g] = 0.5 * (rl + ru)
        else:
            lower_all[g], upper_all[g] = rl, ru
        eta_left_all[g], eta_right_all[g], alpha_left_all[g], alpha_right_all[g] = eta_l, eta_r, a_left, a_right

    lt, ut = lower_all[t_cal:], upper_all[t_cal:]
    elt, ert = eta_left_all[t_cal:], eta_right_all[t_cal:]
    alt, art = alpha_left_all[t_cal:], alpha_right_all[t_cal:]
    es_cal = es_raw_arr + elt if es_raw_arr is not None else None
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
) -> AsymmetricCQRACIResult:
    """Calibrate one univariate 1D quantile forecast series with h-lagged asymmetric CQR+ACI."""
    return _calibrate_series_core(
        q_low_cal, q_high_cal, y_cal, q_low_test, q_high_test, y_test,
        horizon=horizon, alpha=alpha, gamma=gamma, window_size=window_size, alpha_bounds=alpha_bounds,
        es_raw_test=es_raw_test, valid_cal=valid_cal, valid_test=valid_test,
        scale_gamma_by_horizon=scale_gamma_by_horizon, score_scale_mode=score_scale_mode,
        scale_cal=scale_cal, scale_test=scale_test, scale_floor=scale_floor,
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


def _apply_tail_calibration_shifts(
    q_raw: np.ndarray, taus: tuple[float, ...], idx_low: int, idx_high: int,
    eta_left: np.ndarray, eta_right: np.ndarray, *, alpha: float, tail_mode: TailShiftMode = "flat",
) -> np.ndarray:
    quantiles_cal = q_raw.copy()
    if tail_mode == "flat":
        tau_arr = np.asarray(taus, dtype=np.float64)
        quantiles_cal[..., tau_arr <= (alpha / 2.0 + 1e-9)] -= eta_left[..., None]
        quantiles_cal[..., tau_arr >= (1.0 - alpha / 2.0 - 1e-9)] += eta_right[..., None]
        return quantiles_cal
    lower_t, upper_t = q_raw[..., idx_low] - eta_left, q_raw[..., idx_high] + eta_right
    quantiles_cal[..., idx_low], quantiles_cal[..., idx_high] = lower_t, upper_t
    if tail_mode == "endpoint_only":
        if idx_low > 0:
            quantiles_cal[..., :idx_low] = np.minimum(q_raw[..., :idx_low], lower_t[..., None])
        if idx_high + 1 < q_raw.shape[-1]:
            quantiles_cal[..., idx_high + 1 :] = np.maximum(q_raw[..., idx_high + 1 :], upper_t[..., None])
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
    return quantiles_cal


def _finalize_panel_result(
    *, q_test_arr: np.ndarray, y_test_arr: np.ndarray, v_test: np.ndarray, taus: tuple[float, ...],
    idx_low: int, idx_high: int, alpha: float, gamma: float, lower_cal: np.ndarray, upper_cal: np.ndarray,
    eta_left: np.ndarray, eta_right: np.ndarray, alpha_left_traj: np.ndarray, alpha_right_traj: np.ndarray,
    es_raw_panel: np.ndarray, es_cal: np.ndarray, gamma_eff: float | None = None, alpha_min: float = 0.001,
    rearrange_quantiles: bool = True, pre_fix_inversion_mask: np.ndarray | None = None,
    pre_guard_neg_es_mask: np.ndarray | None = None, tail_mode: TailShiftMode = "flat",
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

    summary = _compute_summary(
        q_low=q_test_arr[..., idx_low], q_high=q_test_arr[..., idx_high], y_true=y_test_arr,
        lower_cal=lower_cal, upper_cal=upper_cal, eta_left=eta_left, eta_right=eta_right,
        alpha_left_traj=alpha_left_traj, alpha_right_traj=alpha_right_traj, valid_mask=valid_3d,
        alpha=alpha, gamma=gamma, gamma_eff=gamma_eff, es_raw=es_raw_panel, es_cal=es_cal,
        extra={"n_tickers": float(n_tickers), "n_horizons": float(n_horizons), "inversion_rate_pre_fix": inv_rate, "neg_es_rate": neg_es, "frac_alpha_at_floor": at_fl},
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
    shape_3d = q_test_arr.shape[:3]
    es_raw = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)
    zeros = np.zeros(shape_3d, dtype=np.float64)
    a_traj = np.full(shape_3d, 0.5 * float(alpha), dtype=np.float64)
    return _finalize_panel_result(
        q_test_arr=q_test_arr, y_test_arr=y_test_arr, v_test=v_test, taus=taus, idx_low=idx_low, idx_high=idx_high,
        alpha=alpha, gamma=0.0, gamma_eff=0.0, rearrange_quantiles=False,
        lower_cal=q_test_arr[..., idx_low].copy(), upper_cal=q_test_arr[..., idx_high].copy(),
        eta_left=zeros, eta_right=zeros.copy(), alpha_left_traj=a_traj, alpha_right_traj=a_traj.copy(),
        es_raw_panel=es_raw, es_cal=es_raw.copy(), tail_mode="flat",
    )


def calibrate_panel_static_split_cqr(
    val_preds: np.ndarray, val_targets: np.ndarray, test_preds: np.ndarray, test_targets: np.ndarray, *,
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10,
    val_valid_mask: np.ndarray | None = None, test_valid_mask: np.ndarray | None = None,
    score_scale_mode: ScoreScaleMode = "none", scale_cal: np.ndarray | None = None,
    scale_test: np.ndarray | None = None, scale_floor: float = 1e-4, tail_mode: TailShiftMode = "flat",
) -> AsymmetricCQRACIResult:
    """Axis 4 C1 (Cal-1 Static Split-CQR, Romano et al. 2019 Eq. 9-11)."""
    _validate_modes(score_scale_mode, scale_floor, tail_mode)
    taus = _validate_quantiles(quantiles)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    idx_low, idx_high = _find_quantile_index(taus, alpha / 2.0), _find_quantile_index(taus, 1.0 - alpha / 2.0)
    q_test_arr, y_test_arr, v_test = _validate_panel_inputs(test_preds, test_targets, test_valid_mask, n_q=len(taus), valid_name="test_valid_mask")
    t_test, n_tickers, n_horizons, n_q = q_test_arr.shape
    q_val_arr, y_val_arr, v_val = _validate_panel_inputs(val_preds, val_targets, val_valid_mask, n_q=n_q, expected_nh=(n_tickers, n_horizons), valid_name="val_valid_mask")
    t_val = int(q_val_arr.shape[0])

    sc_3d = _broadcast_panel_scale(scale_cal, t_len=t_val, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_cal")
    st_3d = _broadcast_panel_scale(scale_test, t_len=t_test, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_test")
    s_val_3d = s_test_3d = None
    if score_scale_mode != "none":
        if score_scale_mode == "sigma" and sc_3d is not None and st_3d is not None:
            s_val_3d, s_test_3d = _clip_positive_scale(sc_3d, scale_floor), _clip_positive_scale(st_3d, scale_floor)
        else:
            s_val_3d = _clip_positive_scale(q_val_arr[..., idx_high] - q_val_arr[..., idx_low], scale_floor)
            s_test_3d = _clip_positive_scale(q_test_arr[..., idx_high] - q_test_arr[..., idx_low], scale_floor)

    es_raw = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)
    alpha_tail = 0.5 * float(alpha)
    eta_l_stat, eta_r_stat = np.zeros((n_tickers, n_horizons), dtype=np.float64), np.zeros((n_tickers, n_horizons), dtype=np.float64)
    for k in range(n_tickers):
        for h_idx in range(n_horizons):
            el = q_val_arr[:, k, h_idx, idx_low] - y_val_arr[:, k, h_idx]
            er = y_val_arr[:, k, h_idx] - q_val_arr[:, k, h_idx, idx_high]
            if s_val_3d is not None:
                el, er = el / s_val_3d[:, k, h_idx], er / s_val_3d[:, k, h_idx]
            vk = v_val[:, k] & np.isfinite(el) & np.isfinite(er)
            if np.any(vk):
                eta_l_stat[k, h_idx] = finite_sample_conformal_quantile(el[vk], alpha_tail)
                eta_r_stat[k, h_idx] = finite_sample_conformal_quantile(er[vk], alpha_tail)

    eta_left = (s_test_3d * eta_l_stat[None, :, :]) if s_test_3d is not None else np.broadcast_to(eta_l_stat[None, :, :], (t_test, n_tickers, n_horizons)).copy()
    eta_right = (s_test_3d * eta_r_stat[None, :, :]) if s_test_3d is not None else np.broadcast_to(eta_r_stat[None, :, :], (t_test, n_tickers, n_horizons)).copy()
    lower_cal, upper_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64), np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    pre_inv, pre_neg_es = np.zeros((t_test, n_tickers, n_horizons), dtype=bool), np.zeros((t_test, n_tickers, n_horizons), dtype=bool)

    for t in range(t_test):
        for k in range(n_tickers):
            for h_idx in range(n_horizons):
                ql_r, qh_r = float(q_test_arr[t, k, h_idx, idx_low]), float(q_test_arr[t, k, h_idx, idx_high])
                el, er, es_g = float(eta_left[t, k, h_idx]), float(eta_right[t, k, h_idx]), float(es_raw[t, k, h_idx])
                if np.isfinite(ql_r - el) and np.isfinite(qh_r + er) and (ql_r - el) > (qh_r + er):
                    pre_inv[t, k, h_idx] = True
                if np.isfinite(es_g) and np.isfinite(el) and (es_g + el <= 0.0):
                    pre_neg_es[t, k, h_idx] = True
                el = _guard_negative_eta_left(el, ql_r, es_g)
                eta_left[t, k, h_idx] = el
                rl, ru = ql_r - el, qh_r + er
                if np.isfinite(rl) and np.isfinite(ru) and rl > ru:
                    lower_cal[t, k, h_idx] = upper_cal[t, k, h_idx] = 0.5 * (rl + ru)
                else:
                    lower_cal[t, k, h_idx], upper_cal[t, k, h_idx] = rl, ru

    a_traj = np.full((t_test, n_tickers, n_horizons), alpha_tail, dtype=np.float64)
    return _finalize_panel_result(
        q_test_arr=q_test_arr, y_test_arr=y_test_arr, v_test=v_test, taus=taus, idx_low=idx_low, idx_high=idx_high,
        alpha=alpha, gamma=0.0, gamma_eff=0.0, rearrange_quantiles=True,
        pre_fix_inversion_mask=pre_inv, pre_guard_neg_es_mask=pre_neg_es,
        lower_cal=lower_cal, upper_cal=upper_cal, eta_left=eta_left, eta_right=eta_right,
        alpha_left_traj=a_traj, alpha_right_traj=a_traj.copy(), es_raw_panel=es_raw, es_cal=es_raw + eta_left, tail_mode=tail_mode,
    )


def calibrate_panel_asymmetric_cqr_aci(
    q_cal: np.ndarray, y_cal: np.ndarray, q_test: np.ndarray, y_test: np.ndarray, *,
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10, gamma: float = 0.005,
    window_size: int = 250, alpha_bounds: tuple[float, float] = (0.001, 0.499),
    valid_cal: np.ndarray | None = None, valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True, score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None, scale_test: np.ndarray | None = None,
    scale_floor: float = 1e-4, tail_mode: TailShiftMode = "flat",
) -> AsymmetricCQRACIResult:
    """Calibrate a panel ``[T, N, H, Q]`` independently per ticker ``k`` and horizon ``h``."""
    _validate_modes(score_scale_mode, scale_floor, tail_mode)
    taus = _validate_quantiles(quantiles)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    idx_low, idx_high = _find_quantile_index(taus, alpha / 2.0), _find_quantile_index(taus, 1.0 - alpha / 2.0)
    q_test_arr, y_test_arr, v_test = _validate_panel_inputs(q_test, y_test, valid_test, n_q=len(taus), valid_name="valid_test")
    t_test, n_tickers, n_horizons, n_q = q_test_arr.shape
    q_cal_arr, y_cal_arr, v_cal = _validate_panel_inputs(q_cal, y_cal, valid_cal, n_q=n_q, expected_nh=(n_tickers, n_horizons), valid_name="valid_cal")
    t_cal = int(q_cal_arr.shape[0])

    sc_3d = _broadcast_panel_scale(scale_cal, t_len=t_cal, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_cal")
    st_3d = _broadcast_panel_scale(scale_test, t_len=t_test, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_test")
    es_raw = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)
    shape_3d = (t_test, n_tickers, n_horizons)
    lower_cal, upper_cal = np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64)
    eta_left, eta_right = np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64)
    alpha_l, alpha_r = np.empty(shape_3d, dtype=np.float64), np.empty(shape_3d, dtype=np.float64)
    es_cal = np.empty(shape_3d, dtype=np.float64)
    pre_inv, pre_neg_es = np.zeros(shape_3d, dtype=bool), np.zeros(shape_3d, dtype=bool)

    for k in range(n_tickers):
        for h_idx in range(n_horizons):
            res_kh, inv_kh, neg_kh = _calibrate_series_core(
                q_cal_arr[:, k, h_idx, idx_low], q_cal_arr[:, k, h_idx, idx_high], y_cal_arr[:, k, h_idx],
                q_test_arr[:, k, h_idx, idx_low], q_test_arr[:, k, h_idx, idx_high], y_test_arr[:, k, h_idx],
                horizon=h_idx + 1, alpha=alpha, gamma=gamma, window_size=window_size, alpha_bounds=alpha_bounds,
                es_raw_test=es_raw[:, k, h_idx], valid_cal=v_cal[:, k], valid_test=v_test[:, k],
                scale_gamma_by_horizon=scale_gamma_by_horizon, score_scale_mode=score_scale_mode,
                scale_cal=sc_3d[:, k, h_idx] if sc_3d is not None else None,
                scale_test=st_3d[:, k, h_idx] if st_3d is not None else None,
                scale_floor=scale_floor,
            )
            assert res_kh.es_cal is not None
            lower_cal[:, k, h_idx], upper_cal[:, k, h_idx] = res_kh.lower_cal, res_kh.upper_cal
            eta_left[:, k, h_idx], eta_right[:, k, h_idx] = res_kh.eta_left, res_kh.eta_right
            alpha_l[:, k, h_idx], alpha_r[:, k, h_idx], es_cal[:, k, h_idx] = res_kh.alpha_left_traj, res_kh.alpha_right_traj, res_kh.es_cal
            pre_inv[:, k, h_idx], pre_neg_es[:, k, h_idx] = inv_kh, neg_kh

    gamma_eff_panel = float(np.mean([float(gamma) / float(h + 1) if scale_gamma_by_horizon else float(gamma) for h in range(n_horizons)]))
    return _finalize_panel_result(
        q_test_arr=q_test_arr, y_test_arr=y_test_arr, v_test=v_test, taus=taus, idx_low=idx_low, idx_high=idx_high,
        alpha=alpha, gamma=gamma, gamma_eff=gamma_eff_panel, alpha_min=float(alpha_bounds[0]),
        rearrange_quantiles=True, pre_fix_inversion_mask=pre_inv, pre_guard_neg_es_mask=pre_neg_es,
        lower_cal=lower_cal, upper_cal=upper_cal, eta_left=eta_left, eta_right=eta_right,
        alpha_left_traj=alpha_l, alpha_right_traj=alpha_r, es_raw_panel=es_raw, es_cal=es_cal, tail_mode=tail_mode,
    )
