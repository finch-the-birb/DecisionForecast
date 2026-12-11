"""Per-ticker, fold-isolated, h-lagged Asymmetric CQR + Online ACI calibrator.

Grounded in:
- [Romano_2019_CQR.pdf | p. 4-5, 18 | Eq. (9)-(11), Lemma 2] (CQR conformity scores and
  finite-sample inflated empirical quantile)
- [Gibbs_Candes_2021_ACI.pdf | p. 3 | Eq. (2)] (Online ACI adaptive miscoverage update)
- [Articles/text/Драфт_отчета_v6.md | Sec. 3.1, 4.1-4.2] (Separate left/right tails,
  h-lagged window M=250, zero cross-ticker pooling, ES_cal = ES_raw + eta_left, MPIW_cal)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.models.quantile_losses import STAGE1_QUANTILES

CALIBRATION_MODES: frozenset[str] = frozenset(
    {"raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"}
)
ScoreScaleMode = Literal["none", "spread", "sigma"]
_SCORE_SCALE_MODES: frozenset[str] = frozenset({"none", "spread", "sigma"})
TailShiftMode = Literal["flat", "proportional", "endpoint_only"]
_TAIL_SHIFT_MODES: frozenset[str] = frozenset({"flat", "proportional", "endpoint_only"})


@dataclass(frozen=True)
class AsymmetricCQRACIResult:
    """Outputs and diagnostics from asymmetric h-lagged CQR + Online ACI calibration."""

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
    """Compute non-parametric finite-sample empirical quantile of 1D residuals.

    Evaluates order statistic corresponding to level
        min(1.0, ceil((1 - alpha_tail) * (M + 1)) / M)
    over the M finite entries of ``scores`` [Romano_2019_CQR.pdf | p. 5, 18].
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape {arr.shape}")
    if not np.isfinite(alpha_tail) or not (0.0 <= float(alpha_tail) <= 1.0):
        raise ValueError(f"alpha_tail must lie in [0, 1], got {alpha_tail}")

    finite = arr[np.isfinite(arr)]
    m = int(finite.size)
    if m == 0:
        raise ValueError("scores must contain at least one finite value")

    k_raw = math.ceil((1.0 - float(alpha_tail)) * (m + 1))
    level = min(1.0, k_raw / m)
    if level <= 0.0:
        order_idx = 0
    elif level >= 1.0:
        order_idx = m - 1
    else:
        order_idx = min(m, max(1, k_raw)) - 1

    return float(np.partition(finite, order_idx)[order_idx])


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    taus = tuple(float(q) for q in quantiles)
    if len(taus) == 0:
        raise ValueError("quantiles must be non-empty")
    for idx, tau in enumerate(taus):
        if not np.isfinite(tau) or not (0.0 < tau < 1.0):
            raise ValueError(f"Each quantile must lie in (0, 1), got {tau}")
        if idx > 0 and tau <= taus[idx - 1]:
            raise ValueError(f"quantiles must be strictly increasing, got {taus}")
    return taus


def _find_quantile_index(taus: tuple[float, ...], target: float) -> int:
    for idx, tau in enumerate(taus):
        if math.isclose(tau, target, rel_tol=0.0, abs_tol=1e-9):
            return idx
    raise ValueError(f"Target quantile {target} not found in quantiles {taus}")


def _trapezoidal_left_tail_es(
    q_preds: np.ndarray,
    taus: tuple[float, ...],
    beta: float,
) -> np.ndarray:
    """Composite trapezoidal Expected Shortfall magnitude ES_beta [Драфт_отчета_v6 | Sec. 3.1]."""
    tau_arr = np.asarray(taus, dtype=np.float64)
    tail_idx = np.nonzero(tau_arr <= beta + 1e-9)[0]
    if tail_idx.size == 0:
        raise ValueError(f"No quantiles <= beta={beta} in {taus}")

    q_tail = np.asarray(q_preds[..., tail_idx], dtype=np.float64)  # [..., m]
    t_tail = tau_arr[tail_idx]
    integral = t_tail[0] * q_tail[..., 0]
    if tail_idx.size > 1:
        dt = np.diff(t_tail)  # [m - 1]
        mid = 0.5 * (q_tail[..., :-1] + q_tail[..., 1:])
        integral = integral + np.sum(mid * dt, axis=-1)
    return -integral / float(beta)


def _compute_summary(
    *,
    q_low: np.ndarray,
    q_high: np.ndarray,
    y_true: np.ndarray,
    lower_cal: np.ndarray,
    upper_cal: np.ndarray,
    eta_left: np.ndarray,
    eta_right: np.ndarray,
    alpha_left_traj: np.ndarray,
    alpha_right_traj: np.ndarray,
    valid_mask: np.ndarray,
    alpha: float,
    gamma: float,
    gamma_eff: float | None = None,
    horizon: int | None = None,
    es_raw: np.ndarray | None = None,
    es_cal: np.ndarray | None = None,
    extra: dict[str, float] | None = None,
) -> dict[str, float]:
    mask = (
        valid_mask
        & np.isfinite(q_low)
        & np.isfinite(q_high)
        & np.isfinite(y_true)
        & np.isfinite(lower_cal)
        & np.isfinite(upper_cal)
    )
    eff_gamma = float(gamma if gamma_eff is None else gamma_eff)
    n_valid = int(np.sum(mask))
    if n_valid == 0:
        summary: dict[str, float] = {
            "picp_raw": 0.0,
            "picp_cal": 0.0,
            "left_miscoverage_raw": 0.0,
            "right_miscoverage_raw": 0.0,
            "left_miscoverage_cal": 0.0,
            "right_miscoverage_cal": 0.0,
            "mpiw_raw": 0.0,
            "mpiw_cal": 0.0,
            "mean_eta_left": 0.0,
            "mean_eta_right": 0.0,
            "mean_alpha_left": float(alpha / 2.0),
            "mean_alpha_right": float(alpha / 2.0),
            "alpha_target": float(alpha),
            "gamma": float(gamma),
            "gamma_eff": eff_gamma,
            "n_valid_test": 0.0,
        }
    else:
        ql = q_low[mask]
        qh = q_high[mask]
        yt = y_true[mask]
        lc = lower_cal[mask]
        uc = upper_cal[mask]
        el = eta_left[mask]
        er = eta_right[mask]
        al = alpha_left_traj[mask]
        ar = alpha_right_traj[mask]

        summary = {
            "picp_raw": float(np.mean((yt >= ql) & (yt <= qh))),
            "picp_cal": float(np.mean((yt >= lc) & (yt <= uc))),
            "left_miscoverage_raw": float(np.mean(yt < ql)),
            "right_miscoverage_raw": float(np.mean(yt > qh)),
            "left_miscoverage_cal": float(np.mean(yt < lc)),
            "right_miscoverage_cal": float(np.mean(yt > uc)),
            "mpiw_raw": float(np.mean(qh - ql)),
            "mpiw_cal": float(np.mean(uc - lc)),
            "mean_eta_left": float(np.mean(el)),
            "mean_eta_right": float(np.mean(er)),
            "mean_alpha_left": float(np.mean(al)),
            "mean_alpha_right": float(np.mean(ar)),
            "alpha_target": float(alpha),
            "gamma": float(gamma),
            "gamma_eff": eff_gamma,
            "n_valid_test": float(n_valid),
        }

    if horizon is not None:
        summary["horizon"] = float(horizon)
    if es_raw is not None and es_cal is not None:
        es_mask = mask & np.isfinite(es_raw) & np.isfinite(es_cal)
        summary["mean_es_raw"] = float(np.mean(es_raw[es_mask])) if np.any(es_mask) else 0.0
        summary["mean_es_cal"] = float(np.mean(es_cal[es_mask])) if np.any(es_mask) else 0.0
    if extra:
        summary.update(extra)
    return summary


def _guard_negative_eta_left(
    eta_l: float,
    q_low_raw: float,
    es_raw: float | None,
) -> float:
    """Clamp extreme negative eta_left so calibrated VaR and ES remain in Patton Eq. (6) domain."""
    if not np.isfinite(eta_l) or not np.isfinite(q_low_raw):
        return eta_l
    lower_ceil = -1e-4
    min_eta = q_low_raw - lower_ceil
    needs_guard = (q_low_raw - eta_l) > lower_ceil
    if es_raw is not None and np.isfinite(es_raw):
        es_floor = min(es_raw, max(1e-4, 0.05 * es_raw)) if es_raw > 0.0 else 1e-4
        min_eta = max(min_eta, es_floor - es_raw)
        if (es_raw + eta_l) < es_floor:
            needs_guard = True
    return max(eta_l, min_eta) if needs_guard else eta_l


def _validate_score_scale_args(score_scale_mode: str, scale_floor: float) -> None:
    if score_scale_mode not in _SCORE_SCALE_MODES:
        raise ValueError(
            f"Unsupported score_scale_mode {score_scale_mode!r}; expected one of {sorted(_SCORE_SCALE_MODES)}"
        )
    if not np.isfinite(scale_floor) or float(scale_floor) <= 0.0:
        raise ValueError(f"scale_floor must be finite and > 0, got {scale_floor}")


def _validate_tail_mode(tail_mode: str) -> None:
    if tail_mode not in _TAIL_SHIFT_MODES:
        raise ValueError(
            f"Unsupported tail_mode {tail_mode!r}; expected one of {sorted(_TAIL_SHIFT_MODES)}"
        )


def _clip_positive_scale(arr: np.ndarray, scale_floor: float) -> np.ndarray:
    floor = float(scale_floor)
    return np.where(np.isfinite(arr), np.maximum(arr, floor), floor)


def _resolve_1d_scale(
    qh: np.ndarray,
    ql: np.ndarray,
    scale_arr: np.ndarray | None,
    *,
    t_len: int,
    name: str,
    use_sigma: bool,
    scale_floor: float,
) -> np.ndarray:
    if scale_arr is not None:
        arr = np.asarray(scale_arr, dtype=np.float64)
        if arr.shape != (t_len,):
            raise ValueError(f"{name} must have shape ({t_len},), got {arr.shape}")
        if use_sigma:
            return _clip_positive_scale(arr, scale_floor)
    return _clip_positive_scale(qh - ql, scale_floor)


def _broadcast_panel_scale(
    scale: np.ndarray | None,
    *,
    t_len: int,
    n_tickers: int,
    n_horizons: int,
    name: str,
) -> np.ndarray | None:
    if scale is None:
        return None
    arr = np.asarray(scale, dtype=np.float64)
    if arr.shape == (t_len,):
        return np.broadcast_to(arr[:, None, None], (t_len, n_tickers, n_horizons))
    if arr.shape == (t_len, n_tickers):
        return np.broadcast_to(arr[:, :, None], (t_len, n_tickers, n_horizons))
    if arr.shape == (t_len, n_tickers, n_horizons):
        return arr
    raise ValueError(
        f"{name} must have shape ({t_len},), ({t_len}, {n_tickers}), or ({t_len}, {n_tickers}, {n_horizons}), got {arr.shape}"
    )


def _calibrate_series_core(
    q_low_cal: np.ndarray,
    q_high_cal: np.ndarray,
    y_cal: np.ndarray,
    q_low_test: np.ndarray,
    q_high_test: np.ndarray,
    y_test: np.ndarray,
    *,
    horizon: int,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window_size: int = 250,
    alpha_bounds: tuple[float, float] = (0.001, 0.499),
    es_raw_test: np.ndarray | None = None,
    valid_cal: np.ndarray | None = None,
    valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True,
    score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None,
    scale_test: np.ndarray | None = None,
    scale_floor: float = 1e-4,
) -> tuple[AsymmetricCQRACIResult, np.ndarray, np.ndarray]:
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    alpha_min, alpha_max = float(alpha_bounds[0]), float(alpha_bounds[1])
    if not (0.0 < alpha_min <= alpha_max < 1.0):
        raise ValueError(f"alpha_bounds must satisfy 0 < min <= max < 1, got {alpha_bounds}")
    _validate_score_scale_args(score_scale_mode, scale_floor)

    ql_cal = np.asarray(q_low_cal, dtype=np.float64)
    qh_cal = np.asarray(q_high_cal, dtype=np.float64)
    y_cal_arr = np.asarray(y_cal, dtype=np.float64)
    ql_test = np.asarray(q_low_test, dtype=np.float64)
    qh_test = np.asarray(q_high_test, dtype=np.float64)
    y_test_arr = np.asarray(y_test, dtype=np.float64)

    if not (ql_cal.ndim == qh_cal.ndim == y_cal_arr.ndim == 1):
        raise ValueError("Calibration inputs q_low_cal, q_high_cal, y_cal must be 1D")
    if not (ql_test.ndim == qh_test.ndim == y_test_arr.ndim == 1):
        raise ValueError("Test inputs q_low_test, q_high_test, y_test must be 1D")

    t_cal = int(y_cal_arr.shape[0])
    t_test = int(y_test_arr.shape[0])
    if ql_cal.shape[0] != t_cal or qh_cal.shape[0] != t_cal:
        raise ValueError("q_low_cal, q_high_cal, y_cal must have identical length")
    if ql_test.shape[0] != t_test or qh_test.shape[0] != t_test:
        raise ValueError("q_low_test, q_high_test, y_test must have identical length")

    if valid_cal is None:
        v_cal = np.ones(t_cal, dtype=bool)
    else:
        v_cal = np.asarray(valid_cal, dtype=bool)
        if v_cal.shape != (t_cal,):
            raise ValueError(f"valid_cal must have shape ({t_cal},), got {v_cal.shape}")

    if valid_test is None:
        v_test = np.ones(t_test, dtype=bool)
    else:
        v_test = np.asarray(valid_test, dtype=bool)
        if v_test.shape != (t_test,):
            raise ValueError(f"valid_test must have shape ({t_test},), got {v_test.shape}")

    es_raw_arr: np.ndarray | None = None
    if es_raw_test is not None:
        es_raw_arr = np.asarray(es_raw_test, dtype=np.float64)
        if es_raw_arr.shape != (t_test,):
            raise ValueError(f"es_raw_test must have shape ({t_test},), got {es_raw_arr.shape}")

    t_total = t_cal + t_test
    ql_all = np.concatenate((ql_cal, ql_test))  # [T_total]
    qh_all = np.concatenate((qh_cal, qh_test))  # [T_total]
    y_all = np.concatenate((y_cal_arr, y_test_arr))  # [T_total]
    v_all = np.concatenate((v_cal, v_test))  # [T_total]

    # Precomputed pointwise conformity scores; index i is only read at g >= i + horizon.
    s_all: np.ndarray | None = None
    if score_scale_mode != "none":
        use_sigma = (
            score_scale_mode == "sigma"
            and scale_cal is not None
            and scale_test is not None
        )
        s_cal = _resolve_1d_scale(
            qh_cal,
            ql_cal,
            scale_cal,
            t_len=t_cal,
            name="scale_cal",
            use_sigma=use_sigma,
            scale_floor=scale_floor,
        )
        s_test = _resolve_1d_scale(
            qh_test,
            ql_test,
            scale_test,
            t_len=t_test,
            name="scale_test",
            use_sigma=use_sigma,
            scale_floor=scale_floor,
        )
        s_all = np.concatenate((s_cal, s_test))
        e_left_all = (ql_all - y_all) / s_all  # [T_total]
        e_right_all = (y_all - qh_all) / s_all  # [T_total]
    else:
        e_left_all = ql_all - y_all  # [T_total]
        e_right_all = y_all - qh_all  # [T_total]
    valid_score = v_all & np.isfinite(e_left_all) & np.isfinite(e_right_all)

    lower_all = np.empty(t_total, dtype=np.float64)
    upper_all = np.empty(t_total, dtype=np.float64)
    eta_left_all = np.empty(t_total, dtype=np.float64)
    eta_right_all = np.empty(t_total, dtype=np.float64)
    alpha_left_all = np.empty(t_total, dtype=np.float64)
    alpha_right_all = np.empty(t_total, dtype=np.float64)
    pre_fix_inversion_test = np.zeros(t_test, dtype=bool)
    pre_guard_neg_es_test = np.zeros(t_test, dtype=bool)

    gamma_eff = float(gamma) / float(horizon) if scale_gamma_by_horizon else float(gamma)
    alpha_tail_target = 0.5 * float(alpha)
    alpha_left = float(np.clip(alpha_tail_target, alpha_min, alpha_max))
    alpha_right = float(np.clip(alpha_tail_target, alpha_min, alpha_max))

    for g in range(t_total):
        lag_idx = g - horizon
        if gamma_eff > 0.0 and lag_idx >= 0 and valid_score[lag_idx]:
            l_lag = lower_all[lag_idx]
            u_lag = upper_all[lag_idx]
            y_lag = y_all[lag_idx]
            if np.isfinite(l_lag) and np.isfinite(u_lag) and np.isfinite(y_lag):
                err_left = 1.0 if y_lag < l_lag else 0.0
                err_right = 1.0 if y_lag > u_lag else 0.0
                alpha_left = float(
                    np.clip(
                        alpha_left + gamma_eff * (alpha_tail_target - err_left),
                        alpha_min,
                        alpha_max,
                    )
                )
                alpha_right = float(
                    np.clip(
                        alpha_right + gamma_eff * (alpha_tail_target - err_right),
                        alpha_min,
                        alpha_max,
                    )
                )

        if lag_idx >= 0:
            win_start = max(0, lag_idx - window_size + 1)
            win_mask = valid_score[win_start : lag_idx + 1]
            if np.any(win_mask):
                buf_left = e_left_all[win_start : lag_idx + 1][win_mask]
                buf_right = e_right_all[win_start : lag_idx + 1][win_mask]
                eta_l = finite_sample_conformal_quantile(buf_left, alpha_left)
                eta_r = finite_sample_conformal_quantile(buf_right, alpha_right)
                if s_all is not None:
                    scale_g = float(s_all[g])
                    eta_l *= scale_g
                    eta_r *= scale_g
            else:
                eta_l = 0.0
                eta_r = 0.0
        else:
            eta_l = 0.0
            eta_r = 0.0

        raw_l_pre = ql_all[g] - eta_l
        raw_u_pre = qh_all[g] + eta_r
        if g >= t_cal:
            t_idx = g - t_cal
            if np.isfinite(raw_l_pre) and np.isfinite(raw_u_pre) and raw_l_pre > raw_u_pre:
                pre_fix_inversion_test[t_idx] = True
            es_raw_g: float | None = None
            if es_raw_arr is not None:
                es_raw_g = float(es_raw_arr[t_idx])
                if np.isfinite(es_raw_g) and np.isfinite(eta_l) and (es_raw_g + eta_l <= 0.0):
                    pre_guard_neg_es_test[t_idx] = True
            eta_l = _guard_negative_eta_left(eta_l, float(ql_all[g]), es_raw_g)

        raw_l = ql_all[g] - eta_l
        raw_u = qh_all[g] + eta_r
        if np.isfinite(raw_l) and np.isfinite(raw_u) and raw_l > raw_u:
            mid = 0.5 * (raw_l + raw_u)
            lower_all[g] = mid
            upper_all[g] = mid
        else:
            lower_all[g] = raw_l
            upper_all[g] = raw_u
        eta_left_all[g] = eta_l
        eta_right_all[g] = eta_r
        alpha_left_all[g] = alpha_left
        alpha_right_all[g] = alpha_right

    lower_test = lower_all[t_cal:]
    upper_test = upper_all[t_cal:]
    eta_left_test = eta_left_all[t_cal:]
    eta_right_test = eta_right_all[t_cal:]
    alpha_left_test = alpha_left_all[t_cal:]
    alpha_right_test = alpha_right_all[t_cal:]

    es_cal = es_raw_arr + eta_left_test if es_raw_arr is not None else None
    eval_mask = (
        v_test
        & np.isfinite(ql_test)
        & np.isfinite(qh_test)
        & np.isfinite(y_test_arr)
        & np.isfinite(lower_test)
        & np.isfinite(upper_test)
    )
    if np.any(eval_mask):
        inversion_count = float(np.sum(pre_fix_inversion_test[eval_mask]))
        inversion_rate_pre_fix = float(np.mean(pre_fix_inversion_test[eval_mask]))
        at_floor = (alpha_left_test <= alpha_min + 1e-12) | (
            alpha_right_test <= alpha_min + 1e-12
        )
        frac_alpha_at_floor = float(np.mean(at_floor[eval_mask]))
        if es_raw_arr is not None:
            es_eval_mask = eval_mask & np.isfinite(es_raw_arr)
            neg_es_rate = (
                float(np.mean(pre_guard_neg_es_test[es_eval_mask]))
                if np.any(es_eval_mask)
                else 0.0
            )
        else:
            neg_es_rate = 0.0
    else:
        inversion_count = 0.0
        inversion_rate_pre_fix = 0.0
        frac_alpha_at_floor = 0.0
        neg_es_rate = 0.0

    summary = _compute_summary(
        q_low=ql_test,
        q_high=qh_test,
        y_true=y_test_arr,
        lower_cal=lower_test,
        upper_cal=upper_test,
        eta_left=eta_left_test,
        eta_right=eta_right_test,
        alpha_left_traj=alpha_left_test,
        alpha_right_traj=alpha_right_test,
        valid_mask=v_test,
        alpha=alpha,
        gamma=gamma,
        gamma_eff=gamma_eff,
        horizon=horizon,
        es_raw=es_raw_arr,
        es_cal=es_cal,
        extra={
            "inversion_count": inversion_count,
            "inversion_rate_pre_fix": inversion_rate_pre_fix,
            "neg_es_rate": neg_es_rate,
            "frac_alpha_at_floor": frac_alpha_at_floor,
        },
    )

    result = AsymmetricCQRACIResult(
        lower_cal=lower_test,
        upper_cal=upper_test,
        eta_left=eta_left_test,
        eta_right=eta_right_test,
        alpha_left_traj=alpha_left_test,
        alpha_right_traj=alpha_right_test,
        es_cal=es_cal,
        quantiles_cal=None,
        summary=summary,
    )
    return result, pre_fix_inversion_test, pre_guard_neg_es_test


def calibrate_series_asymmetric_cqr_aci(
    q_low_cal: np.ndarray,
    q_high_cal: np.ndarray,
    y_cal: np.ndarray,
    q_low_test: np.ndarray,
    q_high_test: np.ndarray,
    y_test: np.ndarray,
    *,
    horizon: int,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window_size: int = 250,
    alpha_bounds: tuple[float, float] = (0.001, 0.499),
    es_raw_test: np.ndarray | None = None,
    valid_cal: np.ndarray | None = None,
    valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True,
    score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None,
    scale_test: np.ndarray | None = None,
    scale_floor: float = 1e-4,
) -> AsymmetricCQRACIResult:
    """Calibrate one univariate 1D quantile forecast series with h-lagged asymmetric CQR+ACI.

    All inputs are 1D aligned by forecast origin ``t``, where ``y[t]`` is the ``horizon``-step
    target realized at ``t + horizon``. At origin ``t``, only completed observations ``i <= t - h``
    enter the rolling window ``I_cal^(t, h) = {t - h - M + 1, ..., t - h}`` and the h-lagged
    Online ACI error update [Gibbs_Candes_2021_ACI.pdf | p. 3; Драфт_отчета_v6.md | Sec. 4.1].
    """
    result, _, _ = _calibrate_series_core(
        q_low_cal=q_low_cal,
        q_high_cal=q_high_cal,
        y_cal=y_cal,
        q_low_test=q_low_test,
        q_high_test=q_high_test,
        y_test=y_test,
        horizon=horizon,
        alpha=alpha,
        gamma=gamma,
        window_size=window_size,
        alpha_bounds=alpha_bounds,
        es_raw_test=es_raw_test,
        valid_cal=valid_cal,
        valid_test=valid_test,
        scale_gamma_by_horizon=scale_gamma_by_horizon,
        score_scale_mode=score_scale_mode,
        scale_cal=scale_cal,
        scale_test=scale_test,
        scale_floor=scale_floor,
    )
    return result


def _validate_test_panel_inputs(
    q_test: np.ndarray,
    y_test: np.ndarray,
    *,
    quantiles: Sequence[float],
    alpha: float,
    valid_test: np.ndarray | None,
    valid_test_name: str = "valid_test",
) -> tuple[tuple[float, ...], int, int, np.ndarray, np.ndarray, np.ndarray]:
    taus = _validate_quantiles(quantiles)
    n_q = len(taus)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    idx_low = _find_quantile_index(taus, alpha / 2.0)
    idx_high = _find_quantile_index(taus, 1.0 - alpha / 2.0)

    q_test_arr = np.asarray(q_test, dtype=np.float64)
    y_test_arr = np.asarray(y_test, dtype=np.float64)
    if q_test_arr.ndim != 4:
        raise ValueError(f"q_test must be 4D [T, N, H, Q], got {q_test_arr.shape}")
    if y_test_arr.ndim != 3:
        raise ValueError(f"y_test must be 3D [T, N, H], got {y_test_arr.shape}")

    t_test, n_tickers, n_horizons, q_dim_test = q_test_arr.shape
    if q_dim_test != n_q:
        raise ValueError(f"Expected Q={n_q} quantiles, got {q_dim_test}")
    if y_test_arr.shape != (t_test, n_tickers, n_horizons):
        raise ValueError(
            f"Expected y_test shape {(t_test, n_tickers, n_horizons)}, got {y_test_arr.shape}"
        )

    if valid_test is None:
        v_test = np.ones((t_test, n_tickers), dtype=bool)
    else:
        v_test = np.asarray(valid_test, dtype=bool)
        if v_test.shape != (t_test, n_tickers):
            raise ValueError(
                f"{valid_test_name} must have shape {(t_test, n_tickers)}, got {v_test.shape}"
            )

    return taus, idx_low, idx_high, q_test_arr, y_test_arr, v_test


def _validate_cal_panel_inputs(
    q_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    n_tickers: int,
    n_horizons: int,
    n_q: int,
    valid_cal: np.ndarray | None,
    valid_cal_name: str = "valid_cal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_cal_arr = np.asarray(q_cal, dtype=np.float64)
    y_cal_arr = np.asarray(y_cal, dtype=np.float64)
    if q_cal_arr.ndim != 4:
        raise ValueError(f"q_cal must be 4D [T, N, H, Q], got {q_cal_arr.shape}")
    if y_cal_arr.ndim != 3:
        raise ValueError(f"y_cal must be 3D [T, N, H], got {y_cal_arr.shape}")

    t_cal, n_tickers_c, n_horizons_c, q_dim_cal = q_cal_arr.shape
    if (n_tickers_c, n_horizons_c, q_dim_cal) != (n_tickers, n_horizons, n_q):
        raise ValueError(
            f"Mismatched panel shapes: q_cal {q_cal_arr.shape} vs expected (*, {n_tickers}, {n_horizons}, {n_q})"
        )
    if y_cal_arr.shape != (t_cal, n_tickers, n_horizons):
        raise ValueError(
            f"Expected y_cal shape {(t_cal, n_tickers, n_horizons)}, got {y_cal_arr.shape}"
        )

    if valid_cal is None:
        v_cal = np.ones((t_cal, n_tickers), dtype=bool)
    else:
        v_cal = np.asarray(valid_cal, dtype=bool)
        if v_cal.shape != (t_cal, n_tickers):
            raise ValueError(
                f"{valid_cal_name} must have shape {(t_cal, n_tickers)}, got {v_cal.shape}"
            )

    return q_cal_arr, y_cal_arr, v_cal


def _apply_tail_calibration_shifts(
    q_raw: np.ndarray,
    taus: tuple[float, ...],
    idx_low: int,
    idx_high: int,
    eta_left: np.ndarray,
    eta_right: np.ndarray,
    *,
    alpha: float,
    tail_mode: TailShiftMode = "flat",
) -> np.ndarray:
    """Apply quantile-localized conformal shifts to full quantile grid ``[..., Q]``.

    - ``"flat"``: legacy uniform translation of all ``tau <= alpha/2`` by ``-eta_left``
      and ``tau >= 1 - alpha/2`` by ``+eta_right``.
    - ``"endpoint_only"``: shifts ``idx_low`` and ``idx_high`` directly while keeping
      outer tail quantiles ``j < idx_low`` at ``min(q_raw[..., j], lower_target)`` and
      ``j > idx_high`` at ``max(q_raw[..., j], upper_target)``.
    - ``"proportional"``: scales outer tail gaps ``(q_low - q_j)`` and ``(q_j - q_high)``
      proportionally to the calibrated half-spread ratio relative to the median
      (grounded in [Liu_Luger_2026 | Eq. (10)] quantile scale dynamics).
    """
    _validate_tail_mode(tail_mode)
    quantiles_cal = q_raw.copy()
    if tail_mode == "flat":
        tau_arr = np.asarray(taus, dtype=np.float64)
        left_tail_mask = tau_arr <= (alpha / 2.0 + 1e-9)
        right_tail_mask = tau_arr >= (1.0 - alpha / 2.0 - 1e-9)
        quantiles_cal[..., left_tail_mask] -= eta_left[..., None]
        quantiles_cal[..., right_tail_mask] += eta_right[..., None]
        return quantiles_cal

    lower_target = q_raw[..., idx_low] - eta_left
    upper_target = q_raw[..., idx_high] + eta_right
    quantiles_cal[..., idx_low] = lower_target
    quantiles_cal[..., idx_high] = upper_target

    if tail_mode == "endpoint_only":
        if idx_low > 0:
            quantiles_cal[..., :idx_low] = np.minimum(
                q_raw[..., :idx_low], lower_target[..., None]
            )
        if idx_high + 1 < q_raw.shape[-1]:
            quantiles_cal[..., idx_high + 1 :] = np.maximum(
                q_raw[..., idx_high + 1 :], upper_target[..., None]
            )
        return quantiles_cal

    # tail_mode == "proportional"
    tau_arr = np.asarray(taus, dtype=np.float64)
    med_matches = np.flatnonzero(np.isclose(tau_arr, 0.50, rtol=0.0, atol=1e-9))
    if med_matches.size > 0:
        q_med = q_raw[..., int(med_matches[0])]
    else:
        q_med = 0.5 * (q_raw[..., idx_low] + q_raw[..., idx_high])

    if idx_low > 0:
        gap_left = np.maximum(
            q_raw[..., idx_low : idx_low + 1] - q_raw[..., :idx_low], 0.0
        )
        ratio_left = np.clip(
            (q_med - lower_target) / np.maximum(q_med - q_raw[..., idx_low], 1e-6),
            0.25,
            4.0,
        )
        quantiles_cal[..., :idx_low] = (
            lower_target[..., None] - ratio_left[..., None] * gap_left
        )
    if idx_high + 1 < q_raw.shape[-1]:
        gap_right = np.maximum(
            q_raw[..., idx_high + 1 :] - q_raw[..., idx_high : idx_high + 1], 0.0
        )
        ratio_right = np.clip(
            (upper_target - q_med) / np.maximum(q_raw[..., idx_high] - q_med, 1e-6),
            0.25,
            4.0,
        )
        quantiles_cal[..., idx_high + 1 :] = (
            upper_target[..., None] + ratio_right[..., None] * gap_right
        )
    return quantiles_cal


def _finalize_panel_result(
    *,
    q_test_arr: np.ndarray,
    y_test_arr: np.ndarray,
    v_test: np.ndarray,
    taus: tuple[float, ...],
    idx_low: int,
    idx_high: int,
    alpha: float,
    gamma: float,
    lower_cal: np.ndarray,
    upper_cal: np.ndarray,
    eta_left: np.ndarray,
    eta_right: np.ndarray,
    alpha_left_traj: np.ndarray,
    alpha_right_traj: np.ndarray,
    es_raw_panel: np.ndarray,
    es_cal: np.ndarray,
    gamma_eff: float | None = None,
    alpha_min: float = 0.001,
    rearrange_quantiles: bool = True,
    pre_fix_inversion_mask: np.ndarray | None = None,
    pre_guard_neg_es_mask: np.ndarray | None = None,
    tail_mode: TailShiftMode = "flat",
) -> AsymmetricCQRACIResult:
    t_test, n_tickers, n_horizons, _ = q_test_arr.shape
    valid_3d = np.broadcast_to(v_test[:, :, None], (t_test, n_tickers, n_horizons))
    eval_mask = (
        valid_3d
        & np.isfinite(q_test_arr[..., idx_low])
        & np.isfinite(q_test_arr[..., idx_high])
        & np.isfinite(y_test_arr)
        & np.isfinite(lower_cal)
        & np.isfinite(upper_cal)
    )
    if np.any(eval_mask):
        inv_arr = (
            np.asarray(pre_fix_inversion_mask, dtype=bool)
            if pre_fix_inversion_mask is not None
            else (lower_cal > upper_cal)
        )
        inversion_rate_pre_fix = float(np.mean(inv_arr[eval_mask]))
        es_diag_mask = eval_mask & np.isfinite(es_cal)
        if np.any(es_diag_mask):
            neg_es_arr = (
                np.asarray(pre_guard_neg_es_mask, dtype=bool)
                if pre_guard_neg_es_mask is not None
                else (es_cal <= 0.0)
            )
            neg_es_rate = float(np.mean(neg_es_arr[es_diag_mask]))
        else:
            neg_es_rate = 0.0
        at_floor = (alpha_left_traj <= float(alpha_min) + 1e-12) | (
            alpha_right_traj <= float(alpha_min) + 1e-12
        )
        frac_alpha_at_floor = float(np.mean(at_floor[eval_mask]))
    else:
        inversion_rate_pre_fix = 0.0
        neg_es_rate = 0.0
        frac_alpha_at_floor = 0.0

    quantiles_cal = _apply_tail_calibration_shifts(
        q_test_arr,
        taus,
        idx_low,
        idx_high,
        eta_left,
        eta_right,
        alpha=alpha,
        tail_mode=tail_mode,
    )

    if rearrange_quantiles:
        quantiles_cal = np.sort(quantiles_cal, axis=-1)
        lower_cal = quantiles_cal[..., idx_low].copy()
        upper_cal = quantiles_cal[..., idx_high].copy()
        es_cal = _trapezoidal_left_tail_es(quantiles_cal, taus, beta=alpha / 2.0)

        expected_lower = q_test_arr[..., idx_low] - eta_left
        changed_left = lower_cal != expected_lower
        if np.any(changed_left):
            eta_left = np.where(changed_left, q_test_arr[..., idx_low] - lower_cal, eta_left)

        expected_upper = q_test_arr[..., idx_high] + eta_right
        changed_right = upper_cal != expected_upper
        if np.any(changed_right):
            eta_right = np.where(changed_right, upper_cal - q_test_arr[..., idx_high], eta_right)

    summary = _compute_summary(
        q_low=q_test_arr[..., idx_low],
        q_high=q_test_arr[..., idx_high],
        y_true=y_test_arr,
        lower_cal=lower_cal,
        upper_cal=upper_cal,
        eta_left=eta_left,
        eta_right=eta_right,
        alpha_left_traj=alpha_left_traj,
        alpha_right_traj=alpha_right_traj,
        valid_mask=valid_3d,
        alpha=alpha,
        gamma=gamma,
        gamma_eff=gamma_eff,
        es_raw=es_raw_panel,
        es_cal=es_cal,
        extra={
            "n_tickers": float(n_tickers),
            "n_horizons": float(n_horizons),
            "inversion_rate_pre_fix": inversion_rate_pre_fix,
            "neg_es_rate": neg_es_rate,
            "frac_alpha_at_floor": frac_alpha_at_floor,
        },
    )

    return AsymmetricCQRACIResult(
        lower_cal=lower_cal,
        upper_cal=upper_cal,
        eta_left=eta_left,
        eta_right=eta_right,
        alpha_left_traj=alpha_left_traj,
        alpha_right_traj=alpha_right_traj,
        es_cal=es_cal,
        quantiles_cal=quantiles_cal,
        summary=summary,
    )


def calibrate_panel_raw_passthrough(
    test_preds: np.ndarray,
    test_targets: np.ndarray,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    test_valid_mask: np.ndarray | None = None,
) -> AsymmetricCQRACIResult:
    """Axis 4 C0 (Cal-0 Raw QR): zero conformal shift in the AsymmetricCQRACIResult contract."""
    taus, idx_low, idx_high, q_test_arr, y_test_arr, v_test = _validate_test_panel_inputs(
        test_preds,
        test_targets,
        quantiles=quantiles,
        alpha=alpha,
        valid_test=test_valid_mask,
        valid_test_name="test_valid_mask",
    )
    t_test, n_tickers, n_horizons, _ = q_test_arr.shape
    es_raw_panel = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)

    lower_cal = q_test_arr[..., idx_low].copy()
    upper_cal = q_test_arr[..., idx_high].copy()
    eta_left = np.zeros((t_test, n_tickers, n_horizons), dtype=np.float64)
    eta_right = np.zeros((t_test, n_tickers, n_horizons), dtype=np.float64)
    alpha_tail = 0.5 * float(alpha)
    alpha_left_traj = np.full((t_test, n_tickers, n_horizons), alpha_tail, dtype=np.float64)
    alpha_right_traj = np.full((t_test, n_tickers, n_horizons), alpha_tail, dtype=np.float64)
    es_cal = es_raw_panel.copy()

    return _finalize_panel_result(
        q_test_arr=q_test_arr,
        y_test_arr=y_test_arr,
        v_test=v_test,
        taus=taus,
        idx_low=idx_low,
        idx_high=idx_high,
        alpha=alpha,
        gamma=0.0,
        gamma_eff=0.0,
        rearrange_quantiles=False,
        lower_cal=lower_cal,
        upper_cal=upper_cal,
        eta_left=eta_left,
        eta_right=eta_right,
        alpha_left_traj=alpha_left_traj,
        alpha_right_traj=alpha_right_traj,
        es_raw_panel=es_raw_panel,
        es_cal=es_cal,
        tail_mode="flat",
    )


def calibrate_panel_static_split_cqr(
    val_preds: np.ndarray,
    val_targets: np.ndarray,
    test_preds: np.ndarray,
    test_targets: np.ndarray,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    val_valid_mask: np.ndarray | None = None,
    test_valid_mask: np.ndarray | None = None,
    score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None,
    scale_test: np.ndarray | None = None,
    scale_floor: float = 1e-4,
    tail_mode: TailShiftMode = "flat",
) -> AsymmetricCQRACIResult:
    """Axis 4 C1 (Cal-1 Static Split-CQR, Romano et al. 2019 Eq. 9-11).

    Fits static left/right conformal adjustments once on Val-2 per ticker ``k`` and horizon ``h``
    independently (zero cross-ticker pooling, zero Test leakage, zero online ACI adaptation) and
    applies them across Test dates with Patton Eq. (6) domain guards and quantile rearrangement.
    """
    _validate_score_scale_args(score_scale_mode, scale_floor)
    _validate_tail_mode(tail_mode)
    taus, idx_low, idx_high, q_test_arr, y_test_arr, v_test = _validate_test_panel_inputs(
        test_preds,
        test_targets,
        quantiles=quantiles,
        alpha=alpha,
        valid_test=test_valid_mask,
        valid_test_name="test_valid_mask",
    )
    t_test, n_tickers, n_horizons, n_q = q_test_arr.shape
    q_val_arr, y_val_arr, v_val = _validate_cal_panel_inputs(
        val_preds,
        val_targets,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        n_q=n_q,
        valid_cal=val_valid_mask,
        valid_cal_name="val_valid_mask",
    )
    t_val = int(q_val_arr.shape[0])

    scale_cal_3d = _broadcast_panel_scale(
        scale_cal, t_len=t_val, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_cal"
    )
    scale_test_3d = _broadcast_panel_scale(
        scale_test, t_len=t_test, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_test"
    )

    s_val_3d: np.ndarray | None = None
    s_test_3d: np.ndarray | None = None
    if score_scale_mode != "none":
        use_sigma = (
            score_scale_mode == "sigma"
            and scale_cal_3d is not None
            and scale_test_3d is not None
        )
        if use_sigma:
            assert scale_cal_3d is not None and scale_test_3d is not None
            s_val_3d = _clip_positive_scale(scale_cal_3d, scale_floor)
            s_test_3d = _clip_positive_scale(scale_test_3d, scale_floor)
        else:
            s_val_3d = _clip_positive_scale(
                q_val_arr[..., idx_high] - q_val_arr[..., idx_low], scale_floor
            )
            s_test_3d = _clip_positive_scale(
                q_test_arr[..., idx_high] - q_test_arr[..., idx_low], scale_floor
            )

    es_raw_panel = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)
    alpha_tail = 0.5 * float(alpha)

    eta_left_static = np.zeros((n_tickers, n_horizons), dtype=np.float64)
    eta_right_static = np.zeros((n_tickers, n_horizons), dtype=np.float64)

    for k in range(n_tickers):
        v_val_k = v_val[:, k]
        for h_idx in range(n_horizons):
            e_left_val = q_val_arr[:, k, h_idx, idx_low] - y_val_arr[:, k, h_idx]
            e_right_val = y_val_arr[:, k, h_idx] - q_val_arr[:, k, h_idx, idx_high]
            if s_val_3d is not None:
                e_left_val = e_left_val / s_val_3d[:, k, h_idx]
                e_right_val = e_right_val / s_val_3d[:, k, h_idx]
            valid_kh = v_val_k & np.isfinite(e_left_val) & np.isfinite(e_right_val)
            if np.any(valid_kh):
                eta_left_static[k, h_idx] = finite_sample_conformal_quantile(
                    e_left_val[valid_kh], alpha_tail
                )
                eta_right_static[k, h_idx] = finite_sample_conformal_quantile(
                    e_right_val[valid_kh], alpha_tail
                )

    if s_test_3d is not None:
        eta_left = s_test_3d * eta_left_static[None, :, :]
        eta_right = s_test_3d * eta_right_static[None, :, :]
    else:
        eta_left = np.broadcast_to(
            eta_left_static[None, :, :], (t_test, n_tickers, n_horizons)
        ).copy()
        eta_right = np.broadcast_to(
            eta_right_static[None, :, :], (t_test, n_tickers, n_horizons)
        ).copy()

    lower_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    upper_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    pre_fix_inversion_mask = np.zeros((t_test, n_tickers, n_horizons), dtype=bool)
    pre_guard_neg_es_mask = np.zeros((t_test, n_tickers, n_horizons), dtype=bool)

    for t in range(t_test):
        for k in range(n_tickers):
            for h_idx in range(n_horizons):
                q_low_raw = float(q_test_arr[t, k, h_idx, idx_low])
                q_high_raw = float(q_test_arr[t, k, h_idx, idx_high])
                eta_l = float(eta_left[t, k, h_idx])
                eta_r = float(eta_right[t, k, h_idx])
                raw_l_pre = q_low_raw - eta_l
                raw_u_pre = q_high_raw + eta_r
                if np.isfinite(raw_l_pre) and np.isfinite(raw_u_pre) and raw_l_pre > raw_u_pre:
                    pre_fix_inversion_mask[t, k, h_idx] = True
                es_raw_g = float(es_raw_panel[t, k, h_idx])
                if np.isfinite(es_raw_g) and np.isfinite(eta_l) and (es_raw_g + eta_l <= 0.0):
                    pre_guard_neg_es_mask[t, k, h_idx] = True
                eta_l = _guard_negative_eta_left(eta_l, q_low_raw, es_raw_g)
                eta_left[t, k, h_idx] = eta_l
                raw_l = q_low_raw - eta_l
                raw_u = q_high_raw + eta_r
                if np.isfinite(raw_l) and np.isfinite(raw_u) and raw_l > raw_u:
                    mid = 0.5 * (raw_l + raw_u)
                    lower_cal[t, k, h_idx] = mid
                    upper_cal[t, k, h_idx] = mid
                else:
                    lower_cal[t, k, h_idx] = raw_l
                    upper_cal[t, k, h_idx] = raw_u

    alpha_left_traj = np.full((t_test, n_tickers, n_horizons), alpha_tail, dtype=np.float64)
    alpha_right_traj = np.full((t_test, n_tickers, n_horizons), alpha_tail, dtype=np.float64)
    es_cal = es_raw_panel + eta_left

    return _finalize_panel_result(
        q_test_arr=q_test_arr,
        y_test_arr=y_test_arr,
        v_test=v_test,
        taus=taus,
        idx_low=idx_low,
        idx_high=idx_high,
        alpha=alpha,
        gamma=0.0,
        gamma_eff=0.0,
        rearrange_quantiles=True,
        pre_fix_inversion_mask=pre_fix_inversion_mask,
        pre_guard_neg_es_mask=pre_guard_neg_es_mask,
        lower_cal=lower_cal,
        upper_cal=upper_cal,
        eta_left=eta_left,
        eta_right=eta_right,
        alpha_left_traj=alpha_left_traj,
        alpha_right_traj=alpha_right_traj,
        es_raw_panel=es_raw_panel,
        es_cal=es_cal,
        tail_mode=tail_mode,
    )


def calibrate_panel_asymmetric_cqr_aci(
    q_cal: np.ndarray,
    y_cal: np.ndarray,
    q_test: np.ndarray,
    y_test: np.ndarray,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window_size: int = 250,
    alpha_bounds: tuple[float, float] = (0.001, 0.499),
    valid_cal: np.ndarray | None = None,
    valid_test: np.ndarray | None = None,
    scale_gamma_by_horizon: bool = True,
    score_scale_mode: ScoreScaleMode = "none",
    scale_cal: np.ndarray | None = None,
    scale_test: np.ndarray | None = None,
    scale_floor: float = 1e-4,
    tail_mode: TailShiftMode = "flat",
) -> AsymmetricCQRACIResult:
    """Calibrate a panel ``[T, N, H, Q]`` independently per ticker ``k`` and horizon ``h``.

    Enforces zero cross-ticker pooling of residuals or ACI state ``alpha_t``. Translates
    ``eta_left`` onto all embedded left-tail quantiles ``tau_j <= alpha / 2`` and computes
    calibrated Expected Shortfall via composite trapezoidal rule + ``eta_left``.
    """
    _validate_score_scale_args(score_scale_mode, scale_floor)
    _validate_tail_mode(tail_mode)
    taus, idx_low, idx_high, q_test_arr, y_test_arr, v_test = _validate_test_panel_inputs(
        q_test,
        y_test,
        quantiles=quantiles,
        alpha=alpha,
        valid_test=valid_test,
        valid_test_name="valid_test",
    )
    t_test, n_tickers, n_horizons, n_q = q_test_arr.shape
    q_cal_arr, y_cal_arr, v_cal = _validate_cal_panel_inputs(
        q_cal,
        y_cal,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        n_q=n_q,
        valid_cal=valid_cal,
        valid_cal_name="valid_cal",
    )
    t_cal = int(q_cal_arr.shape[0])

    scale_cal_3d = _broadcast_panel_scale(
        scale_cal, t_len=t_cal, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_cal"
    )
    scale_test_3d = _broadcast_panel_scale(
        scale_test, t_len=t_test, n_tickers=n_tickers, n_horizons=n_horizons, name="scale_test"
    )

    es_raw_panel = _trapezoidal_left_tail_es(q_test_arr, taus, beta=alpha / 2.0)  # [T_test, N, H]

    lower_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    upper_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    eta_left = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    eta_right = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    alpha_left_traj = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    alpha_right_traj = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    es_cal = np.empty((t_test, n_tickers, n_horizons), dtype=np.float64)
    pre_fix_inversion_mask = np.zeros((t_test, n_tickers, n_horizons), dtype=bool)
    pre_guard_neg_es_mask = np.zeros((t_test, n_tickers, n_horizons), dtype=bool)

    for k in range(n_tickers):
        vc_k = v_cal[:, k]
        vt_k = v_test[:, k]
        for h_idx in range(n_horizons):
            res_kh, inv_kh, neg_es_kh = _calibrate_series_core(
                q_cal_arr[:, k, h_idx, idx_low],
                q_cal_arr[:, k, h_idx, idx_high],
                y_cal_arr[:, k, h_idx],
                q_test_arr[:, k, h_idx, idx_low],
                q_test_arr[:, k, h_idx, idx_high],
                y_test_arr[:, k, h_idx],
                horizon=h_idx + 1,
                alpha=alpha,
                gamma=gamma,
                window_size=window_size,
                alpha_bounds=alpha_bounds,
                es_raw_test=es_raw_panel[:, k, h_idx],
                valid_cal=vc_k,
                valid_test=vt_k,
                scale_gamma_by_horizon=scale_gamma_by_horizon,
                score_scale_mode=score_scale_mode,
                scale_cal=scale_cal_3d[:, k, h_idx] if scale_cal_3d is not None else None,
                scale_test=scale_test_3d[:, k, h_idx] if scale_test_3d is not None else None,
                scale_floor=scale_floor,
            )
            lower_cal[:, k, h_idx] = res_kh.lower_cal
            upper_cal[:, k, h_idx] = res_kh.upper_cal
            eta_left[:, k, h_idx] = res_kh.eta_left
            eta_right[:, k, h_idx] = res_kh.eta_right
            alpha_left_traj[:, k, h_idx] = res_kh.alpha_left_traj
            alpha_right_traj[:, k, h_idx] = res_kh.alpha_right_traj
            assert res_kh.es_cal is not None
            es_cal[:, k, h_idx] = res_kh.es_cal
            pre_fix_inversion_mask[:, k, h_idx] = inv_kh
            pre_guard_neg_es_mask[:, k, h_idx] = neg_es_kh

    gamma_eff_panel = float(
        np.mean(
            [
                float(gamma) / float(h_idx + 1) if scale_gamma_by_horizon else float(gamma)
                for h_idx in range(n_horizons)
            ]
        )
    )
    return _finalize_panel_result(
        q_test_arr=q_test_arr,
        y_test_arr=y_test_arr,
        v_test=v_test,
        taus=taus,
        idx_low=idx_low,
        idx_high=idx_high,
        alpha=alpha,
        gamma=gamma,
        gamma_eff=gamma_eff_panel,
        alpha_min=float(alpha_bounds[0]),
        rearrange_quantiles=True,
        pre_fix_inversion_mask=pre_fix_inversion_mask,
        pre_guard_neg_es_mask=pre_guard_neg_es_mask,
        lower_cal=lower_cal,
        upper_cal=upper_cal,
        eta_left=eta_left,
        eta_right=eta_right,
        alpha_left_traj=alpha_left_traj,
        alpha_right_traj=alpha_right_traj,
        es_raw_panel=es_raw_panel,
        es_cal=es_cal,
        tail_mode=tail_mode,
    )
