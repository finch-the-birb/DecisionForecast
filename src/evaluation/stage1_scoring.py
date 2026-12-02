"""Stage 1 proper scoring rules for quantile, interval, and tail-risk evaluation.

Grounded in:
- [Articles/text/Драфт_отчета_v6.md | Section 3.1 & 4.3] (Trapezoidal ES & CRPS, WQL, Winkler, L_FZ0)
- [models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | page 5-6 | Eq. (4)-(6)] (Zero-homogeneous FZ0 loss)
- [models/TSmodels/Fissler_Ziegel_2016_Elicitability.pdf | page 2 & 30 | Cor. 5.5] (Joint VaR/ES elicitability)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.models.quantile_losses import STAGE1_QUANTILES


def _validate_quantiles(quantiles: Sequence[float]) -> np.ndarray:
    taus = np.asarray([float(q) for q in quantiles], dtype=np.float64)
    if taus.ndim != 1 or taus.size == 0:
        raise ValueError("quantiles must be a non-empty 1D sequence")
    if np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError(f"All quantiles must lie strictly in (0, 1), got {taus.tolist()}")
    if taus.size > 1 and np.any(np.diff(taus) <= 0.0):
        raise ValueError(f"Quantiles must be strictly increasing, got {taus.tolist()}")
    return taus


def _pinball_elem(
    q_preds: np.ndarray,
    target: np.ndarray,
    taus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_arr = np.asarray(q_preds, dtype=np.float64)
    y_arr = np.asarray(target, dtype=np.float64)
    if q_arr.ndim < 1 or q_arr.shape[-1] != taus.size:
        raise ValueError(
            f"Expected q_preds shape [..., {taus.size}], got {q_arr.shape}"
        )
    if q_arr.shape[:-1] != y_arr.shape:
        raise ValueError(
            f"q_preds leading shape {q_arr.shape[:-1]} must match target shape {y_arr.shape}"
        )
    u = y_arr[..., None] - q_arr  # [..., Q]
    rho = np.maximum(taus * u, (taus - 1.0) * u)  # [..., Q]
    return rho, q_arr, y_arr


def _masked_mean_np(values: np.ndarray, valid_mask: np.ndarray | None) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if valid_mask is None:
        return float(np.mean(arr)) if arr.size > 0 else 0.0
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError(
            f"Expected valid_mask shape {arr.shape}, got {mask.shape}"
        )
    count = int(mask.sum())
    if count == 0:
        return 0.0
    return float(arr[mask].mean())


def _find_quantile_index(taus: np.ndarray, level: float, tol: float = 1e-6) -> int:
    diffs = np.abs(taus - float(level))
    idx = int(np.argmin(diffs))
    if diffs[idx] > tol:
        raise ValueError(
            f"Quantile level {level} not found in grid {taus.tolist()} within tol={tol}"
        )
    return idx


def trapezoidal_es(
    q_preds: np.ndarray,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    *,
    beta: float = 0.05,
) -> np.ndarray:
    """Composite trapezoidal Expected Shortfall magnitude ES_beta over tau_j <= beta.

    Computes positive expected shortfall magnitude:
        ES_beta = -(1/beta) * [tau_1*q_1 + sum_{j=1}^{m-1} ((tau_{j+1}-tau_j)/2)*(q_j + q_{j+1})].
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must lie in (0, 1), got {beta}")
    taus = _validate_quantiles(quantiles)
    q_arr = np.asarray(q_preds, dtype=np.float64)
    if q_arr.ndim < 1 or q_arr.shape[-1] != taus.size:
        raise ValueError(
            f"Expected q_preds shape [..., {taus.size}], got {q_arr.shape}"
        )

    tail_idx = np.flatnonzero(taus <= float(beta) + 1e-12)
    if tail_idx.size == 0:
        raise ValueError(
            f"No quantile nodes <= beta={beta} in {taus.tolist()}"
        )
    taus_tail = taus[tail_idx]
    q_tail = q_arr[..., tail_idx]  # [..., m]

    integral = taus_tail[0] * q_tail[..., 0]
    if taus_tail.size > 1:
        dt = np.diff(taus_tail)  # [m - 1]
        integral = integral + np.sum(
            0.5 * dt * (q_tail[..., :-1] + q_tail[..., 1:]),
            axis=-1,
        )
    return np.asarray(-(1.0 / float(beta)) * integral, dtype=np.float64)


def trapezoidal_crps(
    q_preds: np.ndarray,
    target: np.ndarray,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
) -> np.ndarray:
    """Composite trapezoidal CRPS with piecewise-constant end segments [0, tau_1] and [tau_Q, 1].

    CRPS = 2 * [tau_1*rho_1 + sum_{m=1}^{Q-1} ((tau_{m+1}-tau_m)/2)*(rho_m + rho_{m+1})
                + (1 - tau_Q)*rho_Q].
    """
    taus = _validate_quantiles(quantiles)
    rho, _, _ = _pinball_elem(q_preds, target, taus)  # [..., Q]
    integral = taus[0] * rho[..., 0] + (1.0 - taus[-1]) * rho[..., -1]
    if taus.size > 1:
        dt = np.diff(taus)  # [Q - 1]
        integral = integral + np.sum(
            0.5 * dt * (rho[..., :-1] + rho[..., 1:]),
            axis=-1,
        )
    return np.asarray(2.0 * integral, dtype=np.float64)


def mean_pinball(
    q_preds: np.ndarray,
    target: np.ndarray,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    *,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Mean pinball loss averaged across quantiles and valid observations."""
    taus = _validate_quantiles(quantiles)
    rho, _, _ = _pinball_elem(q_preds, target, taus)  # [..., Q]
    per_obs = rho.mean(axis=-1)  # [...]
    return _masked_mean_np(per_obs, valid_mask)


def weighted_quantile_loss(
    q_preds: np.ndarray,
    target: np.ndarray,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    *,
    valid_mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> float:
    """Standard Weighted Quantile Loss (WQL): 2 * sum_valid(sum_q rho_q) / (Q * sum_valid(|y|))."""
    taus = _validate_quantiles(quantiles)
    rho, _, y_arr = _pinball_elem(q_preds, target, taus)  # [..., Q]
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != y_arr.shape:
            raise ValueError(
                f"Expected valid_mask shape {y_arr.shape}, got {mask.shape}"
            )
        if int(mask.sum()) == 0:
            return 0.0
        rho_valid = rho[mask]
        y_valid = y_arr[mask]
    else:
        if y_arr.size == 0:
            return 0.0
        rho_valid = rho
        y_valid = y_arr

    numer = 2.0 * float(np.sum(rho_valid))
    denom = float(taus.size) * max(float(np.sum(np.abs(y_valid))), float(eps))
    return numer / denom


def winkler_interval_score(
    lower: np.ndarray,
    upper: np.ndarray,
    target: np.ndarray,
    *,
    alpha: float = 0.10,
) -> np.ndarray:
    """Winkler Interval Score for nominal (1 - alpha) interval [lower, upper]."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    l_arr = np.asarray(lower, dtype=np.float64)
    u_arr = np.asarray(upper, dtype=np.float64)
    y_arr = np.asarray(target, dtype=np.float64)
    np.broadcast_shapes(l_arr.shape, u_arr.shape, y_arr.shape)

    penalty_scale = 2.0 / float(alpha)
    score = (
        (u_arr - l_arr)
        + penalty_scale * np.maximum(l_arr - y_arr, 0.0)
        + penalty_scale * np.maximum(y_arr - u_arr, 0.0)
    )
    return np.asarray(score, dtype=np.float64)


def patton_fz0_loss(
    target: np.ndarray,
    var_q: np.ndarray,
    neg_es: np.ndarray,
    *,
    beta: float = 0.05,
    eps: float = 1e-6,
) -> np.ndarray:
    """Patton et al. (2019) Eq. (6) zero-homogeneous joint (VaR, ES) loss L_FZ0.

    L_FZ0(y, v, e; beta) = -(1 / (beta * e)) * I{y <= v} * (v - y) + v / e + ln(-e) - 1,
    where v = q^(beta) and e = min(neg_es, -eps) < 0.
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must lie in (0, 1), got {beta}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    y_arr = np.asarray(target, dtype=np.float64)
    v_arr = np.asarray(var_q, dtype=np.float64)
    e_arr = np.minimum(np.asarray(neg_es, dtype=np.float64), -float(eps))
    np.broadcast_shapes(y_arr.shape, v_arr.shape, e_arr.shape)

    hit = (y_arr <= v_arr).astype(np.float64)
    loss = (
        -(1.0 / (float(beta) * e_arr)) * hit * (v_arr - y_arr)
        + (v_arr / e_arr)
        + np.log(-e_arr)
        - 1.0
    )
    return np.asarray(loss, dtype=np.float64)


def evaluate_stage1_scores(
    q_preds: np.ndarray,
    target: np.ndarray,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    anchor_horizons: Sequence[int] = (1, 5, 10),
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate Stage 1 quantile, interval, and tail-risk metrics overall and per anchor horizon.

    Args:
        q_preds: Predicted quantiles of shape [..., H, Q].
        target: Ground-truth cumulative log-returns of shape [..., H].
        quantiles: Sorted quantile levels of length Q.
        alpha: Two-sided interval miscoverage level (default 0.10 -> beta = 0.05).
        anchor_horizons: 1-based horizon slices to report individually.
        valid_mask: Optional boolean mask of shape [...] (leading dims) or [..., H].
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    taus = _validate_quantiles(quantiles)
    q_arr = np.asarray(q_preds, dtype=np.float64)
    y_arr = np.asarray(target, dtype=np.float64)
    if q_arr.ndim < 2 or q_arr.shape[-1] != taus.size:
        raise ValueError(
            f"Expected q_preds shape [..., H, {taus.size}], got {q_arr.shape}"
        )
    if y_arr.shape != q_arr.shape[:-1]:
        raise ValueError(
            f"Expected target shape {q_arr.shape[:-1]}, got {y_arr.shape}"
        )

    horizon_len = int(y_arr.shape[-1])
    if valid_mask is None:
        mask_full: np.ndarray | None = None
    else:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape == y_arr.shape[:-1]:
            mask_full = np.broadcast_to(vm[..., None], y_arr.shape)
        elif vm.shape == y_arr.shape:
            mask_full = vm
        else:
            raise ValueError(
                f"Expected valid_mask shape {y_arr.shape[:-1]} or {y_arr.shape}, got {vm.shape}"
            )

    beta = 0.5 * float(alpha)
    low_idx = _find_quantile_index(taus, beta)
    high_idx = _find_quantile_index(taus, 1.0 - beta)

    lower = q_arr[..., low_idx]  # [..., H]
    upper = q_arr[..., high_idx]  # [..., H]
    es_pos = trapezoidal_es(q_arr, quantiles, beta=beta)  # [..., H]
    crps = trapezoidal_crps(q_arr, y_arr, quantiles)  # [..., H]
    winkler = winkler_interval_score(lower, upper, y_arr, alpha=alpha)  # [..., H]
    neg_es = -es_pos
    fz0 = patton_fz0_loss(y_arr, lower, neg_es, beta=beta)  # [..., H]
    fz0_clipped = (
        (neg_es > -1e-6) | (lower >= 0.0) | (neg_es > lower + 1e-12)
    ).astype(np.float64)

    covered = ((y_arr >= lower) & (y_arr <= upper)).astype(np.float64)
    left_hit = (y_arr < lower).astype(np.float64)
    right_hit = (y_arr > upper).astype(np.float64)
    mpiw = upper - lower

    out: dict[str, float] = {
        "wql": weighted_quantile_loss(q_arr, y_arr, quantiles, valid_mask=mask_full),
        "mean_pinball": mean_pinball(q_arr, y_arr, quantiles, valid_mask=mask_full),
        "crps": _masked_mean_np(crps, mask_full),
        "winkler": _masked_mean_np(winkler, mask_full),
        "fz0": _masked_mean_np(fz0, mask_full),
        "fz0_clipped_rate": _masked_mean_np(fz0_clipped, mask_full),
        "es": _masked_mean_np(es_pos, mask_full),
        "coverage": _masked_mean_np(covered, mask_full),
        "left_tail_rate": _masked_mean_np(left_hit, mask_full),
        "right_tail_rate": _masked_mean_np(right_hit, mask_full),
        "mpiw": _masked_mean_np(mpiw, mask_full),
    }

    for h in anchor_horizons:
        h_int = int(h)
        if not (1 <= h_int <= horizon_len):
            continue
        idx = h_int - 1
        m_h = mask_full[..., idx] if mask_full is not None else None
        out[f"wql_h{h_int}"] = weighted_quantile_loss(
            q_arr[..., idx, :],
            y_arr[..., idx],
            quantiles,
            valid_mask=m_h,
        )
        out[f"crps_h{h_int}"] = _masked_mean_np(crps[..., idx], m_h)
        out[f"winkler_h{h_int}"] = _masked_mean_np(winkler[..., idx], m_h)
        out[f"fz0_h{h_int}"] = _masked_mean_np(fz0[..., idx], m_h)
        out[f"fz0_clipped_rate_h{h_int}"] = _masked_mean_np(fz0_clipped[..., idx], m_h)
        out[f"es_h{h_int}"] = _masked_mean_np(es_pos[..., idx], m_h)
        out[f"coverage_h{h_int}"] = _masked_mean_np(covered[..., idx], m_h)
        out[f"left_tail_rate_h{h_int}"] = _masked_mean_np(left_hit[..., idx], m_h)
        out[f"right_tail_rate_h{h_int}"] = _masked_mean_np(right_hit[..., idx], m_h)
        out[f"mpiw_h{h_int}"] = _masked_mean_np(mpiw[..., idx], m_h)

    return out
