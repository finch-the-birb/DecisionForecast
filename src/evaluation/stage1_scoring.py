"""Stage 1 proper scoring rules for quantile, interval, and tail-risk evaluation.

Grounded in [models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | pp. 5-7 | Eq. (6)-(8)].
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.models.quantile_losses import STAGE1_QUANTILES


def _validate_quantiles(quantiles: Sequence[float]) -> np.ndarray:
    taus = np.asarray([float(q) for q in quantiles], dtype=np.float64)
    if taus.ndim != 1 or taus.size == 0 or np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError("quantiles must be a non-empty 1D sequence strictly in (0, 1)")
    if taus.size > 1 and np.any(np.diff(taus) <= 0.0):
        raise ValueError(f"Quantiles must be strictly increasing, got {taus.tolist()}")
    return taus


def _pinball_elem(q_preds: np.ndarray, target: np.ndarray, taus: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_arr, y_arr = np.asarray(q_preds, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if q_arr.ndim < 1 or q_arr.shape[-1] != taus.size or q_arr.shape[:-1] != y_arr.shape:
        raise ValueError(f"Shape mismatch: q_preds {q_arr.shape}, target {y_arr.shape}, Q={taus.size}")
    u = y_arr[..., None] - q_arr
    return np.maximum(taus * u, (taus - 1.0) * u), q_arr, y_arr


def _masked_mean_np(values: np.ndarray, valid_mask: np.ndarray | None) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if valid_mask is None:
        return float(np.mean(arr)) if arr.size > 0 else 0.0
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.shape != arr.shape:
        raise ValueError(f"Expected valid_mask shape {arr.shape}, got {mask.shape}")
    return float(arr[mask].mean()) if int(mask.sum()) > 0 else 0.0


def _find_quantile_index(taus: np.ndarray, level: float, tol: float = 1e-6) -> int:
    diffs = np.abs(taus - float(level))
    idx = int(np.argmin(diffs))
    if diffs[idx] > tol:
        raise ValueError(f"Quantile level {level} not found in grid {taus.tolist()} within tol={tol}")
    return idx


def trapezoidal_es(
    q_preds: np.ndarray, quantiles: Sequence[float] = STAGE1_QUANTILES, *,
    beta: float = 0.05, pareto_tail: bool = False,
) -> np.ndarray:
    """Composite trapezoidal Expected Shortfall magnitude ``ES_beta`` over ``tau_j <= beta``.

    When ``pareto_tail=True``, replaces the flat rectangle on ``(0, tau_1]`` with a
    closed-form Pareto power-law left-tail integral fitted from the lowest two tail nodes
    (tail index ``xi`` clipped to ``[0.0, 0.50]`` to guarantee finite variance).
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must lie in (0, 1), got {beta}")
    taus = _validate_quantiles(quantiles)
    q_arr = np.asarray(q_preds, dtype=np.float64)
    if q_arr.ndim < 1 or q_arr.shape[-1] != taus.size:
        raise ValueError(f"Expected q_preds shape [..., {taus.size}], got {q_arr.shape}")
    tail_idx = np.flatnonzero(taus <= float(beta) + 1e-12)
    if tail_idx.size == 0:
        raise ValueError(f"No quantile nodes <= beta={beta} in {taus.tolist()}")
    t_tail, q_tail = taus[tail_idx], q_arr[..., tail_idx]
    if pareto_tail and t_tail.size >= 2 and t_tail[1] > t_tail[0]:
        loss_1 = -q_tail[..., 0]
        loss_2 = -q_tail[..., 1]
        valid_p = (loss_1 > loss_2) & (loss_2 > 0.0)
        log_dt = float(np.log(t_tail[1] / t_tail[0]))
        ratio = np.where(valid_p, loss_1 / np.where(valid_p, loss_2, 1.0), 1.0)
        xi = np.where(valid_p, np.clip(np.log(np.maximum(ratio, 1.0)) / log_dt, 0.0, 0.50), 0.0)
        integral = (t_tail[0] * q_tail[..., 0]) / (1.0 - xi)
    else:
        integral = t_tail[0] * q_tail[..., 0]
    if t_tail.size > 1:
        integral = integral + np.sum(0.5 * np.diff(t_tail) * (q_tail[..., :-1] + q_tail[..., 1:]), axis=-1)
    return np.asarray(-(1.0 / float(beta)) * integral, dtype=np.float64)


def trapezoidal_crps(q_preds: np.ndarray, target: np.ndarray, quantiles: Sequence[float] = STAGE1_QUANTILES) -> np.ndarray:
    """Composite trapezoidal CRPS with piecewise-constant end segments."""
    taus = _validate_quantiles(quantiles)
    rho, _, _ = _pinball_elem(q_preds, target, taus)
    integral = taus[0] * rho[..., 0] + (1.0 - taus[-1]) * rho[..., -1]
    if taus.size > 1:
        integral = integral + np.sum(0.5 * np.diff(taus) * (rho[..., :-1] + rho[..., 1:]), axis=-1)
    return np.asarray(2.0 * integral, dtype=np.float64)


def mean_pinball(
    q_preds: np.ndarray, target: np.ndarray, quantiles: Sequence[float] = STAGE1_QUANTILES, *, valid_mask: np.ndarray | None = None
) -> float:
    taus = _validate_quantiles(quantiles)
    rho, _, _ = _pinball_elem(q_preds, target, taus)
    return _masked_mean_np(rho.mean(axis=-1), valid_mask)


def weighted_quantile_loss(
    q_preds: np.ndarray, target: np.ndarray, quantiles: Sequence[float] = STAGE1_QUANTILES, *,
    valid_mask: np.ndarray | None = None, eps: float = 1e-8,
) -> float:
    taus = _validate_quantiles(quantiles)
    rho, _, y_arr = _pinball_elem(q_preds, target, taus)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != y_arr.shape:
            raise ValueError(f"Expected valid_mask shape {y_arr.shape}, got {mask.shape}")
        if int(mask.sum()) == 0:
            return 0.0
        rho_v, y_v = rho[mask], y_arr[mask]
    else:
        if y_arr.size == 0:
            return 0.0
        rho_v, y_v = rho, y_arr
    return (2.0 * float(np.sum(rho_v))) / (float(taus.size) * max(float(np.sum(np.abs(y_v))), float(eps)))


def winkler_interval_score(lower: np.ndarray, upper: np.ndarray, target: np.ndarray, *, alpha: float = 0.10) -> np.ndarray:
    """Winkler Interval Score for nominal ``(1 - alpha)`` interval ``[lower, upper]``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    l_arr, u_arr, y_arr = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64), np.asarray(target, dtype=np.float64)
    np.broadcast_shapes(l_arr.shape, u_arr.shape, y_arr.shape)
    pen = 2.0 / float(alpha)
    return np.asarray((u_arr - l_arr) + pen * np.maximum(l_arr - y_arr, 0.0) + pen * np.maximum(y_arr - u_arr, 0.0), dtype=np.float64)


def patton_fz0_loss(target: np.ndarray, var_q: np.ndarray, neg_es: np.ndarray, *, beta: float = 0.05, eps: float = 1e-6) -> np.ndarray:
    """Patton et al. (2019) Eq. (6) zero-homogeneous joint (VaR, ES) loss ``L_FZ0``."""
    if not (0.0 < beta < 1.0) or eps <= 0.0:
        raise ValueError(f"Invalid beta={beta} or eps={eps}")
    y_arr = np.asarray(target, dtype=np.float64)
    v_safe = np.minimum(np.asarray(var_q, dtype=np.float64), -float(eps))
    e_safe = np.minimum(np.asarray(neg_es, dtype=np.float64), v_safe)
    np.broadcast_shapes(y_arr.shape, v_safe.shape, e_safe.shape)
    hit = (y_arr <= v_safe).astype(np.float64)
    return np.asarray(-(1.0 / (float(beta) * e_safe)) * hit * (v_safe - y_arr) + (v_safe / e_safe) + np.log(-e_safe) - 1.0, dtype=np.float64)


def patton_fzg_loss(target: np.ndarray, var_q: np.ndarray, neg_es: np.ndarray, *, beta: float = 0.05) -> np.ndarray:
    """Dimitriadis & Bayer (2019) strictly consistent real-line joint (VaR, ES) loss with logistic ``G_2(z) = exp(z) / (1 + exp(z))``.

    Valid on all ``(var_q, neg_es)`` in ``R^2`` without requiring a negative-cone restriction.
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"Invalid beta={beta}")
    y_arr = np.asarray(target, dtype=np.float64)
    v_arr = np.asarray(var_q, dtype=np.float64)
    e_arr = np.asarray(neg_es, dtype=np.float64)
    np.broadcast_shapes(y_arr.shape, v_arr.shape, e_arr.shape)
    hit = (y_arr <= v_arr).astype(np.float64)
    # G_2(z) = sigmoid(z) = exp(z) / (1 + exp(z)), antiderivative calG_2(z) = log(1 + exp(z))
    g2 = np.where(e_arr >= 0.0, 1.0 / (1.0 + np.exp(-np.minimum(e_arr, 700.0))), np.exp(np.maximum(e_arr, -700.0)) / (1.0 + np.exp(np.maximum(e_arr, -700.0))))
    cal_g2 = np.logaddexp(0.0, e_arr)
    b = float(beta)
    return np.asarray((g2 / b) * (hit * (v_arr - y_arr) + b * (e_arr - v_arr)) - cal_g2, dtype=np.float64)


def evaluate_stage1_scores(
    q_preds: np.ndarray, target: np.ndarray, *, quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10, anchor_horizons: Sequence[int] = (1, 5, 10), valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate Stage 1 quantile, interval, and tail-risk metrics overall and per anchor horizon."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    taus = _validate_quantiles(quantiles)
    q_arr, y_arr = np.asarray(q_preds, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if q_arr.ndim < 2 or q_arr.shape[-1] != taus.size or y_arr.shape != q_arr.shape[:-1]:
        raise ValueError(f"Shape mismatch: q_preds {q_arr.shape}, target {y_arr.shape}, Q={taus.size}")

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
            raise ValueError(f"Expected valid_mask shape {y_arr.shape[:-1]} or {y_arr.shape}, got {vm.shape}")

    beta = 0.5 * float(alpha)
    lower = q_arr[..., _find_quantile_index(taus, beta)]
    upper = q_arr[..., _find_quantile_index(taus, 1.0 - beta)]
    es_pos = trapezoidal_es(q_arr, quantiles, beta=beta)
    crps = trapezoidal_crps(q_arr, y_arr, quantiles)
    winkler = winkler_interval_score(lower, upper, y_arr, alpha=alpha)
    neg_es = -es_pos
    fz0 = patton_fz0_loss(y_arr, lower, neg_es, beta=beta)
    fz0_clipped = ((neg_es > -1e-6) | (lower >= 0.0) | (neg_es > lower + 1e-12)).astype(np.float64)
    covered = ((y_arr >= lower) & (y_arr <= upper)).astype(np.float64)
    left_hit, right_hit, mpiw = (y_arr < lower).astype(np.float64), (y_arr > upper).astype(np.float64), upper - lower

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
        out[f"wql_h{h_int}"] = weighted_quantile_loss(q_arr[..., idx, :], y_arr[..., idx], quantiles, valid_mask=m_h)
        for name, arr in (
            ("crps", crps), ("winkler", winkler), ("fz0", fz0), ("fz0_clipped_rate", fz0_clipped),
            ("es", es_pos), ("coverage", covered), ("left_tail_rate", left_hit), ("right_tail_rate", right_hit), ("mpiw", mpiw),
        ):
            out[f"{name}_h{h_int}"] = _masked_mean_np(arr[..., idx], m_h)
    return out
