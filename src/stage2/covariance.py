"""Trajectory Funnel aggregation, strict causal splits, and O(N K^2 + K^3) Woodbury factor covariance."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats  # type: ignore[import-untyped]
from scipy.linalg import solve_triangular  # type: ignore[import-untyped]

from src.stage1.contracts import Stage1Output
from src.stage2.contracts import (
    MEAN_MODES,
    RISK_SCALE_SOURCES,
    SCALE_FILTER_MODES,
    STAGE2_DEFAULT_QUANTILES,
    MeanMode,
    RiskScaleSource,
    ScaleFilterMode,
)


def _to_float64_array(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return np.ascontiguousarray(arr.detach().cpu().numpy(), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_funnel_weights(weights: np.ndarray, horizon: int) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != horizon:
        raise ValueError(f"Expected funnel weights shape ({horizon},), got {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < -1e-12) or not math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-6):
        raise ValueError(f"Funnel weights must be finite, non-negative, and sum to 1.0, got {w}")
    return np.maximum(w, 0.0)


def compute_trajectory_funnel_weights(
    horizon: int,
    beta: float = 0.85,
    *,
    single_step_idx: int | None = None,
) -> np.ndarray:
    """Compute normalized Trajectory Funnel weights ``[H]`` (decay ``beta^(h-1)`` or one-hot step)."""
    h_int = int(horizon)
    beta_f = float(beta)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not math.isfinite(beta_f) or not (0.0 < beta_f <= 1.0):
        raise ValueError(f"beta must lie in (0, 1], got {beta}")

    if single_step_idx is not None:
        idx = int(single_step_idx)
        if idx < 0:
            idx += h_int
        if not (0 <= idx < h_int):
            raise ValueError(f"single_step_idx={single_step_idx} out of bounds for horizon={h_int}")
        out = np.zeros(h_int, dtype=np.float64)
        out[idx] = 1.0
        assert out.shape == (h_int,)
        return out

    exponents = np.arange(h_int, dtype=np.float64)
    raw = np.power(beta_f, exponents)
    out = np.ascontiguousarray(raw / float(np.sum(raw)), dtype=np.float64)
    assert out.shape == (h_int,)
    return out


def compute_quantile_spread_scale(
    q_hat: np.ndarray | torch.Tensor,
    *,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    alpha: float = 0.10,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Derive Gaussian-calibrated conditional scale ``[T, N, H]`` float64 strictly from Stage 1 ``q_hat``.

    Grounded in:
    - [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5] (conditional inter-quantile dispersion)
    - [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6, 23]
    """
    floor = float(sigma_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be finite and lie in (0, 1), got {alpha}")

    q_arr = _to_float64_array(q_hat)
    if q_arr.ndim != 4:
        raise ValueError(f"Expected q_hat 4D [T, N, H, Q], got shape {q_arr.shape}")
    t_len, n_assets, h_len, n_quantiles = q_arr.shape

    taus = np.asarray(tuple(float(q) for q in quantiles), dtype=np.float64)
    if taus.ndim != 1 or taus.shape[0] != n_quantiles:
        raise ValueError(f"len(quantiles)={taus.shape[0]} does not match q_hat Q={n_quantiles}")
    if n_quantiles < 2 or not np.all(np.isfinite(taus)) or np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError(f"quantiles must contain >= 2 finite levels strictly in (0, 1), got {quantiles!r}")
    if np.any(np.diff(taus) <= 0.0):
        raise ValueError(f"quantiles must be strictly increasing, got {quantiles!r}")

    idx_low = int(np.argmin(np.abs(taus - 0.5 * alpha_f)))
    idx_high = int(np.argmin(np.abs(taus - (1.0 - 0.5 * alpha_f))))
    if idx_high <= idx_low:
        idx_low = 0
        idx_high = int(taus.shape[0]) - 1

    z_denom = max(float(stats.norm.ppf(float(taus[idx_high])) - stats.norm.ppf(float(taus[idx_low]))), 1e-6)
    q_low = q_arr[:, :, :, idx_low]  # [T, N, H]
    q_high = q_arr[:, :, :, idx_high]  # [T, N, H]
    both_finite = np.isfinite(q_low) & np.isfinite(q_high)
    q_low_clean = np.where(both_finite, q_low, 0.0)
    q_high_clean = np.where(both_finite, q_high, 0.0)
    spread = np.maximum(q_high_clean - q_low_clean, 0.0) / z_denom
    out = np.ascontiguousarray(
        np.maximum(np.where(both_finite & np.isfinite(spread), spread, floor), floor),
        dtype=np.float64,
    )
    assert out.shape == (t_len, n_assets, h_len)
    return out


def apply_causal_ewma_scale(
    sigma: np.ndarray,
    *,
    ewma_lambda: float,
    valid_mask: np.ndarray | None = None,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Apply strictly causal per-asset EWMA temporal smoothing to conditional scales ``[T, N]`` float64."""
    if isinstance(ewma_lambda, bool) or not math.isfinite(float(ewma_lambda)) or not (0.0 <= float(ewma_lambda) < 1.0):
        raise ValueError(f"ewma_lambda must be finite and lie in [0, 1), got {ewma_lambda!r}")
    if isinstance(sigma_floor, bool) or not math.isfinite(float(sigma_floor)) or float(sigma_floor) <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor!r}")
    lam = float(ewma_lambda)
    floor = float(sigma_floor)

    arr = np.ascontiguousarray(sigma, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sigma [T, N], got shape {arr.shape}")
    t_len, n_assets = arr.shape
    vm: np.ndarray | None = None
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (t_len, n_assets):
            raise ValueError(f"Expected valid_mask shape {(t_len, n_assets)}, got {vm.shape}")

    if lam == 0.0 or t_len == 0 or n_assets == 0:
        return arr

    obs_valid = np.isfinite(arr) if vm is None else (vm & np.isfinite(arr))
    out = np.empty((t_len, n_assets), dtype=np.float64)
    state = np.full(n_assets, floor, dtype=np.float64)
    initialized = np.zeros(n_assets, dtype=bool)
    one_minus_lam = 1.0 - lam

    for t in range(t_len):
        valid_t = obs_valid[t]
        if np.any(valid_t):
            s_t = np.maximum(np.where(valid_t, arr[t], floor), floor)
            first_t = valid_t & (~initialized)
            upd_t = valid_t & initialized
            if np.any(first_t):
                state[first_t] = s_t[first_t]
                initialized[first_t] = True
            if np.any(upd_t):
                state[upd_t] = lam * state[upd_t] + one_minus_lam * s_t[upd_t]
        out[t] = state

    out = np.ascontiguousarray(np.maximum(out, floor), dtype=np.float64)
    assert bool(np.all(np.isfinite(out)))
    return out


def compute_downside_es_scale(
    q_hat: np.ndarray | torch.Tensor,
    *,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    es_alpha: float = 0.05,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Derive Gaussian-calibrated median-centered left-tail Expected Shortfall scale ``[T, N, H]`` float64.

    Integrates all left-tail quantile nodes ``tau <= es_alpha`` (with linear interpolation at ``es_alpha``
    when not aligned to a grid node and left-endpoint constant continuation on ``[0, tau_0]``) to compute
    ``ES_alpha^left(q)`` and scales by ``c_N(alpha) = phi(Phi^{-1}(alpha)) / alpha``:

        sigma_down = max(q(0.50) - ES_alpha^left, 0) / c_N(alpha)

    Track 06 Extension T1: utilizes the full left tail (e.g. 0.005, 0.01, 0.015, 0.025, 0.035, 0.05)
    while remaining completely invariant to upside shocks (``tau > 0.50``).
    """
    floor = float(sigma_floor)
    if isinstance(sigma_floor, bool) or not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor!r}")
    alpha_f = float(es_alpha)
    if isinstance(es_alpha, bool) or not math.isfinite(alpha_f) or not (0.0 < alpha_f < 0.5):
        raise ValueError(f"es_alpha must be finite and lie in (0, 0.5), got {es_alpha!r}")

    q_arr = _to_float64_array(q_hat)
    if q_arr.ndim != 4:
        raise ValueError(f"Expected q_hat 4D [T, N, H, Q], got shape {q_arr.shape}")
    t_len, n_assets, h_len, n_quantiles = q_arr.shape

    taus = np.asarray(tuple(float(q) for q in quantiles), dtype=np.float64)
    if taus.ndim != 1 or taus.shape[0] != n_quantiles:
        raise ValueError(f"len(quantiles)={taus.shape[0]} does not match q_hat Q={n_quantiles}")
    if n_quantiles < 2 or not np.all(np.isfinite(taus)) or np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError(f"quantiles must contain >= 2 finite levels strictly in (0, 1), got {quantiles!r}")
    if np.any(np.diff(taus) <= 0.0):
        raise ValueError(f"quantiles must be strictly increasing, got {quantiles!r}")

    med_matches = np.nonzero(np.isclose(taus, 0.50, rtol=0.0, atol=1e-9))[0]
    if med_matches.size == 0:
        raise ValueError(f"Median quantile 0.50 not found in quantiles={taus.tolist()}")
    med_idx = int(med_matches[0])

    # Build left-tail integration nodes up to es_alpha.
    left_idx = np.nonzero(taus <= alpha_f + 1e-12)[0]
    if left_idx.size == 0:
        # es_alpha is strictly smaller than the lowest quantile node: use lowest node directly.
        tau_nodes = np.array([float(taus[0])], dtype=np.float64)
        q_nodes = q_arr[:, :, :, [0]]
        needed_finite = np.isfinite(q_nodes[:, :, :, 0])
    else:
        exact_end = math.isclose(float(taus[int(left_idx[-1])]), alpha_f, rel_tol=0.0, abs_tol=1e-12)
        if exact_end:
            tau_nodes = taus[left_idx]
            q_nodes = q_arr[:, :, :, left_idx]
            needed_finite = np.all(np.isfinite(q_nodes), axis=3)
        else:
            lo_idx = int(left_idx[-1])
            hi_idx = min(lo_idx + 1, n_quantiles - 1)
            if hi_idx == lo_idx or float(taus[hi_idx]) <= float(taus[lo_idx]):
                tau_nodes = taus[left_idx]
                q_nodes = q_arr[:, :, :, left_idx]
                needed_finite = np.all(np.isfinite(q_nodes), axis=3)
            else:
                frac = (alpha_f - float(taus[lo_idx])) / (float(taus[hi_idx]) - float(taus[lo_idx]))
                q_lo = q_arr[:, :, :, lo_idx]
                q_hi = q_arr[:, :, :, hi_idx]
                q_interp = q_lo + frac * (q_hi - q_lo)
                tau_nodes = np.concatenate([taus[left_idx], np.array([alpha_f], dtype=np.float64)])
                q_nodes = np.concatenate([q_arr[:, :, :, left_idx], q_interp[:, :, :, None]], axis=3)
                needed_finite = np.all(np.isfinite(q_nodes), axis=3) & np.isfinite(q_hi)

    q_med = q_arr[:, :, :, med_idx]
    all_finite = needed_finite & np.isfinite(q_med)

    # Trapezoidal integral on [tau_0, tau_m] + left-endpoint constant continuation on [0, tau_0].
    q_nodes_clean = np.where(all_finite[:, :, :, None], q_nodes, 0.0)
    q_med_clean = np.where(all_finite, q_med, 0.0)
    tau_end = float(tau_nodes[-1])
    if tau_nodes.size == 1:
        es_left = q_nodes_clean[:, :, :, 0]
    else:
        dt = np.diff(tau_nodes)  # [M-1]
        mid_q = 0.5 * (q_nodes_clean[:, :, :, :-1] + q_nodes_clean[:, :, :, 1:])  # [T, N, H, M-1]
        trap_int = np.tensordot(mid_q, dt, axes=([3], [0]))  # [T, N, H]
        # Scale by effective endpoint tau_end (equals alpha_f whenever grid covers >= es_alpha).
        es_left = (float(tau_nodes[0]) * q_nodes_clean[:, :, :, 0] + trap_int) / max(tau_end, 1e-12)

    z_alpha = float(stats.norm.ppf(alpha_f))
    c_norm = max(float(stats.norm.pdf(z_alpha) / alpha_f), 1e-6)
    down_spread = np.maximum(q_med_clean - es_left, 0.0) / c_norm
    out = np.ascontiguousarray(
        np.maximum(np.where(all_finite & np.isfinite(down_spread), down_spread, floor), floor),
        dtype=np.float64,
    )
    assert out.shape == (t_len, n_assets, h_len)
    return out


def apply_event_gated_ewma_scale(
    sigma: np.ndarray,
    *,
    lambda_max: float = 0.90,
    lambda_min: float = 0.15,
    kappa: float = 3.0,
    delta0: float = 0.25,
    news_boost: float = 0.50,
    msg_count: np.ndarray | torch.Tensor | None = None,
    valid_mask: np.ndarray | None = None,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Apply strictly causal event/jump-gated adaptive EWMA filtering to conditional scales ``[T, N]``.

    Track 06 Extension T2 (v2.4.2 unbiased log-symmetric gate):
        abs_log_jump = |log(max(sigma_raw[t,k], floor) / max(sigma_filt[t-1,k], floor))|
        z_jump = max(0, abs_log_jump - delta0)
                 + news_boost * 1[msg_count[t,k] > 0] * 1[abs_log_jump > delta0]
        lambda[t,k] = max(lambda_min, lambda_max * exp(-kappa * z_jump))
        sigma_filt[t,k] = lambda[t,k] * sigma_filt[t-1,k] + (1 - lambda[t,k]) * sigma_raw[t,k]
    """
    if isinstance(lambda_max, bool) or not math.isfinite(float(lambda_max)) or not (0.0 <= float(lambda_max) < 1.0):
        raise ValueError(f"lambda_max must be finite and lie in [0, 1), got {lambda_max!r}")
    if isinstance(lambda_min, bool) or not math.isfinite(float(lambda_min)) or not (0.0 <= float(lambda_min) < 1.0):
        raise ValueError(f"lambda_min must be finite and lie in [0, 1), got {lambda_min!r}")
    if float(lambda_min) > float(lambda_max):
        raise ValueError(f"Require lambda_min <= lambda_max, got ({lambda_min}, {lambda_max})")
    if isinstance(kappa, bool) or not math.isfinite(float(kappa)) or float(kappa) < 0.0:
        raise ValueError(f"kappa must be finite and >= 0, got {kappa!r}")
    if isinstance(delta0, bool) or not math.isfinite(float(delta0)) or float(delta0) < 0.0:
        raise ValueError(f"delta0 must be finite and >= 0, got {delta0!r}")
    if isinstance(news_boost, bool) or not math.isfinite(float(news_boost)) or float(news_boost) < 0.0:
        raise ValueError(f"news_boost must be finite and >= 0, got {news_boost!r}")
    if isinstance(sigma_floor, bool) or not math.isfinite(float(sigma_floor)) or float(sigma_floor) <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor!r}")

    lam_max = float(lambda_max)
    lam_min = float(lambda_min)
    kappa_f = float(kappa)
    delta0_f = float(delta0)
    boost_f = float(news_boost)
    floor = float(sigma_floor)

    arr = np.ascontiguousarray(sigma, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sigma [T, N], got shape {arr.shape}")
    t_len, n_assets = arr.shape
    if t_len == 0 or n_assets == 0:
        return arr

    vm: np.ndarray | None = None
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (t_len, n_assets):
            raise ValueError(f"Expected valid_mask shape {(t_len, n_assets)}, got {vm.shape}")

    has_news: np.ndarray | None = None
    if msg_count is not None:
        mc_arr = _to_float64_array(msg_count)
        if mc_arr.ndim == 2 and mc_arr.shape == (t_len, n_assets):
            has_news = np.isfinite(mc_arr) & (mc_arr > 0.0)
        elif mc_arr.ndim == 1 and mc_arr.shape == (t_len,):
            has_news = np.broadcast_to((np.isfinite(mc_arr) & (mc_arr > 0.0))[:, None], (t_len, n_assets))
        else:
            raise ValueError(
                f"Expected msg_count shape {(t_len, n_assets)} or ({t_len},), got {mc_arr.shape}"
            )

    obs_valid = np.isfinite(arr) if vm is None else (vm & np.isfinite(arr))
    out = np.empty((t_len, n_assets), dtype=np.float64)
    state = np.full(n_assets, floor, dtype=np.float64)
    initialized = np.zeros(n_assets, dtype=bool)

    for t in range(t_len):
        valid_t = obs_valid[t]
        if np.any(valid_t):
            s_t = np.maximum(np.where(valid_t, arr[t], floor), floor)
            first_t = valid_t & (~initialized)
            upd_t = valid_t & initialized
            if np.any(first_t):
                state[first_t] = s_t[first_t]
                initialized[first_t] = True
            if np.any(upd_t):
                prev_u = state[upd_t]
                raw_u = np.maximum(s_t[upd_t], floor)
                denom_u = np.maximum(prev_u, floor)
                abs_log_jump = np.abs(np.log(raw_u / denom_u))
                z_jump = np.maximum(0.0, abs_log_jump - delta0_f)
                if has_news is not None and boost_f > 0.0:
                    news_u = has_news[t, upd_t] & (abs_log_jump > delta0_f)
                    z_jump = z_jump + boost_f * news_u.astype(np.float64)
                lam_u = np.maximum(lam_min, lam_max * np.exp(-kappa_f * z_jump))
                state[upd_t] = lam_u * prev_u + (1.0 - lam_u) * raw_u
        out[t] = state

    out = np.ascontiguousarray(np.maximum(out, floor), dtype=np.float64)
    assert bool(np.all(np.isfinite(out)))
    return out


def extract_stage1_funnel_inputs(
    stage1_out: Stage1Output,
    *,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    weights: np.ndarray,
    mean_mode: MeanMode = "risk_only",
    mu_shrink_c: float = 0.25,
    risk_scale_source: RiskScaleSource = "quantile_spread",
    alpha: float = 0.10,
    sigma_panel: np.ndarray | torch.Tensor | None = None,
    unified_cal_scale: str = "ewma_shared",
    sigma_floor: float = 1e-4,
    scale_ewma_lambda: float = 0.0,
    use_ito_drift: bool = False,
    downside_es_eta: float = 0.5,
    downside_es_alpha: float = 0.05,
    scale_filter_mode: ScaleFilterMode = "ewma",
    jump_gate_lambda_max: float = 0.90,
    jump_gate_lambda_min: float = 0.15,
    jump_gate_kappa: float = 3.0,
    jump_gate_delta0: float = 0.25,
    jump_gate_news_boost: float = 0.50,
    msg_count: np.ndarray | torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract funnel-aggregated ``(mu_bar, sigma_bar, q_med_fun)`` in ``float64 [T, N]`` from ``Stage1Output``."""
    del unified_cal_scale  # Preserved in signature for backward compatibility; scale routing uses risk_scale_source.
    if not isinstance(use_ito_drift, bool):
        raise TypeError(f"use_ito_drift must be a bool, got {use_ito_drift!r}")
    floor = float(sigma_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor}")
    if (
        isinstance(scale_ewma_lambda, bool)
        or not math.isfinite(float(scale_ewma_lambda))
        or not (0.0 <= float(scale_ewma_lambda) < 1.0)
    ):
        raise ValueError(f"scale_ewma_lambda must be finite and lie in [0, 1), got {scale_ewma_lambda!r}")
    ewma_lam = float(scale_ewma_lambda)
    if scale_filter_mode not in SCALE_FILTER_MODES:
        raise ValueError(f"scale_filter_mode must be one of {SCALE_FILTER_MODES}, got {scale_filter_mode!r}")
    if (
        isinstance(downside_es_eta, bool)
        or not math.isfinite(float(downside_es_eta))
        or not (0.0 <= float(downside_es_eta) <= 1.0)
    ):
        raise ValueError(f"downside_es_eta must be finite and lie in [0, 1], got {downside_es_eta!r}")
    if mean_mode not in MEAN_MODES:
        raise ValueError(f"mean_mode must be one of {MEAN_MODES}, got {mean_mode!r}")
    if not math.isfinite(mu_shrink_c) or float(mu_shrink_c) < 0.0:
        raise ValueError(f"mu_shrink_c must be finite and >= 0, got {mu_shrink_c}")
    if risk_scale_source not in RISK_SCALE_SOURCES:
        raise ValueError(f"risk_scale_source must be one of {RISK_SCALE_SOURCES}, got {risk_scale_source!r}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be finite and lie in (0, 1), got {alpha}")

    q_hat = _to_float64_array(stage1_out.q_hat)
    if q_hat.ndim != 4:
        raise ValueError(f"Expected stage1_out.q_hat 4D [T, N, H, Q], got shape {q_hat.shape}")
    t_len, n_assets, h_len, n_quantiles = q_hat.shape

    taus = tuple(float(q) for q in quantiles)
    if len(taus) != n_quantiles:
        raise ValueError(f"len(quantiles)={len(taus)} does not match q_hat Q={n_quantiles}")
    med_matches = [idx for idx, tau in enumerate(taus) if math.isclose(tau, 0.50, rel_tol=0.0, abs_tol=1e-9)]
    if not med_matches:
        raise ValueError(f"Median quantile 0.50 not found in quantiles={taus}")
    med_idx = med_matches[0]

    w = _validate_funnel_weights(weights, h_len)
    nz = np.nonzero(w > 0.0)[0]

    q_50_finite = np.isfinite(q_hat[:, :, :, med_idx])
    q_50 = np.where(q_50_finite, q_hat[:, :, :, med_idx], 0.0)
    q_med_fun = np.ascontiguousarray(np.tensordot(q_50[:, :, nz], w[nz], axes=([2], [0])), dtype=np.float64)

    used_quantile_spread = False
    if risk_scale_source == "quantile_spread":
        used_quantile_spread = True
        raw_scale = compute_quantile_spread_scale(
            q_hat,
            quantiles=taus,
            alpha=alpha_f,
            sigma_floor=floor,
        )
    elif risk_scale_source == "sigma_h":
        sigma_h_raw: np.ndarray | torch.Tensor | None = getattr(stage1_out, "sigma_h", None)
        if sigma_h_raw is not None:
            raw_scale = _to_float64_array(sigma_h_raw)
            if raw_scale.shape != (t_len, n_assets, h_len):
                raise ValueError(
                    f"Expected stage1_out.sigma_h shape {(t_len, n_assets, h_len)}, got {raw_scale.shape}"
                )
        else:
            used_quantile_spread = True
            raw_scale = compute_quantile_spread_scale(
                q_hat,
                quantiles=taus,
                alpha=alpha_f,
                sigma_floor=floor,
            )
    elif risk_scale_source == "downside_es":
        used_quantile_spread = True
        raw_scale = compute_downside_es_scale(
            q_hat,
            quantiles=taus,
            es_alpha=downside_es_alpha,
            sigma_floor=floor,
        )
    elif risk_scale_source == "asymmetric_downside_blend":
        used_quantile_spread = True
        eta = float(downside_es_eta)
        sigma_down = compute_downside_es_scale(
            q_hat,
            quantiles=taus,
            es_alpha=downside_es_alpha,
            sigma_floor=floor,
        )
        sigma_sym = compute_quantile_spread_scale(
            q_hat,
            quantiles=taus,
            alpha=alpha_f,
            sigma_floor=floor,
        )
        raw_scale = eta * sigma_down + (1.0 - eta) * sigma_sym
    elif risk_scale_source == "sigma_panel":
        if sigma_panel is None:
            raise ValueError("risk_scale_source='sigma_panel' requires non-None sigma_panel")
        raw_scale = _to_float64_array(sigma_panel)
        if raw_scale.ndim == 2 and raw_scale.shape == (t_len, n_assets):
            h_sqrt = np.sqrt(np.arange(1, h_len + 1, dtype=np.float64))
            raw_scale = raw_scale[:, :, None] * h_sqrt[None, None, :]
        elif raw_scale.shape != (t_len, n_assets, h_len):
            raise ValueError(
                f"Expected sigma_panel shape {(t_len, n_assets, h_len)} or {(t_len, n_assets)}, got {raw_scale.shape}"
            )
    else:
        raise ValueError(f"Unknown risk_scale_source={risk_scale_source!r}; expected one of {RISK_SCALE_SOURCES}")

    scale_clamped = np.where(np.isfinite(raw_scale), np.maximum(raw_scale, floor), floor)

    if mean_mode == "risk_only":
        mu_bar = np.zeros_like(q_med_fun, dtype=np.float64)
    elif use_ito_drift:
        # Apply Itô log-to-simple drift correction (+0.5 * sigma_h^2) to per-horizon mu_h before funnel aggregation.
        mu_h = np.where(q_50_finite, q_50 + 0.5 * (scale_clamped * scale_clamped), 0.0)
        mu_fun = np.tensordot(mu_h[:, :, nz], w[nz], axes=([2], [0]))
        mu_bar = np.ascontiguousarray(float(mu_shrink_c) * mu_fun, dtype=np.float64)
    else:
        mu_bar = np.ascontiguousarray(float(mu_shrink_c) * q_med_fun, dtype=np.float64)

    sigma_agg = np.tensordot(scale_clamped[:, :, nz], w[nz], axes=([2], [0]))
    sigma_bar = np.ascontiguousarray(np.maximum(sigma_agg, floor), dtype=np.float64)

    if scale_filter_mode == "event_gated_ewma" or ewma_lam > 0.0:
        raw_finite_2d = np.all(np.isfinite(raw_scale[:, :, nz]), axis=2)
        if used_quantile_spread:
            raw_finite_2d = raw_finite_2d & np.all(np.isfinite(q_hat[:, :, nz, :]), axis=(2, 3))
        if stage1_out.valid_mask is not None:
            vm_raw = (
                stage1_out.valid_mask.detach().cpu().numpy()
                if isinstance(stage1_out.valid_mask, torch.Tensor)
                else np.asarray(stage1_out.valid_mask)
            )
            vm_arr = np.asarray(vm_raw, dtype=bool)
            if vm_arr.ndim == 2 and vm_arr.shape == (t_len, n_assets):
                vm_stage1 = vm_arr
            elif vm_arr.ndim == 3 and vm_arr.shape == (t_len, n_assets, h_len):
                vm_stage1 = np.all(vm_arr, axis=2)
            else:
                raise ValueError(
                    f"Expected stage1_out.valid_mask shape {(t_len, n_assets)} or {(t_len, n_assets, h_len)}, "
                    f"got {vm_arr.shape}"
                )
            vm_2d = vm_stage1 & raw_finite_2d
        else:
            vm_2d = raw_finite_2d
        if scale_filter_mode == "event_gated_ewma":
            sigma_bar = apply_event_gated_ewma_scale(
                sigma_bar,
                lambda_max=jump_gate_lambda_max,
                lambda_min=jump_gate_lambda_min,
                kappa=jump_gate_kappa,
                delta0=jump_gate_delta0,
                news_boost=jump_gate_news_boost,
                msg_count=msg_count,
                valid_mask=vm_2d,
                sigma_floor=floor,
            )
        else:
            sigma_bar = apply_causal_ewma_scale(sigma_bar, ewma_lambda=ewma_lam, valid_mask=vm_2d, sigma_floor=floor)
    else:
        sigma_bar = apply_causal_ewma_scale(sigma_bar, ewma_lambda=0.0, sigma_floor=floor)

    assert mu_bar.shape == (t_len, n_assets)
    assert sigma_bar.shape == (t_len, n_assets)
    assert q_med_fun.shape == (t_len, n_assets)
    return mu_bar, sigma_bar, q_med_fun


def aggregate_targets_funnel(targets: np.ndarray | torch.Tensor, weights: np.ndarray) -> np.ndarray:
    """Aggregate multi-horizon realized targets ``[T, N, H]`` into ``[T, N]`` float64 funnel targets."""
    arr = _to_float64_array(targets)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D targets [T, N, H], got shape {arr.shape}")
    t_len, n_assets, h_len = arr.shape
    w = _validate_funnel_weights(weights, h_len)
    nz = np.nonzero(w > 0.0)[0]
    out = np.ascontiguousarray(np.tensordot(arr[:, :, nz], w[nz], axes=([2], [0])), dtype=np.float64)
    assert out.shape == (t_len, n_assets)
    return out


def causal_calibration_indices(
    t: int,
    horizon_lag: int,
    window_size: int = 250,
    *,
    min_idx: int = 0,
    date_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Return trailing 1D ``int64`` indices ``i`` strictly satisfying maturity at step ``t``.

    When ``date_idx`` is provided, enforces ``int(date_idx[i]) + horizon_lag <= int(date_idx[t])``
    over ``min_idx <= i < t`` (recovering matured scores across purge/embargo gaps).
    """
    t_int = int(t)
    h_int = int(horizon_lag)
    win_int = int(window_size)
    min_int = int(min_idx)
    if h_int < 1:
        raise ValueError(f"horizon_lag must be >= 1, got {horizon_lag}")
    if win_int < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if min_int < 0:
        raise ValueError(f"min_idx must be >= 0, got {min_idx}")

    if date_idx is not None:
        date_arr = np.asarray(date_idx, dtype=np.int64)
        if date_arr.ndim != 1:
            raise ValueError(f"date_idx must be 1D, got shape {date_arr.shape}")
        if t_int < 0 or t_int >= date_arr.size:
            raise ValueError(f"t={t_int} out of bounds for date_idx of length {date_arr.size}")
        if t_int <= min_int:
            return np.empty(0, dtype=np.int64)
        cand = np.arange(min_int, t_int, dtype=np.int64)
        t_date = int(date_arr[t_int])
        matured = cand[date_arr[cand] + h_int <= t_date]
        if matured.size == 0:
            return np.empty(0, dtype=np.int64)
        out = np.ascontiguousarray(matured[-win_int:], dtype=np.int64)
        assert out.ndim == 1 and out.size <= win_int
        assert int(out[0]) >= min_int and int(out[-1]) < t_int
        assert int(date_arr[int(out[-1])]) + h_int <= t_date
        return out

    max_inclusive = t_int - h_int
    if max_inclusive < min_int:
        return np.empty(0, dtype=np.int64)
    start = max(min_int, max_inclusive - win_int + 1)
    out = np.arange(start, max_inclusive + 1, dtype=np.int64)
    assert out.ndim == 1 and out.size <= win_int
    assert int(out[0]) >= min_int and int(out[-1]) + h_int <= t_int
    return out


def split_val2_lora_and_warmup(
    n_val2: int,
    *,
    lora_frac: float = 0.5,
    purge_bars: int = 9,
    embargo_bars: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Split ``Val-2`` ``[0..n_val2-1]`` into disjoint ``(lora_idx, cal_warmup_idx)`` separated by ``purge+embargo``."""
    n_int = int(n_val2)
    p_int = int(purge_bars)
    e_int = int(embargo_bars)
    frac = float(lora_frac)
    if p_int < 0 or e_int < 0:
        raise ValueError(f"purge_bars and embargo_bars must be >= 0, got ({purge_bars}, {embargo_bars})")
    if not math.isfinite(frac) or not (0.0 < frac < 1.0):
        raise ValueError(f"lora_frac must lie in (0, 1), got {lora_frac}")

    gap = p_int + e_int
    if n_int <= gap + 4:
        raise ValueError(
            f"n_val2={n_int} is too short for gap={gap} (purge={p_int} + embargo={e_int}); require n_val2 > {gap + 4}"
        )

    available = n_int - gap
    n_lora = min(max(2, round(available * frac)), available - 2)
    lora_idx = np.arange(0, n_lora, dtype=np.int64)
    cal_warmup_idx = np.arange(n_lora + gap, n_int, dtype=np.int64)
    assert lora_idx.size >= 2 and cal_warmup_idx.size >= 2
    assert int(lora_idx[-1]) + gap < int(cal_warmup_idx[0])
    return lora_idx, cal_warmup_idx


@dataclass(frozen=True)
class WoodburyFactorCovariance:
    """Full-universe ``[N]`` low-rank + diagonal SPD covariance ``Omega = F F^T + diag(d)`` with O(NK) Woodbury ops."""

    factor_loadings_f: np.ndarray  # [N, K] float64
    diag_d: np.ndarray  # [N] float64
    b_std: np.ndarray  # [N, K] float64
    psi_std: np.ndarray  # [N] float64
    sigma_bar: np.ndarray  # [N] float64
    cap_chol: np.ndarray  # [K, K] float64 lower-triangular Cholesky of I_K + F^T D^{-1} F
    white_a: np.ndarray  # [N, K] float64 A = D^{-1/2} F
    white_g: np.ndarray  # [N, K] float64 G = A W diag(gamma) W^T

    @property
    def n_assets(self) -> int:
        return int(self.diag_d.shape[0])

    @property
    def n_factors(self) -> int:
        return int(self.factor_loadings_f.shape[1])

    @classmethod
    def _build_factors(
        cls,
        *,
        f_mat: np.ndarray,
        d_vec: np.ndarray,
        b_mat: np.ndarray,
        psi_vec: np.ndarray,
        sb_vec: np.ndarray,
    ) -> WoodburyFactorCovariance:
        n_assets, k_factors = f_mat.shape
        assert d_vec.shape == (n_assets,)
        assert b_mat.shape == (n_assets, k_factors)
        assert psi_vec.shape == (n_assets,)
        assert sb_vec.shape == (n_assets,)

        inv_sqrt_d = 1.0 / np.sqrt(d_vec)
        white_a = np.ascontiguousarray(inv_sqrt_d[:, None] * f_mat, dtype=np.float64)

        if k_factors == 0:
            cap_chol = np.empty((0, 0), dtype=np.float64)
            white_g = np.empty((n_assets, 0), dtype=np.float64)
        else:
            ata = white_a.T @ white_a
            ata = 0.5 * (ata + ata.T)
            c_mat = np.eye(k_factors, dtype=np.float64) + ata
            cap_chol = np.ascontiguousarray(np.linalg.cholesky(c_mat), dtype=np.float64)

            lam, eig_w = np.linalg.eigh(ata)
            lam_pos = np.maximum(lam, 0.0)
            safe_lam = np.maximum(lam_pos, 1e-12)
            gamma = np.where(
                lam_pos > 1e-12,
                (1.0 - 1.0 / np.sqrt(1.0 + lam_pos)) / safe_lam,
                0.5 - 0.375 * lam_pos,
            )
            transform_k = (eig_w * gamma[None, :]) @ eig_w.T
            white_g = np.ascontiguousarray(white_a @ transform_k, dtype=np.float64)

        return cls(
            factor_loadings_f=np.ascontiguousarray(f_mat, dtype=np.float64),
            diag_d=np.ascontiguousarray(d_vec, dtype=np.float64),
            b_std=np.ascontiguousarray(b_mat, dtype=np.float64),
            psi_std=np.ascontiguousarray(psi_vec, dtype=np.float64),
            sigma_bar=np.ascontiguousarray(sb_vec, dtype=np.float64),
            cap_chol=cap_chol,
            white_a=white_a,
            white_g=white_g,
        )

    @classmethod
    def from_standardized(
        cls,
        b_std: np.ndarray,
        psi_std: np.ndarray,
        sigma_bar: np.ndarray,
        *,
        psi_floor: float = 1e-4,
        sigma_floor: float = 1e-4,
    ) -> WoodburyFactorCovariance:
        """Build ``Omega = diag(sigma_bar) (B B^T + diag(psi)) diag(sigma_bar)`` in ``O(N K^2 + K^3)``."""
        if psi_floor <= 0.0 or sigma_floor <= 0.0:
            raise ValueError(f"psi_floor and sigma_floor must be > 0, got ({psi_floor}, {sigma_floor})")
        b_mat = np.asarray(b_std, dtype=np.float64)
        psi_vec = np.asarray(psi_std, dtype=np.float64)
        sb_vec = np.asarray(sigma_bar, dtype=np.float64)
        if b_mat.ndim != 2 or psi_vec.ndim != 1 or sb_vec.ndim != 1:
            raise ValueError(
                f"Expected b_std [N, K], psi_std [N], sigma_bar [N]; got {b_mat.shape}, {psi_vec.shape}, {sb_vec.shape}"
            )
        n_assets = sb_vec.shape[0]
        if n_assets == 0 or b_mat.shape[0] != n_assets or psi_vec.shape[0] != n_assets:
            raise ValueError(
                f"Dimension mismatch in from_standardized: {b_mat.shape}, {psi_vec.shape}, {sb_vec.shape}"
            )

        b_clean = np.where(np.isfinite(b_mat), b_mat, 0.0)
        psi_clamped = np.where(np.isfinite(psi_vec), np.maximum(psi_vec, float(psi_floor)), float(psi_floor))
        sb_clamped = np.where(np.isfinite(sb_vec), np.maximum(sb_vec, float(sigma_floor)), float(sigma_floor))

        f_mat = sb_clamped[:, None] * b_clean
        d_vec = (sb_clamped * sb_clamped) * psi_clamped
        return cls._build_factors(
            f_mat=f_mat,
            d_vec=d_vec,
            b_mat=b_clean,
            psi_vec=psi_clamped,
            sb_vec=sb_clamped,
        )

    @classmethod
    def from_low_rank(cls, factor_loadings_f: np.ndarray, diag_d: np.ndarray) -> WoodburyFactorCovariance:
        """Build directly from raw factor loadings ``F [N, K]`` and diagonal ``d [N] > 0``."""
        f_mat = np.asarray(factor_loadings_f, dtype=np.float64)
        d_vec = np.asarray(diag_d, dtype=np.float64)
        if f_mat.ndim != 2 or d_vec.ndim != 1 or f_mat.shape[0] == 0 or f_mat.shape[0] != d_vec.shape[0]:
            raise ValueError(f"Expected F [N, K] and d [N] with N >= 1, got {f_mat.shape} and {d_vec.shape}")
        if not np.all(np.isfinite(f_mat)) or not np.all(np.isfinite(d_vec)) or np.any(d_vec <= 0.0):
            raise ValueError("factor_loadings_f must be finite and diag_d must be finite and strictly positive")
        sb_vec = np.ones(d_vec.shape[0], dtype=np.float64)
        return cls._build_factors(
            f_mat=f_mat,
            d_vec=d_vec,
            b_mat=f_mat.copy(),
            psi_vec=d_vec.copy(),
            sb_vec=sb_vec,
        )

    def _validate_query(self, v: np.ndarray, *, allow_batch: bool) -> tuple[np.ndarray, bool]:
        arr = np.asarray(v, dtype=np.float64)
        n_assets = self.n_assets
        if arr.ndim == 1 and arr.shape == (n_assets,):
            return arr, True
        if allow_batch and arr.ndim == 2 and arr.shape[1] == n_assets:
            return arr, False
        expected = f"({n_assets},) or (B, {n_assets})" if allow_batch else f"({n_assets},)"
        raise ValueError(f"Expected input shape {expected}, got {arr.shape}")

    def quad_form(self, w: np.ndarray) -> float:
        """Compute ``w^T Omega w`` in ``O(N K)`` without forming an ``N x N`` matrix."""
        vec, _ = self._validate_query(w, allow_batch=False)
        ft_w = self.factor_loadings_f.T @ vec
        val = float(np.dot(ft_w, ft_w) + np.dot(self.diag_d, vec * vec))
        return max(val, 0.0)

    def matvec(self, w: np.ndarray) -> np.ndarray:
        """Compute ``Omega w = diag(d) w + F (F^T w)`` in ``O(N K)``."""
        vec, _ = self._validate_query(w, allow_batch=False)
        out = self.diag_d * vec + self.factor_loadings_f @ (self.factor_loadings_f.T @ vec)
        assert out.shape == (self.n_assets,)
        return np.ascontiguousarray(out, dtype=np.float64)

    def apply_inv(self, v: np.ndarray) -> np.ndarray:
        """Apply ``Omega^{-1} v`` via Woodbury Cholesky solves for ``[N]`` or ``[B, N]`` in ``O(N K + K^2)``."""
        arr, is_1d = self._validate_query(v, allow_batch=True)
        mat = arr[None, :] if is_1d else arr  # [B, N]
        d_inv_v = mat / self.diag_d[None, :]
        if self.n_factors == 0:
            out = d_inv_v[0] if is_1d else d_inv_v
            return np.ascontiguousarray(out, dtype=np.float64)

        rhs = self.factor_loadings_f.T @ d_inv_v.T  # [K, B]
        y = solve_triangular(self.cap_chol, rhs, lower=True, check_finite=False)
        z = solve_triangular(self.cap_chol.T, y, lower=False, check_finite=False)
        corr = (self.factor_loadings_f @ z).T / self.diag_d[None, :]
        res = d_inv_v - corr
        out = res[0] if is_1d else res
        return np.ascontiguousarray(out, dtype=np.float64)

    def whiten(self, v: np.ndarray) -> np.ndarray:
        """Apply exact symmetric inverse square root ``Omega^{-1/2} v = (I - G A^T) D^{-1/2} v`` in ``O(N K)``."""
        arr, is_1d = self._validate_query(v, allow_batch=True)
        sqrt_d = np.sqrt(self.diag_d)
        if is_1d:
            u = arr / sqrt_d
            if self.n_factors == 0:
                return np.ascontiguousarray(u, dtype=np.float64)
            z = u - (u @ self.white_a) @ self.white_g.T
            assert z.shape == (self.n_assets,)
            return np.ascontiguousarray(z, dtype=np.float64)

        u_2d = arr / sqrt_d[None, :]
        if self.n_factors == 0:
            return np.ascontiguousarray(u_2d, dtype=np.float64)
        z_2d = u_2d - (u_2d @ self.white_a) @ self.white_g.T
        assert z_2d.shape == arr.shape
        return np.ascontiguousarray(z_2d, dtype=np.float64)

    def mahalanobis_sq(self, v: np.ndarray) -> float | np.ndarray:
        """Compute squared Mahalanobis norm ``v^T Omega^{-1} v`` for ``[N]`` or ``[B, N]`` in ``O(N K)``."""
        z = self.whiten(v)
        if z.ndim == 1:
            return max(float(np.dot(z, z)), 0.0)
        return np.ascontiguousarray(np.maximum(np.sum(z * z, axis=1), 0.0), dtype=np.float64)

    def mahalanobis_norm(self, v: np.ndarray) -> float | np.ndarray:
        """Compute Mahalanobis norm ``||Omega^{-1/2} v||_2`` for ``[N]`` or ``[B, N]`` in ``O(N K)``."""
        sq = self.mahalanobis_sq(v)
        if isinstance(sq, np.ndarray):
            return np.ascontiguousarray(np.sqrt(sq), dtype=np.float64)
        return math.sqrt(sq)

    def to_dense(self) -> np.ndarray:
        """Materialize dense ``[N, N]`` covariance ``F F^T + diag(d)`` (test and diagnostic use only)."""
        dense = self.factor_loadings_f @ self.factor_loadings_f.T + np.diag(self.diag_d)
        assert dense.shape == (self.n_assets, self.n_assets)
        return np.ascontiguousarray(dense, dtype=np.float64)

    def materialize_woodbury_inv(self) -> np.ndarray:
        """Materialize dense ``[N, N]`` inverse ``D^{-1} - (D^{-1} F L_C^{-T})(D^{-1} F L_C^{-T})^T`` (tests only)."""
        d_inv = 1.0 / self.diag_d
        if self.n_factors == 0:
            return np.diag(d_inv)
        d_inv_f = d_inv[:, None] * self.factor_loadings_f  # [N, K]
        y_t = solve_triangular(self.cap_chol, d_inv_f.T, lower=True, check_finite=False)  # [K, N]
        inv_mat = np.diag(d_inv) - y_t.T @ y_t
        assert inv_mat.shape == (self.n_assets, self.n_assets)
        return np.ascontiguousarray(inv_mat, dtype=np.float64)


def fit_causal_woodbury_covariance(
    std_residuals: np.ndarray,
    sigma_bar_t: np.ndarray,
    *,
    valid_mask_window: np.ndarray | None = None,
    active_mask_t: np.ndarray | None = None,
    n_factors: int = 10,
    min_cov_samples: int = 30,
    psi_floor: float = 1e-4,
    sigma_floor: float = 1e-4,
    cov_shrinkage: float = 0.05,
    adaptive_cov_shrinkage: bool = False,
) -> WoodburyFactorCovariance:
    """Fit causal low-rank + diagonal standardized residual covariance via thin SVD in ``O(M^2 N)``."""
    k_target = int(n_factors)
    min_samples = max(2, int(min_cov_samples))
    shrink = float(cov_shrinkage)
    if k_target < 1:
        raise ValueError(f"n_factors must be >= 1, got {n_factors}")
    if not (0.0 <= shrink < 1.0):
        raise ValueError(f"cov_shrinkage must lie in [0, 1), got {cov_shrinkage}")
    if psi_floor <= 0.0 or sigma_floor <= 0.0:
        raise ValueError(f"psi_floor and sigma_floor must be > 0, got ({psi_floor}, {sigma_floor})")

    sb_t = np.asarray(sigma_bar_t, dtype=np.float64)
    u_win = np.asarray(std_residuals, dtype=np.float64)
    if sb_t.ndim != 1 or sb_t.shape[0] == 0:
        raise ValueError(f"Expected 1D non-empty sigma_bar_t, got shape {sb_t.shape}")
    n_assets = sb_t.shape[0]
    if u_win.ndim != 2 or u_win.shape[1] != n_assets:
        raise ValueError(f"Expected std_residuals shape (M, {n_assets}), got {u_win.shape}")
    m_rows = u_win.shape[0]

    if active_mask_t is None:
        active = np.ones(n_assets, dtype=bool)
    else:
        active = np.asarray(active_mask_t, dtype=bool)
        if active.shape != (n_assets,):
            raise ValueError(f"Expected active_mask_t shape ({n_assets},), got {active.shape}")

    if valid_mask_window is None:
        valid_win = np.isfinite(u_win)
    else:
        vm = np.asarray(valid_mask_window, dtype=bool)
        if vm.shape != (m_rows, n_assets):
            raise ValueError(f"Expected valid_mask_window shape {(m_rows, n_assets)}, got {vm.shape}")
        valid_win = vm & np.isfinite(u_win)

    b_full = np.zeros((n_assets, k_target), dtype=np.float64)
    psi_full = np.ones(n_assets, dtype=np.float64)

    act_idx = np.nonzero(active)[0]
    if act_idx.size == 0 or m_rows == 0:
        return WoodburyFactorCovariance.from_standardized(
            b_full, psi_full, sb_t, psi_floor=psi_floor, sigma_floor=sigma_floor
        )

    u_act = np.where(valid_win[:, act_idx], u_win[:, act_idx], 0.0)
    mask_act = valid_win[:, act_idx]
    counts = np.sum(mask_act, axis=0)  # [N_act]
    has_two = counts >= 2

    safe_counts = np.maximum(counts, 1)
    means = np.sum(u_act, axis=0) / safe_counts
    centered = np.where(mask_act, u_act - means[None, :], 0.0)

    denom = np.sqrt(np.maximum(counts - 1, 1).astype(np.float64))
    x_scaled = np.where(has_two[None, :], centered / denom[None, :], 0.0)
    col_var = np.where(has_two, np.sum(x_scaled * x_scaled, axis=0), 1.0)

    m_eff = int(np.sum(np.any(mask_act, axis=1)))
    if m_rows < min_samples or m_eff < min_samples or not np.any(has_two):
        psi_full[act_idx] = np.maximum(col_var, float(psi_floor))
        return WoodburyFactorCovariance.from_standardized(
            b_full, psi_full, sb_t, psi_floor=psi_floor, sigma_floor=sigma_floor
        )

    _, s_vals, vt = np.linalg.svd(x_scaled, full_matrices=False)
    k_eff = min(k_target, int(s_vals.shape[0]))
    if k_eff > 0:
        vt_k = vt[:k_eff, :].copy()
        # Enforce deterministic factor orientation across LAPACK implementations.
        max_col = np.argmax(np.abs(vt_k), axis=1)
        signs = np.where(vt_k[np.arange(k_eff), max_col] < 0.0, -1.0, 1.0)
        vt_k *= signs[:, None]

        if adaptive_cov_shrinkage:
            n_act = int(act_idx.size)
            delta_eff = max(shrink, min(0.65, float(n_act) / float(n_act + 2 * m_eff)))
        else:
            delta_eff = shrink
        shrink_scale = math.sqrt(1.0 - delta_eff)
        b_act = shrink_scale * (vt_k.T * s_vals[:k_eff][None, :])  # [N_act, k_eff]
        b_act[~has_two, :] = 0.0
        b_full[act_idx, :k_eff] = b_act
        factor_var = np.sum(b_act * b_act, axis=1)
    else:
        factor_var = np.zeros(act_idx.size, dtype=np.float64)

    psi_act = np.maximum(col_var - factor_var, float(psi_floor))
    psi_full[act_idx] = psi_act

    # Inactive assets stay strictly isolated: b_std = 0.0, psi_std = 1.0.
    b_full[~active, :] = 0.0
    psi_full[~active] = 1.0

    return WoodburyFactorCovariance.from_standardized(
        b_full, psi_full, sb_t, psi_floor=psi_floor, sigma_floor=sigma_floor
    )


__all__ = [
    "WoodburyFactorCovariance",
    "aggregate_targets_funnel",
    "apply_causal_ewma_scale",
    "apply_event_gated_ewma_scale",
    "causal_calibration_indices",
    "compute_downside_es_scale",
    "compute_quantile_spread_scale",
    "compute_trajectory_funnel_weights",
    "extract_stage1_funnel_inputs",
    "fit_causal_woodbury_covariance",
    "split_val2_lora_and_warmup",
]
