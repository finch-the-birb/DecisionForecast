"""Stage 2 causal conformal calibration ladder (Cal-0..Cal-5) and coverage evaluation.

Grounded in:
- [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6, 23 | Alg. 1 & App. C.2]
- [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5]
- [models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

from src.stage2.contracts import CALIBRATION_LEVELS, CalibrationLevel, Stage2Config
from src.stage2.covariance import (
    WoodburyFactorCovariance,
    causal_calibration_indices,
    fit_causal_woodbury_covariance,
)


@dataclass(frozen=True)
class ConformalSetStep:
    """Per-step causal uncertainty set specification across ``Cal-0..Cal-5``."""

    cal_level: CalibrationLevel
    step_idx: int
    alpha_t: float
    radius: float
    joint_radius: float
    box_lower: np.ndarray | None
    joint_box_lower: np.ndarray | None
    joint_box_upper: np.ndarray | None
    exo_shock_z: float
    n_cal_samples: int
    alpha_saturated: bool = False
    n_alpha_saturations: int = 0


def summarize_alpha_telemetry(steps: Sequence[ConformalSetStep]) -> dict[str, int | float]:
    """Summarize alpha saturation count and min/max ``alpha_t`` across calibration steps."""
    if not steps:
        return {"n_alpha_saturations": 0, "min_alpha_t": 0.0, "max_alpha_t": 0.0}
    alphas = [float(s.alpha_t) for s in steps]
    n_sat = sum(1 for s in steps if bool(s.alpha_saturated))
    return {
        "n_alpha_saturations": int(n_sat),
        "min_alpha_t": float(min(alphas)),
        "max_alpha_t": float(max(alphas)),
    }


def finite_sample_conformal_quantile(scores: np.ndarray, alpha_tail: float) -> float:
    """Compute Romano et al. (2019) finite-sample ``ceil((1 - alpha)(m + 1))`` order statistic."""
    arr = np.asarray(scores, dtype=np.float64)
    a_val = float(alpha_tail)
    if arr.ndim != 1 or not math.isfinite(a_val) or not (0.0 <= a_val <= 1.0):
        raise ValueError(f"Expected 1D scores and alpha_tail in [0, 1], got {arr.shape} and {alpha_tail}")
    finite = arr[np.isfinite(arr)]
    m = int(finite.size)
    if m == 0:
        raise ValueError("scores must contain at least one finite value")
    k_raw = math.ceil((1.0 - a_val) * (m + 1))
    order_idx = min(m, max(1, k_raw)) - 1
    return float(np.partition(finite, order_idx)[order_idx])


def conformal_superquantile(scores: np.ndarray, alpha_tail: float) -> float:
    """Compute CVaR-CQR upper-tail superquantile mean over ``S_{(k..m)}`` dominating the conformal quantile."""
    arr = np.asarray(scores, dtype=np.float64)
    a_val = float(alpha_tail)
    if arr.ndim != 1 or not math.isfinite(a_val) or not (0.0 <= a_val <= 1.0):
        raise ValueError(f"Expected 1D scores and alpha_tail in [0, 1], got {arr.shape} and {alpha_tail}")
    finite = arr[np.isfinite(arr)]
    m = int(finite.size)
    if m == 0:
        raise ValueError("scores must contain at least one finite value")
    k_raw = math.ceil((1.0 - a_val) * (m + 1))
    start_idx = min(m, max(1, k_raw)) - 1
    part = np.partition(finite, start_idx)
    return float(np.mean(part[start_idx:]))


def _scalar_norm(val: float | np.ndarray) -> float:
    if isinstance(val, np.ndarray):
        return float(val.item())
    return float(val)


def _prepare_exo_series(
    sigma_clamped: np.ndarray,
    valid_mask: np.ndarray,
    msg_vol: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build strictly-causal per-step aggregate log-volatility and optional message-volume 1D series."""
    t_len, n_assets = sigma_clamped.shape
    log_sig = np.log(sigma_clamped)
    vol_series = np.zeros(t_len, dtype=np.float64)
    for s in range(t_len):
        act_s = valid_mask[s]
        vol_series[s] = float(np.mean(log_sig[s, act_s])) if np.any(act_s) else float(np.mean(log_sig[s]))

    if msg_vol is None:
        return vol_series, None

    mv = np.asarray(msg_vol, dtype=np.float64)
    if mv.ndim == 1 and mv.shape == (t_len,):
        news_series = np.where(np.isfinite(mv), mv, 0.0)
        return vol_series, np.ascontiguousarray(news_series, dtype=np.float64)
    if mv.ndim == 2 and mv.shape == (t_len, n_assets):
        news_series = np.zeros(t_len, dtype=np.float64)
        for s in range(t_len):
            mask_s = valid_mask[s] & np.isfinite(mv[s])
            news_series[s] = float(np.mean(mv[s, mask_s])) if np.any(mask_s) else 0.0
        return vol_series, news_series
    raise ValueError(f"Expected msg_vol shape ({t_len},) or ({t_len}, {n_assets}), got {mv.shape}")


def _trailing_zscore(series: np.ndarray, t: int, window_size: int) -> float:
    start = max(0, t - window_size)
    if t - start < 5:
        return 0.0
    hist = series[start:t]
    sd = float(np.std(hist, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    mu = float(np.mean(hist))
    z = (float(series[t]) - mu) / max(sd, 1e-6)
    return float(np.clip(z, -5.0, 5.0)) if math.isfinite(z) else 0.0


def _compute_exo_shock_z(
    t: int,
    vol_series: np.ndarray,
    news_series: np.ndarray | None,
    cfg: Stage2Config,
) -> float:
    z_vol = _trailing_zscore(vol_series, t, cfg.cal_window)
    if news_series is None:
        return z_vol if cfg.exo_aci_vol_weight > 0.0 else 0.0
    z_news = _trailing_zscore(news_series, t, cfg.cal_window)
    w_v = float(cfg.exo_aci_vol_weight)
    w_n = float(cfg.exo_aci_news_weight)
    w_sum = w_v + w_n
    if w_sum <= 0.0:
        return 0.0
    return float((w_v * z_vol + w_n * z_news) / w_sum)


def _compute_box_step_bounds(
    *,
    std_resid_win: np.ndarray,
    valid_obs_win: np.ndarray,
    mu_t: np.ndarray,
    sb_t: np.ndarray,
    active_t: np.ndarray,
    alpha_box: float,
    pool_shrink_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Compute one-sided ``box_lower`` and two-sided ``[joint_box_lower, joint_box_upper]`` with pool shrinkage."""
    n_assets = mu_t.shape[0]
    n_active = max(int(np.sum(active_t)), 1)
    a_one = float(np.clip(alpha_box, 1e-12, 1.0 - 1e-12))
    a_two = 0.5 * a_one
    lam = float(pool_shrink_lambda)

    e_down = -std_resid_win  # (mu - y) / sigma
    e_up = std_resid_win  # (y - mu) / sigma
    n_cal_rows = int(np.sum(np.any(valid_obs_win, axis=1))) if valid_obs_win.shape[0] > 0 else 0

    pooled_mask = valid_obs_win & active_t[None, :]
    if not np.any(pooled_mask):
        pooled_mask = valid_obs_win

    if np.any(pooled_mask):
        pool_down_vals = e_down[pooled_mask]
        pool_up_vals = e_up[pooled_mask]
        q_one_pool = finite_sample_conformal_quantile(pool_down_vals, a_one)
        q_two_down_pool = finite_sample_conformal_quantile(pool_down_vals, a_two)
        q_two_up_pool = finite_sample_conformal_quantile(pool_up_vals, a_two)

        q_one_indiv = np.full(n_assets, q_one_pool, dtype=np.float64)
        q_two_down_indiv = np.full(n_assets, q_two_down_pool, dtype=np.float64)
        q_two_up_indiv = np.full(n_assets, q_two_up_pool, dtype=np.float64)

        if lam < 1.0:
            for k in np.nonzero(active_t)[0]:
                mk = valid_obs_win[:, k]
                if np.any(mk):
                    ed_k = e_down[mk, k]
                    eu_k = e_up[mk, k]
                    q_one_indiv[k] = finite_sample_conformal_quantile(ed_k, a_one)
                    q_two_down_indiv[k] = finite_sample_conformal_quantile(ed_k, a_two)
                    q_two_up_indiv[k] = finite_sample_conformal_quantile(eu_k, a_two)

        q_one = (1.0 - lam) * q_one_indiv + lam * q_one_pool
        q_two_down = (1.0 - lam) * q_two_down_indiv + lam * q_two_down_pool
        q_two_up = (1.0 - lam) * q_two_up_indiv + lam * q_two_up_pool
    else:
        q_one_pool = float(stats.norm.ppf(1.0 - a_one))
        q_two_down_pool = float(stats.norm.ppf(1.0 - a_two))
        q_two_up_pool = q_two_down_pool
        q_one = np.full(n_assets, q_one_pool, dtype=np.float64)
        q_two_down = np.full(n_assets, q_two_down_pool, dtype=np.float64)
        q_two_up = np.full(n_assets, q_two_up_pool, dtype=np.float64)

    box_lower = np.ascontiguousarray(mu_t - q_one * sb_t, dtype=np.float64)
    raw_jl = mu_t - q_two_down * sb_t
    raw_ju = mu_t + q_two_up * sb_t
    mid = 0.5 * (raw_jl + raw_ju)
    inverted = raw_jl > raw_ju
    joint_box_lower = np.ascontiguousarray(np.where(inverted, mid, raw_jl), dtype=np.float64)
    joint_box_upper = np.ascontiguousarray(np.where(inverted, mid, raw_ju), dtype=np.float64)

    joint_r = float(math.sqrt(n_active) * max(0.5 * (q_two_down_pool + q_two_up_pool), 0.0))
    return box_lower, joint_box_lower, joint_box_upper, float(q_one_pool), joint_r, n_cal_rows


def run_causal_calibration_ladder(
    mu_bar: np.ndarray,
    sigma_bar: np.ndarray,
    y_fun: np.ndarray,
    *,
    valid_mask: np.ndarray,
    cal_level: CalibrationLevel,
    cfg: Stage2Config,
    eval_start_idx: int,
    horizon_lag: int | None = None,
    msg_vol: np.ndarray | None = None,
    date_idx: np.ndarray | None = None,
) -> tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]]:
    """Run causal ``Cal-0..Cal-5`` uncertainty set & Woodbury covariance estimation from ``eval_start_idx``."""
    if cal_level not in CALIBRATION_LEVELS:
        raise ValueError(f"cal_level must be one of {CALIBRATION_LEVELS}, got {cal_level!r}")

    mu_arr = np.asarray(mu_bar, dtype=np.float64)
    sig_arr = np.asarray(sigma_bar, dtype=np.float64)
    y_arr = np.asarray(y_fun, dtype=np.float64)
    vm_arr = np.asarray(valid_mask, dtype=bool)
    if mu_arr.ndim != 2 or mu_arr.shape[0] == 0 or mu_arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D [T, N] mu_bar, got shape {mu_arr.shape}")
    t_len, n_assets = mu_arr.shape
    if sig_arr.shape != (t_len, n_assets) or y_arr.shape != (t_len, n_assets) or vm_arr.shape != (t_len, n_assets):
        raise ValueError(
            f"Shape mismatch across mu_bar={mu_arr.shape}, sigma_bar={sig_arr.shape}, "
            f"y_fun={y_arr.shape}, valid_mask={vm_arr.shape}"
        )

    start_int = int(eval_start_idx)
    if not (0 <= start_int <= t_len):
        raise ValueError(f"eval_start_idx={eval_start_idx} out of range [0, {t_len}]")
    h_lag = int(cfg.horizon if horizon_lag is None else horizon_lag)
    if h_lag < 1:
        raise ValueError(f"horizon_lag must be >= 1, got {h_lag}")

    date_arr: np.ndarray | None = None
    if date_idx is not None:
        date_arr = np.asarray(date_idx, dtype=np.int64)
        if date_arr.ndim != 1 or date_arr.shape[0] != t_len:
            raise ValueError(f"Expected 1D date_idx of shape ({t_len},), got {date_arr.shape}")
        if t_len > 1 and np.any(np.diff(date_arr) < 0):
            raise ValueError("date_idx must be non-decreasing")

    sb_all = np.where(np.isfinite(sig_arr), np.maximum(sig_arr, cfg.sigma_floor), cfg.sigma_floor)
    mu_clean = np.where(np.isfinite(mu_arr), mu_arr, 0.0)
    vol_series, news_series = _prepare_exo_series(sb_all, vm_arr, msg_vol)

    # Strictly causal buffers populated ONLY when outcomes mature (never reading future y_fun).
    std_resid = np.zeros((t_len, n_assets), dtype=np.float64)
    valid_obs = np.zeros((t_len, n_assets), dtype=bool)
    realized_scores = np.full(t_len, np.nan, dtype=np.float64)
    score_valid = np.zeros(t_len, dtype=bool)
    is_factor_cov = np.zeros(t_len, dtype=bool)
    cov_sample_count = np.zeros(t_len, dtype=np.int64)
    applied_radius = np.full(t_len, np.nan, dtype=np.float64)
    past_covs: list[WoodburyFactorCovariance] = []

    alpha_curr = float(np.clip(cfg.alpha, cfg.alpha_min, cfg.alpha_max))
    n_alpha_saturations = 0
    next_reveal = 0
    min_req = max(2, int(cfg.min_cov_samples))

    out_steps: list[ConformalSetStep] = []
    out_covs: list[WoodburyFactorCovariance] = []

    for t in range(t_len):
        # 1. Reveal newly matured outcomes strictly satisfying maturity condition.
        if date_arr is None:
            lag = t - h_lag
            reveal_indices = [lag] if lag >= 0 else []
        else:
            reveal_indices = []
            t_date = int(date_arr[t])
            while next_reveal < t and int(date_arr[next_reveal]) + h_lag <= t_date:
                reveal_indices.append(next_reveal)
                next_reveal += 1

        for lag in reveal_indices:
            obs_lag = vm_arr[lag] & np.isfinite(y_arr[lag]) & np.isfinite(mu_arr[lag])
            valid_obs[lag] = obs_lag
            resid_lag = np.where(obs_lag, y_arr[lag] - mu_clean[lag], 0.0)
            std_resid[lag] = np.where(obs_lag, resid_lag / sb_all[lag], 0.0)
            if np.any(obs_lag):
                s_lag = _scalar_norm(past_covs[lag].mahalanobis_norm(resid_lag))
                realized_scores[lag] = s_lag
                score_valid[lag] = True
                if (
                    cal_level in ("Cal-3", "Cal-4", "Cal-5")
                    and cfg.aci_gamma > 0.0
                    and math.isfinite(applied_radius[lag])
                ):
                    err_lag = 1.0 if s_lag > applied_radius[lag] else 0.0
                    alpha_curr = float(
                        np.clip(alpha_curr + cfg.aci_gamma * (cfg.alpha - err_lag), cfg.alpha_min, cfg.alpha_max)
                    )

        # 2. Fit step-t causal Woodbury covariance strictly on cal_idx.
        active_t = vm_arr[t] & np.isfinite(mu_arr[t])
        n_active = max(int(np.sum(active_t)), 1)
        cal_idx = causal_calibration_indices(t, h_lag, cfg.cal_window, min_idx=0, date_idx=date_arr)

        u_win = std_resid[cal_idx]
        v_win = valid_obs[cal_idx]
        cov_t = fit_causal_woodbury_covariance(
            u_win,
            sb_all[t],
            valid_mask_window=v_win,
            active_mask_t=active_t,
            n_factors=cfg.n_factors,
            min_cov_samples=cfg.min_cov_samples,
            psi_floor=cfg.psi_floor,
            sigma_floor=cfg.sigma_floor,
            cov_shrinkage=cfg.cov_shrinkage,
            adaptive_cov_shrinkage=cfg.adaptive_cov_shrinkage,
        )
        if cal_idx.size > 0 and np.any(active_t):
            v_act = v_win[:, active_t]
            m_eff_t = int(np.sum(np.any(v_act, axis=1)))
            has_two_t = bool(np.any(np.sum(v_act, axis=0) >= 2))
            cov_sample_count[t] = m_eff_t
            is_factor_cov[t] = bool(cal_idx.size >= min_req and m_eff_t >= min_req and has_two_t)
        past_covs.append(cov_t)

        # 3. Calibrate step-t uncertainty set on out-of-sample scores {S_i}.
        box_l: np.ndarray | None = None
        j_box_l: np.ndarray | None = None
        j_box_u: np.ndarray | None = None
        exo_z = 0.0

        if cal_level == "Cal-0":
            alpha_step = float(cfg.alpha)
            r_t = float(stats.norm.ppf(1.0 - alpha_step))
            joint_r_t = float(math.sqrt(stats.chi2.ppf(1.0 - alpha_step, df=n_active)))
            n_cal = int(np.sum(score_valid[cal_idx]))
        elif cal_level in ("Cal-1", "Cal-2"):
            alpha_box = float(cfg.alpha) if cal_level == "Cal-1" else float(cfg.alpha) / float(n_active)
            alpha_step = alpha_box
            if t >= start_int:
                box_l, j_box_l, j_box_u, r_t, joint_r_t, n_cal = _compute_box_step_bounds(
                    std_resid_win=u_win,
                    valid_obs_win=v_win,
                    mu_t=mu_clean[t],
                    sb_t=sb_all[t],
                    active_t=active_t,
                    alpha_box=alpha_box,
                    pool_shrink_lambda=cfg.pool_shrink_lambda,
                )
            else:
                r_t = 0.0
                joint_r_t = 0.0
                n_cal = 0
        else:
            avail_idx = cal_idx[score_valid[cal_idx]]
            burnin_req = max(int(cfg.min_score_burnin), min_req)
            mature_idx = avail_idx[is_factor_cov[avail_idx] & (cov_sample_count[avail_idx] >= burnin_req)]
            if mature_idx.size >= min_req:
                pool_idx = mature_idx
            elif is_factor_cov[t]:
                factor_idx = avail_idx[is_factor_cov[avail_idx]]
                pool_idx = factor_idx if factor_idx.size >= min_req else avail_idx
            else:
                pool_idx = avail_idx
            pool_scores = realized_scores[pool_idx]
            n_cal = int(pool_scores.size)

            if cal_level == "Cal-5":
                exo_z = _compute_exo_shock_z(t, vol_series, news_series, cfg)
                alpha_step = float(
                    np.clip(
                        alpha_curr * math.exp(-cfg.exo_aci_kappa * max(exo_z, 0.0)),
                        cfg.alpha_min,
                        cfg.alpha_max,
                    )
                )
            else:
                alpha_step = alpha_curr

            if n_cal > 0:
                if cal_level == "Cal-3":
                    r_t = finite_sample_conformal_quantile(pool_scores, alpha_step)
                else:
                    r_t = conformal_superquantile(pool_scores, alpha_step)
            else:
                r_t = float(math.sqrt(stats.chi2.ppf(1.0 - alpha_step, df=n_active)))

            joint_r_t = r_t
            applied_radius[t] = r_t

        if t >= start_int:
            alpha_sat_t = bool(
                cal_level in ("Cal-3", "Cal-4", "Cal-5")
                and (alpha_step <= float(cfg.alpha_min) + 1e-12 or alpha_step >= float(cfg.alpha_max) - 1e-12)
            )
            if alpha_sat_t:
                n_alpha_saturations += 1
            out_steps.append(
                ConformalSetStep(
                    cal_level=cal_level,
                    step_idx=t,
                    alpha_t=alpha_step,
                    radius=r_t,
                    joint_radius=joint_r_t,
                    box_lower=box_l,
                    joint_box_lower=j_box_l,
                    joint_box_upper=j_box_u,
                    exo_shock_z=exo_z,
                    n_cal_samples=n_cal,
                    alpha_saturated=alpha_sat_t,
                    n_alpha_saturations=n_alpha_saturations,
                )
            )
            out_covs.append(cov_t)

    expected_len = t_len - start_int
    assert len(out_steps) == expected_len and len(out_covs) == expected_len
    return out_steps, out_covs


def evaluate_calibration_step_coverage(
    step: ConformalSetStep,
    cov: WoodburyFactorCovariance,
    mu_bar_t: np.ndarray,
    y_fun_t: np.ndarray,
    *,
    active_mask_t: np.ndarray,
    weights_simplex: np.ndarray | None = None,
    eps_w: float = 1e-8,
) -> tuple[bool, bool, float]:
    """Evaluate ``(covered_joint, covered_portfolio_bound, realized_mahalanobis_score)`` for step ``t``."""
    mu_t = np.asarray(mu_bar_t, dtype=np.float64)
    y_t = np.asarray(y_fun_t, dtype=np.float64)
    act_raw = np.asarray(active_mask_t, dtype=bool)
    n_assets = cov.n_assets
    if mu_t.shape != (n_assets,) or y_t.shape != (n_assets,) or act_raw.shape != (n_assets,):
        raise ValueError(
            f"Expected 1D ({n_assets},) arrays for mu_bar_t, y_fun_t, active_mask_t; "
            f"got {mu_t.shape}, {y_t.shape}, {act_raw.shape}"
        )
    if eps_w < 0.0 or not math.isfinite(eps_w):
        raise ValueError(f"eps_w must be finite and >= 0, got {eps_w}")

    act = act_raw & np.isfinite(mu_t) & np.isfinite(y_t)
    resid = np.where(act, y_t - mu_t, 0.0)
    realized_score = _scalar_norm(cov.mahalanobis_norm(resid))

    if step.cal_level in ("Cal-1", "Cal-2") and step.joint_box_lower is not None and step.joint_box_upper is not None:
        if not np.any(act):
            covered_joint = True
        else:
            in_low = y_t[act] >= step.joint_box_lower[act] - 1e-12
            in_high = y_t[act] <= step.joint_box_upper[act] + 1e-12
            covered_joint = bool(np.all(in_low & in_high))
    else:
        covered_joint = bool(realized_score <= float(step.joint_radius) + 1e-12)

    if weights_simplex is None:
        n_act = int(np.sum(act))
        w = act.astype(np.float64) / float(n_act) if n_act > 0 else np.zeros(n_assets, dtype=np.float64)
    else:
        w_in = np.asarray(weights_simplex, dtype=np.float64)
        if w_in.shape != (n_assets,):
            raise ValueError(f"Expected weights_simplex shape ({n_assets},), got {w_in.shape}")
        w = np.where(act, w_in, 0.0)

    if not np.any(act):
        return covered_joint, True, realized_score

    realized_port = float(np.dot(w, np.where(act, y_t, 0.0)))
    if step.cal_level in ("Cal-1", "Cal-2") and step.box_lower is not None:
        bound_low = float(np.dot(w, np.where(act, step.box_lower, 0.0)))
    else:
        exp_ret = float(np.dot(w, np.where(act, mu_t, 0.0)))
        ellip_sigma = math.sqrt(cov.quad_form(w) + float(eps_w))
        bound_low = exp_ret - float(step.radius) * ellip_sigma

    covered_portfolio_bound = bool(realized_port >= bound_low - 1e-12)
    return covered_joint, covered_portfolio_bound, realized_score
