"""Stage 2 walk-forward daily MTM backtest simulator, classical baselines, and ablation ladders.

Grounded in:
- Ledoit & Wolf (2008), *Robust performance hypothesis testing with the Sharpe ratio*
  (circular block bootstrap two-sided Sharpe difference p-values).
- Chen et al. (2025), *Adaptive Alpha Weighting with PPO*
  [models/algo_traiding/Chen_2025_Adaptive_Alpha_PPO.pdf | p. 13 | Sec. 3.4.4]
  (daily mark-to-market drifted weights, proportional transaction costs, and downside tail metrics).
- Yeh et al. (2025), *End-to-End Conformal Calibration for Optimization Under Uncertainty*
  [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6-7, 19, 25]
  (selection-bias-invariant ellipsoidal SOCP vs. marginal box optimization and detached-radius LoRA).

Sign convention for tail risk metrics:
- ``var_5pct`` and ``cvar_5pct`` report realized daily 95% VaR and CVaR on the loss scale
  ``loss_d = -r_{p,net,d}`` (positive values denote daily portfolio losses, with ``cvar_5pct >= var_5pct``).
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast, overload

import numpy as np
import torch
from scipy import stats  # type: ignore[import-untyped]
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]

from src.stage1.contracts import Stage1Output
from src.stage2.conformal_set import (
    ConformalSetStep,
    conformal_superquantile,
    evaluate_calibration_step_coverage,
    finite_sample_conformal_quantile,
    run_causal_calibration_ladder,
)
from src.stage2.contracts import (
    CALIBRATION_LEVELS,
    CLASSICAL_BASELINES,
    PORTFOLIO_LEVELS,
    STAGE2_DEFAULT_QUANTILES,
    CalibrationLevel,
    ClassicalBaselineName,
    PortfolioLevel,
    PortfolioStepOutput,
    Stage2BacktestSummary,
    Stage2Config,
)
from src.stage2.covariance import (
    WoodburyFactorCovariance,
    aggregate_targets_funnel,
    causal_calibration_indices,
    compute_trajectory_funnel_weights,
    extract_stage1_funnel_inputs,
    split_val2_lora_and_warmup,
)
from src.stage2.lora_adapter import fit_val2_detached_lora
from src.stage2.socp_solver import (
    SOCPMode,
    SOCPSolveResult,
    SolverBackend,
    project_simplex,
    solve_historical_min_cvar_simplex,
    solve_min_variance_simplex,
    solve_risk_parity_simplex,
    solve_smooth_socp,
)

_TRADING_DAYS_PER_YEAR: float = 252.0
_SQRT_252: float = math.sqrt(_TRADING_DAYS_PER_YEAR)


def _as_float64(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return np.ascontiguousarray(arr.detach().cpu().numpy(), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_bool_mask(mask: np.ndarray | torch.Tensor | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    arr = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    out = np.ascontiguousarray(arr, dtype=bool)
    if out.shape != shape:
        raise ValueError(f"Expected valid_mask shape {shape}, got {out.shape}")
    return out


def ledoit_wolf_sharpe_bootstrap_pvalue(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    block_len: int = 10,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Studentized circular block bootstrap test for annualized Sharpe difference (Ledoit & Wolf, 2008, Sec. 3.2).

    Parameters
    ----------
    ret_a, ret_b:
        Paired 1D daily excess return arrays ``[T]``.
    block_len:
        Circular block length ``b >= 1`` (clamped to ``[1, max(1, T // 2)]`` so ``K >= 2`` blocks).
    n_boot:
        Number of circular block bootstrap replications.
    seed:
        Deterministic PRNG seed for ``np.random.default_rng``.

    Returns
    -------
    tuple[float, float]
        ``(delta_sharpe_annualized, p_value_two_sided)`` where ``p_value_two_sided`` lies in ``(0, 1]``.
        Returns ``(0.0, 1.0)`` safely when ``T < 4`` or either series has near-zero variance.
    """
    a_raw = np.asarray(ret_a, dtype=np.float64)
    b_raw = np.asarray(ret_b, dtype=np.float64)
    if a_raw.ndim != 1 or b_raw.ndim != 1 or a_raw.shape != b_raw.shape:
        raise ValueError(f"ret_a and ret_b must be matching 1D arrays, got {a_raw.shape} vs {b_raw.shape}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    finite = np.isfinite(a_raw) & np.isfinite(b_raw)
    a = np.ascontiguousarray(a_raw[finite], dtype=np.float64)
    b = np.ascontiguousarray(b_raw[finite], dtype=np.float64)
    t_len = int(a.size)
    if t_len < 4:
        return 0.0, 1.0

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    if not math.isfinite(std_a) or not math.isfinite(std_b) or std_a <= 1e-12 or std_b <= 1e-12:
        return 0.0, 1.0
    if np.allclose(a, b, rtol=0.0, atol=1e-15):
        return 0.0, 1.0

    sr_a = _SQRT_252 * (float(np.mean(a)) / std_a)
    sr_b = _SQRT_252 * (float(np.mean(b)) / std_b)
    delta_obs = float(sr_a - sr_b)
    if not math.isfinite(delta_obs) or abs(delta_obs) <= 1e-15:
        return 0.0, 1.0

    v_mat = np.column_stack([a, b, a * a, b * b])  # [T, 4]
    nu_hat = np.mean(v_mat, axis=0)
    mu_a, mu_b, gam_a, gam_b = float(nu_hat[0]), float(nu_hat[1]), float(nu_hat[2]), float(nu_hat[3])
    var_a = gam_a - mu_a * mu_a
    var_b = gam_b - mu_b * mu_b
    if var_a <= 1e-24 or var_b <= 1e-24:
        return 0.0, 1.0

    delta_raw = mu_a / math.sqrt(var_a) - mu_b / math.sqrt(var_b)
    if not math.isfinite(delta_raw) or abs(delta_raw) <= 1e-15:
        return 0.0, 1.0

    va_15 = var_a**1.5
    vb_15 = var_b**1.5
    grad_f = np.array(
        [
            gam_a / va_15,
            -gam_b / vb_15,
            -0.5 * mu_a / va_15,
            0.5 * mu_b / vb_15,
        ],
        dtype=np.float64,
    )

    b_len = min(max(1, int(block_len)), max(1, t_len // 2))
    n_reps = int(n_boot)
    n_blocks = math.ceil(t_len / b_len)
    t_tilde = n_blocks * b_len

    lag_l = min(b_len, t_len - 1)
    g = (v_mat - nu_hat[None, :]) @ grad_f  # [T]
    psi_obs = float(np.dot(g, g)) / float(t_len)
    for j in range(1, lag_l + 1):
        w_j = 1.0 - float(j) / float(lag_l + 1)
        psi_obs += 2.0 * w_j * (float(np.dot(g[j:], g[:-j])) / float(t_len))
    se_obs = math.sqrt(max(psi_obs, 0.0) / float(t_len))

    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, t_len, size=(n_reps, n_blocks), dtype=np.int64)
    idx_blk = (starts[:, :, None] + np.arange(b_len, dtype=np.int64)[None, None, :]) % t_len  # [M, K, b_len]

    v_blk = v_mat[idx_blk]  # [M, K, b_len, 4]
    nu_star = np.mean(v_blk, axis=(1, 2))  # [M, 4]
    mu_a_s = nu_star[:, 0]
    mu_b_s = nu_star[:, 1]
    gam_a_s = nu_star[:, 2]
    gam_b_s = nu_star[:, 3]
    var_a_s = gam_a_s - mu_a_s * mu_a_s
    var_b_s = gam_b_s - mu_b_s * mu_b_s

    safe_va_s = np.maximum(var_a_s, 1e-24)
    safe_vb_s = np.maximum(var_b_s, 1e-24)
    delta_star = mu_a_s / np.sqrt(safe_va_s) - mu_b_s / np.sqrt(safe_vb_s)

    va_s_15 = safe_va_s**1.5
    vb_s_15 = safe_vb_s**1.5
    grad_star = np.column_stack(
        [
            gam_a_s / va_s_15,
            -gam_b_s / vb_s_15,
            -0.5 * mu_a_s / va_s_15,
            0.5 * mu_b_s / vb_s_15,
        ]
    )  # [M, 4]

    block_sums = np.sum(v_blk - nu_star[:, None, None, :], axis=2) / math.sqrt(float(b_len))  # [M, K, 4]
    eta_mk = np.einsum("mkc,mc->mk", block_sums, grad_star)  # [M, K]
    psi_star = np.mean(eta_mk * eta_mk, axis=1)  # [M]
    se_star = np.sqrt(np.maximum(psi_star, 0.0) / float(t_tilde))  # [M]

    if not math.isfinite(se_obs) or se_obs <= 1e-15:
        valid_unstud = (var_a_s > 1e-24) & (var_b_s > 1e-24) & np.isfinite(delta_star)
        diff_unstud = np.where(valid_unstud, np.abs(delta_star - delta_raw), abs(delta_raw))
        exceed = int(np.sum(diff_unstud >= abs(delta_raw) - 1e-12))
    else:
        d_obs = abs(delta_raw) / se_obs
        valid_m = (var_a_s > 1e-24) & (var_b_s > 1e-24) & (se_star > 1e-15) & np.isfinite(se_star)
        d_star = np.where(valid_m, np.abs(delta_star - delta_raw) / np.maximum(se_star, 1e-15), d_obs)
        exceed = int(np.sum(d_star >= d_obs - 1e-12))

    pval = float((1 + exceed) / (n_reps + 1))
    return delta_obs, float(np.clip(pval, 0.0, 1.0))


def extract_daily_simple_returns(
    targets: np.ndarray | torch.Tensor,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 1-day simple returns ``expm1(clip(targets[:, :, 0], -5, 5))`` masked to ``0.0`` on invalid cells."""
    arr = _as_float64(targets)
    if arr.ndim != 3 or arr.shape[2] < 1:
        raise ValueError(f"Expected 3D targets [T, N, H>=1], got shape {arr.shape}")
    t_len, n_assets, _ = arr.shape

    r_log_1d = arr[:, :, 0]
    finite = np.isfinite(r_log_1d)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (t_len, n_assets):
            raise ValueError(f"Expected valid_mask shape {(t_len, n_assets)}, got {vm.shape}")
        tradable = finite & vm
    else:
        tradable = finite

    clipped = np.clip(np.where(tradable, r_log_1d, 0.0), -5.0, 5.0)
    daily_ret = np.where(tradable, np.expm1(clipped), 0.0)
    assert daily_ret.shape == (t_len, n_assets)
    return np.ascontiguousarray(daily_ret, dtype=np.float64)


def build_causal_forecast_h_repr(
    stage1_out: Stage1Output,
    sigma_bar: np.ndarray,
    *,
    funnel_weights: np.ndarray,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    alpha: float = 0.10,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Build deterministic point-in-time ``[T, N, 4]`` embeddings from ``(q_50, sigma_bar, upper_spread, lower_spread)``.

    Each time step ``t`` depends exclusively on step ``t``'s Stage 1 forecast quantiles and scale ``sigma_bar[t]``
    (zero temporal lookahead across rows).
    """
    q_hat = _as_float64(stage1_out.q_hat)
    if q_hat.ndim != 4:
        raise ValueError(f"Expected 4D q_hat [T, N, H, Q], got {q_hat.shape}")
    t_len, n_assets, h_len, q_len = q_hat.shape
    sb = np.asarray(sigma_bar, dtype=np.float64)
    if sb.shape != (t_len, n_assets):
        raise ValueError(f"Expected sigma_bar shape {(t_len, n_assets)}, got {sb.shape}")

    taus = np.asarray(tuple(float(q) for q in quantiles), dtype=np.float64)
    if taus.shape != (q_len,):
        raise ValueError(f"quantiles length {taus.size} != Q={q_len}")

    w = np.asarray(funnel_weights, dtype=np.float64)
    if w.shape != (h_len,):
        raise ValueError(f"funnel_weights shape {w.shape} != ({h_len},)")

    idx_med = int(np.argmin(np.abs(taus - 0.50)))
    idx_low = int(np.argmin(np.abs(taus - 0.5 * float(alpha))))
    idx_high = int(np.argmin(np.abs(taus - (1.0 - 0.5 * float(alpha)))))

    q_clean = np.where(np.isfinite(q_hat), q_hat, 0.0)
    q50_fun = np.tensordot(q_clean[:, :, :, idx_med], w, axes=([2], [0]))  # [T, N]
    q_low_fun = np.tensordot(q_clean[:, :, :, idx_low], w, axes=([2], [0]))  # [T, N]
    q_high_fun = np.tensordot(q_clean[:, :, :, idx_high], w, axes=([2], [0]))  # [T, N]

    sb_safe = np.maximum(np.where(np.isfinite(sb), sb, float(sigma_floor)), float(sigma_floor))
    upper_spread = np.maximum(q_high_fun - q50_fun, 0.0)
    lower_spread = np.maximum(q50_fun - q_low_fun, 0.0)

    # Scale-normalized point-in-time features keep O(1) conditioning for detached-radius LoRA gradients.
    cs_mean_sb = np.maximum(np.mean(sb_safe, axis=1, keepdims=True), float(sigma_floor))
    feat_q50 = np.clip(q50_fun / sb_safe, -10.0, 10.0)
    feat_sig = np.clip(sb_safe / cs_mean_sb, 0.0, 10.0)
    feat_up = np.clip(upper_spread / sb_safe, 0.0, 10.0)
    feat_down = np.clip(lower_spread / sb_safe, 0.0, 10.0)

    h_repr = np.stack([feat_q50, feat_sig, feat_up, feat_down], axis=-1)
    assert h_repr.shape == (t_len, n_assets, 4)
    return np.ascontiguousarray(h_repr, dtype=np.float64)


def solve_calibration_portfolio_step(
    step: ConformalSetStep,
    cov: WoodburyFactorCovariance,
    mu_bar_t: np.ndarray,
    *,
    active_mask_t: np.ndarray,
    cfg: Stage2Config,
    w_prev: np.ndarray | None = None,
    mode_override: SOCPMode | None = None,
    lambda_tc: float = 0.0,
    lambda_div: float = 0.0,
    tau_risk: float | None = None,
    tol: float | None = None,
    max_iter: int | None = None,
    init_w: np.ndarray | None = None,
) -> SOCPSolveResult:
    """Solve the Stage 2 portfolio problem corresponding to a ``ConformalSetStep`` (ellipsoid, box, or Markowitz)."""
    resolved_mode: SOCPMode
    if mode_override is not None:
        resolved_mode = mode_override
    elif step.cal_level in ("Cal-1", "Cal-2") and step.box_lower is not None:
        resolved_mode = "box_lp"
    else:
        resolved_mode = "socp"

    backend = cast(SolverBackend, cfg.solver_backend)
    return solve_smooth_socp(
        mu_eff=mu_bar_t,
        factor_f=cov.factor_loadings_f,
        diag_d=cov.diag_d,
        radius=max(float(step.radius), 0.0),
        active_mask=active_mask_t,
        w_prev=w_prev,
        eps_w=cfg.eps_w,
        eps_tc=cfg.eps_tc,
        lambda_tc=float(lambda_tc),
        lambda_div=float(lambda_div),
        tau_risk=tau_risk,
        c_min=cfg.c_min,
        mode=resolved_mode,
        box_lower=step.box_lower if resolved_mode == "box_lp" else None,
        markowitz_risk_aversion=cfg.markowitz_risk_aversion,
        backend=backend,
        tol=cfg.solver_tol if tol is None else float(tol),
        max_iter=cfg.solver_max_iter if max_iter is None else int(max_iter),
        init_w=init_w,
        w_max=cfg.w_max,
    )


def _resolve_effective_tau_risk(cfg: Stage2Config) -> float:
    """Resolve ``Port-4``/``Port-5`` risk budget across ``joint`` vs. ``projected_1d`` radius modes."""
    if cfg.radius_mode == "joint" or not math.isclose(cfg.tau_risk, 0.035, rel_tol=0.0, abs_tol=1e-12):
        return float(cfg.tau_risk)
    return float(cfg.projected_tau_risk)


@dataclasses.dataclass(frozen=True)
class _RebalanceDecision:
    """Pre-cost rebalance decision at global index ``t`` for fast multi-cost MTM evaluation."""

    step_idx: int
    weights_simplex: np.ndarray  # [N]
    leverage_c: float
    radius: float
    alpha_t: float
    expected_return: float
    ellipsoid_sigma: float
    worst_case_loss: float
    solver_ms: float
    covered_joint: bool | None
    covered_portfolio_bound: bool | None


def _simulate_daily_mtm_with_terminal(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    initial_weights_risky: np.ndarray | None = None,
    initial_cash_weight: float | None = None,
) -> tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]:
    """Propagate daily MTM drifted weights and return ``(net_returns, step_outputs, term_risky, term_cash)``."""
    ret_test = np.asarray(daily_ret_test, dtype=np.float64)
    if ret_test.ndim != 2 or ret_test.shape[0] == 0 or ret_test.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D daily_ret_test [T_test, N], got {ret_test.shape}")
    t_test, n_assets = ret_test.shape
    h_reb = int(rebalance_every)
    if h_reb < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every}")
    if float(cost_bps) < 0.0 or not math.isfinite(float(cost_bps)):
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps}")

    r_f_daily = float((1.0 + float(risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
    net_returns = np.zeros(t_test, dtype=np.float64)
    step_outputs: list[PortfolioStepOutput] = []

    if initial_weights_risky is not None:
        init_risky = np.asarray(initial_weights_risky, dtype=np.float64)
        if init_risky.shape != (n_assets,):
            raise ValueError(f"Expected initial_weights_risky shape ({n_assets},), got {init_risky.shape}")
        if not np.all(np.isfinite(init_risky)):
            raise ValueError("initial_weights_risky must contain finite values")
        w_hold_risky = np.ascontiguousarray(init_risky, dtype=np.float64).copy()
        w_hold_cash = (
            float(1.0 - float(np.sum(w_hold_risky)))
            if initial_cash_weight is None
            else float(initial_cash_weight)
        )
    else:
        # Start in 100% cash immediately prior to the first Test rebalance on Fold 1.
        w_hold_risky = np.zeros(n_assets, dtype=np.float64)
        w_hold_cash = 1.0 if initial_cash_weight is None else float(initial_cash_weight)
    if not math.isfinite(w_hold_cash):
        raise ValueError(f"initial_cash_weight must be finite, got {initial_cash_weight}")

    for dec in decisions:
        local_t = int(dec.step_idx) - int(test_start_idx)
        if not (0 <= local_t < t_test):
            raise ValueError(f"Decision step_idx={dec.step_idx} outside Test slice [{test_start_idx}, {test_start_idx + t_test})")

        w_simplex = np.asarray(dec.weights_simplex, dtype=np.float64)
        assert w_simplex.shape == (n_assets,)
        c_t = float(np.clip(dec.leverage_c, 0.0, 1.0))
        w_risky_t = np.ascontiguousarray(c_t * w_simplex, dtype=np.float64)
        w_cash_t = float(1.0 - c_t)

        two_way_risky = float(np.sum(np.abs(w_risky_t - w_hold_risky)))
        one_way_to = float(0.5 * (two_way_risky + abs(w_cash_t - w_hold_cash)))
        tc = float(cost_bps) * 1e-4 * two_way_risky

        sum_sq = float(np.sum(w_simplex * w_simplex))
        n_eff = float(1.0 / sum_sq) if sum_sq > 1e-12 else 0.0

        step_outputs.append(
            PortfolioStepOutput(
                step_idx=int(dec.step_idx),
                weights_simplex=w_simplex,
                leverage_c=c_t,
                weights_risky=w_risky_t,
                cash_weight=w_cash_t,
                radius=float(dec.radius),
                alpha_t=float(dec.alpha_t),
                expected_return=float(dec.expected_return),
                ellipsoid_sigma=float(dec.ellipsoid_sigma),
                worst_case_loss=float(dec.worst_case_loss),
                one_way_turnover=one_way_to,
                n_eff=n_eff,
                solver_ms=float(dec.solver_ms),
                covered_joint=dec.covered_joint,
                covered_portfolio_bound=dec.covered_portfolio_bound,
            )
        )

        w_cur_risky = w_risky_t.copy()
        w_cur_cash = w_cash_t
        end_local = min(local_t + h_reb, t_test)
        for d_local in range(local_t, end_local):
            r_d = ret_test[d_local]
            r_p_gross = float(np.dot(w_cur_risky, r_d) + w_cur_cash * r_f_daily)
            r_p_net = (r_p_gross - tc) if d_local == local_t else r_p_gross
            net_returns[d_local] = r_p_net

            denom = max(1.0 + r_p_gross, 1e-8)
            w_cur_risky = w_cur_risky * (1.0 + r_d) / denom
            w_cur_cash = w_cur_cash * (1.0 + r_f_daily) / denom

        w_hold_risky = w_cur_risky
        w_hold_cash = w_cur_cash

    assert net_returns.shape == (t_test,)
    assert w_hold_risky.shape == (n_assets,)
    return (
        net_returns,
        step_outputs,
        np.ascontiguousarray(w_hold_risky, dtype=np.float64),
        float(w_hold_cash),
    )


@overload
def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    initial_weights_risky: np.ndarray | None = ...,
    initial_cash_weight: float | None = ...,
    return_terminal_holdings: Literal[False] = ...,
) -> tuple[np.ndarray, list[PortfolioStepOutput]]: ...


@overload
def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    initial_weights_risky: np.ndarray | None = ...,
    initial_cash_weight: float | None = ...,
    return_terminal_holdings: Literal[True],
) -> tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]: ...


def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    initial_weights_risky: np.ndarray | None = None,
    initial_cash_weight: float | None = None,
    return_terminal_holdings: bool = False,
) -> tuple[np.ndarray, list[PortfolioStepOutput]] | tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]:
    """Propagate daily mark-to-market drifted weights and deduct transaction costs on rebalance days."""
    net_returns, step_outputs, term_risky, term_cash = _simulate_daily_mtm_with_terminal(
        decisions,
        daily_ret_test,
        test_start_idx=test_start_idx,
        rebalance_every=rebalance_every,
        cost_bps=cost_bps,
        risk_free_annual=risk_free_annual,
        initial_weights_risky=initial_weights_risky,
        initial_cash_weight=initial_cash_weight,
    )
    if return_terminal_holdings:
        return net_returns, step_outputs, term_risky, term_cash
    return net_returns, step_outputs


def _summarize_backtest_path(
    *,
    strategy_name: str,
    cal_level: str,
    cost_bps: float,
    rebalance_every: int,
    mean_mode: str,
    net_returns: np.ndarray,
    step_outputs: Sequence[PortfolioStepOutput],
    risk_free_annual: float,
    ew_excess_ret: np.ndarray,
    lw_minvar_excess_ret: np.ndarray,
    bootstrap_block_len: int,
    bootstrap_reps: int,
    seed: int,
    lw_minvar_capped_excess_ret: np.ndarray | None = None,
) -> Stage2BacktestSummary:
    """Compute all mandatory ``Stage2BacktestSummary`` economic, risk, coverage, and p-value metrics."""
    r_net = np.asarray(net_returns, dtype=np.float64)
    n_days = int(r_net.size)
    n_reb = len(step_outputs)
    r_f_daily = float((1.0 + float(risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
    excess = r_net - r_f_daily

    if n_days > 0:
        one_plus = np.maximum(1.0 + r_net, 1e-8)
        log_wealth = float(np.sum(np.log(one_plus)))
        ann_log = float(np.clip(log_wealth * (_TRADING_DAYS_PER_YEAR / float(n_days)), -20.0, 20.0))
        net_annual_return = float(np.expm1(ann_log))

        wealth = np.cumprod(one_plus)
        running_peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
        drawdowns = np.clip(1.0 - wealth / np.maximum(running_peak, 1e-12), 0.0, 1.0)
        max_drawdown = float(np.max(drawdowns))

        losses = -r_net
        var_5pct = float(np.quantile(losses, 0.95))
        tail_losses = losses[losses >= var_5pct - 1e-15]
        cvar_5pct = float(np.mean(tail_losses)) if tail_losses.size > 0 else var_5pct
    else:
        net_annual_return = 0.0
        max_drawdown = 0.0
        var_5pct = 0.0
        cvar_5pct = 0.0

    if n_days >= 2:
        vol_daily = float(np.std(r_net, ddof=1))
        net_annual_vol = float(_SQRT_252 * vol_daily) if math.isfinite(vol_daily) else 0.0
        ex_std = float(np.std(excess, ddof=1))
        ex_mean = float(np.mean(excess))
        net_sharpe = float(_SQRT_252 * ex_mean / ex_std) if (math.isfinite(ex_std) and ex_std > 1e-12) else 0.0

        downside = np.minimum(excess, 0.0)
        down_dev = math.sqrt(float(np.mean(downside * downside)))
        if down_dev > 1e-12:
            sortino = float(np.clip(_SQRT_252 * ex_mean / down_dev, -100.0, 100.0))
        else:
            sortino = net_sharpe
    else:
        net_annual_vol = 0.0
        net_sharpe = 0.0
        sortino = 0.0

    calmar = float(net_annual_return / max(max_drawdown, 1e-8)) if max_drawdown > 0.0 else 0.0

    if n_reb > 0:
        avg_to = float(np.mean([s.one_way_turnover for s in step_outputs]))
        avg_neff = float(np.mean([s.n_eff for s in step_outputs]))
        avg_lev = float(np.mean([s.leverage_c for s in step_outputs]))
        avg_rad = float(np.mean([s.radius for s in step_outputs]))
        avg_ms = float(np.mean([s.solver_ms for s in step_outputs]))

        cov_j_vals = [1.0 if s.covered_joint else 0.0 for s in step_outputs if s.covered_joint is not None]
        cov_pb_vals = [
            1.0 if s.covered_portfolio_bound else 0.0
            for s in step_outputs
            if s.covered_portfolio_bound is not None
        ]
        joint_cov = float(np.mean(cov_j_vals)) if cov_j_vals else 0.0
        port_bound_cov = float(np.mean(cov_pb_vals)) if cov_pb_vals else 0.0
    else:
        avg_to = 0.0
        avg_neff = 0.0
        avg_lev = 0.0
        avg_rad = 0.0
        avg_ms = 0.0
        joint_cov = 0.0
        port_bound_cov = 0.0

    _, pval_ew = ledoit_wolf_sharpe_bootstrap_pvalue(
        excess,
        ew_excess_ret,
        block_len=bootstrap_block_len,
        n_boot=bootstrap_reps,
        seed=seed,
    )
    _, pval_lw = ledoit_wolf_sharpe_bootstrap_pvalue(
        excess,
        lw_minvar_excess_ret,
        block_len=bootstrap_block_len,
        n_boot=bootstrap_reps,
        seed=seed + 17,
    )
    if lw_minvar_capped_excess_ret is not None:
        _, pval_lw_capped = ledoit_wolf_sharpe_bootstrap_pvalue(
            excess,
            lw_minvar_capped_excess_ret,
            block_len=bootstrap_block_len,
            n_boot=bootstrap_reps,
            seed=seed + 31,
        )
    else:
        pval_lw_capped = 1.0

    return Stage2BacktestSummary(
        strategy_name=strategy_name,
        cal_level=cal_level,
        cost_bps=float(cost_bps),
        rebalance_every=int(rebalance_every),
        mean_mode=mean_mode,
        net_annual_return=net_annual_return,
        net_annual_vol=net_annual_vol,
        net_sharpe=net_sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        calmar=calmar,
        var_5pct=var_5pct,
        cvar_5pct=cvar_5pct,
        avg_one_way_turnover=avg_to,
        avg_n_eff=avg_neff,
        avg_leverage_c=avg_lev,
        joint_coverage=joint_cov,
        portfolio_bound_coverage=port_bound_cov,
        avg_radius=avg_rad,
        avg_solver_ms=avg_ms,
        lw_pval_vs_ew=pval_ew,
        lw_pval_vs_lw_minvar=pval_lw,
        n_days=n_days,
        n_rebalances=n_reb,
        lw_pval_vs_lw_minvar_capped=pval_lw_capped,
    )


def _drifted_prev_simplex(
    w_prev_simplex: np.ndarray | None,
    daily_ret_all: np.ndarray,
    start_t: int,
    end_t: int,
    active_t: np.ndarray,
) -> np.ndarray | None:
    """Propagate previous simplex weights through realized daily asset returns ``[start_t, end_t)`` onto ``Delta_N``."""
    if w_prev_simplex is None:
        return None
    w = w_prev_simplex.copy()
    for d in range(start_t, end_t):
        r_d = daily_ret_all[d]
        gross = float(np.dot(w, r_d))
        denom = max(1.0 + gross, 1e-8)
        w = w * (1.0 + r_d) / denom
    act_sum = float(np.sum(w[active_t]))
    if act_sum > 1e-8 and np.all(np.isfinite(w)):
        out = np.zeros_like(w)
        out[active_t] = project_simplex(w[active_t] / act_sum)
        return out
    return w_prev_simplex


def _project_prev_simplex_to_active(
    w_prev_simplex: np.ndarray | None,
    active_t: np.ndarray,
) -> np.ndarray | None:
    """Project previous-fold terminal simplex weights onto ``active_t`` (returning ``None`` if zero active mass)."""
    if w_prev_simplex is None:
        return None
    arr = np.asarray(w_prev_simplex, dtype=np.float64)
    if arr.ndim != 1 or arr.shape != active_t.shape or not np.all(np.isfinite(arr)):
        return None
    w_pos = np.maximum(arr, 0.0)
    act_sum = float(np.sum(w_pos[active_t]))
    if act_sum <= 1e-8:
        return None
    out = np.zeros_like(w_pos, dtype=np.float64)
    out[active_t] = project_simplex(w_pos[active_t] / act_sum)
    return out


def _compute_terminal_simplex(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_all: np.ndarray,
    t_total: int,
    *,
    fallback_prev: np.ndarray | None = None,
) -> np.ndarray | None:
    """Drift the last active rebalance simplex decision through realized returns to the end of the fold."""
    for dec in reversed(decisions):
        w = np.asarray(dec.weights_simplex, dtype=np.float64)
        if float(np.sum(w)) <= 1e-8 or not np.all(np.isfinite(w)):
            continue
        w_cur = w.copy()
        for d in range(int(dec.step_idx), int(t_total)):
            r_d = daily_ret_all[d]
            gross = float(np.dot(w_cur, r_d))
            denom = max(1.0 + gross, 1e-8)
            w_cur = np.maximum(w_cur * (1.0 + r_d) / denom, 0.0)
        tot = float(np.sum(w_cur))
        if tot > 1e-8 and np.all(np.isfinite(w_cur)):
            return np.ascontiguousarray(project_simplex(w_cur / tot), dtype=np.float64)
    return fallback_prev


def calibrate_causal_projected_1d(
    steps_slice: Sequence[ConformalSetStep],
    covs_slice: Sequence[WoodburyFactorCovariance],
    mu_slice: np.ndarray,
    y_fun_slice: np.ndarray,
    *,
    valid_mask_slice: np.ndarray,
    cfg: Stage2Config,
    eval_offset: int = 0,
    horizon_lag: int | None = None,
    rebalance_every: int | None = None,
    daily_ret_slice: np.ndarray | None = None,
    mode_override: SOCPMode | None = "socp",
    lambda_tc: float = 0.0,
    lambda_div: float = 0.0,
    tau_risk: float | None = None,
    initial_prev_simplex: np.ndarray | None = None,
) -> tuple[np.ndarray, list[_RebalanceDecision]]:
    """Run strictly causal 1D projected portfolio conformal calibration and Test rebalance solves.

    Grounded in:
    - [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5]
    - [models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]
    - [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6-7, 25]

    At step ``s``, matured 1D projected nonconformity scores are revealed strictly at
    ``lag = s - horizon_lag`` (``lag + horizon_lag == s``, zero future lookahead) on the actual
    past optimal simplex weights ``w_lag^*`` computed at step ``lag``. Preserves ``step.joint_radius``
    for N-D joint ellipsoid coverage evaluation while applying ``r_s^proj`` in SOCP & Leverage Dial.
    """
    t_len = len(steps_slice)
    if len(covs_slice) != t_len:
        raise ValueError(f"steps_slice length {t_len} != covs_slice length {len(covs_slice)}")
    mu_arr = np.asarray(mu_slice, dtype=np.float64)
    y_arr = np.asarray(y_fun_slice, dtype=np.float64)
    vm_arr = np.asarray(valid_mask_slice, dtype=bool)
    if mu_arr.ndim != 2 or mu_arr.shape[0] != t_len or mu_arr.shape[1] == 0:
        raise ValueError(f"Expected 2D mu_slice of shape ({t_len}, N>0), got {mu_arr.shape}")
    n_assets = int(mu_arr.shape[1])
    if y_arr.shape != (t_len, n_assets) or vm_arr.shape != (t_len, n_assets):
        raise ValueError(
            f"Shape mismatch across mu_slice={mu_arr.shape}, y_fun_slice={y_arr.shape}, "
            f"valid_mask_slice={vm_arr.shape}"
        )

    ret_arr: np.ndarray | None = None
    if daily_ret_slice is not None:
        ret_arr = np.asarray(daily_ret_slice, dtype=np.float64)
        if ret_arr.shape != (t_len, n_assets):
            raise ValueError(f"Expected daily_ret_slice shape {(t_len, n_assets)}, got {ret_arr.shape}")

    offset = int(eval_offset)
    if not (0 <= offset <= t_len):
        raise ValueError(f"eval_offset={eval_offset} out of range [0, {t_len}]")
    h_lag = int(cfg.horizon if horizon_lag is None else horizon_lag)
    if h_lag < 1:
        raise ValueError(f"horizon_lag must be >= 1, got {h_lag}")
    h_reb = int(cfg.rebalance_every if rebalance_every is None else rebalance_every)
    if h_reb < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {h_reb}")

    if t_len == 0:
        return np.empty(0, dtype=np.float64), []

    cal_level = steps_slice[0].cal_level
    resolved_mode: SOCPMode
    if mode_override is not None:
        resolved_mode = mode_override
    elif cal_level in ("Cal-1", "Cal-2") and steps_slice[0].box_lower is not None:
        resolved_mode = "box_lp"
    else:
        resolved_mode = "socp"

    decisions: list[_RebalanceDecision] = []
    w_prev_simplex: np.ndarray | None = None
    if initial_prev_simplex is not None:
        cand_prev = np.asarray(initial_prev_simplex, dtype=np.float64)
        if cand_prev.shape == (n_assets,) and np.all(np.isfinite(cand_prev)):
            w_prev_simplex = cand_prev.copy()
    prev_reb_s: int | None = None

    if cfg.radius_mode == "joint" or resolved_mode != "socp" or cal_level not in ("Cal-3", "Cal-4", "Cal-5"):
        r_joint = np.array([float(st.radius) for st in steps_slice], dtype=np.float64)
        for local_t in range(0, t_len - offset, h_reb):
            s = offset + local_t
            step = steps_slice[s]
            cov = covs_slice[s]
            active_s = vm_arr[s] & np.isfinite(mu_arr[s])
            if not np.any(active_s):
                decisions.append(
                    _RebalanceDecision(
                        step_idx=int(step.step_idx),
                        weights_simplex=np.zeros(n_assets, dtype=np.float64),
                        leverage_c=0.0,
                        radius=float(step.radius),
                        alpha_t=float(step.alpha_t),
                        expected_return=0.0,
                        ellipsoid_sigma=0.0,
                        worst_case_loss=0.0,
                        solver_ms=0.0,
                        covered_joint=None,
                        covered_portfolio_bound=None,
                    )
                )
                continue

            w_prev_eff = (
                _drifted_prev_simplex(w_prev_simplex, ret_arr, prev_reb_s, s, active_s)
                if (prev_reb_s is not None and ret_arr is not None)
                else _project_prev_simplex_to_active(w_prev_simplex, active_s)
            )
            res = solve_calibration_portfolio_step(
                step,
                cov,
                mu_arr[s],
                active_mask_t=active_s,
                cfg=cfg,
                w_prev=w_prev_eff,
                mode_override=mode_override,
                lambda_tc=lambda_tc,
                lambda_div=lambda_div,
                tau_risk=tau_risk,
                init_w=w_prev_eff,
            )

            has_target = bool(np.any(active_s & np.isfinite(y_arr[s])))
            cov_j_joint: bool | None = None
            cov_pb_joint: bool | None = None
            if has_target:
                cov_j_joint, cov_pb_joint, _ = evaluate_calibration_step_coverage(
                    step,
                    cov,
                    mu_arr[s],
                    y_arr[s],
                    active_mask_t=active_s,
                    weights_simplex=res.weights_simplex,
                    eps_w=cfg.eps_w,
                )

            decisions.append(
                _RebalanceDecision(
                    step_idx=int(step.step_idx),
                    weights_simplex=res.weights_simplex,
                    leverage_c=res.leverage_c,
                    radius=float(step.radius),
                    alpha_t=float(step.alpha_t),
                    expected_return=res.expected_return,
                    ellipsoid_sigma=res.ellipsoid_sigma,
                    worst_case_loss=res.worst_case_loss,
                    solver_ms=res.solver_ms,
                    covered_joint=cov_j_joint,
                    covered_portfolio_bound=cov_pb_joint,
                )
            )
            w_prev_simplex = res.weights_simplex
            prev_reb_s = s
        return r_joint, decisions

    z_proj_scores = np.full(t_len, np.nan, dtype=np.float64)
    z_proj_valid = np.zeros(t_len, dtype=bool)
    obs_valid_buf = np.zeros((t_len, n_assets), dtype=bool)
    is_factor_cov = np.zeros(t_len, dtype=bool)
    cov_sample_count = np.zeros(t_len, dtype=np.int64)
    r_proj_applied = np.full(t_len, np.nan, dtype=np.float64)
    past_w_opt: list[np.ndarray | None] = [None] * t_len

    min_req = max(2, int(cfg.min_cov_samples))
    burnin_req = max(int(cfg.min_score_burnin), min_req)
    alpha_init = float(np.clip(cfg.alpha, cfg.alpha_min, cfg.alpha_max))
    alpha_proj_curr = alpha_init
    entered_factor_regime = False
    w_warm_cur: np.ndarray | None = None
    w_last_test_reb: np.ndarray | None = w_prev_simplex.copy() if w_prev_simplex is not None else None

    for s in range(t_len):
        active_s = vm_arr[s] & np.isfinite(mu_arr[s])
        is_fac_s = bool(covs_slice[s].n_factors > 0 and np.any(covs_slice[s].b_std != 0.0))
        is_factor_cov[s] = is_fac_s
        if is_fac_s and not entered_factor_regime:
            entered_factor_regime = True
            alpha_proj_curr = alpha_init

        # 1. Reveal matured 1D projected score strictly at lag = s - h_lag (lag + h_lag == s, zero lookahead).
        lag = s - h_lag
        if lag >= 0:
            w_lag = past_w_opt[lag]
            obs_lag = vm_arr[lag] & np.isfinite(y_arr[lag]) & np.isfinite(mu_arr[lag])
            obs_valid_buf[lag] = obs_lag
            if w_lag is not None and bool(np.any(obs_lag)) and float(np.sum(w_lag[obs_lag])) > 1e-8:
                w_eval = np.where(obs_lag, w_lag, 0.0)
                w_sum = float(np.sum(w_eval))
                if not math.isclose(w_sum, 1.0, rel_tol=0.0, abs_tol=1e-9):
                    w_eval = w_eval / w_sum
                mu_clean_lag = np.where(obs_lag, mu_arr[lag], 0.0)
                y_clean_lag = np.where(obs_lag, y_arr[lag], 0.0)
                denom_lag = math.sqrt(covs_slice[lag].quad_form(w_eval) + float(cfg.eps_w))
                z_lag = (float(np.dot(w_eval, mu_clean_lag)) - float(np.dot(w_eval, y_clean_lag))) / denom_lag
                z_proj_scores[lag] = z_lag
                z_proj_valid[lag] = True
                if (
                    cfg.aci_gamma > 0.0
                    and math.isfinite(r_proj_applied[lag])
                    and (bool(is_factor_cov[lag]) or not is_fac_s)
                ):
                    err_lag = 1.0 if z_lag > r_proj_applied[lag] else 0.0
                    alpha_proj_curr = float(
                        np.clip(
                            alpha_proj_curr + cfg.aci_gamma * (cfg.alpha - err_lag),
                            cfg.alpha_min,
                            cfg.alpha_max,
                        )
                    )

        # 2. Calibrate step-s 1D projected conformal quantile / superquantile over causal_calibration_indices.
        step_s = steps_slice[s]
        if cal_level == "Cal-5":
            alpha_step = float(
                np.clip(
                    alpha_proj_curr * math.exp(-cfg.exo_aci_kappa * max(float(step_s.exo_shock_z), 0.0)),
                    cfg.alpha_min,
                    cfg.alpha_max,
                )
            )
        else:
            alpha_step = alpha_proj_curr

        cal_idx = causal_calibration_indices(s, h_lag, cfg.cal_window, min_idx=0)
        if cal_idx.size > 0 and bool(np.any(active_s)):
            v_act_s = obs_valid_buf[cal_idx][:, active_s]
            cov_sample_count[s] = int(np.sum(np.any(v_act_s, axis=1)))

        avail_idx = cal_idx[z_proj_valid[cal_idx]]
        if is_fac_s:
            fac_idx = avail_idx[is_factor_cov[avail_idx]]
            mature_idx = fac_idx[cov_sample_count[fac_idx] >= burnin_req]
            pool_idx = mature_idx if mature_idx.size >= min_req else fac_idx
        else:
            pool_idx = avail_idx

        if pool_idx.size > 0:
            pool_z = z_proj_scores[pool_idx]
            if cal_level == "Cal-3":
                r_raw = finite_sample_conformal_quantile(pool_z, alpha_step)
            else:
                r_raw = conformal_superquantile(pool_z, alpha_step)
        else:
            z_q = float(stats.norm.ppf(1.0 - alpha_step))
            if cal_level == "Cal-3":
                r_raw = z_q
            else:
                r_raw = float(stats.norm.pdf(z_q) / max(alpha_step, 1e-6))

        r_proj_s = max(float(r_raw), 0.25)
        r_proj_applied[s] = r_proj_s
        step_applied = dataclasses.replace(
            step_s,
            radius=r_proj_s,
            alpha_t=alpha_step,
            n_cal_samples=int(pool_idx.size),
        )

        # 3. Solve step-s optimal simplex weight w_s^* and build Test rebalance decisions.
        if s < offset:
            if not np.any(active_s):
                past_w_opt[s] = None
            else:
                need_warm_solve = (
                    w_warm_cur is None
                    or (s % h_reb == 0)
                    or not bool(np.all(active_s | (w_warm_cur == 0.0)))
                )
                if need_warm_solve:
                    w_warm_prev = _project_prev_simplex_to_active(w_warm_cur, active_s)
                    res_warm = solve_calibration_portfolio_step(
                        step_applied,
                        covs_slice[s],
                        mu_arr[s],
                        active_mask_t=active_s,
                        cfg=cfg,
                        w_prev=w_warm_prev,
                        mode_override="socp",
                        lambda_tc=lambda_tc,
                        lambda_div=lambda_div,
                        tau_risk=None,
                        max_iter=min(cfg.solver_max_iter, 100),
                        init_w=w_warm_prev,
                    )
                    w_warm_cur = res_warm.weights_simplex
                past_w_opt[s] = w_warm_cur
        else:
            local_t = s - offset
            if local_t % h_reb == 0:
                if not np.any(active_s):
                    decisions.append(
                        _RebalanceDecision(
                            step_idx=int(step_applied.step_idx),
                            weights_simplex=np.zeros(n_assets, dtype=np.float64),
                            leverage_c=0.0,
                            radius=float(step_applied.radius),
                            alpha_t=float(step_applied.alpha_t),
                            expected_return=0.0,
                            ellipsoid_sigma=0.0,
                            worst_case_loss=0.0,
                            solver_ms=0.0,
                            covered_joint=None,
                            covered_portfolio_bound=None,
                        )
                    )
                    past_w_opt[s] = None
                else:
                    w_prev_eff = (
                        _drifted_prev_simplex(w_prev_simplex, ret_arr, prev_reb_s, s, active_s)
                        if (prev_reb_s is not None and ret_arr is not None)
                        else _project_prev_simplex_to_active(w_prev_simplex, active_s)
                    )
                    res = solve_calibration_portfolio_step(
                        step_applied,
                        covs_slice[s],
                        mu_arr[s],
                        active_mask_t=active_s,
                        cfg=cfg,
                        w_prev=w_prev_eff,
                        mode_override=mode_override,
                        lambda_tc=lambda_tc,
                        lambda_div=lambda_div,
                        tau_risk=tau_risk,
                        init_w=w_prev_eff,
                    )

                    has_target = bool(np.any(active_s & np.isfinite(y_arr[s])))
                    cov_j: bool | None = None
                    cov_pb: bool | None = None
                    if has_target:
                        cov_j, cov_pb, _ = evaluate_calibration_step_coverage(
                            step_applied,
                            covs_slice[s],
                            mu_arr[s],
                            y_arr[s],
                            active_mask_t=active_s,
                            weights_simplex=res.weights_simplex,
                            eps_w=cfg.eps_w,
                        )

                    decisions.append(
                        _RebalanceDecision(
                            step_idx=int(step_applied.step_idx),
                            weights_simplex=res.weights_simplex,
                            leverage_c=res.leverage_c,
                            radius=float(step_applied.radius),
                            alpha_t=float(step_applied.alpha_t),
                            expected_return=res.expected_return,
                            ellipsoid_sigma=res.ellipsoid_sigma,
                            worst_case_loss=res.worst_case_loss,
                            solver_ms=res.solver_ms,
                            covered_joint=cov_j,
                            covered_portfolio_bound=cov_pb,
                        )
                    )
                    w_prev_simplex = res.weights_simplex
                    prev_reb_s = s
                    w_last_test_reb = res.weights_simplex
                    past_w_opt[s] = res.weights_simplex
            else:
                past_w_opt[s] = _project_prev_simplex_to_active(w_last_test_reb, active_s)

    return r_proj_applied, decisions


def _build_stage2_rebalance_decisions(
    *,
    steps_test: Sequence[ConformalSetStep],
    covs_test: Sequence[WoodburyFactorCovariance],
    mu_bar_all: np.ndarray,
    y_fun_all: np.ndarray,
    valid_mask_all: np.ndarray,
    daily_ret_all: np.ndarray,
    test_start_idx: int,
    rebalance_every: int,
    cfg: Stage2Config,
    mode_override: SOCPMode | None,
    lambda_tc: float,
    lambda_div: float,
    tau_risk: float | None,
    initial_prev_simplex: np.ndarray | None = None,
    steps_all: Sequence[ConformalSetStep] | None = None,
    covs_all: Sequence[WoodburyFactorCovariance] | None = None,
    horizon_lag: int | None = None,
    warmup_start_idx: int = 0,
) -> list[_RebalanceDecision]:
    """Solve Stage 2 rebalance weights across ``Test`` at cadence ``rebalance_every``."""
    t_test = len(steps_test)
    if t_test == 0:
        return []
    cal_level = steps_test[0].cal_level
    resolved_mode: SOCPMode = (
        mode_override
        if mode_override is not None
        else ("box_lp" if cal_level in ("Cal-1", "Cal-2") else "socp")
    )
    if cfg.radius_mode == "projected_1d" and resolved_mode == "socp" and cal_level in ("Cal-3", "Cal-4", "Cal-5"):
        if steps_all is not None and covs_all is not None:
            w_start = int(warmup_start_idx)
            _, proj_decisions = calibrate_causal_projected_1d(
                steps_all,
                covs_all,
                mu_bar_all[w_start:],
                y_fun_all[w_start:],
                valid_mask_slice=valid_mask_all[w_start:],
                cfg=cfg,
                eval_offset=int(test_start_idx) - w_start,
                horizon_lag=horizon_lag,
                rebalance_every=rebalance_every,
                daily_ret_slice=daily_ret_all[w_start:],
                mode_override=mode_override,
                lambda_tc=lambda_tc,
                lambda_div=lambda_div,
                tau_risk=tau_risk,
                initial_prev_simplex=initial_prev_simplex,
            )
            return proj_decisions
        end_idx = int(test_start_idx) + t_test
        _, proj_decisions = calibrate_causal_projected_1d(
            steps_test,
            covs_test,
            mu_bar_all[test_start_idx:end_idx],
            y_fun_all[test_start_idx:end_idx],
            valid_mask_slice=valid_mask_all[test_start_idx:end_idx],
            cfg=cfg,
            eval_offset=0,
            horizon_lag=horizon_lag,
            rebalance_every=rebalance_every,
            daily_ret_slice=daily_ret_all[test_start_idx:end_idx],
            mode_override=mode_override,
            lambda_tc=lambda_tc,
            lambda_div=lambda_div,
            tau_risk=tau_risk,
            initial_prev_simplex=initial_prev_simplex,
        )
        return proj_decisions

    n_assets = mu_bar_all.shape[1]
    decisions: list[_RebalanceDecision] = []
    w_prev_simplex: np.ndarray | None = None
    if initial_prev_simplex is not None:
        cand_prev = np.asarray(initial_prev_simplex, dtype=np.float64)
        if cand_prev.shape == (n_assets,) and np.all(np.isfinite(cand_prev)):
            w_prev_simplex = cand_prev.copy()
    prev_reb_t: int | None = None

    for local_t in range(0, t_test, rebalance_every):
        global_t = test_start_idx + local_t
        step = steps_test[local_t]
        cov = covs_test[local_t]
        active_t = valid_mask_all[global_t] & np.isfinite(mu_bar_all[global_t])

        if not np.any(active_t):
            decisions.append(
                _RebalanceDecision(
                    step_idx=global_t,
                    weights_simplex=np.zeros(n_assets, dtype=np.float64),
                    leverage_c=0.0,
                    radius=float(step.radius),
                    alpha_t=float(step.alpha_t),
                    expected_return=0.0,
                    ellipsoid_sigma=0.0,
                    worst_case_loss=0.0,
                    solver_ms=0.0,
                    covered_joint=None,
                    covered_portfolio_bound=None,
                )
            )
            continue

        w_prev_eff = (
            _drifted_prev_simplex(w_prev_simplex, daily_ret_all, prev_reb_t, global_t, active_t)
            if prev_reb_t is not None
            else _project_prev_simplex_to_active(w_prev_simplex, active_t)
        )
        res = solve_calibration_portfolio_step(
            step,
            cov,
            mu_bar_all[global_t],
            active_mask_t=active_t,
            cfg=cfg,
            w_prev=w_prev_eff,
            mode_override=mode_override,
            lambda_tc=lambda_tc,
            lambda_div=lambda_div,
            tau_risk=tau_risk,
            init_w=w_prev_eff,
        )

        has_target = bool(np.any(active_t & np.isfinite(y_fun_all[global_t])))
        cov_j: bool | None = None
        cov_pb: bool | None = None
        if has_target:
            cov_j, cov_pb, _ = evaluate_calibration_step_coverage(
                step,
                cov,
                mu_bar_all[global_t],
                y_fun_all[global_t],
                active_mask_t=active_t,
                weights_simplex=res.weights_simplex,
                eps_w=cfg.eps_w,
            )

        decisions.append(
            _RebalanceDecision(
                step_idx=global_t,
                weights_simplex=res.weights_simplex,
                leverage_c=res.leverage_c,
                radius=float(step.radius),
                alpha_t=float(step.alpha_t),
                expected_return=res.expected_return,
                ellipsoid_sigma=res.ellipsoid_sigma,
                worst_case_loss=res.worst_case_loss,
                solver_ms=res.solver_ms,
                covered_joint=cov_j,
                covered_portfolio_bound=cov_pb,
            )
        )
        w_prev_simplex = res.weights_simplex
        prev_reb_t = global_t

    return decisions


def _compute_causal_gjr_garch_vol(
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Compute bundle-invariant causal GJR-GARCH(1,1) daily volatility ``[T_total, N]`` strictly from returns.

    Fits per-asset stationary GJR-GARCH(1,1) parameters ``(alpha_i, gamma_i, beta_i)`` with variance targeting
    ``omega_i = (1 - alpha_i - 0.5 * gamma_i - beta_i) * var_val2[i]`` strictly on ``Val-2``
    (``daily_ret_all[:test_start_idx]``) via vectorized Gaussian QMLE grid search, then filters strictly
    causally over ``t = 0 .. T_total - 1`` observing only ``r_{t-1} = daily_ret_all[t - 1]`` at step ``t >= 1``.
    """
    ret = np.asarray(daily_ret_all, dtype=np.float64)
    vm = np.asarray(valid_mask_all, dtype=bool)
    if ret.ndim != 2:
        raise ValueError(f"Expected 2D daily_ret_all [T, N], got shape={ret.shape}")
    t_total, n_assets = ret.shape
    if vm.shape != (t_total, n_assets):
        raise ValueError(f"Expected valid_mask_all shape {(t_total, n_assets)}, got {vm.shape}")
    t_split = int(test_start_idx)
    if not (0 <= t_split <= t_total):
        raise ValueError(f"test_start_idx={test_start_idx} out of bounds [0, {t_total}]")
    floor = float(sigma_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor}")
    floor_sq = floor * floor

    if t_total == 0 or n_assets == 0:
        return np.empty((t_total, n_assets), dtype=np.float64)

    r_val2 = ret[:t_split]
    vm_val2 = vm[:t_split]
    valid_v2 = vm_val2 & np.isfinite(r_val2)
    counts = np.sum(valid_v2, axis=0)  # [N]
    safe_cnt = np.maximum(counts, 1)
    r_v2_clean = np.where(valid_v2, r_val2, 0.0)
    mean_v2 = np.sum(r_v2_clean, axis=0) / safe_cnt
    centered_v2 = np.where(valid_v2, r_val2 - mean_v2[None, :], 0.0)
    ss_centered = np.sum(centered_v2 * centered_v2, axis=0)
    sum_sq_v2 = np.sum(r_v2_clean * r_v2_clean, axis=0)

    var_raw = np.where(
        counts >= 5,
        ss_centered / np.maximum(counts - 1, 1),
        np.where(counts >= 1, sum_sq_v2 / safe_cnt, floor_sq),
    )
    var_val2 = np.maximum(var_raw, floor_sq)  # [N]

    grid_params: list[tuple[float, float, float]] = [
        (a, g, b)
        for a in (0.03, 0.06, 0.10)
        for g in (0.0, 0.04, 0.08, 0.12)
        for b in (0.80, 0.85, 0.90)
        if (a + 0.5 * g + b) <= 0.985
    ]
    g_cnt = len(grid_params)
    alpha_g = np.array([p[0] for p in grid_params], dtype=np.float64)  # [G]
    gamma_g = np.array([p[1] for p in grid_params], dtype=np.float64)  # [G]
    beta_g = np.array([p[2] for p in grid_params], dtype=np.float64)  # [G]
    persist_g = alpha_g + 0.5 * gamma_g + beta_g
    omega_g = (1.0 - persist_g)[:, None] * var_val2[None, :]  # [G, N]

    h_g = np.broadcast_to(var_val2[None, :], (g_cnt, n_assets)).copy()  # [G, N]
    ll = np.zeros((g_cnt, n_assets), dtype=np.float64)

    for t in range(t_split):
        if t >= 1:
            v_prev = valid_v2[t - 1]
            if np.any(v_prev):
                r_prev = r_val2[t - 1, v_prev]
                neg_prev = (r_prev < 0.0).astype(np.float64)
                r_prev_sq = r_prev * r_prev
                h_upd = (
                    omega_g[:, v_prev]
                    + (alpha_g[:, None] + gamma_g[:, None] * neg_prev[None, :]) * r_prev_sq[None, :]
                    + beta_g[:, None] * h_g[:, v_prev]
                )
                h_g[:, v_prev] = np.maximum(h_upd, floor_sq)
        v_curr = valid_v2[t]
        if np.any(v_curr):
            r_curr_sq = r_val2[t, v_curr] * r_val2[t, v_curr]
            h_curr = h_g[:, v_curr]
            ll[:, v_curr] += -0.5 * (np.log(h_curr) + r_curr_sq[None, :] / h_curr)

    best_g = np.argmax(ll, axis=0)
    enough_obs = counts >= 15
    alpha_vec = np.where(enough_obs, alpha_g[best_g], 0.05)
    gamma_vec = np.where(enough_obs, gamma_g[best_g], 0.08)
    beta_vec = np.where(enough_obs, beta_g[best_g], 0.85)
    omega_vec = (1.0 - alpha_vec - 0.5 * gamma_vec - beta_vec) * var_val2

    h = np.empty((t_total, n_assets), dtype=np.float64)
    h_cur = var_val2.copy()
    h[0] = h_cur
    valid_all = vm & np.isfinite(ret)
    for t in range(1, t_total):
        v_prev_all = valid_all[t - 1]
        if np.any(v_prev_all):
            rp = ret[t - 1, v_prev_all]
            neg_p = (rp < 0.0).astype(np.float64)
            h_next = (
                omega_vec[v_prev_all]
                + (alpha_vec[v_prev_all] + gamma_vec[v_prev_all] * neg_p) * (rp * rp)
                + beta_vec[v_prev_all] * h_cur[v_prev_all]
            )
            h_cur[v_prev_all] = np.maximum(h_next, floor_sq)
        h[t] = h_cur

    return np.ascontiguousarray(np.maximum(np.sqrt(h), floor), dtype=np.float64)


def _compute_causal_ewma20_vol(
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Compute strictly causal 20-day EWMA daily volatility ``[T_total, N]`` (``span=20``, ``lam=19/21``)."""
    ret = np.asarray(daily_ret_all, dtype=np.float64)
    vm = np.asarray(valid_mask_all, dtype=bool)
    if ret.ndim != 2:
        raise ValueError(f"Expected 2D daily_ret_all [T, N], got shape={ret.shape}")
    t_total, n_assets = ret.shape
    if vm.shape != (t_total, n_assets):
        raise ValueError(f"Expected valid_mask_all shape {(t_total, n_assets)}, got {vm.shape}")
    floor = float(sigma_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor}")
    floor_sq = floor * floor

    if t_total == 0 or n_assets == 0:
        return np.empty((t_total, n_assets), dtype=np.float64)

    lam = 19.0 / 21.0
    one_minus_lam = 2.0 / 21.0
    out = np.empty((t_total, n_assets), dtype=np.float64)
    var_state = np.full(n_assets, floor_sq, dtype=np.float64)
    initialized = np.zeros(n_assets, dtype=bool)
    out[0] = floor

    valid_all = vm & np.isfinite(ret)
    for t in range(1, t_total):
        v_prev = valid_all[t - 1]
        if np.any(v_prev):
            r_prev = ret[t - 1]
            r_prev_sq = r_prev * r_prev
            first = v_prev & (~initialized)
            upd = v_prev & initialized
            if np.any(first):
                var_state[first] = np.maximum(r_prev_sq[first], floor_sq)
                initialized[first] = True
            if np.any(upd):
                var_state[upd] = lam * var_state[upd] + one_minus_lam * r_prev_sq[upd]
        out[t] = np.maximum(np.sqrt(np.maximum(var_state, 0.0)), floor)

    return np.ascontiguousarray(out, dtype=np.float64)


def _build_classical_baseline_decisions(
    baseline_name: ClassicalBaselineName,
    *,
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    t_test: int,
    rebalance_every: int,
    cfg: Stage2Config,
    gjr_sigma_all: np.ndarray | None = None,
    ewma20_sigma_all: np.ndarray | None = None,
) -> list[_RebalanceDecision]:
    """Solve causal classical portfolio baselines using ``causal_calibration_indices(t, 1, cfg.cal_window)``."""
    n_assets = daily_ret_all.shape[1]
    decisions: list[_RebalanceDecision] = []

    rp_sigma_panel: np.ndarray | None = None
    if baseline_name == "gjr_garch_risk_parity":
        rp_sigma_panel = (
            gjr_sigma_all
            if gjr_sigma_all is not None
            else _compute_causal_gjr_garch_vol(daily_ret_all, valid_mask_all, test_start_idx, cfg.sigma_floor)
        )
    elif baseline_name == "ewma20_risk_parity":
        rp_sigma_panel = (
            ewma20_sigma_all
            if ewma20_sigma_all is not None
            else _compute_causal_ewma20_vol(daily_ret_all, valid_mask_all, cfg.sigma_floor)
        )

    for local_t in range(0, t_test, rebalance_every):
        global_t = test_start_idx + local_t
        active_t = valid_mask_all[global_t]
        act_idx = np.flatnonzero(active_t)
        if act_idx.size == 0:
            decisions.append(
                _RebalanceDecision(
                    step_idx=global_t,
                    weights_simplex=np.zeros(n_assets, dtype=np.float64),
                    leverage_c=0.0,
                    radius=0.0,
                    alpha_t=float(cfg.alpha),
                    expected_return=0.0,
                    ellipsoid_sigma=0.0,
                    worst_case_loss=0.0,
                    solver_ms=0.0,
                    covered_joint=None,
                    covered_portfolio_bound=None,
                )
            )
            continue

        t0 = time.perf_counter()
        cal_idx = causal_calibration_indices(global_t, 1, cfg.cal_window, min_idx=0)
        assert np.all(cal_idx + 1 <= global_t)
        m_act = int(act_idx.size)

        if baseline_name == "equal_weight_1_n" or m_act == 1:
            w_full = np.zeros(n_assets, dtype=np.float64)
            w_full[act_idx] = 1.0 / float(m_act)
        elif baseline_name in ("ledoit_wolf_min_var", "ledoit_wolf_min_var_capped"):
            cap_w = 1.0 if baseline_name == "ledoit_wolf_min_var" else float(cfg.w_max)
            r_win = daily_ret_all[np.ix_(cal_idx, act_idx)]
            if r_win.shape[0] < 3 or float(np.var(r_win)) <= 1e-16:
                w_full = np.zeros(n_assets, dtype=np.float64)
                w_full[act_idx] = 1.0 / float(m_act)
            else:
                lw = LedoitWolf(store_precision=False).fit(r_win)
                cov_full = np.eye(n_assets, dtype=np.float64) * (cfg.sigma_floor * cfg.sigma_floor)
                cov_full[np.ix_(act_idx, act_idx)] = np.asarray(lw.covariance_, dtype=np.float64)
                w_full = solve_min_variance_simplex(cov_full, active_mask=active_t, tol=cfg.solver_tol, w_max=cap_w)
        elif baseline_name in ("gjr_garch_risk_parity", "ewma20_risk_parity"):
            assert rp_sigma_panel is not None
            r_win = daily_ret_all[np.ix_(cal_idx, act_idx)]
            corr_act = np.eye(m_act, dtype=np.float64)
            if r_win.shape[0] >= 3:
                xc = r_win - np.mean(r_win, axis=0, keepdims=True)
                col_sd = np.std(xc, axis=0, ddof=1)
                good = col_sd > 1e-12
                if int(np.sum(good)) >= 2:
                    z = xc[:, good] / col_sd[None, good]
                    c_sub = (z.T @ z) / float(r_win.shape[0] - 1)
                    c_sub = np.clip(0.5 * (c_sub + c_sub.T), -1.0, 1.0)
                    np.fill_diagonal(c_sub, 1.0)
                    good_idx = np.flatnonzero(good)
                    corr_act[np.ix_(good_idx, good_idx)] = c_sub
            corr_shrunk = 0.90 * corr_act + 0.10 * np.eye(m_act, dtype=np.float64)
            sig_act = np.maximum(rp_sigma_panel[global_t, act_idx], cfg.sigma_floor)
            cov_act = (sig_act[:, None] * corr_shrunk) * sig_act[None, :]
            cov_full = np.eye(n_assets, dtype=np.float64) * (cfg.sigma_floor * cfg.sigma_floor)
            cov_full[np.ix_(act_idx, act_idx)] = cov_act
            w_full = solve_risk_parity_simplex(cov_full, active_mask=active_t, tol=cfg.solver_tol)
        elif baseline_name in ("hist_min_cvar", "hist_min_cvar_capped"):
            cap_w = 1.0 if baseline_name == "hist_min_cvar" else float(cfg.w_max)
            r_win_full = daily_ret_all[cal_idx]
            w_full = solve_historical_min_cvar_simplex(
                r_win_full,
                active_mask=active_t,
                alpha=0.05,
                l2_reg=1e-5,
                w_max=cap_w,
            )
        else:
            raise ValueError(f"Unknown classical baseline {baseline_name!r}")

        solver_ms = float((time.perf_counter() - t0) * 1000.0)
        decisions.append(
            _RebalanceDecision(
                step_idx=global_t,
                weights_simplex=w_full,
                leverage_c=1.0,
                radius=0.0,
                alpha_t=float(cfg.alpha),
                expected_return=0.0,
                ellipsoid_sigma=0.0,
                worst_case_loss=0.0,
                solver_ms=solver_ms,
                covered_joint=None,
                covered_portfolio_bound=None,
            )
        )

    return decisions


def _summarize_calibration_level_with_accum(
    *,
    cal_level: CalibrationLevel,
    steps_test: Sequence[ConformalSetStep],
    covs_test: Sequence[WoodburyFactorCovariance],
    mu_bar_all: np.ndarray,
    y_fun_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    rebalance_every: int,
    cfg: Stage2Config,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Summarize ``Cal-0..Cal-5`` under a uniform ``h_reb`` decision cadence and return raw fold accumulators."""
    t_test = len(steps_test)
    if t_test == 0:
        empty_summary = {
            "joint_coverage": 0.0,
            "portfolio_bound_coverage": 0.0,
            "ew_portfolio_bound_coverage": 0.0,
            "avg_radius": 0.0,
            "avg_joint_radius": 0.0,
            "radius_std": 0.0,
            "avg_realized_score": 0.0,
            "n_eval_days": 0.0,
        }
        empty_accum: dict[str, Any] = {
            "n_eval_days": 0,
            "n_steps": 0,
            "joint_cov_sum": 0.0,
            "opt_port_cov_sum": 0.0,
            "ew_port_cov_sum": 0.0,
            "realized_score_sum": 0.0,
            "radii": np.empty(0, dtype=np.float64),
            "joint_radii": np.empty(0, dtype=np.float64),
        }
        return empty_summary, empty_accum

    n_assets = mu_bar_all.shape[1]
    h_reb = max(1, int(rebalance_every))
    radii = np.array([float(s.radius) for s in steps_test], dtype=np.float64)
    joint_radii = np.array([float(s.joint_radius) for s in steps_test], dtype=np.float64)

    joint_cov_flags: list[float] = []
    opt_port_cov_flags: list[float] = []
    ew_port_cov_flags: list[float] = []
    realized_scores: list[float] = []
    w_opt_cur: np.ndarray | None = None

    for j in range(t_test):
        global_t = test_start_idx + j
        step = steps_test[j]
        cov = covs_test[j]
        active_t = valid_mask_all[global_t] & np.isfinite(mu_bar_all[global_t])
        if not np.any(active_t & np.isfinite(y_fun_all[global_t])):
            continue

        # Equal-weight bound check (fast O(NK)).
        cov_j, cov_ew, score_t = evaluate_calibration_step_coverage(
            step,
            cov,
            mu_bar_all[global_t],
            y_fun_all[global_t],
            active_mask_t=active_t,
            weights_simplex=None,
            eps_w=cfg.eps_w,
        )

        # Optimal uncertainty-set portfolio w*(x_t) updated on the exact same h_reb cadence across Cal-0..Cal-5.
        if w_opt_cur is None or (j % h_reb == 0) or not np.all(active_t | (w_opt_cur == 0.0)):
            if cal_level in ("Cal-1", "Cal-2") and step.box_lower is not None:
                act_idx = np.flatnonzero(active_t)
                best_k = int(act_idx[int(np.argmax(step.box_lower[act_idx]))])
                w_box = np.zeros(n_assets, dtype=np.float64)
                w_box[best_k] = 1.0
                w_opt_cur = w_box
            else:
                res_opt = solve_calibration_portfolio_step(
                    step,
                    cov,
                    mu_bar_all[global_t],
                    active_mask_t=active_t,
                    cfg=cfg,
                    lambda_tc=0.0,
                    lambda_div=cfg.lambda_div,
                    tau_risk=None,
                    max_iter=min(cfg.solver_max_iter, 40),
                    init_w=w_opt_cur if (w_opt_cur is not None and np.all(active_t | (w_opt_cur == 0.0))) else None,
                )
                w_opt_cur = res_opt.weights_simplex
        w_opt = w_opt_cur

        _, cov_opt, _ = evaluate_calibration_step_coverage(
            step,
            cov,
            mu_bar_all[global_t],
            y_fun_all[global_t],
            active_mask_t=active_t,
            weights_simplex=w_opt,
            eps_w=cfg.eps_w,
        )

        joint_cov_flags.append(1.0 if cov_j else 0.0)
        opt_port_cov_flags.append(1.0 if cov_opt else 0.0)
        ew_port_cov_flags.append(1.0 if cov_ew else 0.0)
        realized_scores.append(score_t)

    n_eval = len(joint_cov_flags)
    summary = {
        "joint_coverage": float(np.mean(joint_cov_flags)) if joint_cov_flags else 0.0,
        "portfolio_bound_coverage": float(np.mean(opt_port_cov_flags)) if opt_port_cov_flags else 0.0,
        "ew_portfolio_bound_coverage": float(np.mean(ew_port_cov_flags)) if ew_port_cov_flags else 0.0,
        "avg_radius": float(np.mean(radii)),
        "avg_joint_radius": float(np.mean(joint_radii)),
        "radius_std": float(np.std(radii, ddof=0)),
        "avg_realized_score": float(np.mean(realized_scores)) if realized_scores else 0.0,
        "n_eval_days": float(n_eval),
    }
    accum: dict[str, Any] = {
        "n_eval_days": int(n_eval),
        "n_steps": int(t_test),
        "joint_cov_sum": float(np.sum(joint_cov_flags)) if joint_cov_flags else 0.0,
        "opt_port_cov_sum": float(np.sum(opt_port_cov_flags)) if opt_port_cov_flags else 0.0,
        "ew_port_cov_sum": float(np.sum(ew_port_cov_flags)) if ew_port_cov_flags else 0.0,
        "realized_score_sum": float(np.sum(realized_scores)) if realized_scores else 0.0,
        "radii": radii,
        "joint_radii": joint_radii,
    }
    return summary, accum


def _summarize_calibration_level(
    *,
    cal_level: CalibrationLevel,
    steps_test: Sequence[ConformalSetStep],
    covs_test: Sequence[WoodburyFactorCovariance],
    mu_bar_all: np.ndarray,
    y_fun_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    rebalance_every: int,
    cfg: Stage2Config,
) -> dict[str, float]:
    """Summarize ``Cal-0..Cal-5`` joint coverage, optimal ``w*(x_t)`` bound coverage, and radius statistics."""
    summary, _ = _summarize_calibration_level_with_accum(
        cal_level=cal_level,
        steps_test=steps_test,
        covs_test=covs_test,
        mu_bar_all=mu_bar_all,
        y_fun_all=y_fun_all,
        valid_mask_all=valid_mask_all,
        test_start_idx=test_start_idx,
        rebalance_every=rebalance_every,
        cfg=cfg,
    )
    return summary


def _stitch_optional_panel(
    val2_arr: np.ndarray | torch.Tensor | None,
    test_arr: np.ndarray | torch.Tensor | None,
    *,
    t_val2: int,
    t_test: int,
    name: str,
) -> np.ndarray | None:
    if val2_arr is None and test_arr is None:
        return None
    if val2_arr is None or test_arr is None:
        raise ValueError(f"Both val2_{name} and test_{name} must be provided together (or both None)")
    v2 = _as_float64(val2_arr)
    te = _as_float64(test_arr)
    if v2.shape[0] != t_val2 or te.shape[0] != t_test or v2.shape[1:] != te.shape[1:]:
        raise ValueError(f"Incompatible shapes for val2_{name}={v2.shape} and test_{name}={te.shape}")
    return np.ascontiguousarray(np.concatenate([v2, te], axis=0), dtype=np.float64)


def _extract_step1_sigma(
    stage1_sigma_h_all: np.ndarray,
    sigma_panel_all: np.ndarray | None,
    *,
    sigma_floor: float,
) -> np.ndarray:
    if sigma_panel_all is not None:
        raw = sigma_panel_all[:, :, 0] if sigma_panel_all.ndim == 3 else sigma_panel_all
    else:
        raw = stage1_sigma_h_all[:, :, 0]
    clean = np.where(np.isfinite(raw), np.maximum(raw, float(sigma_floor)), float(sigma_floor))
    return np.ascontiguousarray(clean, dtype=np.float64)


def _extract_initial_holdings(
    holdings_map: Mapping[Any, Any] | None,
    strategy_name: str,
    cost_bps: float,
    n_assets: int,
) -> tuple[np.ndarray | None, float | None]:
    if holdings_map is None:
        return None, None
    key = (str(strategy_name), float(cost_bps))
    entry = holdings_map.get(key)
    if entry is None:
        entry = holdings_map.get(f"{strategy_name}::{float(cost_bps)}")
    if entry is None:
        return None, None
    if isinstance(entry, Mapping):
        w_raw = entry.get("weights_risky")
        c_raw = entry.get("cash_weight")
    elif isinstance(entry, Sequence) and len(entry) == 2:
        w_raw, c_raw = entry[0], entry[1]
    else:
        return None, None
    if w_raw is None:
        return None, None
    w_arr = np.asarray(w_raw, dtype=np.float64)
    if w_arr.shape != (n_assets,) or not np.all(np.isfinite(w_arr)):
        return None, None
    c_val = float(c_raw) if (c_raw is not None and math.isfinite(float(c_raw))) else None
    return np.ascontiguousarray(w_arr, dtype=np.float64), c_val


def _extract_initial_prev_simplex(
    prev_simplex_map: Mapping[str, Any] | None,
    strategy_name: str,
    n_assets: int,
) -> np.ndarray | None:
    if prev_simplex_map is None:
        return None
    raw = prev_simplex_map.get(str(strategy_name))
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (n_assets,) or not np.all(np.isfinite(arr)):
        return None
    return np.ascontiguousarray(arr, dtype=np.float64)


def run_stage2_ablation_backtest(
    val2_out: Stage1Output,
    test_out: Stage1Output,
    *,
    val2_targets: np.ndarray | torch.Tensor,
    test_targets: np.ndarray | torch.Tensor,
    cfg: Stage2Config,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    val2_sigma_panel: np.ndarray | torch.Tensor | None = None,
    test_sigma_panel: np.ndarray | torch.Tensor | None = None,
    val2_msg_vol: np.ndarray | torch.Tensor | None = None,
    test_msg_vol: np.ndarray | torch.Tensor | None = None,
    val2_h_repr: np.ndarray | torch.Tensor | None = None,
    test_h_repr: np.ndarray | torch.Tensor | None = None,
    cal_levels: Sequence[CalibrationLevel] = CALIBRATION_LEVELS,
    port_levels: Sequence[PortfolioLevel] = ("Port-0", "Port-1", "Port-2", "Port-3", "Port-4"),
    include_baselines: bool = True,
    include_box_portfolios: bool = False,
    initial_state: Mapping[str, Any] | None = None,
    return_daily_paths: bool = False,
) -> dict[str, Any]:
    """Run causal ``Cal-0..Cal-5`` calibration ladder, classical baselines, and ``Port-0..Port-5`` MTM backtests."""
    v2_q = _as_float64(val2_out.q_hat)
    te_q = _as_float64(test_out.q_hat)
    v2_sig_h = _as_float64(val2_out.sigma_h)
    te_sig_h = _as_float64(test_out.sigma_h)
    v2_y = _as_float64(val2_targets)
    te_y = _as_float64(test_targets)

    if v2_q.ndim != 4 or te_q.ndim != 4:
        raise ValueError(f"Expected 4D Stage1Output.q_hat [T, N, H, Q], got {v2_q.shape} and {te_q.shape}")
    t_val2, n_assets, h_len, q_len = v2_q.shape
    t_test = te_q.shape[0]
    if te_q.shape[1:] != (n_assets, h_len, q_len):
        raise ValueError(f"val2/test q_hat shape mismatch: {v2_q.shape} vs {te_q.shape}")
    if v2_sig_h.shape != (t_val2, n_assets, h_len) or te_sig_h.shape != (t_test, n_assets, h_len):
        raise ValueError(f"sigma_h shape mismatch: {v2_sig_h.shape} vs {te_sig_h.shape}")
    if v2_y.shape != (t_val2, n_assets, h_len) or te_y.shape != (t_test, n_assets, h_len):
        raise ValueError(f"targets shape mismatch: {v2_y.shape} vs {te_y.shape}")
    if t_val2 < 1 or t_test < 1:
        raise ValueError(f"Require non-empty Val-2 and Test splits, got T_val2={t_val2}, T_test={t_test}")

    v2_vm = _as_bool_mask(val2_out.valid_mask, (t_val2, n_assets))
    te_vm = _as_bool_mask(test_out.valid_mask, (t_test, n_assets))

    # Stitch [Val-2, Test] chronologically so Val-2 warms up causal calibration into Test.
    t_total = t_val2 + t_test
    test_start_idx = t_val2
    stitched_out = Stage1Output(
        q_hat=torch.from_numpy(np.concatenate([v2_q, te_q], axis=0)),
        sigma_h=torch.from_numpy(np.concatenate([v2_sig_h, te_sig_h], axis=0)),
        valid_mask=torch.from_numpy(np.concatenate([v2_vm, te_vm], axis=0)),
    )
    targets_all = np.ascontiguousarray(np.concatenate([v2_y, te_y], axis=0), dtype=np.float64)
    valid_mask_all = np.ascontiguousarray(np.concatenate([v2_vm, te_vm], axis=0), dtype=bool)
    assert targets_all.shape == (t_total, n_assets, h_len)
    assert valid_mask_all.shape == (t_total, n_assets)

    sigma_panel_all = _stitch_optional_panel(
        val2_sigma_panel, test_sigma_panel, t_val2=t_val2, t_test=t_test, name="sigma_panel"
    )
    msg_vol_all = _stitch_optional_panel(
        val2_msg_vol, test_msg_vol, t_val2=t_val2, t_test=t_test, name="msg_vol"
    )
    h_repr_all = _stitch_optional_panel(
        val2_h_repr, test_h_repr, t_val2=t_val2, t_test=t_test, name="h_repr"
    )

    daily_ret_all = extract_daily_simple_returns(targets_all, valid_mask_all)
    daily_ret_test = daily_ret_all[test_start_idx:]
    assert daily_ret_test.shape == (t_test, n_assets)

    h_reb = int(cfg.rebalance_every)
    eff_h_single = min(h_reb, h_len)

    # 1. Trajectory Funnel inputs (beta = cfg.funnel_beta, full horizon H) for Cal-0..Cal-5 & Port-4..Port-5.
    w_fun_traj = compute_trajectory_funnel_weights(h_len, beta=cfg.funnel_beta)
    mu_traj, sig_traj, _ = extract_stage1_funnel_inputs(
        stitched_out,
        quantiles=quantiles,
        weights=w_fun_traj,
        mean_mode=cfg.mean_mode,
        mu_shrink_c=cfg.mu_shrink_c,
        risk_scale_source=cfg.risk_scale_source,
        alpha=cfg.alpha,
        sigma_panel=sigma_panel_all,
        unified_cal_scale=cfg.unified_cal_scale,
        sigma_floor=cfg.sigma_floor,
        scale_ewma_lambda=cfg.scale_ewma_lambda,
    )
    y_fun_traj = aggregate_targets_funnel(targets_all, w_fun_traj)

    # 2. Single-horizon h_reb inputs for Port-0..Port-3.
    w_fun_single = compute_trajectory_funnel_weights(h_len, beta=cfg.funnel_beta, single_step_idx=eff_h_single - 1)
    mu_single, sig_single, _ = extract_stage1_funnel_inputs(
        stitched_out,
        quantiles=quantiles,
        weights=w_fun_single,
        mean_mode=cfg.mean_mode,
        mu_shrink_c=cfg.mu_shrink_c,
        risk_scale_source=cfg.risk_scale_source,
        alpha=cfg.alpha,
        sigma_panel=sigma_panel_all,
        unified_cal_scale=cfg.unified_cal_scale,
        sigma_floor=cfg.sigma_floor,
        scale_ewma_lambda=cfg.scale_ewma_lambda,
    )
    y_fun_single = aggregate_targets_funnel(targets_all, w_fun_single)

    # 3. Evaluate Cal-0..Cal-5 calibration ladder on Test (caching steps & covs for Port-4 / optional box demos).
    resolved_port_levels: list[PortfolioLevel] = []
    for pl in port_levels:
        if pl not in PORTFOLIO_LEVELS:
            raise ValueError(f"Unknown portfolio level {pl!r}; expected one of {PORTFOLIO_LEVELS}")
        if pl not in resolved_port_levels:
            resolved_port_levels.append(pl)
    if cfg.enable_port5_lora and "Port-5" not in resolved_port_levels:
        resolved_port_levels.append("Port-5")

    traj_cal_cache: dict[CalibrationLevel, tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]]] = {}
    traj_cal_all_cache: dict[CalibrationLevel, tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]]] = {}
    calibration_summary: dict[str, dict[str, float]] = {}

    needed_traj_cals: list[CalibrationLevel] = []
    for cl in cal_levels:
        if cl not in CALIBRATION_LEVELS:
            raise ValueError(f"Unknown calibration level {cl!r}; expected one of {CALIBRATION_LEVELS}")
        if cl not in needed_traj_cals:
            needed_traj_cals.append(cl)
    if "Port-4" in resolved_port_levels and "Cal-5" not in needed_traj_cals:
        needed_traj_cals.append("Cal-5")
    if cfg.include_port4_decomp:
        for decomp_cl in ("Cal-4", "Cal-5"):
            typed_decomp_cl = cast(CalibrationLevel, decomp_cl)
            if typed_decomp_cl not in needed_traj_cals:
                needed_traj_cals.append(typed_decomp_cl)
    if include_box_portfolios:
        for box_cl in ("Cal-1", "Cal-2"):
            typed_box = cast(CalibrationLevel, box_cl)
            if typed_box not in needed_traj_cals:
                needed_traj_cals.append(typed_box)

    for cl in needed_traj_cals:
        if cl in ("Cal-3", "Cal-4", "Cal-5"):
            steps_all_cl, covs_all_cl = run_causal_calibration_ladder(
                mu_traj,
                sig_traj,
                y_fun_traj,
                valid_mask=valid_mask_all,
                cal_level=cl,
                cfg=cfg,
                eval_start_idx=0,
                horizon_lag=h_len,
                msg_vol=msg_vol_all,
            )
            traj_cal_all_cache[cl] = (steps_all_cl, covs_all_cl)
            traj_cal_cache[cl] = (steps_all_cl[test_start_idx:], covs_all_cl[test_start_idx:])
        else:
            steps_cl, covs_cl = run_causal_calibration_ladder(
                mu_traj,
                sig_traj,
                y_fun_traj,
                valid_mask=valid_mask_all,
                cal_level=cl,
                cfg=cfg,
                eval_start_idx=test_start_idx,
                horizon_lag=h_len,
                msg_vol=msg_vol_all,
            )
            traj_cal_cache[cl] = (steps_cl, covs_cl)

    calibration_accum: dict[str, dict[str, Any]] = {}
    for cl in cal_levels:
        steps_cl, covs_cl = traj_cal_cache[cl]
        cal_sum, cal_acc = _summarize_calibration_level_with_accum(
            cal_level=cl,
            steps_test=steps_cl,
            covs_test=covs_cl,
            mu_bar_all=mu_traj,
            y_fun_all=y_fun_traj,
            valid_mask_all=valid_mask_all,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cfg=cfg,
        )
        calibration_summary[cl] = cal_sum
        calibration_accum[cl] = cal_acc

    prev_simplex_in: Mapping[str, Any] | None = None
    holdings_in: Mapping[Any, Any] | None = None
    if initial_state is not None:
        state_n = initial_state.get("n_assets")
        if state_n is None or int(state_n) == n_assets:
            raw_prev = initial_state.get("prev_simplex")
            if isinstance(raw_prev, Mapping):
                prev_simplex_in = raw_prev
            raw_hold = initial_state.get("holdings")
            if isinstance(raw_hold, Mapping):
                holdings_in = raw_hold

    # 4. Build rebalance decision streams for classical baselines (EW & LW-MinVar uncapped/capped always built for LW p-values).
    ref_baselines: tuple[ClassicalBaselineName, ...] = (
        "equal_weight_1_n",
        "ledoit_wolf_min_var",
        "ledoit_wolf_min_var_capped",
    )
    baselines_to_solve: tuple[ClassicalBaselineName, ...] = (
        CLASSICAL_BASELINES if include_baselines else ref_baselines
    )
    gjr_sigma_all = (
        _compute_causal_gjr_garch_vol(daily_ret_all, valid_mask_all, test_start_idx, cfg.sigma_floor)
        if "gjr_garch_risk_parity" in baselines_to_solve
        else None
    )
    ewma20_sigma_all = (
        _compute_causal_ewma20_vol(daily_ret_all, valid_mask_all, cfg.sigma_floor)
        if "ewma20_risk_parity" in baselines_to_solve
        else None
    )
    baseline_decisions: dict[ClassicalBaselineName, list[_RebalanceDecision]] = {}
    for b_name in baselines_to_solve:
        baseline_decisions[b_name] = _build_classical_baseline_decisions(
            b_name,
            daily_ret_all=daily_ret_all,
            valid_mask_all=valid_mask_all,
            test_start_idx=test_start_idx,
            t_test=t_test,
            rebalance_every=h_reb,
            cfg=cfg,
            gjr_sigma_all=gjr_sigma_all,
            ewma20_sigma_all=ewma20_sigma_all,
        )

    # 5. Build rebalance decision streams for Port-0..Port-5 (+ optional Cal-1/Cal-2 box portfolios).
    strategy_specs: list[tuple[str, str, list[_RebalanceDecision]]] = []
    if include_baselines:
        for b_name in CLASSICAL_BASELINES:
            strategy_specs.append((b_name, "baseline", baseline_decisions[b_name]))

    if include_box_portfolios:
        for box_cl in ("Cal-1", "Cal-2"):
            typed_box = cast(CalibrationLevel, box_cl)
            b_steps, b_covs = traj_cal_cache[typed_box]
            strat_box = f"{box_cl}-Box"
            box_decs = _build_stage2_rebalance_decisions(
                steps_test=b_steps,
                covs_test=b_covs,
                mu_bar_all=mu_traj,
                y_fun_all=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="box_lp",
                lambda_tc=0.0,
                lambda_div=0.0,
                tau_risk=None,
                initial_prev_simplex=_extract_initial_prev_simplex(prev_simplex_in, strat_box, n_assets),
            )
            strategy_specs.append((strat_box, box_cl, box_decs))

    single_cal4_cache: tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]] | None = None
    lora_summary_dict: dict[str, Any] | None = None
    single_horizon_lora_summary: dict[str, Any] | None = None
    decomp_added = False

    def _append_port4_decomp() -> None:
        for decomp_name, decomp_cal in (
            ("Port-3b_funnel", cast(CalibrationLevel, "Cal-4")),
            ("Port-3c_funnel_cal5", cast(CalibrationLevel, "Cal-5")),
        ):
            s_dec, c_dec = traj_cal_cache[decomp_cal]
            s_dec_all, c_dec_all = traj_cal_all_cache[decomp_cal]
            decs_decomp = _build_stage2_rebalance_decisions(
                steps_test=s_dec,
                covs_test=c_dec,
                mu_bar_all=mu_traj,
                y_fun_all=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="socp",
                lambda_tc=cfg.lambda_tc,
                lambda_div=cfg.lambda_div,
                tau_risk=None,
                initial_prev_simplex=_extract_initial_prev_simplex(prev_simplex_in, decomp_name, n_assets),
                steps_all=s_dec_all,
                covs_all=c_dec_all,
                horizon_lag=h_len,
            )
            strategy_specs.append((decomp_name, decomp_cal, decs_decomp))

    for pl in resolved_port_levels:
        if pl in ("Port-4", "Port-5") and cfg.include_port4_decomp and not decomp_added:
            _append_port4_decomp()
            decomp_added = True
        init_prev_pl = _extract_initial_prev_simplex(prev_simplex_in, pl, n_assets)
        if pl == "Port-0":
            s_p0, c_p0 = run_causal_calibration_ladder(
                mu_single,
                sig_single,
                y_fun_single,
                valid_mask=valid_mask_all,
                cal_level="Cal-0",
                cfg=cfg,
                eval_start_idx=test_start_idx,
                horizon_lag=eff_h_single,
                msg_vol=msg_vol_all,
            )
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_p0,
                covs_test=c_p0,
                mu_bar_all=mu_single,
                y_fun_all=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="markowitz",
                lambda_tc=0.0,
                lambda_div=0.0,
                tau_risk=None,
                initial_prev_simplex=init_prev_pl,
            )
            strategy_specs.append(("Port-0", "Cal-0", decs))

        elif pl == "Port-1":
            cfg_static = dataclasses.replace(cfg, aci_gamma=0.0)
            s_p1_all, c_p1_all = run_causal_calibration_ladder(
                mu_single,
                sig_single,
                y_fun_single,
                valid_mask=valid_mask_all,
                cal_level="Cal-3",
                cfg=cfg_static,
                eval_start_idx=0,
                horizon_lag=eff_h_single,
                msg_vol=msg_vol_all,
            )
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_p1_all[test_start_idx:],
                covs_test=c_p1_all[test_start_idx:],
                mu_bar_all=mu_single,
                y_fun_all=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg_static,
                mode_override="socp",
                lambda_tc=0.0,
                lambda_div=0.0,
                tau_risk=None,
                initial_prev_simplex=init_prev_pl,
                steps_all=s_p1_all,
                covs_all=c_p1_all,
                horizon_lag=eff_h_single,
            )
            strategy_specs.append(("Port-1", "Cal-3", decs))

        elif pl in ("Port-2", "Port-3"):
            if single_cal4_cache is None:
                single_cal4_cache = run_causal_calibration_ladder(
                    mu_single,
                    sig_single,
                    y_fun_single,
                    valid_mask=valid_mask_all,
                    cal_level="Cal-4",
                    cfg=cfg,
                    eval_start_idx=0,
                    horizon_lag=eff_h_single,
                    msg_vol=msg_vol_all,
                )
            s_c4_all, c_c4_all = single_cal4_cache
            lam_tc = cfg.lambda_tc if pl == "Port-3" else 0.0
            lam_div = cfg.lambda_div if pl == "Port-3" else 0.0
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_c4_all[test_start_idx:],
                covs_test=c_c4_all[test_start_idx:],
                mu_bar_all=mu_single,
                y_fun_all=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="socp",
                lambda_tc=lam_tc,
                lambda_div=lam_div,
                tau_risk=None,
                initial_prev_simplex=init_prev_pl,
                steps_all=s_c4_all,
                covs_all=c_c4_all,
                horizon_lag=eff_h_single,
            )
            strategy_specs.append((pl, "Cal-4", decs))
            if pl == "Port-3" and cfg.include_port4_decomp and not decomp_added:
                _append_port4_decomp()
                decomp_added = True

        elif pl == "Port-4":
            s_c5, c_c5 = traj_cal_cache["Cal-5"]
            s_c5_all, c_c5_all = traj_cal_all_cache["Cal-5"]
            eff_tau_risk = _resolve_effective_tau_risk(cfg)
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_c5,
                covs_test=c_c5,
                mu_bar_all=mu_traj,
                y_fun_all=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="socp",
                lambda_tc=cfg.lambda_tc,
                lambda_div=cfg.lambda_div,
                tau_risk=eff_tau_risk,
                initial_prev_simplex=init_prev_pl,
                steps_all=s_c5_all,
                covs_all=c_c5_all,
                horizon_lag=h_len,
            )
            strategy_specs.append(("Port-4", "Cal-5", decs))

        elif pl == "Port-5" and not cfg.enable_lora_all_cals:
            decs_p5, lora_summary_dict = _run_port5_val2_lora_pipeline(
                stitched_out=stitched_out,
                mu_traj=mu_traj,
                sig_traj=sig_traj,
                y_fun_traj=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                msg_vol_all=msg_vol_all,
                h_repr_all=h_repr_all,
                w_fun_traj=w_fun_traj,
                quantiles=quantiles,
                t_val2=t_val2,
                h_len=h_len,
                h_reb=h_reb,
                cfg=cfg,
                initial_prev_simplex=init_prev_pl,
            )
            strategy_specs.append(("Port-5", "Cal-5", decs_p5))

    if cfg.include_port4_decomp and not decomp_added:
        _append_port4_decomp()
        decomp_added = True

    if cfg.enable_lora_all_cals:
        # 1) Single-horizon Val-2 detached-radius LoRA adapter across Port-0..Port-3 family.
        mu_single_lora, sig_single_lora, warmup_single, single_summary = _fit_val2_lora_and_adapt_series(
            stitched_out=stitched_out,
            mu_series=mu_single,
            sig_series=sig_single,
            y_fun_series=y_fun_single,
            valid_mask_all=valid_mask_all,
            msg_vol_all=msg_vol_all,
            h_repr_all=h_repr_all,
            w_fun_series=w_fun_single,
            quantiles=quantiles,
            t_val2=t_val2,
            horizon_lag=eff_h_single,
            h_reb=h_reb,
            cfg=cfg,
        )
        cfg_static_lora = dataclasses.replace(cfg, aci_gamma=0.0)
        single_lora_cal_cache: dict[
            tuple[CalibrationLevel, float],
            tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]],
        ] = {}
        single_lora_specs: tuple[
            tuple[str, CalibrationLevel, Stage2Config, SOCPMode, float, float, float | None],
            ...,
        ] = (
            ("Port-0_lora", "Cal-0", cfg, "markowitz", 0.0, 0.0, None),
            ("Port-1_lora", "Cal-3", cfg_static_lora, "socp", 0.0, 0.0, None),
            ("Port-2_lora", "Cal-4", cfg, "socp", 0.0, 0.0, None),
            ("Port-3_lora_cal3", "Cal-3", cfg, "socp", cfg.lambda_tc, cfg.lambda_div, None),
            ("Port-3_lora_cal4", "Cal-4", cfg, "socp", cfg.lambda_tc, cfg.lambda_div, None),
            ("Port-3_lora_cal5", "Cal-5", cfg, "socp", cfg.lambda_tc, cfg.lambda_div, None),
        )
        for s_name, s_cal, s_cfg, s_mode, s_ltc, s_ldiv, s_tau in single_lora_specs:
            decs_single_lora = _evaluate_post_lora_portfolio_decisions(
                mu_post=mu_single_lora,
                sig_post=sig_single_lora,
                y_fun_series=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                msg_vol_all=msg_vol_all,
                t_val2=t_val2,
                warmup_start=warmup_single,
                horizon_lag=eff_h_single,
                h_reb=h_reb,
                cal_level=s_cal,
                variant_cfg=s_cfg,
                mode_override=s_mode,
                lambda_tc=s_ltc,
                lambda_div=s_ldiv,
                tau_risk=s_tau,
                initial_prev_simplex=_extract_initial_prev_simplex(prev_simplex_in, s_name, n_assets),
                cal_cache=single_lora_cal_cache,
            )
            strategy_specs.append((s_name, s_cal, decs_single_lora))

        # 2) Trajectory-funnel Val-2 detached-radius LoRA adapter across Port-4/Port-5 family.
        mu_traj_lora, sig_traj_lora, warmup_traj, traj_summary = _fit_val2_lora_and_adapt_series(
            stitched_out=stitched_out,
            mu_series=mu_traj,
            sig_series=sig_traj,
            y_fun_series=y_fun_traj,
            valid_mask_all=valid_mask_all,
            msg_vol_all=msg_vol_all,
            h_repr_all=h_repr_all,
            w_fun_series=w_fun_traj,
            quantiles=quantiles,
            t_val2=t_val2,
            horizon_lag=h_len,
            h_reb=h_reb,
            cfg=cfg,
        )
        eff_tau_risk_lora = _resolve_effective_tau_risk(cfg)
        traj_lora_cal_cache: dict[
            tuple[CalibrationLevel, float],
            tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]],
        ] = {}
        traj_lora_specs: tuple[tuple[str, CalibrationLevel], ...] = (
            ("Port-4_lora_cal3", "Cal-3"),
            ("Port-4_lora_cal4", "Cal-4"),
            ("Port-5", "Cal-5"),
        )
        for t_name, t_cal in traj_lora_specs:
            decs_traj_lora = _evaluate_post_lora_portfolio_decisions(
                mu_post=mu_traj_lora,
                sig_post=sig_traj_lora,
                y_fun_series=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                msg_vol_all=msg_vol_all,
                t_val2=t_val2,
                warmup_start=warmup_traj,
                horizon_lag=h_len,
                h_reb=h_reb,
                cal_level=t_cal,
                variant_cfg=cfg,
                mode_override="socp",
                lambda_tc=cfg.lambda_tc,
                lambda_div=cfg.lambda_div,
                tau_risk=eff_tau_risk_lora,
                initial_prev_simplex=_extract_initial_prev_simplex(prev_simplex_in, t_name, n_assets),
                cal_cache=traj_lora_cal_cache,
            )
            strategy_specs.append((t_name, t_cal, decs_traj_lora))

        single_horizon_lora_summary = {
            **single_summary,
            "factor_active_steps": int(single_summary["n_factor_active_steps"]),
            "total_steps": int(single_summary["n_steps"]),
            "delta_w_frobenius": float(single_summary["delta_w_fro_norm"]),
        }
        lora_summary_dict = {
            **traj_summary,
            "single_horizon_lora_summary": dict(single_horizon_lora_summary),
        }

    # 6. Evaluate daily MTM paths and economic metrics across every cost_bps in cfg.cost_bps_grid.
    r_f_daily = float((1.0 + float(cfg.risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
    ew_excess_by_cost: dict[float, np.ndarray] = {}
    lw_excess_by_cost: dict[float, np.ndarray] = {}
    lw_capped_excess_by_cost: dict[float, np.ndarray] = {}
    ref_mtm_cache: dict[tuple[str, float], tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]] = {}
    terminal_holdings: dict[tuple[str, float], tuple[np.ndarray, float]] = {}
    terminal_prev_simplex: dict[str, np.ndarray] = {}

    for ref_b in ref_baselines:
        term_simp_ref = _compute_terminal_simplex(
            baseline_decisions[ref_b],
            daily_ret_all,
            t_total,
            fallback_prev=_extract_initial_prev_simplex(prev_simplex_in, ref_b, n_assets),
        )
        if term_simp_ref is not None:
            terminal_prev_simplex[ref_b] = term_simp_ref

    for cost_bps in cfg.cost_bps_grid:
        c_bps = float(cost_bps)
        ew_init_r, ew_init_c = _extract_initial_holdings(holdings_in, "equal_weight_1_n", c_bps, n_assets)
        ew_ret, ew_steps, ew_term_r, ew_term_c = _simulate_daily_mtm_with_terminal(
            baseline_decisions["equal_weight_1_n"],
            daily_ret_test,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cost_bps=c_bps,
            risk_free_annual=cfg.risk_free_annual,
            initial_weights_risky=ew_init_r,
            initial_cash_weight=ew_init_c,
        )
        ref_mtm_cache[("equal_weight_1_n", c_bps)] = (ew_ret, ew_steps, ew_term_r, ew_term_c)
        terminal_holdings[("equal_weight_1_n", c_bps)] = (ew_term_r, ew_term_c)

        lw_init_r, lw_init_c = _extract_initial_holdings(holdings_in, "ledoit_wolf_min_var", c_bps, n_assets)
        lw_ret, lw_steps, lw_term_r, lw_term_c = _simulate_daily_mtm_with_terminal(
            baseline_decisions["ledoit_wolf_min_var"],
            daily_ret_test,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cost_bps=c_bps,
            risk_free_annual=cfg.risk_free_annual,
            initial_weights_risky=lw_init_r,
            initial_cash_weight=lw_init_c,
        )
        ref_mtm_cache[("ledoit_wolf_min_var", c_bps)] = (lw_ret, lw_steps, lw_term_r, lw_term_c)
        terminal_holdings[("ledoit_wolf_min_var", c_bps)] = (lw_term_r, lw_term_c)

        lwc_init_r, lwc_init_c = _extract_initial_holdings(
            holdings_in, "ledoit_wolf_min_var_capped", c_bps, n_assets
        )
        lwc_ret, lwc_steps, lwc_term_r, lwc_term_c = _simulate_daily_mtm_with_terminal(
            baseline_decisions["ledoit_wolf_min_var_capped"],
            daily_ret_test,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cost_bps=c_bps,
            risk_free_annual=cfg.risk_free_annual,
            initial_weights_risky=lwc_init_r,
            initial_cash_weight=lwc_init_c,
        )
        ref_mtm_cache[("ledoit_wolf_min_var_capped", c_bps)] = (lwc_ret, lwc_steps, lwc_term_r, lwc_term_c)
        terminal_holdings[("ledoit_wolf_min_var_capped", c_bps)] = (lwc_term_r, lwc_term_c)

        ew_excess_by_cost[c_bps] = ew_ret - r_f_daily
        lw_excess_by_cost[c_bps] = lw_ret - r_f_daily
        lw_capped_excess_by_cost[c_bps] = lwc_ret - r_f_daily

    summaries: list[Stage2BacktestSummary] = []
    daily_paths: dict[tuple[str, float], dict[str, Any]] = {}
    for strat_name, cal_lbl, decs in strategy_specs:
        term_simp = _compute_terminal_simplex(
            decs,
            daily_ret_all,
            t_total,
            fallback_prev=_extract_initial_prev_simplex(prev_simplex_in, strat_name, n_assets),
        )
        if term_simp is not None:
            terminal_prev_simplex[strat_name] = term_simp

        for cost_bps in cfg.cost_bps_grid:
            c_bps = float(cost_bps)
            cache_key = (strat_name, c_bps)
            if cache_key in ref_mtm_cache:
                net_ret, step_outs, term_r, term_c = ref_mtm_cache[cache_key]
            else:
                init_r, init_c = _extract_initial_holdings(holdings_in, strat_name, c_bps, n_assets)
                net_ret, step_outs, term_r, term_c = _simulate_daily_mtm_with_terminal(
                    decs,
                    daily_ret_test,
                    test_start_idx=test_start_idx,
                    rebalance_every=h_reb,
                    cost_bps=c_bps,
                    risk_free_annual=cfg.risk_free_annual,
                    initial_weights_risky=init_r,
                    initial_cash_weight=init_c,
                )
            terminal_holdings[cache_key] = (term_r, term_c)
            if return_daily_paths:
                daily_paths[cache_key] = {
                    "strategy_name": strat_name,
                    "cal_level": cal_lbl,
                    "cost_bps": c_bps,
                    "rebalance_every": int(h_reb),
                    "mean_mode": str(cfg.mean_mode),
                    "net_returns": net_ret,
                    "step_outputs": step_outs,
                    "ew_excess_ret": ew_excess_by_cost[c_bps],
                    "lw_minvar_excess_ret": lw_excess_by_cost[c_bps],
                    "lw_minvar_capped_excess_ret": lw_capped_excess_by_cost[c_bps],
                }
            summaries.append(
                _summarize_backtest_path(
                    strategy_name=strat_name,
                    cal_level=cal_lbl,
                    cost_bps=c_bps,
                    rebalance_every=h_reb,
                    mean_mode=cfg.mean_mode,
                    net_returns=net_ret,
                    step_outputs=step_outs,
                    risk_free_annual=cfg.risk_free_annual,
                    ew_excess_ret=ew_excess_by_cost[c_bps],
                    lw_minvar_excess_ret=lw_excess_by_cost[c_bps],
                    lw_minvar_capped_excess_ret=lw_capped_excess_by_cost[c_bps],
                    bootstrap_block_len=cfg.bootstrap_block_len,
                    bootstrap_reps=cfg.bootstrap_reps,
                    seed=cfg.seed,
                )
            )

    out_payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "calibration_ladder": calibration_summary,
        "portfolios": [s.to_dict() for s in summaries],
        "lora_summary": lora_summary_dict,
    }
    if single_horizon_lora_summary is not None:
        out_payload["single_horizon_lora_summary"] = dict(single_horizon_lora_summary)
    if return_daily_paths:
        out_payload["daily_paths"] = daily_paths
        out_payload["calibration_accum"] = calibration_accum
        out_payload["terminal_state"] = {
            "n_assets": int(n_assets),
            "prev_simplex": terminal_prev_simplex,
            "holdings": terminal_holdings,
        }
    return out_payload


def _fit_val2_lora_and_adapt_series(
    *,
    stitched_out: Stage1Output,
    mu_series: np.ndarray,
    sig_series: np.ndarray,
    y_fun_series: np.ndarray,
    valid_mask_all: np.ndarray,
    msg_vol_all: np.ndarray | None,
    h_repr_all: np.ndarray | None,
    w_fun_series: np.ndarray,
    quantiles: Sequence[float],
    t_val2: int,
    horizon_lag: int,
    h_reb: int,
    cfg: Stage2Config,
) -> tuple[np.ndarray, np.ndarray, int, dict[str, Any]]:
    """Fit detached-radius Val-2 LoRA strictly on ``lora_idx`` and adapt ``[warmup_start:]`` tail moments."""
    lora_idx, cal_warmup_idx = split_val2_lora_and_warmup(
        t_val2,
        lora_frac=cfg.lora_val2_frac,
        purge_bars=cfg.purge_bars,
        embargo_bars=cfg.embargo_bars,
    )
    t_lora = int(lora_idx.size)
    warmup_start = int(cal_warmup_idx[0])
    assert int(lora_idx[-1]) + cfg.purge_bars + cfg.embargo_bars < warmup_start

    if h_repr_all is None:
        resolved_h_repr = build_causal_forecast_h_repr(
            stitched_out,
            sig_series,
            funnel_weights=w_fun_series,
            quantiles=quantiles,
            alpha=cfg.alpha,
            sigma_floor=cfg.sigma_floor,
        )
    else:
        resolved_h_repr = np.asarray(h_repr_all, dtype=np.float64)
        if resolved_h_repr.ndim != 3 or resolved_h_repr.shape[:2] != mu_series.shape:
            raise ValueError(
                f"Expected h_repr shape ({mu_series.shape[0]}, {mu_series.shape[1]}, d_in), got {resolved_h_repr.shape}"
            )

    # 1. Causal pre-LoRA calibration strictly within Val-2_lora [0..t_lora-1] to obtain detached radii r_fixed.
    lora_stride = max(1, min(int(h_reb), 2))
    raw_lora_min_cov = min(int(cfg.min_cov_samples), max(12, 2 * int(cfg.n_factors)))
    eff_lora_min_cov = (
        raw_lora_min_cov
        if t_lora >= horizon_lag + raw_lora_min_cov
        else max(2, min(raw_lora_min_cov, max(2, t_lora - horizon_lag)))
    )
    cfg_lora = dataclasses.replace(
        cfg,
        min_cov_samples=eff_lora_min_cov,
        min_score_burnin=max(1, min(int(cfg.min_score_burnin), eff_lora_min_cov)),
    )

    msg_lora = msg_vol_all[lora_idx] if msg_vol_all is not None else None
    lora_steps, lora_covs = run_causal_calibration_ladder(
        mu_series[lora_idx],
        sig_series[lora_idx],
        y_fun_series[lora_idx],
        valid_mask=valid_mask_all[lora_idx],
        cal_level="Cal-5",
        cfg=cfg_lora,
        eval_start_idx=0,
        horizon_lag=horizon_lag,
        msg_vol=msg_lora,
    )

    vm_lora = valid_mask_all[lora_idx]
    start_lora_step = min(t_lora - 1, horizon_lag + eff_lora_min_cov - 1) if t_lora > horizon_lag else 0
    step_indices = [t for t in range(start_lora_step, t_lora, lora_stride) if bool(np.any(vm_lora[t]))]
    if not step_indices:
        step_indices = [t for t in range(0, t_lora, h_reb) if bool(np.any(vm_lora[t]))]
    if not step_indices:
        fallback_valid = [t for t in range(t_lora) if bool(np.any(vm_lora[t]))]
        if not fallback_valid:
            raise ValueError("Val-2_lora slice contains zero active assets across all bars")
        step_indices = [fallback_valid[0]]

    b_std_steps = [lora_covs[t].b_std for t in step_indices]
    psi_std_steps = [lora_covs[t].psi_std for t in step_indices]
    if cfg.radius_mode == "projected_1d":
        r_proj_lora, _ = calibrate_causal_projected_1d(
            lora_steps,
            lora_covs,
            mu_series[lora_idx],
            y_fun_series[lora_idx],
            valid_mask_slice=vm_lora,
            cfg=cfg_lora,
            eval_offset=0,
            horizon_lag=horizon_lag,
            rebalance_every=h_reb,
            daily_ret_slice=None,
            mode_override="socp",
            lambda_tc=cfg.lambda_tc,
            lambda_div=cfg.lambda_div,
            tau_risk=None,
        )
        r_fixed_steps = [float(r_proj_lora[t]) for t in step_indices]
    else:
        r_fixed_steps = [float(lora_steps[t].radius) for t in step_indices]

    # 2. Fit detached-radius LoRA strictly on Val-2_lora (adapt_mu enabled only in shrunk_mu mode).
    adapt_mu = bool(cfg.mean_mode == "shrunk_mu")
    adapter, fit_summary = fit_val2_detached_lora(
        h_repr_lora=resolved_h_repr[lora_idx],
        mu_bar_lora=mu_series[lora_idx],
        sigma_bar_lora=sig_series[lora_idx],
        y_fun_lora=y_fun_series[lora_idx],
        b_std_steps=b_std_steps,
        psi_std_steps=psi_std_steps,
        r_fixed_steps=r_fixed_steps,
        step_indices=step_indices,
        valid_mask_lora=vm_lora,
        rank=cfg.lora_rank,
        alpha_lora=cfg.lora_alpha,
        trust_rho=cfg.lora_trust_rho,
        lr=cfg.lora_lr,
        epochs=cfg.lora_epochs,
        adapt_mu=adapt_mu,
        eps_w=cfg.eps_w,
        eps_tc=cfg.eps_tc,
        lambda_tc=cfg.lambda_tc,
        lambda_div=cfg.lambda_div,
        w_max=cfg.w_max,
        seed=cfg.seed,
    )
    adapter.eval()

    # 3. Freeze adapter and adapt [Val-2_cal, Test] starting strictly at min_idx = warmup_start.
    # Slicing from warmup_start enforces min_idx = int(cal_warmup_idx[0]) so post-adaptation conformal scores
    # on Val-2_cal -> Test are 100% exchangeable with adapted Test predictions.
    mu_post = mu_series.copy()
    sig_post = sig_series.copy()
    mu_adapted_tail, sig_adapted_tail = adapter.adapt_numpy(
        resolved_h_repr[warmup_start:],
        mu_series[warmup_start:],
        sig_series[warmup_start:],
    )
    mu_post[warmup_start:] = mu_adapted_tail
    sig_post[warmup_start:] = np.maximum(sig_adapted_tail, cfg.sigma_floor)

    b_fro_norms = [float(np.linalg.norm(b, ord="fro")) for b in b_std_steps]
    summary_out: dict[str, Any] = {
        **fit_summary.to_dict(),
        "adapt_mu": adapt_mu,
        "n_lora_bars": t_lora,
        "n_cal_warmup_bars": int(cal_warmup_idx.size),
        "cal_warmup_start_idx": warmup_start,
        "n_factor_active_steps": int(sum(1 for fn in b_fro_norms if fn > 1e-8)),
        "mean_b_std_fro_norm": float(np.mean(b_fro_norms)) if b_fro_norms else 0.0,
        "lora_min_cov_samples": int(eff_lora_min_cov),
    }
    return mu_post, sig_post, warmup_start, summary_out


def _evaluate_post_lora_portfolio_decisions(
    *,
    mu_post: np.ndarray,
    sig_post: np.ndarray,
    y_fun_series: np.ndarray,
    valid_mask_all: np.ndarray,
    daily_ret_all: np.ndarray,
    msg_vol_all: np.ndarray | None,
    t_val2: int,
    warmup_start: int,
    horizon_lag: int,
    h_reb: int,
    cal_level: CalibrationLevel,
    variant_cfg: Stage2Config,
    mode_override: SOCPMode | None,
    lambda_tc: float,
    lambda_div: float,
    tau_risk: float | None,
    initial_prev_simplex: np.ndarray | None = None,
    cal_cache: dict[
        tuple[CalibrationLevel, float],
        tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]],
    ]
    | None = None,
) -> list[_RebalanceDecision]:
    """Run causal post-adaptation recalibration on ``[warmup_start:]`` and solve Test portfolio decisions."""
    eval_offset = int(t_val2) - int(warmup_start)
    cache_key = (cal_level, float(variant_cfg.aci_gamma))
    if cal_cache is not None and cache_key in cal_cache:
        steps_all, covs_all = cal_cache[cache_key]
    else:
        msg_tail = msg_vol_all[warmup_start:] if msg_vol_all is not None else None
        steps_all_raw, covs_all = run_causal_calibration_ladder(
            mu_post[warmup_start:],
            sig_post[warmup_start:],
            y_fun_series[warmup_start:],
            valid_mask=valid_mask_all[warmup_start:],
            cal_level=cal_level,
            cfg=variant_cfg,
            eval_start_idx=(eval_offset if cal_level == "Cal-0" else 0),
            horizon_lag=horizon_lag,
            msg_vol=msg_tail,
        )
        # Shift step_idx from tail-relative indices back to global [Val-2, Test] indices.
        steps_all = [
            dataclasses.replace(s, step_idx=int(s.step_idx) + warmup_start)
            for s in steps_all_raw
        ]
        if cal_cache is not None:
            cal_cache[cache_key] = (steps_all, covs_all)

    if cal_level == "Cal-0":
        steps_test = steps_all
        covs_test = covs_all
        steps_all_arg: Sequence[ConformalSetStep] | None = None
        covs_all_arg: Sequence[WoodburyFactorCovariance] | None = None
    else:
        steps_test = steps_all[eval_offset:]
        covs_test = covs_all[eval_offset:]
        steps_all_arg = steps_all
        covs_all_arg = covs_all

    return _build_stage2_rebalance_decisions(
        steps_test=steps_test,
        covs_test=covs_test,
        mu_bar_all=mu_post,
        y_fun_all=y_fun_series,
        valid_mask_all=valid_mask_all,
        daily_ret_all=daily_ret_all,
        test_start_idx=t_val2,
        rebalance_every=h_reb,
        cfg=variant_cfg,
        mode_override=mode_override,
        lambda_tc=lambda_tc,
        lambda_div=lambda_div,
        tau_risk=tau_risk,
        initial_prev_simplex=initial_prev_simplex,
        steps_all=steps_all_arg,
        covs_all=covs_all_arg,
        horizon_lag=horizon_lag,
        warmup_start_idx=warmup_start,
    )


def _run_port5_val2_lora_pipeline(
    *,
    stitched_out: Stage1Output,
    mu_traj: np.ndarray,
    sig_traj: np.ndarray,
    y_fun_traj: np.ndarray,
    valid_mask_all: np.ndarray,
    daily_ret_all: np.ndarray,
    msg_vol_all: np.ndarray | None,
    h_repr_all: np.ndarray | None,
    w_fun_traj: np.ndarray,
    quantiles: Sequence[float],
    t_val2: int,
    h_len: int,
    h_reb: int,
    cfg: Stage2Config,
    initial_prev_simplex: np.ndarray | None = None,
) -> tuple[list[_RebalanceDecision], dict[str, Any]]:
    """Fit detached-radius Val-2 LoRA strictly on ``lora_idx``, recalibrate on ``Val-2_cal -> Test``, and solve Port-5."""
    mu_post, sig_post, warmup_start, summary_out = _fit_val2_lora_and_adapt_series(
        stitched_out=stitched_out,
        mu_series=mu_traj,
        sig_series=sig_traj,
        y_fun_series=y_fun_traj,
        valid_mask_all=valid_mask_all,
        msg_vol_all=msg_vol_all,
        h_repr_all=h_repr_all,
        w_fun_series=w_fun_traj,
        quantiles=quantiles,
        t_val2=t_val2,
        horizon_lag=h_len,
        h_reb=h_reb,
        cfg=cfg,
    )
    decs_p5 = _evaluate_post_lora_portfolio_decisions(
        mu_post=mu_post,
        sig_post=sig_post,
        y_fun_series=y_fun_traj,
        valid_mask_all=valid_mask_all,
        daily_ret_all=daily_ret_all,
        msg_vol_all=msg_vol_all,
        t_val2=t_val2,
        warmup_start=warmup_start,
        horizon_lag=h_len,
        h_reb=h_reb,
        cal_level="Cal-5",
        variant_cfg=cfg,
        mode_override="socp",
        lambda_tc=cfg.lambda_tc,
        lambda_div=cfg.lambda_div,
        tau_risk=_resolve_effective_tau_risk(cfg),
        initial_prev_simplex=initial_prev_simplex,
    )
    return decs_p5, summary_out


def _copy_lora_summary_dict(src: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy a (possibly nested) LoRA diagnostic summary mapping into plain ``dict`` containers."""
    out: dict[str, Any] = {}
    for k, v in src.items():
        if isinstance(v, Mapping):
            out[str(k)] = _copy_lora_summary_dict(v)
        elif isinstance(v, list):
            out[str(k)] = list(v)
        else:
            out[str(k)] = v
    return out


def _aggregate_lora_summary_dicts(lora_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recursively aggregate flat and nested LoRA diagnostic summary mappings across folds."""
    agg: dict[str, Any] = {}
    sum_int_keys = {"n_lora_bars", "n_cal_warmup_bars"}
    for k, v0 in lora_dicts[0].items():
        key = str(k)
        if isinstance(v0, Mapping):
            nested_list = [
                cast(Mapping[str, Any], lr[k])
                for lr in lora_dicts
                if isinstance(lr.get(k), Mapping)
            ]
            if nested_list:
                agg[key] = _aggregate_lora_summary_dicts(nested_list)
        elif isinstance(v0, bool):
            agg[key] = bool(v0)
        elif key in sum_int_keys:
            agg[key] = int(sum(int(lr[k]) for lr in lora_dicts if k in lr))
        elif isinstance(v0, int):
            agg[key] = round(float(np.mean([float(lr[k]) for lr in lora_dicts if k in lr])))
        else:
            agg[key] = float(np.mean([float(lr[k]) for lr in lora_dicts if k in lr]))
    return agg


def stitch_multifold_backtest_summaries(
    fold_results: Sequence[Mapping[str, Any]],
    *,
    cfg: Stage2Config,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], dict[str, Any] | None]:
    """Chronologically stitch multi-fold OOS daily return streams and recompute headline metrics & LW p-values."""
    if not fold_results:
        raise ValueError("fold_results must contain at least one fold result")

    if len(fold_results) == 1:
        single = fold_results[0]
        return (
            {str(k): dict(v) for k, v in single["calibration_ladder"].items()},
            [dict(p) for p in single["portfolios"]],
            _copy_lora_summary_dict(single["lora_summary"]) if single.get("lora_summary") is not None else None,
        )

    for idx, fr in enumerate(fold_results):
        if "daily_paths" not in fr:
            raise ValueError(
                f"fold_results[{idx}] is missing 'daily_paths'; call run_stage2_ablation_backtest(..., return_daily_paths=True)"
            )
        if not isinstance(fr["daily_paths"], Mapping):
            raise TypeError(f"fold_results[{idx}]['daily_paths'] must be a Mapping")

    r_f_daily = float((1.0 + float(cfg.risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
    first_paths = cast(Mapping[tuple[str, float], Mapping[str, Any]], fold_results[0]["daily_paths"])
    all_paths = [cast(Mapping[tuple[str, float], Mapping[str, Any]], fr["daily_paths"]) for fr in fold_results]

    stitched_portfolios: list[dict[str, Any]] = []
    for key, p0 in first_paths.items():
        strat_name, cost_bps = str(key[0]), float(key[1])
        matched = []
        for f_idx, pm in enumerate(all_paths):
            if key not in pm:
                raise KeyError(f"Strategy/cost key {key!r} missing from fold_results[{f_idx}]['daily_paths']")
            matched.append(pm[key])

        stitched_net_ret = np.ascontiguousarray(
            np.concatenate([np.asarray(fp["net_returns"], dtype=np.float64) for fp in matched], axis=0),
            dtype=np.float64,
        )
        stitched_steps: list[PortfolioStepOutput] = [
            step for fp in matched for step in cast(Sequence[PortfolioStepOutput], fp["step_outputs"])
        ]

        if all("ew_excess_ret" in fp for fp in matched):
            stitched_ew_excess = np.ascontiguousarray(
                np.concatenate([np.asarray(fp["ew_excess_ret"], dtype=np.float64) for fp in matched], axis=0),
                dtype=np.float64,
            )
        else:
            ew_key = ("equal_weight_1_n", cost_bps)
            if not all(ew_key in pm for pm in all_paths):
                raise ValueError(f"Missing equal_weight_1_n daily path for cost_bps={cost_bps}")
            stitched_ew_excess = np.ascontiguousarray(
                np.concatenate(
                    [np.asarray(pm[ew_key]["net_returns"], dtype=np.float64) - r_f_daily for pm in all_paths],
                    axis=0,
                ),
                dtype=np.float64,
            )

        if all("lw_minvar_excess_ret" in fp for fp in matched):
            stitched_lw_excess = np.ascontiguousarray(
                np.concatenate([np.asarray(fp["lw_minvar_excess_ret"], dtype=np.float64) for fp in matched], axis=0),
                dtype=np.float64,
            )
        else:
            lw_key = ("ledoit_wolf_min_var", cost_bps)
            if not all(lw_key in pm for pm in all_paths):
                raise ValueError(f"Missing ledoit_wolf_min_var daily path for cost_bps={cost_bps}")
            stitched_lw_excess = np.ascontiguousarray(
                np.concatenate(
                    [np.asarray(pm[lw_key]["net_returns"], dtype=np.float64) - r_f_daily for pm in all_paths],
                    axis=0,
                ),
                dtype=np.float64,
            )

        stitched_lw_capped_excess: np.ndarray | None = None
        if all("lw_minvar_capped_excess_ret" in fp for fp in matched):
            stitched_lw_capped_excess = np.ascontiguousarray(
                np.concatenate(
                    [np.asarray(fp["lw_minvar_capped_excess_ret"], dtype=np.float64) for fp in matched],
                    axis=0,
                ),
                dtype=np.float64,
            )
        else:
            lw_cap_key = ("ledoit_wolf_min_var_capped", cost_bps)
            if all(lw_cap_key in pm for pm in all_paths):
                stitched_lw_capped_excess = np.ascontiguousarray(
                    np.concatenate(
                        [np.asarray(pm[lw_cap_key]["net_returns"], dtype=np.float64) - r_f_daily for pm in all_paths],
                        axis=0,
                    ),
                    dtype=np.float64,
                )

        summary = _summarize_backtest_path(
            strategy_name=strat_name,
            cal_level=str(p0["cal_level"]),
            cost_bps=cost_bps,
            rebalance_every=int(p0["rebalance_every"]),
            mean_mode=str(p0["mean_mode"]),
            net_returns=stitched_net_ret,
            step_outputs=stitched_steps,
            risk_free_annual=cfg.risk_free_annual,
            ew_excess_ret=stitched_ew_excess,
            lw_minvar_excess_ret=stitched_lw_excess,
            lw_minvar_capped_excess_ret=stitched_lw_capped_excess,
            bootstrap_block_len=cfg.bootstrap_block_len,
            bootstrap_reps=cfg.bootstrap_reps,
            seed=cfg.seed,
        )
        stitched_portfolios.append(summary.to_dict())

    # Aggregate calibration ladder weighted by evaluation day counts and pooled concatenated step radii.
    first_cal = cast(Mapping[str, Mapping[str, float]], fold_results[0]["calibration_ladder"])
    has_accum = all(isinstance(fr.get("calibration_accum"), Mapping) for fr in fold_results)
    agg_cal: dict[str, dict[str, float]] = {}
    for cal_lvl, rec0 in first_cal.items():
        if has_accum and all(cal_lvl in cast(Mapping[str, Any], fr["calibration_accum"]) for fr in fold_results):
            accums = [cast(Mapping[str, Any], fr["calibration_accum"])[cal_lvl] for fr in fold_results]
            total_eval_days = sum(int(a["n_eval_days"]) for a in accums)
            all_radii = np.concatenate([np.asarray(a["radii"], dtype=np.float64) for a in accums], axis=0)
            all_joint_radii = np.concatenate([np.asarray(a["joint_radii"], dtype=np.float64) for a in accums], axis=0)
            agg_cal[cal_lvl] = {
                "joint_coverage": (
                    float(sum(float(a["joint_cov_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "portfolio_bound_coverage": (
                    float(sum(float(a["opt_port_cov_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "ew_portfolio_bound_coverage": (
                    float(sum(float(a["ew_port_cov_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "avg_radius": float(np.mean(all_radii)) if all_radii.size > 0 else 0.0,
                "avg_joint_radius": float(np.mean(all_joint_radii)) if all_joint_radii.size > 0 else 0.0,
                "radius_std": float(np.std(all_radii, ddof=0)) if all_radii.size > 0 else 0.0,
                "avg_realized_score": (
                    float(sum(float(a["realized_score_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "n_eval_days": float(total_eval_days),
            }
        else:
            recs = [cast(Mapping[str, float], fr["calibration_ladder"][cal_lvl]) for fr in fold_results]
            weights = np.array([max(float(r.get("n_eval_days", 1.0)), 0.0) for r in recs], dtype=np.float64)
            w_sum = float(np.sum(weights))
            norm_w = (weights / w_sum) if w_sum > 0.0 else np.full(len(recs), 1.0 / float(len(recs)), dtype=np.float64)
            cal_merged: dict[str, float] = {}
            for metric_k in rec0:
                if metric_k == "n_eval_days":
                    cal_merged[metric_k] = w_sum
                elif metric_k == "radius_std":
                    means = np.array([float(r["avg_radius"]) for r in recs], dtype=np.float64)
                    stds = np.array([float(r["radius_std"]) for r in recs], dtype=np.float64)
                    pooled_mean = float(np.dot(norm_w, means))
                    pooled_var = float(np.dot(norm_w, stds * stds + (means - pooled_mean) ** 2))
                    cal_merged[metric_k] = math.sqrt(max(pooled_var, 0.0))
                else:
                    vals = np.array([float(r[metric_k]) for r in recs], dtype=np.float64)
                    cal_merged[metric_k] = float(np.dot(norm_w, vals))
            agg_cal[cal_lvl] = cal_merged

    lora_list = [
        cast(Mapping[str, Any], fr["lora_summary"])
        for fr in fold_results
        if fr.get("lora_summary") is not None
    ]
    agg_lora: dict[str, Any] | None = (
        _aggregate_lora_summary_dicts(lora_list) if lora_list else None
    )

    return agg_cal, stitched_portfolios, agg_lora


compute_causal_ewma20_vol = _compute_causal_ewma20_vol
compute_causal_gjr_garch_vol = _compute_causal_gjr_garch_vol

__all__ = [
    "_compute_causal_ewma20_vol",
    "_compute_causal_gjr_garch_vol",
    "build_causal_forecast_h_repr",
    "calibrate_causal_projected_1d",
    "compute_causal_ewma20_vol",
    "compute_causal_gjr_garch_vol",
    "extract_daily_simple_returns",
    "ledoit_wolf_sharpe_bootstrap_pvalue",
    "run_stage2_ablation_backtest",
    "simulate_daily_mtm_backtest",
    "solve_calibration_portfolio_step",
    "stitch_multifold_backtest_summaries",
]
