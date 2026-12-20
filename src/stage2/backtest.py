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
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]

from src.stage1.contracts import Stage1Output
from src.stage2.conformal_set import (
    ConformalSetStep,
    evaluate_calibration_step_coverage,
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
    """Circular block bootstrap test for annualized Sharpe difference (Ledoit & Wolf, 2008).

    Parameters
    ----------
    ret_a, ret_b:
        Paired 1D daily excess return arrays ``[T]``.
    block_len:
        Circular block length ``b >= 1`` (clamped to ``[1, T]``).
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

    b_len = min(max(1, int(block_len)), t_len)
    n_reps = int(n_boot)
    n_blocks = math.ceil(t_len / b_len)

    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, t_len, size=(n_reps, n_blocks), dtype=np.int64)
    offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % t_len).reshape(n_reps, n_blocks * b_len)[:, :t_len]
    assert idx.shape == (n_reps, t_len)

    boot_a = a[idx]  # [n_reps, T]
    boot_b = b[idx]  # [n_reps, T]
    mean_ba = np.mean(boot_a, axis=1)
    mean_bb = np.mean(boot_b, axis=1)
    std_ba = np.std(boot_a, axis=1, ddof=1)
    std_bb = np.std(boot_b, axis=1, ddof=1)

    valid_draw = (std_ba > 1e-12) & (std_bb > 1e-12) & np.isfinite(std_ba) & np.isfinite(std_bb)
    raw_delta_boot = _SQRT_252 * (
        mean_ba / np.maximum(std_ba, 1e-12) - mean_bb / np.maximum(std_bb, 1e-12)
    )
    delta_boot = np.where(valid_draw, raw_delta_boot, delta_obs)

    exceed = int(np.sum(np.abs(delta_boot - delta_obs) >= abs(delta_obs)))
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
    )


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


def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
) -> tuple[np.ndarray, list[PortfolioStepOutput]]:
    """Propagate daily mark-to-market drifted weights and deduct transaction costs on rebalance days.

    Returns
    -------
    tuple[np.ndarray, list[PortfolioStepOutput]]
        ``(net_daily_returns [T_test], step_outputs [n_rebalances])``.
    """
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

    # Start in 100% cash immediately prior to the first Test rebalance.
    w_hold_risky = np.zeros(n_assets, dtype=np.float64)
    w_hold_cash = 1.0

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
) -> list[_RebalanceDecision]:
    """Solve Stage 2 rebalance weights across ``Test`` at cadence ``rebalance_every``."""
    t_test = len(steps_test)
    n_assets = mu_bar_all.shape[1]
    decisions: list[_RebalanceDecision] = []
    w_prev_simplex: np.ndarray | None = None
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
            else None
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


def _build_classical_baseline_decisions(
    baseline_name: ClassicalBaselineName,
    *,
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    step1_sigma_all: np.ndarray,
    test_start_idx: int,
    t_test: int,
    rebalance_every: int,
    cfg: Stage2Config,
) -> list[_RebalanceDecision]:
    """Solve causal classical portfolio baselines using ``causal_calibration_indices(t, 1, cfg.cal_window)``."""
    n_assets = daily_ret_all.shape[1]
    decisions: list[_RebalanceDecision] = []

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
        elif baseline_name == "ledoit_wolf_min_var":
            r_win = daily_ret_all[np.ix_(cal_idx, act_idx)]
            if r_win.shape[0] < 3 or float(np.var(r_win)) <= 1e-16:
                w_full = np.zeros(n_assets, dtype=np.float64)
                w_full[act_idx] = 1.0 / float(m_act)
            else:
                lw = LedoitWolf(store_precision=False).fit(r_win)
                cov_full = np.eye(n_assets, dtype=np.float64) * (cfg.sigma_floor * cfg.sigma_floor)
                cov_full[np.ix_(act_idx, act_idx)] = np.asarray(lw.covariance_, dtype=np.float64)
                w_full = solve_min_variance_simplex(cov_full, active_mask=active_t, tol=cfg.solver_tol)
        elif baseline_name == "gjr_garch_risk_parity":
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
            sig_act = np.maximum(step1_sigma_all[global_t, act_idx], cfg.sigma_floor)
            cov_act = (sig_act[:, None] * corr_shrunk) * sig_act[None, :]
            cov_full = np.eye(n_assets, dtype=np.float64) * (cfg.sigma_floor * cfg.sigma_floor)
            cov_full[np.ix_(act_idx, act_idx)] = cov_act
            w_full = solve_risk_parity_simplex(cov_full, active_mask=active_t, tol=cfg.solver_tol)
        elif baseline_name == "hist_min_cvar":
            r_win_full = daily_ret_all[cal_idx]
            w_full = solve_historical_min_cvar_simplex(
                r_win_full,
                active_mask=active_t,
                alpha=0.05,
                l2_reg=1e-5,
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
    t_test = len(steps_test)
    if t_test == 0:
        return {
            "joint_coverage": 0.0,
            "portfolio_bound_coverage": 0.0,
            "ew_portfolio_bound_coverage": 0.0,
            "avg_radius": 0.0,
            "avg_joint_radius": 0.0,
            "radius_std": 0.0,
            "avg_realized_score": 0.0,
        }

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

        # Optimal uncertainty-set portfolio w*(x_t) tests selection-bias invariance (Cal-3..5 vs Cal-1 box).
        if cal_level in ("Cal-1", "Cal-2") and step.box_lower is not None:
            act_idx = np.flatnonzero(active_t)
            best_k = int(act_idx[int(np.argmax(step.box_lower[act_idx]))])
            w_opt = np.zeros(n_assets, dtype=np.float64)
            w_opt[best_k] = 1.0
        else:
            if w_opt_cur is None or (j % h_reb == 0) or not np.all(active_t | (w_opt_cur == 0.0)):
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

    return {
        "joint_coverage": float(np.mean(joint_cov_flags)) if joint_cov_flags else 0.0,
        "portfolio_bound_coverage": float(np.mean(opt_port_cov_flags)) if opt_port_cov_flags else 0.0,
        "ew_portfolio_bound_coverage": float(np.mean(ew_port_cov_flags)) if ew_port_cov_flags else 0.0,
        "avg_radius": float(np.mean(radii)),
        "avg_joint_radius": float(np.mean(joint_radii)),
        "radius_std": float(np.std(radii, ddof=0)),
        "avg_realized_score": float(np.mean(realized_scores)) if realized_scores else 0.0,
    }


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
    sigma_h_all = np.ascontiguousarray(np.concatenate([v2_sig_h, te_sig_h], axis=0), dtype=np.float64)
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
        sigma_panel=sigma_panel_all,
        unified_cal_scale=cfg.unified_cal_scale,
        sigma_floor=cfg.sigma_floor,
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
        sigma_panel=sigma_panel_all,
        unified_cal_scale=cfg.unified_cal_scale,
        sigma_floor=cfg.sigma_floor,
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
    calibration_summary: dict[str, dict[str, float]] = {}

    needed_traj_cals: list[CalibrationLevel] = []
    for cl in cal_levels:
        if cl not in CALIBRATION_LEVELS:
            raise ValueError(f"Unknown calibration level {cl!r}; expected one of {CALIBRATION_LEVELS}")
        if cl not in needed_traj_cals:
            needed_traj_cals.append(cl)
    if "Port-4" in resolved_port_levels and "Cal-5" not in needed_traj_cals:
        needed_traj_cals.append("Cal-5")
    if include_box_portfolios:
        for box_cl in ("Cal-1", "Cal-2"):
            typed_box = cast(CalibrationLevel, box_cl)
            if typed_box not in needed_traj_cals:
                needed_traj_cals.append(typed_box)

    for cl in needed_traj_cals:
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

    for cl in cal_levels:
        steps_cl, covs_cl = traj_cal_cache[cl]
        calibration_summary[cl] = _summarize_calibration_level(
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

    # 4. Build rebalance decision streams for classical baselines (EW & LW-MinVar always built for LW p-values).
    step1_sigma_all = _extract_step1_sigma(sigma_h_all, sigma_panel_all, sigma_floor=cfg.sigma_floor)
    baseline_decisions: dict[ClassicalBaselineName, list[_RebalanceDecision]] = {}
    baselines_to_solve: tuple[ClassicalBaselineName, ...] = (
        CLASSICAL_BASELINES if include_baselines else ("equal_weight_1_n", "ledoit_wolf_min_var")
    )
    for b_name in baselines_to_solve:
        baseline_decisions[b_name] = _build_classical_baseline_decisions(
            b_name,
            daily_ret_all=daily_ret_all,
            valid_mask_all=valid_mask_all,
            step1_sigma_all=step1_sigma_all,
            test_start_idx=test_start_idx,
            t_test=t_test,
            rebalance_every=h_reb,
            cfg=cfg,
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
            )
            strategy_specs.append((f"{box_cl}-Box", box_cl, box_decs))

    single_cal4_cache: tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]] | None = None
    lora_summary_dict: dict[str, Any] | None = None

    for pl in resolved_port_levels:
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
            )
            strategy_specs.append(("Port-0", "Cal-0", decs))

        elif pl == "Port-1":
            cfg_static = dataclasses.replace(cfg, aci_gamma=0.0)
            s_p1, c_p1 = run_causal_calibration_ladder(
                mu_single,
                sig_single,
                y_fun_single,
                valid_mask=valid_mask_all,
                cal_level="Cal-3",
                cfg=cfg_static,
                eval_start_idx=test_start_idx,
                horizon_lag=eff_h_single,
                msg_vol=msg_vol_all,
            )
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_p1,
                covs_test=c_p1,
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
                    eval_start_idx=test_start_idx,
                    horizon_lag=eff_h_single,
                    msg_vol=msg_vol_all,
                )
            s_c4, c_c4 = single_cal4_cache
            lam_tc = cfg.lambda_tc if pl == "Port-3" else 0.0
            lam_div = cfg.lambda_div if pl == "Port-3" else 0.0
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_c4,
                covs_test=c_c4,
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
            )
            strategy_specs.append((pl, "Cal-4", decs))

        elif pl == "Port-4":
            s_c5, c_c5 = traj_cal_cache["Cal-5"]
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
                tau_risk=cfg.tau_risk,
            )
            strategy_specs.append(("Port-4", "Cal-5", decs))

        elif pl == "Port-5":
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
            )
            strategy_specs.append(("Port-5", "Cal-5", decs_p5))

    # 6. Evaluate daily MTM paths and economic metrics across every cost_bps in cfg.cost_bps_grid.
    r_f_daily = float((1.0 + float(cfg.risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
    ew_excess_by_cost: dict[float, np.ndarray] = {}
    lw_excess_by_cost: dict[float, np.ndarray] = {}
    for cost_bps in cfg.cost_bps_grid:
        ew_ret, _ = simulate_daily_mtm_backtest(
            baseline_decisions["equal_weight_1_n"],
            daily_ret_test,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cost_bps=cost_bps,
            risk_free_annual=cfg.risk_free_annual,
        )
        lw_ret, _ = simulate_daily_mtm_backtest(
            baseline_decisions["ledoit_wolf_min_var"],
            daily_ret_test,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cost_bps=cost_bps,
            risk_free_annual=cfg.risk_free_annual,
        )
        ew_excess_by_cost[cost_bps] = ew_ret - r_f_daily
        lw_excess_by_cost[cost_bps] = lw_ret - r_f_daily

    summaries: list[Stage2BacktestSummary] = []
    for strat_name, cal_lbl, decs in strategy_specs:
        for cost_bps in cfg.cost_bps_grid:
            net_ret, step_outs = simulate_daily_mtm_backtest(
                decs,
                daily_ret_test,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cost_bps=cost_bps,
                risk_free_annual=cfg.risk_free_annual,
            )
            summaries.append(
                _summarize_backtest_path(
                    strategy_name=strat_name,
                    cal_level=cal_lbl,
                    cost_bps=cost_bps,
                    rebalance_every=h_reb,
                    mean_mode=cfg.mean_mode,
                    net_returns=net_ret,
                    step_outputs=step_outs,
                    risk_free_annual=cfg.risk_free_annual,
                    ew_excess_ret=ew_excess_by_cost[cost_bps],
                    lw_minvar_excess_ret=lw_excess_by_cost[cost_bps],
                    bootstrap_block_len=cfg.bootstrap_block_len,
                    bootstrap_reps=cfg.bootstrap_reps,
                    seed=cfg.seed,
                )
            )

    return {
        "config": cfg.to_dict(),
        "calibration_ladder": calibration_summary,
        "portfolios": [s.to_dict() for s in summaries],
        "lora_summary": lora_summary_dict,
    }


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
) -> tuple[list[_RebalanceDecision], dict[str, Any]]:
    """Fit detached-radius Val-2 LoRA strictly on ``lora_idx``, recalibrate on ``Val-2_cal -> Test``, and solve Port-5."""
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
            sig_traj,
            funnel_weights=w_fun_traj,
            quantiles=quantiles,
            alpha=cfg.alpha,
            sigma_floor=cfg.sigma_floor,
        )
    else:
        resolved_h_repr = np.asarray(h_repr_all, dtype=np.float64)
        if resolved_h_repr.ndim != 3 or resolved_h_repr.shape[:2] != mu_traj.shape:
            raise ValueError(
                f"Expected h_repr shape ({mu_traj.shape[0]}, {mu_traj.shape[1]}, d_in), got {resolved_h_repr.shape}"
            )

    # 1. Causal pre-LoRA calibration strictly within Val-2_lora [0..t_lora-1] to obtain detached radii r_fixed.
    msg_lora = msg_vol_all[lora_idx] if msg_vol_all is not None else None
    lora_steps, lora_covs = run_causal_calibration_ladder(
        mu_traj[lora_idx],
        sig_traj[lora_idx],
        y_fun_traj[lora_idx],
        valid_mask=valid_mask_all[lora_idx],
        cal_level="Cal-5",
        cfg=cfg,
        eval_start_idx=0,
        horizon_lag=h_len,
        msg_vol=msg_lora,
    )

    vm_lora = valid_mask_all[lora_idx]
    lora_stride = max(h_reb, h_len)
    start_lora_step = h_len if t_lora > h_len else 0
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
    r_fixed_steps = [float(lora_steps[t].radius) for t in step_indices]

    # 2. Fit detached-radius LoRA strictly on Val-2_lora (adapt_mu enabled only in shrunk_mu mode).
    adapt_mu = bool(cfg.mean_mode == "shrunk_mu")
    adapter, fit_summary = fit_val2_detached_lora(
        h_repr_lora=resolved_h_repr[lora_idx],
        mu_bar_lora=mu_traj[lora_idx],
        sigma_bar_lora=sig_traj[lora_idx],
        y_fun_lora=y_fun_traj[lora_idx],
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
        seed=cfg.seed,
    )
    adapter.eval()

    # 3. Freeze adapter and adapt [Val-2_cal, Test] starting strictly at min_idx = warmup_start.
    # Slicing from warmup_start enforces min_idx = int(cal_warmup_idx[0]) so post-adaptation conformal scores
    # on Val-2_cal -> Test are 100% exchangeable with adapted Test predictions.
    mu_post = mu_traj.copy()
    sig_post = sig_traj.copy()
    mu_adapted_tail, sig_adapted_tail = adapter.adapt_numpy(
        resolved_h_repr[warmup_start:],
        mu_traj[warmup_start:],
        sig_traj[warmup_start:],
    )
    mu_post[warmup_start:] = mu_adapted_tail
    sig_post[warmup_start:] = np.maximum(sig_adapted_tail, cfg.sigma_floor)

    msg_tail = msg_vol_all[warmup_start:] if msg_vol_all is not None else None
    steps_p5_raw, covs_p5 = run_causal_calibration_ladder(
        mu_post[warmup_start:],
        sig_post[warmup_start:],
        y_fun_traj[warmup_start:],
        valid_mask=valid_mask_all[warmup_start:],
        cal_level="Cal-5",
        cfg=cfg,
        eval_start_idx=t_val2 - warmup_start,
        horizon_lag=h_len,
        msg_vol=msg_tail,
    )
    # Shift step_idx from tail-relative indices back to global [Val-2, Test] indices.
    steps_p5 = [
        dataclasses.replace(s, step_idx=int(s.step_idx) + warmup_start)
        for s in steps_p5_raw
    ]

    decs_p5 = _build_stage2_rebalance_decisions(
        steps_test=steps_p5,
        covs_test=covs_p5,
        mu_bar_all=mu_post,
        y_fun_all=y_fun_traj,
        valid_mask_all=valid_mask_all,
        daily_ret_all=daily_ret_all,
        test_start_idx=t_val2,
        rebalance_every=h_reb,
        cfg=cfg,
        mode_override="socp",
        lambda_tc=cfg.lambda_tc,
        lambda_div=cfg.lambda_div,
        tau_risk=cfg.tau_risk,
    )

    summary_out: dict[str, Any] = {
        **fit_summary.to_dict(),
        "adapt_mu": adapt_mu,
        "n_lora_bars": t_lora,
        "n_cal_warmup_bars": int(cal_warmup_idx.size),
        "cal_warmup_start_idx": warmup_start,
    }
    return decs_p5, summary_out


__all__ = [
    "build_causal_forecast_h_repr",
    "extract_daily_simple_returns",
    "ledoit_wolf_sharpe_bootstrap_pvalue",
    "run_stage2_ablation_backtest",
    "simulate_daily_mtm_backtest",
    "solve_calibration_portfolio_step",
]
