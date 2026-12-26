"""Stage 2 Conformal Ellipsoidal SOCP, Woodbury covariance, and Val-2 LoRA smoke contract tests.

Grounded in:
- Yeh et al. (2025), *End-to-End Conformal Calibration for Optimization Under Uncertainty*
  [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6, 23, 25 | Alg. 1, App. C.2, Thm. D.1]
- Gibbs & Candes (2021), *Adaptive Conformal Inference Under Distribution Shift*
  [models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy import stats  # type: ignore[import-untyped]

from scripts import run_stage2_socp
from src.stage1.contracts import Stage1Output
from src.stage2 import (
    CALIBRATION_LEVELS,
    CLASSICAL_BASELINES,
    PORTFOLIO_LEVELS,
    STAGE2_DEFAULT_QUANTILES,
    DetachedRadiusLoRAAdapter,
    PortfolioStepOutput,
    Stage2BacktestSummary,
    Stage2Config,
    WoodburyFactorCovariance,
    calibrate_causal_projected_1d,
    causal_calibration_indices,
    evaluate_calibration_step_coverage,
    fit_val2_detached_lora,
    ledoit_wolf_sharpe_bootstrap_pvalue,
    project_capped_simplex,
    project_simplex,
    run_causal_calibration_ladder,
    run_stage2_ablation_backtest,
    solve_smooth_socp,
    solve_socp_differentiable,
    split_val2_lora_and_warmup,
    stitch_multifold_backtest_summaries,
)

pytestmark = pytest.mark.smoke


def _make_compact_stage1_split_pair(
    *,
    seed: int = 123,
    n_assets: int = 12,
    t_val2: int = 64,
    t_test: int = 30,
    horizon: int = 10,
) -> tuple[Stage1Output, Stage1Output, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic causal synthetic (Val-2, Test) Stage1Output bundles for fast ablation checks."""
    rng = np.random.default_rng(seed)
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)  # [Q]

    t_total = t_val2 + t_test
    t_raw = t_total + horizon + 2
    k_true = 3

    loadings = rng.normal(0.0, 0.45, size=(n_assets, k_true))  # [N, K_true]
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.40
    idio_vol = rng.uniform(0.007, 0.018, size=(n_assets,))  # [N]
    drift = rng.normal(0.0002, 0.0003, size=(n_assets,))  # [N]

    factors = rng.normal(0.0, 0.012, size=(t_raw, k_true))  # [T_raw, K_true]
    eps = rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * idio_vol[None, :]  # [T_raw, N]
    r_daily = drift[None, :] + factors @ loadings.T + eps  # [T_raw, N]

    targets_all = np.zeros((t_total, n_assets, horizon), dtype=np.float64)  # [T_total, N, H]
    targets_all[:, :, 0] = r_daily[:t_total]
    for h_idx in range(1, horizon):
        targets_all[:, :, h_idx] = targets_all[:, :, h_idx - 1] + r_daily[h_idx : t_total + h_idx]

    base_sig = np.sqrt(np.sum(loadings * loadings, axis=1) * (0.012**2) + idio_vol * idio_vol)  # [N]
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)  # [H]
    sigma_h_all = base_sig[None, :, None] * np.sqrt(h_steps)[None, None, :] * np.ones((t_total, 1, 1))

    # Strictly causal noisy point forecast using only past returns (< t).
    mu_pred_1d = np.zeros((t_total, n_assets), dtype=np.float64)
    for t in range(1, t_total):
        mu_pred_1d[t] = 0.15 * np.mean(r_daily[max(0, t - 5) : t], axis=0)
    mu_pred_all = (0.5 * drift[None, :, None] + mu_pred_1d[:, :, None]) * h_steps[None, None, :]  # [T_total, N, H]

    asym = rng.uniform(0.92, 1.12, size=(1, n_assets, 1, 1))
    offsets = sigma_h_all[:, :, :, None] * z_grid[None, None, None, :]
    offsets = np.where(offsets < 0.0, offsets * asym, offsets / asym)
    q_hat_all = np.ascontiguousarray(mu_pred_all[:, :, :, None] + offsets, dtype=np.float64)  # [T_total, N, H, Q]

    valid_mask_all = np.ones((t_total, n_assets), dtype=bool)
    valid_mask_all[:, -1] = False  # Keep one inactive asset to exercise masked full-universe handling.
    msg_vol_all = np.abs(rng.normal(0.5, 0.3, size=(t_total,))).astype(np.float64)

    assert q_hat_all.shape == (t_total, n_assets, horizon, len(quantiles))
    assert sigma_h_all.shape == (t_total, n_assets, horizon)
    assert targets_all.shape == (t_total, n_assets, horizon)

    val2_out = Stage1Output(
        q_hat=torch.from_numpy(q_hat_all[:t_val2]),
        sigma_h=torch.from_numpy(sigma_h_all[:t_val2]),
        valid_mask=torch.from_numpy(valid_mask_all[:t_val2]),
    )
    test_out = Stage1Output(
        q_hat=torch.from_numpy(q_hat_all[t_val2:]),
        sigma_h=torch.from_numpy(sigma_h_all[t_val2:]),
        valid_mask=torch.from_numpy(valid_mask_all[t_val2:]),
    )
    return (
        val2_out,
        test_out,
        targets_all[:t_val2],
        targets_all[t_val2:],
        msg_vol_all[:t_val2],
        msg_vol_all[t_val2:],
    )


def test_woodbury_inverse_and_whitening_parity_n300_k10() -> None:
    """Contract 1: Woodbury inverse, linear solve, and symmetric whitening parity at N=300, K=10 (< 1e-6)."""
    rng = np.random.default_rng(20260401)
    n_assets, n_factors, batch_size = 300, 10, 8

    factor_f = rng.normal(0.0, 0.25, size=(n_assets, n_factors)).astype(np.float64)  # [300, 10]
    diag_d = rng.uniform(1e-3, 0.15, size=(n_assets,)).astype(np.float64)  # [300]
    assert factor_f.shape == (300, 10)
    assert diag_d.shape == (300,) and bool(np.all(diag_d >= 1e-3))

    cov = WoodburyFactorCovariance.from_low_rank(factor_f, diag_d)
    assert cov.n_assets == n_assets and cov.n_factors == n_factors
    assert cov.factor_loadings_f.shape == (n_assets, n_factors)
    assert cov.diag_d.shape == (n_assets,)

    omega_dense = cov.to_dense()  # [300, 300]
    assert omega_dense.shape == (n_assets, n_assets)
    omega_inv_dense = np.linalg.inv(omega_dense)  # [300, 300]

    # 1. Materialized Woodbury inverse matches dense inverse to < 1e-6.
    woodbury_inv = cov.materialize_woodbury_inv()  # [300, 300]
    assert woodbury_inv.shape == (n_assets, n_assets)
    inv_err = float(np.max(np.abs(woodbury_inv - omega_inv_dense)))
    assert inv_err < 1e-6, f"Woodbury inverse max abs diff {inv_err:.3e} >= 1e-6"

    # 2. Batched and 1D apply_inv parity on V [8, 300] to < 1e-6.
    v_batch = rng.normal(0.0, 1.0, size=(batch_size, n_assets)).astype(np.float64)  # [8, 300]
    assert v_batch.shape == (8, 300)
    solved_batch = cov.apply_inv(v_batch)  # [8, 300]
    expected_batch = v_batch @ omega_inv_dense.T
    assert solved_batch.shape == (8, 300)
    apply_inv_err = float(np.max(np.abs(solved_batch - expected_batch)))
    assert apply_inv_err < 1e-6, f"apply_inv batch max abs diff {apply_inv_err:.3e} >= 1e-6"

    solved_1d = cov.apply_inv(v_batch[0])
    assert solved_1d.shape == (n_assets,)
    assert float(np.max(np.abs(solved_1d - (omega_inv_dense @ v_batch[0])))) < 1e-6

    # 3. Symmetric whitening norm matches mahalanobis_norm and dense sqrt(diag(V inv(Omega) V^T)) to < 1e-6.
    whitened = cov.whiten(v_batch)  # [8, 300]
    assert whitened.shape == (8, 300)
    whiten_l2 = np.linalg.norm(whitened, axis=-1)  # [8]
    mahal_norms = cov.mahalanobis_norm(v_batch)
    assert isinstance(mahal_norms, np.ndarray) and mahal_norms.shape == (8,)
    dense_mahal = np.sqrt(np.diag(v_batch @ omega_inv_dense @ v_batch.T))  # [8]

    whiten_vs_mahal_err = float(np.max(np.abs(whiten_l2 - mahal_norms)))
    mahal_vs_dense_err = float(np.max(np.abs(mahal_norms - dense_mahal)))
    assert whiten_vs_mahal_err < 1e-6, f"||whiten(V)||_2 vs mahalanobis_norm diff {whiten_vs_mahal_err:.3e} >= 1e-6"
    assert mahal_vs_dense_err < 1e-6, f"mahalanobis_norm vs dense diff {mahal_vs_dense_err:.3e} >= 1e-6"
    assert abs(cov.quad_form(v_batch[0]) - float(v_batch[0] @ omega_dense @ v_batch[0])) < 1e-6


def test_selection_bias_invariance_cal3_vs_cal1_correlated_gaussian() -> None:
    """Contract 2: Cal-3 ellipsoidal SOCP resists optimization selection bias on correlated Gaussian panels."""
    rng = np.random.default_rng(20260402)
    n_assets, n_factors, t_total = 28, 5, 590
    cal_window = 140
    eval_start_idx = 290
    horizon_lag = 5
    alpha = 0.10

    # Correlated Gaussian factor DGP + noisy point forecasts mu_bar_t = mu_true_t + forecast_noise_t.
    # Forecast noise keeps residuals (y_t - mu_bar_t) exchangeable Gaussian across t while exposing
    # marginal box optimization (Cal-1, mode='box_lp') to the Optimizer's Curse (selection bias).
    loadings = rng.normal(0.0, 0.35, size=(n_assets, n_factors)).astype(np.float64)  # [N, K]
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.45
    idio_sd = rng.uniform(0.012, 0.020, size=(n_assets,)).astype(np.float64)  # [N]

    true_signal = rng.normal(0.0, 0.008, size=(t_total, n_assets)).astype(np.float64)  # [T, N]
    factor_shocks = rng.normal(0.0, 0.018, size=(t_total, n_factors)).astype(np.float64)  # [T, K]
    idio_shocks = rng.normal(0.0, 1.0, size=(t_total, n_assets)) * idio_sd[None, :]  # [T, N]
    y_fun = true_signal + factor_shocks @ loadings.T + idio_shocks  # [T, N]

    forecast_err_sd = 0.018
    mu_bar = true_signal + rng.normal(0.0, forecast_err_sd, size=(t_total, n_assets))  # [T, N]
    marginal_resid_sd = np.sqrt(
        np.sum(loadings * loadings, axis=1) * (0.018**2) + idio_sd * idio_sd + forecast_err_sd**2
    )  # [N]
    sigma_bar = np.broadcast_to(marginal_resid_sd[None, :], (t_total, n_assets)).copy()  # [T, N]
    valid_mask = np.ones((t_total, n_assets), dtype=bool)
    assert y_fun.shape == (t_total, n_assets) and mu_bar.shape == (t_total, n_assets)

    cfg_static = Stage2Config(
        alpha=alpha,
        horizon=horizon_lag,
        cal_window=cal_window,
        min_cov_samples=30,
        n_factors=n_factors,
        aci_gamma=0.0,
        solver_backend="native",
        solver_max_iter=120,
    )
    cfg_aci = Stage2Config.from_mapping({**cfg_static.to_dict(), "aci_gamma": 0.005})

    steps_cal3, covs_cal3 = run_causal_calibration_ladder(
        mu_bar,
        sigma_bar,
        y_fun,
        valid_mask=valid_mask,
        cal_level="Cal-3",
        cfg=cfg_aci,
        eval_start_idx=eval_start_idx,
        horizon_lag=horizon_lag,
    )
    steps_cal1, covs_cal1 = run_causal_calibration_ladder(
        mu_bar,
        sigma_bar,
        y_fun,
        valid_mask=valid_mask,
        cal_level="Cal-1",
        cfg=cfg_aci,
        eval_start_idx=eval_start_idx,
        horizon_lag=horizon_lag,
    )
    steps_cal2, covs_cal2 = run_causal_calibration_ladder(
        mu_bar,
        sigma_bar,
        y_fun,
        valid_mask=valid_mask,
        cal_level="Cal-2",
        cfg=cfg_aci,
        eval_start_idx=eval_start_idx,
        horizon_lag=horizon_lag,
    )
    steps_cal3_g0, _ = run_causal_calibration_ladder(
        mu_bar,
        sigma_bar,
        y_fun,
        valid_mask=valid_mask,
        cal_level="Cal-3",
        cfg=cfg_static,
        eval_start_idx=eval_start_idx,
        horizon_lag=horizon_lag,
    )
    steps_cal4_g0, _ = run_causal_calibration_ladder(
        mu_bar,
        sigma_bar,
        y_fun,
        valid_mask=valid_mask,
        cal_level="Cal-4",
        cfg=cfg_static,
        eval_start_idx=eval_start_idx,
        horizon_lag=horizon_lag,
    )

    n_eval = t_total - eval_start_idx
    assert len(steps_cal3) == n_eval == len(steps_cal1) == len(steps_cal2)

    cal3_joint_hits: list[float] = []
    cal3_port_hits: list[float] = []
    cal1_joint_hits: list[float] = []
    cal1_port_hits: list[float] = []
    cal2_joint_hits: list[float] = []

    for j in range(n_eval):
        t = eval_start_idx + j
        act_t = valid_mask[t]

        sol_cal3 = solve_smooth_socp(
            mu_eff=mu_bar[t],
            factor_f=covs_cal3[j].factor_loadings_f,
            diag_d=covs_cal3[j].diag_d,
            radius=steps_cal3[j].radius,
            active_mask=act_t,
            eps_w=cfg_aci.eps_w,
            lambda_div=cfg_aci.lambda_div,
            mode="socp",
            backend="native",
            max_iter=80,
        )
        cj3, cpb3, _ = evaluate_calibration_step_coverage(
            steps_cal3[j],
            covs_cal3[j],
            mu_bar[t],
            y_fun[t],
            active_mask_t=act_t,
            weights_simplex=sol_cal3.weights_simplex,
            eps_w=cfg_aci.eps_w,
        )
        cal3_joint_hits.append(1.0 if cj3 else 0.0)
        cal3_port_hits.append(1.0 if cpb3 else 0.0)

        assert steps_cal1[j].box_lower is not None
        sol_cal1 = solve_smooth_socp(
            mu_eff=mu_bar[t],
            factor_f=covs_cal1[j].factor_loadings_f,
            diag_d=covs_cal1[j].diag_d,
            radius=steps_cal1[j].radius,
            active_mask=act_t,
            eps_w=cfg_aci.eps_w,
            mode="box_lp",
            box_lower=steps_cal1[j].box_lower,
            backend="native",
            max_iter=80,
        )
        cj1, cpb1, _ = evaluate_calibration_step_coverage(
            steps_cal1[j],
            covs_cal1[j],
            mu_bar[t],
            y_fun[t],
            active_mask_t=act_t,
            weights_simplex=sol_cal1.weights_simplex,
            eps_w=cfg_aci.eps_w,
        )
        cal1_joint_hits.append(1.0 if cj1 else 0.0)
        cal1_port_hits.append(1.0 if cpb1 else 0.0)

        cj2, _, _ = evaluate_calibration_step_coverage(
            steps_cal2[j],
            covs_cal2[j],
            mu_bar[t],
            y_fun[t],
            active_mask_t=act_t,
            eps_w=cfg_aci.eps_w,
        )
        cal2_joint_hits.append(1.0 if cj2 else 0.0)

    cal3_joint_cov = float(np.mean(cal3_joint_hits))
    cal3_port_cov = float(np.mean(cal3_port_hits))
    cal1_joint_cov = float(np.mean(cal1_joint_hits))
    cal1_port_cov = float(np.mean(cal1_port_hits))
    cal2_joint_cov = float(np.mean(cal2_joint_hits))

    assert cal3_joint_cov >= 0.88, f"Expected Cal-3 joint_coverage >= 0.88, got {cal3_joint_cov:.3f}"
    assert cal3_port_cov >= 0.88, f"Expected Cal-3 portfolio_bound_coverage >= 0.88, got {cal3_port_cov:.3f}"
    assert cal1_joint_cov < 0.50, f"Expected Cal-1 marginal box joint_coverage < 0.50, got {cal1_joint_cov:.3f}"
    assert cal1_port_cov < cal3_port_cov - 0.10, (
        f"Expected Cal-1 optimal-portfolio bound coverage ({cal1_port_cov:.3f}) to undercut "
        f"Cal-3 ({cal3_port_cov:.3f}) by > 10%"
    )
    assert cal2_joint_cov >= 0.88, f"Expected Cal-2 Bonferroni joint_coverage >= 0.88, got {cal2_joint_cov:.3f}"

    # CVaR-CQR superquantile (Cal-4) dominates order-statistic quantile (Cal-3) under identical aci_gamma=0.0.
    radii_c3 = np.array([s.radius for s in steps_cal3_g0], dtype=np.float64)
    radii_c4 = np.array([s.radius for s in steps_cal4_g0], dtype=np.float64)
    assert bool(np.all(radii_c4 >= radii_c3 - 1e-12))


def test_socp_feasibility_global_uniqueness_and_leverage_dial_budget() -> None:
    """Contract 3: Multi-start global uniqueness (< 1e-6), Leverage Dial risk cap, and KKT backward (< 1e-5)."""
    rng = np.random.default_rng(20260403)
    n_assets, n_factors = 180, 10
    active_mask = np.ones(n_assets, dtype=bool)
    active_mask[rng.choice(n_assets, size=25, replace=False)] = False
    n_active = int(np.sum(active_mask))
    assert n_active == 155

    mu_eff = rng.normal(0.001, 0.004, size=(n_assets,)).astype(np.float64)  # [N]
    factor_f = rng.normal(0.0, 0.025, size=(n_assets, n_factors)).astype(np.float64)  # [N, K]
    diag_d = rng.uniform(2e-4, 2e-3, size=(n_assets,)).astype(np.float64)  # [N]
    w_prev = np.zeros(n_assets, dtype=np.float64)
    w_prev[active_mask] = rng.dirichlet(np.ones(n_active, dtype=np.float64))
    radius = 2.4

    # 1. Solve from 5 distinct random Dirichlet starting points on the active simplex.
    solutions: list[np.ndarray] = []
    first_res = None
    for _ in range(5):
        init_w = np.zeros(n_assets, dtype=np.float64)
        init_w[active_mask] = rng.dirichlet(rng.uniform(0.5, 2.0, size=(n_active,)))
        res = solve_smooth_socp(
            mu_eff=mu_eff,
            factor_f=factor_f,
            diag_d=diag_d,
            radius=radius,
            active_mask=active_mask,
            w_prev=w_prev,
            eps_w=1e-8,
            eps_tc=1e-4,
            lambda_tc=5e-4,
            lambda_div=1e-2,
            tau_risk=None,
            mode="socp",
            backend="native",
            tol=1e-11,
            max_iter=450,
            init_w=init_w,
        )
        if first_res is None:
            first_res = res
        w = res.weights_simplex
        assert w.shape == (n_assets,)
        assert bool(np.all(w >= -1e-12))
        assert bool(np.all(w[~active_mask] == 0.0))
        assert abs(float(w.sum()) - 1.0) < 1e-9
        solutions.append(w)

    w_0 = solutions[0]
    for idx in range(1, len(solutions)):
        diff = float(np.max(np.abs(solutions[idx] - w_0)))
        assert diff < 1e-6, f"Multi-start solution {idx} differed from w_0 by {diff:.3e} >= 1e-6"

    # 2. Tight tau_risk triggers Leverage Dial scaling into cash with worst_case_loss <= tau_risk + 1e-9.
    assert first_res is not None and first_res.worst_case_loss > 1e-3
    tight_tau = 0.35 * first_res.worst_case_loss
    res_dial = solve_smooth_socp(
        mu_eff=mu_eff,
        factor_f=factor_f,
        diag_d=diag_d,
        radius=radius,
        active_mask=active_mask,
        w_prev=w_prev,
        lambda_tc=5e-4,
        lambda_div=1e-2,
        tau_risk=tight_tau,
        c_min=0.0,
        mode="socp",
        backend="native",
        tol=1e-11,
        max_iter=450,
    )
    assert 0.0 <= res_dial.leverage_c < 1.0
    assert abs(float(res_dial.weights_risky.sum()) + res_dial.cash_weight - 1.0) < 1e-9
    assert bool(np.all(res_dial.weights_risky[~active_mask] == 0.0))
    assert res_dial.worst_case_loss <= tight_tau + 1e-9

    # 3. Differentiable KKT implicit backward matches central finite differences to < 1e-5.
    n_small, k_small = 10, 3
    mask_small = np.array([True, True, True, True, False, True, True, True, False, True], dtype=bool)
    mu_np = rng.normal(0.0, 0.01, size=(n_small,)).astype(np.float64)
    f_np = rng.normal(0.0, 0.08, size=(n_small, k_small)).astype(np.float64)
    d_np = rng.uniform(0.06, 0.16, size=(n_small,)).astype(np.float64)
    wp_np = np.zeros(n_small, dtype=np.float64)
    wp_np[mask_small] = rng.dirichlet(np.ones(int(np.sum(mask_small)), dtype=np.float64))
    probe_vec = rng.normal(0.0, 1.0, size=(n_small,)).astype(np.float64)

    mu_t = torch.tensor(mu_np, dtype=torch.float64, requires_grad=True)
    f_t = torch.tensor(f_np, dtype=torch.float64, requires_grad=True)
    d_t = torch.tensor(d_np, dtype=torch.float64, requires_grad=True)
    r_t = torch.tensor(2.1, dtype=torch.float64, requires_grad=False)
    mask_t = torch.tensor(mask_small, dtype=torch.bool)
    wp_t = torch.tensor(wp_np, dtype=torch.float64)
    probe_t = torch.tensor(probe_vec, dtype=torch.float64)

    w_star = solve_socp_differentiable(
        mu_t,
        f_t,
        d_t,
        r_t,
        active_mask=mask_t,
        w_prev=wp_t,
        eps_tc=1e-3,
        lambda_tc=2e-3,
        lambda_div=0.25,
        tol=1e-14,
        max_iter=500,
    )
    assert w_star.shape == (n_small,)
    scalar_obj = torch.dot(w_star, probe_t)
    scalar_obj.backward()
    assert mu_t.grad is not None and f_t.grad is not None and d_t.grad is not None

    def eval_probe(mu_arg: np.ndarray, f_arg: np.ndarray, d_arg: np.ndarray) -> float:
        with torch.no_grad():
            w_val = solve_socp_differentiable(
                torch.tensor(mu_arg, dtype=torch.float64),
                torch.tensor(f_arg, dtype=torch.float64),
                torch.tensor(d_arg, dtype=torch.float64),
                r_t,
                active_mask=mask_t,
                w_prev=wp_t,
                eps_tc=1e-3,
                lambda_tc=2e-3,
                lambda_div=0.25,
                tol=1e-14,
                max_iter=500,
            )
        return float(torch.dot(w_val, probe_t).item())

    fd_eps = 1e-7
    fd_mu = np.zeros_like(mu_np)
    for i in range(n_small):
        e_i = np.zeros_like(mu_np)
        e_i[i] = fd_eps
        fd_mu[i] = (eval_probe(mu_np + e_i, f_np, d_np) - eval_probe(mu_np - e_i, f_np, d_np)) / (2.0 * fd_eps)

    fd_d = np.zeros_like(d_np)
    for i in range(n_small):
        e_i = np.zeros_like(d_np)
        e_i[i] = fd_eps
        fd_d[i] = (eval_probe(mu_np, f_np, d_np + e_i) - eval_probe(mu_np, f_np, d_np - e_i)) / (2.0 * fd_eps)

    fd_f = np.zeros_like(f_np)
    for i in range(n_small):
        for k in range(k_small):
            e_ik = np.zeros_like(f_np)
            e_ik[i, k] = fd_eps
            fd_f[i, k] = (eval_probe(mu_np, f_np + e_ik, d_np) - eval_probe(mu_np, f_np - e_ik, d_np)) / (
                2.0 * fd_eps
            )

    assert float(np.max(np.abs(mu_t.grad.detach().numpy() - fd_mu))) < 1e-5
    assert float(np.max(np.abs(d_t.grad.detach().numpy() - fd_d))) < 1e-5
    assert float(np.max(np.abs(f_t.grad.detach().numpy() - fd_f))) < 1e-5


def test_port5_val2_lora_nonzero_grad_detached_radius_and_trust_region() -> None:
    """Contract 4: Purge+embargo Val-2 split, nonzero step-0 LoRA gradients, detached r_fixed, and trust region."""
    purge_bars, embargo_bars = 9, 14
    lora_idx, cal_warmup_idx = split_val2_lora_and_warmup(
        120,
        lora_frac=0.5,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
    )
    assert lora_idx.ndim == 1 and cal_warmup_idx.ndim == 1
    assert int(lora_idx.max()) + purge_bars + embargo_bars < int(cal_warmup_idx.min())

    rng = np.random.default_rng(20260404)
    t_lora, n_assets, d_in, k_fac = 24, 10, 6, 3
    h_repr_lora = rng.normal(0.0, 1.0, size=(t_lora, n_assets, d_in)).astype(np.float64)  # [T_lora, N, d_in]
    mu_shrunk = rng.normal(0.0005, 0.003, size=(t_lora, n_assets)).astype(np.float64)  # [T_lora, N]
    mu_risk_only = np.zeros((t_lora, n_assets), dtype=np.float64)  # [T_lora, N]
    sigma_bar_lora = rng.uniform(0.012, 0.030, size=(t_lora, n_assets)).astype(np.float64)  # [T_lora, N]
    y_fun_lora = rng.normal(0.001, 0.025, size=(t_lora, n_assets)).astype(np.float64)  # [T_lora, N]
    valid_mask_lora = np.ones((t_lora, n_assets), dtype=bool)
    valid_mask_lora[:, -1] = False

    step_indices = [4, 9, 14, 19]
    b_std_steps = [rng.normal(0.0, 0.3, size=(n_assets, k_fac)).astype(np.float64) for _ in step_indices]
    psi_std_steps = [rng.uniform(0.4, 1.1, size=(n_assets,)).astype(np.float64) for _ in step_indices]
    r_steps = [2.2, 2.35, 2.5, 2.4]

    # 1. Both adapt_mu=False (risk_only) and adapt_mu=True (shrunk_mu) produce nonzero step-0 gradients
    # and enforce Frobenius trust-region projection ||delta_w||_F <= trust_rho + 1e-7 (including tiny trust_rho).
    for adapt_mu, mu_in, trust_rho in (
        (False, mu_risk_only, 0.25),
        (True, mu_shrunk, 0.25),
        (True, mu_shrunk, 1e-3),
    ):
        adapter, summary = fit_val2_detached_lora(
            h_repr_lora=h_repr_lora,
            mu_bar_lora=mu_in,
            sigma_bar_lora=sigma_bar_lora,
            y_fun_lora=y_fun_lora,
            b_std_steps=b_std_steps,
            psi_std_steps=psi_std_steps,
            r_fixed_steps=r_steps,
            step_indices=step_indices,
            valid_mask_lora=valid_mask_lora,
            rank=4,
            alpha_lora=4.0,
            trust_rho=trust_rho,
            lr=3e-2,
            epochs=6,
            adapt_mu=adapt_mu,
            seed=42,
        )
        expected_c_out = 2 if adapt_mu else 1
        assert adapter.delta_w.shape == (expected_c_out, d_in)
        assert math.isfinite(summary.grad_norm_step0) and summary.grad_norm_step0 > 0.0
        assert math.isfinite(summary.initial_loss) and math.isfinite(summary.final_loss)
        fro_val = float(adapter.delta_w.norm("fro").item())
        assert fro_val <= trust_rho + 1e-7, f"Frobenius norm {fro_val:.6e} exceeded trust_rho={trust_rho:.6e}"

    # 2. P0-2 pure decision-focused single-step LoRA gradient & detached-w zero-grad verification:
    #    Verify BOTH adapt_mu=False (risk_only, mu_t = 0) and adapt_mu=True (shrunk_mu) satisfy:
    #      (a) lora_b.grad is nonzero on a pure realized outer loss -torch.dot(w_t, y_t) (zero quad_t in loss!)
    #          with r_fixed = r_raw.detach() leaving r_raw.grad is None, AND
    #      (b) replacing w_t with w_det = w_t.detach() in both -torch.dot(w_det, y_t) and the full
    #          fit_val2_detached_lora-style detached-factor objective yields requires_grad=False / None grad.
    r_raw = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    r_fixed = r_raw.detach()
    assert r_fixed.requires_grad is False

    h_t = torch.tensor(h_repr_lora[0], dtype=torch.float64)
    sig_t = torch.tensor(sigma_bar_lora[0], dtype=torch.float64)
    y_t = torch.tensor(y_fun_lora[0], dtype=torch.float64)
    b_t = torch.tensor(b_std_steps[0], dtype=torch.float64)
    psi_t = torch.tensor(psi_std_steps[0], dtype=torch.float64)
    act_t = torch.tensor(valid_mask_lora[0], dtype=torch.bool)

    for adapt_mu_flag, mu_t in (
        (False, torch.zeros_like(sig_t)),
        (True, torch.tensor(mu_shrunk[0], dtype=torch.float64)),
    ):
        direct_adapter = DetachedRadiusLoRAAdapter(
            d_in=d_in,
            rank=4,
            alpha_lora=4.0,
            trust_rho=1e-4,
            adapt_mu=adapt_mu_flag,
            seed=7,
        )
        mu_eff_t, sig_eff_t = direct_adapter.adapt_tensors(h_t, mu_t, sig_t)
        f_t = sig_eff_t[:, None] * b_t
        d_t = (sig_eff_t * sig_eff_t) * psi_t
        w_t = solve_socp_differentiable(mu_eff_t, f_t, d_t, r_fixed, active_mask=act_t)

        # (a) Pure realized outer loss with ZERO quad_t term in loss.
        task_loss = -torch.dot(w_t, y_t)
        task_loss.backward()

        assert r_fixed.requires_grad is False
        assert r_raw.grad is None
        assert direct_adapter.lora_b.grad is not None
        assert float(direct_adapter.lora_b.grad.norm().item()) > 0.0

        # (b) Detaching w_t eliminates 100% of gradient paths (zero direct scale-collapse reward hacking).
        direct_adapter.zero_grad(set_to_none=True)
        mu_eff_2, sig_eff_2 = direct_adapter.adapt_tensors(h_t, mu_t, sig_t)
        f_2 = sig_eff_2[:, None] * b_t
        d_2 = (sig_eff_2 * sig_eff_2) * psi_t
        w_2 = solve_socp_differentiable(mu_eff_2, f_2, d_2, r_fixed, active_mask=act_t)
        w_det = w_2.detach()

        pure_loss_det = -torch.dot(w_det, y_t)
        assert pure_loss_det.requires_grad is False
        assert direct_adapter.lora_b.grad is None

        f_base_det = (sig_t.detach()[:, None] * b_t).detach()
        d_base_det = ((sig_t.detach() ** 2) * psi_t).detach()
        assert f_base_det.requires_grad is False and d_base_det.requires_grad is False
        quad_base_det = torch.sum(torch.matmul(f_base_det.T, w_det) ** 2) + torch.sum(
            d_base_det * (w_det * w_det)
        )
        loss_det = -torch.dot(w_det, y_t) + 0.25 * r_fixed * torch.sqrt(quad_base_det + 1e-8)
        assert loss_det.requires_grad is False
        assert direct_adapter.lora_b.grad is None

    # Force oversized weights and verify explicit trust-region clipping in-place.
    with torch.no_grad():
        direct_adapter.lora_b.fill_(5.0)
    assert float(direct_adapter.delta_w.norm("fro").item()) > direct_adapter.trust_rho
    direct_adapter.project_trust_region()
    assert float(direct_adapter.delta_w.norm("fro").item()) <= direct_adapter.trust_rho + 1e-7

    # Also verify fit_val2_detached_lora detaches tensor r_raw inputs without accumulating r_raw.grad.
    _, summary_single = fit_val2_detached_lora(
        h_repr_lora=h_repr_lora[:6],
        mu_bar_lora=mu_shrunk[:6],
        sigma_bar_lora=sigma_bar_lora[:6],
        y_fun_lora=y_fun_lora[:6],
        b_std_steps=[b_std_steps[0]],
        psi_std_steps=[psi_std_steps[0]],
        r_fixed_steps=[r_raw],
        step_indices=[2],
        valid_mask_lora=valid_mask_lora[:6],
        trust_rho=1e-3,
        lr=5e-2,
        epochs=4,
        adapt_mu=True,
        seed=11,
    )
    assert summary_single.grad_norm_step0 > 0.0
    assert r_raw.grad is None


def test_strict_causality_no_future_leakage_and_cli_smoke(tmp_path: Path) -> None:
    """Contract 5: i + h <= t causality, bit-identical future-mutation invariance, ablation grid, and <15s CLI smoke."""
    # 1. Causal calibration index guard: every i satisfies i + horizon_lag <= t.
    assert causal_calibration_indices(9, horizon_lag=10, window_size=250).size == 0
    for probe_t in (10, 45, 300):
        cal_idx = causal_calibration_indices(probe_t, horizon_lag=10, window_size=250)
        assert cal_idx.size > 0 and cal_idx.size <= 250
        assert all(int(i) + 10 <= probe_t for i in cal_idx)

    # 2. Zero future leakage: corrupting unmatured y_fun[t - h_lag + 1:] and future inputs > t yields 0.0 diff.
    rng = np.random.default_rng(20260405)
    t_len, n_assets, h_lag, target_t = 110, 16, 10, 75
    mu_clean = rng.normal(0.0005, 0.003, size=(t_len, n_assets)).astype(np.float64)
    sig_clean = rng.uniform(0.010, 0.025, size=(t_len, n_assets)).astype(np.float64)
    y_clean = rng.normal(0.0, 0.020, size=(t_len, n_assets)).astype(np.float64)
    msg_clean = np.abs(rng.normal(1.0, 0.4, size=(t_len,))).astype(np.float64)
    vm_clean = np.ones((t_len, n_assets), dtype=bool)
    vm_clean[:, -1] = False

    cfg_causal = Stage2Config(
        horizon=h_lag,
        cal_window=60,
        min_cov_samples=20,
        n_factors=4,
        solver_backend="native",
    )
    steps_ref, covs_ref = run_causal_calibration_ladder(
        mu_clean,
        sig_clean,
        y_clean,
        valid_mask=vm_clean,
        cal_level="Cal-5",
        cfg=cfg_causal,
        eval_start_idx=0,
        horizon_lag=h_lag,
        msg_vol=msg_clean,
    )
    sol_ref = solve_smooth_socp(
        mu_eff=mu_clean[target_t],
        factor_f=covs_ref[target_t].factor_loadings_f,
        diag_d=covs_ref[target_t].diag_d,
        radius=steps_ref[target_t].radius,
        active_mask=vm_clean[target_t],
        lambda_div=cfg_causal.lambda_div,
        tau_risk=cfg_causal.tau_risk,
        mode="socp",
        backend="native",
    )

    mu_corrupt = mu_clean.copy()
    sig_corrupt = sig_clean.copy()
    y_corrupt = y_clean.copy()
    msg_corrupt = msg_clean.copy()
    y_corrupt[target_t - h_lag + 1 :] = 999.0
    mu_corrupt[target_t + 1 :] = 999.0
    sig_corrupt[target_t + 1 :] = 999.0
    msg_corrupt[target_t + 1 :] = 999.0

    steps_mut, covs_mut = run_causal_calibration_ladder(
        mu_corrupt,
        sig_corrupt,
        y_corrupt,
        valid_mask=vm_clean,
        cal_level="Cal-5",
        cfg=cfg_causal,
        eval_start_idx=0,
        horizon_lag=h_lag,
        msg_vol=msg_corrupt,
    )
    sol_mut = solve_smooth_socp(
        mu_eff=mu_corrupt[target_t],
        factor_f=covs_mut[target_t].factor_loadings_f,
        diag_d=covs_mut[target_t].diag_d,
        radius=steps_mut[target_t].radius,
        active_mask=vm_clean[target_t],
        lambda_div=cfg_causal.lambda_div,
        tau_risk=cfg_causal.tau_risk,
        mode="socp",
        backend="native",
    )

    assert float(np.max(np.abs(covs_mut[target_t].factor_loadings_f - covs_ref[target_t].factor_loadings_f))) == 0.0
    assert float(np.max(np.abs(covs_mut[target_t].diag_d - covs_ref[target_t].diag_d))) == 0.0
    assert abs(steps_mut[target_t].radius - steps_ref[target_t].radius) == 0.0
    assert abs(steps_mut[target_t].exo_shock_z - steps_ref[target_t].exo_shock_z) == 0.0
    assert float(np.max(np.abs(sol_mut.weights_risky - sol_ref.weights_risky))) == 0.0

    # 3. Full ablation backtest across h_reb in {5, 10}, mean_mode in {'risk_only', 'shrunk_mu'},
    #    0/5/10 bps, Port-0..Port-5 + all 4 classical baselines, plus CLI smoke in < 15s total runtime.
    t_wall_start = time.perf_counter()
    val2_out, test_out, val2_y, test_y, val2_msg, test_msg = _make_compact_stage1_split_pair()
    expected_strategies = set(PORTFOLIO_LEVELS) | set(CLASSICAL_BASELINES)

    for h_reb in (5, 10):
        for mean_mode in ("risk_only", "shrunk_mu"):
            cfg_ablation = Stage2Config(
                rebalance_every=h_reb,
                mean_mode=mean_mode,
                cost_bps_grid=(0.0, 5.0, 10.0),
                n_factors=4,
                min_cov_samples=15,
                cal_window=60,
                w_max=0.35,
                enable_port5_lora=True,
                lora_epochs=2,
                bootstrap_reps=40,
                solver_max_iter=60,
                solver_backend="native",
            )
            report = run_stage2_ablation_backtest(
                val2_out,
                test_out,
                val2_targets=val2_y,
                test_targets=test_y,
                cfg=cfg_ablation,
                val2_msg_vol=val2_msg,
                test_msg_vol=test_msg,
                cal_levels=CALIBRATION_LEVELS,
                port_levels=PORTFOLIO_LEVELS,
                include_baselines=True,
            )
            assert set(report["calibration_ladder"].keys()) == set(CALIBRATION_LEVELS)
            assert report["lora_summary"] is not None
            assert float(report["lora_summary"]["grad_norm_step0"]) > 0.0
            assert float(report["lora_summary"]["delta_w_fro_norm"]) <= cfg_ablation.lora_trust_rho + 1e-7

            ports = report["portfolios"]
            assert len(ports) == len(expected_strategies) * 3
            seen_pairs = {(str(p["strategy_name"]), float(p["cost_bps"])) for p in ports}
            for strat in expected_strategies:
                for bps in (0.0, 5.0, 10.0):
                    assert (strat, bps) in seen_pairs
            for p in ports:
                assert int(p["rebalance_every"]) == h_reb
                assert str(p["mean_mode"]) == mean_mode
                assert math.isfinite(float(p["net_sharpe"]))
                assert math.isfinite(float(p["cvar_5pct"])) and float(p["cvar_5pct"]) >= float(p["var_5pct"]) - 1e-12

    rc = run_stage2_socp.main(
        [
            "--synthetic-smoke",
            "--enable-port5-lora",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "s2_smoke",
        ]
    )
    elapsed_s = time.perf_counter() - t_wall_start
    assert rc == 0
    assert elapsed_s < 15.0, f"Backtest + CLI smoke took {elapsed_s:.2f}s >= 15.0s budget"

    summary_path = tmp_path / "s2_smoke" / "summary.json"
    report_path = tmp_path / "s2_smoke" / "stage2_report.json"
    assert summary_path.is_file() and report_path.is_file()

    summary_json = json.loads(summary_path.read_text(encoding="utf-8"))
    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    assert summary_json["status"] == "ok"
    assert summary_json["nan_detected"] is False
    assert report_json["run_id"] == "s2_smoke"
    assert set(report_json["calibration_ladder"].keys()) == set(CALIBRATION_LEVELS)
    assert report_json["lora_summary"] is not None
    cli_strategies = {str(p["strategy_name"]) for p in report_json["portfolios"]}
    assert cli_strategies == expected_strategies


def _compute_max_drawdown(net_returns: np.ndarray) -> float:
    """Reference multi-day cumulative wealth peak-to-trough maximum drawdown."""
    r = np.asarray(net_returns, dtype=np.float64)
    if r.size == 0:
        return 0.0
    one_plus = np.maximum(1.0 + r, 1e-8)
    wealth = np.cumprod(one_plus)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    drawdowns = np.clip(1.0 - wealth / np.maximum(running_peak, 1e-12), 0.0, 1.0)
    return float(np.max(drawdowns))


def test_p0_1_quantile_spread_prevents_neural_dispersion_erasure(tmp_path: Path) -> None:
    """P0-1 Contract: q_hat quantile spread drives Port-1..Port-4 risk geometry even when q_0.50=0 and sigma_panel fixed."""
    rng = np.random.default_rng(20260406)
    n_assets, t_val2, t_test, horizon = 8, 44, 15, 5
    t_total = t_val2 + t_test
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)
    med_idx = quantiles.index(0.50)
    assert z_grid[med_idx] == 0.0

    # Shared realized return targets and fixed anchor_gjr_sigma (sigma_panel) across scenarios A and B.
    t_raw = t_total + horizon + 2
    factors = rng.normal(0.0, 0.011, size=(t_raw, 2))
    loadings = rng.normal(0.0, 0.40, size=(n_assets, 2))
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.35
    r_daily = factors @ loadings.T + rng.normal(0.0, 0.012, size=(t_raw, n_assets))

    targets_all = np.zeros((t_total, n_assets, horizon), dtype=np.float64)
    targets_all[:, :, 0] = r_daily[:t_total]
    for h_idx in range(1, horizon):
        targets_all[:, :, h_idx] = targets_all[:, :, h_idx - 1] + r_daily[h_idx : t_total + h_idx]

    h_sqrt = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))[None, None, :]
    anchor_1d = np.linspace(0.013, 0.019, n_assets, dtype=np.float64)[None, :] * np.ones((t_total, 1))
    sigma_panel_all = np.ascontiguousarray(anchor_1d[:, :, None] * h_sqrt, dtype=np.float64)
    valid_mask_all = np.ones((t_total, n_assets), dtype=bool)

    # Scenario A vs B: identical zero median (q_0.50 == 0.0) and identical sigma_panel/sigma_h,
    # but conditional quantile spread shifts cleanly on Test:
    # - In A: assets 0..3 have tight spread (0.005) and assets 4..7 have wide spread (0.050).
    # - In B: swap tight/wide groups so assets 0..3 have wide spread (0.050) and assets 4..7 have tight spread (0.005).
    spread_a_1d = np.full((t_total, n_assets), 0.016, dtype=np.float64)
    spread_b_1d = np.full((t_total, n_assets), 0.016, dtype=np.float64)
    spread_a_1d[:t_val2, :4] = 0.012
    spread_a_1d[:t_val2, 4:] = 0.022
    spread_b_1d[:t_val2, :4] = 0.022
    spread_b_1d[:t_val2, 4:] = 0.012

    spread_a_1d[t_val2:, :4] = 0.0045
    spread_a_1d[t_val2:, 4:] = 0.0520
    spread_b_1d[t_val2:, :4] = 0.0520
    spread_b_1d[t_val2:, 4:] = 0.0045

    q_hat_a = np.ascontiguousarray(
        (spread_a_1d[:, :, None] * h_sqrt)[:, :, :, None] * z_grid[None, None, None, :],
        dtype=np.float64,
    )
    q_hat_b = np.ascontiguousarray(
        (spread_b_1d[:, :, None] * h_sqrt)[:, :, :, None] * z_grid[None, None, None, :],
        dtype=np.float64,
    )
    q_hat_a[:, :, :, med_idx] = 0.0
    q_hat_b[:, :, :, med_idx] = 0.0
    assert float(np.max(np.abs(q_hat_a[:, :, :, med_idx]))) == 0.0
    assert float(np.max(np.abs(q_hat_b[:, :, :, med_idx]))) == 0.0

    val2_out_a = Stage1Output(
        q_hat=torch.from_numpy(q_hat_a[:t_val2]),
        sigma_h=torch.from_numpy(sigma_panel_all[:t_val2]),
        valid_mask=torch.from_numpy(valid_mask_all[:t_val2]),
    )
    test_out_a = Stage1Output(
        q_hat=torch.from_numpy(q_hat_a[t_val2:]),
        sigma_h=torch.from_numpy(sigma_panel_all[t_val2:]),
        valid_mask=torch.from_numpy(valid_mask_all[t_val2:]),
    )
    val2_out_b = Stage1Output(
        q_hat=torch.from_numpy(q_hat_b[:t_val2]),
        sigma_h=torch.from_numpy(sigma_panel_all[:t_val2]),
        valid_mask=torch.from_numpy(valid_mask_all[:t_val2]),
    )
    test_out_b = Stage1Output(
        q_hat=torch.from_numpy(q_hat_b[t_val2:]),
        sigma_h=torch.from_numpy(sigma_panel_all[t_val2:]),
        valid_mask=torch.from_numpy(valid_mask_all[t_val2:]),
    )

    cfg = Stage2Config(
        horizon=horizon,
        rebalance_every=5,
        mean_mode="risk_only",
        risk_scale_source="quantile_spread",
        cal_window=35,
        min_cov_samples=12,
        n_factors=2,
        w_max=0.35,
        cost_bps_grid=(0.0,),
        bootstrap_reps=25,
        solver_max_iter=120,
        solver_backend="native",
    )
    res_a = run_stage2_ablation_backtest(
        val2_out_a,
        test_out_a,
        val2_targets=targets_all[:t_val2],
        test_targets=targets_all[t_val2:],
        cfg=cfg,
        val2_sigma_panel=sigma_panel_all[:t_val2],
        test_sigma_panel=sigma_panel_all[t_val2:],
        return_daily_paths=True,
    )
    res_b = run_stage2_ablation_backtest(
        val2_out_b,
        test_out_b,
        val2_targets=targets_all[:t_val2],
        test_targets=targets_all[t_val2:],
        cfg=cfg,
        val2_sigma_panel=sigma_panel_all[:t_val2],
        test_sigma_panel=sigma_panel_all[t_val2:],
        return_daily_paths=True,
    )

    for port_name in ("Port-1", "Port-2", "Port-3", "Port-4"):
        steps_a: list[PortfolioStepOutput] = res_a["daily_paths"][(port_name, 0.0)]["step_outputs"]
        steps_b: list[PortfolioStepOutput] = res_b["daily_paths"][(port_name, 0.0)]["step_outputs"]
        assert len(steps_a) == len(steps_b) and len(steps_a) >= 2
        w_simp_diff = max(
            float(np.max(np.abs(sa.weights_simplex - sb.weights_simplex)))
            for sa, sb in zip(steps_a, steps_b, strict=True)
        )
        w_risky_diff = max(
            float(np.max(np.abs(sa.weights_risky - sb.weights_risky)))
            for sa, sb in zip(steps_a, steps_b, strict=True)
        )
        assert w_simp_diff > 1e-2, f"{port_name} simplex weights erased neural dispersion (diff={w_simp_diff:.3e})"
        assert w_risky_diff > 1e-2, f"{port_name} risky weights erased neural dispersion (diff={w_risky_diff:.3e})"

    gjr_steps_a: list[PortfolioStepOutput] = res_a["daily_paths"][("gjr_garch_risk_parity", 0.0)]["step_outputs"]
    gjr_steps_b: list[PortfolioStepOutput] = res_b["daily_paths"][("gjr_garch_risk_parity", 0.0)]["step_outputs"]
    gjr_diff = max(
        float(np.max(np.abs(sa.weights_risky - sb.weights_risky)))
        for sa, sb in zip(gjr_steps_a, gjr_steps_b, strict=True)
    )
    assert gjr_diff < 1e-12, f"gjr_garch_risk_parity should depend strictly on sigma_panel, got diff={gjr_diff:.3e}"

    # Verify _load_fold_inputs on v1_champions-style .pt bundles that OMIT 'sigma_h' (storing only preds, targets, sigma_panel).
    fold_a_dir = tmp_path / "fold_v1_a"
    fold_b_dir = tmp_path / "fold_v1_b"
    fold_a_dir.mkdir(parents=True, exist_ok=True)
    fold_b_dir.mkdir(parents=True, exist_ok=True)

    for folder, q_all in ((fold_a_dir, q_hat_a), (fold_b_dir, q_hat_b)):
        torch.save(
            {
                "preds": torch.from_numpy(q_all[:t_val2]),
                "targets": torch.from_numpy(targets_all[:t_val2]),
                "sigma_panel": torch.from_numpy(anchor_1d[:t_val2]),
            },
            folder / "val2_predictions.pt",
        )
        torch.save(
            {
                "preds": torch.from_numpy(q_all[t_val2:]),
                "targets": torch.from_numpy(targets_all[t_val2:]),
                "sigma_panel": torch.from_numpy(anchor_1d[t_val2:]),
            },
            folder / "test_predictions.pt",
        )

    loaded_a = run_stage2_socp._load_fold_inputs(fold_a_dir, cfg)
    loaded_b = run_stage2_socp._load_fold_inputs(fold_b_dir, cfg)
    assert float(np.max(np.abs(loaded_a["test_sigma_panel"] - loaded_b["test_sigma_panel"]))) == 0.0
    derived_v2_diff = float(torch.max(torch.abs(loaded_a["val2_out"].sigma_h - loaded_b["val2_out"].sigma_h)).item())
    derived_te_diff = float(torch.max(torch.abs(loaded_a["test_out"].sigma_h - loaded_b["test_out"].sigma_h)).item())
    assert derived_v2_diff > 5e-3
    assert derived_te_diff > 2e-2


def test_p1_3_multifold_oos_stitching_and_terminal_carryover(tmp_path: Path) -> None:
    """P1-3 Contract: 2-fold OOS daily stitching, terminal weight carryover, cross-boundary MaxDD, and LW p-values."""
    rng = np.random.default_rng(20260407)
    n_assets, t_val2, t_test_1, t_test_2, horizon = 8, 36, 20, 20, 5
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)

    def _build_fold_bundle(
        test_regime_profile: np.ndarray,
        *,
        asset_tilt: np.ndarray,
        seed_offset: int,
    ) -> dict[str, Any]:
        local_rng = np.random.default_rng(20260500 + seed_offset)
        t_test = int(test_regime_profile.shape[0])
        t_tot = t_val2 + t_test
        t_raw = t_tot + horizon + 2

        asset_vol = np.linspace(0.010, 0.022, n_assets, dtype=np.float64)
        r_daily = local_rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * asset_vol[None, :]
        r_daily[:t_val2] += asset_tilt[None, :] * 0.25
        # Impose deterministic cross-boundary rise -> drop (fold1) -> continued drop -> recovery (fold2).
        r_daily[t_val2 : t_val2 + t_test] = (
            test_regime_profile[:, None]
            + asset_tilt[None, :]
            + local_rng.normal(0.0, 0.0020, size=(t_test, n_assets))
        )

        targets = np.zeros((t_tot, n_assets, horizon), dtype=np.float64)
        targets[:, :, 0] = r_daily[:t_tot]
        for h_idx in range(1, horizon):
            targets[:, :, h_idx] = targets[:, :, h_idx - 1] + r_daily[h_idx : t_tot + h_idx]

        sigma_h = asset_vol[None, :, None] * np.sqrt(h_steps)[None, None, :] * np.ones((t_tot, 1, 1))
        mu_pred = (asset_tilt[None, :, None] * h_steps[None, None, :]) * np.ones((t_tot, 1, 1))
        q_hat = np.ascontiguousarray(
            mu_pred[:, :, :, None] + sigma_h[:, :, :, None] * z_grid[None, None, None, :],
            dtype=np.float64,
        )
        vm = np.ones((t_tot, n_assets), dtype=bool)
        return {
            "val2_out": Stage1Output(
                q_hat=torch.from_numpy(q_hat[:t_val2]),
                sigma_h=torch.from_numpy(sigma_h[:t_val2]),
                valid_mask=torch.from_numpy(vm[:t_val2]),
            ),
            "test_out": Stage1Output(
                q_hat=torch.from_numpy(q_hat[t_val2:]),
                sigma_h=torch.from_numpy(sigma_h[t_val2:]),
                valid_mask=torch.from_numpy(vm[t_val2:]),
            ),
            "val2_targets": targets[:t_val2],
            "test_targets": targets[t_val2:],
            "val2_q": q_hat[:t_val2],
            "test_q": q_hat[t_val2:],
            "val2_sigma_panel": sigma_h[:t_val2, :, 0],
            "test_sigma_panel": sigma_h[t_val2:, :, 0],
        }

    # Fold 1 rises for 10 days (+1.6%/day) then drops for 10 days (-1.3%/day).
    # Fold 2 continues dropping for 10 days (-1.3%/day) before recovering for 10 days (+1.5%/day).
    prof_fold1 = np.concatenate([np.full(10, 0.016), np.full(10, -0.013)]).astype(np.float64)
    prof_fold2 = np.concatenate([np.full(10, -0.013), np.full(10, 0.015)]).astype(np.float64)
    tilt_fold1 = np.linspace(0.0020, -0.0015, n_assets, dtype=np.float64)
    tilt_fold2 = np.linspace(0.0018, -0.0012, n_assets, dtype=np.float64) + rng.normal(0.0, 0.0002, size=n_assets)

    f1 = _build_fold_bundle(prof_fold1, asset_tilt=tilt_fold1, seed_offset=1)
    f2 = _build_fold_bundle(prof_fold2, asset_tilt=tilt_fold2, seed_offset=2)

    cfg = Stage2Config(
        horizon=horizon,
        rebalance_every=5,
        mean_mode="shrunk_mu",
        risk_scale_source="quantile_spread",
        cal_window=30,
        min_cov_samples=10,
        n_factors=3,
        lambda_div=0.05,
        w_max=0.35,
        tau_risk=0.35,
        cost_bps_grid=(0.0, 10.0),
        bootstrap_reps=120,
        bootstrap_block_len=5,
        solver_max_iter=80,
        solver_backend="native",
        seed=42,
    )

    res1 = run_stage2_ablation_backtest(
        f1["val2_out"],
        f1["test_out"],
        val2_targets=f1["val2_targets"],
        test_targets=f1["test_targets"],
        cfg=cfg,
        val2_sigma_panel=f1["val2_sigma_panel"],
        test_sigma_panel=f1["test_sigma_panel"],
        return_daily_paths=True,
    )
    res2_carry = run_stage2_ablation_backtest(
        f2["val2_out"],
        f2["test_out"],
        val2_targets=f2["val2_targets"],
        test_targets=f2["test_targets"],
        cfg=cfg,
        val2_sigma_panel=f2["val2_sigma_panel"],
        test_sigma_panel=f2["test_sigma_panel"],
        initial_state=res1["terminal_state"],
        return_daily_paths=True,
    )
    res2_reset = run_stage2_ablation_backtest(
        f2["val2_out"],
        f2["test_out"],
        val2_targets=f2["val2_targets"],
        test_targets=f2["test_targets"],
        cfg=cfg,
        val2_sigma_panel=f2["val2_sigma_panel"],
        test_sigma_panel=f2["test_sigma_panel"],
        initial_state=None,
        return_daily_paths=True,
    )

    agg_cal, stitched_ports, agg_lora = stitch_multifold_backtest_summaries([res1, res2_carry], cfg=cfg)
    assert agg_lora is None
    assert set(agg_cal.keys()) == set(CALIBRATION_LEVELS)

    def _port_lookup(records: list[dict[str, Any]], name: str, bps: float) -> dict[str, Any]:
        for rec in records:
            if str(rec["strategy_name"]) == name and abs(float(rec["cost_bps"]) - bps) < 1e-9:
                return rec
        raise KeyError((name, bps))

    # 1. Stitched n_days == fold1_days + fold2_days (40).
    for rec in stitched_ports:
        assert int(rec["n_days"]) == t_test_1 + t_test_2 == 40

    # 2. Terminal weight carryover avoids synthetic 100% cash re-entry cost on Fold 2 day 0.
    f2_ew_carry = _port_lookup(res2_carry["portfolios"], "equal_weight_1_n", 10.0)
    f2_ew_reset = _port_lookup(res2_reset["portfolios"], "equal_weight_1_n", 10.0)
    ew_step0_carry = res2_carry["daily_paths"][("equal_weight_1_n", 10.0)]["step_outputs"][0].one_way_turnover
    ew_step0_reset = res2_reset["daily_paths"][("equal_weight_1_n", 10.0)]["step_outputs"][0].one_way_turnover
    assert ew_step0_carry < 0.05 and abs(ew_step0_reset - 1.0) < 1e-9
    assert float(f2_ew_carry["avg_one_way_turnover"]) < float(f2_ew_reset["avg_one_way_turnover"]) - 0.20
    assert float(f2_ew_carry["net_annual_return"]) > float(f2_ew_reset["net_annual_return"])

    for base_strat in ("equal_weight_1_n", "ledoit_wolf_min_var", "gjr_garch_risk_parity"):
        f2_b_carry = _port_lookup(res2_carry["portfolios"], base_strat, 10.0)
        f2_b_reset = _port_lookup(res2_reset["portfolios"], base_strat, 10.0)
        b_step0_carry = res2_carry["daily_paths"][(base_strat, 10.0)]["step_outputs"][0].one_way_turnover
        b_step0_reset = res2_reset["daily_paths"][(base_strat, 10.0)]["step_outputs"][0].one_way_turnover
        assert b_step0_carry < b_step0_reset - 0.50 and abs(b_step0_reset - 1.0) < 1e-9
        assert float(f2_b_carry["avg_one_way_turnover"]) < float(f2_b_reset["avg_one_way_turnover"])
        assert float(f2_b_carry["net_annual_return"]) > float(f2_b_reset["net_annual_return"])

    for strat_check in ("Port-3", "Port-4"):
        f2_carry_10 = _port_lookup(res2_carry["portfolios"], strat_check, 10.0)
        f2_reset_10 = _port_lookup(res2_reset["portfolios"], strat_check, 10.0)
        step0_to_carry = res2_carry["daily_paths"][(strat_check, 10.0)]["step_outputs"][0].one_way_turnover
        step0_to_reset = res2_reset["daily_paths"][(strat_check, 10.0)]["step_outputs"][0].one_way_turnover
        assert step0_to_carry < step0_to_reset - 0.25 and abs(step0_to_reset - 1.0) < 1e-9
        assert float(f2_carry_10["avg_one_way_turnover"]) < float(f2_reset_10["avg_one_way_turnover"])

    # 3. Cross-boundary MaxDD strictly exceeds max(fold1_mdd, fold2_mdd) + 1e-3 and matches concatenated stream.
    for strat_mdd in ("equal_weight_1_n", "Port-4"):
        f1_rec = _port_lookup(res1["portfolios"], strat_mdd, 10.0)
        f2_rec = _port_lookup(res2_carry["portfolios"], strat_mdd, 10.0)
        st_rec = _port_lookup(stitched_ports, strat_mdd, 10.0)

        r1 = np.asarray(res1["daily_paths"][(strat_mdd, 10.0)]["net_returns"], dtype=np.float64)
        r2 = np.asarray(res2_carry["daily_paths"][(strat_mdd, 10.0)]["net_returns"], dtype=np.float64)
        r_cat = np.concatenate([r1, r2], axis=0)
        assert r_cat.shape == (t_test_1 + t_test_2,)

        stitched_mdd = float(st_rec["max_drawdown"])
        fold_max_mdd = max(float(f1_rec["max_drawdown"]), float(f2_rec["max_drawdown"]))
        assert stitched_mdd > fold_max_mdd + 1e-3
        assert abs(stitched_mdd - _compute_max_drawdown(r_cat)) < 1e-12

    # 4. Stitched Ledoit-Wolf p-values match single bootstrap on concatenated [r_fold1, r_fold2] excess streams.
    f1_p4 = _port_lookup(res1["portfolios"], "Port-4", 10.0)
    f2_p4 = _port_lookup(res2_carry["portfolios"], "Port-4", 10.0)
    st_p4 = _port_lookup(stitched_ports, "Port-4", 10.0)

    r_p4_cat = np.concatenate(
        [
            res1["daily_paths"][("Port-4", 10.0)]["net_returns"],
            res2_carry["daily_paths"][("Port-4", 10.0)]["net_returns"],
        ],
        axis=0,
    )
    ew_ex_cat = np.concatenate(
        [
            res1["daily_paths"][("Port-4", 10.0)]["ew_excess_ret"],
            res2_carry["daily_paths"][("Port-4", 10.0)]["ew_excess_ret"],
        ],
        axis=0,
    )
    lw_ex_cat = np.concatenate(
        [
            res1["daily_paths"][("Port-4", 10.0)]["lw_minvar_excess_ret"],
            res2_carry["daily_paths"][("Port-4", 10.0)]["lw_minvar_excess_ret"],
        ],
        axis=0,
    )
    _, direct_pval_ew = ledoit_wolf_sharpe_bootstrap_pvalue(
        r_p4_cat,
        ew_ex_cat,
        block_len=cfg.bootstrap_block_len,
        n_boot=cfg.bootstrap_reps,
        seed=cfg.seed,
    )
    _, direct_pval_lw = ledoit_wolf_sharpe_bootstrap_pvalue(
        r_p4_cat,
        lw_ex_cat,
        block_len=cfg.bootstrap_block_len,
        n_boot=cfg.bootstrap_reps,
        seed=cfg.seed + 17,
    )
    assert abs(float(st_p4["lw_pval_vs_ew"]) - direct_pval_ew) < 1e-12
    assert abs(float(st_p4["lw_pval_vs_lw_minvar"]) - direct_pval_lw) < 1e-12

    mean_fold_pval_ew = 0.5 * (float(f1_p4["lw_pval_vs_ew"]) + float(f2_p4["lw_pval_vs_ew"]))
    mean_fold_pval_lw = 0.5 * (float(f1_p4["lw_pval_vs_lw_minvar"]) + float(f2_p4["lw_pval_vs_lw_minvar"]))
    assert abs(float(st_p4["lw_pval_vs_ew"]) - mean_fold_pval_ew) > 1e-6
    assert abs(float(st_p4["lw_pval_vs_lw_minvar"]) - mean_fold_pval_lw) > 1e-6

    # 5. End-to-end CLI multi-fold run (--fold-dirs fold1 fold2) writes clean stage2_report.json without internal keys.
    fold1_dir = tmp_path / "cli_fold1"
    fold2_dir = tmp_path / "cli_fold2"
    out_dir = tmp_path / "cli_out"
    fold1_dir.mkdir(parents=True, exist_ok=True)
    fold2_dir.mkdir(parents=True, exist_ok=True)

    for folder, fb in ((fold1_dir, f1), (fold2_dir, f2)):
        torch.save(
            {
                "preds": torch.from_numpy(fb["val2_q"]),
                "targets": torch.from_numpy(fb["val2_targets"]),
                "sigma_panel": torch.from_numpy(fb["val2_sigma_panel"]),
            },
            folder / "val2_predictions.pt",
        )
        torch.save(
            {
                "preds": torch.from_numpy(fb["test_q"]),
                "targets": torch.from_numpy(fb["test_targets"]),
                "sigma_panel": torch.from_numpy(fb["test_sigma_panel"]),
            },
            folder / "test_predictions.pt",
        )

    cfg_path = tmp_path / "multifold_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                f"horizon: {horizon}",
                "rebalance_every: 5",
                "mean_mode: shrunk_mu",
                "risk_scale_source: quantile_spread",
                "cal_window: 30",
                "min_cov_samples: 10",
                "n_factors: 3",
                "lambda_div: 0.05",
                "w_max: 0.35",
                "tau_risk: 0.35",
                "cost_bps_grid: [0.0, 10.0]",
                "bootstrap_reps: 120",
                "bootstrap_block_len: 5",
                "solver_max_iter: 80",
                "solver_backend: native",
                "seed: 42",
                "",
            ]
        ),
        encoding="utf-8",
    )

    rc = run_stage2_socp.main(
        [
            "--config",
            str(cfg_path),
            "--fold-dirs",
            str(fold1_dir),
            str(fold2_dir),
            "--runs-dir",
            str(out_dir),
            "--run-id",
            "s2_multifold",
        ]
    )
    assert rc == 0

    report_file = out_dir / "s2_multifold" / "stage2_report.json"
    assert report_file.is_file()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert int(report["n_folds"]) == 2
    assert len(report["folds"]) == 2
    forbidden_fold_keys = {"daily_paths", "terminal_state", "calibration_accum", "_stitch_payload"}
    assert forbidden_fold_keys.isdisjoint(report.keys())
    for fold_payload in report["folds"].values():
        assert forbidden_fold_keys.isdisjoint(fold_payload.keys())
    for rec in report["portfolios"]:
        assert int(rec["n_days"]) == t_test_1 + t_test_2 == 40


def test_capped_simplex_socp_uniqueness_and_kkt_gradcheck() -> None:
    """Contract 8: Capped-simplex projection, 5-start global uniqueness, and KKT gradcheck with active w_max cap."""
    rng = np.random.default_rng(20260408)

    # 1. project_capped_simplex: feasibility, N_eff >= 20 at w_max=0.05 on N=300, uncapped parity, and safety clamp.
    v_300 = rng.normal(0.0, 1.5, size=(300,)).astype(np.float64)
    w_300 = project_capped_simplex(v_300, 0.05)
    assert w_300.shape == (300,)
    assert bool(np.all(w_300 >= 0.0)) and bool(np.all(w_300 <= 0.05 + 1e-15))
    assert abs(float(np.sum(w_300)) - 1.0) < 1e-12
    n_eff_300 = 1.0 / float(np.sum(w_300 * w_300))
    assert n_eff_300 >= 20.0 - 1e-9
    assert int(np.sum(w_300 >= 0.05 - 1e-12)) >= 1

    w_uncapped_ref = project_simplex(v_300)
    assert float(np.max(np.abs(project_capped_simplex(v_300, 1.0) - w_uncapped_ref))) < 1e-14
    assert float(np.max(np.abs(project_capped_simplex(v_300, 1.5) - w_uncapped_ref))) < 1e-14

    v_10 = rng.normal(0.0, 1.0, size=(10,)).astype(np.float64)
    w_clamp_proj = project_capped_simplex(v_10, 0.05)
    assert float(np.max(np.abs(w_clamp_proj - 0.10))) < 1e-14
    assert abs(float(np.sum(w_clamp_proj)) - 1.0) < 1e-12

    sol_clamp = solve_smooth_socp(
        mu_eff=v_10 * 0.02,
        factor_f=rng.normal(0.0, 0.03, size=(10, 3)).astype(np.float64),
        diag_d=rng.uniform(1e-3, 5e-3, size=(10,)).astype(np.float64),
        radius=2.0,
        w_max=0.05,
        mode="socp",
        backend="native",
    )
    assert float(np.max(np.abs(sol_clamp.weights_simplex - 0.10))) < 1e-14
    assert abs(float(np.sum(sol_clamp.weights_simplex)) - 1.0) < 1e-12

    # 2. 5-start global uniqueness (< 1e-6) under active upper-bound saturation (w_max=0.20 on N=12, K=3).
    n_cap, k_cap = 12, 3
    w_max_cap = 0.20
    mu_cap = np.array(
        [0.055, 0.048, 0.042, 0.012, 0.010, 0.009, 0.008, 0.006, -0.015, -0.020, -0.025, -0.030],
        dtype=np.float64,
    )
    factor_f_cap = rng.normal(0.0, 0.035, size=(n_cap, k_cap)).astype(np.float64)
    diag_d_cap = np.linspace(0.008, 0.020, n_cap, dtype=np.float64)
    w_prev_cap = project_capped_simplex(rng.uniform(0.0, 0.3, size=(n_cap,)), w_max_cap)

    capped_solutions: list[np.ndarray] = []
    for _ in range(5):
        init_w = project_capped_simplex(rng.normal(0.0, 1.0, size=(n_cap,)), w_max_cap)
        res_cap = solve_smooth_socp(
            mu_eff=mu_cap,
            factor_f=factor_f_cap,
            diag_d=diag_d_cap,
            radius=1.8,
            w_prev=w_prev_cap,
            eps_w=1e-8,
            eps_tc=1e-3,
            lambda_tc=2e-3,
            lambda_div=0.12,
            mode="socp",
            backend="native",
            tol=1e-13,
            max_iter=500,
            init_w=init_w,
            w_max=w_max_cap,
        )
        w_sol = res_cap.weights_simplex
        assert w_sol.shape == (n_cap,)
        assert bool(np.all((w_sol >= 0.0) & (w_sol <= w_max_cap + 1e-9)))
        assert abs(float(np.sum(w_sol)) - 1.0) < 1e-9
        n_eff_sol = 1.0 / float(np.sum(w_sol * w_sol))
        assert n_eff_sol >= 5.0 - 1e-6
        assert int(np.sum(w_sol >= w_max_cap - 1e-7)) >= 2
        assert int(np.sum(w_sol >= w_max_cap - 1e-6)) >= 1
        assert int(np.sum((w_sol > 1e-4) & (w_sol < w_max_cap - 1e-4))) >= 2
        capped_solutions.append(w_sol)

    for i in range(len(capped_solutions)):
        for j in range(i + 1, len(capped_solutions)):
            pair_diff = float(np.max(np.abs(capped_solutions[i] - capped_solutions[j])))
            assert pair_diff < 1e-6, f"Starts ({i}, {j}) differed by {pair_diff:.3e} >= 1e-6"

    # 3. Central finite-difference KKT gradcheck (< 1e-5) when >= 1 asset is actively pinned at w_max=0.20.
    active_mask_kkt = np.ones(n_cap, dtype=bool)
    active_mask_kkt[-1] = False  # 11 active assets -> eff_w_max = max(0.20, 1/11) = 0.20.
    wp_kkt_np = np.zeros(n_cap, dtype=np.float64)
    wp_kkt_np[active_mask_kkt] = project_capped_simplex(
        rng.uniform(0.05, 0.25, size=(int(np.sum(active_mask_kkt)),)),
        w_max_cap,
    )
    probe_np = rng.normal(0.0, 1.0, size=(n_cap,)).astype(np.float64)
    probe_np[:6] += np.array([1.2, -0.9, 0.7, 1.1, -0.8, 0.6], dtype=np.float64)

    mu_t = torch.tensor(mu_cap, dtype=torch.float64, requires_grad=True)
    f_t = torch.tensor(factor_f_cap, dtype=torch.float64, requires_grad=True)
    d_t = torch.tensor(diag_d_cap, dtype=torch.float64, requires_grad=True)
    r_t = torch.tensor(1.8, dtype=torch.float64, requires_grad=False)
    mask_t = torch.tensor(active_mask_kkt, dtype=torch.bool)
    wp_t = torch.tensor(wp_kkt_np, dtype=torch.float64)
    probe_t = torch.tensor(probe_np, dtype=torch.float64)

    w_star = solve_socp_differentiable(
        mu_t,
        f_t,
        d_t,
        r_t,
        active_mask=mask_t,
        w_prev=wp_t,
        eps_w=1e-8,
        eps_tc=1e-3,
        lambda_tc=2e-3,
        lambda_div=0.12,
        tol=1e-14,
        max_iter=500,
        w_max=w_max_cap,
    )
    n_pinned_upper = int(torch.sum(w_star >= w_max_cap - 1e-6).item())
    n_free_interior = int(torch.sum((w_star > 1e-4) & (w_star < w_max_cap - 1e-4)).item())
    assert n_pinned_upper >= 1
    assert n_free_interior >= 2

    scalar_loss = torch.dot(w_star, probe_t)
    scalar_loss.backward()
    assert mu_t.grad is not None and f_t.grad is not None and d_t.grad is not None

    pinned_mask_np = w_star.detach().numpy() >= w_max_cap - 1e-6
    assert float(np.max(np.abs(f_t.grad.detach().numpy()[pinned_mask_np]))) > 1e-6
    assert float(np.max(np.abs(d_t.grad.detach().numpy()[pinned_mask_np]))) > 1e-6

    def eval_capped_probe(mu_arg: np.ndarray, f_arg: np.ndarray, d_arg: np.ndarray) -> float:
        with torch.no_grad():
            w_val = solve_socp_differentiable(
                torch.tensor(mu_arg, dtype=torch.float64),
                torch.tensor(f_arg, dtype=torch.float64),
                torch.tensor(d_arg, dtype=torch.float64),
                r_t,
                active_mask=mask_t,
                w_prev=wp_t,
                eps_w=1e-8,
                eps_tc=1e-3,
                lambda_tc=2e-3,
                lambda_div=0.12,
                tol=1e-14,
                max_iter=500,
                w_max=w_max_cap,
            )
        return float(torch.dot(w_val, probe_t).item())

    fd_eps = 1e-7
    fd_mu = np.zeros_like(mu_cap)
    for i in range(n_cap):
        e_i = np.zeros_like(mu_cap)
        e_i[i] = fd_eps
        fd_mu[i] = (
            eval_capped_probe(mu_cap + e_i, factor_f_cap, diag_d_cap)
            - eval_capped_probe(mu_cap - e_i, factor_f_cap, diag_d_cap)
        ) / (2.0 * fd_eps)

    fd_d = np.zeros_like(diag_d_cap)
    for i in range(n_cap):
        e_i = np.zeros_like(diag_d_cap)
        e_i[i] = fd_eps
        fd_d[i] = (
            eval_capped_probe(mu_cap, factor_f_cap, diag_d_cap + e_i)
            - eval_capped_probe(mu_cap, factor_f_cap, diag_d_cap - e_i)
        ) / (2.0 * fd_eps)

    fd_f = np.zeros_like(factor_f_cap)
    for i in range(n_cap):
        for k in range(k_cap):
            e_ik = np.zeros_like(factor_f_cap)
            e_ik[i, k] = fd_eps
            fd_f[i, k] = (
                eval_capped_probe(mu_cap, factor_f_cap + e_ik, diag_d_cap)
                - eval_capped_probe(mu_cap, factor_f_cap - e_ik, diag_d_cap)
            ) / (2.0 * fd_eps)

    assert float(np.max(np.abs(mu_t.grad.detach().numpy() - fd_mu))) < 1e-5
    assert float(np.max(np.abs(f_t.grad.detach().numpy() - fd_f))) < 1e-5
    assert float(np.max(np.abs(d_t.grad.detach().numpy() - fd_d))) < 1e-5


def test_exclude_tickers_and_dual_radius_projected_causality(tmp_path: Path) -> None:
    """Contract 9: --exclude-tickers + --universe-json masking, projected_1d 0.0 causality, and Dual-Radius coverage."""
    rng = np.random.default_rng(20260409)
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)

    # 1. Non-equity ticker exclusion (--exclude-tickers BSV + --universe-json without 'tickers' in .pt).
    tickers = ["AAPL", "MSFT", "BSV", "NVDA", "AMZN", "GOOG", "META", "TSLA", "JPM", "UNH"]
    bsv_idx = 2
    assert tickers[bsv_idx] == "BSV"
    n_excl_assets, t_val2_ex, t_test_ex, h_ex = len(tickers), 45, 20, 5
    t_tot_ex = t_val2_ex + t_test_ex
    t_raw_ex = t_tot_ex + h_ex + 2

    vol_vec = np.full(n_excl_assets, 0.020, dtype=np.float64)
    vol_vec[bsv_idx] = 0.001  # Artificially tiny bond-ETF volatility that attracts unmasked risk-minimizing solvers.
    r_daily_ex = rng.normal(0.0, 1.0, size=(t_raw_ex, n_excl_assets)) * vol_vec[None, :]
    targets_ex = np.zeros((t_tot_ex, n_excl_assets, h_ex), dtype=np.float64)
    targets_ex[:, :, 0] = r_daily_ex[:t_tot_ex]
    for h_i in range(1, h_ex):
        targets_ex[:, :, h_i] = targets_ex[:, :, h_i - 1] + r_daily_ex[h_i : t_tot_ex + h_i]

    h_sqrt_ex = np.sqrt(np.arange(1, h_ex + 1, dtype=np.float64))[None, None, :]
    sig_h_ex = np.ascontiguousarray(
        vol_vec[None, :, None] * h_sqrt_ex * np.ones((t_tot_ex, 1, 1), dtype=np.float64),
        dtype=np.float64,
    )
    q_hat_ex = np.ascontiguousarray(sig_h_ex[:, :, :, None] * z_grid[None, None, None, :], dtype=np.float64)

    fold_dir = tmp_path / "fold_bsv"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "preds": torch.from_numpy(q_hat_ex[:t_val2_ex]),
            "targets": torch.from_numpy(targets_ex[:t_val2_ex]),
            "sigma_panel": torch.from_numpy(sig_h_ex[:t_val2_ex, :, 0]),
        },
        fold_dir / "val2_predictions.pt",
    )
    torch.save(
        {
            "preds": torch.from_numpy(q_hat_ex[t_val2_ex:]),
            "targets": torch.from_numpy(targets_ex[t_val2_ex:]),
            "sigma_panel": torch.from_numpy(sig_h_ex[t_val2_ex:, :, 0]),
        },
        fold_dir / "test_predictions.pt",
    )
    univ_json = tmp_path / "universe.json"
    univ_json.write_text(json.dumps({"tickers": tickers}), encoding="utf-8")

    rc = run_stage2_socp.main(
        [
            "--fold-dirs",
            str(fold_dir),
            "--universe-json",
            str(univ_json),
            "--exclude-tickers",
            "BSV",
            "--w-max",
            "0.25",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "excl_bsv",
        ]
    )
    assert rc == 0
    excl_report = json.loads((tmp_path / "excl_bsv" / "stage2_report.json").read_text(encoding="utf-8"))
    assert excl_report["excluded_tickers"] == ["BSV"]
    assert excl_report["excluded_ticker_indices"] == [bsv_idx]

    cfg_excl = Stage2Config(
        horizon=h_ex,
        rebalance_every=5,
        w_max=0.25,
        cal_window=35,
        min_cov_samples=10,
        min_score_burnin=15,
        n_factors=3,
        cost_bps_grid=(0.0,),
        bootstrap_reps=20,
        solver_max_iter=80,
        solver_backend="native",
    )
    unmasked_loaded = run_stage2_socp._load_fold_inputs(fold_dir, cfg_excl)
    unmasked_res = run_stage2_ablation_backtest(
        unmasked_loaded["val2_out"],
        unmasked_loaded["test_out"],
        val2_targets=unmasked_loaded["val2_targets"],
        test_targets=unmasked_loaded["test_targets"],
        cfg=cfg_excl,
        val2_sigma_panel=unmasked_loaded["val2_sigma_panel"],
        test_sigma_panel=unmasked_loaded["test_sigma_panel"],
        return_daily_paths=True,
    )
    unmasked_p1_bsv = max(
        float(s.weights_simplex[bsv_idx])
        for s in unmasked_res["daily_paths"][("Port-1", 0.0)]["step_outputs"]
    )
    unmasked_gjr_bsv = max(
        float(s.weights_simplex[bsv_idx])
        for s in unmasked_res["daily_paths"][("gjr_garch_risk_parity", 0.0)]["step_outputs"]
    )
    assert unmasked_p1_bsv >= 0.25 - 1e-6
    assert unmasked_gjr_bsv > 0.50

    masked_loaded = run_stage2_socp._load_fold_inputs(
        fold_dir,
        cfg_excl,
        exclude_tickers=["BSV"],
        universe_json=univ_json,
    )
    assert masked_loaded["excluded_tickers"] == ["BSV"]
    assert masked_loaded["excluded_ticker_indices"] == [bsv_idx]
    assert not bool(torch.any(masked_loaded["val2_out"].valid_mask[:, bsv_idx]).item())
    assert not bool(torch.any(masked_loaded["test_out"].valid_mask[:, bsv_idx]).item())

    # Verify Val-2 & Test zero-allocation to excluded index 2 across Port-0..Port-4 and all 4 classical baselines.
    masked_test_res = run_stage2_ablation_backtest(
        masked_loaded["val2_out"],
        masked_loaded["test_out"],
        val2_targets=masked_loaded["val2_targets"],
        test_targets=masked_loaded["test_targets"],
        cfg=cfg_excl,
        val2_sigma_panel=masked_loaded["val2_sigma_panel"],
        test_sigma_panel=masked_loaded["test_sigma_panel"],
        return_daily_paths=True,
    )
    masked_val2_res = run_stage2_ablation_backtest(
        Stage1Output(
            q_hat=masked_loaded["val2_out"].q_hat[:15],
            sigma_h=masked_loaded["val2_out"].sigma_h[:15],
            valid_mask=masked_loaded["val2_out"].valid_mask[:15],
        ),
        Stage1Output(
            q_hat=masked_loaded["val2_out"].q_hat[15:],
            sigma_h=masked_loaded["val2_out"].sigma_h[15:],
            valid_mask=masked_loaded["val2_out"].valid_mask[15:],
        ),
        val2_targets=masked_loaded["val2_targets"][:15],
        test_targets=masked_loaded["val2_targets"][15:],
        cfg=cfg_excl,
        val2_sigma_panel=masked_loaded["val2_sigma_panel"][:15],
        test_sigma_panel=masked_loaded["val2_sigma_panel"][15:],
        return_daily_paths=True,
    )
    all_checked_strategies = ("Port-0", "Port-1", "Port-2", "Port-3", "Port-4", *CLASSICAL_BASELINES)
    for strat_name in all_checked_strategies:
        for split_res in (masked_val2_res, masked_test_res):
            step_outs: list[PortfolioStepOutput] = split_res["daily_paths"][(strat_name, 0.0)]["step_outputs"]
            assert len(step_outs) > 0
            max_bsv_simp = max(abs(float(s.weights_simplex[bsv_idx])) for s in step_outs)
            max_bsv_risky = max(abs(float(s.weights_risky[bsv_idx])) for s in step_outs)
            assert max_bsv_simp == 0.0, f"{strat_name} allocated simplex weight {max_bsv_simp} to excluded BSV"
            assert max_bsv_risky == 0.0, f"{strat_name} allocated risky weight {max_bsv_risky} to excluded BSV"

    # 2. Strict causality (bit-identical 0.0 diff) of projected_1d r_proj and rebalance weights.
    t_v2_c, t_te_c, n_c, h_lag = 55, 30, 12, 5
    t_len_c = t_v2_c + t_te_c
    target_t = t_v2_c + 15  # Test rebalance bar (local_t = 15, multiple of rebalance_every = 5).
    mu_clean = rng.normal(0.0004, 0.002, size=(t_len_c, n_c)).astype(np.float64)
    sig_clean = rng.uniform(0.010, 0.022, size=(t_len_c, n_c)).astype(np.float64)
    y_clean = rng.normal(0.0, 0.018, size=(t_len_c, n_c)).astype(np.float64)
    ret_clean = rng.normal(0.0, 0.010, size=(t_len_c, n_c)).astype(np.float64)
    msg_clean = np.abs(rng.normal(1.0, 0.3, size=(t_len_c,))).astype(np.float64)
    vm_c = np.ones((t_len_c, n_c), dtype=bool)

    cfg_proj_causal = Stage2Config(
        horizon=h_lag,
        rebalance_every=5,
        cal_window=40,
        min_cov_samples=15,
        min_score_burnin=20,
        n_factors=3,
        w_max=0.25,
        radius_mode="projected_1d",
        solver_backend="native",
        solver_max_iter=100,
    )
    steps_ref, covs_ref = run_causal_calibration_ladder(
        mu_clean,
        sig_clean,
        y_clean,
        valid_mask=vm_c,
        cal_level="Cal-5",
        cfg=cfg_proj_causal,
        eval_start_idx=0,
        horizon_lag=h_lag,
        msg_vol=msg_clean,
    )
    r_proj_ref, decs_ref = calibrate_causal_projected_1d(
        steps_ref,
        covs_ref,
        mu_clean,
        y_clean,
        valid_mask_slice=vm_c,
        cfg=cfg_proj_causal,
        eval_offset=t_v2_c,
        horizon_lag=h_lag,
        rebalance_every=5,
        daily_ret_slice=ret_clean,
        lambda_tc=cfg_proj_causal.lambda_tc,
        lambda_div=cfg_proj_causal.lambda_div,
        tau_risk=cfg_proj_causal.projected_tau_risk,
    )

    mu_mut = mu_clean.copy()
    sig_mut = sig_clean.copy()
    y_mut = y_clean.copy()
    ret_mut = ret_clean.copy()
    msg_mut = msg_clean.copy()
    y_mut[target_t - h_lag + 1 :] = 999.0
    mu_mut[target_t + 1 :] = 999.0
    sig_mut[target_t + 1 :] = 999.0
    ret_mut[target_t:] = 0.95
    msg_mut[target_t + 1 :] = 999.0

    steps_mut, covs_mut = run_causal_calibration_ladder(
        mu_mut,
        sig_mut,
        y_mut,
        valid_mask=vm_c,
        cal_level="Cal-5",
        cfg=cfg_proj_causal,
        eval_start_idx=0,
        horizon_lag=h_lag,
        msg_vol=msg_mut,
    )
    r_proj_mut, decs_mut = calibrate_causal_projected_1d(
        steps_mut,
        covs_mut,
        mu_mut,
        y_mut,
        valid_mask_slice=vm_c,
        cfg=cfg_proj_causal,
        eval_offset=t_v2_c,
        horizon_lag=h_lag,
        rebalance_every=5,
        daily_ret_slice=ret_mut,
        lambda_tc=cfg_proj_causal.lambda_tc,
        lambda_div=cfg_proj_causal.lambda_div,
        tau_risk=cfg_proj_causal.projected_tau_risk,
    )

    assert float(np.max(np.abs(r_proj_mut[: target_t + 1] - r_proj_ref[: target_t + 1]))) == 0.0
    assert abs(float(r_proj_mut[target_t]) - float(r_proj_ref[target_t])) == 0.0
    dec_ref_t = next(d for d in decs_ref if d.step_idx == target_t)
    dec_mut_t = next(d for d in decs_mut if d.step_idx == target_t)
    assert abs(dec_mut_t.radius - dec_ref_t.radius) == 0.0
    assert abs(dec_mut_t.leverage_c - dec_ref_t.leverage_c) == 0.0
    assert float(np.max(np.abs(dec_mut_t.weights_simplex - dec_ref_t.weights_simplex))) == 0.0

    # 3. Dual-Radius geometry, realistic Leverage Dial, and tight 1D portfolio_bound_coverage on correlated Gaussian.
    n_g, k_g, t_val2_g, t_test_g, h_g = 28, 4, 130, 160, 5
    t_tot_g = t_val2_g + t_test_g
    t_raw_g = t_tot_g + h_g + 4

    loadings_g = rng.normal(0.0, 0.35, size=(n_g, k_g)).astype(np.float64)
    loadings_g[:, 0] = np.abs(loadings_g[:, 0]) + 0.45
    idio_g = rng.uniform(0.011, 0.018, size=(n_g,)).astype(np.float64)
    fac_shocks_g = rng.normal(0.0, 0.017, size=(t_raw_g, k_g)).astype(np.float64)
    idio_shocks_g = rng.normal(0.0, 1.0, size=(t_raw_g, n_g)) * idio_g[None, :]
    r_daily_g = fac_shocks_g @ loadings_g.T + idio_shocks_g  # [T_raw, 28]

    targets_g = np.zeros((t_tot_g, n_g, h_g), dtype=np.float64)
    targets_g[:, :, 0] = r_daily_g[:t_tot_g]
    for h_i in range(1, h_g):
        targets_g[:, :, h_i] = targets_g[:, :, h_i - 1] + r_daily_g[h_i : t_tot_g + h_i]

    asset_1d_sd = np.sqrt(np.sum(loadings_g * loadings_g, axis=1) * (0.017**2) + idio_g * idio_g)
    h_sqrt_g = np.sqrt(np.arange(1, h_g + 1, dtype=np.float64))[None, None, :]
    sigma_h_g = np.ascontiguousarray(
        asset_1d_sd[None, :, None] * h_sqrt_g * np.ones((t_tot_g, 1, 1), dtype=np.float64),
        dtype=np.float64,
    )
    q_hat_g = np.ascontiguousarray(sigma_h_g[:, :, :, None] * z_grid[None, None, None, :], dtype=np.float64)
    vm_g = np.ones((t_tot_g, n_g), dtype=bool)

    val2_g = Stage1Output(
        q_hat=torch.from_numpy(q_hat_g[:t_val2_g]),
        sigma_h=torch.from_numpy(sigma_h_g[:t_val2_g]),
        valid_mask=torch.from_numpy(vm_g[:t_val2_g]),
    )
    test_g = Stage1Output(
        q_hat=torch.from_numpy(q_hat_g[t_val2_g:]),
        sigma_h=torch.from_numpy(sigma_h_g[t_val2_g:]),
        valid_mask=torch.from_numpy(vm_g[t_val2_g:]),
    )

    cfg_dual_proj = Stage2Config(
        alpha=0.10,
        horizon=h_g,
        rebalance_every=2,
        cal_window=120,
        min_cov_samples=30,
        min_score_burnin=45,
        n_factors=k_g,
        w_max=0.10,
        tau_risk=0.035,
        projected_tau_risk=0.035,
        radius_mode="projected_1d",
        cost_bps_grid=(0.0,),
        bootstrap_reps=25,
        solver_max_iter=80,
        solver_backend="native",
    )
    cfg_dual_joint = Stage2Config.from_mapping({**cfg_dual_proj.to_dict(), "radius_mode": "joint"})

    rep_proj = run_stage2_ablation_backtest(
        val2_g,
        test_g,
        val2_targets=targets_g[:t_val2_g],
        test_targets=targets_g[t_val2_g:],
        cfg=cfg_dual_proj,
        cal_levels=("Cal-3", "Cal-5"),
        port_levels=("Port-1", "Port-4"),
        include_baselines=False,
    )
    rep_joint = run_stage2_ablation_backtest(
        val2_g,
        test_g,
        val2_targets=targets_g[:t_val2_g],
        test_targets=targets_g[t_val2_g:],
        cfg=cfg_dual_joint,
        cal_levels=("Cal-3", "Cal-5"),
        port_levels=("Port-1", "Port-4"),
        include_baselines=False,
    )

    ports_proj = {str(p["strategy_name"]): p for p in rep_proj["portfolios"]}
    ports_joint = {str(p["strategy_name"]): p for p in rep_joint["portfolios"]}

    cal3_avg_joint_r = float(rep_proj["calibration_ladder"]["Cal-3"]["avg_joint_radius"])
    p1_proj = ports_proj["Port-1"]
    p4_proj = ports_proj["Port-4"]
    p4_joint = ports_joint["Port-4"]

    assert float(p1_proj["avg_radius"]) < 0.45 * cal3_avg_joint_r
    assert float(p4_proj["avg_radius"]) < 0.45 * cal3_avg_joint_r

    p4_lev_proj = float(p4_proj["avg_leverage_c"])
    p4_lev_joint = float(p4_joint["avg_leverage_c"])
    assert 0.50 <= p4_lev_proj <= 1.0, f"Expected Port-4 projected avg_leverage_c in [0.50, 1.0], got {p4_lev_proj:.3f}"
    assert p4_lev_joint < p4_lev_proj - 0.25, (
        f"Expected joint-mode leverage ({p4_lev_joint:.3f}) << projected-mode leverage ({p4_lev_proj:.3f})"
    )

    p1_pb_cov = float(p1_proj["portfolio_bound_coverage"])
    p1_joint_cov = float(p1_proj["joint_coverage"])
    assert 0.80 <= p1_pb_cov <= 0.96, f"Expected tight 1D Port-1 bound coverage in [0.80, 0.96], got {p1_pb_cov:.3f}"
    assert p1_joint_cov >= 0.85, f"Expected Port-1 N-D joint ellipsoid coverage >= 0.85, got {p1_joint_cov:.3f}"


_NEW_LORA_ALL_CALS_STRATEGIES: tuple[str, ...] = (
    "Port-0_lora",
    "Port-1_lora",
    "Port-2_lora",
    "Port-3_lora_cal3",
    "Port-3_lora_cal4",
    "Port-3_lora_cal5",
    "Port-4_lora_cal3",
    "Port-4_lora_cal4",
)


def _make_correlated_n24_fold_bundle(
    *,
    seed: int,
    n_assets: int = 24,
    t_val2: int = 76,
    t_test: int = 20,
    horizon: int = 8,
    test_news_surge: bool = False,
) -> dict[str, Any]:
    """Build deterministic causal correlated N=24 (Val-2, Test) Stage1Output bundle with active factor structure."""
    rng = np.random.default_rng(seed)
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)
    t_total = t_val2 + t_test
    t_raw = t_total + horizon + 3
    k_true = 4

    loadings = rng.normal(0.0, 0.38, size=(n_assets, k_true)).astype(np.float64)
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.42
    idio_vol = np.linspace(0.008, 0.022, n_assets, dtype=np.float64)
    drift = np.linspace(0.0014, -0.0010, n_assets, dtype=np.float64) + rng.normal(0.0, 0.0002, size=(n_assets,))

    factors = rng.normal(0.0, 0.013, size=(t_raw, k_true)).astype(np.float64)
    eps = rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * idio_vol[None, :]
    r_daily = drift[None, :] + factors @ loadings.T + eps

    targets_all = np.zeros((t_total, n_assets, horizon), dtype=np.float64)
    targets_all[:, :, 0] = r_daily[:t_total]
    for h_idx in range(1, horizon):
        targets_all[:, :, h_idx] = targets_all[:, :, h_idx - 1] + r_daily[h_idx : t_total + h_idx]

    base_sig = np.sqrt(np.sum(loadings * loadings, axis=1) * (0.013**2) + idio_vol * idio_vol)
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)
    time_vol_mod = 1.0 + 0.12 * np.sin(np.linspace(0.0, 3.5 * math.pi, t_total, dtype=np.float64))
    sigma_h_all = np.ascontiguousarray(
        base_sig[None, :, None] * np.sqrt(h_steps)[None, None, :] * time_vol_mod[:, None, None],
        dtype=np.float64,
    )

    mu_pred_1d = np.zeros((t_total, n_assets), dtype=np.float64)
    for t in range(1, t_total):
        mu_pred_1d[t] = 0.20 * np.mean(r_daily[max(0, t - 5) : t], axis=0)
    mu_pred_all = (0.65 * drift[None, :, None] + mu_pred_1d[:, :, None]) * h_steps[None, None, :]

    asym = rng.uniform(0.90, 1.14, size=(1, n_assets, 1, 1))
    offsets = sigma_h_all[:, :, :, None] * z_grid[None, None, None, :]
    offsets = np.where(offsets < 0.0, offsets * asym, offsets / asym)
    q_hat_all = np.ascontiguousarray(mu_pred_all[:, :, :, None] + offsets, dtype=np.float64)

    valid_mask_all = np.ones((t_total, n_assets), dtype=bool)
    msg_vol_all = np.abs(rng.normal(0.50, 0.12, size=(t_total,))).astype(np.float64)
    if test_news_surge:
        # Causal monotone + spiky news volume surge across Test so trailing z-scores trigger Exo-ACI (exo_shock_z > 0).
        msg_vol_all[t_val2:] = 1.60 + 0.14 * np.arange(t_test, dtype=np.float64)

    return {
        "val2_out": Stage1Output(
            q_hat=torch.from_numpy(q_hat_all[:t_val2]),
            sigma_h=torch.from_numpy(sigma_h_all[:t_val2]),
            valid_mask=torch.from_numpy(valid_mask_all[:t_val2]),
        ),
        "test_out": Stage1Output(
            q_hat=torch.from_numpy(q_hat_all[t_val2:]),
            sigma_h=torch.from_numpy(sigma_h_all[t_val2:]),
            valid_mask=torch.from_numpy(valid_mask_all[t_val2:]),
        ),
        "val2_targets": targets_all[:t_val2],
        "test_targets": targets_all[t_val2:],
        "val2_msg_vol": msg_vol_all[:t_val2],
        "test_msg_vol": msg_vol_all[t_val2:],
    }


def test_lora_all_cals_emission_validity_diagnostics_and_2fold_stitching_n24() -> None:
    """Contract 10: enable_lora_all_cals=True emits all 8 LoRA variants + Port-5, caps weights, and stitches 2 folds."""
    n_assets, t_val2, t_test_1, t_test_2, horizon = 24, 76, 20, 24, 8
    fold1 = _make_correlated_n24_fold_bundle(
        seed=20260410,
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test_1,
        horizon=horizon,
        test_news_surge=True,
    )
    fold2 = _make_correlated_n24_fold_bundle(
        seed=20260411,
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test_2,
        horizon=horizon,
        test_news_surge=False,
    )

    cfg = Stage2Config(
        horizon=horizon,
        rebalance_every=4,
        purge_bars=5,
        embargo_bars=8,
        cal_window=50,
        min_cov_samples=12,
        min_score_burnin=12,
        n_factors=4,
        mean_mode="shrunk_mu",
        w_max=0.12,
        tau_risk=0.018,
        projected_tau_risk=0.018,
        cost_bps_grid=(0.0, 10.0),
        enable_port5_lora=True,
        enable_lora_all_cals=True,
        lora_epochs=1,
        lora_val2_frac=0.60,
        bootstrap_reps=15,
        bootstrap_block_len=4,
        solver_max_iter=80,
        solver_backend="native",
        seed=42,
    )

    res1 = run_stage2_ablation_backtest(
        fold1["val2_out"],
        fold1["test_out"],
        val2_targets=fold1["val2_targets"],
        test_targets=fold1["test_targets"],
        val2_msg_vol=fold1["val2_msg_vol"],
        test_msg_vol=fold1["test_msg_vol"],
        cfg=cfg,
        return_daily_paths=True,
    )
    res2 = run_stage2_ablation_backtest(
        fold2["val2_out"],
        fold2["test_out"],
        val2_targets=fold2["val2_targets"],
        test_targets=fold2["test_targets"],
        val2_msg_vol=fold2["val2_msg_vol"],
        test_msg_vol=fold2["test_msg_vol"],
        cfg=cfg,
        initial_state=res1["terminal_state"],
        return_daily_paths=True,
    )

    expected_stage2_strats = set(PORTFOLIO_LEVELS) | set(_NEW_LORA_ALL_CALS_STRATEGIES)
    expected_all_strats = expected_stage2_strats | set(CLASSICAL_BASELINES)
    uncapped_baselines = {
        "ledoit_wolf_min_var",
        "gjr_garch_risk_parity",
        "ewma20_risk_parity",
        "hist_min_cvar",
    }
    unlevered_lora_strats = {
        "Port-0_lora",
        "Port-1_lora",
        "Port-2_lora",
        "Port-3_lora_cal3",
        "Port-3_lora_cal4",
        "Port-3_lora_cal5",
    }
    levered_lora_strats = {"Port-4_lora_cal3", "Port-4_lora_cal4", "Port-5"}

    for fold_res, expected_days in ((res1, t_test_1), (res2, t_test_2)):
        ports = fold_res["portfolios"]
        pairs = [(str(p["strategy_name"]), float(p["cost_bps"])) for p in ports]
        # Zero duplicate (strategy_name, cost_bps) entries and exact expected emission set.
        assert len(pairs) == len(set(pairs)) == len(expected_all_strats) * len(cfg.cost_bps_grid)
        emitted_names = {name for name, _ in pairs}
        assert emitted_names == expected_all_strats

        saw_active_upper_cap = False
        for p in ports:
            strat = str(p["strategy_name"])
            assert int(p["n_days"]) == expected_days
            for k, v in p.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    assert math.isfinite(float(v)), f"Non-finite metric {k}={v} for {strat}"

            if strat in unlevered_lora_strats:
                assert abs(float(p["avg_leverage_c"]) - 1.0) < 1e-12
            elif strat in levered_lora_strats:
                assert 0.0 < float(p["avg_leverage_c"]) <= 1.0

        # Check every rebalance step's simplex weights and Leverage Dial behavior.
        for strat in expected_all_strats:
            step_outs: list[PortfolioStepOutput] = fold_res["daily_paths"][(strat, 0.0)]["step_outputs"]
            assert len(step_outs) >= 5
            for step in step_outs:
                w = step.weights_simplex
                assert w.shape == (n_assets,)
                assert bool(np.all(w >= -1e-10)), f"{strat} negative simplex weight min={float(np.min(w)):.3e}"
                assert abs(float(np.sum(w)) - 1.0) < 1e-8, f"{strat} sum(w)={float(np.sum(w)):.12f} != 1.0"
                if strat not in uncapped_baselines:
                    assert bool(np.all(w <= cfg.w_max + 1e-9)), (
                        f"{strat} exceeded w_max={cfg.w_max}: max={float(np.max(w)):.6f}"
                    )
                if strat in _NEW_LORA_ALL_CALS_STRATEGIES and bool(np.any(w >= cfg.w_max - 1e-5)):
                    saw_active_upper_cap = True
                if strat in unlevered_lora_strats:
                    assert abs(float(step.leverage_c) - 1.0) < 1e-12
                elif strat in levered_lora_strats:
                    assert 0.0 < float(step.leverage_c) <= 1.0

        assert saw_active_upper_cap, "Expected w_max=0.12 upper bound to actively bind on at least one LoRA strategy"
        # Tight tau_risk=0.018 must engage Leverage Dial (< 1.0) on trajectory-funnel LoRA strategies.
        for lev_strat in levered_lora_strats:
            lev_vals = [float(s.leverage_c) for s in fold_res["daily_paths"][(lev_strat, 0.0)]["step_outputs"]]
            assert min(lev_vals) < 1.0 - 1e-6, f"Expected Leverage Dial to engage (< 1.0) for {lev_strat}"

        # Verify single_horizon_lora_summary diagnostics (both top-level and nested in lora_summary).
        lora_sum = fold_res["lora_summary"]
        assert isinstance(lora_sum, dict)
        assert "single_horizon_lora_summary" in fold_res
        single_sum = lora_sum["single_horizon_lora_summary"]
        assert single_sum == fold_res["single_horizon_lora_summary"]
        for req_key in (
            "factor_active_steps",
            "total_steps",
            "delta_w_frobenius",
            "n_factor_active_steps",
            "n_steps",
            "delta_w_fro_norm",
            "grad_norm_step0",
            "initial_loss",
            "final_loss",
        ):
            assert req_key in single_sum
            assert math.isfinite(float(single_sum[req_key]))

        assert int(single_sum["total_steps"]) == int(single_sum["n_steps"]) > 0
        assert int(single_sum["factor_active_steps"]) == int(single_sum["n_factor_active_steps"]) > 0
        assert int(single_sum["factor_active_steps"]) <= int(single_sum["total_steps"])
        assert abs(float(single_sum["delta_w_frobenius"]) - float(single_sum["delta_w_fro_norm"])) < 1e-15
        assert 0.0 < float(single_sum["delta_w_frobenius"]) <= cfg.lora_trust_rho + 1e-7
        assert float(single_sum["grad_norm_step0"]) > 0.0
        # Distinct single-horizon (h_reb=4) vs trajectory-funnel (horizon=8) step counts verify non-tautology.
        assert int(single_sum["total_steps"]) != int(lora_sum["n_steps"])

    # Verify terminal carryover populated all new LoRA strategies and reduced Fold-2 day-0 turnover from 1.0.
    assert expected_stage2_strats.issubset(set(res1["terminal_state"]["prev_simplex"].keys()))
    for strat_carry in ("Port-3_lora_cal4", "Port-4_lora_cal4", "Port-5"):
        day0_to = float(res2["daily_paths"][(strat_carry, 10.0)]["step_outputs"][0].one_way_turnover)
        assert day0_to < 0.85, f"Expected terminal carryover day-0 turnover < 0.85 for {strat_carry}, got {day0_to:.3f}"

    # Verify 2-fold stitching across all strategies and nested single_horizon_lora_summary.
    agg_cal, stitched_ports, agg_lora = stitch_multifold_backtest_summaries([res1, res2], cfg=cfg)
    assert set(agg_cal.keys()) == set(CALIBRATION_LEVELS)
    stitched_pairs = [(str(p["strategy_name"]), float(p["cost_bps"])) for p in stitched_ports]
    assert len(stitched_pairs) == len(set(stitched_pairs)) == len(expected_all_strats) * len(cfg.cost_bps_grid)
    assert {name for name, _ in stitched_pairs} == expected_all_strats
    for p in stitched_ports:
        assert int(p["n_days"]) == t_test_1 + t_test_2
        for k, v in p.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert math.isfinite(float(v))

    assert isinstance(agg_lora, dict) and "single_horizon_lora_summary" in agg_lora
    agg_single = agg_lora["single_horizon_lora_summary"]
    s1 = res1["lora_summary"]["single_horizon_lora_summary"]
    s2 = res2["lora_summary"]["single_horizon_lora_summary"]
    assert int(agg_single["n_lora_bars"]) == int(s1["n_lora_bars"]) + int(s2["n_lora_bars"])
    assert int(agg_single["n_cal_warmup_bars"]) == int(s1["n_cal_warmup_bars"]) + int(s2["n_cal_warmup_bars"])
    assert int(agg_single["factor_active_steps"]) > 0
    assert int(agg_single["total_steps"]) > 0
    assert abs(
        float(agg_single["delta_w_frobenius"])
        - 0.5 * (float(s1["delta_w_frobenius"]) + float(s2["delta_w_frobenius"]))
    ) < 1e-12


def test_lora_all_cals_bit_exact_parity_with_port0_to_port5_n24() -> None:
    """Contract 11: enable_lora_all_cals=True preserves <1e-12 parity on Port-0..Port-5 and top-level lora_summary."""
    fold = _make_correlated_n24_fold_bundle(
        seed=20260412,
        n_assets=24,
        t_val2=72,
        t_test=20,
        horizon=8,
        test_news_surge=True,
    )
    base_kwargs: dict[str, Any] = {
        "horizon": 8,
        "rebalance_every": 4,
        "purge_bars": 5,
        "embargo_bars": 7,
        "cal_window": 48,
        "min_cov_samples": 12,
        "min_score_burnin": 12,
        "n_factors": 4,
        "mean_mode": "shrunk_mu",
        "w_max": 0.15,
        "tau_risk": 0.022,
        "projected_tau_risk": 0.022,
        "cost_bps_grid": (0.0, 5.0),
        "lora_epochs": 1,
        "lora_val2_frac": 0.60,
        "bootstrap_reps": 15,
        "bootstrap_block_len": 4,
        "solver_max_iter": 80,
        "solver_backend": "native",
        "seed": 77,
    }
    cfg_ref = Stage2Config(**base_kwargs, enable_lora_all_cals=False, enable_port5_lora=True)
    cfg_all_p5_true = Stage2Config(**base_kwargs, enable_lora_all_cals=True, enable_port5_lora=True)
    cfg_all_p5_false = Stage2Config(**base_kwargs, enable_lora_all_cals=True, enable_port5_lora=False)

    res_ref = run_stage2_ablation_backtest(
        fold["val2_out"],
        fold["test_out"],
        val2_targets=fold["val2_targets"],
        test_targets=fold["test_targets"],
        val2_msg_vol=fold["val2_msg_vol"],
        test_msg_vol=fold["test_msg_vol"],
        cfg=cfg_ref,
        cal_levels=("Cal-5",),
        include_baselines=False,
        return_daily_paths=True,
    )
    res_all_true = run_stage2_ablation_backtest(
        fold["val2_out"],
        fold["test_out"],
        val2_targets=fold["val2_targets"],
        test_targets=fold["test_targets"],
        val2_msg_vol=fold["val2_msg_vol"],
        test_msg_vol=fold["test_msg_vol"],
        cfg=cfg_all_p5_true,
        cal_levels=("Cal-5",),
        include_baselines=False,
        return_daily_paths=True,
    )
    res_all_false = run_stage2_ablation_backtest(
        fold["val2_out"],
        fold["test_out"],
        val2_targets=fold["val2_targets"],
        test_targets=fold["test_targets"],
        val2_msg_vol=fold["val2_msg_vol"],
        test_msg_vol=fold["test_msg_vol"],
        cfg=cfg_all_p5_false,
        cal_levels=("Cal-5",),
        include_baselines=False,
        return_daily_paths=True,
    )

    summary_field_names = [f.name for f in fields(Stage2BacktestSummary)]
    ref_lookup = {(str(p["strategy_name"]), float(p["cost_bps"])): p for p in res_ref["portfolios"]}
    assert res_ref["lora_summary"] is not None

    for label, cand_res in (("p5_true", res_all_true), ("p5_false", res_all_false)):
        cand_pairs = [(str(p["strategy_name"]), float(p["cost_bps"])) for p in cand_res["portfolios"]]
        assert len(cand_pairs) == len(set(cand_pairs))
        cand_lookup = {(str(p["strategy_name"]), float(p["cost_bps"])): p for p in cand_res["portfolios"]}

        for strat in PORTFOLIO_LEVELS:
            for bps in cfg_ref.cost_bps_grid:
                key = (strat, float(bps))
                assert key in ref_lookup and key in cand_lookup, f"Missing {key} in {label}"
                rec_ref = ref_lookup[key]
                rec_cand = cand_lookup[key]

                for f_name in summary_field_names:
                    v_ref = rec_ref[f_name]
                    v_cand = rec_cand[f_name]
                    if f_name in ("avg_solver_ms", "paired_lw_pvalues", "rw_stepdown_pvalues", "dsr", "mintrl"):
                        if f_name == "avg_solver_ms":
                            assert math.isfinite(float(v_cand)) and float(v_cand) >= 0.0
                    elif isinstance(v_ref, str):
                        assert v_cand == v_ref
                    elif v_ref is None:
                        assert v_cand is None
                    else:
                        diff = abs(float(v_cand) - float(v_ref))
                        assert diff < 1e-12, f"{label} {key} field {f_name} diff={diff:.3e} >= 1e-12"

                path_ref = res_ref["daily_paths"][key]
                path_cand = cand_res["daily_paths"][key]
                ret_diff = float(np.max(np.abs(path_cand["net_returns"] - path_ref["net_returns"])))
                assert ret_diff < 1e-12, f"{label} {key} net_returns diff={ret_diff:.3e} >= 1e-12"

                steps_ref: list[PortfolioStepOutput] = path_ref["step_outputs"]
                steps_cand: list[PortfolioStepOutput] = path_cand["step_outputs"]
                assert len(steps_cand) == len(steps_ref) > 0
                for s_ref, s_cand in zip(steps_ref, steps_cand, strict=True):
                    assert s_cand.step_idx == s_ref.step_idx
                    assert float(np.max(np.abs(s_cand.weights_simplex - s_ref.weights_simplex))) < 1e-12
                    assert float(np.max(np.abs(s_cand.weights_risky - s_ref.weights_risky))) < 1e-12
                    assert abs(float(s_cand.cash_weight) - float(s_ref.cash_weight)) < 1e-12
                    assert abs(float(s_cand.leverage_c) - float(s_ref.leverage_c)) < 1e-12
                    assert abs(float(s_cand.radius) - float(s_ref.radius)) < 1e-12
                    assert abs(float(s_cand.alpha_t) - float(s_ref.alpha_t)) < 1e-12
                    assert abs(float(s_cand.expected_return) - float(s_ref.expected_return)) < 1e-12
                    assert abs(float(s_cand.ellipsoid_sigma) - float(s_ref.ellipsoid_sigma)) < 1e-12
                    assert abs(float(s_cand.worst_case_loss) - float(s_ref.worst_case_loss)) < 1e-12
                    assert abs(float(s_cand.one_way_turnover) - float(s_ref.one_way_turnover)) < 1e-12
                    assert abs(float(s_cand.n_eff) - float(s_ref.n_eff)) < 1e-12
                    assert s_cand.covered_joint == s_ref.covered_joint
                    assert s_cand.covered_portfolio_bound == s_ref.covered_portfolio_bound

        # Verify all top-level scalar fields of lora_summary match to < 1e-12.
        lora_ref = res_ref["lora_summary"]
        lora_cand = cand_res["lora_summary"]
        assert isinstance(lora_cand, dict) and "single_horizon_lora_summary" in lora_cand
        cand_scalar_keys = {k for k, v in lora_cand.items() if not isinstance(v, dict)}
        assert cand_scalar_keys == set(lora_ref.keys())
        for k, v_ref in lora_ref.items():
            v_cand = lora_cand[k]
            if isinstance(v_ref, bool):
                assert v_cand is v_ref
            elif isinstance(v_ref, str):
                assert v_cand == v_ref
            elif isinstance(v_ref, int):
                assert int(v_cand) == int(v_ref)
            else:
                assert abs(float(v_cand) - float(v_ref)) < 1e-12, (
                    f"{label} lora_summary[{k!r}] diff={abs(float(v_cand) - float(v_ref)):.3e} >= 1e-12"
                )


def test_lora_all_cals_risk_only_scalar_radius_invariance_and_calibration_ordering_n24() -> None:
    """Contract 12: Under mean_mode='risk_only', pure scalar radius leaves simplex weights & Sharpe invariant."""
    fold = _make_correlated_n24_fold_bundle(
        seed=20260413,
        n_assets=24,
        t_val2=72,
        t_test=36,
        horizon=6,
        test_news_surge=True,
    )

    # 1. lambda_tc=0.0, lambda_div=0.0, mean_mode="risk_only": r_t > 0 is a pure scalar multiplier on
    #    r_t * sqrt(w^T Omega_t w + eps_w), so Port-3_lora_cal{3,4,5} (and Port-1_lora, Port-2_lora) share
    #    identical simplex weights and net_sharpe (< 1e-9) while differing in avg_radius & bound coverage.
    cfg_pure_socp = Stage2Config(
        horizon=6,
        rebalance_every=4,
        purge_bars=4,
        embargo_bars=6,
        cal_window=50,
        min_cov_samples=10,
        min_score_burnin=12,
        n_factors=4,
        mean_mode="risk_only",
        aci_gamma=0.0,
        exo_aci_kappa=0.25,
        lambda_tc=0.0,
        lambda_div=0.0,
        w_max=0.12,
        cost_bps_grid=(0.0, 5.0),
        enable_lora_all_cals=True,
        align_proj_rebalance_cadence=False,
        lora_epochs=1,
        lora_val2_frac=0.58,
        bootstrap_reps=15,
        bootstrap_block_len=4,
        solver_tol=1e-12,
        solver_max_iter=240,
        solver_backend="native",
        seed=99,
    )
    res_pure = run_stage2_ablation_backtest(
        fold["val2_out"],
        fold["test_out"],
        val2_targets=fold["val2_targets"],
        test_targets=fold["test_targets"],
        val2_msg_vol=fold["val2_msg_vol"],
        test_msg_vol=fold["test_msg_vol"],
        cfg=cfg_pure_socp,
        cal_levels=("Cal-3", "Cal-4", "Cal-5"),
        port_levels=("Port-1", "Port-2", "Port-3"),
        include_baselines=False,
        return_daily_paths=True,
    )
    pure_lookup = {(str(p["strategy_name"]), float(p["cost_bps"])): p for p in res_pure["portfolios"]}

    invariant_family = ("Port-1_lora", "Port-2_lora", "Port-3_lora_cal3", "Port-3_lora_cal4", "Port-3_lora_cal5")
    ref_steps_c3: list[PortfolioStepOutput] = res_pure["daily_paths"][("Port-3_lora_cal3", 0.0)]["step_outputs"]
    assert len(ref_steps_c3) >= 9

    for bps in cfg_pure_socp.cost_bps_grid:
        ref_sharpe = float(pure_lookup[("Port-3_lora_cal3", float(bps))]["net_sharpe"])
        ref_ret = res_pure["daily_paths"][("Port-3_lora_cal3", float(bps))]["net_returns"]
        for strat in invariant_family:
            cand_sharpe = float(pure_lookup[(strat, float(bps))]["net_sharpe"])
            assert abs(cand_sharpe - ref_sharpe) < 1e-9, (
                f"{strat}@{bps}bps net_sharpe={cand_sharpe:.12f} != Port-3_lora_cal3={ref_sharpe:.12f}"
            )
            cand_ret = res_pure["daily_paths"][(strat, float(bps))]["net_returns"]
            assert float(np.max(np.abs(cand_ret - ref_ret))) < 1e-9

    for strat in invariant_family:
        cand_steps: list[PortfolioStepOutput] = res_pure["daily_paths"][(strat, 0.0)]["step_outputs"]
        max_w_diff = max(
            float(np.max(np.abs(sc.weights_simplex - sr.weights_simplex)))
            for sc, sr in zip(cand_steps, ref_steps_c3, strict=True)
        )
        assert max_w_diff < 1e-8, f"{strat} simplex weights drifted from Port-3_lora_cal3 by {max_w_diff:.3e}"

    p3_c3 = pure_lookup[("Port-3_lora_cal3", 0.0)]
    p3_c4 = pure_lookup[("Port-3_lora_cal4", 0.0)]
    p3_c5 = pure_lookup[("Port-3_lora_cal5", 0.0)]
    assert float(p3_c4["avg_radius"]) > float(p3_c3["avg_radius"]) + 1e-4
    assert abs(float(p3_c5["avg_radius"]) - float(p3_c4["avg_radius"])) > 1e-4
    assert float(p3_c5["avg_radius"]) > float(p3_c4["avg_radius"]) + 1e-4
    assert float(p3_c4["portfolio_bound_coverage"]) >= float(p3_c3["portfolio_bound_coverage"]) - 1e-12
    assert float(p3_c5["portfolio_bound_coverage"]) >= float(p3_c4["portfolio_bound_coverage"]) - 1e-12

    # 2. Even when lambda_tc > 0 and lambda_div > 0 (and aci_gamma > 0), Port-1_lora and Port-2_lora set
    #    lambda_tc=lambda_div=0 internally so they remain scalar-radius invariant (< 1e-9 Sharpe), whereas
    #    Port-3_lora_cal{3,4} now trade off r_t against nonzero penalties and diverge nontrivially in weights.
    cfg_penalized = Stage2Config.from_mapping(
        {
            **cfg_pure_socp.to_dict(),
            "aci_gamma": 0.005,
            "lambda_tc": 3e-3,
            "lambda_div": 5e-2,
        }
    )
    res_pen = run_stage2_ablation_backtest(
        fold["val2_out"],
        fold["test_out"],
        val2_targets=fold["val2_targets"],
        test_targets=fold["test_targets"],
        val2_msg_vol=fold["val2_msg_vol"],
        test_msg_vol=fold["test_msg_vol"],
        cfg=cfg_penalized,
        cal_levels=("Cal-3", "Cal-4", "Cal-5"),
        port_levels=("Port-1", "Port-2", "Port-3"),
        include_baselines=False,
        return_daily_paths=True,
    )
    pen_lookup = {(str(p["strategy_name"]), float(p["cost_bps"])): p for p in res_pen["portfolios"]}

    for bps in cfg_penalized.cost_bps_grid:
        p1_rec = pen_lookup[("Port-1_lora", float(bps))]
        p2_rec = pen_lookup[("Port-2_lora", float(bps))]
        assert abs(float(p1_rec["net_sharpe"]) - float(p2_rec["net_sharpe"])) < 1e-9
        p1_ret = res_pen["daily_paths"][("Port-1_lora", float(bps))]["net_returns"]
        p2_ret = res_pen["daily_paths"][("Port-2_lora", float(bps))]["net_returns"]
        assert float(np.max(np.abs(p1_ret - p2_ret))) < 1e-9

    p1_steps: list[PortfolioStepOutput] = res_pen["daily_paths"][("Port-1_lora", 0.0)]["step_outputs"]
    p2_steps: list[PortfolioStepOutput] = res_pen["daily_paths"][("Port-2_lora", 0.0)]["step_outputs"]
    p1_p2_w_diff = max(
        float(np.max(np.abs(s1.weights_simplex - s2.weights_simplex)))
        for s1, s2 in zip(p1_steps, p2_steps, strict=True)
    )
    assert p1_p2_w_diff < 1e-8
    assert float(pen_lookup[("Port-2_lora", 0.0)]["avg_radius"]) > float(
        pen_lookup[("Port-1_lora", 0.0)]["avg_radius"]
    ) + 1e-4

    p3_pen_c3_steps: list[PortfolioStepOutput] = res_pen["daily_paths"][("Port-3_lora_cal3", 0.0)]["step_outputs"]
    p3_pen_c4_steps: list[PortfolioStepOutput] = res_pen["daily_paths"][("Port-3_lora_cal4", 0.0)]["step_outputs"]
    pen_c3_c4_diff = max(
        float(np.max(np.abs(s3.weights_simplex - s4.weights_simplex)))
        for s3, s4 in zip(p3_pen_c3_steps, p3_pen_c4_steps, strict=True)
    )
    assert pen_c3_c4_diff > 1e-4, "Nonzero lambda_tc/lambda_div should break scalar-radius invariance on Port-3_lora"



