"""Deterministic unit tests for Wave 5.2 Stage 2 core contracts, calendar seams, Itô drift, and Fisher LoRA."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
import yaml  # type: ignore[import-untyped]
from scipy import stats  # type: ignore[import-untyped]

from src.stage1.contracts import Stage1Output
from src.stage2.conformal_set import (
    ConformalSetStep,
    run_causal_calibration_ladder,
    summarize_alpha_telemetry,
)
from src.stage2.contracts import (
    STAGE2_DEFAULT_QUANTILES,
    LoraFitSplit,
    Stage2BacktestSummary,
    Stage2Config,
)
from src.stage2.covariance import (
    causal_calibration_indices,
    compute_trajectory_funnel_weights,
    extract_stage1_funnel_inputs,
)
from src.stage2.lora_adapter import DetachedRadiusLoRAAdapter, fit_val2_detached_lora
from src.stage2.socp_solver import solve_socp_differentiable

pytestmark = pytest.mark.smoke


def test_stage2_config_prunes_dead_fields_and_validates_v24_defaults() -> None:
    """Dead stage1_* fields are removed from Stage2Config/default.yaml yet ignored by from_mapping."""
    field_names = {f.name for f in dataclasses.fields(Stage2Config)}
    for dead_key in ("stage1_gamma", "unified_cal_scale", "tail_mode"):
        assert dead_key not in field_names

    cfg = Stage2Config()
    assert cfg.bootstrap_reps == 5000
    assert cfg.execution_lag_bars == 0
    assert cfg.use_ito_drift is False
    split_val: LoraFitSplit = cfg.lora_fit_split
    assert split_val == "val2"
    assert cfg.lora_lambda_real == 0.0
    assert cfg.use_radius_pid is False
    assert cfg.radius_pid_lr == pytest.approx(0.05)
    assert cfg.delisting_haircut == 0.0
    assert cfg.align_proj_rebalance_cadence is True
    assert cfg.decouple_shrunk_mu_radius is True

    # Legacy mapping keys must be silently ignored without raising ValueError.
    legacy = Stage2Config.from_mapping(
        {
            "stage1_gamma": 0.25,
            "unified_cal_scale": "model_native",
            "tail_mode": "endpoint_only",
            "execution_lag_bars": 1,
            "use_ito_drift": True,
            "lora_fit_split": "val1",
            "lora_lambda_real": 0.5,
            "use_radius_pid": True,
            "radius_pid_lr": 0.02,
            "delisting_haircut": -0.30,
            "align_proj_rebalance_cadence": False,
            "decouple_shrunk_mu_radius": False,
        }
    )
    assert legacy.execution_lag_bars == 1
    assert legacy.use_ito_drift is True
    assert legacy.lora_fit_split == "val1"
    assert legacy.lora_lambda_real == pytest.approx(0.5)
    assert legacy.use_radius_pid is True
    assert legacy.radius_pid_lr == pytest.approx(0.02)
    assert legacy.delisting_haircut == pytest.approx(-0.30)
    assert legacy.align_proj_rebalance_cadence is False
    assert legacy.decouple_shrunk_mu_radius is False
    for dead_key in ("stage1_gamma", "unified_cal_scale", "tail_mode"):
        assert dead_key not in legacy.to_dict()

    # Unknown non-legacy keys must still raise.
    with pytest.raises(ValueError, match="Unknown Stage2Config fields"):
        Stage2Config.from_mapping({"totally_unknown_flag": 123})

    # Validation checks on new fields.
    with pytest.raises(ValueError, match="execution_lag_bars"):
        Stage2Config(execution_lag_bars=2)
    with pytest.raises(ValueError, match="lora_fit_split"):
        Stage2Config(lora_fit_split="train")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lora_lambda_real"):
        Stage2Config(lora_lambda_real=1.2)
    with pytest.raises(ValueError, match="delisting_haircut"):
        Stage2Config(delisting_haircut=0.1)
    with pytest.raises(ValueError, match="delisting_haircut"):
        Stage2Config(delisting_haircut=-1.1)
    with pytest.raises(ValueError, match="radius_pid_lr"):
        Stage2Config(radius_pid_lr=0.0)

    # Default YAML loads cleanly and matches pruned schema.
    yaml_cfg = yaml.safe_load(Path("configs/stage2/default.yaml").read_text(encoding="utf-8"))
    for dead_key in ("stage1_gamma", "unified_cal_scale", "tail_mode"):
        assert dead_key not in yaml_cfg
    parsed = Stage2Config.from_mapping(yaml_cfg)
    assert parsed.bootstrap_reps == 5000

    # Stage2BacktestSummary new optional telemetry defaults and serialization.
    summary = Stage2BacktestSummary(
        strategy_name="Port-4",
        cal_level="Cal-4",
        cost_bps=5.0,
        rebalance_every=5,
        mean_mode="risk_only",
        net_annual_return=0.10,
        net_annual_vol=0.12,
        net_sharpe=0.83,
        sortino=1.1,
        max_drawdown=-0.08,
        calmar=1.25,
        var_5pct=-0.01,
        cvar_5pct=-0.015,
        avg_one_way_turnover=0.1,
        avg_n_eff=30.0,
        avg_leverage_c=0.95,
        joint_coverage=0.91,
        portfolio_bound_coverage=0.92,
        avg_radius=2.1,
        avg_solver_ms=1.5,
        lw_pval_vs_ew=0.2,
        lw_pval_vs_lw_minvar=0.3,
        n_days=752,
        n_rebalances=150,
    )
    d = summary.to_dict()
    assert d["n_alpha_saturations"] == 0
    assert d["min_alpha_t"] == 0.0
    assert d["max_alpha_t"] == 0.0
    assert d["mean_proj_radius"] == 0.0
    assert d["mean_joint_radius"] == 0.0
    assert d["paired_lw_pvalues"] == {}
    assert d["rw_stepdown_pvalues"] == {}
    assert d["dsr"] is None
    assert d["mintrl"] is None


def test_calendar_date_idx_recovers_all_28_val2_cal_scores_across_embargo() -> None:
    """With a 23-bar embargo gap, date_idx maturity recovers all 28/28 Val-2_cal scores at Test[0]."""
    n_val2_cal = 28
    embargo_gap = 23
    n_test = 15
    horizon = 10

    val_dates = np.arange(0, n_val2_cal, dtype=np.int64)
    test_dates = np.arange(n_val2_cal + embargo_gap, n_val2_cal + embargo_gap + n_test, dtype=np.int64)
    date_idx = np.concatenate([val_dates, test_dates])
    test0_idx = n_val2_cal  # 28

    # Without date_idx (contiguous stitched index), only 19 scores (0..18) appear matured.
    idx_contig = causal_calibration_indices(test0_idx, horizon_lag=horizon, window_size=250)
    assert idx_contig.size == 19
    assert int(idx_contig[-1]) == 18

    # With calendar date_idx, all 28/28 Val-2_cal scores satisfy date_idx[i] + 10 <= date_idx[28] = 51.
    idx_cal = causal_calibration_indices(test0_idx, horizon_lag=horizon, window_size=250, date_idx=date_idx)
    assert idx_cal.size == 28
    assert np.array_equal(idx_cal, np.arange(28, dtype=np.int64))
    assert bool(np.all(date_idx[idx_cal] + horizon <= date_idx[test0_idx]))

    # Window truncation returns the most recent matured indices.
    idx_win = causal_calibration_indices(test0_idx, horizon_lag=horizon, window_size=12, date_idx=date_idx)
    assert np.array_equal(idx_win, np.arange(16, 28, dtype=np.int64))

    # Full run_causal_calibration_ladder forwards date_idx and reveals all 28 scores at Test[0].
    rng = np.random.default_rng(123)
    t_total = n_val2_cal + n_test
    n_assets = 8
    mu = np.zeros((t_total, n_assets), dtype=np.float64)
    sigma = np.full((t_total, n_assets), 0.02, dtype=np.float64)
    y = rng.normal(0.0, 0.02, size=(t_total, n_assets))
    vm = np.ones((t_total, n_assets), dtype=bool)
    cfg = Stage2Config(
        horizon=horizon,
        cal_window=250,
        min_cov_samples=5,
        min_score_burnin=5,
        n_factors=2,
        aci_gamma=0.25,
        alpha=0.10,
        alpha_min=0.02,
        alpha_max=0.40,
    )

    steps_cal, _ = run_causal_calibration_ladder(
        mu,
        sigma,
        y,
        valid_mask=vm,
        cal_level="Cal-3",
        cfg=cfg,
        eval_start_idx=test0_idx,
        date_idx=date_idx,
    )
    steps_contig, _ = run_causal_calibration_ladder(
        mu,
        sigma,
        y,
        valid_mask=vm,
        cal_level="Cal-3",
        cfg=cfg,
        eval_start_idx=test0_idx,
    )
    # With min_cov_samples=5 and horizon=10, factor-cov scores start at i=14:
    # calendar date_idx recovers 14..27 (14 scores) vs contiguous 14..18 (5 scores), gaining all 9 embargo scores.
    assert steps_cal[0].n_cal_samples == 14
    assert steps_contig[0].n_cal_samples == 5
    assert steps_cal[0].n_cal_samples - steps_contig[0].n_cal_samples == 9

    # Before factor-cov burn-in (min_cov_samples=40), pool_idx uses all matured avail_idx: 28/28 vs 19/28.
    cfg_raw_pool = Stage2Config(
        horizon=horizon,
        cal_window=250,
        min_cov_samples=40,
        min_score_burnin=40,
        n_factors=2,
        aci_gamma=0.25,
        alpha=0.10,
        alpha_min=0.02,
        alpha_max=0.40,
    )
    steps_cal_all, _ = run_causal_calibration_ladder(
        mu,
        sigma,
        y,
        valid_mask=vm,
        cal_level="Cal-3",
        cfg=cfg_raw_pool,
        eval_start_idx=test0_idx,
        date_idx=date_idx,
    )
    steps_contig_all, _ = run_causal_calibration_ladder(
        mu,
        sigma,
        y,
        valid_mask=vm,
        cal_level="Cal-3",
        cfg=cfg_raw_pool,
        eval_start_idx=test0_idx,
    )
    assert steps_cal_all[0].n_cal_samples == 28
    assert steps_contig_all[0].n_cal_samples == 19

    # Contiguous date_idx matches date_idx=None identically.
    contig_dates = np.arange(t_total, dtype=np.int64)
    steps_eq, _ = run_causal_calibration_ladder(
        mu,
        sigma,
        y,
        valid_mask=vm,
        cal_level="Cal-3",
        cfg=cfg,
        eval_start_idx=test0_idx,
        date_idx=contig_dates,
    )
    assert [s.radius for s in steps_eq] == [s.radius for s in steps_contig]
    assert [s.n_cal_samples for s in steps_eq] == [s.n_cal_samples for s in steps_contig]

    # Alpha saturation telemetry helper and ConformalSetStep defaults.
    telem = summarize_alpha_telemetry(steps_cal)
    assert set(telem.keys()) == {"n_alpha_saturations", "min_alpha_t", "max_alpha_t"}
    assert telem["min_alpha_t"] >= cfg.alpha_min
    assert telem["max_alpha_t"] <= cfg.alpha_max
    assert telem["n_alpha_saturations"] == steps_cal[-1].n_alpha_saturations
    legacy_step = ConformalSetStep("Cal-0", 0, 0.1, 1.28, 3.0, None, None, None, 0.0, 10)
    assert legacy_step.alpha_saturated is False
    assert legacy_step.n_alpha_saturations == 0


def test_use_ito_drift_adds_half_sigma_sq_before_funnel_aggregation() -> None:
    """use_ito_drift=True adds +0.5 * sigma_h^2 to mu_h before funnel aggregation in shrunk_mu mode."""
    t_len, n_assets, horizon = 6, 4, 5
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)
    h_idx = np.arange(1, horizon + 1, dtype=np.float64)
    sigma_h = 0.015 * np.sqrt(h_idx)[None, None, :] * np.linspace(0.8, 1.6, n_assets)[None, :, None]
    sigma_h = np.broadcast_to(sigma_h, (t_len, n_assets, horizon)).copy()
    base_mu = np.full((t_len, n_assets, horizon), 0.002, dtype=np.float64)
    q_hat = base_mu[:, :, :, None] + sigma_h[:, :, :, None] * z_grid[None, None, None, :]

    s1_out = Stage1Output(
        q_hat=torch.from_numpy(q_hat),
        sigma_h=torch.from_numpy(sigma_h),
        valid_mask=torch.ones((t_len, n_assets), dtype=torch.bool),
    )
    w_fun = compute_trajectory_funnel_weights(horizon, beta=0.85)
    mu_c = 0.4

    mu_no_ito, sig_no_ito, q50_no_ito = extract_stage1_funnel_inputs(
        s1_out,
        weights=w_fun,
        mean_mode="shrunk_mu",
        mu_shrink_c=mu_c,
        risk_scale_source="sigma_h",
        use_ito_drift=False,
    )
    mu_ito, sig_ito, q50_ito = extract_stage1_funnel_inputs(
        s1_out,
        weights=w_fun,
        mean_mode="shrunk_mu",
        mu_shrink_c=mu_c,
        risk_scale_source="sigma_h",
        use_ito_drift=True,
    )
    expected_ito_bump = mu_c * np.tensordot(0.5 * (sigma_h**2), w_fun, axes=([2], [0]))
    assert np.allclose(mu_ito - mu_no_ito, expected_ito_bump, rtol=1e-12, atol=1e-15)
    assert np.array_equal(sig_ito, sig_no_ito)
    assert np.array_equal(q50_ito, q50_no_ito)

    # In risk_only mode, mu_bar remains identically zero.
    mu_risk, _, _ = extract_stage1_funnel_inputs(
        s1_out,
        weights=w_fun,
        mean_mode="risk_only",
        risk_scale_source="sigma_h",
        use_ito_drift=True,
    )
    assert np.all(mu_risk == 0.0)


@pytest.mark.parametrize("adapt_mu", [False, True])
@pytest.mark.parametrize("lambda_real", [0.0, 0.5])
def test_fisher_stationarity_at_delta_w_zero(adapt_mu: bool, lambda_real: float) -> None:
    """Exact E[grad_{DeltaW} L_out | DeltaW = 0] vanishes (< 1e-6) for lambda_real in {0.0, 0.5}."""
    torch.manual_seed(2026)
    n_assets, k_fac, d_in = 6, 2, 4
    eps_w = 1e-10
    eps_tc = 1e-4
    lambda_tc = 5e-4
    lambda_div = 1e-2
    r_fixed = torch.tensor(2.0, dtype=torch.float64)

    rng = np.random.default_rng(77 + int(adapt_mu) * 10 + int(lambda_real * 10))
    h_t = torch.tensor(rng.normal(0.0, 1.0, size=(n_assets, d_in)), dtype=torch.float64)
    sig_t = torch.tensor(rng.uniform(0.02, 0.04, size=(n_assets,)), dtype=torch.float64)
    b_t = torch.tensor(rng.normal(0.0, 0.3, size=(n_assets, k_fac)), dtype=torch.float64)
    psi_t = torch.tensor(rng.uniform(0.6, 1.2, size=(n_assets,)), dtype=torch.float64)
    mu_t = (
        torch.tensor(rng.normal(0.001, 0.002, size=(n_assets,)), dtype=torch.float64)
        if adapt_mu
        else torch.zeros(n_assets, dtype=torch.float64)
    )
    w_prev = torch.full((n_assets,), 1.0 / n_assets, dtype=torch.float64)

    f_base_det = (sig_t[:, None] * b_t).detach()
    d_base_det = ((sig_t * sig_t) * psi_t).detach()

    # Construct exact zero-mean antithetic factor+idio realizations whose sample covariance equals Omega_base exactly.
    # For M = N + K orthonormal basis vectors u_j with Cov(sum u_j u_j^T) = I_M, setting y_tilde = +/- sqrt(M) * L u_j
    # gives exact E[y_tilde] = 0 and exact E[y_tilde y_tilde^T] = L L^T = F F^T + diag(d) = Omega_base!
    m_basis = n_assets + k_fac
    l_mat = torch.cat([f_base_det, torch.diag(torch.sqrt(d_base_det))], dim=1)  # [N, N+K]
    draws = torch.sqrt(torch.tensor(float(m_basis), dtype=torch.float64)) * l_mat.T  # [M, N]
    y_tildes = torch.cat([draws, -draws], dim=0)  # [2M, N]
    # Verify exact first and second moments.
    emp_mean = y_tildes.mean(dim=0)
    emp_cov = (y_tildes.T @ y_tildes) / float(y_tildes.shape[0])
    true_cov = f_base_det @ f_base_det.T + torch.diag(d_base_det)
    assert float(emp_mean.abs().max().item()) < 1e-14
    assert float((emp_cov - true_cov).abs().max().item()) < 1e-14

    adapter = DetachedRadiusLoRAAdapter(
        d_in=d_in,
        rank=2,
        alpha_lora=2.0,
        trust_rho=0.25,
        adapt_mu=adapt_mu,
        seed=13,
    )
    # At init, lora_b == 0 => DeltaW == 0 strictly.
    assert float(adapter.delta_w.norm().item()) == 0.0

    mu_eff_t, sig_eff_t = adapter.adapt_tensors(h_t, mu_t, sig_t)
    f_t = sig_eff_t[:, None] * b_t
    d_t = (sig_eff_t * sig_eff_t) * psi_t
    w_m = solve_socp_differentiable(
        mu_eff=mu_eff_t,
        factor_f=f_t,
        diag_d=d_t,
        r_fixed=r_fixed,
        w_prev=w_prev,
        eps_w=eps_w,
        eps_tc=eps_tc,
        lambda_tc=lambda_tc,
        lambda_div=lambda_div,
        w_max=0.5,
    )

    diff_w = w_m - w_prev
    p_turn = torch.sum(torch.sqrt(diff_w * diff_w + eps_tc * eps_tc) - eps_tc)
    div_reg = 0.5 * lambda_div * torch.sum(w_m * w_m)
    ft_base_w = torch.matmul(f_base_det.T, w_m)
    quad_base = torch.sum(ft_base_w * ft_base_w) + torch.sum(d_base_det * (w_m * w_m))
    sigma_base = torch.sqrt(quad_base + eps_w)

    # Exact expectation of the outer loss over the calibrated ensemble.
    step_losses: list[torch.Tensor] = []
    for j in range(y_tildes.shape[0]):
        yt = y_tildes[j]
        y_full = mu_t + yt
        r_real_m = 0.5 * ((torch.dot(w_m, yt) ** 2) / sigma_base + sigma_base)
        risk_term = r_fixed * ((1.0 - lambda_real) * sigma_base + lambda_real * r_real_m)
        mu_target = y_full if adapt_mu else torch.zeros_like(y_full)
        step_losses.append(-torch.dot(w_m, mu_target) + lambda_tc * p_turn + div_reg + risk_term)

    expected_loss = torch.stack(step_losses).mean()
    expected_loss.backward()

    assert adapter.lora_b.grad is not None
    grad_dw = float(adapter.lora_b.grad.detach().norm().item())
    assert grad_dw < 1e-6, f"Expected Fisher stationarity < 1e-6, got {grad_dw:.3e}"


def test_fit_val2_detached_lora_does_not_collapse_sigma_on_calibrated_data() -> None:
    """After fixing 0.5*r_t and missing lambda_div, LoRA no longer collapses sigma_eff/sigma_base."""
    rng = np.random.default_rng(999)
    t_lora, n_assets, k_fac, d_in = 16, 12, 2, 4
    h_repr = rng.normal(0.0, 1.0, size=(t_lora, n_assets, d_in))
    sig_base = rng.uniform(0.015, 0.030, size=(t_lora, n_assets))
    mu_zero = np.zeros((t_lora, n_assets), dtype=np.float64)
    # Build calibrated returns from Omega_base at each step.
    step_indices = [0, 4, 8, 12]
    b_steps = [rng.normal(0.0, 0.25, size=(n_assets, k_fac)) for _ in step_indices]
    psi_steps = [rng.uniform(0.6, 1.2, size=(n_assets,)) for _ in step_indices]
    r_steps = [2.2, 2.2, 2.2, 2.2]
    y_fun = np.zeros((t_lora, n_assets), dtype=np.float64)
    for m, t_idx in enumerate(step_indices):
        f_m = sig_base[t_idx, :, None] * b_steps[m]
        d_m = (sig_base[t_idx] ** 2) * psi_steps[m]
        y_fun[t_idx] = f_m @ rng.normal(size=(k_fac,)) + np.sqrt(d_m) * rng.normal(size=(n_assets,))

    adapter, fit_summary = fit_val2_detached_lora(
        h_repr_lora=h_repr,
        mu_bar_lora=mu_zero,
        sigma_bar_lora=sig_base,
        y_fun_lora=y_fun,
        b_std_steps=b_steps,
        psi_std_steps=psi_steps,
        r_fixed_steps=r_steps,
        step_indices=step_indices,
        lr=2e-2,
        epochs=20,
        adapt_mu=False,
        lambda_tc=0.0,
        lambda_real=0.0,
        trust_rho=0.5,
        seed=42,
    )
    # Exact Fisher stationarity holds at step 0 in risk_only mode with lambda_real=0.0 (and no cross-step tc coupling)!
    assert fit_summary.grad_norm_step0 < 1e-6
    _, sig_eff = adapter.adapt_numpy(h_repr, mu_zero, sig_base)
    mean_ratio = float(np.mean(sig_eff / sig_base))
    # Previously the 0.5*r_t bug collapsed sigma_eff/sigma_base toward exp(-0.70) ~= 0.4966.
    assert mean_ratio > 0.99
    assert math.isfinite(fit_summary.final_loss)

    # Also verify non-collapsing behavior with active turnover penalty lambda_tc=5e-4.
    adapter_tc, fit_summary_tc = fit_val2_detached_lora(
        h_repr_lora=h_repr,
        mu_bar_lora=mu_zero,
        sigma_bar_lora=sig_base,
        y_fun_lora=y_fun,
        b_std_steps=b_steps,
        psi_std_steps=psi_steps,
        r_fixed_steps=r_steps,
        step_indices=step_indices,
        lr=2e-2,
        epochs=20,
        adapt_mu=False,
        lambda_tc=5e-4,
        lambda_real=0.0,
        trust_rho=0.5,
        seed=42,
    )
    _, sig_eff_tc = adapter_tc.adapt_numpy(h_repr, mu_zero, sig_base)
    assert float(np.mean(sig_eff_tc / sig_base)) > 0.99
    assert math.isfinite(fit_summary_tc.final_loss)

    # Validation check on lambda_real.
    with pytest.raises(ValueError, match="lambda_real"):
        fit_val2_detached_lora(
            h_repr_lora=h_repr,
            mu_bar_lora=mu_zero,
            sigma_bar_lora=sig_base,
            y_fun_lora=y_fun,
            b_std_steps=b_steps,
            psi_std_steps=psi_steps,
            r_fixed_steps=r_steps,
            step_indices=step_indices,
            lambda_real=cast(float, -0.1),
        )
