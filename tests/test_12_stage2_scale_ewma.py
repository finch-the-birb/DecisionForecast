"""Contract tests for Stage 2 strictly causal EWMA conditional risk-scale filtering.

Grounded in:
- Romano et al. (2019), *Conformalized Quantile Regression*
  [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5]
- Yeh et al. (2025), *End-to-End Conformal Calibration for Optimization Under Uncertainty*
  [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6, 23]
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from scipy import stats  # type: ignore[import-untyped]

from scripts import run_stage2_socp
from src.stage1.contracts import Stage1Output
from src.stage2 import (
    RISK_SCALE_SOURCES,
    STAGE2_DEFAULT_QUANTILES,
    PortfolioStepOutput,
    Stage2Config,
    apply_causal_ewma_scale,
    compute_trajectory_funnel_weights,
    extract_stage1_funnel_inputs,
    run_stage2_ablation_backtest,
)

pytestmark = pytest.mark.smoke


def _make_time_varying_stage1_split(
    *,
    seed: int = 314,
    n_assets: int = 24,
    t_val2: int = 45,
    t_test: int = 25,
    horizon: int = 10,
) -> tuple[Stage1Output, Stage1Output, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic causal (Val-2, Test) panels with time-varying per-asset conditional scales."""
    rng = np.random.default_rng(seed)
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)

    t_total = t_val2 + t_test
    t_raw = t_total + horizon + 2
    k_true = 3

    loadings = rng.normal(0.0, 0.45, size=(n_assets, k_true))
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.35
    idio_vol = np.linspace(0.006, 0.028, n_assets, dtype=np.float64)
    drift = rng.normal(0.0002, 0.0003, size=(n_assets,))

    # Bar-to-bar time-varying volatility regime and per-asset multiplicative estimation jitter.
    regime = np.ones(t_raw, dtype=np.float64)
    for t in range(1, t_raw):
        regime[t] = float(np.clip(0.85 * regime[t - 1] + 0.15 * math.exp(float(rng.normal(0.0, 0.25))), 0.65, 1.95))

    factors = rng.normal(0.0, 0.011, size=(t_raw, k_true)) * regime[:, None]
    eps = rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * (idio_vol[None, :] * regime[:, None])
    r_daily = drift[None, :] + factors @ loadings.T + eps

    targets_all = np.zeros((t_total, n_assets, horizon), dtype=np.float64)
    targets_all[:, :, 0] = r_daily[:t_total]
    for h_idx in range(1, horizon):
        targets_all[:, :, h_idx] = targets_all[:, :, h_idx - 1] + r_daily[h_idx : t_total + h_idx]

    base_sig = np.sqrt(np.sum(loadings * loadings, axis=1) * (0.011**2) + idio_vol * idio_vol)
    est_jitter = np.exp(rng.normal(0.0, 0.28, size=(t_total, n_assets)))
    sig_1d = base_sig[None, :] * regime[:t_total, None] * est_jitter
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)
    sigma_h_all = np.ascontiguousarray(sig_1d[:, :, None] * np.sqrt(h_steps)[None, None, :], dtype=np.float64)

    # Strictly causal trailing momentum point forecast (uses only returns < t).
    mu_pred_1d = np.zeros((t_total, n_assets), dtype=np.float64)
    for t in range(1, t_total):
        mu_pred_1d[t] = 0.15 * np.mean(r_daily[max(0, t - 5) : t], axis=0)
    mu_pred_all = (0.5 * drift[None, :, None] + mu_pred_1d[:, :, None]) * h_steps[None, None, :]

    asym = rng.uniform(0.92, 1.12, size=(1, n_assets, 1, 1))
    offsets = sigma_h_all[:, :, :, None] * z_grid[None, None, None, :]
    offsets = np.where(offsets < 0.0, offsets * asym, offsets / asym)
    q_hat_all = np.ascontiguousarray(mu_pred_all[:, :, :, None] + offsets, dtype=np.float64)

    valid_mask_all = np.ones((t_total, n_assets), dtype=bool)
    valid_mask_all[:, -1] = False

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
        sigma_h_all[:t_val2],
        sigma_h_all[t_val2:],
    )


def test_scale_ewma_zero_bit_exact_parity() -> None:
    """Verify scale_ewma_lambda=0.0 preserves bit-for-bit v2.0 parity and differs from 0.90."""
    rng = np.random.default_rng(77)
    raw_sigma = np.ascontiguousarray(rng.uniform(1e-6, 0.05, size=(32, 10)), dtype=np.float64)
    out_zero = apply_causal_ewma_scale(raw_sigma, ewma_lambda=0.0, sigma_floor=1e-4)
    assert np.array_equal(out_zero, raw_sigma)
    assert float(np.max(np.abs(out_zero - raw_sigma))) == 0.0

    val2_out, test_out, val2_y, test_y, val2_sp, _ = _make_time_varying_stage1_split(
        seed=314,
        n_assets=16,
        t_val2=36,
        t_test=20,
        horizon=5,
    )
    w_fun = compute_trajectory_funnel_weights(5, beta=0.85)

    for src in RISK_SCALE_SOURCES:
        mu_def, sig_def, q50_def = extract_stage1_funnel_inputs(
            val2_out,
            weights=w_fun,
            mean_mode="shrunk_mu",
            risk_scale_source=src,
            sigma_panel=val2_sp if src == "sigma_panel" else None,
        )
        mu_z, sig_z, q50_z = extract_stage1_funnel_inputs(
            val2_out,
            weights=w_fun,
            mean_mode="shrunk_mu",
            risk_scale_source=src,
            sigma_panel=val2_sp if src == "sigma_panel" else None,
            scale_ewma_lambda=0.0,
        )
        assert np.array_equal(mu_z, mu_def)
        assert np.array_equal(sig_z, sig_def)
        assert np.array_equal(q50_z, q50_def)
        assert float(np.max(np.abs(mu_z - mu_def))) == 0.0
        assert float(np.max(np.abs(sig_z - sig_def))) == 0.0
        assert float(np.max(np.abs(q50_z - q50_def))) == 0.0

    assert Stage2Config().scale_ewma_lambda == 0.0
    common_kwargs: dict[str, Any] = {
        "horizon": 5,
        "rebalance_every": 5,
        "w_max": 0.25,
        "mean_mode": "shrunk_mu",
        "n_factors": 4,
        "min_cov_samples": 15,
        "min_score_burnin": 15,
        "cost_bps_grid": (0.0, 5.0),
        "bootstrap_reps": 40,
        "solver_max_iter": 80,
    }
    cfg_default = Stage2Config(**common_kwargs)
    cfg_zero = Stage2Config(**common_kwargs, scale_ewma_lambda=0.0)
    cfg_ewma = Stage2Config(**common_kwargs, scale_ewma_lambda=0.90)
    assert cfg_default.scale_ewma_lambda == 0.0

    res_default = run_stage2_ablation_backtest(
        val2_out,
        test_out,
        val2_targets=val2_y,
        test_targets=test_y,
        cfg=cfg_default,
        include_baselines=False,
        return_daily_paths=True,
    )
    res_zero = run_stage2_ablation_backtest(
        val2_out,
        test_out,
        val2_targets=val2_y,
        test_targets=test_y,
        cfg=cfg_zero,
        include_baselines=False,
        return_daily_paths=True,
    )
    res_ewma = run_stage2_ablation_backtest(
        val2_out,
        test_out,
        val2_targets=val2_y,
        test_targets=test_y,
        cfg=cfg_ewma,
        include_baselines=False,
        return_daily_paths=True,
    )

    assert res_zero["calibration_ladder"] == res_default["calibration_ladder"]
    assert len(res_zero["portfolios"]) == len(res_default["portfolios"])
    for rec_z, rec_d in zip(res_zero["portfolios"], res_default["portfolios"], strict=True):
        clean_z = {k: v for k, v in rec_z.items() if k != "avg_solver_ms"}
        clean_d = {k: v for k, v in rec_d.items() if k != "avg_solver_ms"}
        assert clean_z == clean_d

    paths_def = res_default["daily_paths"]
    paths_zero = res_zero["daily_paths"]
    paths_ewma = res_ewma["daily_paths"]
    assert set(paths_zero.keys()) == set(paths_def.keys())

    for key in paths_def:
        p_def = paths_def[key]
        p_zero = paths_zero[key]
        assert np.array_equal(p_zero["net_returns"], p_def["net_returns"])
        assert float(np.max(np.abs(p_zero["net_returns"] - p_def["net_returns"]))) == 0.0

        steps_def = cast(list[PortfolioStepOutput], p_def["step_outputs"])
        steps_zero = cast(list[PortfolioStepOutput], p_zero["step_outputs"])
        assert len(steps_zero) == len(steps_def)
        for s_z, s_d in zip(steps_zero, steps_def, strict=True):
            assert s_z.step_idx == s_d.step_idx
            assert np.array_equal(s_z.weights_simplex, s_d.weights_simplex)
            assert np.array_equal(s_z.weights_risky, s_d.weights_risky)
            assert s_z.leverage_c == s_d.leverage_c
            assert s_z.radius == s_d.radius

    # Verify scale_ewma_lambda=0.90 strictly changes SOCP daily returns, weights, radii, and summaries.
    p4_key = ("Port-4", 5.0)
    p4_zero = paths_zero[p4_key]
    p4_ewma = paths_ewma[p4_key]
    steps_p4_z = cast(list[PortfolioStepOutput], p4_zero["step_outputs"])
    steps_p4_e = cast(list[PortfolioStepOutput], p4_ewma["step_outputs"])

    w_simp_z = np.stack([s.weights_simplex for s in steps_p4_z], axis=0)
    w_simp_e = np.stack([s.weights_simplex for s in steps_p4_e], axis=0)
    w_risky_z = np.stack([s.weights_risky for s in steps_p4_z], axis=0)
    w_risky_e = np.stack([s.weights_risky for s in steps_p4_e], axis=0)
    rad_z = np.asarray([s.radius for s in steps_p4_z], dtype=np.float64)
    rad_e = np.asarray([s.radius for s in steps_p4_e], dtype=np.float64)

    assert float(np.max(np.abs(p4_ewma["net_returns"] - p4_zero["net_returns"]))) > 1e-8
    assert float(np.max(np.abs(w_simp_e - w_simp_z))) > 1e-6
    assert float(np.max(np.abs(w_risky_e - w_risky_z))) > 1e-6
    assert float(np.max(np.abs(rad_e - rad_z))) > 1e-6

    port4_sum_z = next(r for r in res_zero["portfolios"] if r["strategy_name"] == "Port-4" and r["cost_bps"] == 5.0)
    port4_sum_e = next(r for r in res_ewma["portfolios"] if r["strategy_name"] == "Port-4" and r["cost_bps"] == 5.0)
    assert port4_sum_e["avg_radius"] != port4_sum_z["avg_radius"]
    assert port4_sum_e["net_annual_return"] != port4_sum_z["net_annual_return"]


def test_scale_ewma_strict_causality() -> None:
    """Verify heavy future perturbations at t >= t0 have zero backward effect under scale_ewma_lambda=0.90."""
    n_assets = 16
    t_val2 = 45
    t_test = 30
    horizon = 5
    local_t0 = 15
    t0 = t_val2 + local_t0

    val2_out, test_out, val2_y, test_y, _, _ = _make_time_varying_stage1_split(
        seed=2026,
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test,
        horizon=horizon,
    )

    te_q_pert = test_out.q_hat.detach().cpu().numpy().copy()
    te_sig_pert = test_out.sigma_h.detach().cpu().numpy().copy()
    te_y_pert = test_y.copy()

    # Heavy shock strictly at global t >= t0 (local_t >= 15 inside Test).
    te_q_pert[local_t0:] = te_q_pert[local_t0:] * 25.0 + 50.0
    te_sig_pert[local_t0:] = te_sig_pert[local_t0:] * 25.0 + 50.0
    te_y_pert[local_t0:] = te_y_pert[local_t0:] * 25.0 + 50.0

    test_out_pert = Stage1Output(
        q_hat=torch.from_numpy(te_q_pert),
        sigma_h=torch.from_numpy(te_sig_pert),
        valid_mask=test_out.valid_mask,
    )

    # (a) Direct stitched extract_stage1_funnel_inputs causality check.
    stitched_clean = Stage1Output(
        q_hat=torch.cat([val2_out.q_hat, test_out.q_hat], dim=0),
        sigma_h=torch.cat([val2_out.sigma_h, test_out.sigma_h], dim=0),
        valid_mask=torch.cat([cast(torch.Tensor, val2_out.valid_mask), cast(torch.Tensor, test_out.valid_mask)], dim=0),
    )
    stitched_pert = Stage1Output(
        q_hat=torch.cat([val2_out.q_hat, test_out_pert.q_hat], dim=0),
        sigma_h=torch.cat([val2_out.sigma_h, test_out_pert.sigma_h], dim=0),
        valid_mask=torch.cat(
            [cast(torch.Tensor, val2_out.valid_mask), cast(torch.Tensor, test_out_pert.valid_mask)], dim=0
        ),
    )
    w_fun = compute_trajectory_funnel_weights(horizon, beta=0.85)
    mu_clean, sig_clean, q50_clean = extract_stage1_funnel_inputs(
        stitched_clean,
        weights=w_fun,
        mean_mode="shrunk_mu",
        scale_ewma_lambda=0.90,
    )
    mu_pert, sig_pert, q50_pert = extract_stage1_funnel_inputs(
        stitched_pert,
        weights=w_fun,
        mean_mode="shrunk_mu",
        scale_ewma_lambda=0.90,
    )

    assert float(np.max(np.abs(sig_pert[:t0] - sig_clean[:t0]))) == 0.0
    assert float(np.max(np.abs(mu_pert[:t0] - mu_clean[:t0]))) == 0.0
    assert float(np.max(np.abs(q50_pert[:t0] - q50_clean[:t0]))) == 0.0
    # Active assets must reflect the shock at t >= t0.
    assert float(np.max(np.abs(sig_pert[t0:, :-1] - sig_clean[t0:, :-1]))) > 0.1

    # (b) Full walk-forward backtest causality check across all strategies and rebalance bars < t0.
    cfg = Stage2Config(
        horizon=horizon,
        rebalance_every=5,
        w_max=0.25,
        mean_mode="shrunk_mu",
        scale_ewma_lambda=0.90,
        n_factors=4,
        min_cov_samples=15,
        min_score_burnin=15,
        cost_bps_grid=(0.0, 5.0),
        bootstrap_reps=40,
        solver_max_iter=80,
    )
    bt_clean = run_stage2_ablation_backtest(
        val2_out,
        test_out,
        val2_targets=val2_y,
        test_targets=test_y,
        cfg=cfg,
        include_baselines=False,
        return_daily_paths=True,
    )
    bt_pert = run_stage2_ablation_backtest(
        val2_out,
        test_out_pert,
        val2_targets=val2_y,
        test_targets=te_y_pert,
        cfg=cfg,
        include_baselines=False,
        return_daily_paths=True,
    )

    paths_clean = bt_clean["daily_paths"]
    paths_pert = bt_pert["daily_paths"]
    assert set(paths_clean.keys()) == set(paths_pert.keys())

    saw_post_t0_change = False
    for key in paths_clean:
        pc = paths_clean[key]
        pp = paths_pert[key]
        assert float(np.max(np.abs(pp["net_returns"][:local_t0] - pc["net_returns"][:local_t0]))) == 0.0

        steps_c = cast(list[PortfolioStepOutput], pc["step_outputs"])
        steps_p = cast(list[PortfolioStepOutput], pp["step_outputs"])
        assert len(steps_c) == len(steps_p)

        pre_count = 0
        for sc, sp in zip(steps_c, steps_p, strict=True):
            assert sc.step_idx == sp.step_idx
            if sc.step_idx < t0:
                pre_count += 1
                assert np.allclose(sp.weights_simplex, sc.weights_simplex, rtol=0.0, atol=0.0)
                assert np.allclose(sp.weights_risky, sc.weights_risky, rtol=0.0, atol=0.0)
                assert sp.leverage_c == sc.leverage_c
                assert sp.radius == sc.radius
            elif not np.array_equal(sp.weights_risky, sc.weights_risky) or sp.radius != sc.radius:
                saw_post_t0_change = True
        assert pre_count == 3  # local_t in {0, 5, 10} -> step_idx in {45, 50, 55} < 60
    assert saw_post_t0_change


def test_scale_ewma_reduces_scale_churn_and_preserves_cross_section(tmp_path: Path) -> None:
    """Verify EWMA cuts scale churn, preserves cross-sectional vol rank, handles gaps/NaNs, and logs CLI metadata."""
    rng = np.random.default_rng(909)
    t_len, n_assets, horizon = 120, 20, 5
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)

    true_vol = np.linspace(0.006, 0.042, n_assets, dtype=np.float64)
    jitter = np.exp(rng.normal(0.0, 0.35, size=(t_len, n_assets)))
    h_sqrt = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))
    noisy_sig_h = true_vol[None, :, None] * jitter[:, :, None] * h_sqrt[None, None, :]
    q_hat = np.ascontiguousarray(noisy_sig_h[:, :, :, None] * z_grid[None, None, None, :], dtype=np.float64)

    s1_out = Stage1Output(
        q_hat=torch.from_numpy(q_hat),
        sigma_h=torch.from_numpy(noisy_sig_h),
        valid_mask=torch.ones((t_len, n_assets), dtype=torch.bool),
    )
    w_fun = compute_trajectory_funnel_weights(horizon, beta=0.85)
    _, sig_raw, _ = extract_stage1_funnel_inputs(s1_out, weights=w_fun, scale_ewma_lambda=0.0)
    _, sig_ewma, _ = extract_stage1_funnel_inputs(s1_out, weights=w_fun, scale_ewma_lambda=0.90)

    raw_churn = float(np.mean(np.abs(sig_raw[1:] - sig_raw[:-1]) / sig_raw[:-1]))
    ewma_churn = float(np.mean(np.abs(sig_ewma[1:] - sig_ewma[:-1]) / sig_ewma[:-1]))
    assert ewma_churn < 0.5 * raw_churn

    cs_dispersion = float(np.mean(np.std(sig_ewma, axis=1)))
    assert cs_dispersion > 0.005
    rank_corr = float(stats.spearmanr(np.mean(sig_ewma, axis=0), true_vol).statistic)
    assert rank_corr > 0.95

    # Edge cases: late initialization, valid_mask=False gaps, NaN entries in sigma & q_hat, and sub-floor clamping.
    floor = 1e-4
    lam = 0.90
    sig_edge = np.full((10, 5), 0.02, dtype=np.float64)
    vm_edge = np.ones((10, 5), dtype=bool)

    # Asset 0: late-initializing (invalid at t=0..2, valid from t=3 onward -> direct init to sigma[3, 0]).
    vm_edge[0:3, 0] = False
    sig_edge[0:3, 0] = 0.99
    sig_edge[3, 0] = 0.035
    sig_edge[4, 0] = 0.025

    # Asset 1: valid_mask=False gap at t=4..6 with spike/NaN values -> carries state from t=3 cleanly.
    sig_edge[0:4, 1] = 0.018
    vm_edge[4:7, 1] = False
    sig_edge[4, 1] = 9.99
    sig_edge[5, 1] = float("nan")
    sig_edge[6, 1] = float("inf")
    sig_edge[7, 1] = 0.028

    # Asset 2: unmasked NaN at t=5 -> carries state from t=4 without NaN propagation.
    sig_edge[:, 2] = 0.022
    sig_edge[5, 2] = float("nan")

    # Asset 3: never valid -> remains at sigma_floor across all bars.
    vm_edge[:, 3] = False
    sig_edge[:, 3] = float("nan")

    # Asset 4: sub-floor valid values -> clamped >= sigma_floor.
    sig_edge[:, 4] = 0.1 * floor

    ewma_edge = apply_causal_ewma_scale(sig_edge, ewma_lambda=lam, valid_mask=vm_edge, sigma_floor=floor)
    assert bool(np.all(np.isfinite(ewma_edge)))
    assert bool(np.all(ewma_edge >= floor))

    assert np.all(ewma_edge[0:3, 0] == floor)
    assert ewma_edge[3, 0] == pytest.approx(0.035, rel=0.0, abs=1e-15)
    assert ewma_edge[4, 0] == pytest.approx(lam * 0.035 + (1.0 - lam) * 0.025, rel=0.0, abs=1e-15)

    state_t3 = float(ewma_edge[3, 1])
    assert np.all(ewma_edge[4:7, 1] == state_t3)
    assert ewma_edge[7, 1] == pytest.approx(lam * state_t3 + (1.0 - lam) * 0.028, rel=0.0, abs=1e-15)

    assert ewma_edge[5, 2] == ewma_edge[4, 2]
    assert np.all(ewma_edge[:, 3] == floor)
    assert np.all(ewma_edge[:, 4] == floor)

    # Verify NaN in q_hat under quantile_spread carries forward prior EWMA state instead of decaying toward floor.
    q_nan = q_hat[:12, :4].copy()
    vm_q = np.ones((12, 4), dtype=bool)
    vm_q[0:3, 0] = False  # Late-initializing asset 0 inside extract_stage1_funnel_inputs
    q_nan[6, 1, 0, 0] = float("nan")  # Unmasked NaN in q_hat on asset 1 at t=6
    vm_q[7:9, 2] = False  # Masked gap on asset 2 at t=7..8

    s1_nan = Stage1Output(
        q_hat=torch.from_numpy(q_nan),
        sigma_h=torch.from_numpy(noisy_sig_h[:12, :4]),
        valid_mask=torch.from_numpy(vm_q),
    )
    _, sig_raw_nan, _ = extract_stage1_funnel_inputs(s1_nan, weights=w_fun, scale_ewma_lambda=0.0, sigma_floor=floor)
    _, sig_ewma_nan, _ = extract_stage1_funnel_inputs(s1_nan, weights=w_fun, scale_ewma_lambda=0.90, sigma_floor=floor)
    assert bool(np.all(np.isfinite(sig_ewma_nan)))
    assert bool(np.all(sig_ewma_nan >= floor))
    assert sig_ewma_nan[3, 0] == pytest.approx(float(sig_raw_nan[3, 0]), rel=0.0, abs=1e-15)
    assert sig_ewma_nan[6, 1] == sig_ewma_nan[5, 1]
    assert sig_ewma_nan[7, 2] == sig_ewma_nan[6, 2]
    assert sig_ewma_nan[8, 2] == sig_ewma_nan[6, 2]

    # Fast CLI smoke check recording scale_ewma_lambda=0.90 in both summary.json and stage2_report.json.
    rc = run_stage2_socp.main(
        [
            "--synthetic-smoke",
            "--scale-ewma-lambda",
            "0.90",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "ewma_cli",
        ]
    )
    assert rc == 0
    summary_payload = json.loads((tmp_path / "ewma_cli" / "summary.json").read_text(encoding="utf-8"))
    report_payload = json.loads((tmp_path / "ewma_cli" / "stage2_report.json").read_text(encoding="utf-8"))
    assert summary_payload["status"] == "ok"
    assert summary_payload["nan_detected"] is False
    assert summary_payload["metrics"]["scale_ewma_lambda"] == 0.90
    assert report_payload["config"]["scale_ewma_lambda"] == 0.90


def test_scale_ewma_config_validation() -> None:
    """Verify invalid scale_ewma_lambda values raise errors across config, mapping, and funnel extractors."""
    sigma_2d = np.full((6, 3), 0.02, dtype=np.float64)
    q_small = np.linspace(-0.03, 0.03, len(STAGE2_DEFAULT_QUANTILES), dtype=np.float64)
    q_arr = np.broadcast_to(q_small[None, None, None, :], (6, 3, 4, len(STAGE2_DEFAULT_QUANTILES))).copy()
    s1_small = Stage1Output(
        q_hat=torch.from_numpy(q_arr),
        sigma_h=torch.full((6, 3, 4), 0.02, dtype=torch.float64),
        valid_mask=torch.ones((6, 3), dtype=torch.bool),
    )
    w_fun = compute_trajectory_funnel_weights(4, beta=0.85)

    invalid_floats = (-0.01, -1.0, 1.0, 1.2, float("nan"), float("inf"), float("-inf"))
    for bad in invalid_floats:
        with pytest.raises(ValueError, match="scale_ewma_lambda"):
            Stage2Config(scale_ewma_lambda=bad)
        with pytest.raises(ValueError, match="scale_ewma_lambda"):
            Stage2Config.from_mapping({"scale_ewma_lambda": bad})
        with pytest.raises(ValueError, match="ewma_lambda"):
            apply_causal_ewma_scale(sigma_2d, ewma_lambda=bad)
        with pytest.raises(ValueError, match="scale_ewma_lambda"):
            extract_stage1_funnel_inputs(s1_small, weights=w_fun, scale_ewma_lambda=bad)

    for bad_bool in (True, False):
        with pytest.raises((TypeError, ValueError)):
            Stage2Config(scale_ewma_lambda=cast(Any, bad_bool))
        with pytest.raises((TypeError, ValueError)):
            Stage2Config.from_mapping({"scale_ewma_lambda": bad_bool})
        with pytest.raises((TypeError, ValueError)):
            apply_causal_ewma_scale(sigma_2d, ewma_lambda=cast(Any, bad_bool))
        with pytest.raises((TypeError, ValueError)):
            extract_stage1_funnel_inputs(s1_small, weights=w_fun, scale_ewma_lambda=cast(Any, bad_bool))

    for valid_lam in (0.0, 0.50, 0.90, 0.995):
        cfg = Stage2Config.from_mapping({"scale_ewma_lambda": valid_lam})
        assert cfg.scale_ewma_lambda == valid_lam
        assert cfg.to_dict()["scale_ewma_lambda"] == valid_lam
