"""Contract tests for Stage 2 OpenReview v2.2 remediations (B-2, B-4, M-2, M-3, M-6)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
import torch

from scripts.run_stage2_socp import main as run_stage2_socp_main
from src.stage1.contracts import Stage1Output
from src.stage2 import (
    STAGE2_DEFAULT_QUANTILES,
    PortfolioStepOutput,
    Stage2Config,
    _compute_causal_ewma20_vol,
    _compute_causal_gjr_garch_vol,
    extract_daily_simple_returns,
    ledoit_wolf_sharpe_bootstrap_pvalue,
    run_stage2_ablation_backtest,
    solve_historical_min_cvar_simplex,
    solve_min_variance_simplex,
    stitch_multifold_backtest_summaries,
)

pytestmark = pytest.mark.smoke

_STD_NORM = NormalDist()
_Z_GRID = np.asarray([_STD_NORM.inv_cdf(q) for q in STAGE2_DEFAULT_QUANTILES], dtype=np.float64)


def _build_synthetic_stage2_panel(
    *,
    n_assets: int,
    t_val2: int,
    t_test: int,
    horizon: int,
    seed: int = 42,
    n_true_factors: int = 6,
    r_daily_override: np.ndarray | None = None,
    sigma_floor: float = 1e-4,
) -> dict[str, Any]:
    """Build a strictly causal multi-factor synthetic Stage 1 -> Stage 2 panel."""
    rng = np.random.default_rng(seed)
    t_total = t_val2 + t_test
    t_raw = t_total + horizon + 2

    if r_daily_override is not None:
        r_daily = np.ascontiguousarray(r_daily_override, dtype=np.float64)
        assert r_daily.shape == (t_raw, n_assets)
        msg_vol_raw = np.abs(np.mean(r_daily, axis=1)) * 40.0
    else:
        factor_scales = np.linspace(0.014, 0.005, n_true_factors, dtype=np.float64)
        loadings = rng.normal(0.0, 0.65, size=(n_assets, n_true_factors))
        loadings[:, 0] = np.abs(loadings[:, 0]) + 0.45
        idio_vol = np.linspace(0.006, 0.024, num=n_assets, dtype=np.float64)
        asset_drift = rng.normal(0.0002, 0.0005, size=(n_assets,))

        regime = np.ones(t_raw, dtype=np.float64)
        msg_vol_raw = np.zeros(t_raw, dtype=np.float64)
        for t in range(1, t_raw):
            shock = float(rng.normal(0.0, 0.14))
            regime[t] = float(np.clip(0.90 * regime[t - 1] + 0.10 * math.exp(shock), 0.70, 1.95))
            msg_vol_raw[t] = float(max(0.0, 1.6 * (regime[t] - 1.0) + rng.normal(0.0, 0.30)))

        factors = rng.normal(0.0, 1.0, size=(t_raw, n_true_factors)) * (
            regime[:, None] * factor_scales[None, :]
        )
        eps = rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * (regime[:, None] * idio_vol[None, :])
        r_daily = asset_drift[None, :] + factors @ loadings.T + eps

    targets_all = np.zeros((t_total, n_assets, horizon), dtype=np.float64)
    for h_idx in range(horizon):
        if h_idx == 0:
            targets_all[:, :, 0] = r_daily[:t_total]
        else:
            targets_all[:, :, h_idx] = targets_all[:, :, h_idx - 1] + r_daily[h_idx : t_total + h_idx]

    ewma_var = np.zeros((t_total, n_assets), dtype=np.float64)
    cur_var = np.full(n_assets, 0.015 * 0.015, dtype=np.float64)
    for t in range(t_total):
        if t > 0:
            prev_r = r_daily[t - 1]
            cur_var = 0.92 * cur_var + 0.08 * (prev_r * prev_r)
        ewma_var[t] = np.maximum(cur_var, sigma_floor * sigma_floor)

    sig_1d = np.sqrt(ewma_var)
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)
    sigma_h_all = np.ascontiguousarray(sig_1d[:, :, None] * np.sqrt(h_steps)[None, None, :], dtype=np.float64)

    trailing_mom = np.zeros((t_total, n_assets), dtype=np.float64)
    for t in range(1, t_total):
        w0 = max(0, t - 5)
        trailing_mom[t] = 0.18 * np.mean(r_daily[w0:t], axis=0)
    mu_pred_all = trailing_mom[:, :, None] * h_steps[None, None, :]

    asym = rng.uniform(0.88, 1.16, size=(1, n_assets, 1, 1))
    offsets = sigma_h_all[:, :, :, None] * _Z_GRID[None, None, None, :]
    offsets = np.where(offsets < 0.0, offsets * asym, offsets / asym)
    q_hat_all = np.ascontiguousarray(mu_pred_all[:, :, :, None] + offsets, dtype=np.float64)
    valid_mask_all = np.ones((t_total, n_assets), dtype=bool)
    msg_vol_all = np.ascontiguousarray(msg_vol_raw[:t_total], dtype=np.float64)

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
    return {
        "r_daily": r_daily,
        "q_hat_all": q_hat_all,
        "sigma_h_all": sigma_h_all,
        "targets_all": targets_all,
        "valid_mask_all": valid_mask_all,
        "msg_vol_all": msg_vol_all,
        "val2_out": val2_out,
        "test_out": test_out,
        "val2_targets": targets_all[:t_val2].copy(),
        "test_targets": targets_all[t_val2:].copy(),
        "val2_sigma_panel": sigma_h_all[:t_val2].copy(),
        "test_sigma_panel": sigma_h_all[t_val2:].copy(),
        "val2_msg_vol": msg_vol_all[:t_val2].copy(),
        "test_msg_vol": msg_vol_all[t_val2:].copy(),
    }


def _find_portfolio_summary(
    portfolios: list[dict[str, Any]],
    strategy_name: str,
    cost_bps: float = 5.0,
) -> dict[str, Any]:
    for rec in portfolios:
        if rec["strategy_name"] == strategy_name and math.isclose(float(rec["cost_bps"]), cost_bps, abs_tol=1e-9):
            return rec
    raise KeyError(f"Missing portfolio summary for ({strategy_name!r}, {cost_bps})")


def test_b4_gjr_and_ewma20_risk_parity_bundle_invariance_and_causality() -> None:
    """Verify B-4 bundle invariance, asymmetric GJR vs EWMA20 response, and strict future-return causality."""
    n_assets, t_val2, t_test, h_len = 10, 60, 25, 5
    cfg = Stage2Config(
        horizon=h_len,
        rebalance_every=5,
        w_max=0.35,
        mean_mode="shrunk_mu",
        risk_scale_source="sigma_panel",
        n_factors=4,
        min_cov_samples=15,
        min_score_burnin=20,
        cost_bps_grid=(5.0,),
        bootstrap_reps=40,
        solver_max_iter=80,
        seed=101,
    )
    panel_a = _build_synthetic_stage2_panel(
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test,
        horizon=h_len,
        seed=101,
    )

    # Scenario B: identical realized targets/valid_mask, wildly mutated sigma_panel, sigma_h, and q_hat.
    rev_idx = np.arange(n_assets - 1, -1, -1)
    asset_ramp = np.linspace(0.25, 12.0, num=n_assets, dtype=np.float64)
    rank_bias = np.linspace(0.18, -0.18, num=n_assets, dtype=np.float64)

    q_mut = panel_a["q_hat_all"][:, rev_idx, :, :] * (50.0 * asset_ramp[None, :, None, None])
    q_mut = np.ascontiguousarray(q_mut + rank_bias[None, :, None, None], dtype=np.float64)
    sig_h_mut = np.ascontiguousarray(
        panel_a["sigma_h_all"][:, rev_idx, :] * (50.0 * asset_ramp[None, :, None]),
        dtype=np.float64,
    )
    sig_panel_mut = np.ascontiguousarray(
        panel_a["sigma_h_all"][:, rev_idx, :] * (35.0 * asset_ramp[None, ::-1, None]),
        dtype=np.float64,
    )

    val2_out_b = Stage1Output(
        q_hat=torch.from_numpy(q_mut[:t_val2]),
        sigma_h=torch.from_numpy(sig_h_mut[:t_val2]),
        valid_mask=panel_a["val2_out"].valid_mask.clone(),
    )
    test_out_b = Stage1Output(
        q_hat=torch.from_numpy(q_mut[t_val2:]),
        sigma_h=torch.from_numpy(sig_h_mut[t_val2:]),
        valid_mask=panel_a["test_out"].valid_mask.clone(),
    )

    res_a = run_stage2_ablation_backtest(
        panel_a["val2_out"],
        panel_a["test_out"],
        val2_targets=panel_a["val2_targets"],
        test_targets=panel_a["test_targets"],
        cfg=cfg,
        val2_sigma_panel=panel_a["val2_sigma_panel"],
        test_sigma_panel=panel_a["test_sigma_panel"],
        cal_levels=("Cal-3", "Cal-4", "Cal-5"),
        port_levels=("Port-1", "Port-3"),
        return_daily_paths=True,
    )
    res_b = run_stage2_ablation_backtest(
        val2_out_b,
        test_out_b,
        val2_targets=panel_a["val2_targets"],
        test_targets=panel_a["test_targets"],
        cfg=cfg,
        val2_sigma_panel=sig_panel_mut[:t_val2],
        test_sigma_panel=sig_panel_mut[t_val2:],
        cal_levels=("Cal-3", "Cal-4", "Cal-5"),
        port_levels=("Port-1", "Port-3"),
        return_daily_paths=True,
    )

    for rp_name in ("gjr_garch_risk_parity", "ewma20_risk_parity"):
        path_a = res_a["daily_paths"][(rp_name, 5.0)]
        path_b = res_b["daily_paths"][(rp_name, 5.0)]
        steps_a: list[PortfolioStepOutput] = path_a["step_outputs"]
        steps_b: list[PortfolioStepOutput] = path_b["step_outputs"]
        assert len(steps_a) == len(steps_b) > 0
        for sa, sb in zip(steps_a, steps_b, strict=True):
            np.testing.assert_allclose(sa.weights_simplex, sb.weights_simplex, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(sa.weights_risky, sb.weights_risky, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(path_a["net_returns"], path_b["net_returns"], rtol=0.0, atol=0.0)
        sum_a = _find_portfolio_summary(res_a["portfolios"], rp_name, 5.0)
        sum_b = _find_portfolio_summary(res_b["portfolios"], rp_name, 5.0)
        assert float(sum_a["net_sharpe"]) == float(sum_b["net_sharpe"])

    for neural_port in ("Port-1", "Port-3"):
        steps_na: list[PortfolioStepOutput] = res_a["daily_paths"][(neural_port, 5.0)]["step_outputs"]
        steps_nb: list[PortfolioStepOutput] = res_b["daily_paths"][(neural_port, 5.0)]["step_outputs"]
        max_w_diff = max(
            float(np.max(np.abs(sa.weights_simplex - sb.weights_simplex)))
            for sa, sb in zip(steps_na, steps_nb, strict=True)
        )
        assert max_w_diff > 1e-2

    # Asymmetric crash vs symmetric/positive shock panel: GJR reacts asymmetrically while EWMA20 is sign-symmetric.
    t_asym_v2, t_asym_te = 60, 10
    t_asym_tot = t_asym_v2 + t_asym_te
    base_series = np.full(t_asym_tot, 0.004, dtype=np.float64)
    base_series[1::2] = -0.004
    for t in range(0, t_asym_v2 - 2, 6):
        base_series[t] = -0.035
        base_series[t + 1] = 0.042  # High realized vol following negative return (leverage effect -> gamma > 0)
        base_series[t + 3] = 0.035
        base_series[t + 4] = 0.002  # Low realized vol following equal-size positive return

    rng_asym = np.random.default_rng(77)
    ret_asym = np.column_stack([base_series.copy(), base_series.copy(), rng_asym.normal(0.0, 0.015, size=t_asym_tot)])
    crash_bar = t_asym_v2 + 2
    ret_asym[crash_bar, 0] = -0.09  # Negative crash on asset 0
    ret_asym[crash_bar, 1] = +0.09  # Equal-magnitude positive shock on asset 1
    vm_asym = np.ones_like(ret_asym, dtype=bool)

    vol_gjr_asym = _compute_causal_gjr_garch_vol(ret_asym, vm_asym, test_start_idx=t_asym_v2)
    vol_ewma_asym = _compute_causal_ewma20_vol(ret_asym, vm_asym)
    assert float(abs(vol_ewma_asym[crash_bar + 1, 0] - vol_ewma_asym[crash_bar + 1, 1])) == 0.0
    assert float(vol_gjr_asym[crash_bar + 1, 0]) > float(vol_gjr_asym[crash_bar + 1, 1]) + 1e-3
    assert float(np.max(np.abs(vol_gjr_asym - vol_ewma_asym))) > 1e-3
    gjr_vs_ewma_w_diff = max(
        float(np.max(np.abs(sg.weights_simplex - se.weights_simplex)))
        for sg, se in zip(
            res_a["daily_paths"][("gjr_garch_risk_parity", 5.0)]["step_outputs"],
            res_a["daily_paths"][("ewma20_risk_parity", 5.0)]["step_outputs"],
            strict=True,
        )
    )
    assert gjr_vs_ewma_w_diff > 1e-4

    # Strict causality: corrupting daily_ret_all[t0:] / test_targets[(t0 - test_start_idx):] to 999.0 leaves <= t0 0.0 diff.
    test_start_idx = t_val2
    t0 = test_start_idx + 10
    daily_ret_clean = extract_daily_simple_returns(panel_a["targets_all"], panel_a["valid_mask_all"])
    daily_ret_corrupt = daily_ret_clean.copy()
    daily_ret_corrupt[t0:] = 999.0

    gjr_clean = _compute_causal_gjr_garch_vol(daily_ret_clean, panel_a["valid_mask_all"], test_start_idx)
    gjr_corrupt = _compute_causal_gjr_garch_vol(daily_ret_corrupt, panel_a["valid_mask_all"], test_start_idx)
    ewma_clean = _compute_causal_ewma20_vol(daily_ret_clean, panel_a["valid_mask_all"])
    ewma_corrupt = _compute_causal_ewma20_vol(daily_ret_corrupt, panel_a["valid_mask_all"])

    np.testing.assert_allclose(gjr_clean[: t0 + 1], gjr_corrupt[: t0 + 1], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ewma_clean[: t0 + 1], ewma_corrupt[: t0 + 1], rtol=0.0, atol=0.0)

    test_targets_corrupt = panel_a["test_targets"].copy()
    test_targets_corrupt[t0 - test_start_idx :] = 999.0
    res_corrupt = run_stage2_ablation_backtest(
        panel_a["val2_out"],
        panel_a["test_out"],
        val2_targets=panel_a["val2_targets"],
        test_targets=test_targets_corrupt,
        cfg=cfg,
        val2_sigma_panel=panel_a["val2_sigma_panel"],
        test_sigma_panel=panel_a["test_sigma_panel"],
        cal_levels=("Cal-3",),
        port_levels=("Port-1",),
        return_daily_paths=True,
    )
    for rp_name in ("gjr_garch_risk_parity", "ewma20_risk_parity"):
        clean_steps: list[PortfolioStepOutput] = res_a["daily_paths"][(rp_name, 5.0)]["step_outputs"]
        corrupt_steps: list[PortfolioStepOutput] = res_corrupt["daily_paths"][(rp_name, 5.0)]["step_outputs"]
        checked_le_t0 = 0
        for sc, sx in zip(clean_steps, corrupt_steps, strict=True):
            assert sc.step_idx == sx.step_idx
            if sc.step_idx <= t0:
                checked_le_t0 += 1
                np.testing.assert_allclose(sc.weights_simplex, sx.weights_simplex, rtol=0.0, atol=0.0)
                np.testing.assert_allclose(sc.weights_risky, sx.weights_risky, rtol=0.0, atol=0.0)
        assert checked_le_t0 >= 3


def test_m2_capped_classical_baselines_respect_w_max() -> None:
    """Verify M-2 capped Min-Var & Min-CVaR enforce w_max=0.08 (N_eff >= 12.5) and populate LW p-values."""
    n_assets, t_val2, t_test, h_len = 25, 110, 30, 5
    w_max = 0.08
    min_n_eff = 1.0 / w_max  # 12.5
    t_raw = t_val2 + t_test + h_len + 2

    rng = np.random.default_rng(202)
    r_daily = np.zeros((t_raw, n_assets), dtype=np.float64)
    # Asset 0: 5x lower volatility (0.005 vs 0.025) and 5x smaller downside tail losses than assets 1..24.
    r_daily[:, 0] = rng.normal(0.0004, 0.005, size=t_raw)
    common_mkt = rng.normal(-0.0002, 0.020, size=(t_raw, 1))
    crash_mask = (np.arange(t_raw) % 14 == 7).astype(np.float64)[:, None]
    idio_risky = rng.normal(0.0, 0.015, size=(t_raw, n_assets - 1))
    r_daily[:, 1:] = common_mkt + idio_risky - 0.045 * crash_mask

    panel_f1 = _build_synthetic_stage2_panel(
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test,
        horizon=h_len,
        seed=202,
        r_daily_override=r_daily,
    )
    cfg = Stage2Config(
        horizon=h_len,
        rebalance_every=5,
        w_max=w_max,
        n_factors=5,
        min_cov_samples=20,
        min_score_burnin=25,
        cost_bps_grid=(5.0,),
        bootstrap_reps=60,
        solver_max_iter=80,
        seed=202,
    )

    res_f1 = run_stage2_ablation_backtest(
        panel_f1["val2_out"],
        panel_f1["test_out"],
        val2_targets=panel_f1["val2_targets"],
        test_targets=panel_f1["test_targets"],
        cfg=cfg,
        val2_sigma_panel=panel_f1["val2_sigma_panel"],
        test_sigma_panel=panel_f1["test_sigma_panel"],
        cal_levels=("Cal-4", "Cal-5"),
        port_levels=("Port-3", "Port-4"),
        return_daily_paths=True,
    )

    for uncapped_name in ("ledoit_wolf_min_var", "hist_min_cvar"):
        sum_unc = _find_portfolio_summary(res_f1["portfolios"], uncapped_name, 5.0)
        steps_unc: list[PortfolioStepOutput] = res_f1["daily_paths"][(uncapped_name, 5.0)]["step_outputs"]
        assert float(sum_unc["avg_n_eff"]) < 6.0
        for st in steps_unc:
            assert float(np.max(st.weights_simplex)) > 0.35

    for capped_name in ("ledoit_wolf_min_var_capped", "hist_min_cvar_capped"):
        sum_cap = _find_portfolio_summary(res_f1["portfolios"], capped_name, 5.0)
        steps_cap: list[PortfolioStepOutput] = res_f1["daily_paths"][(capped_name, 5.0)]["step_outputs"]
        assert len(steps_cap) > 0
        assert float(sum_cap["avg_n_eff"]) >= min_n_eff - 1e-6
        for st in steps_cap:
            w = st.weights_simplex
            assert bool(np.all(w >= -1e-12))
            assert bool(np.all(w <= w_max + 1e-9))
            assert abs(float(np.sum(w)) - 1.0) < 1e-9
            assert float(st.n_eff) >= min_n_eff - 1e-6

    # Direct solver contract & edge-case checks.
    cov_sample = np.cov(r_daily[:90], rowvar=False)
    ret_sample = r_daily[:90]
    np.testing.assert_allclose(
        solve_min_variance_simplex(cov_sample),
        solve_min_variance_simplex(cov_sample, w_max=1.0),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        solve_historical_min_cvar_simplex(ret_sample),
        solve_historical_min_cvar_simplex(ret_sample, w_max=1.0),
        rtol=0.0,
        atol=0.0,
    )

    # When w_max * m < 1.0, effective cap clamps cleanly to uniform 1 / m on active assets.
    active_sub = np.zeros(n_assets, dtype=bool)
    active_sub[:4] = True
    expected_unif = np.zeros(n_assets, dtype=np.float64)
    expected_unif[:4] = 0.25
    np.testing.assert_allclose(
        solve_min_variance_simplex(cov_sample, active_mask=active_sub, w_max=0.10),
        expected_unif,
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        solve_historical_min_cvar_simplex(ret_sample, active_mask=active_sub, w_max=0.10),
        expected_unif,
        rtol=0.0,
        atol=1e-15,
    )

    for invalid_w_max in (0.0, -0.25, 1.05, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="w_max"):
            solve_min_variance_simplex(cov_sample, w_max=invalid_w_max)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="w_max"):
            solve_historical_min_cvar_simplex(ret_sample, w_max=invalid_w_max)  # type: ignore[arg-type]

    # Single-fold and 2-fold stitched lw_pval_vs_lw_minvar_capped validation in (0.0, 1.0].
    for rec in res_f1["portfolios"]:
        pval_1 = float(rec["lw_pval_vs_lw_minvar_capped"])
        assert math.isfinite(pval_1) and 0.0 < pval_1 <= 1.0

    r_daily_f2 = np.roll(r_daily, shift=-17, axis=0)
    panel_f2 = _build_synthetic_stage2_panel(
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test,
        horizon=h_len,
        seed=203,
        r_daily_override=r_daily_f2,
    )
    res_f2 = run_stage2_ablation_backtest(
        panel_f2["val2_out"],
        panel_f2["test_out"],
        val2_targets=panel_f2["val2_targets"],
        test_targets=panel_f2["test_targets"],
        cfg=cfg,
        val2_sigma_panel=panel_f2["val2_sigma_panel"],
        test_sigma_panel=panel_f2["test_sigma_panel"],
        cal_levels=("Cal-4", "Cal-5"),
        port_levels=("Port-3", "Port-4"),
        initial_state=res_f1["terminal_state"],
        return_daily_paths=True,
    )
    _, stitched_ports, _ = stitch_multifold_backtest_summaries([res_f1, res_f2], cfg=cfg)
    assert len(stitched_ports) == len(res_f1["portfolios"])
    for rec in stitched_ports:
        pval_st = float(rec["lw_pval_vs_lw_minvar_capped"])
        assert math.isfinite(pval_st) and 0.0 < pval_st <= 1.0
    self_rec = _find_portfolio_summary(stitched_ports, "ledoit_wolf_min_var_capped", 5.0)
    assert float(self_rec["lw_pval_vs_lw_minvar_capped"]) == 1.0


def test_m3_studentized_ledoit_wolf_bootstrap_calibration() -> None:
    """Verify M-3 studentized Ledoit-Wolf (2008, Sec. 3.2) circular block bootstrap calibration & determinism."""
    rng = np.random.default_rng(303)

    # (a) Identical streams -> delta == 0.0 and pval == 1.0.
    s_ident = rng.normal(0.0005, 0.012, size=200)
    delta_id, pval_id = ledoit_wolf_sharpe_bootstrap_pvalue(s_ident, s_ident.copy(), block_len=10, n_boot=250, seed=42)
    assert delta_id == 0.0
    assert pval_id == 1.0

    # (b) Strong true Sharpe gap (T = 400, SR_A ~ +2.5 vs SR_B ~ 0.0) -> pval < 0.02.
    t_gap = 400
    common = rng.normal(0.0, 0.008, size=t_gap)
    ret_b = common + rng.normal(0.0, 0.006, size=t_gap)
    ret_b = ret_b - float(np.mean(ret_b))  # Exact 0.0 sample Sharpe on B (vol ~ 0.01)
    vol_b = float(np.std(ret_b, ddof=1))
    noise_a = rng.normal(0.0, 0.006, size=t_gap)
    raw_a = common + noise_a
    raw_a = (raw_a - float(np.mean(raw_a))) * (vol_b / float(np.std(raw_a, ddof=1)))
    ret_a = raw_a + (2.5 / math.sqrt(252.0)) * vol_b  # Annualized SR_A = +2.5 vs SR_B = 0.0
    delta_gap, pval_gap = ledoit_wolf_sharpe_bootstrap_pvalue(ret_a, ret_b, block_len=10, n_boot=499, seed=42)
    assert math.isclose(delta_gap, 2.5, rel_tol=1e-6)
    assert pval_gap < 0.02

    # (c) Null correlated AR(1) Gaussian trials (40 draws, phi = 0.25, rho = 0.6, T = 250, block_len = 10, n_boot = 199).
    n_trials = 40
    t_null = 250
    phi = 0.25
    rho = 0.60
    chol_corr = np.array([[1.0, 0.0], [rho, math.sqrt(1.0 - rho * rho)]], dtype=np.float64)
    innov_scale = 0.01 * math.sqrt(1.0 - phi * phi)
    null_pvals = np.empty(n_trials, dtype=np.float64)

    for trial_idx in range(n_trials):
        z_init = rng.normal(0.0, 0.01, size=2) @ chol_corr.T
        z_innov = (rng.normal(0.0, innov_scale, size=(t_null, 2))) @ chol_corr.T
        x = np.empty((t_null, 2), dtype=np.float64)
        x[0] = z_init
        for t in range(1, t_null):
            x[t] = phi * x[t - 1] + z_innov[t]
        _, pv = ledoit_wolf_sharpe_bootstrap_pvalue(
            x[:, 0],
            x[:, 1],
            block_len=10,
            n_boot=199,
            seed=1000 + trial_idx,
        )
        null_pvals[trial_idx] = pv

    mean_p = float(np.mean(null_pvals))
    std_p = float(np.std(null_pvals))
    false_rej_05 = float(np.mean(null_pvals < 0.05))
    assert 0.30 <= mean_p <= 0.70
    assert false_rej_05 <= 0.15
    assert std_p > 0.15

    # (d) Exact seed determinism (seed=42) and short-series safety (T = 8, block_len = 10 -> K >= 2).
    d_det1, p_det1 = ledoit_wolf_sharpe_bootstrap_pvalue(ret_a[:120], ret_b[:120], block_len=10, n_boot=250, seed=42)
    d_det2, p_det2 = ledoit_wolf_sharpe_bootstrap_pvalue(ret_a[:120], ret_b[:120], block_len=10, n_boot=250, seed=42)
    assert d_det1 == d_det2
    assert p_det1 == p_det2

    short_a = rng.normal(0.002, 0.015, size=8)
    short_b = rng.normal(-0.001, 0.014, size=8)
    d_short, p_short = ledoit_wolf_sharpe_bootstrap_pvalue(short_a, short_b, block_len=10, n_boot=99, seed=42)
    assert math.isfinite(d_short)
    assert math.isfinite(p_short) and 0.0 < p_short <= 1.0


def test_b2_port5_lora_active_woodbury_factors_and_k_sensitivity() -> None:
    """Verify B-2 active Woodbury factors in Val-2_lora, K=5 vs K=10 sensitivity in risk_only, and causality."""
    n_assets, t_val2, t_test, h_len, h_reb = 28, 104, 30, 10, 10
    panel = _build_synthetic_stage2_panel(
        n_assets=n_assets,
        t_val2=t_val2,
        t_test=t_test,
        horizon=h_len,
        seed=404,
        n_true_factors=12,
    )

    base_kwargs: dict[str, Any] = {
        "purge_bars": 9,
        "embargo_bars": 14,
        "horizon": h_len,
        "rebalance_every": h_reb,
        "mean_mode": "risk_only",
        "enable_port5_lora": True,
        "lora_epochs": 2,
        "cost_bps_grid": (5.0,),
        "bootstrap_reps": 30,
        "solver_max_iter": 80,
        "seed": 404,
    }
    cfg_k5 = Stage2Config(n_factors=5, **base_kwargs)
    cfg_k10 = Stage2Config(n_factors=10, **base_kwargs)
    assert math.isclose(cfg_k5.lora_val2_frac, 0.65, rel_tol=0.0, abs_tol=1e-12)

    res_k5 = run_stage2_ablation_backtest(
        panel["val2_out"],
        panel["test_out"],
        val2_targets=panel["val2_targets"],
        test_targets=panel["test_targets"],
        cfg=cfg_k5,
        cal_levels=("Cal-5",),
        port_levels=("Port-5",),
        include_baselines=False,
    )
    res_k10 = run_stage2_ablation_backtest(
        panel["val2_out"],
        panel["test_out"],
        val2_targets=panel["val2_targets"],
        test_targets=panel["test_targets"],
        cfg=cfg_k10,
        cal_levels=("Cal-5",),
        port_levels=("Port-5",),
        include_baselines=False,
    )

    lora_k5 = res_k5["lora_summary"]
    lora_k10 = res_k10["lora_summary"]
    assert lora_k5 is not None and lora_k10 is not None

    # (a)-(c) Active Woodbury factor matrices on 100% of Val-2_lora optimization steps.
    n_steps_k5 = int(lora_k5["n_steps"])
    n_steps_k10 = int(lora_k10["n_steps"])
    assert n_steps_k5 >= 10
    assert n_steps_k10 >= 10
    assert n_steps_k5 == 16
    assert n_steps_k10 == 12
    assert int(lora_k5["n_factor_active_steps"]) == n_steps_k5
    assert int(lora_k10["n_factor_active_steps"]) == n_steps_k10
    assert float(lora_k5["mean_b_std_fro_norm"]) > 0.0
    assert float(lora_k10["mean_b_std_fro_norm"]) > 0.0

    # (d) K = 5 vs K = 10 produce strictly distinct gradients & adapter updates even in risk_only mode.
    g5 = float(lora_k5["grad_norm_step0"])
    g10 = float(lora_k10["grad_norm_step0"])
    d5 = float(lora_k5["delta_w_fro_norm"])
    d10 = float(lora_k10["delta_w_fro_norm"])
    assert g5 > 0.0 and g10 > 0.0
    assert d5 > 0.0 and d10 > 0.0
    assert abs(g5 - g10) > 1e-8
    assert abs(d5 - d10) > 1e-7

    # (e) Strict causality firewall: corrupting everything after n_lora_bars + purge_bars (covering Val-2_cal & Test).
    n_lora_bars = int(lora_k10["n_lora_bars"])
    cal_warmup_start_idx = int(lora_k10["cal_warmup_start_idx"])
    firewall_idx = n_lora_bars + cfg_k10.purge_bars
    assert firewall_idx <= cal_warmup_start_idx

    v2_q_corrupt = panel["q_hat_all"][:t_val2].copy()
    v2_sig_corrupt = panel["sigma_h_all"][:t_val2].copy()
    v2_y_corrupt = panel["val2_targets"].copy()
    v2_q_corrupt[firewall_idx:] = 999.0
    v2_sig_corrupt[firewall_idx:] = 999.0
    v2_y_corrupt[firewall_idx:] = 999.0

    te_q_corrupt = np.full_like(panel["q_hat_all"][t_val2:], 999.0)
    te_sig_corrupt = np.full_like(panel["sigma_h_all"][t_val2:], 999.0)
    te_y_corrupt = np.full_like(panel["test_targets"], 999.0)

    val2_out_corrupt = Stage1Output(
        q_hat=torch.from_numpy(v2_q_corrupt),
        sigma_h=torch.from_numpy(v2_sig_corrupt),
        valid_mask=panel["val2_out"].valid_mask.clone(),
    )
    test_out_corrupt = Stage1Output(
        q_hat=torch.from_numpy(te_q_corrupt),
        sigma_h=torch.from_numpy(te_sig_corrupt),
        valid_mask=panel["test_out"].valid_mask.clone(),
    )

    res_k10_corrupt = run_stage2_ablation_backtest(
        val2_out_corrupt,
        test_out_corrupt,
        val2_targets=v2_y_corrupt,
        test_targets=te_y_corrupt,
        cfg=cfg_k10,
        cal_levels=("Cal-5",),
        port_levels=("Port-5",),
        include_baselines=False,
    )
    lora_corrupt = res_k10_corrupt["lora_summary"]
    assert lora_corrupt is not None
    for metric_key in (
        "grad_norm_step0",
        "initial_loss",
        "final_loss",
        "delta_w_fro_norm",
        "mean_b_std_fro_norm",
        "n_steps",
        "n_factor_active_steps",
    ):
        assert float(lora_k10[metric_key]) == float(lora_corrupt[metric_key])


def test_m6_port4_decomposition_and_cli_flat_summary_metrics(tmp_path: Path) -> None:
    """Verify M-6 Port-3b/Port-3c single-factor decomposition and CLI flat summary.json metrics."""
    default_cfg = Stage2Config()
    assert default_cfg.include_port4_decomp is False

    panel = _build_synthetic_stage2_panel(
        n_assets=12,
        t_val2=65,
        t_test=25,
        horizon=6,
        seed=505,
    )
    common_cfg_kwargs: dict[str, Any] = {
        "horizon": 6,
        "rebalance_every": 5,
        "w_max": 0.25,
        "n_factors": 4,
        "min_cov_samples": 15,
        "min_score_burnin": 20,
        "tau_risk": 0.004,
        "projected_tau_risk": 0.004,
        "cost_bps_grid": (5.0,),
        "bootstrap_reps": 30,
        "solver_max_iter": 80,
        "seed": 505,
    }

    res_no_decomp = run_stage2_ablation_backtest(
        panel["val2_out"],
        panel["test_out"],
        val2_targets=panel["val2_targets"],
        test_targets=panel["test_targets"],
        cfg=Stage2Config(include_port4_decomp=False, **common_cfg_kwargs),
        cal_levels=("Cal-4", "Cal-5"),
        port_levels=("Port-3", "Port-4"),
        include_baselines=False,
    )
    names_no_decomp = [str(p["strategy_name"]) for p in res_no_decomp["portfolios"]]
    assert "Port-3b_funnel" not in names_no_decomp
    assert "Port-3c_funnel_cal5" not in names_no_decomp
    assert names_no_decomp == ["Port-3", "Port-4"]

    res_decomp = run_stage2_ablation_backtest(
        panel["val2_out"],
        panel["test_out"],
        val2_targets=panel["val2_targets"],
        test_targets=panel["test_targets"],
        cfg=Stage2Config(include_port4_decomp=True, **common_cfg_kwargs),
        cal_levels=("Cal-4", "Cal-5"),
        port_levels=("Port-3", "Port-4"),
        include_baselines=False,
    )
    names_decomp = [str(p["strategy_name"]) for p in res_decomp["portfolios"]]
    assert names_decomp == ["Port-3", "Port-3b_funnel", "Port-3c_funnel_cal5", "Port-4"]

    rec_3b = _find_portfolio_summary(res_decomp["portfolios"], "Port-3b_funnel", 5.0)
    rec_3c = _find_portfolio_summary(res_decomp["portfolios"], "Port-3c_funnel_cal5", 5.0)
    rec_4 = _find_portfolio_summary(res_decomp["portfolios"], "Port-4", 5.0)

    assert rec_3b["cal_level"] == "Cal-4"
    assert rec_3c["cal_level"] == "Cal-5"
    assert rec_4["cal_level"] == "Cal-5"
    assert math.isclose(float(rec_3b["avg_leverage_c"]), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(rec_3c["avg_leverage_c"]), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert float(rec_4["avg_leverage_c"]) < 1.0 - 1e-3

    # CLI integration check with --synthetic-smoke --include-port4-decomp --enable-port5-lora.
    rc = run_stage2_socp_main(
        [
            "--synthetic-smoke",
            "--include-port4-decomp",
            "--enable-port5-lora",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "or_v22_cli",
        ]
    )
    assert rc == 0

    summary_path = tmp_path / "or_v22_cli" / "summary.json"
    assert summary_path.is_file()
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_payload["status"] == "ok"
    metrics = summary_payload["metrics"]

    required_keys = (
        "port0_5bps_net_sharpe",
        "port1_5bps_net_sharpe",
        "port2_5bps_net_sharpe",
        "port3_5bps_net_sharpe",
        "port3b_funnel_5bps_net_sharpe",
        "port3c_funnel_cal5_5bps_net_sharpe",
        "port4_5bps_net_sharpe",
        "port5_5bps_net_sharpe",
        "ewma20_risk_parity_5bps_net_sharpe",
        "gjr_garch_risk_parity_5bps_net_sharpe",
        "ledoit_wolf_min_var_capped_5bps_net_sharpe",
        "hist_min_cvar_capped_5bps_net_sharpe",
        "lora_n_steps",
        "lora_n_factor_active_steps",
        "lora_mean_b_std_fro_norm",
    )
    for key in required_keys:
        assert key in metrics, f"Missing required flat metric key {key!r}"
        assert math.isfinite(float(metrics[key]))

    assert int(metrics["lora_n_steps"]) >= 10
    assert int(metrics["lora_n_factor_active_steps"]) == int(metrics["lora_n_steps"])
    assert float(metrics["lora_mean_b_std_fro_norm"]) > 0.0
