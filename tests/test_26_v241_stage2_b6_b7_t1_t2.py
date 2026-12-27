"""Unit tests for Wave A slice 3: B5-Stage2, B6 (T+1 delisting), B7 (one-sided candidate-only RW/DSR), T1 (Downside-ES), T2 (event-gated EWMA)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy import stats  # type: ignore[import-untyped]

from scripts import run_stage2_socp
from src.stage1.contracts import Stage1Output
from src.stage2.backtest import (
    _apply_multiplicity_metrics,
    _RebalanceDecision,
    _simulate_daily_mtm_with_terminal,
    compute_dsr_and_mintrl,
    romano_wolf_stepdown_pairs,
    romano_wolf_stepdown_pvalues,
    run_stage2_ablation_backtest,
)
from src.stage2.contracts import STAGE2_DEFAULT_QUANTILES, Stage2Config
from src.stage2.covariance import (
    apply_causal_ewma_scale,
    apply_event_gated_ewma_scale,
    compute_downside_es_scale,
    compute_quantile_spread_scale,
    compute_trajectory_funnel_weights,
    extract_stage1_funnel_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_track4_extractor() -> Any:
    path = REPO_ROOT / "paper" / "scripts" / "extract_track4_numbers.py"
    spec = importlib.util.spec_from_file_location("extract_track4_numbers_w3", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_report(run_id: str, strats: dict[str, np.ndarray], cost_bps: float = 5.0) -> dict[str, Any]:
    rows = []
    for sname, ret in strats.items():
        sd = float(np.std(ret, ddof=1))
        sr = math.sqrt(252.0) * float(np.mean(ret)) / sd if sd > 1e-12 else 0.0
        rows.append(
            {
                "strategy_name": sname,
                "cal_level": "Cal-4",
                "cost_bps": float(cost_bps),
                "net_annual_return": float(np.mean(ret) * 252.0),
                "net_annual_vol": float(sd * math.sqrt(252.0)),
                "net_sharpe": float(sr),
                "sortino": float(sr),
                "max_drawdown": 0.10,
                "calmar": 1.0,
                "var_5pct": 0.015,
                "cvar_5pct": 0.022,
                "avg_one_way_turnover": 0.05,
                "avg_n_eff": 20.0,
                "avg_leverage_c": 1.0,
                "joint_coverage": 0.90,
                "portfolio_bound_coverage": 0.91,
                "avg_radius": 5.0,
                "avg_solver_ms": 5.0,
                "lw_pval_vs_ew": 0.5,
                "lw_pval_vs_lw_minvar": 0.5,
                "lw_pval_vs_lw_minvar_capped": 0.5,
            }
        )
    return {
        "run_id": run_id,
        "calibration_ladder": {"Cal-4": {"joint_coverage": 0.90, "portfolio_bound_coverage": 0.91, "avg_radius": 5.0}},
        "portfolios": rows,
        "folds": {
            "fold_1_2021": {"portfolios": rows},
            "fold_2_2022": {"portfolios": rows},
            "fold_3_2023": {"portfolios": rows},
        },
    }


def _make_normal_qhat(
    mu: float,
    sigma: float,
    *,
    t_len: int = 4,
    n_assets: int = 3,
    horizon: int = 2,
    quantiles: tuple[float, ...] = STAGE2_DEFAULT_QUANTILES,
) -> np.ndarray:
    z = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)
    return np.broadcast_to(mu + sigma * z[None, None, None, :], (t_len, n_assets, horizon, len(quantiles))).copy()


# ---------------------------------------------------------------------------
# B5-Stage2: target_valid_mask[:, :, 0] & msg_count/day_has_news extraction
# ---------------------------------------------------------------------------


def test_b5_load_fold_inputs_target_valid_mask_and_msg_count(tmp_path: Path) -> None:
    cfg = Stage2Config()
    t_v2, t_te, n_assets, h_len, q_len = 8, 6, 4, 3, len(STAGE2_DEFAULT_QUANTILES)
    v2_q = torch.zeros((t_v2, n_assets, h_len, q_len), dtype=torch.float64)
    te_q = torch.zeros((t_te, n_assets, h_len, q_len), dtype=torch.float64)
    v2_y = torch.zeros((t_v2, n_assets, h_len), dtype=torch.float64)
    te_y = torch.zeros((t_te, n_assets, h_len), dtype=torch.float64)
    v2_vm = torch.ones((t_v2, n_assets), dtype=torch.bool)
    te_vm = torch.ones((t_te, n_assets), dtype=torch.bool)

    # Mark asset 1 at bar 2 as zero-filled invalid target in target_valid_mask[:, :, 0]
    te_tvm = torch.ones((t_te, n_assets, h_len), dtype=torch.bool)
    te_tvm[2, 1, 0] = False
    v2_mc = torch.zeros((t_v2, n_assets), dtype=torch.int64)
    te_mc = torch.zeros((t_te, n_assets), dtype=torch.int64)
    te_mc[3, 2] = 5

    fold_dir = tmp_path / "fold_b5"
    fold_dir.mkdir()
    torch.save(
        {
            "preds": v2_q,
            "targets": v2_y,
            "valid_mask": v2_vm,
            "msg_count": v2_mc,
        },
        fold_dir / "val2_predictions.pt",
    )
    torch.save(
        {
            "preds": te_q,
            "targets": te_y,
            "valid_mask": te_vm,
            "target_valid_mask": te_tvm,
            "msg_count": te_mc,
        },
        fold_dir / "test_predictions.pt",
    )

    loaded = run_stage2_socp._load_fold_inputs(fold_dir, cfg)
    assert loaded["te_fin_1d"].shape == (t_te, n_assets)
    assert bool(loaded["te_fin_1d"][2, 1]) is False
    assert bool(loaded["te_fin_1d"][2, 0]) is True
    np.testing.assert_array_equal(loaded["test_msg_count"], te_mc.numpy())
    assert loaded["val2_msg_count"].shape == (t_v2, n_assets)

    # Legacy bundle fallback without target_valid_mask / msg_count, using day_has_news in a separate test dir
    legacy_dir = tmp_path / "fold_legacy"
    legacy_dir.mkdir()
    te_y_leg = te_y.clone()
    te_y_leg[1, 0, 0] = float("nan")
    te_vm_leg = te_vm.clone()
    te_vm_leg[4, 3] = False
    torch.save(
        {"preds": v2_q, "targets": v2_y, "valid_mask": v2_vm, "day_has_news": (v2_mc > 0)},
        legacy_dir / "val2_predictions.pt",
    )
    torch.save(
        {"preds": te_q, "targets": te_y_leg, "valid_mask": te_vm_leg, "day_has_news": (te_mc > 0)},
        legacy_dir / "test_predictions.pt",
    )
    loaded_leg = run_stage2_socp._load_fold_inputs(legacy_dir, cfg)
    assert loaded_leg["test_target_valid_mask"] is None
    assert bool(loaded_leg["te_fin_1d"][1, 0]) is False
    assert bool(loaded_leg["te_fin_1d"][4, 3]) is False
    assert bool(loaded_leg["te_fin_1d"][2, 1]) is True
    assert float(loaded_leg["test_msg_count"][3, 2]) == 1.0


def test_b5_backtest_uses_target_valid_mask_for_terminal_haircut_bar() -> None:
    """When target_valid_mask marks last_valid as invalid on a zero-filled target, haircut applies at last_valid."""
    t_v2, t_te, n_assets, h_len = 40, 12, 6, 3
    rng = np.random.default_rng(101)
    q_all = _make_normal_qhat(0.0, 0.015, t_len=t_v2 + t_te, n_assets=n_assets, horizon=h_len)
    sig_all = np.full((t_v2 + t_te, n_assets, h_len), 0.015, dtype=np.float64)
    y_all = rng.normal(0.0, 0.005, size=(t_v2 + t_te, n_assets, h_len))
    vm_v2 = np.ones((t_v2, n_assets), dtype=bool)
    vm_te = np.ones((t_te, n_assets), dtype=bool)
    # Asset 0 permanently exits at bar 6 (last_valid = 5), target[5, 0, 0] is finite 0.0 but masked invalid
    vm_te[6:, 0] = False
    y_all[t_v2 + 5, 0, 0] = 0.0
    tvm_te = np.ones((t_te, n_assets, h_len), dtype=bool)
    tvm_te[5, 0, 0] = False

    cfg = Stage2Config(
        min_cov_samples=5,
        min_score_burnin=5,
        cal_window=20,
        purge_bars=1,
        embargo_bars=1,
        horizon=h_len,
        rebalance_every=3,
        n_factors=2,
        bootstrap_reps=20,
        cost_bps_grid=(0.0,),
        delisting_haircut=-0.30,
    )
    res = run_stage2_ablation_backtest(
        Stage1Output(torch.from_numpy(q_all[:t_v2]), torch.from_numpy(sig_all[:t_v2]), torch.from_numpy(vm_v2)),
        Stage1Output(torch.from_numpy(q_all[t_v2:]), torch.from_numpy(sig_all[t_v2:]), torch.from_numpy(vm_te)),
        val2_targets=y_all[:t_v2],
        test_targets=y_all[t_v2:],
        test_target_valid_mask=tvm_te,
        cfg=cfg,
        cal_levels=("Cal-3",),
        port_levels=("Port-1",),
        include_baselines=True,
    )
    ev0 = [ev for ev in res["delisting_events"] if ev["asset_idx"] == 0]
    assert len(ev0) == 1
    assert ev0[0]["exit_bar"] == 6
    assert ev0[0]["applied_bar"] == 5
    assert ev0[0]["haircut"] == pytest.approx(-0.30)


# ---------------------------------------------------------------------------
# B6: T+1 execution_lag_bars == 1 delisting settlement parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("haircut", (-0.30, -0.55, 0.0))
def test_b6_t1_delisting_settlement_parity(haircut: float) -> None:
    """Exiting a held asset right on its delisting bar under T+1 must settle the haircut identically to T+0."""
    n_assets = 2
    t_test = 6
    ret = np.zeros((t_test, n_assets), dtype=np.float64)
    # Asset 1 delists at exit_bar=3 with applied_bar=3
    ret[3, 1] = haircut
    delist_events = [{"asset_idx": 1, "ticker": "DEAD", "exit_bar": 3, "applied_bar": 3, "haircut": haircut}]

    w_both = np.array([0.5, 0.5], dtype=np.float64)
    w_exit = np.array([1.0, 0.0], dtype=np.float64)

    def _dec(step_idx: int, w: np.ndarray) -> _RebalanceDecision:
        return _RebalanceDecision(
            step_idx=step_idx,
            weights_simplex=w,
            leverage_c=1.0,
            radius=1.0,
            alpha_t=0.1,
            expected_return=0.0,
            ellipsoid_sigma=0.01,
            worst_case_loss=0.01,
            solver_ms=0.0,
            covered_joint=True,
            covered_portfolio_bound=True,
        )

    # T+0: rebalance at bar 0 into [0.5, 0.5], exit asset 1 right on exit_bar=3
    r_t0, _, _, _ = _simulate_daily_mtm_with_terminal(
        [_dec(0, w_both), _dec(3, w_exit)],
        ret,
        test_start_idx=0,
        rebalance_every=3,
        cost_bps=0.0,
        risk_free_annual=0.0,
        execution_lag_bars=0,
        delisting_events=delist_events,
    )
    # T+1: decision at bar 2 executes at exec_start=3 (right on exit_bar=3!)
    r_t1, _, _, _ = _simulate_daily_mtm_with_terminal(
        [_dec(0, w_both), _dec(2, w_exit)],
        ret,
        test_start_idx=0,
        rebalance_every=3,
        cost_bps=0.0,
        risk_free_annual=0.0,
        execution_lag_bars=1,
        delisting_events=delist_events,
    )
    expected_loss = 0.5 * haircut  # e.g. -0.15 for -0.30 haircut
    assert r_t0[3] == pytest.approx(expected_loss, abs=1e-12)
    assert r_t1[3] == pytest.approx(expected_loss, abs=1e-12)

    # No double counting when asset 1 is STILL held (w_risky_t[1] > 0) at exec_start=3
    r_t1_keep, _, _, _ = _simulate_daily_mtm_with_terminal(
        [_dec(0, w_both), _dec(2, w_both)],
        ret,
        test_start_idx=0,
        rebalance_every=3,
        cost_bps=0.0,
        risk_free_annual=0.0,
        execution_lag_bars=1,
        delisting_events=delist_events,
    )
    assert r_t1_keep[3] == pytest.approx(expected_loss, abs=1e-12)


# ---------------------------------------------------------------------------
# B7-Stage2: one-sided candidate-only Port-* Romano-Wolf & DSR n_trials
# ---------------------------------------------------------------------------


def test_b7_one_sided_romano_wolf_and_paired_pairs() -> None:
    rng = np.random.default_rng(2026)
    t_len = 500
    ref = rng.normal(0.0001, 0.010, size=t_len)
    pos_strong = ref * 0.9 + 0.0025 + rng.normal(0.0, 0.003, size=t_len)
    neg_strong = ref * 0.9 - 0.0025 + rng.normal(0.0, 0.003, size=t_len)
    null_c = ref + rng.normal(0.0, 0.003, size=t_len)

    rw_one = romano_wolf_stepdown_pvalues(
        {"pos": pos_strong, "neg": neg_strong, "null": null_c},
        ref,
        block_len=10,
        n_boot=500,
        seed=42,
        alternative="greater",
    )
    rw_two = romano_wolf_stepdown_pvalues(
        {"pos": pos_strong, "neg": neg_strong, "null": null_c},
        ref,
        block_len=10,
        n_boot=500,
        seed=42,
        alternative="two-sided",
    )
    # One-sided upper-tail rejects strong positive and does NOT reject strong negative
    assert rw_one["pos"] < 0.05
    assert rw_one["neg"] > 0.50
    assert rw_two["neg"] < 0.05
    assert rw_one["pos"] <= rw_one["null"] <= rw_one["neg"]

    # Paired RW across key pairs
    pairs_res = romano_wolf_stepdown_pairs(
        [("p3_lora_vs_p3", pos_strong, ref), ("p5_vs_p4", null_c, ref)],
        block_len=10,
        n_boot=400,
        seed=42,
        alternative="greater",
    )
    assert set(pairs_res.keys()) == {"p3_lora_vs_p3", "p5_vs_p4"}
    assert pairs_res["p3_lora_vs_p3"]["p_rw"] < 0.05
    assert pairs_res["p3_lora_vs_p3"]["p_raw"] <= pairs_res["p3_lora_vs_p3"]["p_rw"] <= 1.0
    assert pairs_res["p3_lora_vs_p3"]["p_rw"] <= pairs_res["p5_vs_p4"]["p_rw"]


def test_b7_apply_multiplicity_metrics_candidate_only_and_extractor(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    t_len = 350
    ew = rng.normal(0.0001, 0.012, size=t_len)
    lwc = ew * 0.90 + rng.normal(0.0002, 0.004, size=t_len)
    bad_strawman = ew - 0.0040 + rng.normal(0.0, 0.003, size=t_len)
    p3 = ew * 0.8 + rng.normal(0.0012, 0.004, size=t_len)
    p3_lora = p3 + rng.normal(0.0015, 0.002, size=t_len)
    p4 = ew * 0.85 + rng.normal(0.0008, 0.004, size=t_len)
    p5 = p4 + rng.normal(0.0005, 0.003, size=t_len)

    strats = {
        "equal_weight_1_n": ew,
        "ledoit_wolf_min_var_capped": lwc,
        "gjr_garch_risk_parity": bad_strawman,
        "Port-3": p3,
        "Port-3_lora_cal4": p3_lora,
        "Port-4": p4,
        "Port-5": p5,
    }
    summaries: list[dict[str, Any]] = [{"strategy_name": name, "cost_bps": 5.0} for name in strats]
    excess_by_key = {(name, 5.0): arr for name, arr in strats.items()}
    mt = _apply_multiplicity_metrics(
        summaries,
        excess_by_key,
        rf_daily_vec=np.zeros(t_len, dtype=np.float64),
        bootstrap_block_len=10,
        bootstrap_reps=200,
        seed=42,
    )
    meta = mt["5bps"]
    assert meta["n_trials"] == 4  # Port-3, Port-3_lora_cal4, Port-4, Port-5 ONLY
    assert meta["n_trials_full"] == 7
    assert meta["n_trials_scope"] == "port_candidates_only"
    assert meta["primary_rw_alternative"] == "greater"
    assert meta["primary_rw_family"] == "port_candidates_only"

    # Non-candidate strawman MUST be excluded from primary candidate-only RW vs EW
    assert "gjr_garch_risk_parity" not in meta["romano_wolf_stepdown"]["vs_ew"]
    assert "gjr_garch_risk_parity" in meta["romano_wolf_stepdown_two_sided_full"]["vs_ew"]
    assert "Port-3_lora_cal4_vs_Port-3" in meta["paired_rw_stepdown"]
    assert "Port-5_vs_Port-4" in meta["paired_rw_stepdown"]

    by_name = {s["strategy_name"]: s for s in summaries}
    expected_sr_std = float(
        np.std([float(np.mean(strats[k])) / float(np.std(strats[k], ddof=1)) for k in ("Port-3", "Port-3_lora_cal4", "Port-4", "Port-5")], ddof=1)
    )
    exp_dsr, _ = compute_dsr_and_mintrl(p3, n_trials=4, sr_trials_std_daily=expected_sr_std, rf_daily=0.0)
    assert by_name["Port-3"]["dsr"] == pytest.approx(exp_dsr, abs=1e-12)
    assert "vs_ew" in by_name["Port-3"]["rw_stepdown_pvalues"]
    assert "vs_ew_two_sided_full" in by_name["Port-3"]["rw_stepdown_pvalues"]
    assert "vs_ew" not in by_name["gjr_garch_risk_parity"]["rw_stepdown_pvalues"]
    assert "paired_Port-3_lora_cal4_vs_Port-3" in by_name["Port-3_lora_cal4"]["rw_stepdown_pvalues"]

    # Track 4 extractor matches candidate-only Port-* one-sided semantics
    t4 = _load_track4_extractor()
    rdir = tmp_path / "ext_b7"
    rdir.mkdir()
    rp = rdir / "stage2_report.json"
    rp.write_text(json.dumps(_make_synthetic_report("ext_b7", strats)), encoding="utf-8")
    np.savez(rdir / "daily_returns.npz", **{f"{k}__5bps": v for k, v in strats.items()})  # type: ignore[arg-type]
    agg = t4.agg_stage2_group([str(rp)], n_boot=200, block_len=10, seed=42)
    em = agg["ensemble_tests"]["5bps"]
    assert em["n_trials"] == 4
    assert em["n_trials_full"] == 7
    assert em["n_trials_scope"] == "port_candidates_only"
    assert em["primary_rw_alternative"] == "greater"
    assert "gjr_garch_risk_parity" not in em["vs_benchmarks"]["equal_weight_1_n"]
    assert "gjr_garch_risk_parity" in em["vs_benchmarks_two_sided_full"]["equal_weight_1_n"]
    assert "port3_lora_vs_port3" in em["paired_rw_stepdown"]
    assert "port5_vs_port4" in em["paired_rw_stepdown"]
    assert agg["portfolios"]["Port-3"]["5bps"]["lw_pval_vs_ew"]["alternative"] == "greater"
    assert agg["portfolios"]["Port-3"]["5bps"]["lw_pval_vs_ew"]["family_scope"] == "port_candidates_only"


# ---------------------------------------------------------------------------
# Track 06 T1: Full-Grid Downside-ES Risk Scale
# ---------------------------------------------------------------------------


def test_t1_downside_es_gaussian_exactness_and_asymmetry() -> None:
    # Config validation & round-trip
    cfg = Stage2Config(
        risk_scale_source="asymmetric_downside_blend",
        downside_es_eta=0.75,
        downside_es_alpha=0.05,
    )
    assert Stage2Config.from_mapping(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="downside_es_eta"):
        Stage2Config(downside_es_eta=1.2)
    with pytest.raises(ValueError, match="downside_es_alpha"):
        Stage2Config(downside_es_alpha=0.5)

    # Exact Gaussian recovery across (mu, sigma) and es_alpha
    for mu, sigma in ((0.0, 0.015), (0.004, 0.032), (-0.002, 0.008)):
        q_norm = _make_normal_qhat(mu, sigma)
        for es_alpha in (0.025, 0.05, 0.10, 0.04):
            s_down = compute_downside_es_scale(q_norm, es_alpha=es_alpha)
            np.testing.assert_allclose(s_down, sigma, rtol=0.03, atol=1e-6)

    # Upside-shock immunity: blowing up upper quantiles leaves downside_es bit-exact unchanged!
    q_base = _make_normal_qhat(0.0, 0.02)
    q_up = q_base.copy()
    taus = np.asarray(STAGE2_DEFAULT_QUANTILES)
    q_up[:, :, :, taus > 0.50] *= 5.0

    es_base = compute_downside_es_scale(q_base, es_alpha=0.05)
    es_up = compute_downside_es_scale(q_up, es_alpha=0.05)
    sym_base = compute_quantile_spread_scale(q_base, alpha=0.10)
    sym_up = compute_quantile_spread_scale(q_up, alpha=0.10)

    np.testing.assert_array_equal(es_base, es_up)
    assert float(np.mean(sym_up)) > 2.5 * float(np.mean(sym_base))

    # Extreme left-tail sensitivity: moving q(0.005..0.025) changes downside_es even with fixed q(0.05), q(0.95)!
    q_tail = q_base.copy()
    q_tail[:, :, :, taus <= 0.025] -= 0.05
    es_tail = compute_downside_es_scale(q_tail, es_alpha=0.05)
    sym_tail = compute_quantile_spread_scale(q_tail, alpha=0.10)
    np.testing.assert_array_equal(sym_base, sym_tail)
    assert float(np.mean(es_tail)) > float(np.mean(es_base)) * 1.4

    # Blend identity via extract_stage1_funnel_inputs
    w_fun = compute_trajectory_funnel_weights(2, beta=0.85)
    s1 = Stage1Output(q_hat=torch.from_numpy(q_up), sigma_h=torch.full((4, 3, 2), 0.02, dtype=torch.float64))
    _, sig_blend, _ = extract_stage1_funnel_inputs(
        s1, weights=w_fun, risk_scale_source="asymmetric_downside_blend", downside_es_eta=0.75, downside_es_alpha=0.05
    )
    _, sig_down_only, _ = extract_stage1_funnel_inputs(
        s1, weights=w_fun, risk_scale_source="downside_es", downside_es_alpha=0.05
    )
    _, sig_sym_only, _ = extract_stage1_funnel_inputs(
        s1, weights=w_fun, risk_scale_source="quantile_spread"
    )
    np.testing.assert_allclose(sig_blend, 0.75 * sig_down_only + 0.25 * sig_sym_only, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Track 06 T2: Event/Jump-Gated Adaptive EWMA + CLI E2E + default compatibility
# ---------------------------------------------------------------------------


def test_t2_event_gated_ewma_causality_quiet_and_jump() -> None:
    cfg = Stage2Config(
        scale_filter_mode="event_gated_ewma",
        jump_gate_lambda_max=0.90,
        jump_gate_lambda_min=0.15,
        jump_gate_kappa=3.0,
        jump_gate_delta0=0.15,
        jump_gate_news_boost=0.50,
    )
    assert Stage2Config.from_mapping(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="jump_gate_lambda_min <= jump_gate_lambda_max"):
        Stage2Config(jump_gate_lambda_min=0.95, jump_gate_lambda_max=0.80)

    # Strict causality: perturbing future t+1 gives 0.0 change at <= t
    rng = np.random.default_rng(12)
    sig = rng.uniform(0.01, 0.04, size=(20, 4))
    mc = rng.integers(0, 3, size=(20, 4)).astype(np.float64)
    out_orig = apply_event_gated_ewma_scale(sig, msg_count=mc)
    sig_fut = sig.copy()
    mc_fut = mc.copy()
    sig_fut[11:, :] *= 10.0
    mc_fut[11:, :] = 99.0
    out_fut = apply_event_gated_ewma_scale(sig_fut, msg_count=mc_fut)
    np.testing.assert_array_equal(out_orig[:11], out_fut[:11])

    # Quiet regime (|log(raw/prev)| <= delta0=0.25, no news) matches constant EWMA(lambda_max=0.90) bit-exact!
    sig_quiet = np.full((15, 2), 0.020, dtype=np.float64)
    sig_quiet[5:, 0] = 0.022  # |log(1.10)| ~= 0.095 < 0.25 deadband
    sig_quiet[8:, 1] = 0.017  # |log(0.85)| ~= 0.163 < 0.25 deadband
    g_quiet = apply_event_gated_ewma_scale(sig_quiet, lambda_max=0.90, lambda_min=0.15, kappa=3.0, delta0=0.25, news_boost=0.50)
    e_quiet = apply_causal_ewma_scale(sig_quiet, ewma_lambda=0.90)
    np.testing.assert_allclose(g_quiet, e_quiet, rtol=0.0, atol=1e-15)

    # Jump day: 3x volatility spike resets memory immediately vs sluggish constant EWMA(0.90)
    sig_jump = np.full((12, 1), 0.02, dtype=np.float64)
    sig_jump[6, 0] = 0.06
    g_jump = apply_event_gated_ewma_scale(sig_jump, lambda_max=0.90, lambda_min=0.15, kappa=3.0, delta0=0.25, news_boost=0.0)
    e_jump = apply_causal_ewma_scale(sig_jump, ewma_lambda=0.90)
    # lambda_t = max(0.15, 0.90 * exp(-3 * (log(3) - 0.25))) = 0.15
    assert g_jump[6, 0] == pytest.approx(0.15 * 0.02 + 0.85 * 0.06, abs=1e-12)
    assert g_jump[6, 0] > e_jump[6, 0] + 0.025

    # Log-symmetric news boost: suppressed inside deadband, accelerates both upward & downward moves outside deadband
    sig_nb_in = np.array([[0.02, 0.02], [0.022, 0.018]], dtype=np.float64)
    mc_nb = np.array([[0, 0], [3, 3]], dtype=np.float64)
    out_in_news = apply_event_gated_ewma_scale(sig_nb_in, msg_count=mc_nb, news_boost=0.50)
    out_in_no_news = apply_event_gated_ewma_scale(sig_nb_in, msg_count=None, news_boost=0.50)
    np.testing.assert_allclose(out_in_news, out_in_no_news, rtol=0.0, atol=1e-15)

    sig_nb_out = np.array([[0.02, 0.02], [0.02 * math.exp(0.30), 0.02 * math.exp(-0.30)]], dtype=np.float64)
    out_with_news = apply_event_gated_ewma_scale(sig_nb_out, msg_count=mc_nb, news_boost=0.50)
    out_no_news = apply_event_gated_ewma_scale(sig_nb_out, msg_count=None, news_boost=0.50)
    assert out_with_news[1, 0] > out_no_news[1, 0]  # upward move beyond deadband boosted
    assert out_with_news[1, 1] < out_no_news[1, 1]  # downward move beyond deadband boosted symmetrically


def test_t1_t2_cli_smoke_and_default_backwards_compat(tmp_path: Path) -> None:
    # Default config matches legacy quantile_spread + ewma bit-exact
    default_cfg = Stage2Config()
    assert default_cfg.risk_scale_source == "quantile_spread"
    assert default_cfg.scale_filter_mode == "ewma"
    assert default_cfg.scale_ewma_lambda == 0.0

    rc = run_stage2_socp.main(
        [
            "--synthetic-smoke",
            "--risk-scale-source",
            "asymmetric_downside_blend",
            "--downside-es-eta",
            "0.75",
            "--downside-es-alpha",
            "0.05",
            "--scale-filter-mode",
            "event_gated_ewma",
            "--jump-gate-lambda-max",
            "0.90",
            "--jump-gate-lambda-min",
            "0.15",
            "--jump-gate-kappa",
            "3.0",
            "--jump-gate-delta0",
            "0.15",
            "--jump-gate-news-boost",
            "0.50",
            "--bootstrap-reps",
            "60",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "t1_t2_cli_smoke",
        ]
    )
    assert rc == 0
    rep = json.loads((tmp_path / "t1_t2_cli_smoke" / "stage2_report.json").read_text(encoding="utf-8"))
    assert rep["config"]["risk_scale_source"] == "asymmetric_downside_blend"
    assert rep["config"]["downside_es_eta"] == pytest.approx(0.75)
    assert rep["config"]["downside_es_alpha"] == pytest.approx(0.05)
    assert rep["config"]["scale_filter_mode"] == "event_gated_ewma"
    assert rep["config"]["jump_gate_lambda_max"] == pytest.approx(0.90)
    assert rep["config"]["jump_gate_lambda_min"] == pytest.approx(0.15)
    assert rep["config"]["jump_gate_kappa"] == pytest.approx(3.0)
    assert rep["config"]["jump_gate_delta0"] == pytest.approx(0.15)
    assert rep["config"]["jump_gate_news_boost"] == pytest.approx(0.50)
    assert len(rep["portfolios"]) > 0
