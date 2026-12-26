"""Wave 5.2 (S2-C1, S2-C2, S2-C3) contract tests for Stage 2 backtest seams, Val-1 LoRA, PID, realism, and CLI."""

from __future__ import annotations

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
from src.stage2 import (
    STAGE2_DEFAULT_QUANTILES,
    Stage2Config,
    causal_calibration_indices,
    run_causal_calibration_ladder,
    run_stage2_ablation_backtest,
    simulate_daily_mtm_backtest,
    stitch_multifold_backtest_summaries,
)
from src.stage2.backtest import (
    _extract_initial_holdings,
    _RebalanceDecision,
    _simulate_daily_mtm_with_terminal,
    apply_terminal_delisting_haircuts,
    calibrate_causal_projected_1d,
    compute_dsr_and_mintrl,
    extract_trailing_daily_simple_returns,
    get_default_tbill_rf_daily,
    ledoit_wolf_sharpe_bootstrap_pvalue,
    load_rf_daily_csv,
    resolve_delisting_haircut_map,
    romano_wolf_stepdown_pvalues,
)
from src.stage2.conformal_set import ConformalSetStep
from src.stage2.covariance import WoodburyFactorCovariance

pytestmark = pytest.mark.smoke


def _make_split(
    *,
    seed: int = 123,
    n_assets: int = 12,
    t_len: int = 40,
    horizon: int = 10,
    drift_scale: float = 0.0003,
) -> tuple[Stage1Output, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    quantiles = STAGE2_DEFAULT_QUANTILES
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)
    k_true = 3
    loadings = rng.normal(0.0, 0.35, size=(n_assets, k_true))
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.35
    idio = rng.uniform(0.007, 0.016, size=(n_assets,))
    drift = rng.normal(0.0002, drift_scale, size=(n_assets,))

    t_raw = t_len + horizon + 2
    fac = rng.normal(0.0, 0.011, size=(t_raw, k_true))
    eps = rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * idio[None, :]
    r_daily = drift[None, :] + fac @ loadings.T + eps

    targets = np.zeros((t_len, n_assets, horizon), dtype=np.float64)
    targets[:, :, 0] = r_daily[:t_len]
    for h_i in range(1, horizon):
        targets[:, :, h_i] = targets[:, :, h_i - 1] + r_daily[h_i : t_len + h_i]

    base_sig = np.sqrt(np.sum(loadings * loadings, axis=1) * (0.011**2) + idio * idio)
    h_sqrt = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))
    sig_h = np.ascontiguousarray(
        base_sig[None, :, None] * h_sqrt[None, None, :] * np.ones((t_len, 1, 1)), dtype=np.float64
    )
    mu_all = drift[None, :, None] * np.arange(1, horizon + 1, dtype=np.float64)[None, None, :]
    q_hat = np.ascontiguousarray(mu_all[:, :, :, None] + sig_h[:, :, :, None] * z_grid[None, None, None, :])
    vm = np.ones((t_len, n_assets), dtype=bool)
    out = Stage1Output(
        q_hat=torch.from_numpy(q_hat),
        sigma_h=torch.from_numpy(sig_h),
        valid_mask=torch.from_numpy(vm),
    )
    return out, targets, sig_h


def test_s2c1_calendar_date_idx_recovers_all_matured_val2_scores() -> None:
    """Calendar date_idx recovers 28/28 Val-2_cal (or 104/104 Val-2) matured scores at Test[0] for h=10."""
    t_val2_cal = 28
    t_test = 15
    h_lag = 10
    gap = 23  # purge=9 + embargo=14

    v2_d = np.arange(0, t_val2_cal, dtype=np.int64)
    te_d = np.arange(t_val2_cal + gap, t_val2_cal + gap + t_test, dtype=np.int64)
    date_idx_all = np.concatenate([v2_d, te_d], axis=0)

    # Without date_idx, Test[0] (idx=28) only sees 19 scores (0..18).
    idx_naive = causal_calibration_indices(t_val2_cal, h_lag, window_size=250, min_idx=0)
    assert idx_naive.size == 19
    # With true calendar date_idx, ALL 28/28 Val-2_cal scores are matured at Test[0].
    idx_cal = causal_calibration_indices(t_val2_cal, h_lag, window_size=250, min_idx=0, date_idx=date_idx_all)
    assert idx_cal.size == 28
    assert np.array_equal(idx_cal, np.arange(28, dtype=np.int64))

    # Full Val-2 (104 bars): all 104/104 matured at Test[0].
    v2_104 = np.arange(0, 104, dtype=np.int64)
    te_104 = np.arange(104 + gap, 104 + gap + t_test, dtype=np.int64)
    d_104 = np.concatenate([v2_104, te_104], axis=0)
    idx_104 = causal_calibration_indices(104, h_lag, window_size=250, min_idx=0, date_idx=d_104)
    assert idx_104.size == 104

    # Verify run_causal_calibration_ladder forwards date_idx properly.
    rng = np.random.default_rng(11)
    t_tot = t_val2_cal + t_test
    n = 8
    cfg = Stage2Config(horizon=h_lag, cal_window=250, min_cov_samples=5, min_score_burnin=5, n_factors=3)
    mu = rng.normal(0.0, 0.001, size=(t_tot, n))
    sig = rng.uniform(0.01, 0.02, size=(t_tot, n))
    y = rng.normal(0.0, 0.015, size=(t_tot, n))
    vm = np.ones((t_tot, n), dtype=bool)
    steps_naive, _ = run_causal_calibration_ladder(
        mu, sig, y, valid_mask=vm, cal_level="Cal-3", cfg=cfg, eval_start_idx=t_val2_cal, horizon_lag=h_lag
    )
    steps_cal, _ = run_causal_calibration_ladder(
        mu, sig, y, valid_mask=vm, cal_level="Cal-3", cfg=cfg, eval_start_idx=t_val2_cal, horizon_lag=h_lag, date_idx=date_idx_all
    )
    assert steps_cal[0].n_cal_samples > steps_naive[0].n_cal_samples


def test_s2c1_embargo_warmup_inference_only_never_touches_lora() -> None:
    """23-bar embargo warms up causal buffers without ever leaking into LoRA parameter estimation."""
    v1_out, v1_y, _ = _make_split(seed=1, n_assets=10, t_len=40, horizon=10)
    v2_out, v2_y, _ = _make_split(seed=2, n_assets=10, t_len=36, horizon=10)
    emb_out, emb_y, _ = _make_split(seed=3, n_assets=10, t_len=23, horizon=10)
    te_out, te_y, _ = _make_split(seed=4, n_assets=10, t_len=20, horizon=10)

    emb_out_mut = Stage1Output(
        q_hat=emb_out.q_hat * 50.0 + 1.0,
        sigma_h=emb_out.sigma_h * 50.0,
        valid_mask=emb_out.valid_mask,
    )
    emb_y_mut = emb_y * 50.0 + 1.0

    cfg = Stage2Config(
        horizon=10,
        rebalance_every=5,
        n_factors=3,
        min_cov_samples=8,
        min_score_burnin=8,
        w_max=0.35,
        enable_port5_lora=True,
        lora_fit_split="val1",
        lora_lambda_real=0.5,
        lora_epochs=2,
        cost_bps_grid=(5.0,),
        bootstrap_reps=25,
        solver_max_iter=60,
        seed=42,
    )
    res_clean = run_stage2_ablation_backtest(
        v2_out,
        te_out,
        val2_targets=v2_y,
        test_targets=te_y,
        val1_out=v1_out,
        val1_targets=v1_y,
        embargo_out=emb_out,
        embargo_targets=emb_y,
        cfg=cfg,
        cal_levels=("Cal-5",),
        port_levels=("Port-5",),
        include_baselines=False,
    )
    res_mut = run_stage2_ablation_backtest(
        v2_out,
        te_out,
        val2_targets=v2_y,
        test_targets=te_y,
        val1_out=v1_out,
        val1_targets=v1_y,
        embargo_out=emb_out_mut,
        embargo_targets=emb_y_mut,
        cfg=cfg,
        cal_levels=("Cal-5",),
        port_levels=("Port-5",),
        include_baselines=False,
    )
    assert res_clean["n_embargo_bars"] == 23
    ls_c = res_clean["lora_summary"]
    ls_m = res_mut["lora_summary"]
    assert ls_c["lora_fit_split"] == "val1"
    assert ls_c["n_lora_bars"] == 40
    assert ls_c["n_cal_warmup_bars"] == 36 + 23
    assert ls_c["cal_warmup_start_idx"] == 0
    for k in ("grad_norm_step0", "initial_loss", "final_loss", "delta_w_fro_norm"):
        assert float(ls_c[k]) == float(ls_m[k])


def test_s2c1_continuous_trailing_mtm_752_days() -> None:
    """Trailing late-December MTM extracts H-1=9 days per fold (725 + 27 = 752 total OOS days)."""
    # Exact math check for extract_trailing_daily_simple_returns & H=1 graceful guard.
    test_y_simple = np.zeros((3, 2, 4), dtype=np.float64)
    test_y_simple[-1, 0, :] = np.array([0.01, 0.03, 0.02, 0.05])
    test_y_simple[-1, 1, :] = np.array([-0.01, 0.0, 0.04, 0.04])
    trail = extract_trailing_daily_simple_returns(test_y_simple)
    assert trail.shape == (3, 2)
    np.testing.assert_allclose(trail[:, 0], np.expm1([0.02, -0.01, 0.03]), atol=1e-14)
    np.testing.assert_allclose(trail[:, 1], np.expm1([0.01, 0.04, 0.00]), atol=1e-14)
    assert extract_trailing_daily_simple_returns(np.zeros((2, 3, 1))).shape == (0, 3)

    # 3-fold 725 + 3*9 = 752 check using lightweight test lengths matching 243+242+240?
    # Use exact fold lengths with tiny N=4 so runtime stays <1s!
    fold_lens = (243, 242, 240)
    cfg = Stage2Config(
        horizon=10,
        rebalance_every=10,
        n_factors=2,
        min_cov_samples=5,
        min_score_burnin=5,
        w_max=0.50,
        cost_bps_grid=(5.0,),
        bootstrap_reps=20,
        solver_max_iter=40,
        seed=7,
    )
    fold_results: list[dict[str, Any]] = []
    carry: dict[str, Any] | None = None
    for idx, t_te in enumerate(fold_lens):
        v2_o, v2_t, _ = _make_split(seed=100 + idx, n_assets=4, t_len=30, horizon=10)
        te_o, te_t, _ = _make_split(seed=200 + idx, n_assets=4, t_len=t_te, horizon=10)
        res = run_stage2_ablation_backtest(
            v2_o,
            te_o,
            val2_targets=v2_t,
            test_targets=te_t,
            cfg=cfg,
            cal_levels=("Cal-4",),
            port_levels=("Port-3",),
            include_baselines=False,
            include_trailing_mtm=True,
            initial_state=carry,
            return_daily_paths=True,
        )
        assert res["n_trailing_mtm_days"] == 9
        fold_results.append(res)
        carry = res["terminal_state"]

    _, stitched_ports, _ = stitch_multifold_backtest_summaries(fold_results, cfg=cfg)
    assert stitched_ports
    for rec in stitched_ports:
        assert int(rec["n_days"]) == 752


def test_s2c1_ticker_keyed_terminal_state_and_exit_taxonomy_haircuts() -> None:
    """Ticker-keyed terminal_state re-indexes weights across changing universes; exit_taxonomy applies exact haircuts."""
    # 1. Exit taxonomy resolution & terminal haircut application.
    taxonomy = {
        "NYSE_BAD": {"cause": "distress_bankruptcy", "exchange": "NYSE"},
        "NAS_BAD": {"cause": "distress_bankruptcy", "exchange": "NASDAQ"},
        "MA_CO": {"cause": "ma_buyout", "exchange": "NYSE"},
        "GAP_CO": {"cause": "fnspid_csv_gap", "exchange": "NASDAQ"},
        "RENAME_CO": {"cause": "ticker_rename", "exchange": "NYSE"},
        "CUSTOM_CO": {"haircut": -0.22},
    }
    hc_map = resolve_delisting_haircut_map(taxonomy)
    assert hc_map["NYSE_BAD"] == pytest.approx(-0.30)
    assert hc_map["NAS_BAD"] == pytest.approx(-0.55)
    assert hc_map["MA_CO"] == pytest.approx(0.0)
    assert hc_map["GAP_CO"] == pytest.approx(0.0)
    assert hc_map["RENAME_CO"] == pytest.approx(0.0)
    assert hc_map["CUSTOM_CO"] == pytest.approx(-0.22)

    tickers = ["NYSE_BAD", "NAS_BAD", "MA_CO", "GAP_CO", "SURV1", "TEMP_GAP", "EXCLUDED"]
    daily_ret = np.zeros((12, len(tickers)), dtype=np.float64)
    vm = np.ones((12, len(tickers)), dtype=bool)
    vm[6:, 0] = False  # permanent distress NYSE
    vm[6:, 1] = False  # permanent distress NASDAQ
    vm[6:, 2] = False  # permanent M&A
    vm[6:, 3] = False  # permanent CSV gap
    vm[4:6, 5] = False  # temporary gap -> NO haircut
    vm[:, 6] = False  # always excluded -> NO haircut

    ret_hc, events = apply_terminal_delisting_haircuts(
        daily_ret, vm, default_haircut=-0.10, tickers=tickers, delisting_haircut_map=hc_map
    )
    assert ret_hc[6, 0] == pytest.approx(-0.30)
    assert ret_hc[6, 1] == pytest.approx(-0.55)
    assert ret_hc[6, 2] == pytest.approx(0.0)
    assert ret_hc[6, 3] == pytest.approx(0.0)
    assert np.all(ret_hc[:6, 0] == 0.0)
    assert np.all(ret_hc[:, 5] == 0.0)  # temporary gap untouched
    assert np.all(ret_hc[:, 6] == 0.0)  # always excluded untouched
    assert len(events) == 4

    # 2. Ticker-keyed terminal_state carryover across reordered / changed ticker set.
    f1_tickers = ["AAA", "BBB", "CCC", "DDD"]
    f2_tickers = ["DDD", "AAA", "EEE", "CCC"]
    v2_1, v2_y1, _ = _make_split(seed=31, n_assets=4, t_len=24, horizon=5)
    te_1, te_y1, _ = _make_split(seed=32, n_assets=4, t_len=15, horizon=5)
    v2_2, v2_y2, _ = _make_split(seed=33, n_assets=4, t_len=24, horizon=5)
    te_2, te_y2, _ = _make_split(seed=34, n_assets=4, t_len=15, horizon=5)
    cfg = Stage2Config(
        horizon=5, rebalance_every=5, n_factors=2, min_cov_samples=5, min_score_burnin=5,
        w_max=0.50, cost_bps_grid=(5.0,), bootstrap_reps=20, solver_max_iter=40,
    )
    r1 = run_stage2_ablation_backtest(
        v2_1, te_1, val2_targets=v2_y1, test_targets=te_y1, cfg=cfg,
        tickers=f1_tickers, cal_levels=("Cal-4",), port_levels=("Port-3",),
        include_baselines=True, return_daily_paths=True,
    )
    ts1 = r1["terminal_state"]
    assert ts1["tickers"] == f1_tickers
    assert "equal_weight_1_n" in ts1["prev_simplex_by_ticker"]
    assert ("equal_weight_1_n", 5.0) in ts1["holdings_by_ticker"]
    assert "alpha_curr_by_strategy" in ts1
    assert "alpha_proj_curr_by_strategy" in ts1
    assert "cov_filter_state" in ts1

    # Inject an unmistakable ticker-keyed weight on "DDD" so re-indexing into Fold 2 index 0 is verified.
    ts1_custom = dict(ts1)
    ts1_custom["holdings_by_ticker"] = {
        ("equal_weight_1_n", 5.0): {"weights_risky": {"DDD": 1.0}, "cash_weight": 0.0}
    }
    r2 = run_stage2_ablation_backtest(
        v2_2, te_2, val2_targets=v2_y2, test_targets=te_y2, cfg=cfg,
        tickers=f2_tickers, cal_levels=("Cal-4",), port_levels=("Port-3",),
        include_baselines=True, initial_state=ts1_custom, return_daily_paths=True,
    )
    # EW step 0 target is [0.25, 0.25, 0.25, 0.25]; from {"DDD": 1.0} (idx 0 in Fold 2), one-way turnover == 0.75.
    ew_to = r2["daily_paths"][("equal_weight_1_n", 5.0)]["step_outputs"][0].one_way_turnover
    assert ew_to == pytest.approx(0.75, abs=1e-9)


def test_s2c2_val1_lora_uses_val1_only_and_dedicates_full_val2() -> None:
    """Val-1 LoRA fitting never reads Val-2 or Test targets and dedicates 100% of Val-2 to warmup."""
    v1_out, v1_y, _ = _make_split(seed=51, n_assets=12, t_len=50, horizon=8)
    v2_out, v2_y, _ = _make_split(seed=52, n_assets=12, t_len=40, horizon=8)
    te_out, te_y, _ = _make_split(seed=53, n_assets=12, t_len=20, horizon=8)
    cfg = Stage2Config(
        horizon=8, rebalance_every=4, n_factors=3, min_cov_samples=8, min_score_burnin=8,
        w_max=0.30, enable_port5_lora=True, lora_fit_split="val1", lora_lambda_real=0.25,
        lora_epochs=2, cost_bps_grid=(5.0,), bootstrap_reps=20, solver_max_iter=50, seed=55,
    )
    r_clean = run_stage2_ablation_backtest(
        v2_out, te_out, val2_targets=v2_y, test_targets=te_y,
        val1_out=v1_out, val1_targets=v1_y, cfg=cfg,
        cal_levels=("Cal-5",), port_levels=("Port-5",), include_baselines=False,
    )
    v2_corrupt = Stage1Output(q_hat=v2_out.q_hat * 20.0 + 3.0, sigma_h=v2_out.sigma_h * 20.0, valid_mask=v2_out.valid_mask)
    te_corrupt = Stage1Output(q_hat=te_out.q_hat * 20.0 + 3.0, sigma_h=te_out.sigma_h * 20.0, valid_mask=te_out.valid_mask)
    r_corrupt = run_stage2_ablation_backtest(
        v2_corrupt, te_corrupt, val2_targets=v2_y * 20.0 + 3.0, test_targets=te_y * 20.0 + 3.0,
        val1_out=v1_out, val1_targets=v1_y, cfg=cfg,
        cal_levels=("Cal-5",), port_levels=("Port-5",), include_baselines=False,
    )
    ls_c = r_clean["lora_summary"]
    ls_x = r_corrupt["lora_summary"]
    assert ls_c["lora_fit_split"] == "val1"
    assert ls_c["n_lora_bars"] == 50
    assert ls_c["n_cal_warmup_bars"] == 40
    assert ls_c["cal_warmup_start_idx"] == 0
    assert float(ls_c["delta_w_fro_norm"]) <= cfg.lora_trust_rho + 1e-7
    for k in ("grad_norm_step0", "initial_loss", "final_loss", "delta_w_fro_norm"):
        assert float(ls_c[k]) == float(ls_x[k])


def test_s2c3_radius_floor_zero_pid_cadence_and_decoupled_shrunk_mu() -> None:
    """Verify max(r_raw, 0.0) floor removal, Delayed Radius-Space PID, cadence alignment, and shrunk_mu decoupling."""
    rng = np.random.default_rng(707)
    t_len, n_assets, h_lag = 50, 6, 5
    f_mat = rng.normal(0.0, 0.01, size=(n_assets, 2))
    d_vec = np.full(n_assets, 0.01, dtype=np.float64)
    cov = WoodburyFactorCovariance.from_low_rank(f_mat, d_vec)
    steps = [
        ConformalSetStep(
            cal_level="Cal-3", step_idx=t, alpha_t=0.10, radius=1.5, joint_radius=4.0,
            box_lower=None, joint_box_lower=None, joint_box_upper=None, exo_shock_z=0.0, n_cal_samples=20,
        )
        for t in range(t_len)
    ]
    covs = [cov] * t_len
    mu = np.zeros((t_len, n_assets), dtype=np.float64)
    # Huge positive returns make nonconformity score z = (mu - y)/denom strictly negative -> r_raw < 0 -> clamped to 0.0 (NOT 0.25!).
    y_huge_pos = np.full((t_len, n_assets), 1.0, dtype=np.float64)
    vm = np.ones((t_len, n_assets), dtype=bool)
    cfg_floor = Stage2Config(
        horizon=h_lag, rebalance_every=2, n_factors=2, min_cov_samples=5, min_score_burnin=5,
        use_radius_pid=False, aci_gamma=0.0, align_proj_rebalance_cadence=True,
    )
    r_proj, _ = calibrate_causal_projected_1d(
        steps, covs, mu, y_huge_pos, valid_mask_slice=vm, cfg=cfg_floor, eval_offset=20, horizon_lag=h_lag, rebalance_every=2,
    )
    assert float(r_proj[-1]) == 0.0  # Old max(r_raw, 0.25) floor is completely removed!

    # Compare PID vs non-PID and cadence alignment + dual-radius shrunk_mu decoupling on synthetic backtest.
    v2_o, v2_y, _ = _make_split(seed=81, n_assets=10, t_len=40, horizon=5)
    te_o, te_y, _ = _make_split(seed=82, n_assets=10, t_len=30, horizon=5)
    base_kw: dict[str, Any] = {
        "horizon": 5, "rebalance_every": 5, "n_factors": 3, "min_cov_samples": 8, "min_score_burnin": 8,
        "w_max": 0.30, "mean_mode": "shrunk_mu", "cost_bps_grid": (5.0,), "bootstrap_reps": 20, "solver_max_iter": 50,
    }
    res_pid = run_stage2_ablation_backtest(
        v2_o, te_o, val2_targets=v2_y, test_targets=te_y,
        cfg=Stage2Config(**base_kw, use_radius_pid=True, radius_pid_lr=0.10, decouple_shrunk_mu_radius=True),
        cal_levels=("Cal-4",), port_levels=("Port-3", "Port-4"), include_baselines=False,
    )
    res_nopid = run_stage2_ablation_backtest(
        v2_o, te_o, val2_targets=v2_y, test_targets=te_y,
        cfg=Stage2Config(**base_kw, use_radius_pid=False, align_proj_rebalance_cadence=False, decouple_shrunk_mu_radius=False),
        cal_levels=("Cal-4",), port_levels=("Port-3", "Port-4"), include_baselines=False,
    )
    p3_pid = next(p for p in res_pid["portfolios"] if p["strategy_name"] == "Port-3")
    p3_nopid = next(p for p in res_nopid["portfolios"] if p["strategy_name"] == "Port-3")
    assert p3_pid["min_alpha_t"] > 0.0 and p3_pid["max_alpha_t"] >= p3_pid["min_alpha_t"]
    assert p3_pid["mean_joint_radius"] >= p3_pid["mean_proj_radius"] >= 0.0
    assert abs(float(p3_pid["avg_radius"]) - float(p3_nopid["avg_radius"])) > 1e-6


def test_s2c3_execution_lag_t1_and_rf_daily_tbill(tmp_path: Path) -> None:
    """T+1 close execution never touches day-0 asset returns; default 3M T-bill & CSV loader work accurately."""
    rf_21_23 = get_default_tbill_rf_daily(752, start_year=2021)
    assert rf_21_23.shape == (752,)
    assert float(np.mean(rf_21_23[-60:])) > 10.0 * float(np.mean(rf_21_23[:60]))

    csv_path = tmp_path / "dgs3mo.csv"
    csv_path.write_text("DATE,DGS3MO\n2021-01-04,0.10\n2022-06-01,1.50\n2023-12-01,5.40\n", encoding="utf-8")
    loaded_rf = load_rf_daily_csv(csv_path, dates=["2021-01-04", "2022-06-01", "2023-12-01"])
    assert loaded_rf[0] == pytest.approx((1.0 + 0.001) ** (1.0 / 252.0) - 1.0, rel=1e-9)
    assert loaded_rf[2] == pytest.approx((1.0 + 0.054) ** (1.0 / 252.0) - 1.0, rel=1e-9)

    dec0 = _RebalanceDecision(
        step_idx=10, weights_simplex=np.array([1.0, 0.0]), leverage_c=1.0, radius=1.0, alpha_t=0.1,
        expected_return=0.0, ellipsoid_sigma=0.01, worst_case_loss=0.01, solver_ms=0.0,
        covered_joint=True, covered_portfolio_bound=True,
    )
    ret_mat = np.array([[-0.50, 0.0], [0.02, 0.0], [0.01, 0.0]], dtype=np.float64)
    rf_vec = np.array([0.0002, 0.0002, 0.0002], dtype=np.float64)
    r_t0, _ = simulate_daily_mtm_backtest(
        [dec0], ret_mat, test_start_idx=10, rebalance_every=5, cost_bps=0.0,
        risk_free_annual=0.0, rf_daily=rf_vec, execution_lag_bars=0,
    )
    r_t1, _ = simulate_daily_mtm_backtest(
        [dec0], ret_mat, test_start_idx=10, rebalance_every=5, cost_bps=0.0,
        risk_free_annual=0.0, rf_daily=rf_vec, execution_lag_bars=1,
    )
    assert r_t0[0] == pytest.approx(-0.50)
    assert r_t1[0] == pytest.approx(rf_vec[0])  # T+1 starts in cash on day 0!
    assert r_t1[1] == pytest.approx(0.02)
    assert r_t1[2] == pytest.approx(0.01)


def test_s2c3_romano_wolf_dsr_mintrl_and_cli_e2e(tmp_path: Path) -> None:
    """Romano-Wolf monotonicity, DSR/MinTRL sanity, and full v2.4 CLI flags + daily_returns.npz export."""
    rng = np.random.default_rng(909)
    t_len = 400
    base = rng.normal(0.0, 0.01, size=t_len)
    base = base - float(np.mean(base))
    strong = base + (2.5 / math.sqrt(252.0)) * float(np.std(base, ddof=1))
    weak = base + rng.normal(0.0, 0.002, size=t_len)
    ident = base.copy()

    p_rw = romano_wolf_stepdown_pvalues(
        {"strong": strong, "weak": weak, "ident": ident},
        base,
        block_len=10,
        n_boot=300,
        seed=42,
    )
    assert p_rw["ident"] == 1.0
    assert p_rw["strong"] < 0.05
    assert p_rw["strong"] <= p_rw["weak"] <= p_rw["ident"]
    _, p_raw_strong = ledoit_wolf_sharpe_bootstrap_pvalue(strong, base, block_len=10, n_boot=300, seed=42)
    assert p_raw_strong <= p_rw["strong"] + 1e-12

    dsr_pos, mintrl_pos = compute_dsr_and_mintrl(strong, sr_benchmark_daily=0.0, n_trials=5, sr_trials_std_daily=0.02)
    dsr_neg, mintrl_neg = compute_dsr_and_mintrl(-strong, sr_benchmark_daily=0.0, n_trials=5, sr_trials_std_daily=0.02)
    assert dsr_pos is not None and 0.5 < dsr_pos <= 1.0
    assert mintrl_pos is not None and mintrl_pos > 1.0
    assert dsr_neg is not None and 0.0 <= dsr_neg < 0.5
    assert mintrl_neg is None

    tax_path = tmp_path / "exit_taxonomy.json"
    tax_path.write_text(json.dumps({"FAKE_DIST": {"cause": "distress_bankruptcy", "exchange": "NASDAQ"}}), encoding="utf-8")

    rc = run_stage2_socp.main(
        [
            "--synthetic-smoke",
            "--execution-lag-bars",
            "1",
            "--use-default-tbill-rf",
            "--exit-taxonomy-json",
            str(tax_path),
            "--delisting-haircut",
            "-0.10",
            "--lora-fit-split",
            "val1",
            "--lora-lambda-real",
            "0.5",
            "--use-radius-pid",
            "--radius-pid-lr",
            "0.05",
            "--use-ito-drift",
            "--include-trailing-mtm",
            "--enable-port5-lora",
            "--bootstrap-reps",
            "80",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "v24_s2_cli",
        ]
    )
    assert rc == 0
    run_dir = tmp_path / "v24_s2_cli"
    report = json.loads((run_dir / "stage2_report.json").read_text(encoding="utf-8"))
    assert report["config"]["execution_lag_bars"] == 1
    assert report["config"]["use_radius_pid"] is True
    assert report["config"]["use_ito_drift"] is True
    assert report["config"]["lora_fit_split"] == "val1"
    assert report["config"]["lora_lambda_real"] == pytest.approx(0.5)
    assert report["use_default_tbill_rf"] is True
    assert report["include_trailing_mtm"] is True
    assert report["daily_returns_npz"] is not None

    npz_path = Path(report["daily_returns_npz"])
    assert npz_path.is_file()
    with np.load(npz_path, allow_pickle=False) as data:
        assert int(data["n_days"]) == 60 + 9  # t_test=60 + H-1=9 trailing MTM days
        assert data["rf_daily"].shape == (69,)
        assert "Port-5__5bps" in data.files
        assert data["Port-5__5bps"].shape == (69,)


def test_audit_batch2_regressions_rf_delist_carryover_and_end_local(tmp_path: Path) -> None:
    """Regression tests for audit-batch2 #31/#33 fixes: T-bill fold pace, CSV offset/dates, delisting on reb bar, dropped-ticker cash, end_local."""
    # 1. Default 3M T-bill trading-day pace: 251-day 2021 fold stays ~0.04% ann (NOT compressed 2021-2023 ~2.4%).
    rf_2021 = get_default_tbill_rf_daily(251, start_year=2021)
    rf_2022 = get_default_tbill_rf_daily(251, start_year=2022)
    rf_2023 = get_default_tbill_rf_daily(250, start_year=2023)
    assert float(np.mean(rf_2021) * 252.0) < 0.001
    assert 0.01 < float(np.mean(rf_2022) * 252.0) < 0.03
    assert float(np.mean(rf_2023) * 252.0) > 0.045

    # CSV offset slicing for multi-fold runs without dates.
    csv_path = tmp_path / "rf_multi.csv"
    rows = ["date,rf_daily"] + [f"2021-01-{i + 1:02d},{(i + 1) * 1e-5:.8f}" for i in range(10)]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    f1_rf = load_rf_daily_csv(csv_path, n_days=4, offset=0)
    f2_rf = load_rf_daily_csv(csv_path, n_days=4, offset=4)
    np.testing.assert_allclose(f1_rf, np.array([1e-5, 2e-5, 3e-5, 4e-5]))
    np.testing.assert_allclose(f2_rf, np.array([5e-5, 6e-5, 7e-5, 8e-5]))

    # 2. Delisting haircut charged on rebalance bar (exec_lag=0) AND on non-finite last_valid target.
    ret_mat = np.zeros((10, 2), dtype=np.float64)
    vm_del = np.ones((10, 2), dtype=bool)
    vm_del[5:, 0] = False  # Asset 0 permanently exits on rebalance bar 5!
    ret_hc, evs = apply_terminal_delisting_haircuts(
        ret_mat, vm_del, tickers=["BAD", "GOOD"], delisting_haircut_map={"BAD": -0.55}
    )
    assert evs[0]["exit_bar"] == 5 and evs[0]["applied_bar"] == 5
    decs_reb = [
        _RebalanceDecision(
            step_idx=0, weights_simplex=np.array([1.0, 0.0]), leverage_c=1.0, radius=1.0, alpha_t=0.1,
            expected_return=0.0, ellipsoid_sigma=0.01, worst_case_loss=0.01, solver_ms=0.0,
            covered_joint=True, covered_portfolio_bound=True,
        ),
        _RebalanceDecision(
            step_idx=5, weights_simplex=np.array([0.0, 1.0]), leverage_c=1.0, radius=1.0, alpha_t=0.1,
            expected_return=0.0, ellipsoid_sigma=0.01, worst_case_loss=0.01, solver_ms=0.0,
            covered_joint=True, covered_portfolio_bound=True,
        ),
    ]
    r_net, _, _, _ = _simulate_daily_mtm_with_terminal(
        decs_reb, ret_hc, test_start_idx=0, rebalance_every=5, cost_bps=0.0,
        risk_free_annual=0.0, execution_lag_bars=0, delisting_events=evs,
    )
    assert r_net[5] == pytest.approx(-0.55, abs=1e-12)

    # Non-finite target at last_valid=4 applies haircut directly on bar 4 (no double count at bar 5).
    fin_mask = np.ones((10, 2), dtype=bool)
    fin_mask[4, 0] = False
    ret_hc_nan, evs_nan = apply_terminal_delisting_haircuts(
        ret_mat, vm_del, tickers=["BAD", "GOOD"], delisting_haircut_map={"BAD": -0.30}, targets_1d_finite=fin_mask
    )
    assert evs_nan[0]["applied_bar"] == 4 and ret_hc_nan[4, 0] == pytest.approx(-0.30)
    assert ret_hc_nan[5, 0] == 0.0
    r_net_nan, _, _, _ = _simulate_daily_mtm_with_terminal(
        decs_reb, ret_hc_nan, test_start_idx=0, rebalance_every=5, cost_bps=0.0,
        risk_free_annual=0.0, execution_lag_bars=0, delisting_events=evs_nan,
    )
    assert r_net_nan[4] == pytest.approx(-0.30, abs=1e-12)
    assert r_net_nan[5] == pytest.approx(0.0, abs=1e-12)

    # 3. Dropped-ticker risky weight rolls into cash_weight so sum(w) + c == 1.0.
    w_vec, c_val = _extract_initial_holdings(
        None, "Port-3", 5.0, 2,
        holdings_by_ticker={
            ("Port-3", 5.0): {"weights_risky": {"AAA": 0.35, "DROPPED": 0.50, "CCC": 0.05}, "cash_weight": 0.10}
        },
        tickers=["AAA", "CCC"],
    )
    assert w_vec is not None and c_val is not None
    np.testing.assert_allclose(w_vec, np.array([0.35, 0.05]))
    assert c_val == pytest.approx(0.60, abs=1e-12)
    assert float(np.sum(w_vec)) + c_val == pytest.approx(1.0, abs=1e-12)

    # 4. Non-uniform decision schedule respects next_start (does not overwrite bar 2!).
    decs_nonunif = [
        _RebalanceDecision(
            step_idx=0, weights_simplex=np.array([1.0, 0.0]), leverage_c=1.0, radius=1.0, alpha_t=0.1,
            expected_return=0.0, ellipsoid_sigma=0.01, worst_case_loss=0.01, solver_ms=0.0,
            covered_joint=True, covered_portfolio_bound=True,
        ),
        _RebalanceDecision(
            step_idx=2, weights_simplex=np.array([0.0, 1.0]), leverage_c=1.0, radius=1.0, alpha_t=0.1,
            expected_return=0.0, ellipsoid_sigma=0.01, worst_case_loss=0.01, solver_ms=0.0,
            covered_joint=True, covered_portfolio_bound=True,
        ),
    ]
    ret_nu = np.array([[0.01, 0.0], [0.01, 0.0], [0.0, 0.05], [0.0, 0.05]], dtype=np.float64)
    r_nu, _, w_term, _ = _simulate_daily_mtm_with_terminal(
        decs_nonunif, ret_nu, test_start_idx=0, rebalance_every=5, cost_bps=0.0,
        risk_free_annual=0.0, execution_lag_bars=0,
    )
    np.testing.assert_allclose(r_nu, np.array([0.01, 0.01, 0.05, 0.05]), atol=1e-12)
    np.testing.assert_allclose(w_term, np.array([0.0, 1.0]), atol=1e-12)

