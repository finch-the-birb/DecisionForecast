"""Deterministic unit tests for Wave 5.2 S2-C3(v) Track 4 extractor statistics.

Tests 5-seed equal-weight ensemble-return testing, studentized circular block-bootstrap
Ledoit-Wolf (2008) Sharpe tests, Romano-Wolf (2005, 2016) stepdown FWER p-values,
Bailey & López de Prado (2014) DSR / MinTRL, empirical rho / 80%-power MDES,
and legacy v2.2 fallback labeling in ``paper/scripts/extract_track4_numbers.py``.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from src.stage2.backtest import ledoit_wolf_sharpe_bootstrap_pvalue

REPO_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE_PATHS = (
    REPO_ROOT / "paper" / "scripts" / "extract_track4_numbers.py",
    Path("/home/finch/dev/DecisionForecast/paper/scripts/extract_track4_numbers.py"),
)


def _load_extractor_module() -> Any:
    for path in _CANDIDATE_PATHS:
        if path.exists():
            spec = importlib.util.spec_from_file_location("extract_track4_numbers", path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    pytest.skip(f"extract_track4_numbers.py not found in {[str(p) for p in _CANDIDATE_PATHS]}")


t4 = _load_extractor_module()


def _make_synthetic_stage2_report(
    run_id: str,
    strat_returns: dict[str, np.ndarray],
    *,
    cost_bps: float = 5.0,
    fake_pvals: dict[str, float] | None = None,
) -> dict[str, Any]:
    portfolios: list[dict[str, Any]] = []
    for sname, ret in strat_returns.items():
        std_r = float(np.std(ret, ddof=1))
        sr = math.sqrt(252.0) * (float(np.mean(ret)) / std_r) if std_r > 1e-12 else 0.0
        pv = fake_pvals.get(sname, 0.5) if fake_pvals else 0.5
        portfolios.append(
            {
                "strategy_name": sname,
                "cal_level": "Cal-4",
                "cost_bps": float(cost_bps),
                "net_annual_return": float(np.mean(ret) * 252.0),
                "net_annual_vol": float(std_r * math.sqrt(252.0)),
                "net_sharpe": float(sr),
                "sortino": float(sr),
                "max_drawdown": -0.10,
                "calmar": 1.0,
                "var_5pct": 0.015,
                "cvar_5pct": 0.022,
                "avg_one_way_turnover": 0.05,
                "avg_n_eff": 30.0,
                "avg_leverage_c": 1.0,
                "joint_coverage": 0.91,
                "portfolio_bound_coverage": 0.92,
                "avg_radius": 5.0,
                "avg_solver_ms": 12.0,
                "lw_pval_vs_ew": pv,
                "lw_pval_vs_lw_minvar": pv,
                "lw_pval_vs_lw_minvar_capped": pv,
            }
        )
    return {
        "run_id": run_id,
        "calibration_ladder": {
            "Cal-4": {
                "joint_coverage": 0.91,
                "portfolio_bound_coverage": 0.92,
                "avg_radius": 5.0,
            }
        },
        "portfolios": portfolios,
        "folds": {
            "fold_1_2021": {"portfolios": portfolios},
            "fold_2_2022": {"portfolios": portfolios},
            "fold_3_2023": {"portfolios": portfolios},
        },
    }


def test_ensemble_daily_returns_averaging_and_validation() -> None:
    rng = np.random.default_rng(7)
    per_seed = [rng.normal(0.0004, 0.01, size=250) for _ in range(5)]
    ens = t4.compute_ensemble_daily_returns(per_seed)
    expected = np.mean(np.stack(per_seed, axis=0), axis=0)
    assert ens.shape == (250,)
    assert ens.dtype == np.float64
    np.testing.assert_allclose(ens, expected, rtol=0.0, atol=1e-15)

    # Ensemble idiosyncratic noise variance strictly drops vs single seed
    common = rng.normal(0.0003, 0.008, size=500)
    noisy_seeds = [common + rng.normal(0.0, 0.006, size=500) for _ in range(5)]
    ens_noisy = t4.compute_ensemble_daily_returns(noisy_seeds)
    assert float(np.var(ens_noisy - common)) < float(np.var(noisy_seeds[0] - common)) / 3.0

    with pytest.raises(ValueError, match="non-empty"):
        t4.compute_ensemble_daily_returns([])
    with pytest.raises(ValueError, match="Mismatched"):
        t4.compute_ensemble_daily_returns([np.zeros(10), np.zeros(12)])
    with pytest.raises(ValueError, match="non-finite"):
        t4.compute_ensemble_daily_returns([np.array([0.0, np.nan]), np.array([0.0, 0.1])])


def test_load_daily_net_returns_npz_and_json_fallbacks(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_npz"
    run_dir.mkdir()
    report_path = run_dir / "stage2_report.json"
    r_p3 = np.linspace(-0.01, 0.01, 20)
    r_ew = np.linspace(-0.02, 0.02, 20)
    np.savez(
        run_dir / "daily_returns.npz",
        **{
            "Port-3__5bps": r_p3,
            "equal_weight_1_n_5bps": r_ew,
            "Port-3+LoRA@10bps": r_p3 * 1.1,
            "dates": np.arange(20),
            "tickers": np.array(["AAPL", "MSFT"]),
            "rf_daily": np.full(20, 0.0001),
            "strategy_keys": np.array(["Port-3__5bps", "equal_weight_1_n__5bps"]),
            "n_days": np.array(20),
        },
    )
    loaded = t4.load_daily_net_returns(report_path, report=None)
    for ignored in ("dates", "tickers", "rf_daily", "strategy_keys", "n_days"):
        assert ignored not in loaded
    np.testing.assert_allclose(loaded["Port-3"]["5bps"], r_p3)
    np.testing.assert_allclose(loaded["equal_weight_1_n"]["5bps"], r_ew)
    np.testing.assert_allclose(loaded["Port-3+LoRA"]["10bps"], r_p3 * 1.1)

    # JSON top-level nested fallback
    json_dir = tmp_path / "run_json"
    json_dir.mkdir()
    loaded_nested = t4.load_daily_net_returns(
        json_dir / "stage2_report.json",
        report={"daily_net_returns": {"Port-5": {"5bps": r_p3.tolist()}}},
    )
    np.testing.assert_allclose(loaded_nested["Port-5"]["5bps"], r_p3)

    # Per-portfolio row fallback
    loaded_row = t4.load_daily_net_returns(
        json_dir / "stage2_report.json",
        report={"portfolios": [{"strategy_name": "Port-4", "cost_bps": 5.0, "daily_net_returns": r_ew.tolist()}]},
    )
    np.testing.assert_allclose(loaded_row["Port-4"]["5bps"], r_ew)


def test_ledoit_wolf_sharpe_test_matches_stage2_backtest_and_bounds() -> None:
    rng = np.random.default_rng(123)
    ret_b = rng.normal(0.0002, 0.012, size=725)
    ret_a = ret_b * 0.8 + rng.normal(0.0008, 0.007, size=725)

    delta_ref, pval_ref = ledoit_wolf_sharpe_bootstrap_pvalue(
        ret_a, ret_b, block_len=10, n_boot=1000, seed=42
    )
    res = t4.ledoit_wolf_sharpe_test(ret_a, ret_b, block_len=10, n_boot=1000, seed=42)
    assert math.isclose(res["delta_sharpe"], delta_ref, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res["p_value"], pval_ref, rel_tol=1e-12, abs_tol=1e-12)
    assert 0.0 < res["p_value"] <= 1.0

    # Identical series -> delta = 0, p = 1
    ident = t4.ledoit_wolf_sharpe_test(ret_b, ret_b, block_len=10, n_boot=500, seed=42)
    assert ident["delta_sharpe"] == 0.0
    assert ident["p_value"] == 1.0

    # Constant series -> safe p = 1
    const = t4.ledoit_wolf_sharpe_test(np.full(100, 0.001), ret_b[:100], block_len=10, n_boot=200, seed=42)
    assert const["p_value"] == 1.0

    # Strongly dominating series at n_boot=5000
    ret_dom = ret_b + 0.004
    dom = t4.ledoit_wolf_sharpe_test(ret_dom, ret_b, block_len=10, n_boot=5000, seed=42)
    assert dom["delta_sharpe"] > 1.0
    assert dom["p_value"] < 0.01


def test_romano_wolf_stepdown_monotonicity_and_fwer() -> None:
    rng = np.random.default_rng(2025)
    t_len = 600
    bench = rng.normal(0.0001, 0.010, size=t_len)
    # 1 strongly dominating, 1 moderate/weak, 3 noise perturbations, 1 identical
    strat_strong = bench * 0.9 + 0.0030 + rng.normal(0.0, 0.003, size=t_len)
    strat_mod = bench * 0.9 + 0.0006 + rng.normal(0.0, 0.004, size=t_len)
    strat_null1 = bench + rng.normal(0.0, 0.003, size=t_len)
    strat_null2 = bench + rng.normal(0.0, 0.003, size=t_len)
    strat_null3 = bench + rng.normal(0.0, 0.003, size=t_len)

    pairs = [
        ("strong", strat_strong, bench),
        ("mod", strat_mod, bench),
        ("null_1", strat_null1, bench),
        ("null_2", strat_null2, bench),
        ("null_3", strat_null3, bench),
        ("identical", bench, bench),
    ]
    rw = t4.romano_wolf_stepdown(pairs, block_len=10, n_boot=2000, seed=42)
    assert set(rw.keys()) == {p[0] for p in pairs}

    # Bound invariant: 0 < p_raw <= p_rw <= 1.0
    for item in rw.values():
        assert 0.0 < item["p_raw"] <= item["p_rw"] <= 1.0

    # Monotone stepdown ordering along descending t_stat
    ordered = sorted(rw.values(), key=lambda d: d["step_rank"])
    for i in range(len(ordered) - 1):
        assert ordered[i]["t_stat"] >= ordered[i + 1]["t_stat"] - 1e-12
        assert ordered[i]["p_rw"] <= ordered[i + 1]["p_rw"] + 1e-12

    # Key inferential properties
    assert rw["strong"]["p_rw"] < 0.05
    assert rw["identical"]["p_raw"] == 1.0
    assert rw["identical"]["p_rw"] == 1.0

    # Degenerate identical series must not distort active hypotheses' p_rw
    rw_no_ident = t4.romano_wolf_stepdown(pairs[:-1], block_len=10, n_boot=2000, seed=42)
    for key in ("strong", "mod", "null_1", "null_2", "null_3"):
        assert math.isclose(rw[key]["p_rw"], rw_no_ident[key]["p_rw"], rel_tol=0.0, abs_tol=1e-12)


def test_dsr_mintrl_exact_gaussian_and_multiple_trials() -> None:
    rng = np.random.default_rng(99)
    r = rng.normal(0.0010, 0.0100, size=750)
    sr_d = float(np.mean(r)) / float(np.std(r, ddof=1))
    skew = float(stats.skew(r, bias=False))
    kurt_p = float(stats.kurtosis(r, fisher=False, bias=False))
    var_f = 1.0 - skew * sr_d + 0.25 * (kurt_p - 1.0) * sr_d * sr_d
    expected_psr = float(stats.norm.cdf(sr_d * math.sqrt(len(r) - 1) / math.sqrt(var_f)))
    z95 = float(stats.norm.ppf(0.95))
    expected_mintrl = 1.0 + var_f * ((z95 / sr_d) ** 2)

    single = t4.compute_dsr_and_mintrl(r, n_trials=1, confidence=0.95)
    assert math.isclose(single["dsr"], expected_psr, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(single["psr_zero"], expected_psr, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(single["mintrl_days"], expected_mintrl, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(single["mintrl_years"], expected_mintrl / 252.0, rel_tol=1e-12, abs_tol=1e-12)
    assert abs(single["kurtosis_pearson"] - 3.0) < 0.6

    # Multiple-trial deflation matches Bailey & López de Prado (2014) Eq. (6)
    n_trials = 15
    sr_std = 0.025
    emc = float(np.euler_gamma)
    expected_sr0 = sr_std * (
        (1.0 - emc) * float(stats.norm.ppf(1.0 - 1.0 / n_trials))
        + emc * float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    )
    multi = t4.compute_dsr_and_mintrl(r, n_trials=n_trials, sr_trials_std_daily=sr_std, confidence=0.95)
    assert math.isclose(multi["sr0_daily"], expected_sr0, rel_tol=1e-12, abs_tol=1e-12)
    assert multi["dsr"] < single["dsr"]
    assert multi["mintrl_days"] > single["mintrl_days"]

    # Negative returns -> MinTRL = inf
    neg = t4.compute_dsr_and_mintrl(-np.abs(r) - 1e-4, n_trials=1)
    assert math.isinf(neg["mintrl_days"])
    assert neg["dsr"] < 0.01

    # Negative skew + fat tail lowers PSR relative to Gaussian (skew=0, kurt=3) with same moments
    skewed = np.concatenate([rng.normal(0.0020, 0.005, size=700), rng.normal(-0.04, 0.01, size=50)])
    res_sk = t4.compute_dsr_and_mintrl(skewed, n_trials=1)
    sr_sk = float(np.mean(skewed)) / float(np.std(skewed, ddof=1))
    gauss_psr = float(stats.norm.cdf(sr_sk * math.sqrt(len(skewed) - 1) / math.sqrt(1.0 + 0.5 * sr_sk * sr_sk)))
    assert res_sk["skewness"] < -1.0
    assert res_sk["kurtosis_pearson"] > 6.0
    assert res_sk["psr_zero"] < gauss_psr


def test_empirical_rho_and_80pct_power_mdes() -> None:
    # Construct paired arrays with exact correlation rho = 0.75 and rho = 0.90 at T = 725
    rng = np.random.default_rng(314)
    t_len = 725
    z1 = rng.standard_normal(t_len)
    z2 = rng.standard_normal(t_len)
    # Orthogonalize z2 against z1
    z1 = (z1 - z1.mean()) / z1.std(ddof=1)
    z2 = z2 - float(np.dot(z1, z2) / np.dot(z1, z1)) * z1
    z2 = (z2 - z2.mean()) / z2.std(ddof=1)

    for target_rho, lo, hi in ((0.75, 1.05, 1.25), (0.90, 0.65, 0.80)):
        a = 0.01 * z1
        b = 0.01 * (target_rho * z1 + math.sqrt(1.0 - target_rho**2) * z2)
        res = t4.compute_empirical_rho_and_mdes(a, b, alpha=0.05, power=0.80, sr_ref_daily=0.0)
        assert math.isclose(res["rho"], target_rho, rel_tol=0.0, abs_tol=1e-12)
        z_sum = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))
        expected_mdes = z_sum * math.sqrt(252.0 / t_len) * math.sqrt(2.0 * (1.0 - target_rho))
        assert math.isclose(res["mdes_ann"], expected_mdes, rel_tol=1e-12, abs_tol=1e-12)
        assert lo <= res["mdes_ann"] <= hi

    # Higher correlation yields strictly lower MDES
    res_ident = t4.compute_empirical_rho_and_mdes(z1, z1)
    assert math.isclose(res_ident["rho"], 1.0, abs_tol=1e-12)
    assert math.isclose(res_ident["mdes_ann"], 0.0, abs_tol=1e-12)


def test_agg_stage2_group_v24_ensemble_and_v22_legacy_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    t_len = 300
    base_ew = rng.normal(0.0001, 0.012, size=t_len)
    base_lw = base_ew * 0.85 + rng.normal(0.0002, 0.005, size=t_len)
    base_lwc = base_ew * 0.90 + rng.normal(0.00015, 0.004, size=t_len)

    # 1. v2.4 group with 5 seeds + companion daily_returns.npz
    v24_paths: list[str] = []
    for s in (42, 123, 456, 789, 2024):
        s_rng = np.random.default_rng(s)
        r_dir = tmp_path / f"v24_s{s}"
        r_dir.mkdir()
        strats = {
            "equal_weight_1_n": base_ew,
            "ledoit_wolf_min_var": base_lw,
            "ledoit_wolf_min_var_capped": base_lwc,
            "Port-3": base_ew * 0.7 + s_rng.normal(0.0018, 0.004, size=t_len),
            "Port-3+LoRA": base_ew * 0.7 + s_rng.normal(0.0020, 0.004, size=t_len),
            "Port-4": base_ew * 0.75 + s_rng.normal(0.0006, 0.005, size=t_len),
            "Port-5": base_ew * 0.75 + s_rng.normal(0.0015, 0.005, size=t_len),
        }
        # Deliberately set bogus per-seed p-values to confirm arithmetic averaging is NOT used!
        report = _make_synthetic_stage2_report(
            f"v24_s{s}",
            strats,
            cost_bps=5.0,
            fake_pvals={k: 0.777 for k in strats},
        )
        rp = r_dir / "stage2_report.json"
        rp.write_text(json.dumps(report), encoding="utf-8")
        np.savez(
            r_dir / "daily_returns.npz",
            **{f"{k}__5bps": v for k, v in strats.items()},
        )
        v24_paths.append(str(rp))

    agg_v24, ens_series = t4.agg_stage2_group(
        v24_paths,
        n_boot=500,
        block_len=10,
        seed=42,
        return_ensemble_series=True,
    )
    assert agg_v24["ensemble_testing_mode"] == "ensemble_return_bootstrap"
    p3_entry = agg_v24["portfolios"]["Port-3"]["5bps"]
    assert p3_entry["lw_pval_vs_ew"]["method"] == "ensemble_return_bootstrap"
    assert p3_entry["lw_pval_vs_ew"]["mean"] != pytest.approx(0.777, abs=1e-3)
    assert p3_entry["lw_pval_vs_ew"]["mean"] < 0.05
    assert p3_entry["lw_pval_vs_ew"]["mean"] <= p3_entry["rw_pval_vs_ew"] <= 1.0
    assert 0.0 <= p3_entry["ensemble_dsr"] <= 1.0
    assert p3_entry["lw_pval_vs_ew"]["mdes_ann"] > 0.0
    assert "port3_lora_vs_port3" in agg_v24["paired_controls"]["5bps"]
    assert "port5_vs_port4" in agg_v24["paired_controls"]["5bps"]
    assert "Port-3" in ens_series and "5bps" in ens_series["Port-3"]

    # Cross-group paired control (Neural+LoRA vs GARCH-X+LoRA)
    garch_lora = base_ew * 0.7 + rng.normal(0.0005, 0.004, size=t_len)
    cross = t4.compute_cross_group_paired_controls(
        {
            "v24_patchtst_msgca_h10_k5": ens_series,
            "v24_garch_x_h10_k5": {"Port-3+LoRA": {"5bps": garch_lora}},
        },
        n_boot=300,
        block_len=10,
        seed=42,
    )
    ck = "v24_patchtst_msgca_h10_k5_vs_v24_garch_x_h10_k5__Port-3+LoRA__5bps"
    assert ck in cross
    assert cross[ck]["delta_sharpe"] > 0.0
    assert 0.0 < cross[ck]["p_value"] <= 1.0

    # 2. Legacy v2.2 group WITHOUT daily_returns.npz -> explicit warning & fallback label
    v22_paths: list[str] = []
    for s in (42, 123):
        r_dir = tmp_path / f"v22_s{s}"
        r_dir.mkdir()
        report = _make_synthetic_stage2_report(
            f"v22_s{s}",
            {"equal_weight_1_n": base_ew, "Port-3": base_lw},
            cost_bps=5.0,
            fake_pvals={"equal_weight_1_n": 1.0, "Port-3": 0.42},
        )
        rp = r_dir / "stage2_report.json"
        rp.write_text(json.dumps(report), encoding="utf-8")
        v22_paths.append(str(rp))

    with pytest.warns(UserWarning, match="legacy_arithmetic_mean_untested"):
        agg_v22 = t4.agg_stage2_group(v22_paths)
    assert agg_v22["ensemble_testing_mode"] == "legacy_arithmetic_mean_untested"
    p3_leg = agg_v22["portfolios"]["Port-3"]["5bps"]["lw_pval_vs_ew"]
    assert p3_leg["method"] == "legacy_arithmetic_mean_untested"
    assert math.isclose(p3_leg["mean"], 0.42, abs_tol=1e-12)
    assert t4.fmt_p(p3_leg["mean"], method=p3_leg["method"]) == "0.420*"


def test_agg_stage2_group_subtracts_rf_daily_and_config_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    t_len = 504
    # Realistic rising 2022-2023 T-bill rate (0% -> 5.5%/yr)
    rf_daily = np.linspace(0.0, 0.055 / 252.0, t_len)
    # Construct zero-excess-mean standardized noise, scaled to low-vol (8%) vs high-vol (20%)
    z = rng.standard_normal(t_len)
    z = (z - z.mean()) / z.std(ddof=1)
    exc_low = (0.08 / math.sqrt(252.0)) * z
    exc_high = (0.20 / math.sqrt(252.0)) * z
    # Both have identical TRUE excess Sharpe (0.0), so raw returns have huge positive low-vol bias!
    raw_ew = exc_high + rf_daily
    raw_p3 = exc_low + rf_daily
    raw_p3_lora = exc_low * 1.0 + 0.0004 + rf_daily

    # Case A: rf_daily stored in daily_returns.npz
    paths_npz: list[str] = []
    for s in (42, 123):
        r_dir = tmp_path / f"rf_npz_s{s}"
        r_dir.mkdir()
        strats = {
            "equal_weight_1_n": raw_ew,
            "Port-3": raw_p3,
            "Port-3+LoRA": raw_p3_lora,
        }
        report = _make_synthetic_stage2_report(f"rf_npz_s{s}", strats, cost_bps=5.0)
        rp = r_dir / "stage2_report.json"
        rp.write_text(json.dumps(report), encoding="utf-8")
        np.savez(
            r_dir / "daily_returns.npz",
            rf_daily=rf_daily,
            **{f"{k}__5bps": v for k, v in strats.items()},
        )
        paths_npz.append(str(rp))

    agg_rf, ens_excess = t4.agg_stage2_group(
        paths_npz, n_boot=300, block_len=10, seed=42, return_ensemble_series=True
    )
    meta = agg_rf["ensemble_tests"]["5bps"]
    assert meta["rf_subtracted"] is True
    assert math.isclose(meta["rf_annual_mean"], float(np.mean(rf_daily) * 252.0), rel_tol=1e-12)
    # Excess series returned matches raw - rf_daily exactly
    np.testing.assert_allclose(ens_excess["Port-3"]["5bps"], exc_low, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(ens_excess["equal_weight_1_n"]["5bps"], exc_high, rtol=0.0, atol=1e-15)
    # Without rf bias, Port-3 vs EW excess Sharpe difference is ~0 (NOT +0.24 from raw returns!)
    p3_vs_ew = agg_rf["portfolios"]["Port-3"]["5bps"]["lw_pval_vs_ew"]
    assert p3_vs_ew["rf_subtracted"] is True
    assert abs(p3_vs_ew["delta_sharpe"]) < 1e-10
    assert p3_vs_ew["mean"] == 1.0
    assert agg_rf["portfolios"]["Port-3"]["5bps"]["ensemble_sharpe"] == pytest.approx(0.0, abs=1e-10)
    # DSR/MinTRL & paired control match manual excess-return call exactly
    manual_paired = t4.ledoit_wolf_sharpe_test(
        raw_p3_lora - rf_daily, raw_p3 - rf_daily, block_len=10, n_boot=300, seed=42
    )
    paired_out = agg_rf["paired_controls"]["5bps"]["port3_lora_vs_port3"]
    assert math.isclose(paired_out["delta_sharpe"], manual_paired["delta_sharpe"], abs_tol=1e-12)
    assert math.isclose(paired_out["p_value"], manual_paired["p_value"], abs_tol=1e-12)

    # Case B: fallback to report["config"]["risk_free_annual"] when rf_daily absent from npz
    paths_cfg: list[str] = []
    rf_ann = 0.03
    rf_const = np.full(t_len, rf_ann / 252.0)
    for s in (42, 123):
        r_dir = tmp_path / f"rf_cfg_s{s}"
        r_dir.mkdir()
        strats = {"equal_weight_1_n": exc_high + rf_const, "Port-3": exc_low + rf_const}
        report = _make_synthetic_stage2_report(f"rf_cfg_s{s}", strats, cost_bps=5.0)
        report["config"] = {"risk_free_annual": rf_ann}
        rp = r_dir / "stage2_report.json"
        rp.write_text(json.dumps(report), encoding="utf-8")
        np.savez(r_dir / "daily_returns.npz", **{f"{k}__5bps": v for k, v in strats.items()})
        paths_cfg.append(str(rp))

    agg_cfg = t4.agg_stage2_group(paths_cfg, n_boot=200, block_len=10, seed=42)
    assert agg_cfg["ensemble_tests"]["5bps"]["rf_subtracted"] is True
    assert math.isclose(agg_cfg["ensemble_tests"]["5bps"]["rf_annual_mean"], rf_ann, rel_tol=1e-12)
    assert abs(agg_cfg["portfolios"]["Port-3"]["5bps"]["lw_pval_vs_ew"]["delta_sharpe"]) < 1e-10
    assert abs(agg_cfg["portfolios"]["Port-3"]["5bps"]["ensemble_sharpe"]) < 1e-10

    # Case C: mismatched rf_daily length raises ValueError loudly
    bad_dir = tmp_path / "rf_bad"
    bad_dir.mkdir()
    bad_strats = {"equal_weight_1_n": raw_ew, "Port-3": raw_p3}
    bad_rp = bad_dir / "stage2_report.json"
    bad_rp.write_text(json.dumps(_make_synthetic_stage2_report("rf_bad", bad_strats)), encoding="utf-8")
    np.savez(
        bad_dir / "daily_returns.npz",
        rf_daily=rf_daily[:-5],
        **{f"{k}__5bps": v for k, v in bad_strats.items()},
    )
    with pytest.raises(ValueError, match="rf_daily length mismatch"):
        t4.agg_stage2_group([str(bad_rp)], n_boot=100, block_len=10, seed=42)

