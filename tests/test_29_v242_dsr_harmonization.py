"""Unit tests for harmonized DSR `n_trials` and correlation-adjusted `N_eff` (Bailey & Lopez de Prado 2014, Appendix A.3)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.stage2.backtest import (
    DEFAULT_DSR_N_TRIALS_REF,
    _apply_multiplicity_metrics,
    compute_dsr_and_mintrl,
    compute_effective_n_trials,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_track4_extractor() -> Any:
    path = REPO_ROOT / "paper" / "scripts" / "extract_track4_numbers.py"
    spec = importlib.util.spec_from_file_location("extract_track4_numbers_dsr_harm", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_orthogonal_series(n_obs: int, n_series: int, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_obs, n_series))
    x = x - np.mean(x, axis=0, keepdims=True)
    q, _ = np.linalg.qr(x)
    # Give distinct means/scales so cross-trial Sharpe std is strictly positive.
    return [q[:, j] * 0.15 + 0.0005 * float(j + 1) for j in range(n_series)]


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


def _write_run_fixture(tmp_path: Path, run_id: str, strats: dict[str, np.ndarray], cost_bps: float = 5.0) -> str:
    rdir = tmp_path / run_id
    rdir.mkdir()
    rp = rdir / "stage2_report.json"
    rp.write_text(json.dumps(_make_synthetic_report(run_id, strats, cost_bps=cost_bps)), encoding="utf-8")
    np.savez(
        rdir / "daily_returns.npz",
        **{f"{k}__{cost_bps:g}bps": v for k, v in strats.items()},  # type: ignore[arg-type]
    )
    return str(rp)


def test_effective_n_trials_perfect_corr_orthogonal_and_degenerate() -> None:
    t4 = _load_track4_extractor()
    rng = np.random.default_rng(123)
    base = rng.normal(0.0005, 0.01, size=250)

    # Perfectly correlated (including positive affine rescalings) -> N_eff == 1.0
    perfect = [base, 2.5 * base + 0.001, 0.4 * base - 0.0002, base * 1.1]
    assert compute_effective_n_trials(perfect) == pytest.approx(1.0, abs=1e-12)
    assert t4.compute_effective_n_trials(perfect) == pytest.approx(1.0, abs=1e-12)

    # Orthogonal (corr == I_N) -> N_eff == N
    for n_strats in (2, 5, 14):
        ortho = _make_orthogonal_series(300, n_strats, seed=10 + n_strats)
        assert compute_effective_n_trials(ortho) == pytest.approx(float(n_strats), abs=1e-10)
        assert t4.compute_effective_n_trials(ortho) == pytest.approx(float(n_strats), abs=1e-10)

    # Degenerate inputs -> 1.0
    const = np.full(100, 0.001, dtype=np.float64)
    short = np.array([0.01, -0.01, 0.02], dtype=np.float64)
    for deg in ([], [base], [const, const], [const, base], [short, short]):
        assert compute_effective_n_trials(deg) == pytest.approx(1.0, abs=1e-12)
        assert t4.compute_effective_n_trials(deg) == pytest.approx(1.0, abs=1e-12)

    # Partially correlated series -> exact match with tr(C)^2 / tr(C^2)
    noise_mat = rng.normal(0.0, 0.01, size=(300, 5))
    common = rng.normal(0.0, 0.01, size=(300, 1))
    corr_series = [common[:, 0] + 0.5 * noise_mat[:, j] for j in range(5)]
    c_mat = np.corrcoef(np.column_stack(corr_series), rowvar=False)
    expected_neff = float((np.trace(c_mat) ** 2) / np.trace(c_mat @ c_mat))
    neff_bt = compute_effective_n_trials(corr_series)
    neff_t4 = t4.compute_effective_n_trials(corr_series)
    assert 1.0 < expected_neff < 5.0
    assert neff_bt == pytest.approx(expected_neff, abs=1e-12)
    assert neff_t4 == pytest.approx(expected_neff, abs=1e-12)


def test_compute_dsr_continuous_n_trials_parity_and_low_neff_guard() -> None:
    t4 = _load_track4_extractor()
    rng = np.random.default_rng(42)
    ret = rng.normal(0.0012, 0.01, size=400)
    sr_std = 0.025

    for n_val in (1, 1.05, 1.2, 1.5, 2.0, 3.7, 5, 14):
        dsr_bt, _ = compute_dsr_and_mintrl(ret, n_trials=n_val, sr_trials_std_daily=sr_std)
        dm_t4 = t4.compute_dsr_and_mintrl(ret, n_trials=n_val, sr_trials_std_daily=sr_std)
        assert dsr_bt is not None
        assert dsr_bt == pytest.approx(dm_t4["dsr"], abs=1e-12)
        assert 0.0 <= dsr_bt <= 1.0
        # Multi-trial penalty must never lower the Sharpe hurdle below zero.
        assert dm_t4["sr0_daily"] >= 0.0

    # Exact order-statistic E[max(Z_1,...,Z_m)] is strictly positive and strictly increasing for all m > 1.
    dsr_1, _ = compute_dsr_and_mintrl(ret, n_trials=1.0, sr_trials_std_daily=sr_std)
    dsr_105, _ = compute_dsr_and_mintrl(ret, n_trials=1.05, sr_trials_std_daily=sr_std)
    dsr_2, _ = compute_dsr_and_mintrl(ret, n_trials=2.0, sr_trials_std_daily=sr_std)
    assert dsr_1 is not None and dsr_105 is not None and dsr_2 is not None
    assert dsr_1 > dsr_105 > dsr_2


def test_dsr_matched_n14_invariance_5_vs_14_portfolios_backtest_and_extractor(tmp_path: Path) -> None:
    t4 = _load_track4_extractor()
    assert DEFAULT_DSR_N_TRIALS_REF == 14
    assert t4.DEFAULT_DSR_N_TRIALS_REF == 14

    rng = np.random.default_rng(2026)
    t_len = 400
    ew = rng.normal(0.0001, 0.011, size=t_len)
    common = rng.normal(0.0008, 0.008, size=t_len)

    # 14 distinct Port-* candidates (full LoRA run) sharing the first 5 candidates with --skip-lora
    port_names_14 = [f"Port-{k}" for k in range(14)]
    ports_14: dict[str, np.ndarray] = {}
    for idx, pname in enumerate(port_names_14):
        drift = 0.0001 * float(idx - 6)
        ports_14[pname] = common * 0.85 + drift + rng.normal(0.0, 0.003, size=t_len)

    strats_5: dict[str, np.ndarray] = {"equal_weight_1_n": ew}
    for pname in port_names_14[:5]:
        strats_5[pname] = ports_14[pname]

    strats_14: dict[str, np.ndarray] = {"equal_weight_1_n": ew, **ports_14}

    # Shared reference cross-trial Sharpe std (simulating matched dispersion comparison)
    ref_sr_std = float(
        np.std([float(np.mean(ports_14[k])) / float(np.std(ports_14[k], ddof=1)) for k in port_names_14], ddof=1)
    )

    # --- src/stage2/backtest.py: _apply_multiplicity_metrics ---
    sum_5: list[dict[str, Any]] = [{"strategy_name": n, "cost_bps": 5.0} for n in strats_5]
    sum_14: list[dict[str, Any]] = [{"strategy_name": n, "cost_bps": 5.0} for n in strats_14]
    mt_5 = _apply_multiplicity_metrics(
        sum_5,
        {(n, 5.0): a for n, a in strats_5.items()},
        rf_daily_vec=np.zeros(t_len, dtype=np.float64),
        bootstrap_block_len=10,
        bootstrap_reps=100,
        seed=42,
        sr_trials_std_ref_daily=ref_sr_std,
    )
    mt_14 = _apply_multiplicity_metrics(
        sum_14,
        {(n, 5.0): a for n, a in strats_14.items()},
        rf_daily_vec=np.zeros(t_len, dtype=np.float64),
        bootstrap_block_len=10,
        bootstrap_reps=100,
        seed=42,
        sr_trials_std_ref_daily=ref_sr_std,
    )

    assert mt_5["5bps"]["n_trials"] == 5
    assert mt_5["5bps"]["n_trials_intra_run"] == 5
    assert mt_5["5bps"]["n_trials_matched_n14"] == 14
    assert mt_5["5bps"]["dsr_matched_n14_sr_std_source"] == "explicit_ref"
    assert mt_14["5bps"]["n_trials"] == 14
    assert mt_14["5bps"]["n_trials_intra_run"] == 14
    assert mt_14["5bps"]["n_trials_matched_n14"] == 14

    by_5 = {s["strategy_name"]: s for s in sum_5}
    by_14 = {s["strategy_name"]: s for s in sum_14}

    for pname in port_names_14[:5]:
        # Matched DSR@14 is EXACTLY identical between the 5-portfolio and 14-portfolio runs.
        assert by_5[pname]["dsr_matched_n14"] == pytest.approx(by_14[pname]["dsr_matched_n14"], abs=1e-12)
        assert mt_5["5bps"]["dsr_harmonized"][pname]["dsr_matched_n14"] == pytest.approx(
            mt_14["5bps"]["dsr_harmonized"][pname]["dsr_matched_n14"], abs=1e-12
        )
        # Legacy `dsr` equals `dsr_intra_run_n_trials` when no override is supplied.
        assert by_5[pname]["dsr"] == pytest.approx(by_5[pname]["dsr_intra_run_n_trials"], abs=1e-12)
        assert by_14[pname]["dsr"] == pytest.approx(by_14[pname]["dsr_intra_run_n_trials"], abs=1e-12)
        # Effective trials bounded in [1, N_intra].
        assert 1.0 <= by_5[pname]["n_eff_trials"] <= 5.0
        assert 1.0 <= by_14[pname]["n_eff_trials"] <= 14.0
        assert 0.0 <= by_5[pname]["dsr_n_eff"] <= 1.0
        assert 0.0 <= by_14[pname]["dsr_n_eff"] <= 1.0

    # --- paper/scripts/extract_track4_numbers.py: agg_stage2_group ---
    rp_5 = _write_run_fixture(tmp_path, "skip_lora_5", strats_5)
    rp_14 = _write_run_fixture(tmp_path, "full_lora_14", strats_14)
    agg_5 = t4.agg_stage2_group([rp_5], n_boot=100, block_len=10, seed=42, sr_trials_std_ref_daily=ref_sr_std)
    agg_14 = t4.agg_stage2_group([rp_14], n_boot=100, block_len=10, seed=42, sr_trials_std_ref_daily=ref_sr_std)

    em_5 = agg_5["ensemble_tests"]["5bps"]
    em_14 = agg_14["ensemble_tests"]["5bps"]
    assert em_5["n_trials"] == 5
    assert em_5["n_trials_intra_run"] == 5
    assert em_5["n_trials_matched_n14"] == 14
    assert 1.0 <= em_5["n_eff_trials"] <= 5.0
    assert em_14["n_trials"] == 14
    assert em_14["n_trials_intra_run"] == 14
    assert em_14["n_trials_matched_n14"] == 14
    assert 1.0 <= em_14["n_eff_trials"] <= 14.0

    for pname in port_names_14[:5]:
        p5 = agg_5["portfolios"][pname]["5bps"]
        p14 = agg_14["portfolios"][pname]["5bps"]
        dm5 = em_5["dsr_mintrl"][pname]
        dm14 = em_14["dsr_mintrl"][pname]
        for key in ("dsr_intra_run_n_trials", "dsr_matched_n14", "dsr_n_eff", "n_eff_trials"):
            assert key in p5 and math.isfinite(p5[key])
            assert key in dm5 and math.isfinite(dm5[key])
            assert p5[key] == pytest.approx(dm5[key], abs=1e-12)
        assert 0.0 <= p5["dsr_intra_run_n_trials"] <= 1.0
        assert 0.0 <= p5["dsr_matched_n14"] <= 1.0
        assert 0.0 <= p5["dsr_n_eff"] <= 1.0
        assert 1.0 <= p5["n_eff_trials"] <= 5.0
        assert p5["dsr_matched_n14"] == pytest.approx(p14["dsr_matched_n14"], abs=1e-12)
        assert dm5["dsr_matched_n14"] == pytest.approx(dm14["dsr_matched_n14"], abs=1e-12)

    # Without explicit ref sr_trials_std, same intra-run std implies monotonic ordering:
    # dsr_n_eff >= dsr_intra_run_n_trials >= dsr_matched_n14
    agg_5_default = t4.agg_stage2_group([rp_5], n_boot=100, block_len=10, seed=42)
    em_5_def = agg_5_default["ensemble_tests"]["5bps"]
    assert em_5_def["dsr_matched_n14_sr_std_source"] == "intra_run"
    for pname in port_names_14[:5]:
        p5d = agg_5_default["portfolios"][pname]["5bps"]
        assert p5d["dsr_n_eff"] >= p5d["dsr_intra_run_n_trials"] - 1e-12
        assert p5d["dsr_intra_run_n_trials"] >= p5d["dsr_matched_n14"] - 1e-12


def test_dsr_n_trials_override_and_over_14_reference(tmp_path: Path) -> None:
    t4 = _load_track4_extractor()
    rng = np.random.default_rng(99)
    t_len = 300
    # 5 candidate portfolios + 1 benchmark
    strats_5: dict[str, np.ndarray] = {"equal_weight_1_n": rng.normal(0.0001, 0.01, size=t_len)}
    for k in range(5):
        strats_5[f"Port-{k}"] = rng.normal(0.0006 + 0.0002 * k, 0.009, size=t_len)

    # Explicit dsr_n_trials=14 overrides `dsr` / `ensemble_dsr` while preserving intra-run field.
    summaries: list[dict[str, Any]] = [{"strategy_name": n, "cost_bps": 5.0} for n in strats_5]
    mt_ovr = _apply_multiplicity_metrics(
        summaries,
        {(n, 5.0): a for n, a in strats_5.items()},
        rf_daily_vec=np.zeros(t_len, dtype=np.float64),
        bootstrap_block_len=10,
        bootstrap_reps=100,
        seed=42,
        dsr_n_trials=14,
    )
    assert mt_ovr["5bps"]["n_trials"] == 14
    assert mt_ovr["5bps"]["n_trials_intra_run"] == 5
    by_name = {s["strategy_name"]: s for s in summaries}
    assert by_name["Port-3"]["dsr"] == pytest.approx(by_name["Port-3"]["dsr_matched_n14"], abs=1e-12)
    assert by_name["Port-3"]["dsr_intra_run_n_trials"] > by_name["Port-3"]["dsr_matched_n14"]

    rp_5 = _write_run_fixture(tmp_path, "ovr_5", strats_5)
    agg_ovr = t4.agg_stage2_group([rp_5], n_boot=100, block_len=10, seed=42, dsr_n_trials=14)
    p3 = agg_ovr["portfolios"]["Port-3"]["5bps"]
    assert agg_ovr["ensemble_tests"]["5bps"]["n_trials"] == 14
    assert agg_ovr["ensemble_tests"]["5bps"]["n_trials_intra_run"] == 5
    assert p3["ensemble_dsr"] == pytest.approx(p3["dsr_matched_n14"], abs=1e-12)
    assert p3["dsr_intra_run_n_trials"] > p3["dsr_matched_n14"]

    # When intra-run has 16 portfolios (>14), n_trials_matched_n14 == max(14, 16) == 16.
    strats_16 = {f"Port-{k}": rng.normal(0.0005 + 0.0001 * k, 0.01, size=t_len) for k in range(16)}
    rp_16 = _write_run_fixture(tmp_path, "over14_16", strats_16)
    agg_16 = t4.agg_stage2_group([rp_16], n_boot=100, block_len=10, seed=42)
    assert agg_16["ensemble_tests"]["5bps"]["n_trials_intra_run"] == 16
    assert agg_16["ensemble_tests"]["5bps"]["n_trials_matched_n14"] == 16
