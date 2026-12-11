"""Synthetic smoke tests for raw/calibrated OOS audit, active-ticker/Z2 stats, and GW diagnostics."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from scripts.compare_runs import load_run_summary
from scripts.run_stage1_oos_eval import build_parser
from src.evaluation.econometric_tests import (
    acerbi_szekely_z2,
    model_confidence_set,
    panel_diebold_mariano,
    panel_giacomini_white,
)
from src.evaluation.oos_pipeline import (
    FoldPredictions,
    audit_stitched_oos_model,
    compare_stitched_oos_models,
    run_oos_evaluation_and_emit_summary,
    stitch_calibrated_oos_folds,
)
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke


def _reject_json_non_finite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")


def _make_fold(
    fold_id: int,
    *,
    seed: int,
    t_val2: int = 70,
    t_test: int = 70,
    n_tickers: int = 4,
    n_horizons: int = 10,
    bias: float = 0.0,
    scale_mult: float = 1.0,
    inactive_tickers: tuple[int, ...] = (),
    one_obs_tickers: tuple[int, ...] = (),
    include_msg_vol: bool = True,
    include_sigma: bool = True,
) -> FoldPredictions:
    rng = np.random.default_rng(seed + fold_id * 101)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)
    horizons = np.arange(1, n_horizons + 1, dtype=np.float64)
    sigma_h = 0.012 * np.sqrt(horizons)

    def _gen(t_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.normal(0.0, 1.0, size=(t_len, n_tickers, n_horizons)) * sigma_h[None, None, :]
        q = (
            bias
            + scale_mult * sigma_h[None, None, :, None] * z_taus[None, None, None, :]
            + rng.normal(0.0, 0.001, size=(t_len, n_tickers, n_horizons, taus.size))
        )
        q = np.sort(q, axis=-1)
        valid = np.ones((t_len, n_tickers), dtype=bool)
        for k in inactive_tickers:
            valid[:, k] = False
        for k in one_obs_tickers:
            valid[:, k] = False
            if t_len > 0:
                valid[0, k] = True
        return q, y, valid

    v_q, v_y, v_mask = _gen(t_val2)
    t_q, t_y, t_mask = _gen(t_test)
    msg_vol = rng.uniform(0.0, 3.0, size=t_test) if include_msg_vol else None
    sigma = rng.uniform(0.01, 0.03, size=t_test) if include_sigma else None

    return FoldPredictions(
        fold_id=fold_id,
        val2_preds=v_q,
        val2_targets=v_y,
        val2_valid=v_mask,
        test_preds=t_q,
        test_targets=t_y,
        test_valid=t_mask,
        msg_vol_test=msg_vol,
        sigma_test=sigma,
    )


def test_default_n_boot_is_1000_across_pipeline_and_cli() -> None:
    assert build_parser().parse_args(["--run-id", "x", "--model-spec", "m=d"]).n_boot == 1000
    assert inspect.signature(compare_stitched_oos_models).parameters["n_boot"].default == 1000
    assert (
        inspect.signature(run_oos_evaluation_and_emit_summary).parameters["n_boot"].default == 1000
    )


def test_active_tickers_and_left_z2_mean_in_audit() -> None:
    # 5 total tickers: ticker 3 has all-False valid_mask, ticker 4 has only 1 valid obs total (< 2).
    folds = [
        _make_fold(
            fid,
            seed=17,
            t_val2=60,
            t_test=60,
            n_tickers=5,
            inactive_tickers=(3,) if fid == 1 else (3, 4),
            one_obs_tickers=(4,) if fid == 1 else (),
        )
        for fid in (1, 2, 3)
    ]
    stitched = stitch_calibrated_oos_folds(folds, window_size=40)
    audit = audit_stitched_oos_model(
        stitched,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        mc_samples=60,
        seed=3,
    )

    assert audit["n_tickers"] == 5.0
    assert audit["n_active_tickers"] == 3.0
    assert audit["n_active_tickers"] < audit["n_tickers"]
    assert math.isfinite(audit["left_z2_mean"])

    # Verify left_z2_mean_h{h} matches exact mean of acerbi_szekely_z2 across active tickers.
    targets = stitched["targets"]
    lower_cal = stitched["lower_cal"]
    es_cal = stitched["es_cal"]
    valid_mask = stitched["valid_mask"]
    per_h_means: list[float] = []
    for h in (1, 5, 10):
        h_idx = h - 1
        expected_stats = []
        for k in (0, 1, 2):
            m = valid_mask[:, k]
            z2 = acerbi_szekely_z2(
                targets[m, k, h_idx],
                lower_cal[m, k, h_idx],
                es_cal[m, k, h_idx],
                beta=0.05,
                horizon=h,
            )
            expected_stats.append(z2["statistic"])
        expected_h = float(np.mean(expected_stats))
        assert math.isclose(audit[f"left_z2_mean_h{h}"], expected_h, rel_tol=0.0, abs_tol=1e-12)
        per_h_means.append(expected_h)
    assert math.isclose(audit["left_z2_mean"], float(np.mean(per_h_means)), rel_tol=0.0, abs_tol=1e-12)

    # Zero active tickers fallback: strictly finite 0.0 without NaN.
    zero_folds = [
        _make_fold(1, seed=9, t_val2=20, t_test=20, n_tickers=3, inactive_tickers=(0, 1, 2))
    ]
    zero_stitched = stitch_calibrated_oos_folds(zero_folds, window_size=15)
    zero_audit = audit_stitched_oos_model(
        zero_stitched, anchor_horizons=(1, 5, 10), mc_samples=20, seed=0
    )
    assert zero_audit["n_tickers"] == 3.0
    assert zero_audit["n_active_tickers"] == 0.0
    assert zero_audit["left_z2_mean"] == 0.0
    for h in (1, 5, 10):
        assert zero_audit[f"left_z2_mean_h{h}"] == 0.0


def test_raw_and_cal_comparison_suites_and_summary_keys(tmp_path: Path) -> None:
    folds_ref = [
        _make_fold(
            fid,
            seed=101,
            t_val2=80,
            t_test=80,
            n_tickers=4,
            bias=0.0,
            scale_mult=1.0,
            inactive_tickers=(3,),
        )
        for fid in (1, 2, 3)
    ]
    folds_comp = [
        _make_fold(
            fid,
            seed=202,
            t_val2=80,
            t_test=80,
            n_tickers=4,
            bias=0.04,
            scale_mult=2.4,
            inactive_tickers=(3,),
        )
        for fid in (1, 2, 3)
    ]

    stitched_by_model = {
        "m3_ref": stitch_calibrated_oos_folds(folds_ref, window_size=40),
        "m1_comp": stitch_calibrated_oos_folds(folds_comp, window_size=40),
    }

    runs_dir = tmp_path / "runs"
    report, summary_path = run_oos_evaluation_and_emit_summary(
        "oos_raw_cal_with_inst",
        stitched_by_model,
        reference_model="m3_ref",
        runs_dir=runs_dir,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        mc_samples=80,
        n_boot=120,
        seed=5,
    )

    assert report["config"]["gw_has_instruments"] is True
    assert report["config"]["n_boot"] == 120
    assert "pairwise_raw" in report
    assert "holm_raw" in report
    assert "mcs_raw" in report

    # Strict RFC-8259 JSON check.
    json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_non_finite)
    json.loads(
        (runs_dir / "oos_raw_cal_with_inst" / "oos_report.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_non_finite,
    )

    loaded = load_run_summary(summary_path)
    assert loaded.status_label == "OK"
    metrics = loaded.metrics
    assert metrics["gw_has_instruments"] is True
    assert metrics["n_tickers"] == 4.0
    assert metrics["n_active_tickers"] == 3.0
    assert math.isfinite(float(metrics["left_z2_mean"]))

    for h in (1, 5, 10):
        h_key = f"h{h}"
        assert math.isfinite(float(metrics[f"left_z2_mean_{h_key}"]))
        for metric in ("fz0", "wql", "winkler", "crps"):
            # Pairwise raw & cal dicts exist with Holm adjustment.
            cal_pair = report["pairwise"]["m1_comp"][h_key][metric]
            raw_pair = report["pairwise_raw"]["m1_comp"][h_key][metric]
            assert cal_pair["gw_df"] == 3.0
            assert raw_pair["gw_df"] == 3.0
            assert 0.0 <= cal_pair["dm_p_value_holm"] <= 1.0
            assert 0.0 <= cal_pair["gw_p_value_holm"] <= 1.0
            assert 0.0 <= raw_pair["dm_p_value_holm"] <= 1.0
            assert 0.0 <= raw_pair["gw_p_value_holm"] <= 1.0

            # Summary flat metrics: backward-compat ref_mcs_*, cal_mcs_*, raw_mcs_*, best_comp_*, and Holm p-values.
            assert metrics[f"ref_mcs_{metric}_{h_key}"] == metrics[f"cal_mcs_{metric}_{h_key}"]
            assert metrics[f"ref_mcs_p_{metric}_{h_key}"] == metrics[f"cal_mcs_p_{metric}_{h_key}"]
            assert isinstance(metrics[f"cal_mcs_{metric}_{h_key}"], bool)
            assert isinstance(metrics[f"raw_mcs_{metric}_{h_key}"], bool)
            assert 0.0 <= float(metrics[f"cal_mcs_p_{metric}_{h_key}"]) <= 1.0
            assert 0.0 <= float(metrics[f"raw_mcs_p_{metric}_{h_key}"]) <= 1.0

            expected_comp_cal = report["mcs"][h_key][metric]["p_values_by_name"]["m1_comp"]
            expected_comp_raw = report["mcs_raw"][h_key][metric]["p_values_by_name"]["m1_comp"]
            assert metrics[f"best_comp_cal_mcs_p_{metric}_{h_key}"] == expected_comp_cal
            assert metrics[f"best_comp_raw_mcs_p_{metric}_{h_key}"] == expected_comp_raw

            assert metrics[f"cal_dm_p_holm_m1_comp_{metric}_{h_key}"] == cal_pair["dm_p_value_holm"]
            assert metrics[f"cal_gw_p_holm_m1_comp_{metric}_{h_key}"] == cal_pair["gw_p_value_holm"]
            assert metrics[f"raw_dm_p_holm_m1_comp_{metric}_{h_key}"] == raw_pair["dm_p_value_holm"]
            assert metrics[f"raw_gw_p_holm_m1_comp_{metric}_{h_key}"] == raw_pair["gw_p_value_holm"]

    # When raw and calibrated differ, raw vs cal loss stats must actually differ (at least for fz0/winkler).
    assert (
        report["pairwise"]["m1_comp"]["h1"]["fz0"]["dm_mean_diff"]
        != report["pairwise_raw"]["m1_comp"]["h1"]["fz0"]["dm_mean_diff"]
    )


def test_gw_has_instruments_false_when_omitted_and_single_model_best_comp_fallback(
    tmp_path: Path,
) -> None:
    folds_no_inst = [
        _make_fold(
            fid,
            seed=33,
            t_val2=50,
            t_test=50,
            n_tickers=3,
            include_msg_vol=False,
            include_sigma=False,
        )
        for fid in (1, 2)
    ]
    stitched_raw_mode = stitch_calibrated_oos_folds(
        folds_no_inst, calibration_mode="raw", window_size=30
    )

    runs_dir = tmp_path / "runs"
    report, summary_path = run_oos_evaluation_and_emit_summary(
        "oos_no_inst_single",
        {"m0_only": stitched_raw_mode},
        reference_model="m0_only",
        runs_dir=runs_dir,
        anchor_horizons=(1, 10),
        mc_samples=40,
        n_boot=60,
        seed=2,
    )

    assert report["config"]["gw_has_instruments"] is False
    assert report["pairwise"] == {}
    assert report["pairwise_raw"] == {}

    loaded = load_run_summary(summary_path)
    assert loaded.status_label == "OK"
    assert loaded.metrics["gw_has_instruments"] is False
    assert loaded.metrics["best_comp_cal_mcs_p_fz0_h1"] == 0.0
    assert loaded.metrics["best_comp_raw_mcs_p_fz0_h1"] == 0.0
    assert loaded.metrics["cal_mcs_fz0_h1"] is True
    assert loaded.metrics["raw_mcs_fz0_h1"] is True

    # Under calibration_mode="raw", cal and raw MCS p-values are identical.
    assert loaded.metrics["cal_mcs_p_fz0_h10"] == loaded.metrics["raw_mcs_p_fz0_h10"]


def test_econometric_edge_cases_under_tied_models_and_degenerate_instruments() -> None:
    rng = np.random.default_rng(99)
    loss_a = rng.normal(1.0, 0.2, size=(60, 4))

    # Identical losses: DM and GW must return finite neutral stats (stat=0, p=1).
    dm_tied = panel_diebold_mariano(loss_a, loss_a.copy(), horizon=10)
    assert dm_tied["statistic"] == 0.0
    assert dm_tied["p_value"] == 1.0

    # Degenerate collinear instruments [1, 0, const] must not blow up GW SVD/pinv.
    z_collinear = np.column_stack([np.zeros(60), np.full(60, 0.02)])
    gw_tied = panel_giacomini_white(loss_a, loss_a.copy(), instruments=z_collinear, horizon=10)
    assert gw_tied["statistic"] == 0.0
    assert gw_tied["p_value"] == 1.0

    loss_b = loss_a + rng.normal(0.05, 0.1, size=(60, 4))
    gw_rank1 = panel_giacomini_white(loss_a, loss_b, instruments=z_collinear, horizon=10)
    assert gw_rank1["df"] == 1.0
    assert math.isfinite(gw_rank1["statistic"])
    assert 0.0 <= gw_rank1["p_value"] <= 1.0

    # Non-finite instruments must fail loudly with ValueError rather than LAPACK SVD crash.
    z_nan = np.ones((60, 2), dtype=np.float64)
    z_nan[5, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        panel_giacomini_white(loss_a, loss_b, instruments=z_nan, horizon=1)

    # All-NaN row in 2D loss matrix for MCS must be dropped cleanly without NaN poisoning.
    loss_with_nan_row = loss_a.copy()
    loss_with_nan_row[10, :] = np.nan
    mcs_res = model_confidence_set(
        {"a": loss_with_nan_row, "b": loss_b},
        alpha=0.10,
        horizon=5,
        n_boot=80,
        seed=0,
    )
    assert all(math.isfinite(v) for v in mcs_res["p_values_by_name"].values())
