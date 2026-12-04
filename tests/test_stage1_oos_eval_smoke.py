"""Synthetic smoke tests for Stage 1 OOS evaluation pipeline and CLI runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy import stats

from scripts.compare_runs import build_markdown_table, load_run_summary
from scripts.run_stage1_oos_eval import main as cli_main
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


def _make_synthetic_fold(
    fold_id: int,
    *,
    seed: int,
    t_val2: int = 80,
    t_test: int = 80,
    n_tickers: int = 4,
    n_horizons: int = 10,
    bias: float = 0.0,
    scale_mult: float = 1.0,
) -> FoldPredictions:
    rng = np.random.default_rng(seed + fold_id * 100)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)  # [Q]
    horizons = np.arange(1, n_horizons + 1, dtype=np.float64)
    sigma_h = 0.012 * np.sqrt(horizons)  # [H]

    def _gen_split(t_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.normal(0.0, 1.0, size=(t_len, n_tickers, n_horizons)) * sigma_h[None, None, :]
        q = (
            bias
            + scale_mult * sigma_h[None, None, :, None] * z_taus[None, None, None, :]
            + rng.normal(0.0, 0.001, size=(t_len, n_tickers, n_horizons, taus.size))
        )
        q = np.sort(q, axis=-1)
        valid = np.ones((t_len, n_tickers), dtype=bool)
        return q, y, valid

    v_q, v_y, v_mask = _gen_split(t_val2)
    t_q, t_y, t_mask = _gen_split(t_test)
    msg_vol = rng.uniform(0.0, 3.0, size=t_test)
    sigma = rng.uniform(0.01, 0.03, size=t_test)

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


def test_fold_isolated_val2_warmup_and_chronological_stitching() -> None:
    folds = [_make_synthetic_fold(fid, seed=10) for fid in (1, 2, 3)]
    base = stitch_calibrated_oos_folds(
        folds,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=40,
    )

    # Unsorted fold input must still stitch chronologically 1 -> 2 -> 3.
    reordered = stitch_calibrated_oos_folds(
        [folds[2], folds[0], folds[1]],
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=40,
    )
    for key in ("cal_preds", "lower_cal", "upper_cal", "es_cal", "fold_ids"):
        np.testing.assert_array_equal(base[key], reordered[key])

    # Perturbing Fold 2 Val-2 massively must cause ZERO change in Fold 1 or Fold 3 OOS outputs.
    f2 = folds[1]
    perturbed_f2 = FoldPredictions(
        fold_id=f2.fold_id,
        val2_preds=f2.val2_preds - 25.0,
        val2_targets=f2.val2_targets + 50.0,
        val2_valid=f2.val2_valid,
        test_preds=f2.test_preds,
        test_targets=f2.test_targets,
        test_valid=f2.test_valid,
        msg_vol_test=f2.msg_vol_test,
        sigma_test=f2.sigma_test,
    )
    pert = stitch_calibrated_oos_folds(
        [folds[0], perturbed_f2, folds[2]],
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=40,
    )

    fold_ids = base["fold_ids"]
    f1_mask = fold_ids == 1
    f2_mask = fold_ids == 2
    f3_mask = fold_ids == 3

    for key in (
        "cal_preds",
        "lower_cal",
        "upper_cal",
        "es_cal",
        "eta_left",
        "eta_right",
        "alpha_left_traj",
        "alpha_right_traj",
    ):
        np.testing.assert_array_equal(pert[key][f1_mask], base[key][f1_mask])
        np.testing.assert_array_equal(pert[key][f3_mask], base[key][f3_mask])
        assert not np.allclose(pert[key][f2_mask], base[key][f2_mask])


def test_audit_left_tail_z2_and_separate_tail_pass_rates() -> None:
    folds = [_make_synthetic_fold(fid, seed=42, t_val2=120, t_test=120) for fid in (1, 2, 3)]
    stitched = stitch_calibrated_oos_folds(
        folds,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
    )
    audit = audit_stitched_oos_model(
        stitched,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        mc_samples=150,
        seed=7,
    )

    for prefix in ("raw_", "cal_"):
        for metric in ("wql", "crps", "winkler", "fz0", "es", "coverage"):
            assert prefix + metric in audit
            assert np.isfinite(audit[prefix + metric])
        for h in (1, 5, 10):
            assert np.isfinite(audit[f"{prefix}fz0_h{h}"])
            assert np.isfinite(audit[f"{prefix}wql_h{h}"])

    # Strictly left-tail-only Z2 (never right_z2) and separate left/right HMP pass rates in [0, 1].
    assert not any(k.startswith("right_z2") for k in audit)
    for h in (1, 5, 10):
        for key in (
            f"left_lr_uc_pass_rate_h{h}",
            f"right_lr_uc_pass_rate_h{h}",
            f"left_lr_cc_pass_rate_h{h}",
            f"right_lr_cc_pass_rate_h{h}",
            f"left_dq_oos_pass_rate_h{h}",
            f"right_dq_oos_pass_rate_h{h}",
            f"left_z2_pass_rate_h{h}",
        ):
            assert key in audit
            assert 0.0 <= audit[key] <= 1.0

    for agg_key in (
        "left_lr_uc_pass_rate",
        "right_lr_uc_pass_rate",
        "left_lr_cc_pass_rate",
        "right_lr_cc_pass_rate",
        "left_dq_oos_pass_rate",
        "right_dq_oos_pass_rate",
        "left_z2_pass_rate",
    ):
        assert agg_key in audit
        assert 0.0 <= audit[agg_key] <= 1.0

    # Severely underestimated left-tail ES should collapse left_z2_pass_rate.
    under_es = dict(stitched)
    under_es["es_cal"] = stitched["es_cal"] * 0.15
    audit_under = audit_stitched_oos_model(
        under_es,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        mc_samples=100,
        seed=7,
    )
    assert audit_under["left_z2_pass_rate"] < audit["left_z2_pass_rate"]


def test_compare_models_and_emit_summary_compatible_with_compare_runs(tmp_path: Path) -> None:
    folds_ref = [
        _make_synthetic_fold(fid, seed=101, t_val2=80, t_test=80, bias=0.0, scale_mult=1.0)
        for fid in (1, 2, 3)
    ]
    folds_alt = [
        _make_synthetic_fold(fid, seed=202, t_val2=80, t_test=80, bias=0.04, scale_mult=2.5)
        for fid in (1, 2, 3)
    ]
    stitched_by_model = {
        "timexer_m3": stitch_calibrated_oos_folds(folds_ref, window_size=40),
        "baseline_m1": stitch_calibrated_oos_folds(folds_alt, window_size=40),
    }

    direct_report = compare_stitched_oos_models(
        {"timexer_m3": stitched_by_model["timexer_m3"]},
        reference_model="timexer_m3",
        anchor_horizons=(1, 5, 10),
        mc_samples=60,
        n_boot=60,
        seed=11,
    )
    assert direct_report["pairwise"] == {}
    assert direct_report["mcs"]["h1"]["fz0"]["mcs_names"] == ["timexer_m3"]

    runs_dir = tmp_path / "runs"
    report, summary_path = run_oos_evaluation_and_emit_summary(
        "oos_smoke_01",
        stitched_by_model,
        reference_model="timexer_m3",
        runs_dir=runs_dir,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        mc_samples=120,
        n_boot=150,
        seed=11,
    )

    assert summary_path == runs_dir / "oos_smoke_01" / "summary.json"
    assert summary_path.is_file()
    report_path = runs_dir / "oos_smoke_01" / "oos_report.json"
    assert report_path.is_file()

    # Validate strict RFC-8259 JSON compliance.
    json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_non_finite)
    json.loads(report_path.read_text(encoding="utf-8"), parse_constant=_reject_json_non_finite)

    # Check pairwise DM/GW HAC lags, Holm adjustment, and MCS block_len = max(h, 10).
    for h in (1, 5, 10):
        h_key = f"h{h}"
        for metric in ("fz0", "wql", "winkler", "crps"):
            pair = report["pairwise"]["baseline_m1"][h_key][metric]
            assert pair["dm_lags"] == float(h - 1)
            assert pair["gw_lags"] == float(h - 1)
            assert pair["gw_df"] == 3.0  # [1, msg_vol, sigma]
            assert 0.0 <= pair["dm_p_value_holm"] <= 1.0
            assert 0.0 <= pair["gw_p_value_holm"] <= 1.0

            mcs_entry = report["mcs"][h_key][metric]
            assert mcs_entry["block_len"] == max(h, 10)
            assert "timexer_m3" in mcs_entry["mcs_names"]

    loaded = load_run_summary(summary_path)
    assert loaded.run_id == "oos_smoke_01"
    assert loaded.status_label == "OK"
    assert all(
        np.isfinite(v) for v in loaded.metrics.values() if isinstance(v, (int, float))
    )
    table = build_markdown_table([loaded], metric_keys=["cal_wql", "cal_fz0", "left_z2_pass_rate"])
    assert "| oos_smoke_01 |" in table
    assert "| OK |" in table


def test_run_oos_evaluation_emits_oom_and_failed_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_dir = tmp_path / "runs"
    folds = [_make_synthetic_fold(1, seed=5, t_val2=30, t_test=30)]
    stitched_by_model = {"m3": stitch_calibrated_oos_folds(folds, window_size=20)}

    def _raise_oom(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("CUDA out of memory while evaluating panel")

    monkeypatch.setattr("src.evaluation.oos_pipeline.compare_stitched_oos_models", _raise_oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        run_oos_evaluation_and_emit_summary(
            "oom_run",
            stitched_by_model,
            reference_model="m3",
            runs_dir=runs_dir,
        )
    assert load_run_summary(runs_dir / "oom_run" / "summary.json").status_label == "OOM"

    def _raise_val(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("synthetic failure")

    monkeypatch.setattr("src.evaluation.oos_pipeline.compare_stitched_oos_models", _raise_val)
    with pytest.raises(ValueError, match="synthetic failure"):
        run_oos_evaluation_and_emit_summary(
            "failed_run",
            stitched_by_model,
            reference_model="m3",
            runs_dir=runs_dir,
        )
    assert load_run_summary(runs_dir / "failed_run" / "summary.json").status_label == "FAILED"


def test_cli_end_to_end_and_missing_file_failure(tmp_path: Path) -> None:
    def _write_model_folds(model_name: str, *, seed: int, bias: float, scale_mult: float) -> str:
        fold_dirs: list[str] = []
        for fid in (1, 2, 3):
            fold = _make_synthetic_fold(
                fid,
                seed=seed,
                t_val2=60,
                t_test=60,
                bias=bias,
                scale_mult=scale_mult,
            )
            fdir = tmp_path / "preds" / model_name / f"fold{fid}"
            fdir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "preds": torch.from_numpy(fold.val2_preds),
                    "targets": torch.from_numpy(fold.val2_targets),
                    "valid_mask": torch.from_numpy(fold.val2_valid),
                },
                fdir / "val2_predictions.pt",
            )
            torch.save(
                {
                    "preds": torch.from_numpy(fold.test_preds),
                    "targets": torch.from_numpy(fold.test_targets),
                    "valid_mask": torch.from_numpy(fold.test_valid),
                    "msg_vol": torch.from_numpy(fold.msg_vol_test)
                    if fold.msg_vol_test is not None
                    else None,
                    "sigma": torch.from_numpy(fold.sigma_test)
                    if fold.sigma_test is not None
                    else None,
                },
                fdir / "test_predictions.pt",
            )
            fold_dirs.append(str(fdir))
        return f"{model_name}={','.join(fold_dirs)}"

    spec_m3 = _write_model_folds("timexer_m3", seed=303, bias=0.0, scale_mult=1.0)
    spec_m1 = _write_model_folds("timexer_m1", seed=404, bias=0.03, scale_mult=2.0)
    runs_dir = tmp_path / "runs"

    rc = cli_main(
        [
            "--run-id",
            "cli_oos_ok",
            "--model-spec",
            spec_m3,
            spec_m1,
            "--reference-model",
            "timexer_m3",
            "--runs-dir",
            str(runs_dir),
            "--alpha",
            "0.10",
            "--gamma",
            "0.005",
            "--window-size",
            "30",
            "--mc-samples",
            "100",
            "--n-boot",
            "120",
        ]
    )
    assert rc == 0

    summary_path = runs_dir / "cli_oos_ok" / "summary.json"
    report_path = runs_dir / "cli_oos_ok" / "oos_report.json"
    assert summary_path.is_file()
    assert report_path.is_file()

    loaded = load_run_summary(summary_path)
    assert loaded.status_label == "OK"
    assert all(
        np.isfinite(v) for v in loaded.metrics.values() if isinstance(v, (int, float))
    )

    # Missing prediction directory emits FAILED summary.json cleanly and returns non-zero.
    rc_fail = cli_main(
        [
            "--run-id",
            "cli_oos_missing",
            "--model-spec",
            f"m3={tmp_path / 'nonexistent_fold'}",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc_fail == 1
    assert load_run_summary(runs_dir / "cli_oos_missing" / "summary.json").status_label == "FAILED"
