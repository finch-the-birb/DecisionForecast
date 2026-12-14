"""Contract suite 10: Training engine, evaluator sigma-CQR export, Hydra CLI dry-run, and matrix runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import hydra
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import scripts.run_stage1_matrix as matrix_mod
from src.training.builder import build_stage1_forecaster
from src.training.cli import main as cli_main
from src.training.engine import _make_synthetic_items, fit_stage1_forecaster
from src.utils.run_summary import resolve_git_sha, write_run_summary

pytestmark = pytest.mark.smoke

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_cli_synthetic_dry_run_and_fit_stage1_forecaster_exports(tmp_path: Path) -> None:
    out_dry = tmp_path / "dry_out"
    runs_dry = tmp_path / "dry_runs"
    metrics = cli_main(
        argv=[
            "backbone=dlinear",
            "fusion=timemmd",
            "aggregator=naive_mean",
            "train.dry_run=true",
            "train.device=cpu",
            "experiment.run_id=smoke_dry_run_s42",
            f"paths.output_dir={out_dry}",
            f"paths.checkpoint_dir={out_dry / 'checkpoints'}",
            f"paths.runs_dir={runs_dry}",
        ]
    )
    assert metrics is not None
    assert metrics["dry_run"] == 1.0
    assert "cal_crps" in metrics and "cal_coverage" in metrics and "aci_picp_cal" in metrics

    summary_path = runs_dry / "smoke_dry_run_s42" / "summary.json"
    assert summary_path.is_file() and (out_dry / "summary.json").is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok" and payload["nan_detected"] is False
    for pt_name in ("val_2_predictions.pt", "val2_predictions.pt", "test_predictions.pt", "calibrated_predictions.pt"):
        assert (out_dry / pt_name).is_file(), f"Missing exported bundle {pt_name}"

    test_bundle = torch.load(out_dry / "test_predictions.pt", map_location="cpu", weights_only=True)
    assert "sigma_panel" in test_bundle and "sigma_h" in test_bundle
    assert test_bundle["preds"].shape == (4, 3, 10, 15)

    # Full fit_stage1_forecaster 1-epoch synthetic loop with Val-1 checkpoint + Val-2 -> Test CQR
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "backbone=patchtst",
                "fusion=msgca",
                "embedding=hf_generic",
                "aggregator=set_transformer",
                "train.epochs=1",
                "train.device=cpu",
                "fusion.lambda_text_aux=0.1",
                "fusion.ogm_alpha=0.5",
                f"paths.output_dir={tmp_path / 'fit_out'}",
                f"paths.checkpoint_dir={tmp_path / 'fit_out' / 'checkpoints'}",
                f"paths.runs_dir={tmp_path / 'fit_runs'}",
                "experiment.run_id=smoke_fit_s42",
            ],
        )
    forecaster = build_stage1_forecaster(cfg)
    tr_ds = cast(Dataset[Any], _make_synthetic_items(2, 3, 60, 10, 3, 19, 384, seed=42))
    ev_ds = cast(Dataset[Any], _make_synthetic_items(4, 3, 60, 10, 3, 19, 384, seed=99))
    tr_l = DataLoader(tr_ds, batch_size=2, num_workers=0)
    ev_l = DataLoader(ev_ds, batch_size=4, num_workers=0)

    fit_metrics = fit_stage1_forecaster(cfg, forecaster, tr_l, ev_l, ev_l, ev_l)
    assert fit_metrics["epochs_trained"] == 1.0
    assert (tmp_path / "fit_out" / "checkpoints" / "best.pt").is_file()
    assert (tmp_path / "fit_runs" / "smoke_fit_s42" / "summary.json").is_file()


def test_declarative_matrix_runner_specs_sha_resume_and_dry_run_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    specs = matrix_mod.load_matrix_specs()
    assert len(specs) >= 15
    runners = {s.runner for s in specs}
    assert runners == {"neural", "econometric"}

    all_jobs = matrix_mod.build_stage1_matrix_jobs(runs_dir=tmp_path / "runs", outputs_root=tmp_path / "out")
    neural_jobs = [j for j in all_jobs if j.runner == "neural"]
    econ_jobs = [j for j in all_jobs if j.runner == "econometric"]
    assert len(all_jobs) == 291 and len(neural_jobs) == 276 and len(econ_jobs) == 15

    # Verify resume partitioning checks status=='ok', nan_detected==False, and git SHA match
    sub_jobs = matrix_mod.build_stage1_matrix_jobs(
        groups=["econometric_baselines"], folds=[3], runs_dir=tmp_path / "runs", outputs_root=tmp_path / "out",
    )
    assert len(sub_jobs) == 5
    head_sha = resolve_git_sha(matrix_mod.REPO_ROOT)
    write_run_summary(sub_jobs[0].run_id, {"cal_crps": 0.02}, status="ok", nan_detected=False, runs_dir=tmp_path / "runs")

    pending, skipped = matrix_mod.partition_resume_jobs(sub_jobs, expected_git_sha=head_sha)
    assert len(skipped) == 1 and skipped[0].run_id == sub_jobs[0].run_id and len(pending) == 4

    pending_mismatch, skipped_mismatch = matrix_mod.partition_resume_jobs(sub_jobs, expected_git_sha="deadbeef0000")
    assert len(skipped_mismatch) == 0 and len(pending_mismatch) == 5

    rc = matrix_mod.main([
        "--dry-run",
        "--groups", "econometric_baselines",
        "--folds", "3",
        "--runs-dir", str(tmp_path / "runs"),
        "--outputs-root", str(tmp_path / "out"),
    ])
    captured = capsys.readouterr().out
    assert rc == 0
    assert f"SKIP {sub_jobs[0].run_id}" in captured
    assert f"RUN  {sub_jobs[1].run_id}" in captured
