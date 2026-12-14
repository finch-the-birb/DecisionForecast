"""Modular Stage 1 training package: registry builder, engine, evaluator, CLI, and econometric baselines."""

from __future__ import annotations

from src.training.builder import (
    build_optimizer_and_scheduler,
    build_stage1_forecaster,
    build_stage1_loss,
)
from src.training.engine import (
    build_stage1_dataloaders,
    fit_stage1_forecaster,
    run_synthetic_dry_run,
    train_one_epoch,
)
from src.training.evaluator import (
    calibrate_and_export_fold,
    evaluate_and_export_fold,
    evaluate_forecaster_split,
    predict_forecaster_split,
)

__all__ = [
    "build_optimizer_and_scheduler", "build_stage1_dataloaders", "build_stage1_forecaster",
    "build_stage1_loss", "calibrate_and_export_fold", "evaluate_and_export_fold",
    "evaluate_forecaster_split", "fit_stage1_forecaster", "predict_forecaster_split",
    "run_synthetic_dry_run", "train_one_epoch",
]
