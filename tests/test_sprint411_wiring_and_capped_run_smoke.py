"""Sprint 4.11 smoke tests for timexer_qr_m1_1 wiring, use_har_features resolution, and smart Epoch-0 checkpoint guard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from scripts.compare_runs import load_run_summary
from src.data.panel_dataset import SynchronizedPanelDataset
from src.models.baselines_neural import iTransformerQR
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    Stage1QuantileHuberLoss,
)
from src.models.timexer_qr import TimeXerQR, _TiDEMarketExogenousEncoder
from src.training.train import (
    build_model,
    build_stage1_loss,
    build_text_encoder,
    make_panel_loader,
    run_stage1_training,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _make_synthetic_loaders(
    *,
    seed: int = 411,
    n_dates: int = 130,
    n_tickers: int = 3,
    lookback: int = 60,
    horizon: int = 10,
    batch_size: int = 4,
) -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    sigma_true = 0.012
    rets = rng.normal(0.0, sigma_true, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))

    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = sigma_true
    endo_panel[..., 2] = sigma_true
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)

    def _make_ds(indices: np.ndarray) -> SynchronizedPanelDataset:
        return SynchronizedPanelDataset(
            calendar=dates,
            tickers=tickers,
            endo_panel=endo_panel,
            exo_panel=exo_panel,
            close_panel=close_panel,
            is_tradable_panel=is_tradable,
            sample_indices=indices,
            lookback=lookback,
            horizon=horizon,
            har_mode="stationary_log_ratio",
        )

    train_loader = make_panel_loader(
        _make_ds(np.arange(60, 72, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val1_loader = make_panel_loader(
        _make_ds(np.arange(76, 92, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val2_loader = make_panel_loader(
        _make_ds(np.arange(92, 108, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = make_panel_loader(
        _make_ds(np.arange(108, 118, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val1_loader, val2_loader, test_loader


def test_sprint411_hydra_compose_build_model_and_loss() -> None:
    """Verify Hydra compose + build_model + build_stage1_loss for timexer_qr_m1_1 and legacy timexer_qr."""
    cfg_m1_1 = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
        ]
    )
    m1_1 = build_model(cfg_m1_1)
    assert isinstance(m1_1, TimeXerQR)
    assert m1_1.mode == "M1"
    assert m1_1.seq_len == 60
    assert m1_1.patch_len == 10
    assert m1_1.patch_stride == 5
    assert list(m1_1.quantiles) == pytest.approx(list(STAGE1_QUANTILES))
    assert m1_1.use_har_features is False
    assert m1_1.head_type == "linear"
    assert m1_1.linear_har_proj is None
    assert m1_1.exo_embed_mode == "tide_gate"
    assert isinstance(m1_1.exo_embed, _TiDEMarketExogenousEncoder)
    assert m1_1.use_market_gate is True
    assert m1_1.exo_use_variate_emb is True
    assert m1_1.use_destat_conditioning is True
    assert m1_1.use_horizon_scale_head is False
    assert build_text_encoder(cfg_m1_1) is None

    loss_m1_1 = build_stage1_loss(cfg_m1_1)
    assert isinstance(loss_m1_1, ScaleNormalizedTrapezoidalCRPSLoss)
    assert loss_m1_1.lambda_cross == pytest.approx(0.05)
    assert loss_m1_1.scale_cross_by_delta_tau is True
    assert loss_m1_1.tail_weight == pytest.approx(0.0)

    # Explicit model.use_har_features=true wires linear_har_proj
    cfg_m1_1_har = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=true",
        ]
    )
    m1_1_har = build_model(cfg_m1_1_har)
    assert isinstance(m1_1_har, TimeXerQR)
    assert m1_1_har.use_har_features is True
    assert m1_1_har.linear_har_proj is not None

    # Legacy timexer_qr omits use_har_features -> resolves to False for head_type="linear"
    cfg_legacy = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr",
            "model.mode=M1",
        ]
    )
    assert "use_har_features" not in cfg_legacy.model
    m_legacy = build_model(cfg_legacy)
    assert isinstance(m_legacy, TimeXerQR)
    assert m_legacy.mode == "M1"
    assert m_legacy.head_type == "linear"
    assert m_legacy.use_har_features is False
    assert m_legacy.linear_har_proj is None
    assert m_legacy.exo_embed_mode == "linear"
    assert m_legacy.use_horizon_scale_head is True
    assert m_legacy.use_destat_conditioning is True
    assert isinstance(build_stage1_loss(cfg_legacy), Stage1QuantileHuberLoss)


def test_sprint411_smart_epoch0_checkpoint_guard(tmp_path: Path) -> None:
    """Verify allow_epoch0_checkpoint smart default across linear, iTransformer, and LowRank-ResMoE."""
    train_loader, val1_loader, val2_loader, test_loader = _make_synthetic_loaders(seed=411)

    def _run_with_cfg(
        overrides: list[str],
        *,
        run_name: str,
        epochs: int = 1,
        lr: float = 0.5,
        head_lr_mult: float = 1.0,
        allow_epoch0: bool | None = None,
    ) -> tuple[dict[str, float], Path]:
        cfg = _compose_cfg(overrides)
        out_dir = tmp_path / run_name
        with open_dict(cfg):
            cfg.train.seed = 42
            cfg.train.epochs = epochs
            cfg.train.lr = lr
            cfg.train.head_lr_mult = head_lr_mult
            cfg.train.grad_clip = 100.0
            cfg.train.scheduler.kind = "none"
            cfg.train.batch_size = 4
            cfg.train.num_workers = 0
            cfg.train.device = "cpu"
            cfg.train.mlflow.enabled = False
            if allow_epoch0 is not None:
                cfg.train.allow_epoch0_checkpoint = allow_epoch0
            cfg.paths.output_dir = str(out_dir)
            cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
            cfg.paths.runs_dir = str(tmp_path / "runs")
            cfg.experiment.run_id = run_name
        metrics = run_stage1_training(
            cfg,
            train_loader,
            val1_loader,
            val2_loader,
            test_loader,
            device=torch.device("cpu"),
        )
        return metrics, out_dir

    # 1) timexer_qr_m1_1 without allow_epoch0_checkpoint override: defaults False even when Epoch 1 degrades
    m1_1_metrics, m1_1_out = _run_with_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ],
        run_name="m1_1_default_guard",
        epochs=1,
        lr=0.5,
    )
    assert m1_1_metrics["best_epoch"] >= 1.0
    assert math.isfinite(m1_1_metrics["epoch_0_val1_crps"])
    assert math.isfinite(m1_1_metrics["epoch_0_val1_crps_norm"])
    assert m1_1_metrics["val1_crps_norm"] > m1_1_metrics["epoch_0_val1_crps_norm"]
    assert (m1_1_out / "checkpoints" / "best.pt").is_file()

    # 2) Explicit train.allow_epoch0_checkpoint=true on timexer_qr_m1_1 honors Epoch 0 when Val-1 degrades at Epoch 1
    m1_1_forced_metrics, m1_1_forced_out = _run_with_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ],
        run_name="m1_1_forced_ep0",
        epochs=1,
        lr=0.5,
        allow_epoch0=True,
    )
    assert m1_1_forced_metrics["best_epoch"] == pytest.approx(0.0)
    assert m1_1_forced_metrics["val1_crps_norm"] == pytest.approx(
        m1_1_forced_metrics["epoch_0_val1_crps_norm"]
    )
    assert (m1_1_forced_out / "checkpoints" / "best.pt").is_file()

    # 3) itransformer_qr without allow_epoch0_checkpoint override: defaults False
    cfg_it = _compose_cfg(["data=fnspid_stage1", "model=itransformer_qr", "data.lookback_T=60"])
    assert isinstance(build_model(cfg_it), iTransformerQR)
    it_metrics, it_out = _run_with_cfg(
        [
            "data=fnspid_stage1",
            "model=itransformer_qr",
            "data.lookback_T=60",
            "train.val_metric=crps_norm",
        ],
        run_name="itransformer_default_guard",
        epochs=1,
        lr=0.5,
    )
    assert it_metrics["best_epoch"] >= 1.0
    assert math.isfinite(it_metrics["epoch_0_val1_crps"])
    assert math.isfinite(it_metrics["epoch_0_val1_crps_norm"])
    assert it_metrics["val1_crps_norm"] > it_metrics["epoch_0_val1_crps_norm"]
    assert (it_out / "checkpoints" / "best.pt").is_file()

    # 4) timexer_qr_lowrank without allow_epoch0_checkpoint override: defaults True (anchor residual head)
    lowrank_metrics, lowrank_out = _run_with_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_lowrank",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.lowrank_init_std=0.0",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ],
        run_name="lowrank_default_ep0",
        epochs=2,
        lr=0.5,
        head_lr_mult=1.0,
    )
    assert lowrank_metrics["best_epoch"] >= 0.0
    assert lowrank_metrics["best_epoch"] == pytest.approx(0.0)
    assert lowrank_metrics["val1_crps_norm"] == pytest.approx(
        lowrank_metrics["epoch_0_val1_crps_norm"]
    )
    assert (lowrank_out / "checkpoints" / "best.pt").is_file()


@pytest.mark.parametrize("use_har", [False, True])
def test_sprint411_capped_run_timexer_qr_m1_1_smoke(tmp_path: Path, use_har: bool) -> None:
    """Verify capped end-to-end run_stage1_training for timexer_qr_m1_1 with and without HAR."""
    train_loader, val1_loader, val2_loader, test_loader = _make_synthetic_loaders(seed=412)
    run_id = f"sprint411_m1_1_har_{int(use_har)}"
    out_dir = tmp_path / run_id
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            f"model.use_har_features={'true' if use_har else 'false'}",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ]
    )
    with open_dict(cfg):
        cfg.train.seed = 42
        cfg.train.epochs = 2
        cfg.train.batch_size = 4
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg.paths.runs_dir = str(runs_dir)
        cfg.experiment.run_id = run_id

    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )

    assert all(math.isfinite(v) for v in combined.values())
    assert combined["best_epoch"] >= 1.0
    assert combined["epochs_trained"] == pytest.approx(2.0)
    assert math.isfinite(combined["epoch_0_val1_crps"])
    assert math.isfinite(combined["epoch_0_val1_crps_norm"])
    assert combined["val1_crossing_rate"] == pytest.approx(0.0)
    assert combined["test_raw_crossing_rate"] == pytest.approx(0.0)
    assert (out_dir / "checkpoints" / "best.pt").is_file()

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False
