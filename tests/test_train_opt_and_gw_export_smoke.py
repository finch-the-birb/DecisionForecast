"""Smoke tests for Sprint 4.5 training optimization, GW instrument export, and cache diagnostics."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from torch.utils.data import Dataset

import scripts.prepare_stage1_cache as prep_cli
from scripts.compare_runs import load_run_summary
from scripts.run_stage1_oos_eval import _load_model_folds
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
)
from src.evaluation.oos_pipeline import (
    run_oos_evaluation_and_emit_summary,
    stitch_calibrated_oos_folds,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    _build_stage1_optimizer,
    _build_stage1_scheduler,
    build_model,
    build_stage1_loss,
    build_text_encoder,
    evaluate_stage1_panel,
    make_panel_loader,
    run_stage1_training,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


class _SyntheticPanelWithBags(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        base: SynchronizedPanelDataset,
        *,
        max_items: int = 2,
        raw_dim: int = 768,
        seed: int = 0,
    ) -> None:
        self.base = base
        rng = np.random.default_rng(seed)
        n_items = len(base)
        n_tickers = len(base.tickers)
        lookback = base.lookback
        self.bag_embs = torch.from_numpy(
            rng.normal(0.0, 0.2, size=(n_items, n_tickers, lookback, max_items, raw_dim)).astype(
                np.float32
            )
        )
        self.bag_mask = torch.zeros((n_items, n_tickers, lookback, max_items), dtype=torch.bool)
        self.msg_count = torch.zeros((n_items, n_tickers, lookback), dtype=torch.int64)
        self.bag_mask[:, :, -1, :1] = True
        self.bag_mask[:, :, ::3, :2] = True
        for i in range(n_items):
            self.msg_count[i, :, -1] = i + 1
            self.msg_count[i, :, ::3] = (i % 3) + 1

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.base[idx]
        item["bag_embs"] = self.bag_embs[idx]
        item["bag_mask"] = self.bag_mask[idx]
        item["msg_count"] = self.msg_count[idx]
        return item


def _make_panel_dataset(
    *,
    n_dates: int = 160,
    n_tickers: int = 4,
    lookback: int = 96,
    horizon: int = 10,
    sample_indices: np.ndarray,
    dead_ticker_idx: int | None = None,
    all_dead_row: bool = False,
    seed: int = 0,
) -> SynchronizedPanelDataset:
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2021-01-04", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    rets = rng.normal(0.0003, 0.015, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))

    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = np.abs(rng.normal(0.012, 0.004, size=(n_dates, n_tickers))).astype(np.float32)
    endo_panel[..., 2] = np.abs(rng.normal(0.011, 0.004, size=(n_dates, n_tickers))).astype(np.float32)

    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)
    if dead_ticker_idx is not None:
        is_tradable[:, dead_ticker_idx] = False
    if all_dead_row and len(sample_indices) > 0:
        # Mark first sample's t_origin (end_idx - 1) non-tradable for all tickers
        is_tradable[int(sample_indices[0]) - 1, :] = False

    return SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
    )


def test_gw_instruments_export_multimodal_unimodal_and_oos_eval(tmp_path: Path) -> None:
    torch.manual_seed(42)
    val2_idx = np.arange(96, 126, dtype=np.int64)
    test_idx = np.arange(126, 150, dtype=np.int64)

    # First check evaluate_stage1_panel fallback 0.0 on an all-non-tradable date row
    ds_fallback = _make_panel_dataset(
        n_dates=160,
        n_tickers=3,
        sample_indices=test_idx[:4],
        all_dead_row=True,
        seed=9,
    )
    ds_fallback_bags = _SyntheticPanelWithBags(ds_fallback, seed=9)
    loader_fb = make_panel_loader(ds_fallback_bags, batch_size=2, shuffle=False, num_workers=0)
    cfg_m3_fb = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr"])
    _, fb_tensors = evaluate_stage1_panel(
        build_model(cfg_m3_fb),
        build_text_encoder(cfg_m3_fb),
        loader_fb,
        build_stage1_loss(cfg_m3_fb),
        torch.device("cpu"),
        return_tensors=True,
    )
    assert fb_tensors["sigma"].shape == (4,)
    assert fb_tensors["msg_vol"].shape == (4,)
    assert float(fb_tensors["sigma"][0].item()) == pytest.approx(0.0)
    assert float(fb_tensors["msg_vol"][0].item()) == pytest.approx(0.0)
    assert float(fb_tensors["sigma"][1].item()) > 0.0
    assert float(fb_tensors["msg_vol"][1].item()) > 0.0

    # Multimodal M3 vs Unimodal DLinearQR across 2 synthetic folds -> OOS evaluation
    model_dirs: dict[str, list[Path]] = {"M3": [], "DLinear": []}
    for fold_id in (1, 2):
        train_base = _make_panel_dataset(
            sample_indices=np.arange(96, 102, dtype=np.int64), seed=10 * fold_id + 1
        )
        val1_base = _make_panel_dataset(
            sample_indices=np.arange(102, 106, dtype=np.int64), seed=10 * fold_id + 2
        )
        val2_base = _make_panel_dataset(sample_indices=val2_idx, seed=10 * fold_id + 3)
        test_base = _make_panel_dataset(sample_indices=test_idx, seed=10 * fold_id + 4)

        for model_key, cfg_model, is_multi in [
            ("M3", "timexer_qr", True),
            ("DLinear", "dlinear_qr", False),
        ]:
            out_dir = tmp_path / model_key / f"fold{fold_id}"
            cfg = _compose_cfg(["data=fnspid_stage1", f"model={cfg_model}"])
            with open_dict(cfg):
                cfg.train.epochs = 1
                cfg.train.batch_size = 4
                cfg.train.num_workers = 0
                cfg.train.device = "cpu"
                cfg.train.mlflow.enabled = False
                cfg.paths.output_dir = str(out_dir)
                cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
                cfg.paths.runs_dir = str(tmp_path / "runs")
                cfg.experiment.run_id = f"{model_key}_f{fold_id}"

            if is_multi:
                ds_tuple = (
                    _SyntheticPanelWithBags(train_base, seed=21),
                    _SyntheticPanelWithBags(val1_base, seed=22),
                    _SyntheticPanelWithBags(val2_base, seed=23),
                    _SyntheticPanelWithBags(test_base, seed=24),
                )
            else:
                ds_tuple = (train_base, val1_base, val2_base, test_base)  # type: ignore[assignment]

            loaders = [
                make_panel_loader(ds, batch_size=4, shuffle=False, num_workers=0) for ds in ds_tuple
            ]
            run_stage1_training(cfg, *loaders, device=torch.device("cpu"))

            val2_saved = torch.load(out_dir / "val2_predictions.pt", weights_only=True)
            test_saved = torch.load(out_dir / "test_predictions.pt", weights_only=True)
            for bundle, expected_t in [(val2_saved, len(val2_idx)), (test_saved, len(test_idx))]:
                assert "sigma" in bundle and bundle["sigma"] is not None
                assert bundle["sigma"].shape == (expected_t,)
                assert torch.isfinite(bundle["sigma"]).all()
                if is_multi:
                    assert "msg_vol" in bundle and bundle["msg_vol"] is not None
                    assert bundle["msg_vol"].shape == (expected_t,)
                    assert torch.isfinite(bundle["msg_vol"]).all()
                else:
                    assert "msg_vol" not in bundle

            model_dirs[model_key].append(out_dir)

    # Load into run_stage1_oos_eval._load_model_folds and verify gw_has_instruments == True
    stitched_by_model: dict[str, dict[str, np.ndarray]] = {}
    for name, dirs in model_dirs.items():
        folds = _load_model_folds(dirs)
        for f in folds:
            assert f.sigma_test is not None
            if name == "M3":
                assert f.msg_vol_test is not None
            else:
                assert f.msg_vol_test is None
        stitched_by_model[name] = stitch_calibrated_oos_folds(
            folds,
            quantiles=STAGE1_QUANTILES,
            alpha=0.10,
            gamma=0.005,
            window_size=250,
            calibration_mode="asymmetric_cqr_aci",
        )

    report, summary_path = run_oos_evaluation_and_emit_summary(
        "gw_export_smoke",
        stitched_by_model,
        reference_model="M3",
        runs_dir=tmp_path / "oos_runs",
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 10),
        mc_samples=50,
        n_boot=50,
        seed=0,
    )
    assert summary_path.is_file()
    assert report["config"]["gw_has_instruments"] is True
    assert report["pairwise"]["DLinear"]["h1"]["crps"]["gw_df"] == pytest.approx(3.0)


def test_separate_adamw_param_groups_and_warmup_cosine_scheduler(tmp_path: Path) -> None:
    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr"])
    with open_dict(cfg):
        cfg.train.lr = 1e-3
        cfg.train.weight_decay = 1e-4
        cfg.train.text_lr_mult = 0.5
        cfg.train.text_weight_decay = 0.01
        cfg.train.epochs = 6
        cfg.train.scheduler.kind = "cosine"
        cfg.train.scheduler.warmup_epochs = 2
        cfg.train.scheduler.min_lr_ratio = 0.05

    model = build_model(cfg)
    text_encoder = build_text_encoder(cfg)
    assert text_encoder is not None

    optimizer, n_params = _build_stage1_optimizer(cfg, model, text_encoder)
    assert n_params > 0
    assert len(optimizer.param_groups) == 2
    g_backbone, g_text = optimizer.param_groups
    assert g_backbone["lr"] == pytest.approx(1e-3)
    assert g_backbone["weight_decay"] == pytest.approx(1e-4)
    assert g_text["lr"] == pytest.approx(5e-4)
    assert g_text["weight_decay"] == pytest.approx(0.01)

    scheduler = _build_stage1_scheduler(cfg, optimizer)
    assert scheduler is not None
    backbone_lrs: list[float] = []
    text_lrs: list[float] = []
    for _ in range(int(cfg.train.epochs)):
        backbone_lrs.append(float(optimizer.param_groups[0]["lr"]))
        text_lrs.append(float(optimizer.param_groups[1]["lr"]))
        optimizer.step()
        scheduler.step()

    # Warmup (epochs 0..2): strictly increasing up to peak base_lr; decay (2..5): strictly decreasing to min_lr_ratio
    assert backbone_lrs[0] < backbone_lrs[1] < backbone_lrs[2]
    assert backbone_lrs[2] == pytest.approx(1e-3)
    assert backbone_lrs[2] > backbone_lrs[3] > backbone_lrs[4] > backbone_lrs[5]
    assert backbone_lrs[5] == pytest.approx(1e-3 * 0.05)
    for b_lr, t_lr in zip(backbone_lrs, text_lrs, strict=True):
        assert t_lr == pytest.approx(b_lr * 0.5)

    # Graceful at epochs == 1
    with open_dict(cfg):
        cfg.train.epochs = 1
    opt_1, _ = _build_stage1_optimizer(cfg, model, text_encoder)
    sched_1 = _build_stage1_scheduler(cfg, opt_1)
    assert sched_1 is not None
    assert opt_1.param_groups[0]["lr"] == pytest.approx(1e-3)
    opt_1.step()
    sched_1.step()
    assert math.isfinite(float(opt_1.param_groups[0]["lr"]))

    # kind == "none" disables scheduler
    with open_dict(cfg):
        cfg.train.epochs = 4
        cfg.train.scheduler.kind = "none"
    opt_none, _ = _build_stage1_optimizer(cfg, model, text_encoder)
    assert _build_stage1_scheduler(cfg, opt_none) is None


def test_summary_logs_text_gate_active_tickers_and_forwards_flags(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    torch.manual_seed(7)
    # Verify build_model forwards text_gate_init for both timexer_qr and timexer_late
    cfg_gate = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr", "model.text_gate_init=0.25"])
    m_qr = build_model(cfg_gate)
    assert isinstance(m_qr, TimeXerQR)
    assert m_qr.text_gate_init == pytest.approx(0.25)

    cfg_late = _compose_cfg(["data=fnspid_stage1", "model=timexer_late", "+model.text_gate_init=0.15"])
    m_late = build_model(cfg_late)
    assert isinstance(getattr(m_late, "backbone", None), TimeXerQR)
    assert m_late.backbone.text_gate_init == pytest.approx(0.15)  # type: ignore[union-attr]

    # End-to-end run with 1 inactive ticker in Test + scale_gamma_by_horizon=True vs False
    train_ds = _SyntheticPanelWithBags(
        _make_panel_dataset(n_tickers=4, sample_indices=np.arange(96, 100, dtype=np.int64), seed=1),
        seed=1,
    )
    val1_ds = _SyntheticPanelWithBags(
        _make_panel_dataset(n_tickers=4, sample_indices=np.arange(100, 104, dtype=np.int64), seed=2),
        seed=2,
    )
    val2_ds = _SyntheticPanelWithBags(
        _make_panel_dataset(n_tickers=4, sample_indices=np.arange(104, 114, dtype=np.int64), seed=3),
        seed=3,
    )
    test_ds = _SyntheticPanelWithBags(
        _make_panel_dataset(
            n_tickers=4,
            sample_indices=np.arange(114, 122, dtype=np.int64),
            dead_ticker_idx=3,
            seed=4,
        ),
        seed=4,
    )
    loaders = [make_panel_loader(ds, batch_size=2, shuffle=False, num_workers=0) for ds in (train_ds, val1_ds, val2_ds, test_ds)]

    runs_dir = tmp_path / "runs"
    cfg_run = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr", "model.text_gate_init=0.25"])
    with open_dict(cfg_run):
        cfg_run.train.epochs = 2
        cfg_run.train.batch_size = 2
        cfg_run.train.num_workers = 0
        cfg_run.train.device = "cpu"
        cfg_run.train.mlflow.enabled = False
        cfg_run.train.calibration.scale_gamma_by_horizon = True
        cfg_run.paths.output_dir = str(tmp_path / "out_scaled")
        cfg_run.paths.checkpoint_dir = str(tmp_path / "out_scaled" / "checkpoints")
        cfg_run.paths.runs_dir = str(runs_dir)
        cfg_run.experiment.run_id = "smoke_gate_scaled"

    with caplog.at_level(logging.WARNING):
        combined_scaled = run_stage1_training(cfg_run, *loaders, device=torch.device("cpu"))

    assert "inactive tickers: T3" in caplog.text
    assert combined_scaled["n_active_tickers"] == pytest.approx(3.0)
    assert "text_gate_layer_0" in combined_scaled
    assert "text_gate_layer_1" in combined_scaled
    assert "text_gate_mean_abs" in combined_scaled
    assert combined_scaled["aci_gamma_eff"] < combined_scaled["aci_gamma"]

    summary_path = runs_dir / "smoke_gate_scaled" / "summary.json"
    summary_raw = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_raw["metrics"]["n_active_tickers"] == pytest.approx(3.0)
    assert "text_gate_mean_abs" in summary_raw["metrics"]
    assert load_run_summary(summary_path).status_label == "OK"

    # Also verify scale_gamma_by_horizon=False forwarding
    with open_dict(cfg_run):
        cfg_run.train.epochs = 1
        cfg_run.train.calibration.scale_gamma_by_horizon = False
        cfg_run.paths.output_dir = str(tmp_path / "out_unscaled")
        cfg_run.paths.checkpoint_dir = str(tmp_path / "out_unscaled" / "checkpoints")
        cfg_run.experiment.run_id = "smoke_gate_unscaled"

    combined_unscaled = run_stage1_training(cfg_run, *loaders, device=torch.device("cpu"))
    assert combined_unscaled["aci_gamma_eff"] == pytest.approx(combined_unscaled["aci_gamma"])


def test_prepare_stage1_cache_diagnose_coverage_and_cli_diagnose_only(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dates = pd.bdate_range("2015-01-02", "2023-12-29")
    rng = np.random.default_rng(123)

    def _ohlcv(base: float, idx_dates: pd.DatetimeIndex) -> pd.DataFrame:
        rets = rng.normal(0.0002, 0.012, size=len(idx_dates))
        close = base * np.exp(np.cumsum(rets))
        return pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.005,
                "Low": close * 0.995,
                "Close": close,
                "Volume": np.full(len(idx_dates), 1_000_000.0),
            },
            index=idx_dates,
        )

    spy_df = _ohlcv(300.0, dates)
    vix_s = pd.Series(np.full(len(dates), 18.0), index=dates, name="VIX")

    # DEAD stops trading before 2020-12-01 -> active in Fold 1 Val-2, inactive in Fold 1/2/3 Test
    dead_dates = dates[dates < pd.Timestamp("2020-12-01")]
    tickers = ["AAPL", "MSFT", "DEAD"]
    panel = build_stage1_panel_arrays(
        {
            "AAPL": _ohlcv(120.0, dates),
            "MSFT": _ohlcv(220.0, dates),
            "DEAD": _ohlcv(50.0, dead_dates),
        },
        spy_df,
        vix_s,
        tickers,
        start_date="2015-01-02",
        end_date="2023-12-29",
    )

    report = prep_cli.diagnose_panel_tradable_coverage(
        panel, folds=(1, 2, 3), horizon=10, embargo_bars=14, lookback=96
    )
    assert report["n_tickers"] == 3
    assert report["folds"][1]["n_active_tickers"] == 2
    assert report["folds"][1]["inactive_tickers"] == ["DEAD"]
    assert report["folds"][2]["n_active_tickers"] == 2
    assert report["folds"][2]["inactive_tickers"] == ["DEAD"]
    assert report["folds"][3]["n_active_tickers"] == 2
    assert report["folds"][3]["inactive_tickers"] == ["DEAD"]

    cache_path = stage1_panel_cache_path(tmp_path, "dev", 2)
    save_stage1_panel_cache(cache_path, panel)

    with caplog.at_level(logging.WARNING):
        checked = prep_cli.main(
            [
                "--root",
                str(tmp_path),
                "--ticker-set",
                "dev",
                "--folds",
                "2",
                "--diagnose-only",
            ]
        )
    assert checked == [cache_path]
    assert "DEAD" in caplog.text
