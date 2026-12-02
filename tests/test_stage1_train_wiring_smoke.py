"""Synthetic smoke tests for Stage 1 Hydra configs, model/MIL wiring, and train->val->cal->test loop."""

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
from omegaconf import OmegaConf, open_dict
from torch.utils.data import DataLoader, Dataset

from src.data.panel_dataset import SynchronizedPanelDataset
from src.evaluation.asymmetric_cqr_aci import calibrate_panel_asymmetric_cqr_aci
from src.evaluation.stage1_scoring import evaluate_stage1_scores
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    iTransformerQR,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.models.text_mil import GatedAttentionMILTextEncoder
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    build_model,
    build_stage1_loss,
    build_text_encoder,
    evaluate_stage1_panel,
    make_panel_loader,
    run_stage1_training,
    train_stage1_epoch,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

STAGE1_NEURAL_CONFIGS = [
    ("timexer_qr", TimeXerQR, True),
    ("timexer_late", TimeMMDLateFusionWrapper, True),
    ("dlinear_qr", DLinearQR, False),
    ("patchtst_qr", PatchTSTQR, False),
    ("itransformer_qr", iTransformerQR, False),
    ("dlinear_qr_timemmd", TimeMMDLateFusionWrapper, True),
    ("patchtst_qr_timemmd", TimeMMDLateFusionWrapper, True),
]


class _SyntheticPanelWithBags(Dataset[dict[str, torch.Tensor]]):
    """Wrap SynchronizedPanelDataset with synthetic FinBERT bag tensors in memory."""

    def __init__(
        self,
        base: SynchronizedPanelDataset,
        *,
        max_items: int = 3,
        raw_dim: int = 768,
        seed: int = 0,
    ) -> None:
        self.base = base
        self.max_items = max_items
        self.raw_dim = raw_dim
        self.rng = np.random.default_rng(seed)
        n_items = len(base)
        n_tickers = len(base.tickers)
        lookback = base.lookback
        self.bag_embs = torch.from_numpy(
            self.rng.normal(0.0, 0.2, size=(n_items, n_tickers, lookback, max_items, raw_dim)).astype(
                np.float32
            )
        )
        self.bag_mask = torch.zeros((n_items, n_tickers, lookback, max_items), dtype=torch.bool)
        self.msg_count = torch.zeros((n_items, n_tickers, lookback), dtype=torch.int64)
        self.bag_mask[:, :, ::2, :2] = True
        self.msg_count[:, :, ::2] = 2

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.base[idx]
        item["bag_embs"] = self.bag_embs[idx]
        item["bag_mask"] = self.bag_mask[idx]
        item["msg_count"] = self.msg_count[idx]
        return item


def _make_synthetic_panel_dataset(
    *,
    n_dates: int = 130,
    n_tickers: int = 4,
    lookback: int = 96,
    horizon: int = 10,
    sample_indices: np.ndarray,
    seed: int = 0,
) -> SynchronizedPanelDataset:
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    rets = rng.normal(0.0003, 0.015, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))

    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = np.abs(rng.normal(0.012, 0.004, size=(n_dates, n_tickers))).astype(np.float32)
    endo_panel[..., 2] = np.abs(rng.normal(0.011, 0.004, size=(n_dates, n_tickers))).astype(np.float32)

    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)
    is_tradable[:, -1] = np.arange(n_dates) % 5 != 0  # exercise non-tradable masking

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


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


@pytest.mark.parametrize(("model_name", "expected_cls", "expects_text"), STAGE1_NEURAL_CONFIGS)
def test_stage1_hydra_configs_and_builders(
    model_name: str,
    expected_cls: type[torch.nn.Module],
    expects_text: bool,
) -> None:
    cfg = _compose_cfg(["data=fnspid_stage1", f"model={model_name}"])

    assert cfg.data.name == "fnspid_stage1"
    assert cfg.data.lookback_T == 96
    assert cfg.data.horizon == 10
    assert cfg.model.name == model_name
    assert cfg.model.horizon == 10
    assert len(cfg.model.quantiles) == 15
    assert list(cfg.model.quantiles) == pytest.approx(list(STAGE1_QUANTILES))
    assert cfg.model.loss.kind == "quantile_huber"
    assert cfg.model.chernozhukov_sort_eval_only is True

    assert "proto" not in cfg.train
    assert cfg.train.val_metric == "crps"
    assert cfg.train.calibration.alpha == pytest.approx(0.10)
    assert cfg.train.calibration.gamma == pytest.approx(0.005)
    assert cfg.train.calibration.window_size == 250

    model = build_model(cfg)
    assert isinstance(model, expected_cls)
    assert tuple(model.quantiles) == pytest.approx(STAGE1_QUANTILES)  # type: ignore[arg-type]
    assert int(model.seq_len) == 96  # type: ignore[arg-type]
    assert int(model.horizon) == 10  # type: ignore[arg-type]

    text_encoder = build_text_encoder(cfg)
    if expects_text:
        assert isinstance(text_encoder, GatedAttentionMILTextEncoder)
    else:
        assert text_encoder is None

    criterion = build_stage1_loss(cfg)
    assert criterion.quantiles == STAGE1_QUANTILES

    # Disabled text must suppress text_encoder even on multimodal configs
    with open_dict(cfg):
        cfg.data.text.enabled = False
    assert build_text_encoder(cfg) is None


def test_timexer_modes_and_custom_quantiles_passthrough() -> None:
    for mode, wants_text in [("M0", False), ("M1", False), ("M3", True)]:
        cfg = _compose_cfg(
            [
                "data=fnspid_stage1",
                "model=timexer_qr",
                f"model.mode={mode}",
                "model.quantiles=[0.1,0.5,0.9]",
            ]
        )
        model = build_model(cfg)
        assert isinstance(model, TimeXerQR)
        assert model.mode == mode
        assert model.quantiles == pytest.approx((0.1, 0.5, 0.9))
        criterion = build_stage1_loss(cfg)
        assert criterion.quantiles == pytest.approx((0.1, 0.5, 0.9))
        text_encoder = build_text_encoder(cfg)
        if wants_text:
            assert isinstance(text_encoder, GatedAttentionMILTextEncoder)
        else:
            assert text_encoder is None


@pytest.mark.parametrize(
    "model_name",
    [
        "timexer_qr",
        "timexer_late",
        "dlinear_qr",
        "patchtst_qr",
        "itransformer_qr",
        "dlinear_qr_timemmd",
        "patchtst_qr_timemmd",
    ],
)
def test_stage1_train_val1_val2_cqr_aci_end_to_end_smoke(
    model_name: str,
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    cfg = _compose_cfg(["data=fnspid_stage1", f"model={model_name}"])
    with open_dict(cfg):
        cfg.train.epochs = 1
        cfg.train.batch_size = 2
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.paths.output_dir = str(tmp_path / model_name)
        cfg.paths.checkpoint_dir = str(tmp_path / model_name / "checkpoints")

    model = build_model(cfg)
    text_encoder = build_text_encoder(cfg)
    criterion = build_stage1_loss(cfg)

    train_base = _make_synthetic_panel_dataset(
        n_dates=130, n_tickers=4, sample_indices=np.array([96, 97, 98, 99]), seed=1
    )
    val1_base = _make_synthetic_panel_dataset(
        n_dates=130, n_tickers=4, sample_indices=np.array([96, 97, 98, 99]), seed=2
    )
    val2_base = _make_synthetic_panel_dataset(
        n_dates=130, n_tickers=4, sample_indices=np.arange(96, 108), seed=3
    )
    test_base = _make_synthetic_panel_dataset(
        n_dates=130, n_tickers=4, sample_indices=np.array([96, 97, 98, 99]), seed=4
    )

    if text_encoder is not None:
        train_ds: Dataset[Any] = _SyntheticPanelWithBags(train_base, seed=11)
        val1_ds: Dataset[Any] = _SyntheticPanelWithBags(val1_base, seed=12)
        val2_ds: Dataset[Any] = _SyntheticPanelWithBags(val2_base, seed=13)
        test_ds: Dataset[Any] = _SyntheticPanelWithBags(test_base, seed=14)
    else:
        train_ds, val1_ds, val2_ds, test_ds = train_base, val1_base, val2_base, test_base

    train_loader = make_panel_loader(train_ds, batch_size=2, shuffle=False, num_workers=0)
    val1_loader = make_panel_loader(val1_ds, batch_size=2, shuffle=False, num_workers=0)
    val2_loader = make_panel_loader(val2_ds, batch_size=2, shuffle=False, num_workers=0)
    test_loader = make_panel_loader(test_ds, batch_size=2, shuffle=False, num_workers=0)

    params = list(model.parameters())
    if text_encoder is not None:
        params.extend(text_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    train_stats = train_stage1_epoch(
        model,
        text_encoder,
        train_loader,
        optimizer,
        criterion,
        torch.device("cpu"),
        grad_clip=1.0,
    )
    assert all(math.isfinite(v) for v in train_stats.values())

    # Verify both model and text_encoder received finite non-zero gradients
    model_grad_norms = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(model_grad_norms) > 0 and all(math.isfinite(g) for g in model_grad_norms)
    assert sum(model_grad_norms) > 0.0
    if text_encoder is not None:
        mil_grad_norms = [
            p.grad.detach().norm().item()
            for p in text_encoder.parameters()
            if p.requires_grad and p.grad is not None
        ]
        assert len(mil_grad_norms) > 0 and all(math.isfinite(g) for g in mil_grad_norms)
        assert sum(mil_grad_norms) > 0.0

    # Val-1 evaluation
    val1_metrics = evaluate_stage1_panel(
        model,
        text_encoder,
        val1_loader,
        criterion,
        torch.device("cpu"),
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        return_tensors=False,
    )
    for key in ("wql", "crps", "winkler", "fz0", "es", "coverage", "mpiw"):
        assert key in val1_metrics and math.isfinite(val1_metrics[key])
    assert val1_metrics["crossing_rate"] == pytest.approx(0.0)

    # Val-2 -> Test CQR + ACI calibration
    _, val2_tensors = evaluate_stage1_panel(
        model,
        text_encoder,
        val2_loader,
        criterion,
        torch.device("cpu"),
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        return_tensors=True,
    )
    _, test_tensors = evaluate_stage1_panel(
        model,
        text_encoder,
        test_loader,
        criterion,
        torch.device("cpu"),
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        return_tensors=True,
    )
    assert val2_tensors["preds"].shape == (12, 4, 10, 15)
    assert test_tensors["preds"].shape == (4, 4, 10, 15)

    cal_res = calibrate_panel_asymmetric_cqr_aci(
        val2_tensors["preds"].numpy(),
        val2_tensors["targets"].numpy(),
        test_tensors["preds"].numpy(),
        test_tensors["targets"].numpy(),
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=250,
        valid_cal=val2_tensors["valid_mask"].numpy(),
        valid_test=test_tensors["valid_mask"].numpy(),
    )
    assert cal_res.quantiles_cal is not None
    assert cal_res.quantiles_cal.shape == (4, 4, 10, 15)
    assert np.isfinite(cal_res.quantiles_cal).all()
    assert cal_res.es_cal is not None and np.isfinite(cal_res.es_cal).all()

    cal_scores = evaluate_stage1_scores(
        cal_res.quantiles_cal,
        test_tensors["targets"].numpy(),
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        valid_mask=test_tensors["valid_mask"].numpy(),
    )
    assert all(math.isfinite(v) for v in cal_scores.values())

    # Verify full run_stage1_training entrypoint writes artifacts cleanly
    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in combined.values())
    assert "val1_wql" in combined and "cal_winkler" in combined and "cal_fz0" in combined

    out_dir = Path(str(cfg.paths.output_dir))
    assert (out_dir / "checkpoints" / "best.pt").is_file()
    assert (out_dir / "test_predictions.pt").is_file()
    assert (out_dir / "calibrated_predictions.pt").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "config_resolved.yaml").is_file()
    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["model"] == model_name
    assert saved_metrics["horizon"] == 10
    resolved_cfg = OmegaConf.load(out_dir / "config_resolved.yaml")
    assert resolved_cfg.model.name == model_name


def test_precomputed_x_text_path_smoke() -> None:
    """Verify train_stage1_epoch/evaluate_stage1_panel also accept precomputed x_text batches."""
    torch.manual_seed(7)
    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr"])
    model = build_model(cfg)
    criterion = build_stage1_loss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = {
        "x_endo": torch.randn(2, 4, 96, 3),
        "x_exo": torch.randn(2, 4, 96, 19),
        "x_text": torch.randn(2, 4, 96, 17),
        "y": torch.randn(2, 4, 10) * 0.02,
        "revin_mu": torch.randn(2, 4) * 0.005,
        "revin_sigma": torch.rand(2, 4) * 0.03 + 0.01,
        "is_tradable": torch.tensor([[True, True, False, True], [True, True, True, True]]),
    }
    loader: DataLoader = DataLoader([batch, batch], batch_size=None, num_workers=0)  # type: ignore[arg-type]

    stats = train_stage1_epoch(model, None, loader, optimizer, criterion, torch.device("cpu"))
    assert all(math.isfinite(v) for v in stats.values())
    metrics = evaluate_stage1_panel(model, None, loader, criterion, torch.device("cpu"))
    assert all(math.isfinite(v) for v in metrics.values())
