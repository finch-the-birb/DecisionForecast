"""Smoke tests for Stage 1 Hydra config composition, stub cleanup, and package imports."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.models.outputs import ModelOutput, compute_pred_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

EXPECTED_QUANTILES = [
    0.005,
    0.01,
    0.015,
    0.025,
    0.035,
    0.05,
    0.075,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
    0.99,
]


@pytest.mark.smoke
def test_stage1_hydra_composition() -> None:
    """Verify configs/config.yaml composes Stage 1 defaults with exact Stage 1 invariants."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config")

    assert "explain" not in cfg
    assert cfg.data.name == "fnspid_stage1"
    assert cfg.data.lookback_T == 96
    assert cfg.data.patch_len == 16
    assert cfg.data.patch_stride == 8
    assert cfg.data.horizon == 10
    assert cfg.data.purge_bars == 9
    assert cfg.data.embargo_bars == 14
    assert list(cfg.data.folds) == [1, 2, 3]
    assert list(cfg.data.splits) == ["train", "val_1", "val_2", "test"]
    assert cfg.data.selective_revin is True
    assert cfg.data.basis == "four_group_orthogonal_plus_macro"

    paper_tickers = list(cfg.data.tickers.paper)
    assert len(paper_tickers) == 61
    assert len(set(paper_tickers)) == 61
    assert "UNH" not in paper_tickers
    assert "VZ" not in paper_tickers

    assert cfg.data.text.encoder == "ProsusAI/finbert"
    assert cfg.data.text.layer_mode == "layer11"
    assert cfg.data.text.raw_dim == 768
    assert cfg.data.text.d_bot == 64
    assert cfg.data.text.d_mil == 32
    assert cfg.data.text.text_dim == 16
    assert cfg.data.text.dropout == pytest.approx(0.4)
    assert cfg.data.text.market_tz == "America/New_York"
    assert cfg.data.text.close_time == "16:00"
    assert cfg.data.text.fold_isolated_cache is True

    assert cfg.model.name == "timexer_qr"
    assert cfg.model.variant == "timexer_qr"
    assert cfg.model.mode == "M3"
    assert cfg.model.horizon == 10
    assert cfg.model.d_model == 64
    assert cfg.model.n_heads == 4
    assert cfg.model.e_layers == 2
    assert cfg.model.d_ff == 256
    assert cfg.model.dropout == pytest.approx(0.1)
    assert cfg.model.patch_len == 16
    assert cfg.model.patch_stride == 8
    assert len(cfg.model.quantiles) == 15
    assert list(cfg.model.quantiles) == pytest.approx(EXPECTED_QUANTILES)
    assert cfg.model.loss.kind == "quantile_huber"
    assert cfg.model.loss.delta == pytest.approx(0.001)
    assert cfg.model.loss.lambda_cross == pytest.approx(0.05)
    assert cfg.model.loss.scale_cross_by_delta_tau is True
    assert cfg.model.chernozhukov_sort_eval_only is True
    assert cfg.model.use_horizon_scale_head is True
    assert cfg.model.use_destat_conditioning is True

    resolved_exp = OmegaConf.to_container(cfg.experiment, resolve=True)
    assert resolved_exp["name"] == "timexer_qr_T96_H10_s42"


@pytest.mark.smoke
def test_no_signature_stub_and_dual_ts_signature_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure no config references the legacy 30ts stub and dual_ts resolves per fold."""
    monkeypatch.delenv("SIGNATURE_PATH", raising=False)
    for yaml_path in CONFIG_DIR.rglob("*.yaml"):
        text = yaml_path.read_text(encoding="utf-8")
        assert "paper_fold1_signature_30ts.json" not in text, f"Stub found in {yaml_path}"

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["data=fnspid_dual_ts", "data.fold=2"])
    sig_path = OmegaConf.select(cfg, "data.signature_path")
    assert sig_path == "data/signatures/paper_fold2_signature_volatility_30ts.json"


@pytest.mark.smoke
def test_surviving_src_packages_import_cleanly() -> None:
    """Verify all surviving src modules import without legacy dependencies."""
    modules = [
        "src",
        "src.data",
        "src.data.collate",
        "src.data.dataset",
        "src.data.embeddings",
        "src.data.paths",
        "src.data.selective_norm",
        "src.data.text_compact",
        "src.data.text_series",
        "src.data.walk_forward",
        "src.evaluation",
        "src.evaluation.conformal",
        "src.evaluation.garch_baseline",
        "src.evaluation.metrics",
        "src.evaluation.plot_inference",
        "src.features",
        "src.features.technical",
        "src.models",
        "src.models.ablate",
        "src.models.fusion",
        "src.models.heads",
        "src.models.losses",
        "src.models.outputs",
        "src.training",
        "src.training.train",
        "src.utils",
        "src.utils.device",
        "src.utils.mlflow_helpers",
        "src.utils.seed",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


@pytest.mark.smoke
def test_model_output_and_backward_smoke() -> None:
    """Verify ModelOutput and compute_pred_loss produce finite backward gradients."""
    torch.manual_seed(0)
    layer = torch.nn.Linear(8, 10)
    x = torch.randn(2, 8)
    target = torch.randn(2, 10)
    pred = layer(x)
    assert pred.shape == (2, 10)
    assert torch.isfinite(pred).all()

    loss, metrics = compute_pred_loss(ModelOutput(pred=pred), target, loss_kind="huber", huber_delta=0.5)
    assert torch.isfinite(loss)
    assert "loss" in metrics and "l_pred" in metrics
    loss.backward()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.weight.grad.abs().sum() > 0
