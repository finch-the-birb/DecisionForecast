"""Contract suite 09: Composable Hydra configs (180 combos), W2.6 defaults, and registry builder."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import hydra
import pytest
import torch
from omegaconf import DictConfig

from src.models.quantile_losses import STAGE1_QUANTILES
from src.stage1.contracts import TextBagAggregatorProtocol
from src.training.builder import (
    build_optimizer_and_scheduler,
    build_stage1_forecaster,
    build_stage1_loss,
)

pytestmark = pytest.mark.smoke

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
BACKBONES = ("dlinear", "patchtst", "itransformer", "timemixer", "timexer")
FUSIONS = ("none", "timemmd", "msgca")
EMBEDDINGS = ("finbert", "hf_generic")
AGGREGATORS = ("naive_mean", "gated_mil", "set_transformer")
DATA_GROUPS = ("c100", "c300")


def _compose(overrides: list[str]) -> DictConfig:
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return hydra.compose(config_name="config", overrides=overrides)


def test_hydra_all_180_combinations_and_w26_canonical_defaults() -> None:
    default_cfg = _compose([])
    assert default_cfg.data.name == "c300"
    assert default_cfg.data.lookback_T == 60
    assert default_cfg.data.patch_len == 12
    assert default_cfg.data.patch_stride == 12
    assert default_cfg.train.batch_size == 16
    assert float(default_cfg.train.calibration.gamma) == 0.0
    assert default_cfg.train.calibration.score_scale_mode == "sigma"
    assert default_cfg.train.calibration.tail_mode == "endpoint_only"
    assert default_cfg.backbone.norm_scope == "target_only"

    composed_count = 0
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for data_name in DATA_GROUPS:
            for bb in BACKBONES:
                for fus in FUSIONS:
                    for emb in EMBEDDINGS:
                        for agg in AGGREGATORS:
                            cfg = hydra.compose(
                                config_name="config",
                                overrides=[
                                    f"data={data_name}",
                                    f"backbone={bb}",
                                    f"fusion={fus}",
                                    f"embedding={emb}",
                                    f"aggregator={agg}",
                                ],
                            )
                            composed_count += 1
                            assert cfg.data.lookback_T == 60
                            assert cfg.data.patch_len == 12
                            assert cfg.data.patch_stride == 12
                            assert cfg.train.batch_size == 16
                            assert float(cfg.train.calibration.gamma) == 0.0
                            assert cfg.train.calibration.score_scale_mode == "sigma"
                            assert cfg.train.calibration.tail_mode == "endpoint_only"
                            assert cfg.backbone.norm_scope == "target_only"
                            assert str(cfg.data.universe_manifest).endswith(
                                "paper_clean_300_universe.json" if data_name == "c300" else "paper_clean_universe.json"
                            )
    assert composed_count == 180


@pytest.mark.parametrize("backbone_name", BACKBONES)
@pytest.mark.parametrize("fusion_name", FUSIONS)
def test_builder_instantiates_forecaster_loss_and_optimizer_across_grid(
    backbone_name: str, fusion_name: str
) -> None:
    emb_name = "hf_generic" if fusion_name == "msgca" else "finbert"
    cfg = _compose([f"backbone={backbone_name}", f"fusion={fusion_name}", f"embedding={emb_name}", "aggregator=set_transformer"])
    forecaster = build_stage1_forecaster(cfg)
    criterion = build_stage1_loss(cfg)
    optimizer, scheduler = build_optimizer_and_scheduler(forecaster, cfg)

    assert scheduler is not None
    expected_groups = 3 if fusion_name == "none" else 4
    assert len(optimizer.param_groups) == expected_groups

    if fusion_name != "none":
        assert forecaster.text_aggregator is not None
        expected_dim = 384 if emb_name == "hf_generic" else 768
        assert cast(TextBagAggregatorProtocol, forecaster.text_aggregator).raw_dim == expected_dim

    y = torch.randn(2, 10) * 0.02
    q_dummy = torch.sort(torch.randn(2, 10, len(STAGE1_QUANTILES)) * 0.02, dim=-1).values
    loss_val, _ = criterion(q_dummy, y, valid_mask=torch.tensor([True, True]), scale_sigma=torch.full((2, 10), 0.02))
    assert torch.isfinite(loss_val)


def test_build_stage1_forecaster_cache_meta_raw_dim_512_auto_adaptation() -> None:
    cfg = _compose(["backbone=timexer", "fusion=msgca", "embedding=finbert", "aggregator=gated_mil"])
    assert int(cfg.embedding.raw_dim) == 768

    forecaster = build_stage1_forecaster(cfg, cache_meta={"raw_dim": 512, "embedding_provider": "custom_512"})
    assert forecaster.text_aggregator is not None
    agg_proto = cast(TextBagAggregatorProtocol, forecaster.text_aggregator)
    assert agg_proto.raw_dim == 512

    forecaster.train()
    x_endo = torch.randn(2, 60, 3)
    x_exo = torch.randn(2, 60, 19)
    bag_embs = torch.randn(2, 60, 2, 512)
    bag_mask = torch.zeros(2, 60, 2, dtype=torch.bool)
    bag_mask[1, -3:, 0] = True
    out = forecaster(
        x_endo, x_exo, bag_embs=bag_embs, bag_mask=bag_mask,
        msg_count=bag_mask.float().sum(-1), revin_mu=torch.zeros(2), revin_sigma=torch.full((2,), 0.02),
    )
    assert out.q_hat.shape == (2, 10, len(STAGE1_QUANTILES))
    assert torch.isfinite(out.q_hat).all() and torch.isfinite(out.sigma_h).all()
