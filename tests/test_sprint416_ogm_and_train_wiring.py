"""Smoke tests for Sprint 4.16 prior-anchored excess-loss OGM-GE, fusion weight decay,
text grad-norm telemetry, and TimeMixerQR / s416 training wiring.

Literature Grounding
--------------------
- [models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11), Sec. 3.2]
- [models/TSmodels/TimeMixer.pdf | pp. 4-5 | Eqs. (1)-(6)]
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.models.baselines_neural import PatchTSTQR, iTransformerQR
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.models.timemixer_qr import TimeMixerQR
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    _build_stage1_optimizer,
    _compute_text_grad_norm,
    _iter_ts_backbone_encoder_params,
    build_model,
    build_stage1_loss,
    compute_ogm_excess_ratio,
    compute_ogm_k_ts,
    train_stage1_epoch,
)

pytestmark = pytest.mark.smoke


class _SyntheticPanelDataset(Dataset[dict[str, Any]]):
    """Minimal synthetic panel dataset for 1-epoch Stage 1 training smoke tests."""

    def __init__(
        self,
        *,
        n_dates: int = 4,
        n_assets: int = 3,
        seq_len: int = 24,
        horizon: int = 4,
        d_endo: int = 3,
        d_exo: int = 19,
        d_text: int = 17,
        seed: int = 42,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x_endo = torch.randn((n_dates, n_assets, seq_len, d_endo), generator=g)
        self.x_endo[:, :, :, 1:] = self.x_endo[:, :, :, 1:].abs() + 0.05
        self.x_exo = torch.randn((n_dates, n_assets, seq_len, d_exo), generator=g)
        self.x_text = torch.randn((n_dates, n_assets, seq_len, d_text), generator=g)
        # Ensure news is active on the last step so OGM-GE triggers
        self.x_text[:, :, -1, -1] = 1.5
        self.revin_mu = torch.zeros((n_dates, n_assets))
        self.revin_sigma = torch.full((n_dates, n_assets), 0.02)
        self.gjr_cum_sigma = torch.full((n_dates, n_assets, horizon), 0.02)
        self.y = torch.randn((n_dates, n_assets, horizon), generator=g) * 0.02
        self.is_tradable = torch.ones((n_dates, n_assets), dtype=torch.bool)

    def __len__(self) -> int:
        return int(self.x_endo.size(0))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "x_endo": self.x_endo[idx],
            "x_exo": self.x_exo[idx],
            "x_text": self.x_text[idx],
            "revin_mu": self.revin_mu[idx],
            "revin_sigma": self.revin_sigma[idx],
            "gjr_cum_sigma": self.gjr_cum_sigma[idx],
            "y": self.y[idx],
            "is_tradable": self.is_tradable[idx],
            "date_idx": idx,
        }


def _make_cfg(
    model_name: str,
    *,
    seq_len: int = 24,
    horizon: int = 4,
    extra_model: dict[str, Any] | None = None,
    extra_train: dict[str, Any] | None = None,
) -> Any:
    model_dict: dict[str, Any] = {
        "name": model_name,
        "d_endo": 3,
        "d_exo": 19,
        "d_model": 16,
        "n_heads": 2,
        "e_layers": 1,
        "d_ff": 32,
        "patch_len": 6,
        "patch_stride": 6,
        "dropout": 0.0,
        "quantiles": list(STAGE1_QUANTILES),
        "loss": {"kind": "crps_winkler"},
    }
    if extra_model:
        model_dict.update(extra_model)
    train_dict: dict[str, Any] = {
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "head_lr_mult": 0.25,
        "text_lr_mult": 0.5,
        "text_weight_decay": 0.02,
    }
    if extra_train:
        train_dict.update(extra_train)
    return OmegaConf.create(
        {
            "data": {
                "lookback_T": seq_len,
                "horizon": horizon,
                "text": {"enabled": True, "text_dim": 16},
            },
            "model": model_dict,
            "train": train_dict,
        }
    )


def test_ogm_ge_excess_loss() -> None:
    """Verify prior-anchored excess-loss OGM-GE is active when TS leads text above L_0."""
    loss_null = 0.595
    loss_txt = 0.590  # e_txt = 0.005
    loss_ts = 0.580  # e_ts = 0.015 -> rho_ex = 3.0

    rho_ex = compute_ogm_excess_ratio(loss_txt, loss_ts, loss_null)
    assert math.isclose(rho_ex, 3.0, rel_tol=1e-6)

    k_ts_ex = compute_ogm_k_ts(loss_txt, loss_ts, ogm_alpha=0.4, loss_null=loss_null, k_min=0.5)
    assert 0.5 <= k_ts_ex < 0.95

    # Legacy mode (loss_null=None) remains untouched and nearly inactive (~0.993)
    k_ts_legacy = compute_ogm_k_ts(loss_txt, loss_ts, ogm_alpha=0.4, loss_null=None)
    assert k_ts_legacy > 0.99

    # Lower bound k_min=0.5 is respected even at high ogm_alpha
    k_ts_floor = compute_ogm_k_ts(loss_txt, loss_ts, ogm_alpha=5.0, loss_null=loss_null, k_min=0.5)
    assert math.isclose(k_ts_floor, 0.5, rel_tol=1e-6)

    # No damping when text excess skill >= TS excess skill
    assert compute_ogm_k_ts(0.575, 0.580, ogm_alpha=0.4, loss_null=loss_null, k_min=0.5) == 1.0
    assert compute_ogm_k_ts(loss_txt, loss_ts, ogm_alpha=0.0, loss_null=loss_null, k_min=0.5) == 1.0


def test_recency_decay_raw_in_text_grad_norm_and_fusion_weight_decay() -> None:
    """Verify recency_decay_raw telemetry and per-group text_weight_decay on fusion modules."""
    cfg_tm = _make_cfg(
        "timemixer_s416_timemmd",
        extra_train={"weight_decay": 1e-4, "text_weight_decay": 0.02},
    )
    model_tm = build_model(cfg_tm)
    assert isinstance(model_tm, TimeMMDLateFusionWrapper)
    assert model_tm.pooling_mode == "masked_recency"
    assert model_tm.recency_decay_raw is not None

    # Zero all grads, then set only recency_decay_raw.grad
    for p in model_tm.parameters():
        p.grad = None
    assert _compute_text_grad_norm(model_tm) == 0.0
    model_tm.recency_decay_raw.grad = torch.tensor(3.0)
    gn = _compute_text_grad_norm(model_tm)
    assert math.isclose(gn, 3.0, rel_tol=1e-6)

    # Verify optimizer weight_decay separation for both TimeMMD and MSGCA
    for name in ("timemixer_s416_timemmd", "timemixer_s416_msgca"):
        cfg = _make_cfg(
            name,
            extra_model={"ogm_alpha": 0.4, "lambda_text_aux": 0.1},
            extra_train={"weight_decay": 1e-4, "text_weight_decay": 0.02},
        )
        model = build_model(cfg)
        opt, _ = _build_stage1_optimizer(cfg, model, text_encoder=None)

        wd_by_pid: dict[int, float] = {}
        for group in opt.param_groups:
            for p in group["params"]:
                wd_by_pid[id(p)] = float(group["weight_decay"])

        backbone_params = _iter_ts_backbone_encoder_params(model)
        assert len(backbone_params) > 0
        for p in backbone_params:
            assert math.isclose(wd_by_pid[id(p)], 1e-4, rel_tol=1e-6)

        if isinstance(model, TimeMMDLateFusionWrapper):
            fusion_check = [model.weight_text, model.recency_decay_raw]
        else:
            assert isinstance(model, MSGCACrossModalFusionWrapper)
            fusion_check = [model.msgca_gate, *list(model.text_in_proj.parameters())]
        for p in fusion_check:
            assert p is not None
            assert math.isclose(wd_by_pid[id(p)], 0.02, rel_tol=1e-6)


def test_train_wiring_timemixer_and_s416_backbones() -> None:
    """Verify build_model, optimizer, and 1-epoch train_stage1_epoch across Sprint 4.16 backbones."""
    ds = _SyntheticPanelDataset(n_dates=4, n_assets=3, seq_len=24, horizon=4)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    device = torch.device("cpu")

    # 1. TimeMixerQR (direct, timemmd, msgca) with OGM-GE excess-loss telemetry
    for name in ("timemixer_s416_direct", "timemixer_s416_timemmd", "timemixer_s416_msgca"):
        is_mm = name.endswith(("_timemmd", "_msgca"))
        cfg = _make_cfg(
            name,
            extra_model={"ogm_alpha": 0.4 if is_mm else 0.0, "lambda_text_aux": 0.1 if is_mm else 0.0},
        )
        model = build_model(cfg)
        core = (
            model.backbone
            if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
            else model
        )
        assert isinstance(core, TimeMixerQR)
        assert core.max_log_scale == 1.25
        assert core.scale_feature_mode == "asym_har_v2"
        assert core.scale_use_enc_repr is True

        criterion = build_stage1_loss(cfg)
        optimizer, _ = _build_stage1_optimizer(cfg, model, text_encoder=None)
        stats = train_stage1_epoch(
            model,
            None,
            loader,
            optimizer,
            criterion,
            device,
            lambda_text_aux=0.1 if is_mm else 0.0,
            ogm_alpha=0.4 if is_mm else 0.0,
            ogm_k_min=0.5,
        )
        assert math.isfinite(stats["loss"])
        assert stats["grad_norm_backbone_step0"] > 0.0
        assert stats["crossing_rate"] == 0.0
        if is_mm:
            assert "ogm_rho_excess_mean" in stats
            assert stats["ogm_rho_excess_mean"] > 0.0
            assert 0.5 <= stats["ogm_k_ts_mean"] <= 1.0

    # 2. PatchTSTQR(pool_mode="mean_last"), TimeXerQR(use_replication_pad=True, pool_mode="mean_last"),
    #    and iTransformerQR(norm_scope="none" | "target_only")
    variants: list[tuple[str, dict[str, Any], type[torch.nn.Module]]] = [
        ("patchtst_s416_direct", {"pool_mode": "mean_last"}, PatchTSTQR),
        (
            "timexer_s416_direct",
            {"use_replication_pad": True, "pool_mode": "mean_last", "use_exo_instance_norm": False},
            TimeXerQR,
        ),
        ("itransformer_s416_direct", {"norm_scope": "none", "use_instance_norm": False}, iTransformerQR),
        (
            "itransformer_s416_direct",
            {"norm_scope": "target_only", "use_instance_norm": True},
            iTransformerQR,
        ),
    ]
    for name, extra_model, expected_cls in variants:
        cfg = _make_cfg(name, extra_model=extra_model)
        model = build_model(cfg)
        assert isinstance(model, expected_cls)
        criterion = build_stage1_loss(cfg)
        optimizer, _ = _build_stage1_optimizer(cfg, model, text_encoder=None)
        stats = train_stage1_epoch(model, None, loader, optimizer, criterion, device)
        assert math.isfinite(stats["loss"])
        assert stats["grad_norm_backbone_step0"] > 0.0
        assert stats["crossing_rate"] == 0.0
