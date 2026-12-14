"""Contract suite 14: Phase 4 Stage 2 Conformal SOCP + LoRA handoff & zero-edit external plug-in smoke."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import src.stage1.registry as reg
from src.data.embedding_providers import HFTransformerEmbeddingProvider
from src.models.quantile_losses import STAGE1_QUANTILES
from src.stage1 import (
    Stage1Output,
    TSBackboneProtocol,
    build_clean_golden_forecaster,
    build_synthetic_golden_batch,
    register_backbone,
)
from src.training.builder import (
    build_optimizer_and_scheduler,
    build_stage1_forecaster,
    build_stage1_loss,
)
from src.training.engine import train_one_epoch
from src.training.evaluator import evaluate_forecaster_split

pytestmark = pytest.mark.smoke


class _Offline384Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(128, 384)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        del attention_mask
        return self.emb(input_ids % 128)


class _Rank2LoRAHook(nn.Module):
    """External Stage 2 rank-2 LoRA adapter attached purely via register_forward_hook."""

    def __init__(self, in_features: int, out_features: int, rank: int = 2, scale: float = 0.5) -> None:
        super().__init__()
        self.scale = scale
        self.lora_a = nn.Parameter(torch.randn(in_features, rank) * 0.1)
        self.lora_b = nn.Parameter(torch.randn(rank, out_features) * 0.1)

    def hook(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
        x = inputs[0]
        delta = torch.matmul(torch.matmul(x, self.lora_a), self.lora_b) * self.scale
        return output + delta


def test_external_registered_backbone_and_384d_hf_provider_run_through_training_engine_zero_edits() -> None:
    plugin_key = "external_sota_mock"
    try:
        @register_backbone(plugin_key)
        class _ExternalSOTAMockBackbone(nn.Module):
            def __init__(self, seq_len: int = 60, d_endo: int = 3, d_exo: int = 19, d_model: int = 24) -> None:
                super().__init__()
                self.seq_len, self.d_endo, self.d_exo = seq_len, d_endo, d_exo
                self.d_token: int = d_model
                self.d_repr: int = d_model
                self.in_proj = nn.Linear(d_endo + d_exo, d_model)
                self.temporal_mix = nn.Linear(seq_len, 5)

            def encode_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor:
                bsz = x_endo.size(0)
                exo = x_endo.new_zeros((bsz, self.seq_len, self.d_exo)) if x_exo is None else x_exo
                h = torch.tanh(self.in_proj(torch.cat([x_endo, exo], dim=-1)))  # [B, L, D]
                tokens = self.temporal_mix(h.transpose(1, 2)).transpose(1, 2)  # [B, 5, D]
                assert tokens.shape == (bsz, 5, self.d_token)
                return tokens

            def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
                return tokens.mean(dim=1)  # [B, D]

        def _tok(batch: Sequence[str], **_kw: object) -> dict[str, torch.Tensor]:
            ids = [[(idx + j + 1) % 64 for j in range(6)] for idx, _ in enumerate(batch)]
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.ones((len(batch), 6), dtype=torch.long)}

        torch.manual_seed(42)
        provider = HFTransformerEmbeddingProvider(
            model_name="offline/sota-384", raw_dim=384, pooling_mode="mean",
            normalize_l2=True, device="cpu", tokenizer=_tok, encoder=_Offline384Encoder(),
        )
        vecs = provider.encode_texts(["Fed holds rates steady", "Semiconductor capex rises", ""])
        assert vecs.shape == (3, 384) and np.all(vecs[2] == 0.0)

        cfg: dict[str, Any] = {
            "data": {"lookback_T": 60, "horizon": 10, "d_endo": 3, "d_exo": 19},
            "backbone": {"name": plugin_key, "d_model": 24},
            "embedding": {"provider": "hf_transformer", "raw_dim": 384},
            "aggregator": {"name": "set_transformer", "d_bot": 16, "d_out": 8, "n_heads": 4, "dropout": 0.0},
            "fusion": {"name": "msgca", "n_heads": 4, "dropout": 0.0, "msgca_gate_init": 0.15, "use_news_scale": True},
            "head": {"type": "direct_iqf", "hidden_dim": 32, "dropout": 0.0},
            "scale": {"type": "asym_har_v2", "hidden_dim": 16, "use_enc_repr": True, "use_news_scale": True},
            "loss": {"kind": "crps_winkler"},
            "train": {"lr": 1e-3, "weight_decay": 1e-4, "epochs": 2, "scheduler": {"kind": "cosine"}},
            "quantiles": list(STAGE1_QUANTILES),
        }

        forecaster = build_stage1_forecaster(cfg, cache_meta={"raw_dim": 384})
        assert isinstance(forecaster.backbone, TSBackboneProtocol)
        criterion = build_stage1_loss(cfg)
        optimizer, _ = build_optimizer_and_scheduler(forecaster, cfg)

        gen = torch.Generator().manual_seed(42)
        items: list[dict[str, torch.Tensor]] = []
        for _ in range(2):
            bag_embs = torch.zeros((3, 60, 2, 384), dtype=torch.float32)
            bag_mask = torch.zeros((3, 60, 2), dtype=torch.bool)
            bag_embs[1, -1, 0] = torch.from_numpy(vecs[0])
            bag_embs[2, -2, 0] = torch.from_numpy(vecs[1])
            bag_mask[1, -1, 0] = True
            bag_mask[2, -2, 0] = True
            sig = torch.full((3,), 0.02)
            items.append({
                "x_endo": torch.randn((3, 60, 3), generator=gen) * 0.02,
                "x_exo": torch.randn((3, 60, 19), generator=gen),
                "y": torch.randn((3, 10), generator=gen) * 0.02,
                "revin_mu": torch.zeros(3),
                "revin_sigma": sig,
                "gjr_cum_sigma": sig.unsqueeze(1) * torch.arange(1, 11, dtype=torch.float32).sqrt().unsqueeze(0),
                "is_tradable": torch.tensor([True, True, False]),
                "bag_embs": bag_embs,
                "bag_mask": bag_mask,
                "msg_count": bag_mask.float().sum(-1),
            })

        loader: DataLoader[Any] = DataLoader(cast(Dataset[Any], items), batch_size=2, num_workers=0)
        dev = torch.device("cpu")
        tr_stats = train_one_epoch(forecaster, loader, optimizer, criterion, dev)
        ev_stats = evaluate_forecaster_split(forecaster, loader, criterion, dev)

        assert np.isfinite(tr_stats["loss"]) and np.isfinite(ev_stats["crps"])
        assert tr_stats["grad_norm_backbone_step0"] > 0.0
        assert tr_stats["grad_norm_head_step0"] > 0.0
        assert tr_stats["grad_norm_text_step0"] > 0.0
    finally:
        reg._BACKBONE_REGISTRY.pop(plugin_key, None)


def test_stage2_conformal_socp_panel_contract_and_frozen_backbone_lora_hook_grads() -> None:
    torch.manual_seed(42)
    forecaster = build_clean_golden_forecaster("patchtst", "msgca", "set_transformer", seed=42, init_weights_path=None)
    with torch.no_grad():
        for name, p in forecaster.fusion.named_parameters():
            if "msgca_gate" in name:
                p.fill_(0.25)

    t_steps, k_assets, horizon, n_q = 4, 3, 10, len(STAGE1_QUANTILES)
    flat = build_synthetic_golden_batch(seed=19, batch_size=t_steps * k_assets)
    x_endo = flat["x_endo"].reshape(t_steps, k_assets, 60, 1)
    x_exo = flat["x_exo"].reshape(t_steps, k_assets, 60, 12)
    bag_embs = flat["bag_embs"].reshape(t_steps, k_assets, 60, 4, 768)
    bag_mask = flat["bag_mask"].reshape(t_steps, k_assets, 60, 4)
    msg_cnt = flat["msg_count"].reshape(t_steps, k_assets, 60)
    mu = flat["revin_mu"].reshape(t_steps, k_assets)
    sig = flat["revin_sigma"].reshape(t_steps, k_assets)
    valid_mask = torch.ones((t_steps, k_assets), dtype=torch.bool)
    valid_mask[-1, -1] = False

    # Freeze 100% of Stage 1 base weights as in Stage 2 decision-focused LoRA fine-tuning
    forecaster.eval()
    for param in forecaster.parameters():
        param.requires_grad_(False)

    with torch.no_grad():
        base_out = forecaster.forward_panel(
            x_endo, x_exo, bag_embs=bag_embs, bag_mask=bag_mask,
            msg_count=msg_cnt, revin_mu=mu, revin_sigma=sig, valid_mask=valid_mask,
        )

    assert isinstance(base_out, Stage1Output)
    assert base_out.q_hat.shape == (t_steps, k_assets, horizon, n_q)
    assert base_out.sigma_h.shape == (t_steps, k_assets, horizon)
    assert base_out.valid_mask is not None and torch.equal(base_out.valid_mask, valid_mask)
    assert torch.isfinite(base_out.q_hat).all() and torch.isfinite(base_out.sigma_h).all()
    assert bool((base_out.sigma_h > 0.0).all())
    assert float(torch.diff(base_out.q_hat, dim=-1).min().item()) >= 0.0  # Non-crossing Q=15 SOCP contract

    # Attach rank-2 LoRA residual hooks onto 1 linear layer in backbone + 1 linear layer in fusion
    bb_linear = next(m for m in forecaster.backbone.modules() if isinstance(m, nn.Linear))
    fus_linear = next(m for m in forecaster.fusion.modules() if isinstance(m, nn.Linear))
    lora_bb = _Rank2LoRAHook(bb_linear.in_features, bb_linear.out_features, rank=2)
    lora_fus = _Rank2LoRAHook(fus_linear.in_features, fus_linear.out_features, rank=2)

    handles = [
        bb_linear.register_forward_hook(lora_bb.hook),
        fus_linear.register_forward_hook(lora_fus.hook),
    ]
    try:
        lora_out = forecaster.forward_panel(
            x_endo, x_exo, bag_embs=bag_embs, bag_mask=bag_mask,
            msg_count=msg_cnt, revin_mu=mu, revin_sigma=sig, valid_mask=valid_mask,
        )
        assert float((lora_out.q_hat - base_out.q_hat).abs().max().item()) > 1e-5
        assert float(torch.diff(lora_out.q_hat, dim=-1).min().item()) >= 0.0

        # Differentiable Stage 2 risk-adjusted portfolio surrogate objective over valid_mask
        median_ret = lora_out.q_hat[..., 7]  # tau=0.50 [T, K, H]
        left_tail_es_proxy = -lora_out.q_hat[..., :6].mean(dim=-1)  # mean left-tail loss [T, K, H]
        socp_surrogate_loss = (left_tail_es_proxy[valid_mask] - 0.5 * median_ret[valid_mask] + 0.2 * lora_out.sigma_h[valid_mask]).mean()
        assert torch.isfinite(socp_surrogate_loss)
        socp_surrogate_loss.backward()

        for adapter_name, adapter in (("backbone_lora", lora_bb), ("fusion_lora", lora_fus)):
            for pname, lp in adapter.named_parameters():
                assert lp.grad is not None, f"Missing gradient on {adapter_name}.{pname}"
                assert torch.isfinite(lp.grad).all() and float(lp.grad.norm().item()) > 0.0

        assert all(p.grad is None for p in forecaster.parameters()), "Frozen Stage 1 base weights received grads!"
    finally:
        for h in handles:
            h.remove()
