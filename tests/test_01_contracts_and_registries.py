"""Contract suite 01: Stage 1 norm scopes, frozen dataclasses, runtime protocols, and 6 registries."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest
import torch

import src.stage1.registry as reg
from src.data.embedding_providers import FinBERTEmbeddingProvider
from src.models.backbones import PatchTSTBackbone
from src.models.text_mil import GatedAttentionMILTextEncoder
from src.stage1 import (
    VALID_STAGE1_NORM_SCOPES,
    AsymHARScaleHead,
    DirectIQFQuantileHead,
    EmbeddingProviderProtocol,
    FusionProtocol,
    FusionState,
    IdentityFusion,
    LinearQuantileHead,
    MSGCAFusion,
    QuantileHeadProtocol,
    RevINSqrtHScaleHead,
    ScaleHeadProtocol,
    Stage1Output,
    TextBagAggregatorProtocol,
    TimeMMDFusion,
    TSBackboneProtocol,
    get_backbone_cls,
    get_embedding_provider_cls,
    get_fusion_cls,
    get_head_cls,
    get_scale_head_cls,
    get_text_aggregator_cls,
    list_backbones,
    list_embedding_providers,
    list_fusions,
    list_heads,
    list_scale_heads,
    list_text_aggregators,
    register_backbone,
    register_embedding_provider,
    register_fusion,
    register_head,
    register_scale_head,
    register_text_aggregator,
    validate_stage1_norm_scope,
)

pytestmark = pytest.mark.smoke


class _MockBackbone:
    d_token: int = 16
    d_repr: int = 32

    def encode_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor:
        del x_exo
        return torch.zeros((x_endo.size(0), 4, self.d_token), dtype=x_endo.dtype, device=x_endo.device)

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.zeros((tokens.size(0), self.d_repr), dtype=tokens.dtype, device=tokens.device)


class _MockEmbeddingProvider:
    provider_name: str = "mock_emb"
    raw_dim: int = 24

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.zeros((len(texts), self.raw_dim), dtype=np.float32)


class _MockTextAggregator:
    raw_dim: int = 24
    out_dim: int = 17

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del bag_mask, bag_ages
        return torch.zeros((bag_embs.size(0), self.out_dim), dtype=bag_embs.dtype)


class _MockFusion:
    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        del x_text
        return FusionState(h_repr=pool_fn(tokens), diagnostics={"gate": 0.0})


class _MockQuantileHead:
    horizon: int = 10
    n_quantiles: int = 15

    def forward(self, h_repr: torch.Tensor, *, regime_stats: torch.Tensor | None = None) -> torch.Tensor:
        del regime_stats
        return torch.zeros((h_repr.size(0), self.horizon, self.n_quantiles), dtype=h_repr.dtype)


class _MockScaleHead:
    horizon: int = 10

    def forward(
        self,
        *,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        revin_sigma: torch.Tensor,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        h_enc: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del x_exo, revin_sigma, gjr_cum_sigma, regime_stats, h_enc, news_scale_feats
        return torch.ones((x_endo.size(0), self.horizon), dtype=x_endo.dtype)


@pytest.mark.parametrize("valid_scope", ["none", "target_only"])
def test_validate_stage1_norm_scope_accepts_selective_scopes(valid_scope: str) -> None:
    assert VALID_STAGE1_NORM_SCOPES == ("none", "target_only")
    assert validate_stage1_norm_scope(valid_scope) == valid_scope


@pytest.mark.parametrize("forbidden_scope", ["all", "non_target_only", "exo_only", "full", ""])
def test_validate_stage1_norm_scope_rejects_exo_erasing_scopes(forbidden_scope: str) -> None:
    with pytest.raises(ValueError, match="Selective-RevIN"):
        validate_stage1_norm_scope(forbidden_scope)


def test_frozen_fusion_state_stage1_output_and_all_six_protocols() -> None:
    bb: TSBackboneProtocol = _MockBackbone()
    ep: EmbeddingProviderProtocol = _MockEmbeddingProvider()
    ag: TextBagAggregatorProtocol = _MockTextAggregator()
    fu: FusionProtocol = _MockFusion()
    qh: QuantileHeadProtocol = _MockQuantileHead()
    sh: ScaleHeadProtocol = _MockScaleHead()

    assert isinstance(bb, TSBackboneProtocol)
    assert isinstance(ep, EmbeddingProviderProtocol)
    assert isinstance(ag, TextBagAggregatorProtocol)
    assert isinstance(fu, FusionProtocol)
    assert isinstance(qh, QuantileHeadProtocol)
    assert isinstance(sh, ScaleHeadProtocol)

    assert isinstance(PatchTSTBackbone(seq_len=60, d_endo=1, d_exo=4, d_model=16, n_heads=4), TSBackboneProtocol)
    assert isinstance(FinBERTEmbeddingProvider(encode_fn=lambda xs: np.zeros((len(xs), 768), dtype=np.float32)), EmbeddingProviderProtocol)
    assert isinstance(GatedAttentionMILTextEncoder(raw_dim=384, d_bot=16, d_out=8, dropout=0.0), TextBagAggregatorProtocol)
    assert isinstance(IdentityFusion(), FusionProtocol)
    assert isinstance(TimeMMDFusion(seq_len=16, horizon=10), FusionProtocol)
    assert isinstance(MSGCAFusion(d_token=16, seq_len=16, horizon=10, n_heads=4), FusionProtocol)
    assert isinstance(DirectIQFQuantileHead(d_in=32), QuantileHeadProtocol)
    assert isinstance(LinearQuantileHead(d_in=32), QuantileHeadProtocol)
    assert isinstance(AsymHARScaleHead(horizon=10, d_enc=32), ScaleHeadProtocol)
    assert isinstance(RevINSqrtHScaleHead(horizon=10), ScaleHeadProtocol)

    x_endo = torch.randn(2, 16, 1)
    state = fu.forward(bb.encode_tokens(x_endo), bb.pool_tokens_to_repr)
    assert state.h_repr.shape == (2, 32)
    with pytest.raises(FrozenInstanceError):
        state.h_repr = torch.zeros(2, 32)  # type: ignore[misc]

    out = Stage1Output(
        q_hat=qh.forward(state.h_repr),
        sigma_h=sh.forward(x_endo=x_endo, revin_sigma=torch.ones(2)),
        valid_mask=torch.tensor([True, False]),
        diagnostics={"fusion": state.diagnostics},
    )
    assert out.q_hat.shape == (2, 10, 15)
    assert out.sigma_h.shape == (2, 10)
    assert out.valid_mask is not None and out.valid_mask.dtype == torch.bool
    assert out.diagnostics["fusion"] == {"gate": 0.0}


@pytest.mark.parametrize(
    "raw_dict,register_fn,lookup_fn,list_fn,expected_builtins",
    [
        (reg._BACKBONE_REGISTRY, register_backbone, get_backbone_cls, list_backbones, {"dlinear", "patchtst", "itransformer", "timemixer", "timexer"}),
        (reg._EMBEDDING_PROVIDER_REGISTRY, register_embedding_provider, get_embedding_provider_cls, list_embedding_providers, {"finbert", "hf_transformer", "precomputed"}),
        (reg._TEXT_AGGREGATOR_REGISTRY, register_text_aggregator, get_text_aggregator_cls, list_text_aggregators, {"naive_mean", "gated_mil", "set_transformer"}),
        (reg._FUSION_REGISTRY, register_fusion, get_fusion_cls, list_fusions, {"none", "timemmd", "msgca"}),
        (reg._HEAD_REGISTRY, register_head, get_head_cls, list_heads, {"direct_iqf", "linear"}),
        (reg._SCALE_HEAD_REGISTRY, register_scale_head, get_scale_head_cls, list_scale_heads, {"asym_har_v2", "revin_sqrt_h"}),
    ],
)
def test_all_six_registries_builtins_idempotency_collision_and_unknown_lookup(
    raw_dict: dict[str, Any],
    register_fn: Callable[[str], Callable[[type[Any]], type[Any]]],
    lookup_fn: Callable[[str], type[Any]],
    list_fn: Callable[[], list[str]],
    expected_builtins: set[str],
) -> None:
    assert expected_builtins.issubset(set(list_fn()))
    sample_builtin = min(expected_builtins)
    builtin_cls = lookup_fn(sample_builtin)
    assert register_fn(sample_builtin)(builtin_cls) is builtin_cls

    temp_key = "__r2_suite01_temp_key__"

    class _CandidateA:
        pass

    class _CandidateB:
        pass

    try:
        assert register_fn(temp_key)(_CandidateA) is _CandidateA
        assert register_fn(temp_key)(_CandidateA) is _CandidateA
        assert lookup_fn(temp_key) is _CandidateA
        assert temp_key in list_fn()

        with pytest.raises(ValueError, match="Duplicate"):
            register_fn(temp_key)(_CandidateB)
        with pytest.raises(ValueError, match="Unknown"):
            lookup_fn("__unknown_stage1_plugin_key__")
        with pytest.raises(ValueError, match="non-empty"):
            register_fn("   ")(_CandidateA)
    finally:
        raw_dict.pop(temp_key, None)
