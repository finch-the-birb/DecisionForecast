"""Sprint R1 smoke tests for Stage 1 contracts, registries, embedding providers, and 3D/4D text aggregators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from torch import nn

import src.stage1.registry as reg
from src.data.embedding_providers import (
    FinBERTEmbeddingProvider,
    HFTransformerEmbeddingProvider,
    PrecomputedEmbeddingProvider,
    build_embedding_cache_metadata,
)
from src.models.text_mil import (
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)
from src.stage1.contracts import (
     VALID_STAGE1_NORM_SCOPES,
    EmbeddingProviderProtocol,
    FusionProtocol,
    FusionState,
    QuantileHeadProtocol,
    ScaleHeadProtocol,
    Stage1Output,
    TextBagAggregatorProtocol,
    TSBackboneProtocol,
    validate_stage1_norm_scope,
)
from src.stage1.registry import (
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
)

pytestmark = pytest.mark.smoke


class _DummyBackbone:
    d_token: int = 16
    d_repr: int = 32

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = x_endo.shape[0]
        return torch.zeros((bsz, 4, self.d_token), dtype=x_endo.dtype, device=x_endo.device)

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.zeros((tokens.shape[0], self.d_repr), dtype=tokens.dtype, device=tokens.device)


class _DummyFusion:
    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        return FusionState(h_repr=pool_fn(tokens), diagnostics={"gate_mean": 0.5})


class _DummyQuantileHead:
    horizon: int = 10
    n_quantiles: int = 15

    def forward(
        self,
        h_repr: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.zeros((h_repr.shape[0], self.horizon, self.n_quantiles), dtype=h_repr.dtype)


class _DummyScaleHead:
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
        return torch.ones((x_endo.shape[0], self.horizon), dtype=x_endo.dtype)


class _DummyHFEncoder(nn.Module):
    """Offline deterministic token encoder mapping token IDs to [B, S, raw_dim] hidden states."""

    def __init__(self, raw_dim: int = 384) -> None:
        super().__init__()
        self.raw_dim = raw_dim
        self.embed = nn.Embedding(64, raw_dim)
        with torch.no_grad():
            weights = torch.arange(64 * raw_dim, dtype=torch.float32).reshape(64, raw_dim) / 100.0
            self.embed.weight.copy_(weights)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.embed(input_ids)


@pytest.mark.smoke
def test_selective_revin_norm_scope_and_protocol_contracts() -> None:
    assert VALID_STAGE1_NORM_SCOPES == ("none", "target_only")
    assert validate_stage1_norm_scope("none") == "none"
    assert validate_stage1_norm_scope("target_only") == "target_only"

    for forbidden_scope in ("all", "non_target_only", "exo_only", ""):
        with pytest.raises(ValueError, match="Selective-RevIN"):
            validate_stage1_norm_scope(forbidden_scope)

    bb: TSBackboneProtocol = _DummyBackbone()
    fus: FusionProtocol = _DummyFusion()
    qh: QuantileHeadProtocol = _DummyQuantileHead()
    sh: ScaleHeadProtocol = _DummyScaleHead()
    assert isinstance(bb, TSBackboneProtocol)
    assert isinstance(fus, FusionProtocol)
    assert isinstance(qh, QuantileHeadProtocol)
    assert isinstance(sh, ScaleHeadProtocol)

    x_endo = torch.randn(2, 16, 1)
    tokens = bb.encode_tokens(x_endo)
    state = fus.forward(tokens, bb.pool_tokens_to_repr)
    assert state.h_repr.shape == (2, 32)
    with pytest.raises(FrozenInstanceError):
        state.h_repr = torch.zeros(2, 32)  # type: ignore[misc]

    q_hat = qh.forward(state.h_repr)
    sigma_h = sh.forward(x_endo=x_endo, revin_sigma=torch.ones(2, 1))
    out = Stage1Output(
        q_hat=q_hat,
        sigma_h=sigma_h,
        valid_mask=torch.tensor([True, True]),
        diagnostics={"fusion": state.diagnostics},
    )
    assert out.q_hat.shape == (2, 10, 15)
    assert out.sigma_h.shape == (2, 10)
    assert out.valid_mask is not None and out.valid_mask.dtype == torch.bool


@pytest.mark.smoke
def test_registries_idempotency_collision_and_lookup() -> None:
    assert {"finbert", "hf_transformer", "precomputed"}.issubset(set(list_embedding_providers()))
    assert {"naive_mean", "gated_mil", "set_transformer"}.issubset(set(list_text_aggregators()))

    # Idempotent re-registration of built-ins must succeed
    assert register_embedding_provider("finbert")(FinBERTEmbeddingProvider) is FinBERTEmbeddingProvider
    assert register_text_aggregator("gated_mil")(GatedAttentionMILTextEncoder) is GatedAttentionMILTextEncoder

    registry_specs: list[tuple[dict[str, type], Callable[[str], Callable[[type], type]], Callable[[str], type], Callable[[], list[str]]]] = [
        (reg._BACKBONE_REGISTRY, register_backbone, get_backbone_cls, list_backbones),
        (reg._EMBEDDING_PROVIDER_REGISTRY, register_embedding_provider, get_embedding_provider_cls, list_embedding_providers),
        (reg._TEXT_AGGREGATOR_REGISTRY, register_text_aggregator, get_text_aggregator_cls, list_text_aggregators),
        (reg._FUSION_REGISTRY, register_fusion, get_fusion_cls, list_fusions),
        (reg._HEAD_REGISTRY, register_head, get_head_cls, list_heads),
        (reg._SCALE_HEAD_REGISTRY, register_scale_head, get_scale_head_cls, list_scale_heads),
    ]

    temp_key = "__r1_smoke_temp_entry__"
    for raw_dict, register_fn, lookup_fn, list_fn in registry_specs:
        class _ClsA:
            pass

        class _ClsB:
            pass

        try:
            assert register_fn(temp_key)(_ClsA) is _ClsA
            assert register_fn(temp_key)(_ClsA) is _ClsA
            assert lookup_fn(temp_key) is _ClsA
            assert temp_key in list_fn()

            with pytest.raises(ValueError, match="Duplicate"):
                register_fn(temp_key)(_ClsB)
            with pytest.raises(ValueError, match="Unknown"):
                lookup_fn("__nonexistent_stage1_key__")
            with pytest.raises(ValueError, match="non-empty"):
                register_fn("   ")(_ClsA)
        finally:
            raw_dict.pop(temp_key, None)


@pytest.mark.smoke
def test_finbert_and_hf_embedding_providers_offline() -> None:
    calls: list[list[str]] = []

    def _mock_finbert_encode(batch: Sequence[str]) -> np.ndarray:
        items = list(batch)
        calls.append(items)
        out = np.zeros((len(items), 768), dtype=np.float32)
        for idx, text in enumerate(items):
            out[idx] = float(len(text))
        return out

    finbert_cls = get_embedding_provider_cls("finbert")
    finbert: EmbeddingProviderProtocol = finbert_cls(encode_fn=_mock_finbert_encode, device="cpu")
    assert isinstance(finbert, EmbeddingProviderProtocol)
    assert build_embedding_cache_metadata(finbert) == {
        "embedding_provider": "finbert",
        "raw_dim": 768,
    }

    # Empty and whitespace-only calls must never invoke underlying encoder
    empty_res = finbert.encode_texts([])
    ws_res = finbert.encode_texts(["", "   ", "\t\n"])
    assert empty_res.shape == (0, 768)
    assert ws_res.shape == (3, 768) and np.all(ws_res == 0.0)
    assert len(calls) == 0

    mixed_res = finbert.encode_texts(["Apple beats", "   ", "Fed holds"])
    assert mixed_res.shape == (3, 768) and mixed_res.dtype == np.float32
    assert calls == [["Apple beats", "Fed holds"]]
    assert np.all(mixed_res[1] == 0.0)
    assert np.allclose(mixed_res[0], 11.0)
    assert np.allclose(mixed_res[2], 9.0)

    # Offline HFTransformerEmbeddingProvider: verify masked mean vs CLS pooling + L2 norm
    raw_dim = 384
    dummy_enc = _DummyHFEncoder(raw_dim=raw_dim)

    def _dummy_tok(batch: Sequence[str], **kwargs: object) -> dict[str, torch.Tensor]:
        # Row 0: 2 active tokens [1, 5] + 2 padded tokens [60, 61] with mask [1, 1, 0, 0]
        # Row 1: 4 active tokens [2, 3, 4, 6] with mask [1, 1, 1, 1]
        ids: list[list[int]] = []
        masks: list[list[int]] = []
        for text in batch:
            if "short" in text:
                ids.append([1, 5, 60, 61])
                masks.append([1, 1, 0, 0])
            else:
                ids.append([2, 3, 4, 6])
                masks.append([1, 1, 1, 1])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    hf_mean: EmbeddingProviderProtocol = HFTransformerEmbeddingProvider(
        model_name="offline/dummy-384",
        raw_dim=raw_dim,
        pooling_mode="mean",
        normalize_l2=False,
        device="cpu",
        tokenizer=_dummy_tok,
        encoder=dummy_enc,
    )
    hf_cls = HFTransformerEmbeddingProvider(
        model_name="offline/dummy-384",
        raw_dim=raw_dim,
        pooling_mode="cls",
        normalize_l2=False,
        device="cpu",
        tokenizer=_dummy_tok,
        encoder=dummy_enc,
    )
    hf_l2 = HFTransformerEmbeddingProvider(
        model_name="offline/dummy-384",
        raw_dim=raw_dim,
        pooling_mode="mean",
        normalize_l2=True,
        dtype="float16",
        device="cpu",
        tokenizer=_dummy_tok,
        encoder=dummy_enc,
    )
    assert isinstance(hf_mean, EmbeddingProviderProtocol)
    assert build_embedding_cache_metadata(hf_mean) == {
        "embedding_provider": "hf_transformer",
        "raw_dim": 384,
    }

    texts = ["short headline", "", "longer market headline"]
    vecs_mean = hf_mean.encode_texts(texts)
    vecs_cls = hf_cls.encode_texts(texts)
    vecs_l2 = hf_l2.encode_texts(texts)

    assert vecs_mean.shape == (3, raw_dim) and vecs_mean.dtype == np.float32
    assert vecs_cls.shape == (3, raw_dim) and vecs_cls.dtype == np.float32
    assert vecs_l2.shape == (3, raw_dim) and vecs_l2.dtype == np.float16
    assert np.all(vecs_mean[1] == 0.0) and np.all(vecs_cls[1] == 0.0) and np.all(vecs_l2[1] == 0.0)

    # Exact verification that masked mean ignores padded tokens [60, 61] while CLS picks token [1]
    w_table = dummy_enc.embed.weight.detach().numpy()
    expected_mean_0 = 0.5 * (w_table[1] + w_table[5])
    expected_cls_0 = w_table[1]
    np.testing.assert_allclose(vecs_mean[0], expected_mean_0, atol=1e-6)
    np.testing.assert_allclose(vecs_cls[0], expected_cls_0, atol=1e-6)
    assert not np.allclose(vecs_mean[0], vecs_cls[0])

    norms_l2 = np.linalg.norm(vecs_l2[[0, 2]].astype(np.float32), axis=-1)
    np.testing.assert_allclose(norms_l2, np.ones(2, dtype=np.float32), atol=1e-3)


@pytest.mark.smoke
def test_precomputed_embedding_provider_formats_and_strict_mode(tmp_path: Path) -> None:
    keys = ["h_alpha", "h_beta"]
    mat = np.arange(2 * 12, dtype=np.float32).reshape(2, 12) + 1.0

    # 1) In-memory mapping
    mem_prov: EmbeddingProviderProtocol = PrecomputedEmbeddingProvider(
        {"h_alpha": mat[0], "h_beta": mat[1]}
    )
    assert isinstance(mem_prov, EmbeddingProviderProtocol)
    assert mem_prov.raw_dim == 12
    assert build_embedding_cache_metadata(mem_prov) == {
        "embedding_provider": "precomputed",
        "raw_dim": 12,
    }
    mem_out = mem_prov.encode_texts(["h_beta", "missing_key", "", "h_alpha"])
    assert mem_out.shape == (4, 12)
    np.testing.assert_allclose(mem_out[0], mat[1])
    assert np.all(mem_out[1] == 0.0) and np.all(mem_out[2] == 0.0)
    np.testing.assert_allclose(mem_out[3], mat[0])

    # Strict mode raises KeyError on missing non-empty key
    strict_prov = PrecomputedEmbeddingProvider({"h_alpha": mat[0]}, strict=True)
    with pytest.raises(KeyError, match="missing_key"):
        strict_prov.encode_texts(["h_alpha", "missing_key"])

    # 2) .npz (keys + vectors)
    npz_path = tmp_path / "embs.npz"
    np.savez(npz_path, keys=np.array(keys, dtype=object), vectors=mat)
    npz_prov = PrecomputedEmbeddingProvider(npz_path)
    np.testing.assert_allclose(npz_prov.encode_texts(keys), mat)

    # 3) .npy (2D matrix + explicit keys)
    npy_path = tmp_path / "embs.npy"
    np.save(npy_path, mat)
    npy_prov = PrecomputedEmbeddingProvider(npy_path, keys=keys)
    np.testing.assert_allclose(npy_prov.encode_texts(keys), mat)

    # 4) .parquet (text + embedding list column)
    pq_path = tmp_path / "embs.parquet"
    df = pd.DataFrame({"text": keys, "embedding": [mat[0].tolist(), mat[1].tolist()]})
    df.to_parquet(pq_path, index=False)
    pq_prov = PrecomputedEmbeddingProvider(pq_path)
    np.testing.assert_allclose(pq_prov.encode_texts(keys), mat)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "agg_name,expected_cls",
    [
        ("naive_mean", NaiveMeanTextEncoder),
        ("gated_mil", GatedAttentionMILTextEncoder),
        ("set_transformer", SetTransformerTextEncoder),
    ],
)
def test_text_bag_aggregators_3d_custom_width_and_legacy_4d_parity(
    agg_name: str,
    expected_cls: type[
        NaiveMeanTextEncoder | GatedAttentionMILTextEncoder | SetTransformerTextEncoder
    ],
) -> None:
    torch.manual_seed(42)
    static_protocol_checks: list[TextBagAggregatorProtocol] = [
        NaiveMeanTextEncoder(raw_dim=384, d_bot=32, d_out=16, dropout=0.0),
        GatedAttentionMILTextEncoder(raw_dim=384, d_bot=32, d_out=16, dropout=0.0),
        SetTransformerTextEncoder(raw_dim=384, d_bot=32, d_out=16, dropout=0.0),
    ]
    assert all(isinstance(a, TextBagAggregatorProtocol) for a in static_protocol_checks)

    cls = get_text_aggregator_cls(agg_name)
    assert cls is expected_cls

    # 1) 3D [K, M, raw_dim=384] non-FinBERT width + TextBagAggregatorProtocol compliance
    k_bags, max_items, custom_dim = 4, 3, 384
    agg_module = expected_cls(
        raw_dim=custom_dim,
        d_bot=32,
        d_out=16,
        dropout=0.0,
    )
    agg_3d: TextBagAggregatorProtocol = agg_module
    assert isinstance(agg_3d, TextBagAggregatorProtocol)
    assert agg_3d.raw_dim == custom_dim
    assert agg_3d.out_dim == 17

    agg_module.train()
    bag_embs_3d = torch.randn(k_bags, max_items, custom_dim)
    bag_mask_2d = torch.tensor(
        [
            [False, False, False],  # empty bag -> exact zeros
            [True, True, False],
            [True, False, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    bag_ages_2d = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.5, 30.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.5, 12.0, 48.0],
        ],
        dtype=torch.float32,
    )

    out_2d = agg_3d.forward(bag_embs_3d, bag_mask_2d, bag_ages_2d)
    assert out_2d.shape == (k_bags, 17)
    assert torch.isfinite(out_2d).all()
    assert torch.equal(out_2d[0], torch.zeros(17))
    assert torch.allclose(out_2d[1, 16], torch.log1p(torch.tensor(2.0)))
    assert torch.allclose(out_2d[3, 16], torch.log1p(torch.tensor(3.0)))

    loss_3d = out_2d[:, :16].pow(2).mean()
    agg_module.zero_grad(set_to_none=True)
    loss_3d.backward()
    grads_3d = [
        p.grad.detach().norm().item()
        for p in agg_module.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grads_3d) > 0
    assert all(np.isfinite(g) for g in grads_3d)
    assert sum(grads_3d) > 0.0

    # 2) Legacy 4D [B=2, L=4, M=3, 768] forward + backward + exact 3D-vs-4D equivalence
    torch.manual_seed(7)
    batch_size, seq_len = 2, 4
    agg_4d = cls(raw_dim=768, d_bot=32, d_out=16, dropout=0.0)
    agg_4d.eval()

    bag_embs_4d = torch.randn(batch_size, seq_len, max_items, 768)
    bag_mask_3d = torch.zeros(batch_size, seq_len, max_items, dtype=torch.bool)
    bag_mask_3d[0, 0, :2] = True
    bag_mask_3d[0, 2, :3] = True
    bag_mask_3d[1, 1, :1] = True
    bag_mask_3d[1, 3, :2] = True
    msg_count_2d = bag_mask_3d.sum(dim=-1)
    bag_ages_3d = torch.rand(batch_size, seq_len, max_items) * 36.0

    out_4d, weights_4d = agg_4d(
        bag_embs_4d,
        bag_mask_3d,
        msg_count_2d,
        bag_age_hours=bag_ages_3d,
        return_weights=True,
    )
    assert out_4d.shape == (batch_size, seq_len, 17)
    assert weights_4d.shape == (batch_size, seq_len, max_items)
    assert torch.isfinite(out_4d).all() and torch.isfinite(weights_4d).all()

    flat_k = batch_size * seq_len
    out_3d_equiv = agg_4d(
        bag_embs_4d.reshape(flat_k, max_items, 768),
        bag_mask_3d.reshape(flat_k, max_items),
        bag_ages_3d.reshape(flat_k, max_items),
    )
    torch.testing.assert_close(out_3d_equiv, out_4d.reshape(flat_k, 17), atol=1e-6, rtol=1e-6)

    agg_4d.train()
    out_train = agg_4d(bag_embs_4d, bag_mask_3d, msg_count_2d, bag_age_hours=bag_ages_3d)
    loss_4d = out_train[..., :16].pow(2).mean()
    agg_4d.zero_grad(set_to_none=True)
    loss_4d.backward()
    grads_4d = [
        p.grad.detach().norm().item()
        for p in agg_4d.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grads_4d) > 0
    assert all(np.isfinite(g) for g in grads_4d)
    assert sum(grads_4d) > 0.0
