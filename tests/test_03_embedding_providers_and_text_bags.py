"""Contract suite 03: Offline embedding providers, IndexedTextBagStore, and 3D/4D text aggregators."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from torch import nn

from src.data.embedding_providers import (
    FinBERTEmbeddingProvider,
    HFTransformerEmbeddingProvider,
    PrecomputedEmbeddingProvider,
    build_embedding_cache_metadata,
)
from src.data.indexed_text_bags import IndexedTextBagStore
from src.models.text_mil import (
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)
from src.stage1.contracts import EmbeddingProviderProtocol, TextBagAggregatorProtocol
from src.stage1.registry import get_embedding_provider_cls, get_text_aggregator_cls

pytestmark = pytest.mark.smoke


class _OfflineHFEncoder(nn.Module):
    def __init__(self, raw_dim: int = 384) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, raw_dim)
        with torch.no_grad():
            self.embed.weight.copy_(torch.arange(64 * raw_dim, dtype=torch.float32).reshape(64, raw_dim) / 100.0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        del attention_mask
        return self.embed(input_ids % 64)


def test_finbert_and_hf_transformer_embedding_providers_offline() -> None:
    calls: list[list[str]] = []

    def _mock_finbert(batch: Sequence[str]) -> np.ndarray:
        items = list(batch)
        calls.append(items)
        return np.stack([np.full(768, float(len(t)), dtype=np.float32) for t in items], axis=0)

    finbert: EmbeddingProviderProtocol = get_embedding_provider_cls("finbert")(encode_fn=_mock_finbert, device="cpu")
    assert isinstance(finbert, FinBERTEmbeddingProvider)
    assert build_embedding_cache_metadata(finbert) == {"embedding_provider": "finbert", "raw_dim": 768}
    assert finbert.encode_texts([]).shape == (0, 768)
    assert np.all(finbert.encode_texts(["", "   "]) == 0.0)
    assert len(calls) == 0

    mixed = finbert.encode_texts(["Earnings beat", "  ", "Guidance up"])
    assert mixed.shape == (3, 768) and calls == [["Earnings beat", "Guidance up"]]
    assert np.all(mixed[1] == 0.0) and np.allclose(mixed[0], 13.0)

    enc = _OfflineHFEncoder(raw_dim=384)

    def _tok(batch: Sequence[str], **_kw: object) -> dict[str, torch.Tensor]:
        ids = [[1, 5, 60, 61] if "short" in t else [2, 3, 4, 6] for t in batch]
        masks = [[1, 1, 0, 0] if "short" in t else [1, 1, 1, 1] for t in batch]
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}

    hf_mean = HFTransformerEmbeddingProvider("offline/384", raw_dim=384, pooling_mode="mean", normalize_l2=False, device="cpu", tokenizer=_tok, encoder=enc)
    hf_cls = HFTransformerEmbeddingProvider("offline/384", raw_dim=384, pooling_mode="cls", normalize_l2=False, device="cpu", tokenizer=_tok, encoder=enc)
    hf_l2 = HFTransformerEmbeddingProvider("offline/384", raw_dim=384, pooling_mode="mean", normalize_l2=True, dtype="float16", device="cpu", tokenizer=_tok, encoder=enc)
    assert build_embedding_cache_metadata(hf_mean) == {"embedding_provider": "hf_transformer", "raw_dim": 384}

    v_mean = hf_mean.encode_texts(["short text", "", "longer text"])
    v_cls = hf_cls.encode_texts(["short text", "", "longer text"])
    v_l2 = hf_l2.encode_texts(["short text", "", "longer text"])
    assert v_mean.shape == (3, 384) and v_l2.dtype == np.float16
    assert np.all(v_mean[1] == 0.0) and np.all(v_cls[1] == 0.0)

    w_tbl = enc.embed.weight.detach().numpy()
    np.testing.assert_allclose(v_mean[0], 0.5 * (w_tbl[1] + w_tbl[5]), atol=1e-6)
    np.testing.assert_allclose(v_cls[0], w_tbl[1], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(v_l2[[0, 2]].astype(np.float32), axis=-1), [1.0, 1.0], atol=1e-3)


def test_precomputed_provider_formats_and_indexed_text_bag_store(tmp_path: Path) -> None:
    keys = ["k_a", "k_b"]
    mat = np.arange(24, dtype=np.float32).reshape(2, 12) + 1.0

    dict_prov = PrecomputedEmbeddingProvider({"k_a": mat[0], "k_b": mat[1]})
    out = dict_prov.encode_texts(["k_b", "missing", "", "k_a"])
    np.testing.assert_allclose(out[0], mat[1])
    assert np.all(out[1:3] == 0.0)

    with pytest.raises(KeyError, match="missing"):
        PrecomputedEmbeddingProvider({"k_a": mat[0]}, strict=True).encode_texts(["k_a", "missing"])

    npz_p, npy_p, pq_p = tmp_path / "e.npz", tmp_path / "e.npy", tmp_path / "e.parquet"
    np.savez(npz_p, keys=np.array(keys, dtype=object), vectors=mat)
    np.save(npy_p, mat)
    pd.DataFrame({"text": keys, "embedding": [mat[0].tolist(), mat[1].tolist()]}).to_parquet(pq_p, index=False)
    for prov in (PrecomputedEmbeddingProvider(npz_p), PrecomputedEmbeddingProvider(npy_p, keys=keys), PrecomputedEmbeddingProvider(pq_p)):
        np.testing.assert_allclose(prov.encode_texts(keys), mat)

    rng = np.random.default_rng(7)
    embs = rng.standard_normal((10, 3, 2, 384)).astype(np.float32)
    mask = np.zeros((10, 3, 2), dtype=bool)
    mask[4, 0, :2] = True
    mask[7, 2, :1] = True
    msg_cnt = mask.sum(axis=-1).astype(np.int64)
    ages = (rng.uniform(1.0, 36.0, size=(10, 3, 2)) * mask).astype(np.float32)
    offh = ((rng.uniform(size=(10, 3, 2)) > 0.5) * mask).astype(np.float32)

    store = IndexedTextBagStore.from_dense_arrays(embs, mask, msg_cnt, bag_age_hours=ages, bag_is_offhours=offh, storage_dtype="float32")
    assert store.n_slots == 2 and store.nbytes > 0
    agg = SetTransformerTextEncoder(raw_dim=384, d_bot=16, d_out=8, n_heads=4, dropout=0.0).eval()
    with torch.no_grad():
        win_enc = store.encode_windows(torch.tensor([6, 9]), lookback=4, text_encoder=agg, device=torch.device("cpu"))
        assert win_enc.shape == (2, 3, 4, 9)  # [B=2, N=3, L=4, out_dim=9]
        dense_b1 = agg(
            torch.from_numpy(embs[5:9].transpose(1, 0, 2, 3)),
            torch.from_numpy(mask[5:9].transpose(1, 0, 2)),
            torch.from_numpy(msg_cnt[5:9].T),
            bag_age_hours=torch.from_numpy(ages[5:9].transpose(1, 0, 2)),
            bag_is_offhours=torch.from_numpy(offh[5:9].transpose(1, 0, 2)),
        )
    torch.testing.assert_close(win_enc[1], dense_b1, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "agg_name,expected_cls",
    [
        ("naive_mean", NaiveMeanTextEncoder),
        ("gated_mil", GatedAttentionMILTextEncoder),
        ("set_transformer", SetTransformerTextEncoder),
    ],
)
def test_text_bag_aggregators_3d_4d_hawkes_and_cosine_dedup(
    agg_name: str,
    expected_cls: type[NaiveMeanTextEncoder | GatedAttentionMILTextEncoder | SetTransformerTextEncoder],
) -> None:
    torch.manual_seed(42)
    cls = get_text_aggregator_cls(agg_name)
    assert cls is expected_cls

    agg_3d = expected_cls(raw_dim=384, d_bot=16, d_out=8, dropout=0.0)
    agg_proto: TextBagAggregatorProtocol = agg_3d
    assert isinstance(agg_proto, TextBagAggregatorProtocol) and agg_proto.out_dim == 9
    agg_3d.train()
    embs_3d = torch.randn(4, 3, 384)
    mask_2d = torch.tensor([[False, False, False], [True, True, False], [True, False, False], [True, True, True]])
    ages_2d = torch.tensor([[0.0, 0.0, 0.0], [1.0, 30.0, 0.0], [3.0, 0.0, 0.0], [0.5, 8.0, 48.0]])

    out_2d = agg_proto.forward(embs_3d, mask_2d, ages_2d)
    assert out_2d.shape == (4, 9) and torch.isfinite(out_2d).all()
    assert torch.equal(out_2d[0], torch.zeros(9))
    assert torch.allclose(out_2d[1, 8], torch.log1p(torch.tensor(2.0)))
    out_2d[:, :8].pow(2).mean().backward()
    grads = [p.grad.detach().norm().item() for p in agg_3d.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and sum(grads) > 0.0

    agg_4d = expected_cls(raw_dim=768, d_bot=16, d_out=8, dropout=0.0).eval()
    embs_4d = torch.randn(2, 4, 3, 768)
    mask_3d = torch.zeros(2, 4, 3, dtype=torch.bool)
    mask_3d[0, 1, :3] = True
    mask_3d[1, 2, :2] = True
    ages_3d = torch.tensor([1.0, 32.0, 48.0]).view(1, 1, 3).expand(2, 4, 3).clone()
    out_4d, weights_4d = agg_4d(embs_4d, mask_3d, mask_3d.sum(-1), bag_age_hours=ages_3d, return_weights=True)
    assert out_4d.shape == (2, 4, 9) and weights_4d.shape == (2, 4, 3)
    out_flat = agg_4d.forward(embs_4d.reshape(8, 3, 768), mask_3d.reshape(8, 3), ages_3d.reshape(8, 3))
    torch.testing.assert_close(out_flat, out_4d.reshape(8, 9), atol=1e-6, rtol=1e-6)

    if agg_name == "set_transformer":
        st = SetTransformerTextEncoder(
            raw_dim=64, d_bot=16, d_out=8, n_heads=4, n_seeds=2, dropout=0.0,
            dedup_intra_bag_cos_threshold=0.90, dedup_duplicate_weight=0.1, use_temporal_decay=True,
        ).eval()
        dup_embs = torch.randn(1, 1, 2, 64)
        dup_embs[0, 0, 1] = 0.995 * dup_embs[0, 0, 0] + 0.005 * dup_embs[0, 0, 1]
        dup_mask = torch.ones(1, 1, 2, dtype=torch.bool)
        _, w_dup = st(dup_embs, dup_mask, torch.tensor([[2]]), bag_age_hours=torch.tensor([[[1.0, 36.0]]]), return_weights=True)
        diag = st.get_text_diagnostics()
        assert diag["text_syndication_dup_rate"] > 0.0 and diag["text_carryover_share"] == 0.5
        assert float(w_dup[0, 0, 0].item()) > float(w_dup[0, 0, 1].item())
