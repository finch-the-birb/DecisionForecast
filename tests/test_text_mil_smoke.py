"""Synthetic smoke tests for NYSE 16:00 ET binding, fold caches, and Gated MIL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.embeddings import TextEmbeddingCache
from src.data.news_binding import (
    bind_news_to_sessions,
    fold_text_cache_path,
    pack_daily_news_bags,
)
from src.data.text_series import load_or_build_daily_series
from src.models.text_mil import FinBERTLayerMixer, GatedAttentionMILTextEncoder


@pytest.mark.smoke
def test_bind_news_to_sessions_nyse_close_weekend_and_holiday() -> None:
    # Fri 2021-01-15, (Mon 2021-01-18 MLK Day holiday skipped), Tue 2021-01-19, Wed 2021-01-20
    sessions = pd.DatetimeIndex(["2021-01-15", "2021-01-19", "2021-01-20"])
    timestamps = [
        "2021-01-14T16:00:00-05:00",  # <= Close(0) - 1 day -> -1
        "2021-01-14T16:00:01-05:00",  # inside (Close(0)-1d, Close(0)] -> 0 (Fri)
        "2021-01-15T16:00:00-05:00",  # exact Friday close -> 0 (Fri)
        "2021-01-15T16:00:01-05:00",  # post-close Friday -> 1 (Tue after MLK holiday)
        "2021-01-16T12:00:00-05:00",  # Saturday -> 1 (Tue)
        "2021-01-18T11:00:00-05:00",  # MLK Day holiday -> 1 (Tue)
        "2021-01-19T16:00:00-05:00",  # exact Tue close -> 1 (Tue)
        "2021-01-20T16:01:00-05:00",  # after last close -> -1
    ]
    bound = bind_news_to_sessions(timestamps, sessions)
    assert bound.dtype == np.int64
    assert bound.tolist() == [-1, 0, 0, 1, 1, 1, 1, -1]


@pytest.mark.smoke
def test_bind_news_to_sessions_est_edt_dst_transitions() -> None:
    # Spring forward: Sun 2021-03-14 (EST -05:00 -> EDT -04:00)
    # Fall back: Sun 2021-11-07 (EDT -04:00 -> EST -05:00)
    sessions = pd.DatetimeIndex(
        [
            "2021-03-12",  # Fri (EST)
            "2021-03-15",  # Mon (EDT)
            "2021-03-16",  # Tue (EDT)
            "2021-11-05",  # Fri (EDT)
            "2021-11-08",  # Mon (EST)
            "2021-11-09",  # Tue (EST)
        ]
    )
    # Naive UTC timestamps matching fnspid schema
    utc_stamps = [
        "2021-03-12T21:00:00",  # 16:00 EST -> Fri 03-12 (idx 0)
        "2021-03-12T21:01:00",  # 16:01 EST -> Mon 03-15 (idx 1)
        "2021-03-15T19:45:00",  # 15:45 EDT -> Mon 03-15 (idx 1)
        "2021-03-15T20:30:00",  # 16:30 EDT (>16:00 ET, would fail fixed -05:00) -> Tue 03-16 (idx 2)
        "2021-11-05T20:00:00",  # 16:00 EDT -> Fri 11-05 (idx 3)
        "2021-11-05T20:01:00",  # 16:01 EDT -> Mon 11-08 (idx 4)
        "2021-11-08T20:30:00",  # 15:30 EST -> Mon 11-08 (idx 4)
        "2021-11-08T21:01:00",  # 16:01 EST -> Tue 11-09 (idx 5)
    ]
    bound = bind_news_to_sessions(utc_stamps, sessions)
    assert bound.tolist() == [0, 1, 1, 2, 3, 4, 4, 5]


@pytest.mark.smoke
def test_fold_cache_isolation_and_bag_packing(tmp_path: Path) -> None:
    p1 = fold_text_cache_path(tmp_path, "AAPL", fold_id=1)
    p2 = fold_text_cache_path(tmp_path, "AAPL", fold_id=2)
    assert p1 == tmp_path / "finbert_hidden" / "AAPL_fold1.npz"
    assert p2 == tmp_path / "finbert_hidden" / "AAPL_fold2.npz"
    assert p1 != p2
    with pytest.raises(ValueError):
        fold_text_cache_path(tmp_path, "AAPL", fold_id=0)

    embs = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    bound = np.array([0, 0, 0, 2, -1], dtype=np.int64)
    bags, mask, counts = pack_daily_news_bags(embs, bound, n_sessions=3, max_articles_per_day=2)
    assert bags.shape == (3, 2, 4) and bags.dtype == np.float32
    assert mask.shape == (3, 2) and mask.dtype == bool
    assert counts.tolist() == [3, 0, 1]
    assert mask[0].tolist() == [True, True]
    assert mask[1].tolist() == [False, False]
    assert mask[2].tolist() == [True, False]
    np.testing.assert_allclose(bags[0, 0], embs[0])
    np.testing.assert_allclose(bags[0, 1], embs[1])
    np.testing.assert_allclose(bags[2, 0], embs[3])

    # Verify load_or_build_daily_series isolates caches by fold_id without touching HF
    dates = pd.date_range("2021-01-04", periods=3, freq="B")
    news = pd.DataFrame(columns=["Date", "Article_title", "Url"])
    cache = TextEmbeddingCache(tmp_path, "synthetic-enc", dim=4, device="cpu")
    mu1 = np.zeros(4, dtype=np.float32)
    mu2 = np.ones(4, dtype=np.float32)
    e1, has1 = load_or_build_daily_series(
        "AAPL", dates, news, cache, mu1, tmp_path, "synthetic-enc", "Article_title", "skip", 0.03, "zero", fold_id=1
    )
    e2, has2 = load_or_build_daily_series(
        "AAPL", dates, news, cache, mu2, tmp_path, "synthetic-enc", "Article_title", "skip", 0.03, "zero", fold_id=2
    )
    assert e1.shape == (3, 4) and e2.shape == (3, 4)
    assert not has1.any() and not has2.any()
    assert (tmp_path / "synthetic-enc" / "AAPL_zero_lam0.03_fold1.npz").exists()
    assert (tmp_path / "synthetic-enc" / "AAPL_zero_lam0.03_fold2.npz").exists()


@pytest.mark.smoke
def test_gated_mil_empty_days_zero_and_no_nan_grads() -> None:
    torch.manual_seed(0)
    encoder = GatedAttentionMILTextEncoder(
        raw_dim=768, d_bot=64, d_mil=32, d_out=16, dropout=0.4, layer_mode="layer11"
    )
    encoder.eval()

    # Batch of 2, L=3, M=4; all days empty (both mask=False and msg_count=0)
    bag_embs = torch.randn(2, 3, 4, 768)
    bag_mask = torch.zeros(2, 3, 4, dtype=torch.bool)
    msg_count = torch.zeros(2, 3, dtype=torch.int64)
    # Also test partial mismatch: mask non-empty but msg_count==0 on [0, 1]
    bag_mask[0, 1, 0] = True

    out, weights = encoder(bag_embs, bag_mask, msg_count, return_weights=True)
    assert out.shape == (2, 3, 17)
    assert weights.shape == (2, 3, 4)
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.equal(weights, torch.zeros_like(weights))

    loss = out.sum()
    encoder.zero_grad(set_to_none=True)
    loss.backward()
    for p in encoder.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.smoke
@pytest.mark.parametrize("layer_mode", ["layer11", "scalar_mix"])
def test_gated_mil_one_batch_smoke(layer_mode: str) -> None:
    torch.manual_seed(42)
    batch_size, seq_len, max_items = 2, 6, 4
    encoder = GatedAttentionMILTextEncoder(
        raw_dim=768,
        d_bot=64,
        d_mil=32,
        d_out=16,
        dropout=0.4,
        layer_mode=layer_mode,  # type: ignore[arg-type]
    )
    encoder.train()

    if layer_mode == "layer11":
        bag_embs = torch.randn(batch_size, seq_len, max_items, 768)
    else:
        bag_embs = torch.randn(batch_size, seq_len, max_items, 4, 768)

    bag_mask = torch.zeros(batch_size, seq_len, max_items, dtype=torch.bool)
    msg_count = torch.zeros(batch_size, seq_len, dtype=torch.int64)
    # Populate mixed active days and leave remaining days empty
    bag_mask[0, 0, :3] = True
    msg_count[0, 0] = 3
    bag_mask[0, 3, :1] = True
    msg_count[0, 3] = 5  # truncated bag (M=4) with higher total msg_count
    bag_mask[1, 2, :2] = True
    msg_count[1, 2] = 2

    out, weights = encoder(bag_embs, bag_mask, msg_count, return_weights=True)
    assert out.shape == (batch_size, seq_len, 17)
    assert torch.isfinite(out).all()

    # Empty day must have exact zeros in both s_{t,k} and ln(1 + M)
    assert torch.equal(out[0, 1], torch.zeros(17))
    assert torch.equal(out[1, 0], torch.zeros(17))
    # Non-empty day must have ln(1 + msg_count) in channel 16
    assert torch.allclose(out[0, 3, 16], torch.log1p(torch.tensor(5.0)))
    assert torch.allclose(weights[0, 0].sum(), torch.tensor(1.0))

    loss = out[..., :16].pow(2).mean()
    assert torch.isfinite(loss)
    encoder.zero_grad(set_to_none=True)
    loss.backward()

    grad_norms = [
        p.grad.detach().norm().item()
        for p in encoder.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert sum(grad_norms) > 0.0

    # Quick standalone mixer shape check
    mixer = FinBERTLayerMixer(layer_mode=layer_mode)  # type: ignore[arg-type]
    sample = torch.randn(2, 768) if layer_mode == "layer11" else torch.randn(2, 4, 768)
    assert mixer(sample).shape == (2, 768)
