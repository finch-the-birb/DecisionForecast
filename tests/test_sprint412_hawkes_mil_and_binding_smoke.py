"""Smoke and invariant tests for Sprint 4.12 weekend-aware news binding, stratified bag packing, and Hawkes Gated-MIL decay."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.news_binding import (
    bind_news_to_sessions,
    bind_news_to_sessions_with_timing,
    pack_daily_news_bags,
)
from src.models.text_mil import GatedAttentionMILTextEncoder, NaiveMeanTextEncoder

pytestmark = pytest.mark.smoke


def test_bind_news_with_timing_weekend_intraday_and_dst() -> None:
    # Standard winter week: Fri 2021-01-22 (EST) -> Mon 2021-01-25 (EST)
    sessions = pd.DatetimeIndex(["2021-01-22", "2021-01-25"])
    timestamps = [
        "2021-01-21T16:00:00-05:00",  # out-of-bounds (<= Close(0) - 1d) -> -1
        "2021-01-22T16:30:00-05:00",  # Friday 16:30 ET -> Mon (71.5h, offhours=1.0)
        "2021-01-23T12:00:00-05:00",  # Saturday 12:00 ET -> Mon (52.0h, offhours=1.0)
        "2021-01-25T08:00:00-05:00",  # Monday 08:00 ET -> Mon (8.0h > 6.5h, offhours=1.0)
        "2021-01-25T09:30:00-05:00",  # Monday 09:30 ET exact open -> Mon (6.5h, offhours=0.0)
        "2021-01-25T10:30:00-05:00",  # Monday 10:30 ET -> Mon (5.5h, offhours=0.0)
        "2021-01-25T15:30:00-05:00",  # Monday 15:30 ET -> Mon (0.5h, offhours=0.0)
        "2021-01-25T16:00:00-05:00",  # Monday 16:00 ET exact close -> Mon (0.0h, offhours=0.0)
        "2021-01-25T16:05:00-05:00",  # after last close -> -1
    ]

    bound_legacy = bind_news_to_sessions(timestamps, sessions)
    bound_idx, age_hours, is_offhours = bind_news_to_sessions_with_timing(timestamps, sessions)

    assert bound_idx.dtype == np.int64
    assert age_hours.dtype == np.float32
    assert is_offhours.dtype == np.float32
    assert np.array_equal(bound_idx, bound_legacy)
    assert bound_idx.tolist() == [-1, 1, 1, 1, 1, 1, 1, 1, -1]

    expected_ages = np.array([0.0, 71.5, 52.0, 8.0, 6.5, 5.5, 0.5, 0.0, 0.0], dtype=np.float32)
    expected_off = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(age_hours, expected_ages, atol=1e-5)
    np.testing.assert_array_equal(is_offhours, expected_off)
    assert np.all(age_hours[1:4] > 6.5)

    # DST transitions:
    # Spring forward Sun 2021-03-14 (EST -05:00 -> EDT -04:00, 1 hour shorter weekend)
    # Fall back Sun 2021-11-07 (EDT -04:00 -> EST -05:00, 1 hour longer weekend)
    dst_sessions = pd.DatetimeIndex(["2021-03-12", "2021-03-15", "2021-11-05", "2021-11-08"])
    dst_utc_stamps = [
        "2021-03-12T21:30:00",  # Fri 16:30 EST -> Mon 16:00 EDT (20:00 UTC): 70.5h, offhours=1.0
        "2021-03-15T13:29:00",  # Mon 09:29 EDT -> 6h31m, offhours=1.0
        "2021-03-15T13:30:00",  # Mon 09:30 EDT -> 6.5h, offhours=0.0
        "2021-03-15T14:30:00",  # Mon 10:30 EDT -> 5.5h, offhours=0.0
        "2021-11-05T20:30:00",  # Fri 16:30 EDT -> Mon 16:00 EST (21:00 UTC): 72.5h, offhours=1.0
        "2021-11-08T14:29:00",  # Mon 09:29 EST -> 6h31m, offhours=1.0
        "2021-11-08T14:30:00",  # Mon 09:30 EST -> 6.5h, offhours=0.0
        "2021-11-08T20:30:00",  # Mon 15:30 EST -> 0.5h, offhours=0.0
    ]
    dst_bound, dst_age, dst_off = bind_news_to_sessions_with_timing(dst_utc_stamps, dst_sessions)
    assert dst_bound.tolist() == [1, 1, 1, 1, 3, 3, 3, 3]
    np.testing.assert_allclose(
        dst_age,
        np.array([70.5, 6.0 + 31.0 / 60.0, 6.5, 5.5, 72.5, 6.0 + 31.0 / 60.0, 6.5, 0.5], dtype=np.float32),
        atol=1e-4,
    )
    assert dst_off.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]


def test_stratified_recency_packing_protects_monday_intraday_against_weekend_flood() -> None:
    # 12 Friday/weekend/pre-market off-hours reprints + 3 Monday intraday breaking items, M_max=8
    n_off_total = 12
    n_intra_total = 3
    n_total = n_off_total + n_intra_total
    dim = 4

    # Give each article i a distinct marker embedding [i, i, i, i]
    embs = np.repeat(np.arange(n_total, dtype=np.float32)[:, None], dim, axis=1)
    bound_idx = np.ones((n_total,), dtype=np.int64)  # all bound to Monday session 1

    # Off-hours ages descending from 71.0h down to 16.0h (indices 0..11; most recent 5 are 7..11)
    off_ages = np.linspace(71.0, 16.0, n_off_total, dtype=np.float32)
    # Intraday ages: 5.5h, 2.5h, 0.5h (indices 12, 13, 14)
    intra_ages = np.array([5.5, 2.5, 0.5], dtype=np.float32)
    ages = np.concatenate([off_ages, intra_ages])
    is_off = np.concatenate(
        [np.ones((n_off_total,), dtype=np.float32), np.zeros((n_intra_total,), dtype=np.float32)]
    )

    # Legacy FIFO evicts all Monday intraday items (slots 0..7 get Friday indices 0..7)
    fifo_embs, fifo_mask, fifo_counts = pack_daily_news_bags(
        embs, bound_idx, n_sessions=2, max_articles_per_day=8
    )
    assert fifo_counts.tolist() == [0, 15]
    assert fifo_mask[1].all()
    assert fifo_embs[1, :, 0].tolist() == list(range(8))

    # Stratified recency keeps all 3 Monday intraday items (12, 13, 14) and backfills
    # remaining 5 slots with the 5 most recent off-hours items (7, 8, 9, 10, 11),
    # ordered chronologically (descending age_hours): [7, 8, 9, 10, 11, 12, 13, 14].
    bag_embs, bag_mask, msg_count, bag_age, bag_off = pack_daily_news_bags(
        embs,
        bound_idx,
        n_sessions=2,
        max_articles_per_day=8,
        article_age_hours=ages,
        article_is_offhours=is_off,
        stratified_recency=True,
        return_metadata=True,
    )
    assert msg_count.tolist() == [0, 15]
    assert not bag_mask[0].any()
    assert bag_mask[1].all()
    np.testing.assert_array_equal(bag_age[0], np.zeros((8,), dtype=np.float32))
    np.testing.assert_array_equal(bag_off[0], np.zeros((8,), dtype=np.float32))

    selected_ids = bag_embs[1, :, 0].astype(np.int64).tolist()
    assert selected_ids == [7, 8, 9, 10, 11, 12, 13, 14]
    # Chronological order -> non-increasing age_hours across slots 0..7
    assert np.all(np.diff(bag_age[1]) <= 0.0)
    assert bag_off[1].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]

    # Odd M_max=5 quota check when both pools exceed quota (q_intra=3, q_off=2)
    embs_odd = np.repeat(np.arange(10, dtype=np.float32)[:, None], dim, axis=1)
    bound_odd = np.zeros((10,), dtype=np.int64)
    ages_odd = np.array([50.0, 40.0, 30.0, 20.0, 10.0, 6.0, 5.0, 4.0, 2.0, 1.0], dtype=np.float32)
    off_odd = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    b_odd, m_odd, c_odd, a_odd, o_odd = pack_daily_news_bags(
        embs_odd,
        bound_odd,
        n_sessions=1,
        max_articles_per_day=5,
        article_age_hours=ages_odd,
        article_is_offhours=off_odd,
        stratified_recency=True,
        return_metadata=True,
    )
    assert c_odd.tolist() == [10]
    assert m_odd[0].all()
    assert b_odd[0, :, 0].astype(np.int64).tolist() == [3, 4, 7, 8, 9]
    assert o_odd[0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert np.all(np.diff(a_odd[0]) <= 0.0)

    # Missing metadata with stratified_recency=True on non-empty input raises ValueError
    with pytest.raises(ValueError, match="stratified_recency=True"):
        pack_daily_news_bags(embs_odd, bound_odd, n_sessions=1, max_articles_per_day=5, stratified_recency=True)


def test_indexed_text_bag_store_legacy_compat_and_temporal_autograd() -> None:
    torch.manual_seed(101)
    rng = np.random.default_rng(101)
    n_dates, n_tickers, max_items, raw_dim = 10, 2, 4, 32
    lookback = 4

    bag_embs = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, max_items, raw_dim)).astype(np.float32)
    bag_mask = np.zeros((n_dates, n_tickers, max_items), dtype=bool)
    msg_count = np.zeros((n_dates, n_tickers), dtype=np.int64)
    bag_age = np.zeros((n_dates, n_tickers, max_items), dtype=np.float32)
    bag_off = np.zeros((n_dates, n_tickers, max_items), dtype=np.float32)

    # Populate two active cells with intra-bag variation in age_hours and is_offhours
    bag_mask[3, 0, :3] = True
    msg_count[3, 0] = 3
    bag_age[3, 0, :3] = [68.0, 14.0, 1.0]
    bag_off[3, 0, :3] = [1.0, 1.0, 0.0]

    bag_mask[6, 1, :4] = True
    msg_count[6, 1] = 6
    bag_age[6, 1, :4] = [48.0, 9.0, 4.0, 0.5]
    bag_off[6, 1, :4] = [1.0, 1.0, 0.0, 0.0]

    # 1) Legacy 3-array constructor backward compatibility + custom 3-arg encoder fallback
    legacy_store = IndexedTextBagStore.from_dense_arrays(
        bag_embs, bag_mask, msg_count, storage_dtype="float32"
    )
    assert legacy_store.slot_age_hours.shape == (2, max_items)
    assert legacy_store.slot_is_offhours.shape == (2, max_items)
    assert torch.equal(legacy_store.slot_age_hours, torch.zeros_like(legacy_store.slot_age_hours))
    assert torch.equal(
        legacy_store.slot_is_offhours, torch.zeros_like(legacy_store.slot_is_offhours)
    )

    class _LegacyThreeArgEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(raw_dim, 4)

        def forward(
            self, embs: torch.Tensor, mask: torch.Tensor, count: torch.Tensor
        ) -> torch.Tensor:
            pooled = (embs * mask.unsqueeze(-1).to(embs.dtype)).sum(dim=2)
            return torch.cat([self.lin(pooled), count.unsqueeze(-1).to(embs.dtype)], dim=-1)

    legacy_enc = _LegacyThreeArgEncoder()
    date_idx = torch.tensor([5, 8], dtype=torch.int64)
    legacy_out = legacy_store.encode_windows(date_idx, lookback, legacy_enc, torch.device("cpu"))
    assert legacy_out.shape == (2, n_tickers, lookback, 5)

    # 2) Metadata-enabled store + GatedAttentionMILTextEncoder autograd into alpha_age & beta_offhours
    meta_store = IndexedTextBagStore.from_dense_arrays(
        bag_embs,
        bag_mask,
        msg_count,
        bag_age_hours=bag_age,
        bag_is_offhours=bag_off,
        storage_dtype="float32",
    )
    assert meta_store.nbytes > (
        meta_store.cell_to_slot.numel() * meta_store.cell_to_slot.element_size()
        + meta_store.slot_embs.numel() * meta_store.slot_embs.element_size()
    )

    mil_enc = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim, d_bot=32, d_mil=16, d_out=16, dropout=0.3, use_temporal_decay=True
    )
    mil_enc.train()
    assert mil_enc.accepts_temporal_metadata is True
    assert mil_enc.alpha_age is not None and mil_enc.beta_offhours is not None

    encoded = meta_store.encode_windows(date_idx, lookback, mil_enc, torch.device("cpu"))
    assert encoded.shape == (2, n_tickers, lookback, 17)
    assert torch.isfinite(encoded).all()

    target_weights = torch.linspace(-1.0, 1.0, 17, dtype=torch.float32)
    loss = (encoded * target_weights).pow(2).mean()
    mil_enc.zero_grad(set_to_none=True)
    loss.backward()

    assert mil_enc.alpha_age.grad is not None
    assert torch.isfinite(mil_enc.alpha_age.grad).all()
    assert float(mil_enc.alpha_age.grad.abs().item()) > 0.0

    assert mil_enc.beta_offhours.grad is not None
    assert torch.isfinite(mil_enc.beta_offhours.grad).all()
    assert float(mil_enc.beta_offhours.grad.abs().sum().item()) > 0.0

    bottleneck_linear = mil_enc.bottleneck[0]
    assert isinstance(bottleneck_linear, nn.Linear)
    assert bottleneck_linear.weight.grad is not None
    assert torch.isfinite(bottleneck_linear.weight.grad).all()
    assert float(bottleneck_linear.weight.grad.norm().item()) > 0.0

    # NaiveMeanTextEncoder accepts temporal metadata and ignores it in uniform mean
    naive_enc = NaiveMeanTextEncoder(raw_dim=raw_dim, d_bot=32, d_out=16, dropout=0.0)
    naive_enc.eval()
    with torch.no_grad():
        out_legacy_naive = legacy_store.encode_windows(
            date_idx, lookback, naive_enc, torch.device("cpu")
        )
        out_meta_naive = meta_store.encode_windows(
            date_idx, lookback, naive_enc, torch.device("cpu")
        )
    assert torch.allclose(out_legacy_naive, out_meta_naive, atol=1e-6)


def test_hawkes_alpha_age_shifts_attention_from_stale_friday_to_fresh_monday_news() -> None:
    torch.manual_seed(7)
    raw_dim = 32
    encoder = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim,
        d_bot=32,
        d_mil=16,
        d_out=16,
        dropout=0.3,
        use_temporal_decay=True,
        alpha_age_init=-6.0,
    )
    encoder.eval()
    assert encoder.alpha_age is not None and encoder.beta_offhours is not None

    # Identical embeddings for stale Friday item (slot 0, age=68h) and fresh Monday item (slot 1, age=1h)
    base_vec = torch.randn(1, 1, 1, raw_dim)
    bag_embs = base_vec.expand(1, 1, 2, raw_dim).clone()
    bag_mask = torch.ones((1, 1, 2), dtype=torch.bool)
    msg_count = torch.tensor([[2]], dtype=torch.int64)
    bag_age = torch.tensor([[[68.0, 1.0]]], dtype=torch.float32)
    bag_off = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32)

    # Step-0 initialization (alpha_age = -6.0, beta_offhours = 0.0) stays within <1e-2 of standard MIL
    enc_no_decay = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim, d_bot=32, d_mil=16, d_out=16, dropout=0.3, use_temporal_decay=False
    )
    enc_no_decay.load_state_dict(
        {
            k: v
            for k, v in encoder.state_dict().items()
            if k not in ("alpha_age", "beta_carryover", "beta_offhours")
        }
    )
    enc_no_decay.eval()

    with torch.no_grad():
        out_init, w_init = encoder(
            bag_embs,
            bag_mask,
            msg_count,
            bag_age_hours=bag_age,
            bag_is_offhours=bag_off,
            return_weights=True,
        )
        out_base, w_base = enc_no_decay(bag_embs, bag_mask, msg_count, return_weights=True)
    assert out_init.shape == (1, 1, 17)
    assert out_base.shape == (1, 1, 17)
    assert float((w_init - w_base).abs().max().item()) < 1e-2

    # Increasing alpha_age strictly shifts attention away from stale Friday (age=68h) toward fresh Monday (age=1h)
    friday_weights: list[float] = []
    monday_weights: list[float] = []
    for alpha_val in (-6.0, 0.0, 2.0):
        with torch.no_grad():
            encoder.alpha_age.fill_(alpha_val)
            _, weights = encoder(
                bag_embs,
                bag_mask,
                msg_count,
                bag_age_hours=bag_age,
                bag_is_offhours=bag_off,
                return_weights=True,
            )
        friday_weights.append(float(weights[0, 0, 0].item()))
        monday_weights.append(float(weights[0, 0, 1].item()))

    assert friday_weights[0] > friday_weights[1] > friday_weights[2]
    assert monday_weights[0] < monday_weights[1] < monday_weights[2]
    assert monday_weights[2] > 0.99
