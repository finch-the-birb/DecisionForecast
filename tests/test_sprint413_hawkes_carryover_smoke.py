"""Smoke and invariant tests for Sprint 4.13 Hawkes carryover Gated-MIL decay and midnight-UTC stratification."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.data.news_binding import (
    bind_news_to_sessions_with_timing,
    pack_daily_news_bags,
)
from src.models.text_mil import GatedAttentionMILTextEncoder, NaiveMeanTextEncoder

pytestmark = pytest.mark.smoke


def test_monday_midnight_utc_bag_gradients_centering_and_diagnostics() -> None:
    """Daily 00:00 UTC Monday bag (all active is_offhours == 1.0, mixing 20h and 68h items)."""
    torch.manual_seed(413)
    raw_dim = 32
    encoder = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim,
        d_bot=32,
        d_mil=16,
        d_out=16,
        dropout=0.3,
        use_temporal_decay=True,
    )
    encoder.eval()

    assert encoder.alpha_age_init == pytest.approx(-1.5)
    assert encoder.carryover_threshold_hours == pytest.approx(24.0)
    assert encoder.alpha_age is not None
    assert encoder.beta_carryover is not None
    assert encoder.beta_offhours is not None

    # 6-slot bag with 4 active slots (2 Friday 68h carryover + 2 Monday 20h fresh) and 2 padded 0.0 slots
    bag_embs = torch.randn(1, 2, 6, raw_dim)
    bag_mask = torch.tensor(
        [[[True, True, True, True, False, False], [False, False, False, False, False, False]]],
        dtype=torch.bool,
    )
    msg_count = torch.tensor([[4, 0]], dtype=torch.int64)
    bag_age = torch.tensor(
        [[[68.0, 68.0, 20.0, 20.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    bag_off = torch.tensor(
        [[[1.0, 1.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )

    out, weights = encoder(
        bag_embs,
        bag_mask,
        msg_count,
        bag_age_hours=bag_age,
        bag_is_offhours=bag_off,
        return_weights=True,
    )
    assert out.shape == (1, 2, 17)
    assert weights.shape == (1, 2, 6)
    assert torch.isfinite(out).all()
    assert torch.allclose(weights[0, 0, :4].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.equal(weights[0, 0, 4:], torch.zeros(2))
    assert torch.equal(out[0, 1], torch.zeros(17))

    target = torch.linspace(-1.0, 1.0, 17, dtype=torch.float32)
    loss = (out * target).pow(2).mean()
    encoder.zero_grad(set_to_none=True)
    loss.backward()

    assert encoder.alpha_age.grad is not None
    assert torch.isfinite(encoder.alpha_age.grad).all()
    alpha_grad_abs = float(encoder.alpha_age.grad.abs().item())
    assert alpha_grad_abs > 0.0

    assert encoder.beta_carryover.grad is not None
    assert torch.isfinite(encoder.beta_carryover.grad).all()
    assert float(encoder.beta_carryover.grad.abs().item()) > 0.0

    # All active slots share is_offhours == 1.0 (while inactive slots are masked 0.0) -> off_centered == 0.0
    assert encoder.beta_offhours.grad is not None
    assert torch.isfinite(encoder.beta_offhours.grad).all()
    assert float(encoder.beta_offhours.grad.abs().max().item()) == 0.0

    diag = encoder.get_text_diagnostics()
    expected_alpha = float(F.softplus(torch.tensor(-1.5, dtype=torch.float32)).item())
    assert set(diag.keys()) == {
        "text_hawkes_alpha",
        "text_hawkes_beta_carryover",
        "text_hawkes_beta_offhours",
        "text_carryover_share",
    }
    assert diag["text_hawkes_alpha"] == pytest.approx(expected_alpha, rel=1e-5)
    assert diag["text_hawkes_alpha"] == pytest.approx(0.201413, abs=1e-4)
    assert diag["text_hawkes_beta_carryover"] == pytest.approx(0.0)
    assert diag["text_hawkes_beta_offhours"] == pytest.approx(0.0)
    assert diag["text_carryover_share"] == pytest.approx(0.5)

    # Confirm default alpha_age_init = -1.5 yields >50x stronger step-0 attention-weight gradient
    # than legacy -6.0 (sigmoid(-1.5) / sigmoid(-6.0) ≈ 73.8x) and larger end-to-end loss gradient.
    encoder.zero_grad(set_to_none=True)
    _, w_curr = encoder(
        bag_embs,
        bag_mask,
        msg_count,
        bag_age_hours=bag_age,
        bag_is_offhours=bag_off,
        return_weights=True,
    )
    w_curr[0, 0, :2].sum().backward()
    curr_w_grad_abs = float(encoder.alpha_age.grad.abs().item())

    enc_legacy_init = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim,
        d_bot=32,
        d_mil=16,
        d_out=16,
        dropout=0.3,
        use_temporal_decay=True,
        alpha_age_init=-6.0,
    )
    enc_legacy_init.load_state_dict(
        {
            **encoder.state_dict(),
            "alpha_age": torch.tensor(-6.0, dtype=torch.float32),
        }
    )
    enc_legacy_init.eval()
    _, w_legacy = enc_legacy_init(
        bag_embs,
        bag_mask,
        msg_count,
        bag_age_hours=bag_age,
        bag_is_offhours=bag_off,
        return_weights=True,
    )
    w_legacy[0, 0, :2].sum().backward()
    assert enc_legacy_init.alpha_age is not None and enc_legacy_init.alpha_age.grad is not None
    legacy_w_grad_abs = float(enc_legacy_init.alpha_age.grad.abs().item())
    assert legacy_w_grad_abs > 0.0
    assert curr_w_grad_abs / legacy_w_grad_abs > 50.0

    enc_legacy_init.zero_grad(set_to_none=True)
    out_legacy2 = enc_legacy_init(
        bag_embs,
        bag_mask,
        msg_count,
        bag_age_hours=bag_age,
        bag_is_offhours=bag_off,
    )
    assert isinstance(out_legacy2, torch.Tensor)
    ((out_legacy2 * target).pow(2).mean()).backward()
    legacy_grad_abs = float(enc_legacy_init.alpha_age.grad.abs().item())
    assert alpha_grad_abs > legacy_grad_abs > 0.0


def test_mixed_intraday_and_offhours_bag_produces_nonzero_beta_offhours_grad() -> None:
    """Mixed intraday (is_offhours=0.0) + off-hours (is_offhours=1.0) bag contrasts via off_centered."""
    torch.manual_seed(19)
    raw_dim = 32
    encoder = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim,
        d_bot=32,
        d_mil=16,
        d_out=16,
        dropout=0.3,
        use_temporal_decay=True,
    )
    encoder.train()

    bag_embs = torch.randn(2, 1, 4, raw_dim)
    bag_mask = torch.tensor([[[True, True, True, False]], [[True, True, True, True]]])
    msg_count = torch.tensor([[3], [4]], dtype=torch.int64)
    bag_age = torch.tensor([[[68.0, 14.0, 2.0, 0.0]], [[44.0, 18.0, 5.0, 0.5]]])
    bag_off = torch.tensor([[[1.0, 1.0, 0.0, 0.0]], [[1.0, 1.0, 0.0, 0.0]]])

    out = encoder(
        bag_embs,
        bag_mask,
        msg_count,
        bag_age_hours=bag_age,
        bag_is_offhours=bag_off,
    )
    assert isinstance(out, torch.Tensor)
    target = torch.linspace(-0.7, 1.1, 17, dtype=torch.float32)
    loss = (out * target).pow(2).mean()
    encoder.zero_grad(set_to_none=True)
    loss.backward()

    assert encoder.alpha_age is not None and encoder.alpha_age.grad is not None
    assert encoder.beta_carryover is not None and encoder.beta_carryover.grad is not None
    assert encoder.beta_offhours is not None and encoder.beta_offhours.grad is not None
    assert float(encoder.alpha_age.grad.abs().item()) > 0.0
    assert float(encoder.beta_carryover.grad.abs().item()) > 0.0
    assert float(encoder.beta_offhours.grad.abs().item()) > 0.0

    # Active slots: 2 out of 7 have age > 24.0 (68.0 and 44.0)
    diag = encoder.get_text_diagnostics()
    assert diag["text_carryover_share"] == pytest.approx(2.0 / 7.0, rel=1e-5)


def test_pack_daily_news_bags_midnight_utc_monday_carryover_stratification() -> None:
    """Monday 00:00 UTC session with 12 Fri/Sat items (44h/68h) + 3 Mon items (20h), all is_offhours=1.0."""
    # Verify real EDT midnight-UTC timestamps produce {68h, 44h, 20h} and all is_offhours=1.0
    edt_sessions = pd.DatetimeIndex(["2021-03-19", "2021-03-22"])  # Fri -> Mon (EDT -04:00, Close=20:00 UTC)
    utc_midnight_stamps = (
        ["2021-03-20T00:00:00Z"] * 6  # Sat 00:00 UTC -> 68h before Mon 20:00 UTC close
        + ["2021-03-21T00:00:00Z"] * 6  # Sun 00:00 UTC -> 44h before Mon 20:00 UTC close
        + ["2021-03-22T00:00:00Z"] * 3  # Mon 00:00 UTC -> 20h before Mon 20:00 UTC close
    )
    bound_idx, ages, is_off = bind_news_to_sessions_with_timing(utc_midnight_stamps, edt_sessions)
    assert bound_idx.tolist() == [1] * 15
    assert is_off.tolist() == [1.0] * 15
    np.testing.assert_allclose(ages[:6], 68.0, atol=1e-4)
    np.testing.assert_allclose(ages[6:12], 44.0, atol=1e-4)
    np.testing.assert_allclose(ages[12:], 20.0, atol=1e-4)

    dim = 4
    embs = np.repeat(np.arange(15, dtype=np.float32)[:, None], dim, axis=1)

    # Legacy FIFO drops all 3 Monday 20h items (keeps indices 0..7)
    fifo_embs, fifo_mask, fifo_counts = pack_daily_news_bags(
        embs, bound_idx, n_sessions=2, max_articles_per_day=8
    )
    assert fifo_counts.tolist() == [0, 15]
    assert fifo_mask[1].all()
    assert fifo_embs[1, :, 0].astype(np.int64).tolist() == list(range(8))

    # Stratified recency with empty intra_pool splits fresh_pool (<=24h: 12,13,14) vs carryover_pool (>24h: 0..11)
    bag_embs, bag_mask, msg_count, bag_age, bag_off = pack_daily_news_bags(
        embs,
        bound_idx,
        n_sessions=2,
        max_articles_per_day=8,
        article_age_hours=ages,
        article_is_offhours=is_off,
        stratified_recency=True,
        carryover_threshold_hours=24.0,
        return_metadata=True,
    )
    assert msg_count.tolist() == [0, 15]
    assert not bag_mask[0].any()
    assert bag_mask[1].all()

    selected_ids = bag_embs[1, :, 0].astype(np.int64).tolist()
    # All 3 Monday 20h items (indices 12, 13, 14) must survive in the packed bag!
    assert {12, 13, 14}.issubset(set(selected_ids))
    assert selected_ids[-3:] == [12, 13, 14]
    # Remaining 5 slots are backfilled with the 5 most-recent 44h carryover items (indices 7..11)
    assert selected_ids == [7, 8, 9, 10, 11, 12, 13, 14]
    # Chronological order -> non-increasing age_hours across slots 0..7
    assert np.all(np.diff(bag_age[1]) <= 0.0)
    np.testing.assert_allclose(bag_age[1], [44.0, 44.0, 44.0, 44.0, 44.0, 20.0, 20.0, 20.0], atol=1e-4)
    assert bag_off[1].tolist() == [1.0] * 8


def test_backward_compatibility_without_metadata_or_temporal_decay() -> None:
    """Verify legacy 3-arg calls, use_temporal_decay=False, NaiveMean diagnostics, and arg validation."""
    torch.manual_seed(23)
    raw_dim = 32
    bag_embs = torch.randn(2, 3, 4, raw_dim)
    bag_mask = torch.ones((2, 3, 4), dtype=torch.bool)
    msg_count = torch.full((2, 3), 4, dtype=torch.int64)

    # 1) Legacy 3-arg call with use_temporal_decay=True keeps finite 0.0 grads on unused temporal params
    enc_decay = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim, d_bot=32, d_mil=16, d_out=16, dropout=0.3, use_temporal_decay=True
    )
    out_legacy = enc_decay(bag_embs, bag_mask, msg_count)
    assert isinstance(out_legacy, torch.Tensor)
    assert out_legacy.shape == (2, 3, 17)
    out_legacy.pow(2).mean().backward()
    assert enc_decay.alpha_age is not None and enc_decay.alpha_age.grad is not None
    assert enc_decay.beta_carryover is not None and enc_decay.beta_carryover.grad is not None
    assert enc_decay.beta_offhours is not None and enc_decay.beta_offhours.grad is not None
    assert float(enc_decay.alpha_age.grad.abs().item()) == 0.0
    assert float(enc_decay.beta_carryover.grad.abs().item()) == 0.0
    assert float(enc_decay.beta_offhours.grad.abs().item()) == 0.0
    assert enc_decay.get_text_diagnostics()["text_carryover_share"] == 0.0

    # 2) use_temporal_decay=False registers temporal parameters as None and returns empty diagnostics
    enc_plain = GatedAttentionMILTextEncoder(
        raw_dim=raw_dim, d_bot=32, d_mil=16, d_out=16, dropout=0.3, use_temporal_decay=False
    )
    enc_plain.eval()
    assert enc_plain.alpha_age is None
    assert enc_plain.beta_carryover is None
    assert enc_plain.beta_offhours is None
    assert enc_plain.get_text_diagnostics() == {}

    bag_age = torch.full((2, 3, 4), 48.0, dtype=torch.float32)
    bag_off = torch.ones((2, 3, 4), dtype=torch.float32)
    with torch.no_grad():
        out_plain_3arg = enc_plain(bag_embs, bag_mask, msg_count)
        out_plain_meta = enc_plain(
            bag_embs, bag_mask, msg_count, bag_age_hours=bag_age, bag_is_offhours=bag_off
        )
    assert isinstance(out_plain_3arg, torch.Tensor) and isinstance(out_plain_meta, torch.Tensor)
    assert torch.allclose(out_plain_3arg, out_plain_meta, atol=1e-6)
    assert enc_plain.get_text_diagnostics() == {}

    # 3) NaiveMeanTextEncoder exposes uniform empty diagnostics dict
    naive = NaiveMeanTextEncoder(raw_dim=raw_dim, d_bot=32, d_out=16, dropout=0.3)
    assert naive.get_text_diagnostics() == {}

    # 4) Input validation on alpha_age_init and carryover_threshold_hours
    with pytest.raises(ValueError, match="alpha_age_init"):
        GatedAttentionMILTextEncoder(alpha_age_init=math.nan)
    with pytest.raises(ValueError, match="carryover_threshold_hours"):
        GatedAttentionMILTextEncoder(carryover_threshold_hours=0.0)
    with pytest.raises(ValueError, match="carryover_threshold_hours"):
        pack_daily_news_bags(
            np.zeros((1, 4), dtype=np.float32),
            np.array([0], dtype=np.int64),
            n_sessions=1,
            max_articles_per_day=2,
            carryover_threshold_hours=-1.0,
        )
