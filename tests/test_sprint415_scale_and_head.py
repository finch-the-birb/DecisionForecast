"""Smoke & unit tests for Sprint 4.15 causal scale dynamics, exo indices, and DirectIQFHead."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.stats  # type: ignore[import-untyped]
import torch

from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import compute_causal_prefix_vol_panel
from src.features.orthogonal_basis import (
    EXO_COLUMNS,
    EXO_IDX_DOWNSIDE_SEMIVAR_20D,
    EXO_IDX_GK_20D,
    EXO_IDX_NEG_RET_EWMA_VOL,
    EXO_IDX_PARKINSON_20D,
    EXO_IDX_SPY_RV_20D,
    EXO_IDX_VIX_LOG_DELTA,
    EXO_IDX_VIX_LOG_LEVEL,
    EXO_IDX_VIX_SMA20_RATIO,
    EXO_VOL_MACRO_INDICES,
)
from src.models.direct_quantile_heads import (
    ASYM_HAR_V2_SCALE_DIM,
    NEWS_SCALE_FEAT_DIM,
    DirectIQFHead,
    NeuralHorizonScaleHead,
)
from src.models.quantile_losses import STAGE1_QUANTILES, ScaleNormalizedCRPSWinklerLoss

pytestmark = pytest.mark.smoke


def test_exo_canonical_indices_and_vix_default() -> None:
    """Verify canonical 19-channel EXO_COLUMNS indices and NeuralHorizonScaleHead default."""
    assert len(EXO_COLUMNS) == 19
    assert EXO_COLUMNS[EXO_IDX_PARKINSON_20D] == "parkinson_20d"
    assert EXO_COLUMNS[EXO_IDX_GK_20D] == "gk_20d"
    assert EXO_COLUMNS[EXO_IDX_DOWNSIDE_SEMIVAR_20D] == "downside_semivar_20d"
    assert EXO_COLUMNS[EXO_IDX_NEG_RET_EWMA_VOL] == "neg_ret_ewma_vol"
    assert EXO_COLUMNS[EXO_IDX_SPY_RV_20D] == "spy_rv_20d"
    assert EXO_COLUMNS[EXO_IDX_VIX_LOG_LEVEL] == "vix_log_level"
    assert EXO_COLUMNS[EXO_IDX_VIX_LOG_DELTA] == "vix_log_delta"
    assert EXO_COLUMNS[EXO_IDX_VIX_SMA20_RATIO] == "vix_sma20_ratio"
    assert EXO_COLUMNS[15] == "spy_rv_20d"
    assert EXO_COLUMNS[16] == "vix_log_level"
    assert len(EXO_VOL_MACRO_INDICES) == 11
    assert NeuralHorizonScaleHead().vix_exo_idx == 16


@pytest.mark.parametrize("mode", ["ewma_full", "pdv_asym"])
def test_causal_prefix_vol_zero_leakage_and_dataset(mode: str) -> None:
    """Mutating future bars must produce bit-identical causal prefix vol and dataset items."""
    rng = np.random.default_rng(42)
    t_len, n_tickers, d_endo, c_exo = 60, 3, 3, 19
    lookback, horizon = 24, 5
    end_idx = 40

    endo = rng.normal(0.0, 0.02, size=(t_len, n_tickers, d_endo)).astype(np.float32)
    endo[:, :, 1:] = np.abs(endo[:, :, 1:]) + 1e-3
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, c_exo)).astype(np.float32)
    close = np.exp(np.cumsum(endo[:, :, 0].astype(np.float64), axis=0)) * 100.0
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    # Introduce leading non-tradable bars and an interior gap + NaN
    tradable[:3, 1] = False
    tradable[15:18, 0] = False
    endo[20, 2, 0] = np.nan

    vol_orig = compute_causal_prefix_vol_panel(
        endo, tradable, mode=mode, ewma_span=20, std_floor=1e-6  # type: ignore[arg-type]
    )
    assert vol_orig.shape == (t_len, n_tickers)
    assert vol_orig.dtype == np.float64
    assert np.all(np.isfinite(vol_orig))
    assert np.all(vol_orig >= 1e-6)
    # Leading non-tradable bars stay at std_floor
    assert np.all(vol_orig[:3, 1] == 1e-6)
    # Interior non-tradable gap carries forward exact variance
    assert vol_orig[15, 0] == vol_orig[14, 0]
    assert vol_orig[17, 0] == vol_orig[14, 0]
    # NaN bar carries forward exact variance
    assert vol_orig[20, 2] == vol_orig[19, 2]

    # Mutate everything at end_idx and beyond
    endo_mut = endo.copy()
    tradable_mut = tradable.copy()
    endo_mut[end_idx:] = 9.99
    tradable_mut[end_idx:] = False

    vol_mut = compute_causal_prefix_vol_panel(
        endo_mut, tradable_mut, mode=mode, ewma_span=20, std_floor=1e-6  # type: ignore[arg-type]
    )
    np.testing.assert_array_equal(vol_orig[:end_idx], vol_mut[:end_idx])

    # Dataset integration check
    cal = pd.bdate_range("2020-01-02", periods=t_len)
    tickers = ["AAA", "BBB", "CCC"]
    ds_orig = SynchronizedPanelDataset(
        cal,
        tickers,
        endo,
        exo,
        close,
        tradable,
        sample_indices=[end_idx],
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode=mode,  # type: ignore[arg-type]
        revin_ewma_span=20,
    )
    ds_mut = SynchronizedPanelDataset(
        cal,
        tickers,
        endo_mut,
        exo,
        close,
        tradable_mut,
        sample_indices=[end_idx],
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode=mode,  # type: ignore[arg-type]
        revin_ewma_span=20,
    )
    item_orig = ds_orig[0]
    item_mut = ds_mut[0]
    torch.testing.assert_close(item_orig["revin_sigma"], item_mut["revin_sigma"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(item_orig["x_endo"], item_mut["x_endo"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        item_orig["regime_stats"], item_mut["regime_stats"], rtol=0.0, atol=0.0
    )


def test_pdv_asym_leverage_asymmetry() -> None:
    """Negative returns receive ~1.86x variance weight vs equal-magnitude positive returns."""
    endo_pos = np.full((10, 1, 1), 0.02, dtype=np.float64)
    endo_neg = np.full((10, 1, 1), -0.02, dtype=np.float64)
    vol_pos = compute_causal_prefix_vol_panel(endo_pos, mode="pdv_asym", ewma_span=20)
    vol_neg = compute_causal_prefix_vol_panel(endo_neg, mode="pdv_asym", ewma_span=20)
    var_ratio = float((vol_neg[-1, 0] / vol_pos[-1, 0]) ** 2)
    assert math.isclose(var_ratio, (0.70 + 0.60) / 0.70, rel_tol=1e-12)


def test_neural_horizon_scale_head_asym_har_v2_and_empty_news_parity() -> None:
    """Verify Step-0 parity, finite grads on signed x_exo, and bit-exact empty-news parity."""
    torch.manual_seed(7)
    bsz, seq_len, d_endo, c_exo, horizon, d_enc = 4, 32, 3, 19, 10, 16
    assert ASYM_HAR_V2_SCALE_DIM == 12
    assert NEWS_SCALE_FEAT_DIM == 4

    head = NeuralHorizonScaleHead(
        horizon=horizon,
        hidden_dim=32,
        max_log_scale=1.25,
        scale_feature_mode="asym_har_v2",
        d_enc=d_enc,
        use_news_scale=True,
    )
    x_endo = torch.randn(bsz, seq_len, d_endo, requires_grad=True)
    x_exo = torch.randn(bsz, seq_len, c_exo) * 3.0  # signed z-scored exo
    revin_sigma = torch.full((bsz,), 0.015)
    h_enc = torch.randn(bsz, d_enc, requires_grad=True)
    news_zero = torch.zeros(bsz, NEWS_SCALE_FEAT_DIM)
    news_active = torch.tensor(
        [[1.5, 1.0, 0.4, 0.2], [0.0, 0.0, 0.0, 0.0], [2.0, 1.0, -0.3, 0.5], [0.0, 0.0, 0.0, 0.0]]
    )

    # Step-0 exact sqrt(h) * revin_sigma parity
    sigma_h0 = head(
        x_endo=x_endo,
        x_exo=x_exo,
        revin_sigma=revin_sigma,
        h_enc=h_enc,
        news_scale_feats=news_active,
    )
    expected_h0 = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon) * 0.015
    torch.testing.assert_close(sigma_h0, expected_h0.expand(bsz, horizon), rtol=1e-6, atol=1e-7)

    # Gradients are finite on signed standardized x_exo
    loss = sigma_h0.sum()
    loss.backward()
    assert x_endo.grad is not None and torch.isfinite(x_endo.grad).all()
    assert h_enc.grad is not None and torch.isfinite(h_enc.grad).all()

    # After training scale_gate to non-zero, empty-news samples keep bit-exact unimodal parity
    assert head.out_proj is not None and head.scale_gate is not None
    with torch.no_grad():
        head.scale_gate.fill_(0.5)
        head.out_proj.weight.fill_(0.25)
        head.out_proj.bias.fill_(0.05)

    sigma_no_news = head(
        x_endo=x_endo.detach(),
        x_exo=x_exo,
        revin_sigma=revin_sigma,
        h_enc=h_enc.detach(),
        news_scale_feats=None,
    )
    sigma_zero_news = head(
        x_endo=x_endo.detach(),
        x_exo=x_exo,
        revin_sigma=revin_sigma,
        h_enc=h_enc.detach(),
        news_scale_feats=news_zero,
    )
    torch.testing.assert_close(sigma_no_news, sigma_zero_news, rtol=0.0, atol=0.0)


def test_neural_horizon_scale_head_rezero_scale_gate_step0_and_step1_grad_flow() -> None:
    """Verify outer ReZero scale_gate: Step-0 exact parity + Step-1 gn_enc/gn_nsc > 1e-3."""
    torch.manual_seed(17)
    bsz, seq_len, d_endo, c_exo, horizon, d_enc = 8, 32, 3, 19, 10, 32

    head = NeuralHorizonScaleHead(
        horizon=horizon,
        hidden_dim=32,
        max_log_scale=1.25,
        scale_feature_mode="asym_har_v2",
        d_enc=d_enc,
        use_news_scale=True,
    )
    assert head.scale_gate is not None
    assert float(head.scale_gate.item()) == 0.0
    assert head.alpha_enc is not None and float(head.alpha_enc.item()) == pytest.approx(0.5)
    assert head.alpha_news is not None and float(head.alpha_news.item()) == pytest.approx(0.5)

    iqf = DirectIQFHead(
        d_in=d_enc,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        student_t_df=5.0,
        student_t_df_end=12.0,
        init_residual_scale=0.1,
    )
    loss_fn = ScaleNormalizedCRPSWinklerLoss(lambda_winkler=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)

    x_endo = torch.randn(bsz, seq_len, d_endo) * 0.5
    x_endo[:, :, 1:] = x_endo[:, :, 1:].abs() + 0.1
    x_exo = torch.randn(bsz, seq_len, c_exo) * 0.5
    revin_sigma = torch.full((bsz,), 0.02)
    h_enc = torch.randn(bsz, d_enc)
    news_active = torch.randn(bsz, NEWS_SCALE_FEAT_DIM)
    news_active[:, 1] = 1.0  # all samples have news for gradient probe

    with torch.no_grad():
        q_norm = iqf(h_enc)  # [B, H, Q]
    base_scale = (
        torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon)
        * revin_sigma.view(bsz, 1)
    )
    y = torch.randn(bsz, horizon) * base_scale * 3.5  # volatility shock for strong scale gradient
    scale_sigma_bh = revin_sigma.unsqueeze(-1).expand(bsz, horizon)

    # Step 0: exact base_scale parity and O(1) scale_gate.grad
    optimizer.zero_grad(set_to_none=True)
    sigma_h0 = head(
        x_endo=x_endo,
        x_exo=x_exo,
        revin_sigma=revin_sigma,
        h_enc=h_enc,
        news_scale_feats=news_active,
    )
    assert torch.allclose(sigma_h0, base_scale, atol=1e-7)
    q_hat0 = q_norm * sigma_h0.unsqueeze(-1)
    loss0, _ = loss_fn(q_hat0, y, scale_sigma=scale_sigma_bh)
    loss0.backward()
    assert head.scale_gate.grad is not None
    assert float(head.scale_gate.grad.abs().item()) > 1e-3

    # Step 1: after 1 AdamW step (lr=3e-4), gn_enc > 1e-3 AND gn_nsc > 1e-3
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    sigma_h1 = head(
        x_endo=x_endo,
        x_exo=x_exo,
        revin_sigma=revin_sigma,
        h_enc=h_enc,
        news_scale_feats=news_active,
    )
    q_hat1 = q_norm * sigma_h1.unsqueeze(-1)
    loss1, _ = loss_fn(q_hat1, y, scale_sigma=scale_sigma_bh)
    loss1.backward()

    assert head.enc_proj is not None and head.enc_norm is not None and head.alpha_enc is not None
    assert head.news_scale_mlp is not None and head.alpha_news is not None
    enc_params = [
        *head.enc_proj.parameters(),
        *head.enc_norm.parameters(),
        head.alpha_enc,
    ]
    nsc_params = [
        *head.news_scale_mlp.parameters(),
        head.alpha_news,
    ]
    gn_enc = math.sqrt(
        sum(float(p.grad.detach().pow(2).sum().item()) for p in enc_params if p.grad is not None)
    )
    gn_nsc = math.sqrt(
        sum(float(p.grad.detach().pow(2).sum().item()) for p in nsc_params if p.grad is not None)
    )
    assert gn_enc > 1e-3, f"Expected gn_enc > 1e-3 after 1 AdamW step, got {gn_enc:.6g}"
    assert gn_nsc > 1e-3, f"Expected gn_nsc > 1e-3 after 1 AdamW step, got {gn_nsc:.6g}"

    # Empty-news samples still match news_scale_feats=None bit-for-bit after optimizer step
    with torch.no_grad():
        sigma_none = head(
            x_endo=x_endo,
            x_exo=x_exo,
            revin_sigma=revin_sigma,
            h_enc=h_enc,
            news_scale_feats=None,
        )
        sigma_zero = head(
            x_endo=x_endo,
            x_exo=x_exo,
            revin_sigma=revin_sigma,
            h_enc=h_enc,
            news_scale_feats=torch.zeros(bsz, NEWS_SCALE_FEAT_DIM),
        )
    assert torch.equal(sigma_none, sigma_zero)


def test_direct_iqf_head_horizon_adaptive_and_rezero_gradient() -> None:
    """Verify horizon-adaptive Student-t tails and >=10x larger Step-0 h_enc gradient."""
    torch.manual_seed(11)
    bsz, d_in, horizon = 6, 32, 10

    # Horizon-adaptive Student-t prior: h=1 (nu=5) has wider unit-variance tails than h=10 (nu=12)
    head_adapt = DirectIQFHead(
        d_in=d_in,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        student_t_df=5.0,
        student_t_df_end=12.0,
        init_residual_scale=0.1,
    )
    assert head_adapt._init_inc_bias.shape == (1, horizon, len(STAGE1_QUANTILES) - 1)
    q_zero = head_adapt.reconstruct_from_logits(
        torch.zeros(1, horizon, len(STAGE1_QUANTILES))
    )
    # 0% crossings
    assert bool((torch.diff(q_zero, dim=-1) > 0.0).all())
    # Tail spread at h=1 > tail spread at h=10 (heavier tails -> wider extreme quantiles)
    tail_spread_h1 = float(q_zero[0, 0, -1] - q_zero[0, 0, 0])
    tail_spread_h10 = float(q_zero[0, -1, -1] - q_zero[0, -1, 0])
    assert tail_spread_h1 > tail_spread_h10

    # Compare Step-0 h_enc gradient norm: ReZero (0.1 + Xavier) vs legacy (1e-3, None)
    torch.manual_seed(42)
    head_rezero = DirectIQFHead(
        d_in=d_in,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        hidden_dim=32,
        dropout=0.0,
        student_t_df=5.0,
        init_residual_scale=0.1,
        out_proj_init_std=None,
    )
    torch.manual_seed(42)
    head_legacy = DirectIQFHead(
        d_in=d_in,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        hidden_dim=32,
        dropout=0.0,
        student_t_df=5.0,
        init_residual_scale=None,
        out_proj_init_std=1e-3,
    )

    h_rezero = torch.randn(bsz, d_in, requires_grad=True)
    h_legacy = h_rezero.detach().clone().requires_grad_(True)

    q_rezero = head_rezero(h_rezero)
    q_legacy = head_legacy(h_legacy)

    q_rezero.sum().backward()
    q_legacy.sum().backward()

    assert h_rezero.grad is not None and h_legacy.grad is not None
    grad_ratio = float(h_rezero.grad.norm() / h_legacy.grad.norm().clamp_min(1e-12))
    assert grad_ratio >= 10.0

    # Initial prediction delta from pure Student-t prior stays small (< 0.05 mean abs diff)
    unit_var_scale = math.sqrt((5.0 - 2.0) / 5.0)
    z_prior = torch.tensor(
        [float(scipy.stats.t.ppf(tau, df=5.0)) * unit_var_scale for tau in STAGE1_QUANTILES],
        dtype=torch.float32,
    ).view(1, 1, -1)
    mean_delta = float((q_rezero.detach() - z_prior).abs().mean())
    assert mean_delta < 0.05
