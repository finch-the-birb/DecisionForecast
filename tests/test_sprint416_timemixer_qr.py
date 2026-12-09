"""Unit and smoke tests for Sprint 4.16 TimeMixerQR backbone & multimodal compatibility."""

from __future__ import annotations

import pytest
import torch

from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
)
from src.models.quantile_losses import STAGE1_QUANTILES, ScaleNormalizedCRPSWinklerLoss
from src.models.timemixer_qr import TimeMixerQR

pytestmark = pytest.mark.smoke


def _make_synthetic_batch(
    batch_size: int = 4,
    seq_len: int = 60,
    horizon: int = 10,
    d_endo: int = 3,
    d_exo: int = 19,
    d_text: int = 17,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x_endo = torch.randn(batch_size, seq_len, d_endo, generator=g) * 0.5
    # Non-negative intraday volatility channels (parkinson_vol, gk_vol)
    x_endo[:, :, 1:] = x_endo[:, :, 1:].abs() + 0.01
    x_exo = torch.randn(batch_size, seq_len, d_exo, generator=g) * 0.5
    x_text = torch.randn(batch_size, seq_len, d_text, generator=g) * 0.3
    # Last channel is binary news presence mask in [0, 1]
    x_text[:, :, -1] = (torch.rand(batch_size, seq_len, generator=g) > 0.4).float()
    revin_mu = torch.randn(batch_size, generator=g) * 0.001
    revin_sigma = torch.rand(batch_size, generator=g) * 0.02 + 0.01
    y = torch.randn(batch_size, horizon, generator=g) * 0.03
    return {
        "x_endo": x_endo,
        "x_exo": x_exo,
        "x_text": x_text,
        "revin_mu": revin_mu,
        "revin_sigma": revin_sigma,
        "y": y,
    }


def test_timemixer_qr_multiscale_pdm_fmm_shapes_and_selective_revin() -> None:
    torch.manual_seed(0)
    batch = _make_synthetic_batch(batch_size=3, seq_len=60)

    # 1. Verify scale_seq_lens at L=60 and L=20, plus encode_tokens [B, 3, 64]
    model_l60 = TimeMixerQR(seq_len=60, down_sampling_layers=2, down_sampling_window=2, d_model=64)
    assert model_l60.scale_seq_lens == (60, 30, 15)
    assert model_l60.n_scales == 3
    assert model_l60.d_token == 64
    assert model_l60.d_repr == 64
    tokens = model_l60.encode_tokens(batch["x_endo"], x_exo=batch["x_exo"])
    assert tokens.shape == (3, 3, 64)

    model_l20 = TimeMixerQR(seq_len=20, down_sampling_layers=2, down_sampling_window=2, d_model=64)
    assert model_l20.scale_seq_lens == (20, 10, 5)
    b20 = _make_synthetic_batch(batch_size=2, seq_len=20)
    assert model_l20.encode_tokens(b20["x_endo"], x_exo=b20["x_exo"]).shape == (2, 3, 64)

    # 2. Verify fmm_pool_mode: "sum" (64), "concat" (192), "mean_last" (128)
    for mode, expected_d_repr in (("sum", 64), ("concat", 192), ("mean_last", 128)):
        m = TimeMixerQR(seq_len=60, d_model=64, fmm_pool_mode=mode)  # type: ignore[arg-type]
        assert m.d_repr == expected_d_repr
        h = m.encode_repr(batch["x_endo"], x_exo=batch["x_exo"])
        assert h.shape == (3, expected_d_repr)

    # 3. Verify decomp_method="dft_decomp" works cleanly with odd coarse scale L_2=15
    m_dft = TimeMixerQR(seq_len=60, d_model=64, decomp_method="dft_decomp", top_k=5)
    q_dft = m_dft(
        batch["x_endo"],
        x_exo=batch["x_exo"],
        revin_mu=batch["revin_mu"],
        revin_sigma=batch["revin_sigma"],
    )
    assert q_dft.shape == (3, 10, len(STAGE1_QUANTILES))
    assert torch.isfinite(q_dft).all()

    # 4. Verify channel_independence=True vs False (exo_subset="vol_macro")
    m_ci = TimeMixerQR(seq_len=60, channel_independence=True)
    m_cd = TimeMixerQR(seq_len=60, channel_independence=False, exo_subset="vol_macro")
    assert m_ci.c_in == 1
    assert m_cd.c_in == 3 + 11  # d_endo=3 + 11 vol_macro indices

    # 5. Selective RevIN integrity: constant +2.0 shift on x_exo must alter BOTH
    #    TimeMixerQR(channel_independence=False) encode_repr AND NeuralHorizonScaleHead sigma_h
    m_cd.eval()
    with torch.no_grad():
        x_exo_shifted = batch["x_exo"] + 2.0
        h_base = m_cd.encode_repr(batch["x_endo"], x_exo=batch["x_exo"])
        h_shift = m_cd.encode_repr(batch["x_endo"], x_exo=x_exo_shifted)
        assert (h_shift - h_base).norm().item() > 1e-3

        assert m_cd.horizon_scale_head is not None
        # Activate scale_gate (zero-initialized by design) so x_exo shift propagates into sigma_h
        m_cd.horizon_scale_head.scale_gate.data.fill_(0.5)
        sigma_base = m_cd.horizon_scale_head(
            x_endo=batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_sigma=batch["revin_sigma"],
            h_enc=h_base,
        )
        sigma_shift = m_cd.horizon_scale_head(
            x_endo=batch["x_endo"],
            x_exo=x_exo_shifted,
            revin_sigma=batch["revin_sigma"],
            h_enc=h_shift,
        )
        assert (sigma_shift - sigma_base).abs().max().item() > 1e-5


def _assert_no_quantile_crossings(q_hat: torch.Tensor) -> None:
    diffs = q_hat[..., 1:] - q_hat[..., :-1]
    assert (diffs >= -1e-6).all(), f"Quantile crossing detected: min diff={diffs.min().item()}"


def test_timemixer_qr_forward_backward_multimodal() -> None:
    torch.manual_seed(123)
    batch = _make_synthetic_batch(batch_size=4, seq_len=60, horizon=10, d_endo=3, d_exo=19, d_text=17)
    criterion = ScaleNormalizedCRPSWinklerLoss(quantiles=STAGE1_QUANTILES)
    scale_sigma_bh = batch["revin_sigma"].unsqueeze(-1).expand(-1, 10)

    # --- 1. Standalone TimeMixerQR (2-step synthetic training + eval + forward_panel) ---
    backbone = TimeMixerQR(
        seq_len=60,
        horizon=10,
        d_endo=3,
        d_exo=19,
        d_model=32,
        d_ff=64,
        e_layers=2,
        dropout=0.0,
        channel_independence=True,
        fmm_pool_mode="sum",
        head_type="direct_iqf",
        use_horizon_scale_head=True,
        scale_feature_mode="asym_har_v2",
        scale_use_enc_repr=True,
        use_news_scale=False,
    )
    opt = torch.optim.AdamW(backbone.parameters(), lr=1e-2)
    for step in range(2):
        backbone.train()
        opt.zero_grad()
        q_hat = backbone(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        assert q_hat.shape == (4, 10, len(STAGE1_QUANTILES))
        assert torch.isfinite(q_hat).all()
        _assert_no_quantile_crossings(q_hat)
        loss, _ = criterion(q_hat, batch["y"], scale_sigma=scale_sigma_bh)
        assert torch.isfinite(loss)
        loss.backward()

        # Check finite non-zero gradients across PDM, FMM, DirectIQFHead, and NeuralHorizonScaleHead
        # (scale_enc_proj receives non-zero grad on step 1 once zero-init scale_gate moves off 0)
        grad_checks = {
            "pdm_season": backbone.pdm_blocks[0].mixing_multi_scale_season.down_sampling_layers[0][0].weight.grad,
            "pdm_trend": backbone.pdm_blocks[0].mixing_multi_scale_trend.up_sampling_layers[0][0].weight.grad,
            "pdm_out_cross": backbone.pdm_blocks[0].out_cross_layer[0].weight.grad,
            "fmm_predict": backbone.predict_layers[0].weight.grad,
            "direct_head": next(backbone.direct_head.parameters()).grad if backbone.direct_head is not None else None,
            "scale_gate": backbone.horizon_scale_head.scale_gate.grad if backbone.horizon_scale_head is not None else None,
            "scale_enc_proj": (
                backbone.horizon_scale_head.enc_proj.weight.grad
                if backbone.horizon_scale_head is not None and backbone.horizon_scale_head.enc_proj is not None
                else None
            ),
        }
        for name, g in grad_checks.items():
            assert g is not None, f"Missing gradient for {name}"
            assert torch.isfinite(g).all(), f"Non-finite gradient for {name}"
            if name != "scale_enc_proj" or step == 1:
                assert g.abs().sum().item() > 0.0, f"Zero gradient for {name} on step {step}"
        opt.step()

    backbone.eval()
    with torch.no_grad():
        q_eval = backbone(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        _assert_no_quantile_crossings(q_eval)

        # forward_panel [B_dates=2, N=2, L=60, C] -> [2, 2, H=10, Q=15]
        q_panel = backbone.forward_panel(
            batch["x_endo"].view(2, 2, 60, 3),
            x_exo=batch["x_exo"].view(2, 2, 60, 19),
            revin_mu=batch["revin_mu"].view(2, 2),
            revin_sigma=batch["revin_sigma"].view(2, 2),
        )
        assert q_panel.shape == (2, 2, 10, len(STAGE1_QUANTILES))
        assert torch.isfinite(q_panel).all()

    # --- 2. TimeMMDLateFusionWrapper + bit-exact empty-news parity ---
    bb_mmd = TimeMixerQR(
        seq_len=60,
        horizon=10,
        d_endo=3,
        d_exo=19,
        d_model=32,
        d_ff=64,
        e_layers=2,
        dropout=0.0,
        use_news_scale=True,
    )
    mmd = TimeMMDLateFusionWrapper(
        backbone=bb_mmd,
        seq_len=60,
        horizon=10,
        d_text=17,
        hidden_dim=32,
        dropout=0.0,
        weight_text_init=0.05,
        use_news_scale=True,
        pooling_mode="masked_recency",
    )
    mmd.eval()
    with torch.no_grad():
        zero_text = torch.zeros_like(batch["x_text"])
        q_mmd_empty = mmd(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            x_text=zero_text,
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        q_uni = bb_mmd(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        assert torch.equal(q_mmd_empty, q_uni), "TimeMMD empty-news parity failed"

    opt_mmd = torch.optim.AdamW(mmd.parameters(), lr=1e-2)
    for step in range(2):
        mmd.train()
        opt_mmd.zero_grad()
        q_mmd = mmd(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            x_text=batch["x_text"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        _assert_no_quantile_crossings(q_mmd)
        loss_mmd, _ = criterion(q_mmd, batch["y"], scale_sigma=scale_sigma_bh)
        loss_mmd.backward()
        assert mmd.weight_text.grad is not None and torch.isfinite(mmd.weight_text.grad).all()
        assert bb_mmd.horizon_scale_head is not None
        assert bb_mmd.horizon_scale_head.news_scale_mlp is not None
        news_mlp_grad = next(bb_mmd.horizon_scale_head.news_scale_mlp.parameters()).grad
        assert news_mlp_grad is not None and torch.isfinite(news_mlp_grad).all()
        if step == 1:
            assert news_mlp_grad.abs().sum().item() > 0.0
        opt_mmd.step()

    # --- 3. MSGCACrossModalFusionWrapper + bit-exact empty-news parity ---
    bb_msgca = TimeMixerQR(
        seq_len=60,
        horizon=10,
        d_endo=3,
        d_exo=19,
        d_model=32,
        d_ff=64,
        e_layers=2,
        dropout=0.0,
        use_news_scale=True,
    )
    msgca = MSGCACrossModalFusionWrapper(
        backbone=bb_msgca,
        seq_len=60,
        horizon=10,
        d_text=17,
        n_heads=4,
        dropout=0.0,
        msgca_gate_init=0.05,
        enable_text_aux=True,
        use_news_scale=True,
    )
    msgca.eval()
    with torch.no_grad():
        zero_text = torch.zeros_like(batch["x_text"])
        q_msgca_empty = msgca(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            x_text=zero_text,
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        q_uni_msgca = bb_msgca(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        assert torch.equal(q_msgca_empty, q_uni_msgca), "MSGCA empty-news parity failed"

    opt_msgca = torch.optim.AdamW(msgca.parameters(), lr=1e-2)
    for step in range(2):
        msgca.train()
        opt_msgca.zero_grad()
        q_msgca = msgca(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            x_text=batch["x_text"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        _assert_no_quantile_crossings(q_msgca)
        loss_msgca, _ = criterion(q_msgca, batch["y"], scale_sigma=scale_sigma_bh)
        loss_msgca.backward()
        assert msgca.msgca_gate.grad is not None and torch.isfinite(msgca.msgca_gate.grad).all()
        assert msgca.msgca_gate.grad.abs().sum().item() > 0.0
        assert bb_msgca.horizon_scale_head is not None
        assert bb_msgca.horizon_scale_head.news_scale_mlp is not None
        news_mlp_grad2 = next(bb_msgca.horizon_scale_head.news_scale_mlp.parameters()).grad
        assert news_mlp_grad2 is not None and torch.isfinite(news_mlp_grad2).all()
        if step == 1:
            assert news_mlp_grad2.abs().sum().item() > 0.0
        opt_msgca.step()
