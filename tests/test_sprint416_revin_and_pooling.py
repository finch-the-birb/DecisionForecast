"""Sprint 4.16 unit/smoke tests: Selective RevIN scope, compact mean_last pooling, and TimeXer replication pad."""

from __future__ import annotations

import pytest
import torch

from src.models.baselines_neural import (
    PatchTSTQR,
    _channel_instance_norm,
    iTransformerQR,
)
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
)
from src.models.timexer_qr import TimeXerQR

pytestmark = pytest.mark.smoke


def test_selective_revin_exo_preservation() -> None:
    """Constant +2.0 shift on x_exo is preserved under norm_scope='none'/'target_only' and erased under 'all'."""
    torch.manual_seed(416)
    bsz, seq_len, horizon, d_endo, d_exo = 2, 60, 10, 3, 5

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_exo_shifted = x_exo + 2.0
    mu = torch.tensor([0.001, -0.001], dtype=torch.float32)
    sigma = torch.tensor([0.02, 0.025], dtype=torch.float32)

    # 1. Direct _channel_instance_norm contract: target_only normalizes ch 0 and leaves ch 1..C-1 bit-exact
    x_num = torch.cat([x_endo, x_exo], dim=-1)
    x_none = _channel_instance_norm(x_num, norm_scope="none")
    assert torch.equal(x_none, x_num)

    x_target_only = _channel_instance_norm(x_num, norm_scope="target_only", target_idx=0)
    assert torch.allclose(x_target_only[:, :, 0].mean(dim=1), torch.zeros(bsz), atol=1e-5)
    assert torch.allclose(
        x_target_only[:, :, 0].std(dim=1, unbiased=False), torch.ones(bsz), atol=1e-4
    )
    assert torch.equal(x_target_only[:, :, 1:], x_num[:, :, 1:])

    # 2. iTransformerQR: use_instance_norm=False, norm_scope='none', norm_scope='target_only' preserve shift
    for use_in, scope in (
        (False, "all"),
        (True, "none"),
        (True, "target_only"),
    ):
        torch.manual_seed(101)
        model = iTransformerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            use_instance_norm=use_in,
            norm_scope=scope,  # type: ignore[arg-type]
            head_type="direct_iqf",
            use_horizon_scale_head=True,
            scale_feature_mode="asym_har_v2",
        ).eval()
        with torch.no_grad():
            h_base = model.encode_repr(x_endo, x_exo, revin_sigma=sigma)
            h_shift = model.encode_repr(x_endo, x_exo_shifted, revin_sigma=sigma)
            q_base = model(x_endo, x_exo, revin_mu=mu, revin_sigma=sigma)
            q_shift = model(x_endo, x_exo_shifted, revin_mu=mu, revin_sigma=sigma)
        delta_h = torch.linalg.norm(h_shift - h_base).item()
        delta_q = torch.linalg.norm(q_shift - q_base).item()
        assert delta_h > 1e-3, f"Expected nonzero delta_h for ({use_in}, {scope}), got {delta_h}"
        assert delta_q > 1e-4, f"Expected nonzero delta_q for ({use_in}, {scope}), got {delta_q}"

    # 3. iTransformerQR(use_instance_norm=True, norm_scope='all') erases constant +2.0 shift to ~0
    torch.manual_seed(101)
    model_all = iTransformerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        dropout=0.0,
        use_instance_norm=True,
        norm_scope="all",
        head_type="direct_iqf",
        use_horizon_scale_head=True,
        scale_feature_mode="asym_har_v2",
    ).eval()
    with torch.no_grad():
        h_all_base = model_all.encode_repr(x_endo, x_exo, revin_sigma=sigma)
        h_all_shift = model_all.encode_repr(x_endo, x_exo_shifted, revin_sigma=sigma)
        q_all_base = model_all(x_endo, x_exo, revin_mu=mu, revin_sigma=sigma)
        q_all_shift = model_all(x_endo, x_exo_shifted, revin_mu=mu, revin_sigma=sigma)
    assert torch.linalg.norm(h_all_shift - h_all_base).item() < 1e-5
    assert torch.linalg.norm(q_all_shift - q_all_base).item() < 1e-5

    # 4. TimeXerQR(use_exo_instance_norm=False, endo_target_only_to_exo=False) preserves shift
    torch.manual_seed(202)
    tx_model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        patch_len=12,
        patch_stride=12,
        dropout=0.0,
        mode="M1",
        head_type="direct_iqf",
        use_exo_instance_norm=False,
        endo_target_only_to_exo=False,
        use_horizon_scale_head=True,
        scale_feature_mode="asym_har_v2",
    ).eval()
    with torch.no_grad():
        h_tx_base = tx_model.encode_repr(x_endo, x_exo, revin_sigma=sigma)
        h_tx_shift = tx_model.encode_repr(x_endo, x_exo_shifted, revin_sigma=sigma)
        q_tx_base = tx_model(x_endo, x_exo, revin_mu=mu, revin_sigma=sigma)
        q_tx_shift = tx_model(x_endo, x_exo_shifted, revin_mu=mu, revin_sigma=sigma)
    assert torch.linalg.norm(h_tx_shift - h_tx_base).item() > 1e-3
    assert torch.linalg.norm(q_tx_shift - q_tx_base).item() > 1e-4


def test_compact_mean_last_pooling_and_timexer_replication_pad() -> None:
    """Verify PatchTSTQR & TimeXerQR mean_last pooling, replication pad, gradients, and fusion wrappers."""
    torch.manual_seed(416)
    bsz, seq_len, horizon, d_endo, d_exo, d_text = 2, 60, 10, 3, 5, 16
    patch_len, patch_stride, d_model = 12, 12, 64

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text_empty = torch.zeros(bsz, seq_len, d_text)
    mu = torch.tensor([0.001, -0.002], dtype=torch.float32)
    sigma = torch.tensor([0.018, 0.025], dtype=torch.float32)

    # Check flatten baseline dims vs mean_last dims
    pt_flat = PatchTSTQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=patch_len,
        patch_stride=patch_stride,
        d_model=d_model,
        n_heads=4,
        e_layers=1,
        d_ff=128,
        dropout=0.0,
        head_type="direct_iqf",
        pool_mode="flatten",
    )
    assert pt_flat.n_patches == 6
    assert pt_flat.d_repr == 384

    tx_flat = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=patch_len,
        patch_stride=patch_stride,
        d_model=d_model,
        n_heads=4,
        e_layers=1,
        d_ff=128,
        dropout=0.0,
        mode="M1",
        head_type="direct_iqf",
        use_replication_pad=True,
        pool_mode="flatten",
        use_exo_instance_norm=False,
        endo_target_only_to_exo=False,
    )
    assert tx_flat.n_patches == 6
    assert tx_flat.d_repr == 448

    # Guard: multiscale_* + use_replication_pad=True raises ValueError
    with pytest.raises(ValueError, match="use_replication_pad=True is not supported"):
        TimeXerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=d_model,
            head_type="multiscale_linear",
            scale_lengths=(24, 60),
            use_replication_pad=True,
        )

    backbones = [
        PatchTSTQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=d_model,
            n_heads=4,
            e_layers=1,
            d_ff=128,
            dropout=0.0,
            channel_readout="target_only",
            head_type="direct_iqf",
            use_horizon_scale_head=True,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            pool_mode="mean_last",
        ),
        TimeXerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=d_model,
            n_heads=4,
            e_layers=1,
            d_ff=128,
            dropout=0.0,
            mode="M1",
            head_type="direct_iqf",
            use_exo_instance_norm=False,
            endo_target_only_to_exo=False,
            use_horizon_scale_head=True,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_replication_pad=True,
            pool_mode="mean_last",
        ),
    ]

    for backbone in backbones:
        assert backbone.n_patches == 6
        assert backbone.d_repr == 128

        # Forward + 0% quantile crossings + finite non-zero gradients
        backbone.train()
        backbone.zero_grad(set_to_none=True)
        q_hat = backbone(x_endo, x_exo, revin_mu=mu, revin_sigma=sigma)
        assert q_hat.shape == (bsz, horizon, 15)
        assert torch.isfinite(q_hat).all()
        assert (q_hat[:, :, 1:] >= q_hat[:, :, :-1] - 1e-6).all()

        loss = q_hat.pow(2).mean()
        loss.backward()
        nonzero_grad_params = 0
        for name, param in backbone.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Missing grad for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
                if param.grad.abs().sum().item() > 0.0:
                    nonzero_grad_params += 1
        assert nonzero_grad_params > 0
        assert backbone.patch_proj.weight.grad is not None
        assert backbone.patch_proj.weight.grad.abs().sum().item() > 0.0

        # Compatibility + empty-news torch.equal parity with TimeMMD and MSGCA
        backbone.eval()
        with torch.no_grad():
            q_uni = backbone(x_endo, x_exo, revin_mu=mu, revin_sigma=sigma)

        timemmd = TimeMMDLateFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            hidden_dim=32,
            dropout=0.0,
            pooling_mode="masked_recency",
        ).eval()
        with torch.no_grad():
            q_mmd = timemmd(x_endo, x_exo, x_text_empty, revin_mu=mu, revin_sigma=sigma)
        assert torch.equal(q_mmd, q_uni)

        msgca = MSGCACrossModalFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            n_heads=4,
            dropout=0.0,
        ).eval()
        with torch.no_grad():
            q_msgca = msgca(x_endo, x_exo, x_text_empty, revin_mu=mu, revin_sigma=sigma)
        assert torch.equal(q_msgca, q_uni)
