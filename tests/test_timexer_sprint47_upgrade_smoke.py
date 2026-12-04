"""Smoke and invariant tests for Sprint 4.7 TimeXerQR horizon scale, de-stationary conditioning, and D1 stability."""

from __future__ import annotations

import pytest
import torch

from src.models.baselines_neural import TimeMMDLateFusionWrapper
from src.models.quantile_losses import STAGE1_QUANTILES, Stage1QuantileHuberLoss
from src.models.timexer_qr import TimeXerQR

pytestmark = pytest.mark.smoke


def _copy_shared_weights(src: TimeXerQR, dst: TimeXerQR) -> None:
    """Copy all shared parameters from ``src`` into ``dst``."""
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    for name, tensor in src_state.items():
        assert name in dst_state, f"Missing shared parameter {name} in destination model"
        dst_state[name].copy_(tensor)


def test_constructor_validation_for_sprint47_kwargs() -> None:
    with pytest.raises(ValueError, match="rollout_step_clip"):
        TimeXerQR(rollout_step_clip=0.0)
    with pytest.raises(ValueError, match="rollout_step_clip"):
        TimeXerQR(rollout_step_clip=-1.0)
    with pytest.raises(ValueError, match="max_log_scale"):
        TimeXerQR(max_log_scale=0.0)
    with pytest.raises(ValueError, match="scale_head_hidden"):
        TimeXerQR(scale_head_hidden=0)
    with pytest.raises(ValueError, match="destat_hidden"):
        TimeXerQR(destat_hidden=0)


def test_destationary_self_attn_matches_mha_at_identity() -> None:
    torch.manual_seed(101)
    model = TimeXerQR(
        seq_len=96,
        horizon=7,
        d_model=64,
        n_heads=4,
        dropout=0.0,
        use_destat_conditioning=True,
    )
    model.eval()
    block = model.layers[0]
    tokens = torch.randn(3, model.n_patches + 1, model.d_model)
    tau_one = torch.ones(3, 1, 1)
    delta_zero = torch.zeros(3, 1, model.n_patches + 1)
    with torch.no_grad():
        ref = block.self_attn(tokens, tokens, tokens, need_weights=False)[0]
        destat = block._destationary_self_attn(tokens, destat_tau=tau_one, destat_delta=delta_zero)
    assert torch.allclose(destat, ref, atol=1e-6), (
        f"Max diff {(destat - ref).abs().max().item()}"
    )


@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
@pytest.mark.parametrize("mode", ["M1", "M3"])
def test_zero_init_identity_with_baseline_backbone(mode: str, decoding_mode: str) -> None:
    torch.manual_seed(42)
    bsz, seq_len, horizon = 3, 96, 7
    d_endo, d_exo, d_text = 3, 19, 17

    base = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode=mode,  # type: ignore[arg-type]
        dropout=0.0,
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        use_horizon_scale_head=False,
        use_destat_conditioning=False,
    )
    upgraded = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode=mode,  # type: ignore[arg-type]
        dropout=0.0,
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
    )
    with torch.no_grad():
        _copy_shared_weights(base, upgraded)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text) if mode == "M3" else None
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01
    gjr_cum_sigma = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon) * sigma.view(
        bsz, 1
    ) * 1.15
    regime_stats = torch.tensor(
        [
            [-3.9, -0.8, 0.2, 0.1],
            [-3.2, 0.4, -1.1, -1.5],
            [-2.7, 1.3, 2.0, 1.8],
        ],
        dtype=torch.float32,
    )

    for is_train in (False, True):
        base.train(is_train)
        upgraded.train(is_train)
        with torch.no_grad():
            out_base = base(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=mu,
                revin_sigma=sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                regime_stats=regime_stats,
            )
            out_up = upgraded(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=mu,
                revin_sigma=sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                regime_stats=regime_stats,
            )
        assert torch.allclose(out_up, out_base, atol=1e-6), (
            f"Init identity failed ({mode}, {decoding_mode}, train={is_train}): "
            f"max diff={(out_up - out_base).abs().max().item()}"
        )


def test_gradient_flow_and_regime_sensitivity_after_adamw_step() -> None:
    torch.manual_seed(7)
    bsz, seq_len, horizon = 4, 96, 7
    d_endo, d_exo, d_text = 3, 19, 17

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
    )
    model.train()

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text)
    mu = torch.zeros(bsz)
    sigma = torch.ones(bsz) * 0.02
    gjr_cum_sigma = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon) * sigma.view(
        bsz, 1
    )
    regime_stats = torch.tensor(
        [
            [-4.2, -1.0, 0.3, 0.2],
            [-3.9, -0.4, -0.2, -0.1],
            [-3.1, 0.7, 0.9, 1.0],
            [-2.5, 1.5, -1.8, -2.0],
        ],
        dtype=torch.float32,
    )
    y = torch.randn(bsz, horizon) * 0.03

    criterion = Stage1QuantileHuberLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    # Step 0: update zero-init output heads so trunk/hidden layers receive non-zero gradients at Step 1
    optimizer.zero_grad(set_to_none=True)
    preds0 = model(
        x_endo,
        x_exo=x_exo,
        x_text=x_text,
        revin_mu=mu,
        revin_sigma=sigma,
        gjr_cum_sigma=gjr_cum_sigma,
        regime_stats=regime_stats,
    )
    loss0, _ = criterion(preds0, y)
    loss0.backward()
    optimizer.step()

    # Step 1: verify finite non-zero gradients across all horizon_scale_head and destat_proj params
    optimizer.zero_grad(set_to_none=True)
    preds1 = model(
        x_endo,
        x_exo=x_exo,
        x_text=x_text,
        revin_mu=mu,
        revin_sigma=sigma,
        gjr_cum_sigma=gjr_cum_sigma,
        regime_stats=regime_stats,
    )
    loss1, _ = criterion(preds1, y)
    loss1.backward()

    assert model.horizon_scale_head is not None
    assert model.destat_proj is not None
    for submod_name, submod in (
        ("horizon_scale_head", model.horizon_scale_head),
        ("destat_proj", model.destat_proj),
    ):
        for name, param in submod.named_parameters():
            assert param.grad is not None, f"Missing grad for {submod_name}.{name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {submod_name}.{name}"
            assert float(param.grad.abs().sum().item()) > 0.0, (
                f"Expected non-zero grad for {submod_name}.{name} after 1 AdamW step"
            )

    optimizer.step()

    # Regime sensitivity: calm (log_vol_ratio=-1.0) vs crisis (log_vol_ratio=+1.5)
    model.eval()
    x_endo_one = x_endo[:1]
    x_exo_one = x_exo[:1]
    x_text_one = x_text[:1]
    mu_one = mu[:1]
    sigma_one = sigma[:1]
    gjr_one = gjr_cum_sigma[:1]
    calm_regime = torch.tensor([[-4.2, -1.0, 0.1, 0.1]], dtype=torch.float32)
    crisis_regime = torch.tensor([[-2.4, 1.5, -2.0, -2.2]], dtype=torch.float32)

    with torch.no_grad():
        q_calm = model(
            x_endo_one,
            x_exo=x_exo_one,
            x_text=x_text_one,
            revin_mu=mu_one,
            revin_sigma=sigma_one,
            gjr_cum_sigma=gjr_one,
            regime_stats=calm_regime,
        )
        q_crisis = model(
            x_endo_one,
            x_exo=x_exo_one,
            x_text=x_text_one,
            revin_mu=mu_one,
            revin_sigma=sigma_one,
            gjr_cum_sigma=gjr_one,
            regime_stats=crisis_regime,
        )
        log_mult_calm = model.horizon_scale_head(calm_regime, x_exo_one)
        log_mult_crisis = model.horizon_scale_head(crisis_regime, x_exo_one)

    assert not torch.allclose(log_mult_calm, log_mult_crisis, atol=1e-6)
    assert not torch.allclose(q_calm, q_crisis, atol=1e-6)
    iqr_calm = q_calm[..., 10] - q_calm[..., 8]  # q0.75 - q0.25
    iqr_crisis = q_crisis[..., 10] - q_crisis[..., 8]
    tail_calm = q_calm[..., -1] - q_calm[..., 0]  # q0.99 - q0.005
    tail_crisis = q_crisis[..., -1] - q_crisis[..., 0]
    assert not torch.allclose(iqr_calm, iqr_crisis, atol=1e-6)
    assert not torch.allclose(tail_calm, tail_crisis, atol=1e-6)


@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
def test_m3_equals_m1_at_zero_gate_with_sprint47_upgrades(decoding_mode: str) -> None:
    torch.manual_seed(19)
    bsz, seq_len, horizon = 3, 96, 7
    d_endo, d_exo, d_text = 3, 19, 17

    m1 = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M1",
        dropout=0.0,
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
    )
    m3 = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        text_gate_init=0.0,
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
    )
    with torch.no_grad():
        # Give upgrade heads non-zero weights so we verify both modules work identically in M1 and M3
        for model in (m1,):
            for p in model.parameters():
                if p.ndim >= 2 and p.abs().sum() == 0:
                    p.normal_(0.0, 0.05)
                elif p.ndim == 1 and p.abs().sum() == 0:
                    p.normal_(0.0, 0.02)
        _copy_shared_weights(m1, m3)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text) * 2.5
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01
    gjr_cum_sigma = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon) * sigma.view(
        bsz, 1
    )
    regime_stats = torch.randn(bsz, 4)

    for is_train in (False, True):
        m1.train(is_train)
        m3.train(is_train)
        with torch.no_grad():
            out_m1 = m1(
                x_endo,
                x_exo=x_exo,
                revin_mu=mu,
                revin_sigma=sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                regime_stats=regime_stats,
            )
            out_m3 = m3(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=mu,
                revin_sigma=sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                regime_stats=regime_stats,
            )
        assert torch.equal(out_m3, out_m1), (
            f"Expected exact M3==M1 equivalence with upgrades ({decoding_mode}, train={is_train}): "
            f"max diff={(out_m3 - out_m1).abs().max().item()}"
        )


@pytest.mark.parametrize("mode", ["M0", "M1", "M2", "M3"])
def test_d1_recursive_rollout_stability_and_extreme_stress(mode: str) -> None:
    torch.manual_seed(31)
    bsz, seq_len, horizon = 3, 96, 7
    d_endo, d_exo, d_text = 3, 19, 17

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode=mode,  # type: ignore[arg-type]
        dropout=0.1,
        decoding_mode="recursive",
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
        rollout_step_clip=6.0,
    )
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = Stage1QuantileHuberLoss()

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo) if mode in ("M1", "M2", "M3") else None
    x_text = torch.randn(bsz, seq_len, d_text) if mode in ("M2", "M3") else None
    mu = torch.zeros(bsz)
    sigma = torch.ones(bsz) * 0.02
    gjr_cum_sigma = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon) * sigma.view(
        bsz, 1
    )
    regime_stats = torch.randn(bsz, 4)
    y = torch.randn(bsz, horizon) * 0.03

    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        preds = model(
            x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=mu,
            revin_sigma=sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
        )
        assert preds.shape == (bsz, horizon, len(STAGE1_QUANTILES))
        assert torch.isfinite(preds).all()
        loss, _ = criterion(preds, y)
        assert torch.isfinite(loss)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"None grad for {name} in mode={mode}"
                assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name} in mode={mode}"
        optimizer.step()

    # Extreme +/-500.0 input stress test (both forward and backward)
    signs = torch.where(torch.randn(bsz, seq_len, d_endo) >= 0, 500.0, -500.0)
    x_endo_extreme = signs
    x_exo_extreme = (
        torch.where(torch.randn(bsz, seq_len, d_exo) >= 0, 500.0, -500.0)
        if mode in ("M1", "M2", "M3")
        else None
    )
    x_text_extreme = (
        torch.where(torch.randn(bsz, seq_len, d_text) >= 0, 500.0, -500.0)
        if mode in ("M2", "M3")
        else None
    )
    regime_extreme = torch.tensor(
        [[-12.0, -10.0, -500.0, -500.0], [12.0, 10.0, 500.0, 500.0], [0.0, 0.0, 500.0, -500.0]],
        dtype=torch.float32,
    )

    optimizer.zero_grad(set_to_none=True)
    preds_ext = model(
        x_endo_extreme,
        x_exo=x_exo_extreme,
        x_text=x_text_extreme,
        revin_mu=mu,
        revin_sigma=sigma,
        gjr_cum_sigma=gjr_cum_sigma,
        regime_stats=regime_extreme,
    )
    assert torch.isfinite(preds_ext).all()
    loss_ext, _ = criterion(preds_ext, y)
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"None grad on extreme stress for {name} ({mode})"
            assert torch.isfinite(param.grad).all(), (
                f"Non-finite grad on extreme stress for {name} ({mode})"
            )


def test_panel_fallback_and_late_fusion_compatibility() -> None:
    torch.manual_seed(53)
    b_dates, n_assets, seq_len, horizon = 2, 3, 96, 7
    d_endo, d_exo, d_text = 3, 19, 17

    backbone = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M1",
        dropout=0.0,
        vix_exo_idx=99,  # intentionally >= d_exo to test 0.0 fallback
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
    )
    backbone.eval()

    x_endo = torch.randn(b_dates, n_assets, seq_len, d_endo)
    x_exo = torch.randn(b_dates, n_assets, seq_len, d_exo)
    mu = torch.randn(b_dates, n_assets) * 0.01
    sigma = torch.rand(b_dates, n_assets) * 0.03 + 0.01
    gjr = torch.rand(b_dates, n_assets, horizon) * 0.05 + 0.01
    regime = torch.randn(b_dates, n_assets, 4)

    with torch.no_grad():
        out_panel = backbone.forward_panel(
            x_endo,
            x_exo=x_exo,
            revin_mu=mu,
            revin_sigma=sigma,
            gjr_cum_sigma=gjr,
            regime_stats=regime,
        )
        out_fallback = backbone.forward_panel(
            x_endo,
            x_exo=x_exo,
            revin_mu=mu,
            revin_sigma=sigma,
        )
    assert out_panel.shape == (b_dates, n_assets, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_panel).all()
    assert torch.isfinite(out_fallback).all()

    # Late fusion wrapper calls _forward_raw(x_endo, x_exo=x_exo) with revin_mu/sigma=None
    wrapper = TimeMMDLateFusionWrapper(
        backbone=backbone,
        seq_len=seq_len,
        horizon=horizon,
        d_text=d_text,
        hidden_dim=32,
        dropout=0.0,
    )
    wrapper.eval()
    x_text_b = torch.randn(2, seq_len, d_text)
    with torch.no_grad():
        out_late = wrapper(
            x_endo[0, :2],
            x_exo=x_exo[0, :2],
            x_text=x_text_b,
            revin_mu=mu[0, :2],
            revin_sigma=sigma[0, :2],
        )
    assert out_late.shape == (2, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_late).all()
