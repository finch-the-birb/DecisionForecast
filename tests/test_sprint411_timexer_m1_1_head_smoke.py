"""Smoke and invariant tests for Sprint 4.11 linear TimeXerQR head & optional HAR parity."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import TimeXerQR


@pytest.mark.smoke
def test_use_har_features_default_resolution_and_legacy_param_counts() -> None:
    m_linear_default = TimeXerQR(mode="M1", head_type="linear")
    assert m_linear_default.use_har_features is False
    assert m_linear_default.linear_har_proj is None
    n_default = sum(p.numel() for p in m_linear_default.parameters())
    assert n_default == 258_390

    m_linear_explicit_false = TimeXerQR(
        mode="M1", head_type="linear", use_har_features=False
    )
    assert sum(p.numel() for p in m_linear_explicit_false.parameters()) == n_default

    m_linear_sprint47 = TimeXerQR(
        mode="M1",
        head_type="linear",
        use_horizon_scale_head=True,
        use_destat_conditioning=True,
    )
    assert m_linear_sprint47.use_har_features is False
    assert m_linear_sprint47.linear_har_proj is None
    assert sum(p.numel() for p in m_linear_sprint47.parameters()) == 264_404

    m_lowrank = TimeXerQR(mode="M1", head_type="lowrank_resmoe")
    assert m_lowrank.use_har_features is True
    assert m_lowrank.linear_har_proj is None

    with pytest.raises(ValueError, match="d_har"):
        TimeXerQR(mode="M1", head_type="linear", use_har_features=True, d_har=0)


@pytest.mark.smoke
def test_timexer_m1_1_forward_backward_and_eval_only_chernozhukov() -> None:
    torch.manual_seed(411)
    bsz, seq_len, horizon = 4, 60, 10
    d_endo, d_exo = 3, 19

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        head_type="linear",
        exo_embed_mode="tide_gate",
        use_market_gate=True,
        exo_use_variate_emb=True,
        use_destat_conditioning=True,
        use_horizon_scale_head=False,
        use_har_features=False,
        monotonicity_mode="chernozhukov",
        dropout=0.0,
    )
    assert model.use_har_features is False
    assert model.linear_har_proj is None

    # Force descending quantile biases so train-mode raw outputs cross across quantiles
    assert model.head is not None
    with torch.no_grad():
        descending = torch.linspace(1.0, -1.0, len(STAGE1_QUANTILES))
        model.head.weight.mul_(0.01)
        model.head.bias.copy_(descending.repeat(horizon))

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    revin_mu = torch.randn(bsz) * 0.005
    revin_sigma = torch.rand(bsz) * 0.03 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    model.train()
    out_train = model(x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma)
    assert out_train.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_train).all()
    assert float(non_crossing_penalty_general(out_train).detach()) > 0.0

    criterion = Stage1QuantileHuberLoss()
    loss, _ = criterion(out_train, y)
    assert torch.isfinite(loss)

    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    opt.zero_grad(set_to_none=True)
    loss.backward()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
    assert float(model.head.weight.grad.abs().sum()) > 0.0  # type: ignore[union-attr]
    assert float(model.head.bias.grad.abs().sum()) > 0.0  # type: ignore[union-attr]
    assert model.destat_proj is not None
    assert float(model.destat_proj.film_head.weight.grad.abs().sum()) > 0.0  # type: ignore[union-attr]

    # Step 1: once zero-init destat output heads move off 0, all params including trunk get non-zero grads
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss2, _ = criterion(
        model(x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma), y
    )
    loss2.backward()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing grad at step 1 for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad at step 1 for {name}"
        assert float(param.grad.abs().sum()) > 0.0, f"Zero grad at step 1 for {name}"

    # Re-verify train vs eval Chernozhukov consistency at current weights
    model.train()
    with torch.no_grad():
        out_train_cur = model(
            x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma
        )
    model.eval()
    with torch.no_grad():
        out_eval = model(x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma)
    assert out_eval.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
    assert float(non_crossing_penalty_general(out_eval)) == 0.0
    assert torch.allclose(out_eval, torch.sort(out_train_cur, dim=-1).values, atol=1e-6)


@pytest.mark.smoke
@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
def test_timexer_m1_1_har_zero_bias_proj_grads_and_none_safety(
    decoding_mode: str,
) -> None:
    torch.manual_seed(412)
    bsz, seq_len, horizon = 4, 60, 10
    d_endo, d_exo, d_har = 3, 19, 16

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        head_type="linear",
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        exo_embed_mode="tide_gate",
        use_market_gate=True,
        exo_use_variate_emb=True,
        use_destat_conditioning=True,
        use_horizon_scale_head=False,
        use_har_features=True,
        d_har=d_har,
        monotonicity_mode="chernozhukov",
        dropout=0.0,
    )
    assert model.use_har_features is True
    assert isinstance(model.linear_har_proj, nn.Sequential)
    linear_layers = [m for m in model.linear_har_proj if isinstance(m, nn.Linear)]
    assert len(linear_layers) == 2
    assert all(layer.bias is None for layer in linear_layers)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    har_features = torch.randn(bsz, d_har)
    revin_mu = torch.randn(bsz) * 0.005
    revin_sigma = torch.rand(bsz) * 0.03 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    model.train()
    out_har = model(
        x_endo,
        x_exo=x_exo,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        har_features=har_features,
    )
    assert out_har.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_har).all()

    criterion = Stage1QuantileHuberLoss()
    loss, _ = criterion(out_har, y)
    assert torch.isfinite(loss)

    model.zero_grad(set_to_none=True)
    loss.backward()

    for idx, layer in enumerate(linear_layers):
        assert layer.weight.grad is not None, f"Missing grad on linear_har_proj layer {idx}"
        grad_norm = float(layer.weight.grad.detach().norm().item())
        assert math.isfinite(grad_norm) and grad_norm > 0.0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"

    model.eval()
    with torch.no_grad():
        out_none = model(
            x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            har_features=None,
        )
        har_dirty = har_features.clone()
        har_dirty[0, 0] = float("nan")
        har_dirty[1, 1] = float("inf")
        har_dirty[2, 2] = float("-inf")
        out_dirty = model(
            x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            har_features=har_dirty,
        )
    assert out_none.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_none).all()
    assert torch.all(out_none[..., :-1] <= out_none[..., 1:])
    assert torch.isfinite(out_dirty).all()
