"""TSLib architecture parity smoke tests for DLinearQR, PatchTSTQR, and iTransformerQR."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    _channel_instance_norm,
    _Transpose,
    iTransformerQR,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)


def _assert_all_grads_finite_nonzero(model: nn.Module) -> None:
    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing, f"Parameters missing gradients: {missing}"
    grad_norms = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0, "No trainable parameters found"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert sum(grad_norms) > 0.0, "All parameter gradients are zero"


@pytest.mark.smoke
def test_dlinear_qr_tslib_parameter_budget_init_and_individual() -> None:
    torch.manual_seed(11)
    seq_len, horizon, d_endo, d_exo = 96, 10, 3, 19
    total_channels = d_endo + d_exo

    shared_model = DLinearQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        individual=False,
    )
    param_count = sum(p.numel() for p in shared_model.parameters())
    assert param_count < 50_000
    assert param_count < 30_000
    assert param_count == 29_123

    assert isinstance(shared_model.linear_seasonal, nn.Linear)
    assert isinstance(shared_model.linear_trend, nn.Linear)
    expected_w = torch.full_like(shared_model.linear_seasonal.weight, 1.0 / seq_len)
    assert torch.allclose(shared_model.linear_seasonal.weight, expected_w)
    assert torch.allclose(shared_model.linear_trend.weight, expected_w)
    assert torch.allclose(shared_model.linear_seasonal.bias, torch.zeros_like(shared_model.linear_seasonal.bias))
    assert torch.allclose(shared_model.linear_trend.bias, torch.zeros_like(shared_model.linear_trend.bias))
    assert torch.allclose(
        shared_model.channel_agg.weight,
        torch.full_like(shared_model.channel_agg.weight, 1.0 / total_channels),
    )
    assert torch.allclose(shared_model.channel_agg.bias, torch.zeros_like(shared_model.channel_agg.bias))

    # individual=True per-channel linear heads + 1-batch forward/backward smoke
    indiv_model = DLinearQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        individual=True,
    )
    assert isinstance(indiv_model.linear_seasonal, nn.ModuleList)
    assert isinstance(indiv_model.linear_trend, nn.ModuleList)
    assert len(indiv_model.linear_seasonal) == total_channels
    assert len(indiv_model.linear_trend) == total_channels
    for s_layer, t_layer in zip(indiv_model.linear_seasonal, indiv_model.linear_trend, strict=True):
        assert isinstance(s_layer, nn.Linear)
        assert isinstance(t_layer, nn.Linear)
        assert torch.allclose(s_layer.weight, torch.full_like(s_layer.weight, 1.0 / seq_len))
        assert torch.allclose(t_layer.weight, torch.full_like(t_layer.weight, 1.0 / seq_len))
        assert torch.allclose(s_layer.bias, torch.zeros_like(s_layer.bias))
        assert torch.allclose(t_layer.bias, torch.zeros_like(t_layer.bias))

    bsz = 2
    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    indiv_model.train()
    out = indiv_model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    assert out.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, _ = criterion(out, y)
    assert torch.isfinite(loss)
    indiv_model.zero_grad(set_to_none=True)
    loss.backward()
    _assert_all_grads_finite_nonzero(indiv_model)


@pytest.mark.smoke
@pytest.mark.parametrize("model_kind", ["patchtst", "patchtst_timemmd", "itransformer", "dlinear"])
def test_extreme_exo_outlier_stability_and_eval_noncrossing(model_kind: str) -> None:
    torch.manual_seed(42)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17

    if model_kind == "patchtst":
        model: nn.Module = PatchTSTQR(seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo)
    elif model_kind == "patchtst_timemmd":
        backbone = PatchTSTQR(seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo)
        model = TimeMMDLateFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
        )
    elif model_kind == "itransformer":
        model = iTransformerQR(seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo)
    else:
        model = DLinearQR(seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo)

    x_endo = torch.randn(bsz, seq_len, d_endo) * 0.5
    x_exo = torch.randn(bsz, seq_len, d_exo) * 0.5
    # Inject extreme +/-500.0 shocks across exogenous channels
    x_exo[0, 10, 0] = 500.0
    x_exo[0, 55, 7] = -500.0
    x_exo[1, 3, -1] = 500.0
    x_exo[1, -1, 12] = -500.0
    x_text = torch.randn(bsz, seq_len, d_text) if model_kind == "patchtst_timemmd" else None
    mu = torch.tensor([0.001, -0.002], dtype=torch.float32)
    sigma = torch.tensor([0.02, 0.03], dtype=torch.float32)
    y = torch.randn(bsz, horizon) * 0.02

    model.train()
    out_train = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert out_train.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_train).all()

    criterion = Stage1QuantileHuberLoss()
    loss, metrics = criterion(out_train, y)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())

    model.zero_grad(set_to_none=True)
    loss.backward()
    _assert_all_grads_finite_nonzero(model)

    model.eval()
    with torch.no_grad():
        out_eval = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert torch.isfinite(out_eval).all()
    assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
    assert float(non_crossing_penalty_general(out_eval)) == 0.0


@pytest.mark.smoke
def test_patchtst_and_itransformer_tslib_architecture_and_instance_norm() -> None:
    patchtst = PatchTSTQR(seq_len=96, horizon=10, d_endo=3, d_exo=19)
    assert patchtst.use_instance_norm is True
    assert patchtst.encoder.enable_nested_tensor is False
    assert all(layer.norm_first is True for layer in patchtst.encoder.layers)
    assert isinstance(patchtst.encoder.norm, nn.Sequential)
    assert len(patchtst.encoder.norm) == 3
    assert isinstance(patchtst.encoder.norm[0], _Transpose)
    assert isinstance(patchtst.encoder.norm[1], nn.BatchNorm1d)
    assert isinstance(patchtst.encoder.norm[2], _Transpose)
    assert patchtst.encoder.norm[1].track_running_stats is True

    itransformer = iTransformerQR(seq_len=96, horizon=10, d_endo=3, d_exo=19)
    assert itransformer.use_instance_norm is True
    assert itransformer.encoder.enable_nested_tensor is False
    assert all(layer.norm_first is True for layer in itransformer.encoder.layers)
    assert isinstance(itransformer.encoder.norm, nn.LayerNorm)

    # _channel_instance_norm normalizes each [B, L, C] channel along time and preserves half dtype
    x_fp16 = torch.randn(2, 96, 22, dtype=torch.float16) * 50.0 + 100.0
    normed_fp16 = _channel_instance_norm(x_fp16)
    assert normed_fp16.dtype == torch.float16
    assert torch.isfinite(normed_fp16).all()
    assert torch.allclose(normed_fp16.float().mean(dim=1), torch.zeros(2, 22), atol=1e-2)
    assert torch.allclose(normed_fp16.float().std(dim=1, unbiased=False), torch.ones(2, 22), atol=1e-2)
