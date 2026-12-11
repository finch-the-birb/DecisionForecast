"""Synthetic 1-batch smoke and invariant tests for Stage 1 TimeXer-QR and Quantile Huber Loss."""

from __future__ import annotations

import math

import pytest
import torch

from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
    quantile_huber_loss,
)
from src.models.timexer_qr import TimeXerQR


@pytest.mark.smoke
def test_quantile_huber_loss_exact_and_shapes() -> None:
    assert len(STAGE1_QUANTILES) == 15
    assert STAGE1_QUANTILES == (
        0.005,
        0.01,
        0.015,
        0.025,
        0.035,
        0.05,
        0.075,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.975,
        0.99,
    )

    delta = 0.1
    quantiles = (0.2, 0.8)
    # u = y - q_hat:
    # q0=0.2: y=1.0, q=0.95 -> u=+0.05 (|u|<=delta): 0.2 * 0.5 * 0.05^2 / 0.1 = 0.0025
    # q1=0.8: y=1.0, q=1.50 -> u=-0.50 (|u|>delta): |0.8 - 1| * (0.5 - 0.05) = 0.2 * 0.45 = 0.09
    pred = torch.tensor([[[0.95, 1.50]]], dtype=torch.float32)  # [1, 1, 2]
    target = torch.tensor([[1.0]], dtype=torch.float32)  # [1, 1]
    loss = quantile_huber_loss(pred, target, quantiles=quantiles, delta=delta)
    expected = (0.0025 + 0.09) / 2.0
    assert torch.isclose(loss, torch.tensor(expected, dtype=torch.float32), atol=1e-6)

    # Support [..., H] pred shape as well
    pred_2d = torch.tensor([[0.95]], dtype=torch.float32)  # [1, 1]
    loss_2d = quantile_huber_loss(pred_2d, target, quantiles=(0.2,), delta=delta)
    assert torch.isclose(loss_2d, torch.tensor(0.0025, dtype=torch.float32), atol=1e-6)

    # Weights and valid_mask support on panel [B_dates, N, H, Q]
    pred_panel = torch.tensor(
        [
            [[[0.95, 1.50]], [[10.0, -10.0]]],
            [[[0.95, 1.50]], [[0.95, 1.50]]],
        ],
        dtype=torch.float32,
    )  # [2, 2, 1, 2]
    target_panel = torch.ones(2, 2, 1, dtype=torch.float32)
    valid_mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    masked_loss = quantile_huber_loss(
        pred_panel,
        target_panel,
        quantiles=quantiles,
        delta=delta,
        weights=(2.0, 2.0),
        valid_mask=valid_mask,
    )
    assert torch.isclose(masked_loss, torch.tensor(2.0 * expected, dtype=torch.float32), atol=1e-6)

    all_false = torch.zeros(2, 2, dtype=torch.bool)
    zero_loss = quantile_huber_loss(
        pred_panel, target_panel, quantiles=quantiles, delta=delta, valid_mask=all_false
    )
    assert torch.isfinite(zero_loss) and float(zero_loss) == 0.0


@pytest.mark.smoke
def test_non_crossing_and_stage1_loss_module() -> None:
    # [B=2, H=1, Q=3]
    pred = torch.tensor(
        [
            [[0.8, 0.5, 0.2]],  # crosses: (0.8-0.5) + (0.5-0.2) = 0.6
            [[0.1, 0.2, 0.3]],  # monotone: 0.0
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.zeros(2, 1, dtype=torch.float32)
    mask = torch.tensor([True, False], dtype=torch.bool)

    pen_masked = non_crossing_penalty_general(pred, valid_mask=mask)
    assert torch.isclose(pen_masked, torch.tensor(0.6, dtype=torch.float32), atol=1e-6)

    criterion = Stage1QuantileHuberLoss(quantiles=(0.1, 0.5, 0.9), delta=1e-3, lambda_cross=2.0)
    total, metrics = criterion(pred, target, valid_mask=mask)
    assert set(metrics.keys()) == {"l_total", "l_huber", "l_cross", "crossing_rate"}
    assert math.isclose(metrics["l_total"], metrics["l_huber"] + 2.0 * metrics["l_cross"], rel_tol=1e-5)
    assert math.isclose(metrics["crossing_rate"], 1.0, rel_tol=1e-5)

    total.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[0].abs().sum() > 0.0
    assert pred.grad[1].abs().sum() == 0.0


@pytest.mark.smoke
@pytest.mark.parametrize("mode", ["M0", "M1", "M3"])
def test_timexer_qr_modes_one_batch_smoke(mode: str) -> None:
    torch.manual_seed(0)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode=mode,  # type: ignore[arg-type]
    )
    assert model.n_patches == 11
    model.train()

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo) if mode in ("M1", "M3") else None
    x_text = torch.randn(bsz, seq_len, d_text) if mode == "M3" else None
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.05 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    out = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert out.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, metrics = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())

    model.zero_grad(set_to_none=True)
    loss.backward()

    named_grads = [
        (name, p.grad.detach().norm().item())
        for name, p in model.named_parameters()
        if p.requires_grad
    ]
    assert len(named_grads) > 0
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad), (
        f"Unused parameters with None grad in mode={mode}"
    )
    assert all(math.isfinite(g) for _, g in named_grads)
    assert sum(g for _, g in named_grads) > 0.0


@pytest.mark.smoke
def test_timexer_qr_forward_panel_and_valid_mask() -> None:
    torch.manual_seed(1)
    b_dates, n_assets, seq_len, horizon = 2, 4, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17

    model = TimeXerQR(mode="M3")
    model.train()

    x_endo = torch.randn(b_dates, n_assets, seq_len, d_endo)
    x_exo = torch.randn(b_dates, n_assets, seq_len, d_exo)
    x_text = torch.randn(b_dates, n_assets, seq_len, d_text)
    mu = torch.randn(b_dates, n_assets) * 0.01
    sigma = torch.rand(b_dates, n_assets) * 0.04 + 0.01
    y = torch.randn(b_dates, n_assets, horizon) * 0.02
    valid_mask = torch.tensor(
        [[True, True, False, True], [True, False, True, True]], dtype=torch.bool
    )

    out = model.forward_panel(
        x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma
    )
    assert out.shape == (b_dates, n_assets, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, _ = criterion(out, y, valid_mask=valid_mask)
    assert torch.isfinite(loss)

    model.zero_grad(set_to_none=True)
    loss.backward()
    grad_norms = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0


@pytest.mark.smoke
def test_timexer_qr_diffusion_denormalization_exact() -> None:
    torch.manual_seed(2)
    bsz, seq_len, horizon = 2, 96, 10
    model = TimeXerQR(mode="M0", dropout=0.0)
    model.train()  # disable Chernozhukov sort so raw affine scaling is compared directly

    x_endo = torch.randn(bsz, seq_len, 3)
    mu = torch.tensor([0.002, -0.003], dtype=torch.float32)
    sigma = torch.tensor([0.02, 0.05], dtype=torch.float32)

    q_tilde = model(x_endo, revin_mu=None, revin_sigma=None)
    q_hat = model(x_endo, revin_mu=mu, revin_sigma=sigma)

    for h in range(1, horizon + 1):
        expected_h = h * mu.view(bsz, 1) + math.sqrt(h) * sigma.view(bsz, 1) * q_tilde[:, h - 1, :]
        assert torch.allclose(q_hat[:, h - 1, :], expected_h, atol=1e-6)


@pytest.mark.smoke
def test_timexer_qr_train_vs_eval_chernozhukov_invariant() -> None:
    torch.manual_seed(3)
    bsz, seq_len, horizon = 2, 96, 10
    model = TimeXerQR(mode="M1", dropout=0.0)

    # Force descending quantile biases so raw predictions violate monotonicity
    with torch.no_grad():
        descending = torch.linspace(1.0, -1.0, len(STAGE1_QUANTILES))
        model.head.weight.mul_(0.01)
        model.head.bias.copy_(descending.repeat(horizon))

    x_endo = torch.randn(bsz, seq_len, 3)
    x_exo = torch.randn(bsz, seq_len, 19)
    mu = torch.zeros(bsz)
    sigma = torch.ones(bsz)

    # Train mode: NO sorting -> non-zero l_cross and non-zero gradient wrt l_cross
    model.train()
    out_train = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    l_cross_train = non_crossing_penalty_general(out_train)
    assert float(l_cross_train.detach()) > 0.0

    model.zero_grad(set_to_none=True)
    l_cross_train.backward()
    head_grad = model.head.bias.grad
    assert head_grad is not None and float(head_grad.abs().sum()) > 0.0

    # Eval mode: Chernozhukov torch.sort strictly applied -> monotone quantiles, zero crossing
    model.eval()
    with torch.no_grad():
        out_eval = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
    assert float(non_crossing_penalty_general(out_eval)) == 0.0
    assert torch.allclose(out_eval, torch.sort(out_train.detach(), dim=-1).values, atol=1e-6)
