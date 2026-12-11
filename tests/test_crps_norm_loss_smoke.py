"""Sprint 4.8 smoke tests for ScaleNormalizedTrapezoidalCRPSLoss and trapezoidal weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.stage1_scoring import trapezoidal_crps
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    Stage1QuantileHuberLoss,
    trapezoidal_quantile_weights,
)

pytestmark = pytest.mark.smoke


def test_trapezoidal_weights_and_crps_exact_equivalence() -> None:
    """Exact equivalence between unsmoothed unit-scale CRPS loss and stage1_scoring.trapezoidal_crps."""
    torch.manual_seed(4801)
    b, n, h, q = 5, 4, 6, len(STAGE1_QUANTILES)
    pred = torch.randn(b, n, h, q, dtype=torch.float64) * 0.03
    target = torch.randn(b, n, h, dtype=torch.float64) * 0.02
    valid_mask = torch.tensor(
        [
            [True, True, False, True],
            [True, False, True, True],
            [False, True, True, True],
            [True, True, True, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    ones_sigma = torch.ones_like(target)

    loss_fn = ScaleNormalizedTrapezoidalCRPSLoss(
        quantiles=STAGE1_QUANTILES,
        lambda_cross=0.0,
        use_huber=False,
    )
    loss_ones, metrics_ones = loss_fn(
        pred, target, valid_mask=valid_mask, scale_sigma=ones_sigma
    )
    loss_none, _ = loss_fn(pred, target, valid_mask=valid_mask, scale_sigma=None)

    crps_np = trapezoidal_crps(pred.numpy(), target.numpy(), quantiles=STAGE1_QUANTILES)  # [B, N, H]
    mask_np = valid_mask.numpy()
    expected = float(crps_np[mask_np].mean())

    assert float(loss_ones.item()) == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert float(loss_none.item()) == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert metrics_ones["l_total"] == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert metrics_ones["l_huber"] == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert metrics_ones["l_cross"] == 0.0

    # Also check Q=1, Q=2, and 3D [B, H, Q] inputs.
    for custom_q in ((0.5,), (0.1, 0.9), (0.05, 0.25, 0.5, 0.8)):
        w = trapezoidal_quantile_weights(custom_q)
        assert sum(w) == pytest.approx(2.0, abs=1e-12)
        p3 = torch.randn(3, 5, len(custom_q), dtype=torch.float64)
        y3 = torch.randn(3, 5, dtype=torch.float64)
        l3, _ = ScaleNormalizedTrapezoidalCRPSLoss(quantiles=custom_q, use_huber=False)(
            p3, y3, scale_sigma=torch.ones_like(y3)
        )
        expected3 = float(trapezoidal_crps(p3.numpy(), y3.numpy(), quantiles=custom_q).mean())
        assert float(l3.item()) == pytest.approx(expected3, rel=1e-12, abs=1e-14)


def test_trapezoidal_weights_validation() -> None:
    """Validate strict quantile ordering and parameter bounds."""
    with pytest.raises(ValueError, match="strictly increasing"):
        trapezoidal_quantile_weights((0.25, 0.25, 0.75))
    with pytest.raises(ValueError, match="strictly increasing"):
        trapezoidal_quantile_weights((0.5, 0.25))
    with pytest.raises(ValueError, match="tail_weight"):
        trapezoidal_quantile_weights(tail_weight=-0.1)
    with pytest.raises(ValueError, match="tail_tau_max"):
        trapezoidal_quantile_weights(tail_tau_max=1.0)
    with pytest.raises(ValueError, match="delta"):
        ScaleNormalizedTrapezoidalCRPSLoss(delta=0.0)
    with pytest.raises(ValueError, match="lambda_cross"):
        ScaleNormalizedTrapezoidalCRPSLoss(lambda_cross=-1.0)
    with pytest.raises(ValueError, match="sigma_floor"):
        ScaleNormalizedTrapezoidalCRPSLoss(sigma_floor=0.0)


def test_scale_normalized_crps_horizon_and_regime_gradient_balance() -> None:
    """Horizon h=1 vs h=10 and low-sigma vs high-sigma regimes produce balanced gradient norms."""
    torch.manual_seed(4802)
    b, n, h, q = 6, 4, 10, len(STAGE1_QUANTILES)

    # Identical standardized innovation/forecast across horizons & tickers, scaled by sqrt(h) * sigma_regime.
    z_base = torch.randn(b, 1, 1, q, dtype=torch.float32) * 0.8
    eps_base = torch.randn(b, 1, 1, dtype=torch.float32)
    horizons = torch.arange(1, h + 1, dtype=torch.float32).sqrt().view(1, 1, h)
    # Mix low-sigma (0.002) and high-sigma (0.05) tickers across the panel (25x regime ratio).
    regime_sigma = torch.tensor([0.002, 0.005, 0.02, 0.05], dtype=torch.float32).view(1, n, 1)
    scale_sigma = (regime_sigma * horizons).expand(b, n, h).clone().detach()

    # 1) Normalized-head parameterization pred = scale_sigma * z:
    #    Unnormalized loss gives sqrt(10)x larger grad at h=10 vs h=1 and 25x larger grad on high-vol;
    #    ScaleNormalizedTrapezoidalCRPSLoss gives exact 1:1 balanced gradients across h and regimes.
    z_norm = z_base.expand(b, n, h, q).clone().detach().requires_grad_(True)
    y = (scale_sigma * eps_base.expand(b, n, h)).clone()
    pred_scaled = scale_sigma.unsqueeze(-1) * z_norm

    crps_loss_fn = ScaleNormalizedTrapezoidalCRPSLoss(delta=1e-3, use_huber=True)
    loss_norm, _ = crps_loss_fn(pred_scaled, y, scale_sigma=scale_sigma)
    loss_norm.backward()

    assert z_norm.grad is not None
    grad_h1 = z_norm.grad[:, :, 0, :].norm().item()
    grad_h10 = z_norm.grad[:, :, 9, :].norm().item()
    assert grad_h10 / grad_h1 == pytest.approx(1.0, rel=1e-5)

    grad_low_vol = z_norm.grad[:, 0, :, :].norm().item()
    grad_high_vol = z_norm.grad[:, 3, :, :].norm().item()
    assert grad_high_vol / grad_low_vol == pytest.approx(1.0, rel=1e-5)

    # Verify scale_sigma receives zero gradient from loss division when pred does not depend on scale_sigma.
    pred_direct = (scale_sigma.unsqueeze(-1) * z_base.expand(b, n, h, q)).clone().requires_grad_(True)
    sigma_probe = scale_sigma.clone().requires_grad_(True)
    loss_direct, _ = crps_loss_fn(pred_direct, y, scale_sigma=sigma_probe)
    loss_direct.backward()
    assert sigma_probe.grad is None

    # Compare against unnormalized Stage1QuantileHuberLoss on same pred = sigma * z:
    z_unnorm = z_base.expand(b, n, h, q).clone().detach().requires_grad_(True)
    pred_unnorm = scale_sigma.unsqueeze(-1) * z_unnorm
    loss_unnorm, _ = Stage1QuantileHuberLoss(lambda_cross=0.0)(pred_unnorm, y)
    loss_unnorm.backward()
    assert z_unnorm.grad is not None
    unnorm_h_ratio = z_unnorm.grad[:, :, 9, :].norm().item() / z_unnorm.grad[:, :, 0, :].norm().item()
    unnorm_v_ratio = z_unnorm.grad[:, 3, :, :].norm().item() / z_unnorm.grad[:, 0, :, :].norm().item()
    assert unnorm_h_ratio > 2.5
    assert unnorm_v_ratio > 15.0

    # 2) Direct scale invariance of normalized loss value & normalized-coordinate gradients (25x rescale).
    scale_factor = 25.0
    p_a = (torch.randn(4, 3, h, q) * 0.01).requires_grad_(True)
    y_a = torch.randn(4, 3, h) * 0.01
    s_a = torch.full((4, 3, h), 0.01)

    p_b = (p_a.detach() * scale_factor).requires_grad_(True)
    y_b = y_a * scale_factor
    s_b = s_a * scale_factor

    la, _ = crps_loss_fn(p_a, y_a, scale_sigma=s_a)
    lb, _ = crps_loss_fn(p_b, y_b, scale_sigma=s_b)
    la.backward()
    lb.backward()
    assert p_a.grad is not None and p_b.grad is not None
    assert float(lb.item()) == pytest.approx(float(la.item()), rel=1e-5)
    assert torch.allclose(p_b.grad * scale_factor, p_a.grad, rtol=1e-5, atol=1e-6)

    # 3) sigma_floor prevents division by zero or NaN on zero/negative scale_sigma.
    s_zero = torch.zeros_like(s_a)
    l_floor, _ = crps_loss_fn(p_a.detach(), y_a, scale_sigma=s_zero)
    assert torch.isfinite(l_floor)


def test_trapezoidal_weights_core_dominance_and_left_tail_boost() -> None:
    """Core {0.25, 0.50, 0.75} carry dominant weight vs equal-pinball; tail_weight boosts left tail."""
    w_base = trapezoidal_quantile_weights(STAGE1_QUANTILES, tail_weight=0.0)
    assert sum(w_base) == pytest.approx(2.0, abs=1e-12)

    core_indices = [STAGE1_QUANTILES.index(q_lvl) for q_lvl in (0.25, 0.50, 0.75)]
    core_share = sum(w_base[idx] for idx in core_indices) / sum(w_base)
    equal_pinball_core_share = 3.0 / len(STAGE1_QUANTILES)
    assert core_share == pytest.approx(0.65, abs=1e-12)
    assert core_share > 3.0 * equal_pinball_core_share

    tail_weight = 0.6
    tail_tau_max = 0.05
    w_boosted = trapezoidal_quantile_weights(
        STAGE1_QUANTILES,
        tail_weight=tail_weight,
        tail_tau_max=tail_tau_max,
    )
    assert sum(w_boosted) == pytest.approx(2.0 + tail_weight, abs=1e-12)

    tail_indices = [idx for idx, tau in enumerate(STAGE1_QUANTILES) if tau <= tail_tau_max]
    n_tail = len(tail_indices)
    assert n_tail == 6
    for idx, tau in enumerate(STAGE1_QUANTILES):
        if tau <= tail_tau_max:
            assert w_boosted[idx] == pytest.approx(w_base[idx] + tail_weight / n_tail, abs=1e-12)
        else:
            assert w_boosted[idx] == pytest.approx(w_base[idx], abs=1e-12)

    # Verify tail_weight > 0 amplifies left-tail gradient without changing right-tail gradient.
    pred_base = torch.linspace(-0.04, 0.04, len(STAGE1_QUANTILES)).view(1, 1, len(STAGE1_QUANTILES))
    target = torch.zeros(1, 1)

    p_no_tail = pred_base.clone().requires_grad_(True)
    l0, _ = ScaleNormalizedTrapezoidalCRPSLoss(tail_weight=0.0)(p_no_tail, target)
    l0.backward()

    p_with_tail = pred_base.clone().requires_grad_(True)
    l1, _ = ScaleNormalizedTrapezoidalCRPSLoss(tail_weight=tail_weight, tail_tau_max=tail_tau_max)(
        p_with_tail, target
    )
    l1.backward()

    assert p_no_tail.grad is not None and p_with_tail.grad is not None
    assert float(l1.item()) > float(l0.item())
    for idx in tail_indices:
        assert abs(float(p_with_tail.grad[0, 0, idx].item())) > abs(
            float(p_no_tail.grad[0, 0, idx].item())
        )
    assert float(p_with_tail.grad[0, 0, -1].item()) == pytest.approx(
        float(p_no_tail.grad[0, 0, -1].item()), rel=1e-6
    )


def test_stage1_loss_backward_compat_and_metric_parity() -> None:
    """Stage1QuantileHuberLoss ignores scale_sigma cleanly and matches CRPS metric dict keys."""
    torch.manual_seed(4804)
    b, n, h, q = 3, 2, 4, len(STAGE1_QUANTILES)
    pred = torch.randn(b, n, h, q, dtype=torch.float32) * 0.02
    target = torch.randn(b, n, h, dtype=torch.float32) * 0.02
    valid_mask = torch.tensor([[True, False], [True, True], [False, True]], dtype=torch.bool)
    scale_sigma = torch.full((b, n, h), 0.015, dtype=torch.float32)

    huber_loss_fn = Stage1QuantileHuberLoss()
    l_no_sigma, m_no_sigma = huber_loss_fn(pred, target, valid_mask=valid_mask)
    l_with_sigma, m_with_sigma = huber_loss_fn(
        pred, target, valid_mask=valid_mask, scale_sigma=scale_sigma
    )
    assert torch.equal(l_no_sigma, l_with_sigma)
    assert m_no_sigma == m_with_sigma

    crps_loss_fn = ScaleNormalizedTrapezoidalCRPSLoss(lambda_cross=0.05)
    l_crps, m_crps = crps_loss_fn(pred, target, valid_mask=valid_mask, scale_sigma=scale_sigma)
    assert torch.isfinite(l_crps)
    assert set(m_crps.keys()) == set(m_no_sigma.keys())
    assert set(m_crps.keys()) == {"l_total", "l_huber", "l_cross", "crossing_rate"}
    assert m_crps["crossing_rate"] == pytest.approx(m_no_sigma["crossing_rate"], abs=1e-7)
    assert m_crps["l_total"] == pytest.approx(
        m_crps["l_huber"] + 0.05 * m_crps["l_cross"], rel=1e-6
    )

    # Normalized non-crossing penalty is invariant under positive rescaling of (pred, scale_sigma).
    _, m_crps_scaled = crps_loss_fn(
        pred * 10.0, target * 10.0, valid_mask=valid_mask, scale_sigma=scale_sigma * 10.0
    )
    assert m_crps_scaled["l_cross"] == pytest.approx(m_crps["l_cross"], rel=1e-5)

    # Check numpy sanity helper import usage cleanly.
    assert np.isfinite(m_crps["l_total"])
