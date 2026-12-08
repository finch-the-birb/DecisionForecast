"""Unit and smoke tests for Sprint 4.15 ScaleNormalizedCRPSWinklerLoss."""

from __future__ import annotations

import math

import pytest
import torch

from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedCRPSWinklerLoss,
    ScaleNormalizedTrapezoidalCRPSLoss,
)

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("shape", [(4, 10), (3, 5, 10)])
@pytest.mark.parametrize("use_huber", [True, False])
def test_exact_equivalence_with_trapezoidal_crps(
    shape: tuple[int, ...],
    use_huber: bool,
) -> None:
    """With lambda_winkler=0 and lambda_sym_tail=0, matches ScaleNormalizedTrapezoidalCRPSLoss."""
    gen = torch.Generator().manual_seed(1234)
    n_q = len(STAGE1_QUANTILES)
    pred = torch.randn((*shape, n_q), generator=gen, dtype=torch.float32) * 0.05
    target = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05
    scale_sigma = torch.rand(shape, generator=gen, dtype=torch.float32) * 0.04 + 0.01
    valid_mask = torch.ones(shape[:-1], dtype=torch.bool)
    valid_mask[..., 0] = False

    ref_loss = ScaleNormalizedTrapezoidalCRPSLoss(
        quantiles=STAGE1_QUANTILES,
        delta=1e-3,
        lambda_cross=0.05,
        scale_cross_by_delta_tau=True,
        tail_weight=0.0,
        sigma_floor=1e-4,
        use_huber=use_huber,
    )
    new_loss = ScaleNormalizedCRPSWinklerLoss(
        quantiles=STAGE1_QUANTILES,
        delta=1e-3,
        alpha_interval=0.10,
        lambda_winkler=0.0,
        lambda_sym_tail=0.0,
        lambda_cross=0.05,
        scale_cross_by_delta_tau=True,
        sigma_floor=1e-4,
        use_huber=use_huber,
    )

    ref_total, ref_metrics = ref_loss(
        pred,
        target,
        valid_mask=valid_mask,
        scale_sigma=scale_sigma,
    )
    new_total, new_metrics = new_loss(
        pred,
        target,
        valid_mask=valid_mask,
        scale_sigma=scale_sigma,
        center_mu=torch.zeros_like(target),
    )

    assert torch.allclose(new_total, ref_total, atol=1e-6, rtol=1e-6)
    assert math.isclose(new_metrics["crps_norm"], ref_metrics["l_huber"], abs_tol=1e-6)
    assert math.isclose(new_metrics["crossing_penalty"], ref_metrics["l_cross"], abs_tol=1e-6)
    assert math.isclose(new_metrics["loss_total"], ref_metrics["l_total"], abs_tol=1e-6)


@pytest.mark.parametrize("use_huber", [False, True])
@pytest.mark.parametrize("dist_name", ["normal", "student_t5"])
def test_monte_carlo_properness(use_huber: bool, dist_name: str) -> None:
    """True conditional quantiles strictly minimize expected CRPS + Winkler + sym_tail loss."""
    torch.manual_seed(42)
    n_mc = 20_000
    sigma = 0.025
    taus = torch.tensor(STAGE1_QUANTILES, dtype=torch.float64)

    if dist_name == "normal":
        dist = torch.distributions.Normal(0.0, sigma)
        draws = dist.sample((n_mc, 1)).to(dtype=torch.float64)
        true_q = dist.icdf(taus)
    else:
        df = 5.0
        # Unit-variance Student-t(df=5) scaled by sigma: scale = sigma * sqrt((df - 2) / df)
        t_scale = sigma * math.sqrt((df - 2.0) / df)
        dist_t = torch.distributions.StudentT(df=df, loc=0.0, scale=t_scale)
        draws = dist_t.sample((n_mc, 1)).to(dtype=torch.float64)
        # Compute high-precision empirical quantiles from a large independent reference sample
        # (PyTorch StudentT does not implement icdf).
        ref_draws = dist_t.sample((200_000,)).to(dtype=torch.float64)
        true_q = torch.quantile(ref_draws, taus)

    loss_fn = ScaleNormalizedCRPSWinklerLoss(
        quantiles=STAGE1_QUANTILES,
        delta=1e-3,
        alpha_interval=0.10,
        lambda_winkler=0.10,
        lambda_sym_tail=0.25,
        lambda_cross=0.0,
        use_huber=use_huber,
    )
    sigma_tensor = torch.full_like(draws, sigma)

    def _eval(q_vec: torch.Tensor) -> float:
        pred = q_vec.view(1, 1, -1).expand(n_mc, 1, -1)
        val, _ = loss_fn(pred, draws, scale_sigma=sigma_tensor)
        return float(val.item())

    loss_true = _eval(true_q)
    loss_over = _eval(true_q * 1.35)
    loss_under = _eval(true_q * 0.70)
    loss_shifted = _eval(true_q + 0.35 * sigma)

    assert loss_true < loss_over, f"{dist_name} (huber={use_huber}): {loss_true} >= {loss_over}"
    assert loss_true < loss_under, f"{dist_name} (huber={use_huber}): {loss_true} >= {loss_under}"
    assert loss_true < loss_shifted, (
        f"{dist_name} (huber={use_huber}): {loss_true} >= {loss_shifted}"
    )


def test_symmetric_two_tail_weight_parity_and_interval_indices() -> None:
    """Verify v_2(0.05) == v_2(0.95), v_2(0.50) == 0.0, and centered interval knot indices."""
    loss_fn = ScaleNormalizedCRPSWinklerLoss(
        quantiles=STAGE1_QUANTILES,
        alpha_interval=0.10,
        lambda_winkler=0.05,
        lambda_sym_tail=0.25,
    )

    idx_05 = STAGE1_QUANTILES.index(0.05)
    idx_50 = STAGE1_QUANTILES.index(0.50)
    idx_95 = STAGE1_QUANTILES.index(0.95)

    assert loss_fn.idx_low == idx_05
    assert loss_fn.idx_high == idx_95
    assert math.isclose(loss_fn.v_sym_tail[idx_05], loss_fn.v_sym_tail[idx_95], abs_tol=1e-12)
    assert math.isclose(loss_fn.v_sym_tail[idx_05], 0.81, abs_tol=1e-12)
    assert math.isclose(loss_fn.v_sym_tail[idx_50], 0.0, abs_tol=1e-12)
    assert math.isclose(loss_fn.w_sym_tail[idx_50], 0.0, abs_tol=1e-12)


def test_finite_gradients_masked_nan_inf_all_masked_and_bf16_autocast() -> None:
    """Verify finite gradients under masked NaN/Inf, all-masked batches, and bfloat16 autocast."""
    torch.manual_seed(7)
    n_q = len(STAGE1_QUANTILES)
    loss_fn = ScaleNormalizedCRPSWinklerLoss(
        quantiles=STAGE1_QUANTILES,
        alpha_interval=0.10,
        lambda_winkler=0.05,
        lambda_sym_tail=0.25,
        lambda_cross=0.05,
    )

    # 1. Masked NaN/Inf in target, pred, and scale_sigma
    pred = (torch.randn(4, 10, n_q) * 0.05).requires_grad_(True)
    target = torch.randn(4, 10) * 0.05
    scale_sigma = torch.rand(4, 10) * 0.03 + 0.01
    valid_mask = torch.tensor([True, False, True, True], dtype=torch.bool)

    target[1, :] = float("nan")
    target[2, 3] = float("inf")
    scale_sigma[1, :] = float("nan")
    scale_sigma[2, 3] = float("inf")

    loss, metrics = loss_fn(pred, target, valid_mask=valid_mask, scale_sigma=scale_sigma)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert torch.all(pred.grad[1] == 0.0)
    assert torch.all(pred.grad[2, 3] == 0.0)

    # 2. All-masked batch safety
    pred_all = (torch.randn(2, 10, n_q) * 0.05).requires_grad_(True)
    target_all = torch.full((2, 10), float("nan"))
    mask_all = torch.zeros(2, dtype=torch.bool)
    loss_zero, metrics_zero = loss_fn(pred_all, target_all, valid_mask=mask_all)
    assert float(loss_zero.item()) == 0.0
    assert metrics_zero == {
        "crps_norm": 0.0,
        "winkler_norm": 0.0,
        "sym_tail_qwcrps": 0.0,
        "crossing_penalty": 0.0,
        "loss_total": 0.0,
    }
    loss_zero.backward()
    assert pred_all.grad is not None
    assert torch.isfinite(pred_all.grad).all()

    # 3. bfloat16 autocast stability
    pred_bf16 = (torch.randn(3, 10, n_q) * 0.05).requires_grad_(True)
    target_bf16 = torch.randn(3, 10) * 0.05
    sigma_bf16 = torch.rand(3, 10) * 0.03 + 0.01
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf16, metrics_bf16 = loss_fn(
            pred_bf16.to(dtype=torch.bfloat16),
            target_bf16.to(dtype=torch.bfloat16),
            scale_sigma=sigma_bf16.to(dtype=torch.bfloat16),
        )
    assert loss_bf16.dtype == torch.float32
    assert torch.isfinite(loss_bf16)
    assert all(math.isfinite(v) for v in metrics_bf16.values())
    loss_bf16.backward()
    assert pred_bf16.grad is not None
    assert torch.isfinite(pred_bf16.grad).all()
