"""Stage 1 Quantile Huber Loss and generalized non-crossing penalty.

Grounded in:
- [Articles/text/Драфт_отчета_v6.md | Section 3.1-3.3] (Q=15 left-skewed grid,
  Quantile Huber delta=1e-3, non-crossing penalty sum over Q-1 adjacent pairs)
- [models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | page 5 & 8] (Huber smooth pinball loss)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

STAGE1_QUANTILES: tuple[float, ...] = (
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


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    taus = tuple(float(q) for q in quantiles)
    if len(taus) == 0:
        raise ValueError("quantiles must be non-empty")
    for tau in taus:
        if not (0.0 < tau < 1.0):
            raise ValueError(f"Each quantile must lie in (0, 1), got {tau}")
    return taus


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        return values.mean()
    assert valid_mask.shape == values.shape, (
        f"Expected valid_mask shape {tuple(values.shape)}, got {tuple(valid_mask.shape)}"
    )
    mask_f = valid_mask.to(device=values.device).bool().to(dtype=values.dtype)
    return (values * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def quantile_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    *,
    delta: float = 1e-3,
    weights: Sequence[float] | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Asymmetric Quantile Huber loss [Gasthaus_2019 | p. 8; Драфт_отчета_v6 | Sec 3.2].

    rho_{tau, delta}^Huber(u) = |tau - I{u < 0}| * H_delta(u),  u = y - q_hat,
    where H_delta(u) = u^2 / (2 * delta) if |u| <= delta else |u| - delta / 2.

    Supports pred of shape [..., H, Q] and [..., H] against target [..., H].
    """
    if delta <= 0.0:
        raise ValueError(f"delta must be positive, got {delta}")
    if target.ndim < 1:
        raise ValueError(f"target must have at least 1 dim [..., H], got {tuple(target.shape)}")

    taus_tuple = _validate_quantiles(quantiles)
    n_q = len(taus_tuple)

    if pred.ndim == target.ndim:
        assert pred.shape == target.shape, (
            f"Expected pred shape {tuple(target.shape)}, got {tuple(pred.shape)}"
        )
        pred_q = pred.unsqueeze(-1).expand(*target.shape, n_q)  # [..., H, Q]
    elif pred.ndim == target.ndim + 1:
        expected_shape = (*target.shape, n_q)
        assert pred.shape == expected_shape, (
            f"Expected pred shape {expected_shape}, got {tuple(pred.shape)}"
        )
        pred_q = pred  # [..., H, Q]
    else:
        raise ValueError(
            f"Unsupported pred shape {tuple(pred.shape)} for target shape {tuple(target.shape)}"
        )

    u = target.unsqueeze(-1) - pred_q  # [..., H, Q]
    abs_u = u.abs()
    huber = torch.where(
        abs_u <= delta,
        0.5 * (u * u) / delta,
        abs_u - 0.5 * delta,
    )

    view_shape = (*((1,) * target.ndim), n_q)
    taus = pred_q.new_tensor(taus_tuple).view(view_shape)
    asym = torch.abs(taus - (u < 0).to(dtype=pred_q.dtype))
    loss_elem = asym * huber  # [..., H, Q]

    if weights is not None:
        w = pred_q.new_tensor([float(val) for val in weights])
        assert w.shape == (n_q,), f"Expected {n_q} quantile weights, got {tuple(w.shape)}"
        loss_elem = loss_elem * w.view(view_shape)

    per_sample = loss_elem.mean(dim=(-2, -1))  # [...]
    return _masked_mean(per_sample, valid_mask)


def non_crossing_penalty_general(
    pred: torch.Tensor,
    *,
    quantiles: Sequence[float] | None = None,
    scale_by_delta_tau: bool = False,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum of ReLU(q_m - q_{m+1}) over all Q-1 adjacent quantile pairs [Драфт_отчета_v6 | Sec 3.3].

    Args:
        pred: Quantile tensor of shape [..., H, Q].
        quantiles: Optional strictly increasing quantile grid matching ``Q``.
        scale_by_delta_tau: If True and ``quantiles`` is given, weight each adjacent pair
            by normalized spacing ``(tau_{m+1} - tau_m) / max(tau[-1] - tau[0], 1e-8)``.
        valid_mask: Optional boolean mask of shape [...] matching leading dims before H.
    """
    assert pred.ndim >= 2, f"Expected pred [..., H, Q], got {tuple(pred.shape)}"
    if pred.size(-1) < 2:
        return pred.new_zeros(())

    diffs = F.relu(pred[..., :-1] - pred[..., 1:])  # [..., H, Q - 1]
    if scale_by_delta_tau and quantiles is not None:
        taus_tuple = _validate_quantiles(quantiles)
        if len(taus_tuple) != pred.size(-1):
            raise ValueError(
                f"Expected {pred.size(-1)} quantiles for non_crossing_penalty_general, got {len(taus_tuple)}"
            )
        tau = pred.new_tensor(taus_tuple)
        dt = tau[1:] - tau[:-1]
        if torch.any(dt <= 0.0):
            raise ValueError(f"quantiles must be strictly increasing, got {taus_tuple}")
        w = dt / max(float(taus_tuple[-1] - taus_tuple[0]), 1e-8)
        weighted = diffs * w.view(*((1,) * (diffs.ndim - 1)), -1)
        per_sample = weighted.sum(dim=-1).mean(dim=-1)
    else:
        per_sample = diffs.sum(dim=-1).mean(dim=-1)  # [...]
    return _masked_mean(per_sample, valid_mask)


class Stage1QuantileHuberLoss(nn.Module):
    """Combined Stage 1 Quantile Huber loss + generalized non-crossing penalty."""

    def __init__(
        self,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        delta: float = 1e-3,
        lambda_cross: float = 0.05,
        weights: Sequence[float] | None = None,
        scale_cross_by_delta_tau: bool = True,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles)
        if delta <= 0.0:
            raise ValueError(f"delta must be positive, got {delta}")
        if lambda_cross < 0.0:
            raise ValueError(f"lambda_cross must be non-negative, got {lambda_cross}")
        if weights is not None and len(weights) != len(self.quantiles):
            raise ValueError(
                f"Expected {len(self.quantiles)} weights, got {len(weights)}"
            )
        self.delta = float(delta)
        self.lambda_cross = float(lambda_cross)
        self.weights = tuple(float(w) for w in weights) if weights is not None else None
        self.scale_cross_by_delta_tau = bool(scale_cross_by_delta_tau)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_huber = quantile_huber_loss(
            pred,
            target,
            quantiles=self.quantiles,
            delta=self.delta,
            weights=self.weights,
            valid_mask=valid_mask,
        )
        if pred.ndim == target.ndim + 1 and pred.size(-1) >= 2:
            l_cross = non_crossing_penalty_general(
                pred,
                quantiles=self.quantiles,
                scale_by_delta_tau=self.scale_cross_by_delta_tau,
                valid_mask=valid_mask,
            )
            crossed = (pred[..., :-1] > pred[..., 1:]).to(dtype=pred.dtype)  # [..., H, Q - 1]
            per_sample_rate = crossed.mean(dim=(-2, -1))
            crossing_rate = float(_masked_mean(per_sample_rate, valid_mask).detach().item())
        else:
            l_cross = l_huber.new_zeros(())
            crossing_rate = 0.0

        l_total = l_huber + self.lambda_cross * l_cross if self.lambda_cross > 0.0 else l_huber
        metrics = {
            "l_total": float(l_total.detach().item()),
            "l_huber": float(l_huber.detach().item()),
            "l_cross": float(l_cross.detach().item()),
            "crossing_rate": crossing_rate,
        }
        return l_total, metrics
