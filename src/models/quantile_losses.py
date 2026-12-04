"""Stage 1 Quantile Huber Loss, scale-normalized trapezoidal CRPS, and non-crossing penalty.

Grounded in:
- [Articles/text/Драфт_отчета_v6.md | Section 3.1-3.3] (Q=15 left-skewed grid,
  Quantile Huber delta=1e-3, non-crossing penalty sum over Q-1 adjacent pairs)
- [models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | page 3, 5 & 8 | Eq. (5)]
  (CRPS = int_0^1 2 * pinball_tau d tau; Huber smooth pinball loss)
- [models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | page 4 | Eqs. (4)-(6)]
  (Homoskedastic scale normalization for balanced regime/horizon gradients)
"""

from __future__ import annotations

import math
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


def _validate_quantiles(
    quantiles: Sequence[float],
    *,
    strict: bool = False,
) -> tuple[float, ...]:
    taus = tuple(float(q) for q in quantiles)
    if len(taus) == 0:
        raise ValueError("quantiles must be non-empty")
    for idx, tau in enumerate(taus):
        if not (0.0 < tau < 1.0):
            raise ValueError(f"Each quantile must lie in (0, 1), got {tau}")
        if strict and idx > 0 and tau <= taus[idx - 1]:
            raise ValueError(f"quantiles must be strictly increasing, got {taus}")
    return taus


def trapezoidal_quantile_weights(
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    *,
    tail_weight: float = 0.0,
    tail_tau_max: float = 0.05,
) -> tuple[float, ...]:
    """Composite trapezoidal CRPS weights over ``[0, 1]`` [Gasthaus_2019 | Eq. (5)].

    Matches ``src.evaluation.stage1_scoring.trapezoidal_crps`` using piecewise-constant
    boundary extensions on ``[0, tau_0]`` and ``[tau_{Q-1}, 1]`` multiplied by ``2.0``.
    When ``tail_weight > 0.0``, distributes ``tail_weight`` uniformly across quantiles
    satisfying ``tau <= tail_tau_max``.
    """
    taus = _validate_quantiles(quantiles, strict=True)
    tail_weight_f = float(tail_weight)
    tail_tau_max_f = float(tail_tau_max)
    if not math.isfinite(tail_weight_f) or tail_weight_f < 0.0:
        raise ValueError(f"tail_weight must be finite and >= 0.0, got {tail_weight}")
    if not (0.0 < tail_tau_max_f < 1.0):
        raise ValueError(f"tail_tau_max must lie in (0, 1), got {tail_tau_max}")

    n_q = len(taus)
    if n_q == 1:
        weights = [2.0]
    else:
        weights = []
        for idx in range(n_q):
            if idx == 0:
                w = 2.0 * (taus[0] + 0.5 * (taus[1] - taus[0]))
            elif idx == n_q - 1:
                w = 2.0 * ((1.0 - taus[-1]) + 0.5 * (taus[-1] - taus[-2]))
            else:
                w = taus[idx + 1] - taus[idx - 1]
            weights.append(w)

    if tail_weight_f > 0.0:
        n_tail = sum(1 for tau in taus if tau <= tail_tau_max_f)
        boost = tail_weight_f / max(n_tail, 1)
        weights = [
            w + (boost if tau <= tail_tau_max_f else 0.0)
            for tau, w in zip(taus, weights, strict=True)
        ]

    return tuple(weights)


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


def _compute_crossing_stats(
    pred_for_cross: torch.Tensor,
    target: torch.Tensor,
    *,
    quantiles: tuple[float, ...],
    scale_by_delta_tau: bool,
    valid_mask: torch.Tensor | None,
    compute_penalty: bool,
    ref_tensor: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Compute non-crossing penalty and mean crossing rate for [..., H, Q] predictions."""
    if pred_for_cross.ndim == target.ndim + 1 and pred_for_cross.size(-1) >= 2:
        if compute_penalty:
            l_cross = non_crossing_penalty_general(
                pred_for_cross,
                quantiles=quantiles,
                scale_by_delta_tau=scale_by_delta_tau,
                valid_mask=valid_mask,
            )
        else:
            l_cross = ref_tensor.new_zeros(())
        crossed = (pred_for_cross[..., :-1] > pred_for_cross[..., 1:]).to(dtype=pred_for_cross.dtype)
        per_sample_rate = crossed.mean(dim=(-2, -1))
        crossing_rate = float(_masked_mean(per_sample_rate, valid_mask).detach().item())
        return l_cross, crossing_rate
    return ref_tensor.new_zeros(()), 0.0


def _build_loss_metrics(
    l_total: torch.Tensor,
    l_huber: torch.Tensor,
    l_cross: torch.Tensor,
    crossing_rate: float,
) -> dict[str, float]:
    return {
        "l_total": float(l_total.detach().item()),
        "l_huber": float(l_huber.detach().item()),
        "l_cross": float(l_cross.detach().item()),
        "crossing_rate": crossing_rate,
    }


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
        scale_sigma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute Stage 1 Quantile Huber loss; accepts ``scale_sigma`` for interface parity."""
        del scale_sigma
        l_huber = quantile_huber_loss(
            pred,
            target,
            quantiles=self.quantiles,
            delta=self.delta,
            weights=self.weights,
            valid_mask=valid_mask,
        )
        l_cross, crossing_rate = _compute_crossing_stats(
            pred,
            target,
            quantiles=self.quantiles,
            scale_by_delta_tau=self.scale_cross_by_delta_tau,
            valid_mask=valid_mask,
            compute_penalty=True,
            ref_tensor=l_huber,
        )
        l_total = l_huber + self.lambda_cross * l_cross if self.lambda_cross > 0.0 else l_huber
        return l_total, _build_loss_metrics(l_total, l_huber, l_cross, crossing_rate)


class ScaleNormalizedTrapezoidalCRPSLoss(nn.Module):
    """Scale-normalized trapezoidal CRPS loss [Gasthaus_2019 | Eq. (5); Zhao_2024 | Eqs. (4)-(6)].

    Integrates smooth (or exact) pinball losses across ``[0, 1]`` using composite trapezoidal
    quadrature weights and optionally normalizes residuals by a detached horizon-specific
    volatility scale ``scale_sigma`` so horizons and volatility regimes contribute balanced
    gradients.
    """

    _weights: torch.Tensor
    _taus: torch.Tensor

    def __init__(
        self,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        *,
        delta: float = 1e-3,
        lambda_cross: float = 0.0,
        scale_cross_by_delta_tau: bool = True,
        tail_weight: float = 0.0,
        tail_tau_max: float = 0.05,
        sigma_floor: float = 1e-4,
        use_huber: bool = True,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        delta_f = float(delta)
        lambda_cross_f = float(lambda_cross)
        sigma_floor_f = float(sigma_floor)
        if not math.isfinite(delta_f) or delta_f <= 0.0:
            raise ValueError(f"delta must be finite and positive, got {delta}")
        if not math.isfinite(lambda_cross_f) or lambda_cross_f < 0.0:
            raise ValueError(f"lambda_cross must be finite and non-negative, got {lambda_cross}")
        if not math.isfinite(sigma_floor_f) or sigma_floor_f <= 0.0:
            raise ValueError(f"sigma_floor must be finite and positive, got {sigma_floor}")

        self.weights = trapezoidal_quantile_weights(
            self.quantiles,
            tail_weight=tail_weight,
            tail_tau_max=tail_tau_max,
        )
        self.delta = delta_f
        self.lambda_cross = lambda_cross_f
        self.scale_cross_by_delta_tau = bool(scale_cross_by_delta_tau)
        self.tail_weight = float(tail_weight)
        self.tail_tau_max = float(tail_tau_max)
        self.sigma_floor = sigma_floor_f
        self.use_huber = bool(use_huber)

        self.register_buffer("_weights", torch.tensor(self.weights, dtype=torch.float64))
        self.register_buffer("_taus", torch.tensor(self.quantiles, dtype=torch.float64))

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        scale_sigma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Evaluate scale-normalized trapezoidal CRPS loss and optional non-crossing penalty."""
        if target.ndim < 1:
            raise ValueError(
                f"target must have at least 1 dim [..., H], got {tuple(target.shape)}"
            )
        n_q = len(self.quantiles)
        if pred.ndim == target.ndim:
            if pred.shape != target.shape:
                raise ValueError(
                    f"Expected pred shape {tuple(target.shape)}, got {tuple(pred.shape)}"
                )
            pred_q = pred.unsqueeze(-1).expand(*target.shape, n_q)
        elif pred.ndim == target.ndim + 1:
            expected_shape = (*target.shape, n_q)
            if pred.shape != expected_shape:
                raise ValueError(
                    f"Expected pred shape {expected_shape}, got {tuple(pred.shape)}"
                )
            pred_q = pred
        else:
            raise ValueError(
                f"Unsupported pred shape {tuple(pred.shape)} for target shape {tuple(target.shape)}"
            )

        diff = target.unsqueeze(-1) - pred_q  # [..., H, Q]
        if scale_sigma is not None:
            if scale_sigma.shape != target.shape:
                raise ValueError(
                    f"Expected scale_sigma shape {tuple(target.shape)}, got {tuple(scale_sigma.shape)}"
                )
            denom = (
                scale_sigma.detach()
                .to(device=pred_q.device, dtype=pred_q.dtype)
                .clamp_min(self.sigma_floor)
                .unsqueeze(-1)
            )
            u = diff / denom
            pred_for_cross = pred_q / denom if self.lambda_cross > 0.0 else pred_q
        else:
            u = diff
            pred_for_cross = pred_q

        abs_u = u.abs()
        if self.use_huber:
            huber = torch.where(
                abs_u <= self.delta,
                0.5 * (u * u) / self.delta,
                abs_u - 0.5 * self.delta,
            )
        else:
            huber = abs_u

        view_shape = (*((1,) * target.ndim), n_q)
        taus = self._taus.to(device=pred_q.device, dtype=pred_q.dtype).view(view_shape)
        weights = self._weights.to(device=pred_q.device, dtype=pred_q.dtype).view(view_shape)
        asym = torch.abs(taus - (u < 0).to(dtype=pred_q.dtype))
        crps_per_sample = (asym * huber * weights).sum(dim=-1).mean(dim=-1)  # [...]
        l_huber = _masked_mean(crps_per_sample, valid_mask)

        l_cross, crossing_rate = _compute_crossing_stats(
            pred_for_cross if pred.ndim == target.ndim + 1 else pred,
            target,
            quantiles=self.quantiles,
            scale_by_delta_tau=self.scale_cross_by_delta_tau,
            valid_mask=valid_mask,
            compute_penalty=self.lambda_cross > 0.0,
            ref_tensor=l_huber,
        )
        l_total = l_huber + self.lambda_cross * l_cross if self.lambda_cross > 0.0 else l_huber
        return l_total, _build_loss_metrics(l_total, l_huber, l_cross, crossing_rate)
