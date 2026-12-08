"""Stage 1 Quantile Huber Loss, scale-normalized trapezoidal CRPS, and tail-robust direct loss.

Grounded in:
- [Articles/text/Драфт_отчета_v6.md | Section 3.1-3.3] (Q=15 left-skewed grid,
  Quantile Huber delta=1e-3, non-crossing penalty sum over Q-1 adjacent pairs)
- [models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | page 3, 5 & 8 | Eq. (5)]
  (CRPS = int_0^1 2 * pinball_tau d tau; Huber smooth pinball loss)
- [models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | page 4 | Eqs. (4)-(6)]
  (Homoskedastic scale normalization for balanced regime/horizon gradients)
- [models/probabilistic_finance/Gneiting_Ranjan_2011_Quantile_Weighted_CRPS.pdf | page 5 | Eq. (8)]
  (Strictly proper quantile-weighted CRPS with left-tail weight v(tau) = 1 + lambda_left*(1-tau)^p)
- [models/probabilistic_finance/Dimitriadis_Bayer_2019_Joint_VaR_ES.pdf | pages 4, 8, 11 | Eqs. (2.2), (4.4)]
  (Strictly consistent joint (VaR, ES) regression loss with bounded logistic G_2(z) = sigmoid(z))
- [models/probabilistic_finance/Yu_2025_Deep_Neural_ES_Tail_Robustness.pdf | pages 6-7, 9 | Eqs. (2.3), (2.5)-(2.6)]
  (Orthogonal surrogate Z = min(u - v_det, 0) + alpha * v_det with heavy-tail robust Huber ES loss)
- [models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | page 6 | Eq. (6)]
  (Zero-homogeneous FZ0 joint (VaR, ES) scoring function on negative tail domain)
- [models/TSmodels/Chung_2021_Beyond_Pinball_Loss.pdf | pages 6-7 | Eq. (9)]
  (Average quantile calibration regularization)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

ESLossKind = Literal["fz_sigmoid", "huber_es", "fz0", "none"]
_VALID_ES_KINDS: frozenset[str] = frozenset({"fz_sigmoid", "huber_es", "fz0", "none"})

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


def _compute_es_trapezoidal_weights(
    taus: tuple[float, ...],
    es_knot_idx: int,
    alpha_eff: float,
) -> tuple[float, ...]:
    """Analytical composite trapezoidal weights over ``[0, tau_{k_alpha}]`` normalized by ``alpha_eff``."""
    weights = [0.0] * (es_knot_idx + 1)
    weights[0] += taus[0]
    for j in range(es_knot_idx):
        half_dt = 0.5 * (taus[j + 1] - taus[j])
        weights[j] += half_dt
        weights[j + 1] += half_dt
    return tuple(w / alpha_eff for w in weights)


class TailRobustDirectQuantileLoss(nn.Module):
    """Tail-focused strictly proper loss combining qwCRPS and joint (VaR, ES) consistency.

    Grounded in:
    - [Gneiting_Ranjan_2011_Quantile_Weighted_CRPS.pdf | p. 5 | Eq. (8)]
    - [Dimitriadis_Bayer_2019_Joint_VaR_ES.pdf | pp. 4, 8, 11 | Eqs. (2.2), (4.4)]
    - [Yu_2025_Deep_Neural_ES_Tail_Robustness.pdf | pp. 6-7, 9 | Eqs. (2.3), (2.5)-(2.6)]
    - [Patton_Ziegel_Chen_2019_FZ0_ES.pdf | p. 6 | Eq. (6)]
    - [Chung_2021_Beyond_Pinball_Loss.pdf | pp. 6-7 | Eq. (9)]
    """

    _taus: torch.Tensor
    _qw_weights: torch.Tensor
    _es_trap_weights: torch.Tensor

    def __init__(
        self,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        *,
        delta: float = 1e-3,
        lambda_left: float = 3.0,
        p_left: float = 2.0,
        alpha_es: float = 0.05,
        lambda_es: float = 0.05,
        es_kind: ESLossKind = "fz_sigmoid",
        huber_es_tau: float = 1.0,
        fz0_es_floor: float = -1e-2,
        lambda_cross: float = 0.0,
        scale_cross_by_delta_tau: bool = True,
        lambda_cal: float = 0.0,
        sigma_floor: float = 1e-4,
        use_huber: bool = True,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        delta_f = float(delta)
        lambda_left_f = float(lambda_left)
        p_left_f = float(p_left)
        alpha_es_f = float(alpha_es)
        lambda_es_f = float(lambda_es)
        huber_es_tau_f = float(huber_es_tau)
        fz0_es_floor_f = float(fz0_es_floor)
        lambda_cross_f = float(lambda_cross)
        lambda_cal_f = float(lambda_cal)
        sigma_floor_f = float(sigma_floor)

        if not math.isfinite(delta_f) or delta_f <= 0.0:
            raise ValueError(f"delta must be finite and positive, got {delta}")
        if not math.isfinite(lambda_left_f) or lambda_left_f < 0.0:
            raise ValueError(f"lambda_left must be finite and >= 0.0, got {lambda_left}")
        if not math.isfinite(p_left_f) or p_left_f <= 0.0:
            raise ValueError(f"p_left must be finite and positive, got {p_left}")
        if not math.isfinite(alpha_es_f) or not (0.0 < alpha_es_f < 0.5):
            raise ValueError(f"alpha_es must lie in (0, 0.5), got {alpha_es}")
        if not math.isfinite(lambda_es_f) or lambda_es_f < 0.0:
            raise ValueError(f"lambda_es must be finite and >= 0.0, got {lambda_es}")
        if es_kind not in _VALID_ES_KINDS:
            raise ValueError(
                f"es_kind must be one of {sorted(_VALID_ES_KINDS)}, got {es_kind!r}"
            )
        if not math.isfinite(huber_es_tau_f) or huber_es_tau_f <= 0.0:
            raise ValueError(f"huber_es_tau must be finite and positive, got {huber_es_tau}")
        if not math.isfinite(fz0_es_floor_f) or fz0_es_floor_f >= 0.0:
            raise ValueError(f"fz0_es_floor must be finite and < 0.0, got {fz0_es_floor}")
        if not math.isfinite(lambda_cross_f) or lambda_cross_f < 0.0:
            raise ValueError(f"lambda_cross must be finite and >= 0.0, got {lambda_cross}")
        if not math.isfinite(lambda_cal_f) or lambda_cal_f < 0.0:
            raise ValueError(f"lambda_cal must be finite and >= 0.0, got {lambda_cal}")
        if not math.isfinite(sigma_floor_f) or sigma_floor_f <= 0.0:
            raise ValueError(f"sigma_floor must be finite and positive, got {sigma_floor}")

        eligible_knots = [
            idx for idx, tau in enumerate(self.quantiles) if tau <= alpha_es_f + 1e-6
        ]
        if eligible_knots:
            es_knot_idx = min(
                eligible_knots,
                key=lambda idx: abs(self.quantiles[idx] - alpha_es_f),
            )
        else:
            es_knot_idx = 0
        alpha_eff = float(self.quantiles[es_knot_idx])

        w_trap = trapezoidal_quantile_weights(self.quantiles, tail_weight=0.0)
        v_taus = tuple(1.0 + lambda_left_f * ((1.0 - tau) ** p_left_f) for tau in self.quantiles)
        qw_weights = tuple(w * v for w, v in zip(w_trap, v_taus, strict=True))
        es_trap_weights = _compute_es_trapezoidal_weights(
            self.quantiles,
            es_knot_idx=es_knot_idx,
            alpha_eff=alpha_eff,
        )

        self.delta = delta_f
        self.lambda_left = lambda_left_f
        self.p_left = p_left_f
        self.alpha_es = alpha_es_f
        self.lambda_es = lambda_es_f
        self.es_kind: ESLossKind = es_kind
        self.huber_es_tau = huber_es_tau_f
        self.fz0_es_floor = fz0_es_floor_f
        self.lambda_cross = lambda_cross_f
        self.scale_cross_by_delta_tau = bool(scale_cross_by_delta_tau)
        self.lambda_cal = lambda_cal_f
        self.sigma_floor = sigma_floor_f
        self.use_huber = bool(use_huber)
        self.es_knot_idx: int = es_knot_idx
        self.alpha_eff: float = alpha_eff
        self.qw_weights = qw_weights
        self.es_trap_weights = es_trap_weights

        self.register_buffer("_taus", torch.tensor(self.quantiles, dtype=torch.float64))
        self.register_buffer("_qw_weights", torch.tensor(qw_weights, dtype=torch.float64))
        self.register_buffer(
            "_es_trap_weights",
            torch.tensor(es_trap_weights, dtype=torch.float64),
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        scale_sigma: torch.Tensor | None = None,
        center_mu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Evaluate qwCRPS + Joint-(VaR, ES) loss on standardized horizon residuals."""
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
            pred_q = pred.unsqueeze(-1).expand(*target.shape, n_q)  # [..., H, Q]
        elif pred.ndim == target.ndim + 1:
            expected_shape = (*target.shape, n_q)
            if pred.shape != expected_shape:
                raise ValueError(
                    f"Expected pred shape {expected_shape}, got {tuple(pred.shape)}"
                )
            pred_q = pred  # [..., H, Q]
        else:
            raise ValueError(
                f"Unsupported pred shape {tuple(pred.shape)} for target shape {tuple(target.shape)}"
            )

        if scale_sigma is not None and scale_sigma.shape != target.shape:
            raise ValueError(
                f"Expected scale_sigma shape {tuple(target.shape)}, got {tuple(scale_sigma.shape)}"
            )
        if center_mu is not None:
            if center_mu.shape == target.shape:
                center_mu_aligned: torch.Tensor | None = center_mu
            elif (
                center_mu.ndim == target.ndim
                and center_mu.shape[:-1] == target.shape[:-1]
                and center_mu.size(-1) == 1
            ):
                center_mu_aligned = center_mu.expand_as(target)
            else:
                raise ValueError(
                    f"Expected center_mu shape {tuple(target.shape)}, got {tuple(center_mu.shape)}"
                )
        else:
            center_mu_aligned = None

        sample_shape = target.shape[:-1]
        is_horizon_mask = False
        if valid_mask is None:
            elem_mask = torch.ones_like(target, dtype=torch.bool, device=pred_q.device)
            sample_mask: torch.Tensor | None = None
        elif valid_mask.shape == sample_shape:
            sample_mask = valid_mask.to(device=pred_q.device, dtype=torch.bool)
            elem_mask = sample_mask.unsqueeze(-1).expand_as(target)
        elif valid_mask.shape == target.shape:
            is_horizon_mask = True
            sample_mask = None
            elem_mask = valid_mask.to(device=pred_q.device, dtype=torch.bool)
        else:
            raise ValueError(
                f"Expected valid_mask shape {tuple(sample_shape)} or {tuple(target.shape)}, "
                f"got {tuple(valid_mask.shape)}"
            )

        work_dtype = torch.float64 if pred_q.dtype == torch.float64 else torch.float32
        out_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32

        target_w = target.to(device=pred_q.device, dtype=work_dtype)  # [..., H]
        pred_w = pred_q.to(dtype=work_dtype)  # [..., H, Q]
        target_finite = torch.isfinite(target_w)
        active_mask = elem_mask & target_finite  # [..., H]
        has_extra_target_nan = not bool((~elem_mask | target_finite).all())
        use_elem_reduction = is_horizon_mask or has_extra_target_nan

        zero_elem = torch.zeros_like(target_w)
        one_elem = torch.ones_like(target_w)
        target_safe = torch.where(active_mask, target_w, zero_elem)
        pred_safe = torch.where(
            active_mask.unsqueeze(-1) & torch.isfinite(pred_w),
            pred_w,
            torch.zeros_like(pred_w),
        )

        if scale_sigma is not None:
            sigma_w = scale_sigma.detach().to(device=pred_q.device, dtype=work_dtype)
            denom = torch.where(
                active_mask & torch.isfinite(sigma_w),
                sigma_w,
                one_elem,
            ).clamp_min(self.sigma_floor)
        else:
            denom = one_elem

        if center_mu_aligned is not None:
            mu_w = center_mu_aligned.detach().to(device=pred_q.device, dtype=work_dtype)
            loc = torch.where(active_mask & torch.isfinite(mu_w), mu_w, zero_elem)
        else:
            loc = zero_elem

        u = (target_safe - loc) / denom  # [..., H]
        p_tilde = (pred_safe - loc.unsqueeze(-1)) / denom.unsqueeze(-1)  # [..., H, Q]

        # Term 1: Quantile-weighted scale-normalized CRPS [Gneiting_Ranjan_2011 | p. 5 | Eq. (8)]
        r = u.unsqueeze(-1) - p_tilde  # [..., H, Q]
        abs_r = r.abs()
        if self.use_huber:
            huber = torch.where(
                abs_r <= self.delta,
                0.5 * (r * r) / self.delta,
                abs_r - 0.5 * self.delta,
            )
        else:
            huber = abs_r

        view_shape = (*((1,) * target.ndim), n_q)
        taus = self._taus.to(device=pred_q.device, dtype=work_dtype).view(view_shape)
        qw_w = self._qw_weights.to(device=pred_q.device, dtype=work_dtype).view(view_shape)
        asym = torch.abs(taus - (r < 0).to(dtype=work_dtype))
        qwcrps_per_elem = (asym * huber * qw_w).sum(dim=-1)  # [..., H]
        if use_elem_reduction:
            l_qwcrps = _masked_mean(qwcrps_per_elem, active_mask)
        else:
            l_qwcrps = _masked_mean(qwcrps_per_elem.mean(dim=-1), sample_mask)

        # Term 2: Joint (VaR, ES) tail consistency loss [SPEC §3.4]
        if self.es_kind == "none" or self.lambda_es == 0.0:
            l_es = l_qwcrps.new_zeros(())
        else:
            k_alpha = self.es_knot_idx
            alpha_eff = self.alpha_eff
            v_alpha = p_tilde[..., k_alpha]  # [..., H]
            es_w_shape = (*((1,) * target.ndim), k_alpha + 1)
            es_w = self._es_trap_weights.to(device=pred_q.device, dtype=work_dtype).view(
                es_w_shape
            )
            e_alpha_raw = (p_tilde[..., : k_alpha + 1] * es_w).sum(dim=-1)  # [..., H]
            e_alpha = torch.minimum(e_alpha_raw, v_alpha)  # [..., H]

            if self.es_kind == "fz_sigmoid":
                exceed = F.relu(v_alpha - u)
                es_per_elem = (
                    torch.sigmoid(e_alpha) * (e_alpha - v_alpha + exceed / alpha_eff)
                    - F.softplus(e_alpha)
                    + F.softplus(u.clamp(min=-50.0, max=50.0))
                )
            elif self.es_kind == "huber_es":
                v_det = v_alpha.detach()
                z_surrogate = torch.clamp(u - v_det, max=0.0) + alpha_eff * v_det
                r_es = z_surrogate - alpha_eff * e_alpha
                abs_res = r_es.abs()
                es_per_elem = torch.where(
                    abs_res <= self.huber_es_tau,
                    0.5 * (r_es * r_es) / self.huber_es_tau,
                    abs_res - 0.5 * self.huber_es_tau,
                )
            elif self.es_kind == "fz0":
                v_c = torch.clamp(v_alpha, max=self.fz0_es_floor)
                e_c = torch.minimum(torch.clamp(e_alpha, max=self.fz0_es_floor), v_c)
                es_per_elem = (
                    -(1.0 / (alpha_eff * e_c)) * F.relu(v_c - u)
                    + (v_c / e_c)
                    + torch.log(-e_c)
                    - 1.0
                )
            else:
                raise AssertionError(f"Unhandled es_kind {self.es_kind!r}")

            if use_elem_reduction:
                l_es = _masked_mean(es_per_elem, active_mask)
            else:
                l_es = _masked_mean(es_per_elem.mean(dim=-1), sample_mask)

        # Term 3: Optional non-crossing penalty and crossing rate
        if pred.ndim == target.ndim + 1 and n_q >= 2:
            if use_elem_reduction:
                crossed_h = (p_tilde[..., :-1] > p_tilde[..., 1:]).to(dtype=work_dtype).mean(
                    dim=-1
                )
                crossing_rate = float(_masked_mean(crossed_h, active_mask).detach().item())
                if self.lambda_cross > 0.0:
                    diffs = F.relu(p_tilde[..., :-1] - p_tilde[..., 1:])  # [..., H, Q - 1]
                    if self.scale_cross_by_delta_tau:
                        tau_1d = self._taus.to(device=pred_q.device, dtype=work_dtype)
                        dt = tau_1d[1:] - tau_1d[:-1]
                        w_cross = dt / max(float(self.quantiles[-1] - self.quantiles[0]), 1e-8)
                        diffs_h = (diffs * w_cross.view(*((1,) * target.ndim), -1)).sum(dim=-1)
                    else:
                        diffs_h = diffs.sum(dim=-1)
                    l_cross = _masked_mean(diffs_h, active_mask)
                else:
                    l_cross = l_qwcrps.new_zeros(())
            else:
                l_cross, crossing_rate = _compute_crossing_stats(
                    p_tilde,
                    target_safe,
                    quantiles=self.quantiles,
                    scale_by_delta_tau=self.scale_cross_by_delta_tau,
                    valid_mask=sample_mask,
                    compute_penalty=self.lambda_cross > 0.0,
                    ref_tensor=l_qwcrps,
                )
        else:
            l_cross = l_qwcrps.new_zeros(())
            crossing_rate = 0.0

        # Term 4: Optional smooth average calibration gap [Chung_2021 | pp. 6-7 | Eq. (9)]
        if self.lambda_cal > 0.0 and bool(active_mask.any()):
            cal_temp = 0.1
            ind_smooth = torch.sigmoid((p_tilde - u.unsqueeze(-1)) / cal_temp)  # [..., H, Q]
            mask_q = active_mask.to(dtype=work_dtype).unsqueeze(-1)  # [..., H, 1]
            reduce_dims = tuple(range(target.ndim))
            p_hat = (ind_smooth * mask_q).sum(dim=reduce_dims) / mask_q.sum().clamp_min(1.0)
            taus_1d = self._taus.to(device=pred_q.device, dtype=work_dtype)
            l_cal = ((p_hat - taus_1d) ** 2).mean()
        else:
            l_cal = l_qwcrps.new_zeros(())

        l_total_w = l_qwcrps
        if self.lambda_es > 0.0 and self.es_kind != "none":
            l_total_w = l_total_w + self.lambda_es * l_es
        if self.lambda_cross > 0.0:
            l_total_w = l_total_w + self.lambda_cross * l_cross
        if self.lambda_cal > 0.0:
            l_total_w = l_total_w + self.lambda_cal * l_cal

        l_total = l_total_w.to(dtype=out_dtype)
        qwcrps_val = float(l_qwcrps.detach().item())
        metrics: dict[str, float] = {
            "l_total": float(l_total.detach().item()),
            "l_huber": qwcrps_val,
            "l_qwcrps": qwcrps_val,
            "l_es": float(l_es.detach().item()),
            "l_cross": float(l_cross.detach().item()),
            "crossing_rate": float(crossing_rate),
        }
        return l_total, metrics


class ScaleNormalizedCRPSWinklerLoss(nn.Module):
    """Scale-normalized trapezoidal CRPS + centered Winkler interval + symmetric two-tail qwCRPS.

    Grounded in:
    - [models/TSmodels/Chung_2021_Beyond_Pinball_Loss.pdf | p. 7 | Sec. 3.3]
      (Strictly proper centered Interval/Winkler score S_alpha for sharpness + coverage)
    - [models/probabilistic_finance/Gneiting_Ranjan_2011_Quantile_Weighted_CRPS.pdf | p. 5 | Eq. (8), Table 2]
      (Strictly proper quantile-weighted CRPS with symmetric two-tail weight v_2(tau) = (2*tau - 1)^2)
    - [models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | p. 3, 5 & 8 | Eq. (5)]
      (Composite trapezoidal CRPS quadrature over [0, 1] and smooth Quantile Huber loss)
    - [models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | p. 4 | Eqs. (4)-(6)]
      (Detached scale normalization by sigma_hat for balanced horizon/regime gradients)
    """

    _taus: torch.Tensor
    _w_trap: torch.Tensor
    _w_sym_tail: torch.Tensor

    def __init__(
        self,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        delta: float = 1e-3,
        alpha_interval: float = 0.10,
        lambda_winkler: float = 0.05,
        lambda_sym_tail: float = 0.0,
        lambda_cross: float = 0.0,
        scale_cross_by_delta_tau: bool = True,
        sigma_floor: float = 1e-4,
        use_huber: bool = True,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        if len(self.quantiles) < 2:
            raise ValueError(f"quantiles must contain at least 2 levels, got {len(self.quantiles)}")

        delta_f = float(delta)
        alpha_interval_f = float(alpha_interval)
        lambda_winkler_f = float(lambda_winkler)
        lambda_sym_tail_f = float(lambda_sym_tail)
        lambda_cross_f = float(lambda_cross)
        sigma_floor_f = float(sigma_floor)
        use_huber_b = bool(use_huber)

        if use_huber_b and (not math.isfinite(delta_f) or delta_f <= 0.0):
            raise ValueError(f"delta must be finite and positive when use_huber=True, got {delta}")
        if not math.isfinite(alpha_interval_f) or not (0.0 < alpha_interval_f < 1.0):
            raise ValueError(f"alpha_interval must lie in (0, 1), got {alpha_interval}")
        if not math.isfinite(lambda_winkler_f) or lambda_winkler_f < 0.0:
            raise ValueError(f"lambda_winkler must be finite and >= 0.0, got {lambda_winkler}")
        if not math.isfinite(lambda_sym_tail_f) or lambda_sym_tail_f < 0.0:
            raise ValueError(f"lambda_sym_tail must be finite and >= 0.0, got {lambda_sym_tail}")
        if not math.isfinite(lambda_cross_f) or lambda_cross_f < 0.0:
            raise ValueError(f"lambda_cross must be finite and >= 0.0, got {lambda_cross}")
        if not math.isfinite(sigma_floor_f) or sigma_floor_f <= 0.0:
            raise ValueError(f"sigma_floor must be finite and positive, got {sigma_floor}")

        tau_low = 0.5 * alpha_interval_f
        tau_high = 1.0 - 0.5 * alpha_interval_f
        idx_low = min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - tau_low))
        idx_high = min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - tau_high))
        if idx_low >= idx_high:
            raise ValueError(
                f"Interval endpoint indices must satisfy idx_low < idx_high, "
                f"got idx_low={idx_low} (tau={self.quantiles[idx_low]}), "
                f"idx_high={idx_high} (tau={self.quantiles[idx_high]})"
            )

        w_trap = trapezoidal_quantile_weights(self.quantiles, tail_weight=0.0)
        v_sym_tail = tuple((2.0 * tau - 1.0) ** 2 for tau in self.quantiles)
        w_sym_tail = tuple(w * v for w, v in zip(w_trap, v_sym_tail, strict=True))

        self.delta = delta_f
        self.alpha_interval = alpha_interval_f
        self.lambda_winkler = lambda_winkler_f
        self.lambda_sym_tail = lambda_sym_tail_f
        self.lambda_cross = lambda_cross_f
        self.scale_cross_by_delta_tau = bool(scale_cross_by_delta_tau)
        self.sigma_floor = sigma_floor_f
        self.use_huber = use_huber_b
        self.idx_low: int = idx_low
        self.idx_high: int = idx_high
        self.w_trap = w_trap
        self.v_sym_tail = v_sym_tail
        self.w_sym_tail = w_sym_tail

        self.register_buffer("_taus", torch.tensor(self.quantiles, dtype=torch.float64))
        self.register_buffer("_w_trap", torch.tensor(w_trap, dtype=torch.float64))
        self.register_buffer("_w_sym_tail", torch.tensor(w_sym_tail, dtype=torch.float64))

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        scale_sigma: torch.Tensor | None = None,
        center_mu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Evaluate scale-normalized CRPS + centered Winkler + symmetric two-tail qwCRPS loss."""
        del center_mu  # Accepted for drop-in call-site parity with TailRobustDirectQuantileLoss.

        if target.ndim < 1:
            raise ValueError(
                f"target must have at least 1 dim [..., H], got {tuple(target.shape)}"
            )
        n_q = len(self.quantiles)
        if pred.ndim != target.ndim + 1 or pred.shape != (*target.shape, n_q):
            raise ValueError(
                f"Expected pred shape {(*target.shape, n_q)}, got {tuple(pred.shape)}"
            )
        if scale_sigma is not None and scale_sigma.shape != target.shape:
            raise ValueError(
                f"Expected scale_sigma shape {tuple(target.shape)}, got {tuple(scale_sigma.shape)}"
            )

        sample_shape = target.shape[:-1]
        if valid_mask is None:
            elem_mask = torch.ones_like(target, dtype=torch.bool, device=pred.device)
        elif valid_mask.shape == sample_shape:
            elem_mask = (
                valid_mask.to(device=pred.device, dtype=torch.bool)
                .unsqueeze(-1)
                .expand_as(target)
            )
        elif valid_mask.shape == target.shape:
            elem_mask = valid_mask.to(device=pred.device, dtype=torch.bool)
        else:
            raise ValueError(
                f"Expected valid_mask shape {tuple(sample_shape)} or {tuple(target.shape)}, "
                f"got {tuple(valid_mask.shape)}"
            )

        work_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
        target_w = target.to(device=pred.device, dtype=work_dtype)  # [..., H]
        pred_w = pred.to(dtype=work_dtype)  # [..., H, Q]

        active_mask = elem_mask & torch.isfinite(target_w)  # [..., H]
        zero_elem = torch.zeros_like(target_w)
        one_elem = torch.ones_like(target_w)

        target_safe = torch.where(active_mask, target_w, zero_elem)
        pred_safe = torch.where(
            active_mask.unsqueeze(-1) & torch.isfinite(pred_w),
            pred_w,
            torch.zeros_like(pred_w),
        )

        if not bool(active_mask.any()):
            zero_loss = pred_safe.sum() * 0.0
            return zero_loss, {
                "crps_norm": 0.0,
                "winkler_norm": 0.0,
                "sym_tail_qwcrps": 0.0,
                "crossing_penalty": 0.0,
                "loss_total": 0.0,
            }

        if scale_sigma is not None:
            sigma_w = scale_sigma.detach().to(device=pred.device, dtype=work_dtype)
            denom = torch.where(
                active_mask & torch.isfinite(sigma_w),
                sigma_w,
                one_elem,
            ).clamp_min(self.sigma_floor)
        else:
            denom = one_elem

        # Term 1: Scale-normalized trapezoidal CRPS [Gasthaus_2019 | Eq. (5)]
        u = (target_safe.unsqueeze(-1) - pred_safe) / denom.unsqueeze(-1)  # [..., H, Q]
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
        taus = self._taus.to(device=pred.device, dtype=work_dtype).view(view_shape)
        w_trap = self._w_trap.to(device=pred.device, dtype=work_dtype).view(view_shape)
        asym = torch.abs(taus - (u < 0).to(dtype=work_dtype))
        pinball_elem = asym * huber  # [..., H, Q]

        crps_per_elem = (pinball_elem * w_trap).sum(dim=-1)  # [..., H]
        crps_norm = _masked_mean(crps_per_elem, active_mask)

        # Term 2: Centered Interval / Winkler score [Chung_2021_Beyond_Pinball_Loss.pdf | p. 7 | Sec. 3.3]
        q_low = pred_safe[..., self.idx_low]  # [..., H]
        q_high = pred_safe[..., self.idx_high]  # [..., H]
        inv_alpha_2 = 2.0 / self.alpha_interval
        winkler_raw = (
            (q_high - q_low)
            + inv_alpha_2 * F.relu(q_low - target_safe)
            + inv_alpha_2 * F.relu(target_safe - q_high)
        )
        winkler_norm = _masked_mean(winkler_raw / denom, active_mask)

        # Term 3: Symmetric two-tail qwCRPS [Gneiting_Ranjan_2011_Quantile_Weighted_CRPS.pdf | p. 5 | Eq. (8), Table 2]
        w_sym_tail = self._w_sym_tail.to(device=pred.device, dtype=work_dtype).view(view_shape)
        sym_tail_per_elem = (pinball_elem * w_sym_tail).sum(dim=-1)  # [..., H]
        sym_tail_qwcrps = _masked_mean(sym_tail_per_elem, active_mask)

        # Term 4: Optional non-crossing penalty on scale-normalized quantiles
        if self.lambda_cross > 0.0:
            p_tilde = pred_safe / denom.unsqueeze(-1)
            diffs = F.relu(p_tilde[..., :-1] - p_tilde[..., 1:])  # [..., H, Q - 1]
            if self.scale_cross_by_delta_tau:
                tau_1d = self._taus.to(device=pred.device, dtype=work_dtype)
                dt = tau_1d[1:] - tau_1d[:-1]
                w_cross = dt / max(float(self.quantiles[-1] - self.quantiles[0]), 1e-8)
                diffs_h = (diffs * w_cross.view(*((1,) * target.ndim), -1)).sum(dim=-1)
            else:
                diffs_h = diffs.sum(dim=-1)
            crossing_penalty = _masked_mean(diffs_h, active_mask)
        else:
            crossing_penalty = crps_norm.new_zeros(())

        total = crps_norm
        if self.lambda_winkler > 0.0:
            total = total + self.lambda_winkler * winkler_norm
        if self.lambda_sym_tail > 0.0:
            total = total + self.lambda_sym_tail * sym_tail_qwcrps
        if self.lambda_cross > 0.0:
            total = total + self.lambda_cross * crossing_penalty

        metrics: dict[str, float] = {
            "crps_norm": float(crps_norm.detach().item()),
            "winkler_norm": float(winkler_norm.detach().item()),
            "sym_tail_qwcrps": float(sym_tail_qwcrps.detach().item()),
            "crossing_penalty": float(crossing_penalty.detach().item()),
            "loss_total": float(total.detach().item()),
        }
        return total, metrics
