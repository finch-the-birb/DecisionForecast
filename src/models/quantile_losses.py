"""Stage 1 quantile losses, scale-normalized trapezoidal CRPS, and Winkler interval loss.

Grounded in [Gasthaus_2019 | pp. 3, 5, 8 | Eq. (5)], [Zhao_2024 | p. 4 | Eqs. (4)-(6)],
[Gneiting_Ranjan_2011 | p. 5 | Eq. (8)], [Chung_2021 | p. 7 | Sec. 3.3], and [Chernozhukov_2010 | p. 5].
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

STAGE1_QUANTILES: tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.025, 0.035, 0.05, 0.075, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99,
)


def _validate_quantiles(quantiles: Sequence[float], *, strict: bool = False) -> tuple[float, ...]:
    taus = tuple(float(q) for q in quantiles)
    if not taus:
        raise ValueError("quantiles must be non-empty")
    for idx, tau in enumerate(taus):
        if not (0.0 < tau < 1.0):
            raise ValueError(f"Each quantile must lie in (0, 1), got {tau}")
        if strict and idx > 0 and tau <= taus[idx - 1]:
            raise ValueError(f"quantiles must be strictly increasing, got {taus}")
    return taus


def trapezoidal_quantile_weights(
    quantiles: Sequence[float] = STAGE1_QUANTILES, *, tail_weight: float = 0.0, tail_tau_max: float = 0.05
) -> tuple[float, ...]:
    """Composite trapezoidal CRPS weights over ``[0, 1]`` [Gasthaus_2019 | Eq. (5)]."""
    taus = _validate_quantiles(quantiles, strict=True)
    tail_w, tail_max = float(tail_weight), float(tail_tau_max)
    if not math.isfinite(tail_w) or tail_w < 0.0:
        raise ValueError(f"tail_weight must be finite and >= 0.0, got {tail_weight}")
    if not (0.0 < tail_max < 1.0):
        raise ValueError(f"tail_tau_max must lie in (0, 1), got {tail_tau_max}")
    n_q = len(taus)
    weights = [2.0] if n_q == 1 else [
        2.0 * (taus[0] + 0.5 * (taus[1] - taus[0])) if i == 0
        else (2.0 * ((1.0 - taus[-1]) + 0.5 * (taus[-1] - taus[-2])) if i == n_q - 1 else taus[i + 1] - taus[i - 1])
        for i in range(n_q)
    ]
    if tail_w > 0.0:
        boost = tail_w / max(sum(1 for t in taus if t <= tail_max), 1)
        weights = [w + (boost if t <= tail_max else 0.0) for t, w in zip(taus, weights, strict=True)]
    return tuple(weights)


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        return values.mean()
    assert valid_mask.shape == values.shape, f"Expected mask {values.shape}, got {valid_mask.shape}"
    mask_f = valid_mask.to(device=values.device).bool().to(dtype=values.dtype)
    return (values * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def _align_pred_q(pred: torch.Tensor, target: torch.Tensor, n_q: int) -> torch.Tensor:
    if target.ndim < 1:
        raise ValueError(f"target must have ndim >= 1, got {tuple(target.shape)}")
    if pred.ndim == target.ndim and pred.shape == target.shape:
        return pred.unsqueeze(-1).expand(*target.shape, n_q)
    if pred.ndim == target.ndim + 1 and pred.shape == (*target.shape, n_q):
        return pred
    raise ValueError(f"Expected pred shape {(*target.shape, n_q)}, got {tuple(pred.shape)}")


def _huber_resid(u: torch.Tensor, delta: float, use_huber: bool) -> torch.Tensor:
    abs_u = u.abs()
    return torch.where(abs_u <= delta, 0.5 * (u * u) / delta, abs_u - 0.5 * delta) if use_huber else abs_u


def pinball_loss(
    pred: torch.Tensor, target: torch.Tensor, quantiles: Sequence[float] = STAGE1_QUANTILES, *, valid_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Exact multi-quantile pinball loss ``mean(max(tau * u, (tau - 1) * u))``."""
    taus = _validate_quantiles(quantiles)
    pred_q = _align_pred_q(pred, target, len(taus))
    u = target.unsqueeze(-1) - pred_q
    tau_view = pred_q.new_tensor(taus).view(*((1,) * target.ndim), len(taus))
    loss_elem = torch.maximum(tau_view * u, (tau_view - 1.0) * u)
    return loss_elem.mean() if valid_mask is None else _masked_mean(loss_elem.mean(dim=(-2, -1)), valid_mask)


def quantile_huber_loss(
    pred: torch.Tensor, target: torch.Tensor, quantiles: Sequence[float] = STAGE1_QUANTILES, *,
    delta: float = 1e-3, weights: Sequence[float] | None = None, valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Asymmetric Quantile Huber loss [Gasthaus_2019 | p. 8]."""
    if delta <= 0.0:
        raise ValueError(f"delta must be positive, got {delta}")
    taus_tuple = _validate_quantiles(quantiles)
    n_q = len(taus_tuple)
    pred_q = _align_pred_q(pred, target, n_q)
    u = target.unsqueeze(-1) - pred_q
    view_shape = (*((1,) * target.ndim), n_q)
    taus = pred_q.new_tensor(taus_tuple).view(view_shape)
    loss_elem = torch.abs(taus - (u < 0).to(dtype=pred_q.dtype)) * _huber_resid(u, delta, True)
    if weights is not None:
        w = pred_q.new_tensor([float(val) for val in weights])
        assert w.shape == (n_q,)
        loss_elem = loss_elem * w.view(view_shape)
    return _masked_mean(loss_elem.mean(dim=(-2, -1)), valid_mask)


def non_crossing_penalty_general(
    pred: torch.Tensor, *, quantiles: Sequence[float] | None = None,
    scale_by_delta_tau: bool = False, valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum of ``ReLU(q_m - q_{m+1})`` across adjacent quantile pairs on ``[..., H, Q]``."""
    assert pred.ndim >= 2, f"Expected pred [..., H, Q], got {tuple(pred.shape)}"
    if pred.size(-1) < 2:
        return pred.new_zeros(())
    diffs = F.relu(pred[..., :-1] - pred[..., 1:])
    if scale_by_delta_tau and quantiles is not None:
        taus = _validate_quantiles(quantiles, strict=True)
        if len(taus) != pred.size(-1):
            raise ValueError(f"Expected {pred.size(-1)} quantiles, got {len(taus)}")
        tau = pred.new_tensor(taus)
        w = (tau[1:] - tau[:-1]) / max(float(taus[-1] - taus[0]), 1e-8)
        per_sample = (diffs * w.view(*((1,) * (diffs.ndim - 1)), -1)).sum(dim=-1).mean(dim=-1)
    else:
        per_sample = diffs.sum(dim=-1).mean(dim=-1)
    return _masked_mean(per_sample, valid_mask)


def chernozhukov_sort_eval_only(q_hat: torch.Tensor) -> torch.Tensor:
    """Eval-only monotone quantile rearrangement [Chernozhukov_2010 | p. 5 | Eq. (2.1)]."""
    if q_hat.ndim < 1:
        raise ValueError(f"Expected q_hat with ndim >= 1, got {tuple(q_hat.shape)}")
    return torch.sort(q_hat, dim=-1).values


class ScaleNormalizedTrapezoidalCRPSLoss(nn.Module):
    """Scale-normalized trapezoidal CRPS loss [Gasthaus_2019 | Eq. (5); Zhao_2024 | Eqs. (4)-(6)]."""

    _weights: torch.Tensor
    _taus: torch.Tensor

    def __init__(
        self, quantiles: Sequence[float] = STAGE1_QUANTILES, *, delta: float = 1e-3, lambda_cross: float = 0.0,
        scale_cross_by_delta_tau: bool = True, tail_weight: float = 0.0, tail_tau_max: float = 0.05,
        sigma_floor: float = 1e-4, use_huber: bool = True,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        delta_f, l_cross_f, floor_f = float(delta), float(lambda_cross), float(sigma_floor)
        if not math.isfinite(delta_f) or delta_f <= 0.0 or not math.isfinite(l_cross_f) or l_cross_f < 0.0 or not math.isfinite(floor_f) or floor_f <= 0.0:
            raise ValueError("Invalid ScaleNormalizedTrapezoidalCRPSLoss hyperparameters")
        self.weights = trapezoidal_quantile_weights(self.quantiles, tail_weight=tail_weight, tail_tau_max=tail_tau_max)
        self.delta, self.lambda_cross, self.sigma_floor = delta_f, l_cross_f, floor_f
        self.scale_cross_by_delta_tau = bool(scale_cross_by_delta_tau)
        self.tail_weight, self.tail_tau_max, self.use_huber = float(tail_weight), float(tail_tau_max), bool(use_huber)
        self.register_buffer("_weights", torch.tensor(self.weights, dtype=torch.float64))
        self.register_buffer("_taus", torch.tensor(self.quantiles, dtype=torch.float64))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, *, valid_mask: torch.Tensor | None = None, scale_sigma: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        n_q = len(self.quantiles)
        pred_q = _align_pred_q(pred, target, n_q)
        diff = target.unsqueeze(-1) - pred_q
        if scale_sigma is not None:
            if scale_sigma.shape != target.shape:
                raise ValueError(f"Expected scale_sigma {target.shape}, got {scale_sigma.shape}")
            denom = scale_sigma.detach().to(device=pred_q.device, dtype=pred_q.dtype).clamp_min(self.sigma_floor).unsqueeze(-1)
            u, pred_for_cross = diff / denom, (pred_q / denom if self.lambda_cross > 0.0 else pred_q)
        else:
            u, pred_for_cross = diff, pred_q

        view_shape = (*((1,) * target.ndim), n_q)
        taus = self._taus.to(device=pred_q.device, dtype=pred_q.dtype).view(view_shape)
        weights = self._weights.to(device=pred_q.device, dtype=pred_q.dtype).view(view_shape)
        asym = torch.abs(taus - (u < 0).to(dtype=pred_q.dtype))
        l_huber = _masked_mean((asym * _huber_resid(u, self.delta, self.use_huber) * weights).sum(dim=-1).mean(dim=-1), valid_mask)

        if pred.ndim == target.ndim + 1 and n_q >= 2:
            l_cross = (
                non_crossing_penalty_general(pred_for_cross, quantiles=self.quantiles, scale_by_delta_tau=self.scale_cross_by_delta_tau, valid_mask=valid_mask)
                if self.lambda_cross > 0.0 else l_huber.new_zeros(())
            )
            crossed = (pred_for_cross[..., :-1] > pred_for_cross[..., 1:]).to(dtype=pred_q.dtype)
            crossing_rate = float(_masked_mean(crossed.mean(dim=(-2, -1)), valid_mask).detach().item())
        else:
            l_cross, crossing_rate = l_huber.new_zeros(()), 0.0

        l_total = l_huber + self.lambda_cross * l_cross if self.lambda_cross > 0.0 else l_huber
        return l_total, {
            "l_total": float(l_total.detach().item()), "l_huber": float(l_huber.detach().item()),
            "l_cross": float(l_cross.detach().item()), "crossing_rate": crossing_rate,
        }


class ScaleNormalizedCRPSWinklerLoss(nn.Module):
    """Scale-normalized trapezoidal CRPS + centered Winkler interval + symmetric two-tail qwCRPS."""

    _taus: torch.Tensor
    _w_trap: torch.Tensor
    _w_sym_tail: torch.Tensor

    def __init__(
        self, quantiles: Sequence[float] = STAGE1_QUANTILES, delta: float = 1e-3, alpha_interval: float = 0.10,
        lambda_winkler: float = 0.05, lambda_sym_tail: float = 0.0, lambda_cross: float = 0.0,
        scale_cross_by_delta_tau: bool = True, sigma_floor: float = 1e-4, use_huber: bool = True,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        if len(self.quantiles) < 2:
            raise ValueError("quantiles must contain at least 2 levels")
        delta_f, alpha_f = float(delta), float(alpha_interval)
        lw_f, lst_f, lc_f = float(lambda_winkler), float(lambda_sym_tail), float(lambda_cross)
        floor_f, use_h = float(sigma_floor), bool(use_huber)
        if (use_h and (not math.isfinite(delta_f) or delta_f <= 0.0)) or not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
            raise ValueError("Invalid delta or alpha_interval")
        if any((not math.isfinite(v) or v < 0.0) for v in (lw_f, lst_f, lc_f)) or not math.isfinite(floor_f) or floor_f <= 0.0:
            raise ValueError("Invalid penalty weights or sigma_floor")

        idx_low = min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - 0.5 * alpha_f))
        idx_high = min(range(len(self.quantiles)), key=lambda i: abs(self.quantiles[i] - (1.0 - 0.5 * alpha_f)))
        if idx_low >= idx_high:
            raise ValueError(f"Invalid interval indices idx_low={idx_low} >= idx_high={idx_high}")

        w_trap = trapezoidal_quantile_weights(self.quantiles, tail_weight=0.0)
        v_sym_tail = tuple((2.0 * tau - 1.0) ** 2 for tau in self.quantiles)
        w_sym_tail = tuple(w * v for w, v in zip(w_trap, v_sym_tail, strict=True))

        self.delta, self.alpha_interval = delta_f, alpha_f
        self.lambda_winkler, self.lambda_sym_tail, self.lambda_cross = lw_f, lst_f, lc_f
        self.scale_cross_by_delta_tau, self.sigma_floor, self.use_huber = bool(scale_cross_by_delta_tau), floor_f, use_h
        self.idx_low, self.idx_high = idx_low, idx_high
        self.w_trap, self.v_sym_tail, self.w_sym_tail = w_trap, v_sym_tail, w_sym_tail
        self.register_buffer("_taus", torch.tensor(self.quantiles, dtype=torch.float64))
        self.register_buffer("_w_trap", torch.tensor(w_trap, dtype=torch.float64))
        self.register_buffer("_w_sym_tail", torch.tensor(w_sym_tail, dtype=torch.float64))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None = None, *,
        scale_sigma: torch.Tensor | None = None, center_mu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del center_mu
        n_q = len(self.quantiles)
        if target.ndim < 1 or pred.shape != (*target.shape, n_q):
            raise ValueError(f"Expected pred shape {(*target.shape, n_q)}, got {tuple(pred.shape)}")
        if scale_sigma is not None and scale_sigma.shape != target.shape:
            raise ValueError(f"Expected scale_sigma {target.shape}, got {scale_sigma.shape}")

        if valid_mask is None:
            elem_mask = torch.ones_like(target, dtype=torch.bool, device=pred.device)
        elif valid_mask.shape == target.shape[:-1]:
            elem_mask = valid_mask.to(device=pred.device, dtype=torch.bool).unsqueeze(-1).expand_as(target)
        elif valid_mask.shape == target.shape:
            elem_mask = valid_mask.to(device=pred.device, dtype=torch.bool)
        else:
            raise ValueError(f"Unexpected valid_mask shape {tuple(valid_mask.shape)}")

        work_dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
        target_w, pred_w = target.to(device=pred.device, dtype=work_dtype), pred.to(dtype=work_dtype)
        active_mask = elem_mask & torch.isfinite(target_w)
        zero_e, one_e = torch.zeros_like(target_w), torch.ones_like(target_w)
        target_safe = torch.where(active_mask, target_w, zero_e)
        pred_safe = torch.where(active_mask.unsqueeze(-1) & torch.isfinite(pred_w), pred_w, torch.zeros_like(pred_w))
        if not bool(active_mask.any()):
            return pred_safe.sum() * 0.0, {
                "crps_norm": 0.0, "winkler_norm": 0.0, "sym_tail_qwcrps": 0.0, "crossing_penalty": 0.0, "loss_total": 0.0
            }

        denom = (
            torch.where(active_mask & torch.isfinite(scale_sigma.detach().to(device=pred.device, dtype=work_dtype)), scale_sigma.detach().to(device=pred.device, dtype=work_dtype), one_e).clamp_min(self.sigma_floor)
            if scale_sigma is not None else one_e
        )
        u = (target_safe.unsqueeze(-1) - pred_safe) / denom.unsqueeze(-1)
        view_shape = (*((1,) * target.ndim), n_q)
        taus = self._taus.to(device=pred.device, dtype=work_dtype).view(view_shape)
        w_trap = self._w_trap.to(device=pred.device, dtype=work_dtype).view(view_shape)
        w_sym = self._w_sym_tail.to(device=pred.device, dtype=work_dtype).view(view_shape)
        pinball_elem = torch.abs(taus - (u < 0).to(dtype=work_dtype)) * _huber_resid(u, self.delta, self.use_huber)

        crps_norm = _masked_mean((pinball_elem * w_trap).sum(dim=-1), active_mask)
        q_low, q_high, inv_a = pred_safe[..., self.idx_low], pred_safe[..., self.idx_high], 2.0 / self.alpha_interval
        winkler_norm = _masked_mean(((q_high - q_low) + inv_a * F.relu(q_low - target_safe) + inv_a * F.relu(target_safe - q_high)) / denom, active_mask)
        sym_tail_qwcrps = _masked_mean((pinball_elem * w_sym).sum(dim=-1), active_mask)

        if self.lambda_cross > 0.0:
            p_tilde = pred_safe / denom.unsqueeze(-1)
            diffs = F.relu(p_tilde[..., :-1] - p_tilde[..., 1:])
            if self.scale_cross_by_delta_tau:
                tau_1d = self._taus.to(device=pred.device, dtype=work_dtype)
                w_c = (tau_1d[1:] - tau_1d[:-1]) / max(float(self.quantiles[-1] - self.quantiles[0]), 1e-8)
                diffs_h = (diffs * w_c.view(*((1,) * target.ndim), -1)).sum(dim=-1)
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
        return total, {
            "crps_norm": float(crps_norm.detach().item()), "winkler_norm": float(winkler_norm.detach().item()),
            "sym_tail_qwcrps": float(sym_tail_qwcrps.detach().item()), "crossing_penalty": float(crossing_penalty.detach().item()),
            "loss_total": float(total.detach().item()),
        }


__all__ = [
    "STAGE1_QUANTILES", "ScaleNormalizedCRPSWinklerLoss", "ScaleNormalizedTrapezoidalCRPSLoss",
    "_validate_quantiles", "chernozhukov_sort_eval_only", "non_crossing_penalty_general",
    "pinball_loss", "quantile_huber_loss", "trapezoidal_quantile_weights",
]
