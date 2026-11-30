"""Shared forecast output and task loss wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.models.losses import compute_task_loss


@dataclass
class ModelOutput:
    pred: torch.Tensor
    segments: torch.Tensor | None = None


def compute_pred_loss(
    output: ModelOutput,
    target: torch.Tensor,
    lambda_c: float = 0.0,
    lambda_e: float = 0.0,
    lambda_d: float = 0.0,
    loss_kind: str = "huber",
    huber_delta: float = 0.5,
    gamma_dir: float = 0.0,
    alpha_corr: float = 0.0,
    beta_scale: float = 0.0,
    lambda_cross: float = 1.0,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    **kwargs,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute task prediction loss and flat metric dict from ModelOutput."""
    del lambda_c, lambda_e, lambda_d, kwargs
    l_task, task_metrics = compute_task_loss(
        output.pred,
        target,
        loss_kind=loss_kind,
        huber_delta=huber_delta,
        gamma_dir=gamma_dir,
        alpha_corr=alpha_corr,
        beta_scale=beta_scale,
        lambda_cross=lambda_cross,
        quantiles=quantiles,
    )
    metrics = {
        "loss": float(l_task.detach()),
        "l_pred": float(l_task.detach()),
        **task_metrics,
    }
    return l_task, metrics
