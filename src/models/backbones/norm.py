"""Selective-RevIN input normalization helpers for clean Stage 1 time-series backbones.

Enforces the Stage 1 Selective-RevIN invariant: per-window instance normalization is
restricted strictly to ``{"none", "target_only"}`` so sustained volatility and macro
exogenous regimes (``x_exo``) are never erased by per-window mean/std normalization.
"""

from __future__ import annotations

from typing import Literal

import torch

BackboneNormScope = Literal["none", "target_only"]
VALID_BACKBONE_NORM_SCOPES: tuple[str, ...] = ("none", "target_only")


def validate_backbone_norm_scope(norm_scope: str) -> BackboneNormScope:
    """Validate ``norm_scope`` is strictly ``'none'`` or ``'target_only'``."""
    if norm_scope == "none":
        return "none"
    if norm_scope == "target_only":
        return "target_only"
    raise ValueError(
        f"Unsupported norm_scope {norm_scope!r}; expected one of {VALID_BACKBONE_NORM_SCOPES}. "
        "Instance-normalizing volatility or macro exogenous channels is forbidden."
    )


def selective_target_instance_norm(
    x: torch.Tensor,
    eps: float = 1e-5,
    norm_scope: BackboneNormScope = "target_only",
    target_idx: int = 0,
) -> torch.Tensor:
    """Apply detached per-window instance normalization only to ``target_idx`` on ``[B, L, C]``."""
    scope = validate_backbone_norm_scope(norm_scope)
    assert x.ndim == 3, f"Expected [B, L, C] tensor, got {tuple(x.shape)}"
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if scope == "none":
        return x

    n_channels = x.size(-1)
    t_idx = int(target_idx)
    if not (0 <= t_idx < n_channels):
        raise ValueError(f"target_idx={target_idx} out of bounds for C={n_channels}")

    target_slice = x[:, :, t_idx : t_idx + 1]  # [B, L, 1]
    x_stat = (
        target_slice.float()
        if target_slice.dtype in (torch.float16, torch.bfloat16)
        else target_slice
    )
    means = x_stat.mean(dim=1, keepdim=True).detach()
    stdev = torch.sqrt(torch.var(x_stat, dim=1, keepdim=True, unbiased=False) + eps).detach()
    normed_target = ((x_stat - means) / stdev).to(dtype=x.dtype)  # [B, L, 1]

    parts: list[torch.Tensor] = []
    if t_idx > 0:
        parts.append(x[:, :, :t_idx])
    parts.append(normed_target)
    if t_idx + 1 < n_channels:
        parts.append(x[:, :, t_idx + 1 :])
    out = torch.cat(parts, dim=-1)  # [B, L, C]
    assert out.shape == x.shape
    return out


def prepare_numerical_input(
    x_endo: torch.Tensor,
    x_exo: torch.Tensor | None,
    seq_len: int,
    d_endo: int,
    d_exo: int,
) -> torch.Tensor:
    """Validate and concatenate ``x_endo [B, L, d_endo]`` and ``x_exo [B, L, d_exo]`` -> ``[B, L, C]``."""
    assert x_endo.ndim == 3, f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}"
    bsz, length, ch_endo = x_endo.shape
    assert length == seq_len and ch_endo == d_endo, (
        f"Expected x_endo [B, {seq_len}, {d_endo}], got {tuple(x_endo.shape)}"
    )
    if d_exo == 0:
        return x_endo

    if x_exo is None:
        exo_tensor = x_endo.new_zeros((bsz, seq_len, d_exo))
    else:
        assert x_exo.shape == (bsz, seq_len, d_exo), (
            f"Expected x_exo shape {(bsz, seq_len, d_exo)}, got {tuple(x_exo.shape)}"
        )
        exo_tensor = x_exo.to(device=x_endo.device, dtype=x_endo.dtype)
    out = torch.cat([x_endo, exo_tensor], dim=-1)  # [B, L, d_endo + d_exo]
    assert out.shape == (bsz, seq_len, d_endo + d_exo)
    return out


__all__ = [
    "VALID_BACKBONE_NORM_SCOPES",
    "BackboneNormScope",
    "prepare_numerical_input",
    "selective_target_instance_norm",
    "validate_backbone_norm_scope",
]
