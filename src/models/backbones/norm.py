"""Selective-RevIN input normalization helpers for clean Stage 1 time-series backbones."""

from __future__ import annotations

from typing import Literal

import torch

BackboneNormScope = Literal["none", "target_only", "all"]
ALLOWED_BACKBONE_NORM_SCOPES: tuple[BackboneNormScope, ...] = ("none", "target_only")
VALID_BACKBONE_NORM_SCOPES: tuple[str, ...] = ALLOWED_BACKBONE_NORM_SCOPES


def validate_backbone_norm_scope(norm_scope: str, *, allow_unsafe_norm_scope: bool = False) -> BackboneNormScope:
    """Validate ``norm_scope`` under Selective-RevIN unless unsafe ``'all'`` ablation is enabled."""
    if norm_scope == "none":
        return "none"
    if norm_scope == "target_only":
        return "target_only"
    if allow_unsafe_norm_scope and norm_scope == "all":
        return "all"
    expected = (*ALLOWED_BACKBONE_NORM_SCOPES, "all") if allow_unsafe_norm_scope else ALLOWED_BACKBONE_NORM_SCOPES
    raise ValueError(
        f"Unsupported norm_scope {norm_scope!r}; expected one of {expected}. "
        "Instance-normalizing volatility or macro exogenous channels is forbidden."
    )


def selective_target_instance_norm(
    x_num: torch.Tensor, *, norm_scope: str = "target_only", target_idx: int = 0, eps: float = 1e-5, allow_unsafe_norm_scope: bool = False
) -> torch.Tensor:
    """Apply detached per-window instance normalization on ``[B, L, C]`` (`target_only` or opt-in `all`)."""
    scope = validate_backbone_norm_scope(norm_scope, allow_unsafe_norm_scope=allow_unsafe_norm_scope)
    assert x_num.ndim == 3, f"Expected [B, L, C] tensor, got {tuple(x_num.shape)}"
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    c_dim, t_idx = x_num.size(-1), int(target_idx)
    if not (0 <= t_idx < c_dim):
        raise ValueError(f"target_idx={target_idx} out of bounds for C={c_dim}")
    if scope == "none":
        return x_num
    if scope == "all":
        x_stat = x_num.float() if x_num.dtype in (torch.float16, torch.bfloat16) else x_num
        means = x_stat.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_stat, dim=1, keepdim=True, unbiased=False) + eps).detach()
        return ((x_stat - means) / stdev).to(dtype=x_num.dtype)  # [B, L, C]

    target_slice = x_num[:, :, t_idx : t_idx + 1]
    x_stat = target_slice.float() if target_slice.dtype in (torch.float16, torch.bfloat16) else target_slice
    means = x_stat.mean(dim=1, keepdim=True).detach()
    stdev = torch.sqrt(torch.var(x_stat, dim=1, keepdim=True, unbiased=False) + eps).detach()
    normed = ((x_stat - means) / stdev).to(dtype=x_num.dtype)
    parts = [p for p in (x_num[:, :, :t_idx] if t_idx > 0 else None, normed, x_num[:, :, t_idx + 1 :] if t_idx + 1 < c_dim else None) if p is not None]
    return torch.cat(parts, dim=-1)


def prepare_numerical_input(
    x_endo: torch.Tensor, x_exo: torch.Tensor | None, seq_len: int, d_endo: int, d_exo: int
) -> torch.Tensor:
    """Validate and concatenate ``x_endo [B, L, d_endo]`` and ``x_exo [B, L, d_exo]`` -> ``[B, L, C]``."""
    assert x_endo.ndim == 3 and x_endo.shape[1:] == (seq_len, d_endo), f"Expected x_endo [B, {seq_len}, {d_endo}], got {tuple(x_endo.shape)}"
    if d_exo == 0:
        return x_endo
    bsz = x_endo.size(0)
    if x_exo is None:
        exo_tensor = x_endo.new_zeros((bsz, seq_len, d_exo))
    else:
        assert x_exo.shape == (bsz, seq_len, d_exo), f"Expected x_exo {(bsz, seq_len, d_exo)}, got {tuple(x_exo.shape)}"
        exo_tensor = x_exo.to(device=x_endo.device, dtype=x_endo.dtype)
    return torch.cat([x_endo, exo_tensor], dim=-1)


__all__ = [
    "ALLOWED_BACKBONE_NORM_SCOPES", "VALID_BACKBONE_NORM_SCOPES", "BackboneNormScope",
    "prepare_numerical_input", "selective_target_instance_norm", "validate_backbone_norm_scope",
]
