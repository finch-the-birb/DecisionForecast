"""Clean Stage 1 time-series backbones implementing ``TSBackboneProtocol``.

Exports the 5 retained pure encoder backbones (``DLinearBackbone``, ``PatchTSTBackbone``,
``iTransformerBackbone``, ``TimeMixerBackbone``, ``TimeXerBackbone``), ``BUILTIN_BACKBONES``,
and ``copy_legacy_encoder_weights`` for bijective encoder parameter transfer.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.backbones.dlinear import DLinearBackbone
from src.models.backbones.itransformer import iTransformerBackbone
from src.models.backbones.norm import (
    VALID_BACKBONE_NORM_SCOPES,
    BackboneNormScope,
    prepare_numerical_input,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)
from src.models.backbones.patchtst import PatchTSTBackbone
from src.models.backbones.timemixer import TimeMixerBackbone
from src.models.backbones.timexer import TimeXerBackbone

BUILTIN_BACKBONES: dict[str, type[nn.Module]] = {
    "dlinear": DLinearBackbone,
    "patchtst": PatchTSTBackbone,
    "itransformer": iTransformerBackbone,
    "timemixer": TimeMixerBackbone,
    "timexer": TimeXerBackbone,
}


def copy_legacy_encoder_weights(
    legacy_backbone: nn.Module,
    clean_backbone: nn.Module,
) -> None:
    """Copy matching encoder parameters/buffers from ``legacy_backbone`` into ``clean_backbone``.

    Asserts that every key in ``clean_backbone.state_dict()`` was populated from
    ``legacy_backbone`` with matching tensor shapes.
    """
    clean_sd = clean_backbone.state_dict()
    source_module = legacy_backbone
    legacy_sd = source_module.state_dict()

    if clean_sd and not (set(clean_sd.keys()) <= set(legacy_sd.keys())):
        inner = getattr(legacy_backbone, "backbone", None)
        if isinstance(inner, nn.Module):
            inner_sd = inner.state_dict()
            if set(clean_sd.keys()) <= set(inner_sd.keys()):
                source_module = inner
                legacy_sd = inner_sd

    missing_keys = [k for k in clean_sd if k not in legacy_sd]
    if missing_keys:
        raise ValueError(
            f"Legacy backbone {type(source_module).__name__} is missing encoder keys required by "
            f"{type(clean_backbone).__name__}: {missing_keys}"
        )

    shape_mismatches = [
        f"{k}: legacy {tuple(legacy_sd[k].shape)} != clean {tuple(clean_sd[k].shape)}"
        for k in clean_sd
        if legacy_sd[k].shape != clean_sd[k].shape
    ]
    if shape_mismatches:
        raise ValueError(
            f"Encoder weight shape mismatch between {type(source_module).__name__} and "
            f"{type(clean_backbone).__name__}: {shape_mismatches}"
        )

    populated: dict[str, torch.Tensor] = {
        key: legacy_sd[key].detach().clone().to(device=target.device, dtype=target.dtype)
        for key, target in clean_sd.items()
    }
    assert set(populated.keys()) == set(clean_sd.keys()), (
        "Not every parameter in clean_backbone.state_dict() was populated"
    )
    incompatible = clean_backbone.load_state_dict(populated, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys

    legacy_buffers = dict(source_module.named_buffers())
    with torch.no_grad():
        for buf_name, clean_buf in clean_backbone.named_buffers():
            if buf_name not in clean_sd and buf_name in legacy_buffers:
                src_buf = legacy_buffers[buf_name]
                if src_buf.shape == clean_buf.shape:
                    clean_buf.copy_(src_buf.to(device=clean_buf.device, dtype=clean_buf.dtype))


__all__ = [
    "BUILTIN_BACKBONES",
    "VALID_BACKBONE_NORM_SCOPES",
    "BackboneNormScope",
    "DLinearBackbone",
    "PatchTSTBackbone",
    "TimeMixerBackbone",
    "TimeXerBackbone",
    "copy_legacy_encoder_weights",
    "iTransformerBackbone",
    "prepare_numerical_input",
    "selective_target_instance_norm",
    "validate_backbone_norm_scope",
]
