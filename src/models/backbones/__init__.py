"""Clean Stage 1 time-series backbones implementing ``TSBackboneProtocol``."""

from __future__ import annotations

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

__all__ = [
    "BUILTIN_BACKBONES",
    "VALID_BACKBONE_NORM_SCOPES",
    "BackboneNormScope",
    "DLinearBackbone",
    "PatchTSTBackbone",
    "TimeMixerBackbone",
    "TimeXerBackbone",
    "iTransformerBackbone",
    "prepare_numerical_input",
    "selective_target_instance_norm",
    "validate_backbone_norm_scope",
]
