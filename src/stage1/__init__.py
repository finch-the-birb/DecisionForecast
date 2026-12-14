"""Public Stage 1 plug-in framework surface and built-in component registrations."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING, Any

from src.models.backbones import (
    BUILTIN_BACKBONES,
    DLinearBackbone,
    PatchTSTBackbone,
    TimeMixerBackbone,
    TimeXerBackbone,
    copy_legacy_encoder_weights,
    iTransformerBackbone,
)
from src.stage1.contracts import (
    VALID_STAGE1_NORM_SCOPES,
    EmbeddingProviderProtocol,
    FusionProtocol,
    FusionState,
    QuantileHeadProtocol,
    ScaleHeadProtocol,
    Stage1NormScope,
    Stage1Output,
    TextBagAggregatorProtocol,
    TSBackboneProtocol,
    validate_stage1_norm_scope,
)
from src.stage1.forecaster import Stage1Forecaster
from src.stage1.fusions import (
    IdentityFusion,
    MSGCAFusion,
    TimeMMDFusion,
    apply_excess_loss_ogm_ge,
    compute_causal_news_scale_feats,
    compute_ogm_excess_ratio,
    compute_ogm_modulation_factor,
)
from src.stage1.heads import (
    AsymHARScaleHead,
    DirectIQFQuantileHead,
    LinearQuantileHead,
    RevINSqrtHScaleHead,
    compute_causal_revin_regime_stats,
)
from src.stage1.registry import (
    get_backbone_cls,
    get_embedding_provider_cls,
    get_fusion_cls,
    get_head_cls,
    get_scale_head_cls,
    get_text_aggregator_cls,
    list_backbones,
    list_embedding_providers,
    list_fusions,
    list_heads,
    list_scale_heads,
    list_text_aggregators,
    register_backbone,
    register_embedding_provider,
    register_fusion,
    register_head,
    register_scale_head,
    register_text_aggregator,
)

if TYPE_CHECKING:
    from src.data.embedding_providers import (
        FinBERTEmbeddingProvider,
        HFTransformerEmbeddingProvider,
        PrecomputedEmbeddingProvider,
        build_embedding_cache_metadata,
    )
    from src.models.text_mil import (
        GatedAttentionMILTextEncoder,
        NaiveMeanTextEncoder,
        SetTransformerTextEncoder,
    )
    from src.stage1.legacy_bridge import build_stage1_from_legacy_combo

for _backbone_name, _backbone_cls in BUILTIN_BACKBONES.items():
    register_backbone(_backbone_name)(_backbone_cls)

# Guard against re-entering partially initialized modules when src.models.text_mil
# or src.data.embedding_providers triggers src.stage1 during its own import.
if "src.data.embedding_providers" not in sys.modules:
    importlib.import_module("src.data.embedding_providers")
if "src.models.text_mil" not in sys.modules:
    importlib.import_module("src.models.text_mil")

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FinBERTEmbeddingProvider": ("src.data.embedding_providers", "FinBERTEmbeddingProvider"),
    "HFTransformerEmbeddingProvider": (
        "src.data.embedding_providers",
        "HFTransformerEmbeddingProvider",
    ),
    "PrecomputedEmbeddingProvider": (
        "src.data.embedding_providers",
        "PrecomputedEmbeddingProvider",
    ),
    "build_embedding_cache_metadata": (
        "src.data.embedding_providers",
        "build_embedding_cache_metadata",
    ),
    "GatedAttentionMILTextEncoder": ("src.models.text_mil", "GatedAttentionMILTextEncoder"),
    "NaiveMeanTextEncoder": ("src.models.text_mil", "NaiveMeanTextEncoder"),
    "SetTransformerTextEncoder": ("src.models.text_mil", "SetTransformerTextEncoder"),
    "build_stage1_from_legacy_combo": (
        "src.stage1.legacy_bridge",
        "build_stage1_from_legacy_combo",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


__all__ = [
    "BUILTIN_BACKBONES",
    "VALID_STAGE1_NORM_SCOPES",
    "AsymHARScaleHead",
    "DLinearBackbone",
    "DirectIQFQuantileHead",
    "EmbeddingProviderProtocol",
    "FinBERTEmbeddingProvider",
    "FusionProtocol",
    "FusionState",
    "GatedAttentionMILTextEncoder",
    "HFTransformerEmbeddingProvider",
    "IdentityFusion",
    "LinearQuantileHead",
    "MSGCAFusion",
    "NaiveMeanTextEncoder",
    "PatchTSTBackbone",
    "PrecomputedEmbeddingProvider",
    "QuantileHeadProtocol",
    "RevINSqrtHScaleHead",
    "ScaleHeadProtocol",
    "SetTransformerTextEncoder",
    "Stage1Forecaster",
    "Stage1NormScope",
    "Stage1Output",
    "TSBackboneProtocol",
    "TextBagAggregatorProtocol",
    "TimeMMDFusion",
    "TimeMixerBackbone",
    "TimeXerBackbone",
    "apply_excess_loss_ogm_ge",
    "build_embedding_cache_metadata",
    "build_stage1_from_legacy_combo",
    "compute_causal_news_scale_feats",
    "compute_causal_revin_regime_stats",
    "compute_ogm_excess_ratio",
    "compute_ogm_modulation_factor",
    "copy_legacy_encoder_weights",
    "get_backbone_cls",
    "get_embedding_provider_cls",
    "get_fusion_cls",
    "get_head_cls",
    "get_scale_head_cls",
    "get_text_aggregator_cls",
    "iTransformerBackbone",
    "list_backbones",
    "list_embedding_providers",
    "list_fusions",
    "list_heads",
    "list_scale_heads",
    "list_text_aggregators",
    "register_backbone",
    "register_embedding_provider",
    "register_fusion",
    "register_head",
    "register_scale_head",
    "register_text_aggregator",
    "validate_stage1_norm_scope",
]
