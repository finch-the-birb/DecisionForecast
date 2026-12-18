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
    from src.stage1.golden_snapshot import (
        DEFAULT_GOLDEN_INIT_WEIGHTS_PATH,
        DEFAULT_GOLDEN_PATH,
        GOLDEN_GRAD_GROUPS,
        RETAINED_AGGREGATORS,
        RETAINED_BACKBONES,
        RETAINED_FUSIONS,
        build_clean_golden_forecaster,
        build_synthetic_golden_batch,
        generate_or_load_golden_snapshot,
        iter_canonical_golden_combos,
        lookup_golden_combo,
        resolve_golden_key,
        run_stage1_5step_trajectory,
    )

for _bb_name, _bb_cls in BUILTIN_BACKBONES.items():
    register_backbone(_bb_name)(_bb_cls)
if "src.data.embedding_providers" not in sys.modules:
    importlib.import_module("src.data.embedding_providers")
if "src.models.text_mil" not in sys.modules:
    importlib.import_module("src.models.text_mil")

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    **{k: ("src.data.embedding_providers", k) for k in ("FinBERTEmbeddingProvider", "HFTransformerEmbeddingProvider", "PrecomputedEmbeddingProvider", "build_embedding_cache_metadata")},
    **{k: ("src.models.text_mil", k) for k in ("GatedAttentionMILTextEncoder", "NaiveMeanTextEncoder", "SetTransformerTextEncoder")},
    **{k: ("src.stage1.golden_snapshot", k) for k in ("DEFAULT_GOLDEN_INIT_WEIGHTS_PATH", "DEFAULT_GOLDEN_PATH", "GOLDEN_GRAD_GROUPS", "RETAINED_AGGREGATORS", "RETAINED_BACKBONES", "RETAINED_FUSIONS", "build_clean_golden_forecaster", "build_synthetic_golden_batch", "generate_or_load_golden_snapshot", "iter_canonical_golden_combos", "lookup_golden_combo", "resolve_golden_key", "run_stage1_5step_trajectory")},
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = val
    return val


__all__ = [
    "BUILTIN_BACKBONES", "DEFAULT_GOLDEN_INIT_WEIGHTS_PATH", "DEFAULT_GOLDEN_PATH", "GOLDEN_GRAD_GROUPS", "RETAINED_AGGREGATORS", "RETAINED_BACKBONES", "RETAINED_FUSIONS", "VALID_STAGE1_NORM_SCOPES", "AsymHARScaleHead", "DLinearBackbone", "DirectIQFQuantileHead", "EmbeddingProviderProtocol", "FinBERTEmbeddingProvider", "FusionProtocol", "FusionState", "GatedAttentionMILTextEncoder", "HFTransformerEmbeddingProvider", "IdentityFusion", "LinearQuantileHead", "MSGCAFusion", "NaiveMeanTextEncoder", "PatchTSTBackbone", "PrecomputedEmbeddingProvider", "QuantileHeadProtocol", "RevINSqrtHScaleHead", "ScaleHeadProtocol", "SetTransformerTextEncoder", "Stage1Forecaster", "Stage1NormScope", "Stage1Output", "TSBackboneProtocol", "TextBagAggregatorProtocol", "TimeMMDFusion", "TimeMixerBackbone", "TimeXerBackbone", "apply_excess_loss_ogm_ge", "build_clean_golden_forecaster", "build_embedding_cache_metadata", "build_synthetic_golden_batch", "compute_causal_news_scale_feats", "compute_causal_revin_regime_stats", "compute_ogm_excess_ratio", "compute_ogm_modulation_factor", "generate_or_load_golden_snapshot", "get_backbone_cls", "get_embedding_provider_cls", "get_fusion_cls", "get_head_cls", "get_scale_head_cls", "get_text_aggregator_cls", "iTransformerBackbone", "iter_canonical_golden_combos", "list_backbones", "list_embedding_providers", "list_fusions", "list_heads", "list_scale_heads", "list_text_aggregators", "lookup_golden_combo", "register_backbone", "register_embedding_provider", "register_fusion", "register_head", "register_scale_head", "register_text_aggregator", "resolve_golden_key", "run_stage1_5step_trajectory", "validate_stage1_norm_scope",
]
