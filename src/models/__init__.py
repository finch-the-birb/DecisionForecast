"""Stage 1 econometric/tabular baselines, quantile losses, heads, text aggregators, and backbones."""
from src.models import backbones
from src.models.baselines_econometric import (
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    GJRGARCHTelemetry,
    GJRGARCHXSkewTBaseline,
    QRRidgeBaseline,
)
from src.models.baselines_tabular import LightGBMQRBaseline
from src.models.direct_quantile_heads import (
    NEWS_SCALE_FEAT_DIM,
    DirectIQFHead,
    NeuralHorizonScaleHead,
    compute_causal_revin_regime_stats,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedCRPSWinklerLoss,
    ScaleNormalizedTrapezoidalCRPSLoss,
    chernozhukov_sort_eval_only,
    non_crossing_penalty_general,
    pinball_loss,
    quantile_huber_loss,
    trapezoidal_quantile_weights,
)
from src.models.text_mil import (
    FinBERTLayerMixer,
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)

__all__ = [
    "NEWS_SCALE_FEAT_DIM", "STAGE1_QUANTILES", "CAViaRASBaseline", "DirectIQFHead", "FinBERTLayerMixer", "GJRGARCHSkewTBaseline", "GJRGARCHTelemetry", "GJRGARCHXSkewTBaseline",
    "GatedAttentionMILTextEncoder", "LightGBMQRBaseline", "NaiveMeanTextEncoder", "NeuralHorizonScaleHead", "QRRidgeBaseline", "ScaleNormalizedCRPSWinklerLoss", "ScaleNormalizedTrapezoidalCRPSLoss",
    "SetTransformerTextEncoder", "backbones", "chernozhukov_sort_eval_only", "compute_causal_revin_regime_stats", "non_crossing_penalty_general", "pinball_loss", "quantile_huber_loss", "trapezoidal_quantile_weights",
]
