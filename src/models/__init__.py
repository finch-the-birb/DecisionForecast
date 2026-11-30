"""Forecasting heads, Stage 1 TimeXer-QR, baselines, Gated MIL text encoder, and quantile losses."""

from src.models.baselines_econometric import (
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    QRRidgeBaseline,
)
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    iTransformerQR,
)
from src.models.heads import LinearHead, QuantileHead, RegressionHead, build_head
from src.models.outputs import ModelOutput, compute_pred_loss
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
    quantile_huber_loss,
)
from src.models.text_mil import FinBERTLayerMixer, GatedAttentionMILTextEncoder
from src.models.timexer_qr import TimeXerQR

__all__ = [
    "STAGE1_QUANTILES",
    "CAViaRASBaseline",
    "DLinearQR",
    "FinBERTLayerMixer",
    "GJRGARCHSkewTBaseline",
    "GatedAttentionMILTextEncoder",
    "LinearHead",
    "ModelOutput",
    "PatchTSTQR",
    "QRRidgeBaseline",
    "QuantileHead",
    "RegressionHead",
    "Stage1QuantileHuberLoss",
    "TimeMMDLateFusionWrapper",
    "TimeXerQR",
    "build_head",
    "compute_pred_loss",
    "iTransformerQR",
    "non_crossing_penalty_general",
    "quantile_huber_loss",
]
