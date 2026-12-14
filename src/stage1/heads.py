"""Stage 1 plug-in quantile and horizon-scale heads implementing Stage 1 protocols."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from src.features.orthogonal_basis import EXO_IDX_VIX_LOG_LEVEL
from src.models.direct_quantile_heads import (
    NEWS_SCALE_FEAT_DIM,
    DirectIQFHead,
    NeuralHorizonScaleHead,
    compute_causal_revin_regime_stats,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles
from src.stage1.registry import register_head, register_scale_head


@register_head("direct_iqf")
class DirectIQFQuantileHead(DirectIQFHead):
    """Median-centered non-crossing Incremental Quantile Function head."""

    def forward_raw_logits(self, h_repr: torch.Tensor, *, regime_stats: torch.Tensor | None = None) -> torch.Tensor:
        return super().forward_raw_logits(h_repr, regime_stats=regime_stats)

    def forward(
        self, h_repr: torch.Tensor, *, regime_stats: torch.Tensor | None = None, return_raw_logits: bool = False
    ) -> torch.Tensor:
        raw_logits = self.forward_raw_logits(h_repr, regime_stats=regime_stats)
        return raw_logits if return_raw_logits else self.reconstruct_from_logits(raw_logits)


@register_head("linear")
class LinearQuantileHead(nn.Module):
    """Flat direct linear projection mapping ``h_repr [B, d_in]`` to ``q_tilde [B, H, Q]``."""

    def __init__(self, d_in: int, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES) -> None:
        super().__init__()
        if int(d_in) < 1 or int(horizon) < 1:
            raise ValueError(f"d_in ({d_in}) and horizon ({horizon}) must be >= 1")
        self.d_in, self.horizon = int(d_in), int(horizon)
        self.quantiles: tuple[float, ...] = _validate_quantiles(quantiles)
        self.n_quantiles: int = len(self.quantiles)
        self.proj = nn.Linear(self.d_in, self.horizon * self.n_quantiles)

    def forward(self, h_repr: torch.Tensor, *, regime_stats: torch.Tensor | None = None) -> torch.Tensor:
        del regime_stats
        if h_repr.ndim != 2 or h_repr.size(1) != self.d_in:
            raise ValueError(f"Expected h_repr shape [B, {self.d_in}], got {tuple(h_repr.shape)}")
        return self.proj(h_repr).reshape(h_repr.size(0), self.horizon, self.n_quantiles)


@register_scale_head("asym_har_v2")
class AsymHARScaleHead(NeuralHorizonScaleHead):
    """Causal asymmetric HAR multi-horizon volatility scale head producing ``sigma_h [B, H]``."""

    def __init__(
        self, horizon: int = 10, hidden_dim: int = 32, max_log_scale: float = 1.0,
        vix_exo_idx: int = EXO_IDX_VIX_LOG_LEVEL, endo_ret_idx: int = 0, *, d_enc: int = 0,
        enc_gate_init: float = 0.5, use_news_scale: bool = False, d_news_scale: int = NEWS_SCALE_FEAT_DIM,
        news_gate_init: float = 0.5, scale_gate_init: float = 0.0,
    ) -> None:
        super().__init__(
            horizon=horizon, hidden_dim=hidden_dim, max_log_scale=max_log_scale,
            vix_exo_idx=vix_exo_idx, endo_ret_idx=endo_ret_idx, scale_source="revin_neural",
            scale_feature_mode="asym_har_v2", d_enc=d_enc, enc_gate_init=enc_gate_init,
            use_news_scale=use_news_scale, d_news_scale=d_news_scale,
            news_gate_init=news_gate_init, scale_gate_init=scale_gate_init,
        )


@register_scale_head("revin_sqrt_h")
class RevINSqrtHScaleHead(nn.Module):
    """Parameter-free causal diffusion horizon scale ``sqrt(h) * revin_sigma`` (``[B, H]``)."""

    _sqrt_h: torch.Tensor

    def __init__(self, horizon: int = 10) -> None:
        super().__init__()
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon: int = int(horizon)
        self.register_buffer("_sqrt_h", torch.arange(1, self.horizon + 1, dtype=torch.float32).sqrt().view(1, self.horizon), persistent=False)

    def forward(
        self, *, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None, regime_stats: torch.Tensor | None = None,
        h_enc: torch.Tensor | None = None, news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del x_exo, gjr_cum_sigma, regime_stats, h_enc, news_scale_feats
        if x_endo.ndim != 3:
            raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
        bsz, sqrt_h = x_endo.size(0), self._sqrt_h.to(device=x_endo.device, dtype=x_endo.dtype)
        if revin_sigma is None:
            return sqrt_h.expand(bsz, self.horizon)
        if revin_sigma.shape != (bsz,):
            raise ValueError(f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}")
        return sqrt_h * revin_sigma.to(device=x_endo.device, dtype=x_endo.dtype).clamp_min(1e-6).view(bsz, 1)


__all__ = ["AsymHARScaleHead", "DirectIQFQuantileHead", "LinearQuantileHead", "RevINSqrtHScaleHead", "compute_causal_revin_regime_stats"]
