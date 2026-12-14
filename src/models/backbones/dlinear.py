"""Clean DLinear Stage 1 time-series backbone implementing ``TSBackboneProtocol``.

Grounded in:
- Zeng et al. (AAAI 2023), *Are Transformers Effective for Time Series Forecasting?*
  (`[models/TSmodels/Linear.pdf | pp. 3-4 | Sec. 3.2]`).
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.backbones.norm import (
    BackboneNormScope,
    prepare_numerical_input,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)


class _SeriesDecomp(nn.Module):
    """Moving-average trend/seasonal decomposition [models/TSmodels/Linear.pdf | pp. 3-4 | Sec. 3.2]."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, L, C] -> seasonal, trend: [B, L, C]
        if self.kernel_size == 1:
            return torch.zeros_like(x), x

        left_pad = (self.kernel_size - 1) // 2
        right_pad = self.kernel_size // 2
        front = x[:, :1, :].expand(-1, left_pad, -1)
        end = x[:, -1:, :].expand(-1, right_pad, -1)
        x_padded = torch.cat([front, x, end], dim=1)  # [B, L + K - 1, C]
        trend = self.avg(x_padded.transpose(1, 2)).transpose(1, 2)  # [B, L, C]
        seasonal = x - trend
        return seasonal, trend


def _make_uniform_linear(in_features: int, out_features: int) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.constant_(layer.weight, 1.0 / in_features)
    nn.init.zeros_(layer.bias)
    return layer


class DLinearBackbone(nn.Module):
    """Pure DLinear seasonal/trend token encoder without quantile or scale heads."""

    def __init__(
        self,
        seq_len: int = 96,
        d_endo: int = 3,
        d_exo: int = 19,
        kernel_size: int = 25,
        d_model: int = 64,
        dropout: float = 0.0,
        use_instance_norm: bool = False,
        norm_scope: BackboneNormScope = "target_only",
        target_only_readout: bool = False,
    ) -> None:
        super().__init__()
        if seq_len < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len and d_endo must be >= 1 and d_exo >= 0")
        if int(kernel_size) < 1 or int(kernel_size) % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        if int(d_model) < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        validated_scope = validate_backbone_norm_scope(norm_scope)

        self.seq_len = int(seq_len)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.kernel_size = int(kernel_size)
        max_odd_kernel = self.seq_len if self.seq_len % 2 == 1 else max(1, self.seq_len - 1)
        self.eff_kernel = min(self.kernel_size, max_odd_kernel)
        self.d_model = int(d_model)
        self.dropout_p = float(dropout)
        self.use_instance_norm = bool(use_instance_norm)
        self.norm_scope: BackboneNormScope = validated_scope
        self.target_only_readout = bool(target_only_readout)

        self.d_token: int = self.d_model
        self.d_repr: int = self.d_model

        self.decomp = _SeriesDecomp(self.eff_kernel)
        self.token_seasonal = _make_uniform_linear(self.seq_len, self.d_model)
        self.token_trend = _make_uniform_linear(self.seq_len, self.d_model)
        self.token_channel_agg: nn.Linear | None = (
            None if self.target_only_readout else _make_uniform_linear(self.total_channels, 1)
        )

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, 1, d_token]`` representation tokens."""
        x_num = prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = selective_target_instance_norm(x_num, norm_scope=self.norm_scope)
        seasonal, trend = self.decomp(x_num)  # [B, L, C], [B, L, C]

        if self.target_only_readout:
            feat = self.token_seasonal(seasonal[:, :, 0]) + self.token_trend(
                trend[:, :, 0]
            )  # [B, d_model]
        else:
            assert self.token_channel_agg is not None
            per_ch_feat = self.token_seasonal(seasonal.transpose(1, 2)) + self.token_trend(
                trend.transpose(1, 2)
            )  # [B, C, d_model]
            feat = self.token_channel_agg(per_ch_feat.transpose(1, 2)).squeeze(-1)  # [B, d_model]

        tokens = feat.unsqueeze(1)  # [B, 1, d_model]
        assert tokens.shape == (x_endo.size(0), 1, self.d_token)
        return tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, 1, d_token]`` tokens into ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (1, self.d_token), (
            f"Expected tokens [B, 1, {self.d_token}], got {tuple(tokens.shape)}"
        )
        out = tokens.reshape(tokens.size(0), self.d_repr)
        assert out.shape == (tokens.size(0), self.d_repr)
        return out

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode and pool lookback into ``[B, d_repr]``."""
        return self.pool_tokens_to_repr(self.encode_tokens(x_endo, x_exo=x_exo))


__all__ = ["DLinearBackbone"]
