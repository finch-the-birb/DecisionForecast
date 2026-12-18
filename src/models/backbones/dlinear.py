"""Clean DLinear Stage 1 time-series backbone [models/TSmodels/Linear.pdf | pp. 3-4 | Sec. 3.2]."""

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
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kernel_size == 1:
            return torch.zeros_like(x), x
        left_pad, right_pad = (self.kernel_size - 1) // 2, self.kernel_size // 2
        x_padded = torch.cat([x[:, :1, :].expand(-1, left_pad, -1), x, x[:, -1:, :].expand(-1, right_pad, -1)], dim=1)
        trend = self.avg(x_padded.transpose(1, 2)).transpose(1, 2)
        return x - trend, trend


def _make_uniform_linear(in_features: int, out_features: int) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.constant_(layer.weight, 1.0 / in_features)
    nn.init.zeros_(layer.bias)
    return layer


class DLinearBackbone(nn.Module):
    """Pure DLinear seasonal/trend token encoder without quantile or scale heads."""

    _supports_return_tokens: bool = True

    def __init__(
        self, seq_len: int = 96, d_endo: int = 3, d_exo: int = 19, kernel_size: int = 25,
        d_model: int = 64, dropout: float = 0.0, use_instance_norm: bool = False,
        norm_scope: BackboneNormScope = "target_only", target_only_readout: bool = False,
        *, allow_unsafe_norm_scope: bool = False,
    ) -> None:
        super().__init__()
        if seq_len < 1 or d_endo < 1 or d_exo < 0 or int(d_model) < 1:
            raise ValueError("Invalid DLinearBackbone dimensions")
        if int(kernel_size) < 1 or int(kernel_size) % 2 == 0 or not (0.0 <= float(dropout) < 1.0):
            raise ValueError("Invalid kernel_size or dropout")
        validated_scope = validate_backbone_norm_scope(norm_scope, allow_unsafe_norm_scope=allow_unsafe_norm_scope)

        self.seq_len, self.d_endo, self.d_exo = int(seq_len), int(d_endo), int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.kernel_size = int(kernel_size)
        self.eff_kernel = min(self.kernel_size, self.seq_len if self.seq_len % 2 == 1 else max(1, self.seq_len - 1))
        self.d_model, self.dropout_p = int(d_model), float(dropout)
        self.use_instance_norm, self.target_only_readout = bool(use_instance_norm), bool(target_only_readout)
        self.norm_scope: BackboneNormScope = validated_scope
        self.allow_unsafe_norm_scope = bool(allow_unsafe_norm_scope)
        self.d_token, self.d_repr = self.d_model, self.d_model

        self.decomp = _SeriesDecomp(self.eff_kernel)
        self.token_seasonal = _make_uniform_linear(self.seq_len, self.d_model)
        self.token_trend = _make_uniform_linear(self.seq_len, self.d_model)
        self.token_channel_agg: nn.Linear | None = None if self.target_only_readout else _make_uniform_linear(self.total_channels, 1)

    def encode_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor:
        x_num = prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = selective_target_instance_norm(x_num, norm_scope=self.norm_scope, allow_unsafe_norm_scope=self.allow_unsafe_norm_scope)
        seasonal, trend = self.decomp(x_num)
        if self.target_only_readout:
            feat = self.token_seasonal(seasonal[:, :, 0]) + self.token_trend(trend[:, :, 0])
        else:
            assert self.token_channel_agg is not None
            per_ch = self.token_seasonal(seasonal.transpose(1, 2)) + self.token_trend(trend.transpose(1, 2))
            feat = self.token_channel_agg(per_ch.transpose(1, 2)).squeeze(-1)
        return feat.unsqueeze(1)

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.ndim == 3 and tokens.shape[1:] == (1, self.d_token)
        return tokens.reshape(tokens.size(0), self.d_repr)

    def forward(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, *, return_tokens: bool = False
    ) -> torch.Tensor:
        tokens = self.encode_tokens(x_endo, x_exo=x_exo)
        return tokens if return_tokens else self.pool_tokens_to_repr(tokens)


__all__ = ["DLinearBackbone"]
