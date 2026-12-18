"""Clean PatchTST Stage 1 time-series backbone [models/TSmodels/PatchTST.pdf | pp. 3-5 | Sec. 3]."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from src.models.backbones.norm import (
    BackboneNormScope,
    prepare_numerical_input,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)

PatchTSTChannelReadout = Literal["agg", "legacy_agg", "target_only", "weighted_concat"]


class PatchTSTBackbone(nn.Module):
    """Pure channel-independent PatchTST encoder without quantile or scale heads."""

    _supports_return_tokens: bool = True

    def __init__(
        self, seq_len: int = 96, d_endo: int = 3, d_exo: int = 19, patch_len: int = 16, patch_stride: int = 8,
        d_model: int = 64, n_heads: int = 4, e_layers: int = 2, d_ff: int = 256, dropout: float = 0.1,
        use_instance_norm: bool = True, norm_scope: BackboneNormScope = "target_only",
        channel_readout: PatchTSTChannelReadout = "agg", head_dropout: float = 0.0, post_ln: bool = False,
        pool_mode: Literal["mean_last", "flatten"] = "mean_last", use_replication_pad: bool = True,
        *, allow_unsafe_norm_scope: bool = False,
    ) -> None:
        super().__init__()
        if seq_len < patch_len or patch_len < 1 or patch_stride < 1:
            raise ValueError(f"Invalid patching: seq_len={seq_len}, P={patch_len}, S={patch_stride}")
        if not use_replication_pad and (int(seq_len) - int(patch_len)) % int(patch_stride) != 0:
            raise ValueError("(seq_len - patch_len) must be divisible by patch_stride without pad")
        if min(d_endo, d_model, e_layers, d_ff) < 1 or d_exo < 0 or d_model % n_heads != 0:
            raise ValueError("Invalid PatchTST dimensions or d_model % n_heads != 0")
        if not (0.0 <= float(dropout) < 1.0) or not (0.0 <= float(head_dropout) < 1.0):
            raise ValueError("dropout and head_dropout must lie in [0, 1)")
        if channel_readout not in ("agg", "legacy_agg", "target_only", "weighted_concat") or pool_mode not in ("mean_last", "flatten"):
            raise ValueError("Unsupported channel_readout or pool_mode")
        validated_scope = validate_backbone_norm_scope(norm_scope, allow_unsafe_norm_scope=allow_unsafe_norm_scope)

        self.seq_len, self.d_endo, self.d_exo = int(seq_len), int(d_endo), int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.patch_len, self.patch_stride, self.d_model = int(patch_len), int(patch_stride), int(d_model)
        self.use_replication_pad = bool(use_replication_pad)
        self.patch_pad = nn.ReplicationPad1d((0, self.patch_stride)) if self.use_replication_pad else None
        self.n_patches = (
            (self.seq_len + self.patch_stride - self.patch_len) // self.patch_stride + 1
            if self.use_replication_pad else (self.seq_len - self.patch_len) // self.patch_stride + 1
        )
        self.use_instance_norm, self.post_ln = bool(use_instance_norm), bool(post_ln)
        self.norm_scope: BackboneNormScope = validated_scope
        self.allow_unsafe_norm_scope = bool(allow_unsafe_norm_scope)
        self.channel_readout: PatchTSTChannelReadout = channel_readout
        self.head_dropout_p = float(head_dropout)
        self.pool_mode: Literal["mean_last", "flatten"] = pool_mode
        self.d_token: int = self.d_model
        self.d_repr: int = 2 * self.d_model if self.pool_mode == "mean_last" else self.n_patches * self.d_model

        self.patch_proj = nn.Linear(self.patch_len, self.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, self.d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=(not self.post_ln),
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers, norm=nn.LayerNorm(self.d_model), enable_nested_tensor=False)
        self.head_drop = nn.Dropout(self.head_dropout_p)

        self.channel_agg: nn.Linear | None = None
        self.channel_weights: nn.Parameter | None = None
        if self.channel_readout == "weighted_concat":
            self.channel_weights = nn.Parameter(torch.full((self.total_channels,), 1.0 / float(self.total_channels)))
        elif self.channel_readout != "target_only":
            self.channel_agg = nn.Linear(self.total_channels, 1)

    def _encode_patch_channels(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None, *, target_only: bool) -> torch.Tensor:
        x_num = prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = selective_target_instance_norm(x_num, norm_scope=self.norm_scope, allow_unsafe_norm_scope=self.allow_unsafe_norm_scope)
        bsz, n_ch = x_num.size(0), (1 if target_only else self.total_channels)
        x_sel = x_num[:, :, 0:1] if target_only else x_num
        if self.patch_pad is not None:
            x_padded, padded_len = self.patch_pad(x_sel.transpose(1, 2)).transpose(1, 2), self.seq_len + self.patch_stride
        else:
            x_padded, padded_len = x_sel, self.seq_len
        patches = x_padded.transpose(1, 2).reshape(bsz * n_ch, padded_len).unfold(dimension=1, size=self.patch_len, step=self.patch_stride)
        encoded = self.encoder(self.embed_dropout(self.patch_proj(patches) + self.pos_emb.to(device=patches.device, dtype=patches.dtype)))
        return encoded if target_only else encoded.reshape(bsz, self.total_channels, self.n_patches, self.d_model)

    def encode_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor:
        if self.channel_readout == "target_only":
            return self._encode_patch_channels(x_endo, x_exo, target_only=True)
        encoded_4d = self._encode_patch_channels(x_endo, x_exo, target_only=False)
        if self.channel_readout == "weighted_concat":
            assert self.channel_weights is not None
            return torch.einsum("bcnd,c->bnd", encoded_4d, self.channel_weights.to(device=encoded_4d.device, dtype=encoded_4d.dtype))
        assert self.channel_agg is not None
        return self.channel_agg(encoded_4d.permute(0, 2, 3, 1)).squeeze(-1)

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_patches, self.d_token)
        if self.pool_mode == "mean_last":
            return self.head_drop(torch.cat([tokens.mean(dim=1), tokens[:, -1, :]], dim=-1))
        return self.head_drop(tokens.reshape(tokens.size(0), self.d_repr))

    def forward(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, *, return_tokens: bool = False
    ) -> torch.Tensor:
        tokens = self.encode_tokens(x_endo, x_exo=x_exo)
        return tokens if return_tokens else self.pool_tokens_to_repr(tokens)


__all__ = ["PatchTSTBackbone", "PatchTSTChannelReadout"]
