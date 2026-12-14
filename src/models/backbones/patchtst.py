"""Clean PatchTST Stage 1 time-series backbone implementing ``TSBackboneProtocol``.

Grounded in:
- Nie et al. (ICLR 2023), *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*
  (`[models/TSmodels/PatchTST.pdf | pp. 3-5 | Sec. 3]`).
"""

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

    def __init__(
        self,
        seq_len: int = 96,
        d_endo: int = 3,
        d_exo: int = 19,
        patch_len: int = 16,
        patch_stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        use_instance_norm: bool = True,
        norm_scope: BackboneNormScope = "target_only",
        channel_readout: PatchTSTChannelReadout = "agg",
        head_dropout: float = 0.0,
        post_ln: bool = False,
        pool_mode: Literal["mean_last", "flatten"] = "mean_last",
        use_replication_pad: bool = True,
    ) -> None:
        super().__init__()
        if seq_len < patch_len or patch_len < 1 or patch_stride < 1:
            raise ValueError(
                f"Invalid patching params: seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride}"
            )
        if not use_replication_pad and (int(seq_len) - int(patch_len)) % int(patch_stride) != 0:
            raise ValueError(
                f"(seq_len - patch_len) must be divisible by patch_stride when "
                f"use_replication_pad=False; got seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride}"
            )
        if d_endo < 1 or d_exo < 0 or d_model < 1 or e_layers < 1 or d_ff < 1:
            raise ValueError("d_endo, d_model, e_layers, d_ff must be >= 1 and d_exo >= 0")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not (0.0 <= float(head_dropout) < 1.0):
            raise ValueError(f"head_dropout must lie in [0, 1), got {head_dropout}")
        if channel_readout not in ("agg", "legacy_agg", "target_only", "weighted_concat"):
            raise ValueError(
                f"Unsupported channel_readout {channel_readout!r}; "
                "expected 'agg', 'legacy_agg', 'target_only', or 'weighted_concat'"
            )
        if pool_mode not in ("mean_last", "flatten"):
            raise ValueError(
                f"Unsupported pool_mode {pool_mode!r}; expected 'mean_last' or 'flatten'"
            )
        validated_scope = validate_backbone_norm_scope(norm_scope)

        self.seq_len = int(seq_len)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        self.d_model = int(d_model)
        self.use_replication_pad = bool(use_replication_pad)
        self.patch_pad: nn.ReplicationPad1d | None = (
            nn.ReplicationPad1d((0, self.patch_stride)) if self.use_replication_pad else None
        )
        # [models/TSmodels/PatchTST.pdf | p. 4 | Sec. 3.1] Right replication pad by S -> N_p patches
        self.n_patches = (
            (self.seq_len + self.patch_stride - self.patch_len) // self.patch_stride + 1
            if self.use_replication_pad
            else (self.seq_len - self.patch_len) // self.patch_stride + 1
        )
        self.use_instance_norm = bool(use_instance_norm)
        self.norm_scope: BackboneNormScope = validated_scope
        self.channel_readout: PatchTSTChannelReadout = channel_readout
        self.head_dropout_p = float(head_dropout)
        self.post_ln = bool(post_ln)
        self.pool_mode: Literal["mean_last", "flatten"] = pool_mode

        self.d_token: int = self.d_model
        self.d_repr: int = (
            2 * self.d_model if self.pool_mode == "mean_last" else self.n_patches * self.d_model
        )

        self.patch_proj = nn.Linear(self.patch_len, self.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, self.d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=(not self.post_ln),
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )
        self.head_drop = nn.Dropout(self.head_dropout_p)

        self.channel_agg: nn.Linear | None = None
        self.channel_weights: nn.Parameter | None = None
        if self.channel_readout == "target_only":
            pass
        elif self.channel_readout == "weighted_concat":
            self.channel_weights = nn.Parameter(
                torch.full((self.total_channels,), 1.0 / float(self.total_channels))
            )
        else:
            self.channel_agg = nn.Linear(self.total_channels, 1)

    def _encode_patch_channels(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        *,
        target_only: bool,
    ) -> torch.Tensor:
        x_num = prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = selective_target_instance_norm(x_num, norm_scope=self.norm_scope)
        bsz = x_num.size(0)
        x_sel = x_num[:, :, 0:1] if target_only else x_num
        n_ch = 1 if target_only else self.total_channels

        if self.patch_pad is not None:
            x_padded = self.patch_pad(x_sel.transpose(1, 2)).transpose(1, 2)  # [B, L + S, C_sel]
            padded_len = self.seq_len + self.patch_stride
        else:
            x_padded = x_sel
            padded_len = self.seq_len

        x_ci = x_padded.transpose(1, 2).reshape(bsz * n_ch, padded_len)
        patches = x_ci.unfold(
            dimension=1, size=self.patch_len, step=self.patch_stride
        )  # [B * C_sel, N_p, P]
        assert patches.shape == (bsz * n_ch, self.n_patches, self.patch_len)

        pos_emb = self.pos_emb.to(device=patches.device, dtype=patches.dtype)
        tokens = self.embed_dropout(self.patch_proj(patches) + pos_emb)  # [B * C_sel, N_p, D]
        encoded = self.encoder(tokens)  # [B * C_sel, N_p, D]
        if target_only:
            assert encoded.shape == (bsz, self.n_patches, self.d_model)
            return encoded
        return encoded.reshape(bsz, self.total_channels, self.n_patches, self.d_model)

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, N_p, d_model]`` patch tokens."""
        bsz = x_endo.size(0)
        if self.channel_readout == "target_only":
            tokens = self._encode_patch_channels(x_endo, x_exo, target_only=True)
            assert tokens.shape == (bsz, self.n_patches, self.d_token)
            return tokens

        encoded_4d = self._encode_patch_channels(x_endo, x_exo, target_only=False)
        if self.channel_readout == "weighted_concat":
            assert self.channel_weights is not None
            w = self.channel_weights.to(device=encoded_4d.device, dtype=encoded_4d.dtype)
            tokens = torch.einsum("bcnd,c->bnd", encoded_4d, w)
            assert tokens.shape == (bsz, self.n_patches, self.d_token)
            return tokens

        assert self.channel_agg is not None
        tokens = self.channel_agg(encoded_4d.permute(0, 2, 3, 1)).squeeze(-1)
        assert tokens.shape == (bsz, self.n_patches, self.d_token)
        return tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, N_p, d_model]`` patch tokens into ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_patches, self.d_token), (
            f"Expected tokens [B, {self.n_patches}, {self.d_token}], got {tuple(tokens.shape)}"
        )
        if self.pool_mode == "mean_last":
            pooled = torch.cat([tokens.mean(dim=1), tokens[:, -1, :]], dim=-1)
            out = self.head_drop(pooled)
            assert out.shape == (tokens.size(0), self.d_repr)
            return out
        out = self.head_drop(tokens.reshape(tokens.size(0), self.d_repr))
        assert out.shape == (tokens.size(0), self.d_repr)
        return out

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode and pool lookback into ``[B, d_repr]``."""
        return self.pool_tokens_to_repr(self.encode_tokens(x_endo, x_exo=x_exo))


__all__ = ["PatchTSTBackbone", "PatchTSTChannelReadout"]
