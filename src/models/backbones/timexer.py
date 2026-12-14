"""Clean M1 TimeXer Stage 1 time-series backbone implementing ``TSBackboneProtocol``.

Grounded in:
- Wang et al. (NeurIPS 2024), *TimeXer* (`[models/TSmodels/TimeXer.pdf | pp. 4-6 | Eqs. (1)-(8)]`).
- Lim et al. (2021), *Temporal Fusion Transformers* (`[models/TSmodels/TFT_2021.pdf | p. 8 | Eqs. (6)-(8)]`).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

from src.features.orthogonal_basis import EXO_VOL_MACRO_INDICES
from src.models.backbones.norm import (
    BackboneNormScope,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)


def _sinusoidal_pos_encoding(length: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(length, d_model, dtype=torch.float32)
    position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(-1)])
    return pe.unsqueeze(0)  # [1, N_p, D]


class _TimeXerBlock(nn.Module):
    """Pre-LN self-attention on ``[E_patch; g]`` + exogenous cross-attention on ``g`` + FFN."""

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float, use_cross_attn: bool
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn: nn.MultiheadAttention | None = (
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            if use_cross_attn
            else None
        )
        self.norm2: nn.LayerNorm | None = nn.LayerNorm(d_model) if use_cross_attn else None
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, patches: torch.Tensor, g: torch.Tensor, v_exo: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [models/TSmodels/TimeXer.pdf | p. 5 | Eq. (5)] Pre-LN self-attention over [P; G]
        tokens = torch.cat([patches, g], dim=1)  # [B, N_p + 1, D]
        tokens_norm = self.norm1(tokens)
        sa_out, _ = self.self_attn(tokens_norm, tokens_norm, tokens_norm, need_weights=False)
        tokens = tokens + self.dropout(sa_out)
        patches, g = tokens[:, :-1, :], tokens[:, -1:, :]

        # [models/TSmodels/TimeXer.pdf | p. 5 | Eq. (6)] Variate-to-global cross-attention
        if self.cross_attn is not None and self.norm2 is not None and v_exo is not None:
            ca_out, _ = self.cross_attn(self.norm2(g), v_exo, v_exo, need_weights=False)
            g = g + self.dropout(ca_out)

        # [models/TSmodels/TimeXer.pdf | p. 6 | Eq. (7)] Pre-LN FFN
        y = torch.cat([patches, g], dim=1)  # [B, N_p + 1, D]
        y = y + self.ffn(self.norm3(y))
        return y[:, :-1, :], y[:, -1:, :]


class TimeXerBackbone(nn.Module):
    """Pure M1 TimeXer endogenous-patch + exogenous-variate encoder without heads."""

    pos_emb: torch.Tensor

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
        endo_ret_idx: int = 0,
        endo_target_only_to_exo: bool = False,
        *,
        use_instance_norm: bool = False,
        norm_scope: BackboneNormScope = "none",
        exo_norm_scope: str = "none",
        exo_subset: Literal["all", "vol_macro"] = "all",
        variate_dropout: float = 0.0,
        use_var_gate: bool = False,
        use_exo_var_id_emb: bool = False,
        use_replication_pad: bool = False,
        replication_pad: bool | None = None,
        pool_mode: Literal["flatten", "mean_last"] = "flatten",
    ) -> None:
        super().__init__()
        resolved_rep_pad = use_replication_pad if replication_pad is None else bool(replication_pad)
        validated_scope = validate_backbone_norm_scope(norm_scope)
        if exo_norm_scope != "none":
            raise ValueError(
                f"Unsupported exo_norm_scope {exo_norm_scope!r}; expected 'none' (never normalize x_exo)"
            )
        if exo_subset not in ("all", "vol_macro"):
            raise ValueError(f"Unsupported exo_subset {exo_subset!r}; expected 'all' or 'vol_macro'")
        if not (0.0 <= float(dropout) < 1.0) or not (0.0 <= float(variate_dropout) < 1.0):
            raise ValueError("dropout and variate_dropout must lie in [0, 1)")
        if pool_mode not in ("flatten", "mean_last"):
            raise ValueError(f"Unsupported pool_mode {pool_mode!r}; expected 'flatten' or 'mean_last'")
        if patch_len <= 0 or patch_stride <= 0 or seq_len < patch_len:
            raise ValueError(f"Invalid patching: seq_len={seq_len}, P={patch_len}, S={patch_stride}")
        if not resolved_rep_pad and (int(seq_len) - int(patch_len)) % int(patch_stride) != 0:
            raise ValueError("(seq_len - patch_len) must be divisible by patch_stride without pad")
        if d_endo < 1 or d_exo < 0 or d_model < 1 or e_layers < 1 or d_ff < 1 or d_model % n_heads != 0:
            raise ValueError("Invalid dimensions or d_model % n_heads != 0")
        if not 0 <= int(endo_ret_idx) < int(d_endo):
            raise ValueError(f"endo_ret_idx={endo_ret_idx} out of bounds for d_endo={d_endo}")

        self.seq_len, self.d_endo, self.d_exo = int(seq_len), int(d_endo), int(d_exo)
        self.patch_len, self.patch_stride, self.d_model = int(patch_len), int(patch_stride), int(d_model)
        self.endo_ret_idx = int(endo_ret_idx)
        self.endo_target_only_to_exo = bool(endo_target_only_to_exo)
        self.use_instance_norm = bool(use_instance_norm)
        self.norm_scope: BackboneNormScope = validated_scope
        self.exo_norm_scope: Literal["none"] = "none"
        self.exo_subset: Literal["all", "vol_macro"] = exo_subset
        self.variate_dropout = float(variate_dropout)
        self.use_var_gate = bool(use_var_gate)
        self.use_exo_var_id_emb = bool(use_exo_var_id_emb)
        self.use_replication_pad = bool(resolved_rep_pad)
        self.pool_mode: Literal["flatten", "mean_last"] = pool_mode

        self._exo_indices: tuple[int, ...] | None = (
            EXO_VOL_MACRO_INDICES
            if (self.exo_subset == "vol_macro" and self.d_exo > max(EXO_VOL_MACRO_INDICES))
            else None
        )
        self.enc_d_exo = len(self._exo_indices) if self._exo_indices is not None else self.d_exo
        self.patch_pad: nn.ReplicationPad1d | None = (
            nn.ReplicationPad1d((0, self.patch_stride)) if self.use_replication_pad else None
        )
        self.n_patches = (
            (self.seq_len + self.patch_stride - self.patch_len) // self.patch_stride + 1
            if self.use_replication_pad
            else (self.seq_len - self.patch_len) // self.patch_stride + 1
        )
        self.d_token: int = self.d_model
        self.d_repr: int = (
            2 * self.d_model if self.pool_mode == "mean_last" else (self.n_patches + 1) * self.d_model
        )

        route_aux_endo = self.endo_target_only_to_exo and self.d_endo > 1
        patch_channels = 1 if route_aux_endo else self.d_endo
        self.eff_d_exo = self.enc_d_exo + ((self.d_endo - 1) if route_aux_endo else 0)
        use_cross = self.eff_d_exo > 0

        self.patch_proj = nn.Linear(patch_channels * self.patch_len, self.d_model)
        self.register_buffer(
            "pos_emb", _sinusoidal_pos_encoding(self.n_patches, self.d_model), persistent=False
        )
        self.global_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)
        self.exo_dropout = nn.Dropout(dropout)

        if use_cross and self.use_var_gate:
            gate_fc1 = nn.Linear(self.d_model, self.d_model)
            gate_fc2 = nn.Linear(self.d_model, self.d_model)
            nn.init.constant_(gate_fc2.bias, 1.0)
            self.var_gate_net: nn.Sequential | None = nn.Sequential(gate_fc1, nn.GELU(), gate_fc2)
        else:
            self.var_gate_net = None

        self.exo_embed: nn.Linear | None = nn.Linear(self.seq_len, self.d_model) if use_cross else None
        self.exo_var_id_emb: nn.Parameter | None = (
            nn.Parameter(torch.randn(1, self.eff_d_exo, self.d_model) * 0.02)
            if (use_cross and self.use_exo_var_id_emb)
            else None
        )
        self.layers = nn.ModuleList(
            [_TimeXerBlock(self.d_model, n_heads, d_ff, dropout, use_cross) for _ in range(e_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    @property
    def exo_proj(self) -> nn.Linear | None:
        return self.exo_embed

    @property
    def exo_gate_net(self) -> nn.Sequential | None:
        return self.var_gate_net

    def _split_endo_target_and_aux(
        self, x_endo: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.endo_target_only_to_exo or self.d_endo <= 1:
            return x_endo, None
        r = self.endo_ret_idx
        aux = torch.cat([x_endo[:, :, :r], x_endo[:, :, r + 1 :]], dim=-1)
        return x_endo[:, :, r : r + 1], aux

    def _encode_exogenous(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None, x_endo_aux: torch.Tensor | None
    ) -> torch.Tensor | None:
        if self.exo_embed is None:
            return None
        bsz = x_endo.size(0)
        if self.d_exo > 0:
            if x_exo is None:
                exo_raw = x_endo.new_zeros((bsz, self.seq_len, self.d_exo))
            else:
                assert x_exo.shape == (bsz, self.seq_len, self.d_exo)
                exo_raw = x_exo.to(device=x_endo.device, dtype=x_endo.dtype)
            exo_sel = (
                exo_raw[:, :, list(self._exo_indices)] if self._exo_indices is not None else exo_raw
            )
            exo_in = torch.cat([x_endo_aux, exo_sel], dim=-1) if x_endo_aux is not None else exo_sel
        else:
            assert x_endo_aux is not None
            exo_in = x_endo_aux

        assert exo_in.shape == (bsz, self.seq_len, self.eff_d_exo)
        v_num = self.exo_embed(exo_in.transpose(1, 2))  # [B, eff_d_exo, D]
        if self.exo_var_id_emb is not None:
            v_num = v_num + self.exo_var_id_emb.to(device=v_num.device, dtype=v_num.dtype)
        v_num = self.exo_dropout(v_num)
        if self.var_gate_net is not None:
            v_num = torch.sigmoid(self.var_gate_net(v_num)) * v_num
        if self.training and self.variate_dropout > 0.0 and v_num.size(1) > 0:
            keep_prob = 1.0 - self.variate_dropout
            drop_mask = (
                torch.rand((v_num.size(0), v_num.size(1), 1), device=v_num.device) < keep_prob
            ).to(dtype=v_num.dtype) / keep_prob
            v_num = v_num * drop_mask
        return v_num

    def encode_tokens(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, N_p + 1, d_model]`` patch + global tokens."""
        assert x_endo.ndim == 3 and x_endo.shape[1:] == (self.seq_len, self.d_endo)
        bsz = x_endo.size(0)
        x_endo_in = (
            selective_target_instance_norm(
                x_endo, norm_scope=self.norm_scope, target_idx=self.endo_ret_idx
            )
            if (self.use_instance_norm and self.norm_scope == "target_only")
            else x_endo
        )
        patch_input, x_endo_aux = self._split_endo_target_and_aux(x_endo_in)
        if self.patch_pad is not None:
            patch_input = self.patch_pad(patch_input.transpose(1, 2)).transpose(1, 2)

        patches = patch_input.unfold(dimension=1, size=self.patch_len, step=self.patch_stride)
        patches_flat = patches.reshape(bsz, self.n_patches, patch_input.size(-1) * self.patch_len)
        pos_emb = self.pos_emb.to(device=x_endo.device, dtype=x_endo.dtype)
        patch_emb = self.embed_dropout(self.patch_proj(patches_flat) + pos_emb)  # [B, N_p, D]
        g = self.global_token.expand(bsz, 1, self.d_model).to(dtype=x_endo.dtype)  # [B, 1, D]

        v_exo = self._encode_exogenous(x_endo_in, x_exo, x_endo_aux)
        for layer in self.layers:
            patch_emb, g = layer(patch_emb, g, v_exo)

        enc_tokens = self.final_norm(torch.cat([patch_emb, g], dim=1))  # [B, N_p + 1, D]
        assert enc_tokens.shape == (bsz, self.n_patches + 1, self.d_token)
        return enc_tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, N_p + 1, d_model]`` tokens into ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_patches + 1, self.d_token)
        if self.pool_mode == "mean_last":
            out = torch.cat([tokens.mean(dim=1), tokens[:, -1, :]], dim=-1)
        else:
            out = tokens.reshape(tokens.size(0), self.d_repr)
        assert out.shape == (tokens.size(0), self.d_repr)
        return out

    def forward(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor:
        return self.pool_tokens_to_repr(self.encode_tokens(x_endo, x_exo=x_exo))


__all__ = ["TimeXerBackbone"]
