"""Clean iTransformer Stage 1 time-series backbone [models/TSmodels/iTransformer.pdf | pp. 3-5 | Sec. 3]."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from src.features.orthogonal_basis import EXO_VOL_MACRO_INDICES
from src.models.backbones.norm import (
    BackboneNormScope,
    prepare_numerical_input,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)


def _build_var_gate_net(d_model: int) -> nn.Sequential:
    fc1, fc2 = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
    nn.init.constant_(fc2.bias, 1.0)
    return nn.Sequential(fc1, nn.GELU(), fc2)


class iTransformerBackbone(nn.Module):
    """Pure inverted variate-token Transformer encoder without quantile or scale heads."""

    _supports_return_tokens: bool = True

    def __init__(
        self, seq_len: int = 96, d_endo: int = 3, d_exo: int = 19, d_model: int = 64, n_heads: int = 4,
        e_layers: int = 2, d_ff: int = 256, dropout: float = 0.1, use_instance_norm: bool = True,
        use_variate_emb: bool = False, norm_scope: BackboneNormScope = "target_only", post_ln: bool = False, *,
        exo_subset: Literal["all", "vol_macro"] = "all", variate_dropout: float = 0.0, use_var_gate: bool = False,
        allow_unsafe_norm_scope: bool = False,
    ) -> None:
        super().__init__()
        if seq_len < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len and d_endo must be >= 1 and d_exo >= 0")
        if min(d_model, e_layers, d_ff) < 1 or d_model % n_heads != 0:
            raise ValueError("Invalid Transformer dimensions or n_heads divisibility")
        if not (0.0 <= float(dropout) < 1.0) or not (0.0 <= float(variate_dropout) < 1.0) or exo_subset not in ("all", "vol_macro"):
            raise ValueError("Invalid dropout, variate_dropout, or exo_subset")
        validated_scope = validate_backbone_norm_scope(norm_scope, allow_unsafe_norm_scope=allow_unsafe_norm_scope)

        self.seq_len, self.d_endo, self.d_exo = int(seq_len), int(d_endo), int(d_exo)
        self.exo_subset: Literal["all", "vol_macro"] = exo_subset
        self.variate_dropout, self.use_var_gate = float(variate_dropout), bool(use_var_gate)
        self._exo_indices: tuple[int, ...] | None = (
            EXO_VOL_MACRO_INDICES if (self.exo_subset == "vol_macro" and self.d_exo > max(EXO_VOL_MACRO_INDICES)) else None
        )
        self.eff_d_exo = len(self._exo_indices) if self._exo_indices is not None else self.d_exo
        self.n_vars = self.d_endo + self.eff_d_exo
        self.total_channels = self.n_vars
        self.d_model = int(d_model)
        self.d_token, self.d_repr = self.d_model, self.d_model
        self.use_instance_norm, self.use_variate_emb, self.post_ln = bool(use_instance_norm), bool(use_variate_emb), bool(post_ln)
        self.norm_scope: BackboneNormScope = validated_scope
        self.allow_unsafe_norm_scope = bool(allow_unsafe_norm_scope)

        self.variate_embed = nn.Linear(self.seq_len, self.d_model)
        self.variate_id_emb = nn.Parameter(torch.randn(1, self.total_channels, self.d_model) * 0.02) if self.use_variate_emb else None
        self.var_gate_net = _build_var_gate_net(self.d_model) if self.use_var_gate else None
        self.embed_dropout = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=(not self.post_ln),
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers, norm=nn.LayerNorm(self.d_model), enable_nested_tensor=False)

    def encode_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor:
        x_exo_enc = x_exo
        if x_exo_enc is not None and self._exo_indices is not None:
            assert x_exo_enc.shape == (x_endo.size(0), self.seq_len, self.d_exo)
            x_exo_enc = x_exo_enc[:, :, list(self._exo_indices)]
        x_num = prepare_numerical_input(x_endo, x_exo_enc, self.seq_len, self.d_endo, self.eff_d_exo)
        if self.use_instance_norm:
            x_num = selective_target_instance_norm(x_num, norm_scope=self.norm_scope, allow_unsafe_norm_scope=self.allow_unsafe_norm_scope)

        raw_tokens = self.variate_embed(x_num.transpose(1, 2))
        if self.variate_id_emb is not None:
            raw_tokens = raw_tokens + self.variate_id_emb.to(device=raw_tokens.device, dtype=raw_tokens.dtype)
        variate_tokens = self.embed_dropout(raw_tokens)

        if variate_tokens.size(1) > 1:
            target_tok_in, exo_tok_in = variate_tokens[:, 0:1, :], variate_tokens[:, 1:, :]
            if self.var_gate_net is not None:
                exo_tok_in = torch.sigmoid(self.var_gate_net(exo_tok_in)) * exo_tok_in
            if self.training and self.variate_dropout > 0.0:
                keep = 1.0 - self.variate_dropout
                exo_tok_in = exo_tok_in * ((torch.rand((variate_tokens.size(0), exo_tok_in.size(1), 1), device=variate_tokens.device) < keep).to(dtype=exo_tok_in.dtype) / keep)
            variate_tokens = torch.cat([target_tok_in, exo_tok_in], dim=1)

        return self.encoder(variate_tokens)[:, 0:1, :]

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.ndim == 3 and tokens.shape[1:] == (1, self.d_token)
        return tokens.reshape(tokens.size(0), self.d_repr)

    def forward(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, *, return_tokens: bool = False
    ) -> torch.Tensor:
        tokens = self.encode_tokens(x_endo, x_exo=x_exo)
        return tokens if return_tokens else self.pool_tokens_to_repr(tokens)


__all__ = ["iTransformerBackbone"]
