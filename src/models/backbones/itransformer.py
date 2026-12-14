"""Clean iTransformer Stage 1 time-series backbone implementing ``TSBackboneProtocol``.

Grounded in:
- Liu et al. (ICLR 2024), *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*
  (`[models/TSmodels/iTransformer.pdf | pp. 3-5 | Sec. 3]`).
- Lim et al. (2021), *Temporal Fusion Transformers* (`[models/TSmodels/TFT_2021.pdf | p. 8 | Eqs. (6)-(8)]`).
"""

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
    """Lightweight TFT-style variate selection gate [models/TSmodels/TFT_2021.pdf | p. 8 | Eqs. (6)-(8)]."""
    fc1 = nn.Linear(d_model, d_model)
    fc2 = nn.Linear(d_model, d_model)
    nn.init.constant_(fc2.bias, 1.0)
    return nn.Sequential(fc1, nn.GELU(), fc2)


class iTransformerBackbone(nn.Module):
    """Pure inverted variate-token Transformer encoder without quantile or scale heads."""

    def __init__(
        self,
        seq_len: int = 96,
        d_endo: int = 3,
        d_exo: int = 19,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        use_instance_norm: bool = True,
        use_variate_emb: bool = False,
        norm_scope: BackboneNormScope = "target_only",
        post_ln: bool = False,
        *,
        exo_subset: Literal["all", "vol_macro"] = "all",
        variate_dropout: float = 0.0,
        use_var_gate: bool = False,
    ) -> None:
        super().__init__()
        if seq_len < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len and d_endo must be >= 1 and d_exo >= 0")
        if d_model < 1 or e_layers < 1 or d_ff < 1 or d_model % n_heads != 0:
            raise ValueError("Invalid Transformer dimensions or n_heads divisibility")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if exo_subset not in ("all", "vol_macro"):
            raise ValueError(
                f"Unsupported exo_subset {exo_subset!r}; expected 'all' or 'vol_macro'"
            )
        if not (0.0 <= float(variate_dropout) < 1.0):
            raise ValueError(f"variate_dropout must lie in [0, 1), got {variate_dropout}")
        validated_scope = validate_backbone_norm_scope(norm_scope)

        self.seq_len = int(seq_len)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.exo_subset: Literal["all", "vol_macro"] = exo_subset
        self.variate_dropout = float(variate_dropout)
        self.use_var_gate = bool(use_var_gate)
        self._exo_indices: tuple[int, ...] | None = (
            EXO_VOL_MACRO_INDICES
            if (self.exo_subset == "vol_macro" and self.d_exo > max(EXO_VOL_MACRO_INDICES))
            else None
        )
        self.eff_d_exo = (
            len(self._exo_indices) if self._exo_indices is not None else self.d_exo
        )
        self.n_vars = self.d_endo + self.eff_d_exo
        self.total_channels = self.n_vars
        self.d_model = int(d_model)
        self.d_token: int = self.d_model
        self.d_repr: int = self.d_model
        self.use_instance_norm = bool(use_instance_norm)
        self.use_variate_emb = bool(use_variate_emb)
        self.norm_scope: BackboneNormScope = validated_scope
        self.post_ln = bool(post_ln)

        # [models/TSmodels/iTransformer.pdf | p. 4 | Sec. 3] Variate tokenization
        self.variate_embed = nn.Linear(self.seq_len, self.d_model)
        self.variate_id_emb: nn.Parameter | None = (
            nn.Parameter(torch.randn(1, self.total_channels, self.d_model) * 0.02)
            if self.use_variate_emb
            else None
        )
        self.var_gate_net: nn.Sequential | None = (
            _build_var_gate_net(self.d_model) if self.use_var_gate else None
        )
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

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into target variate token ``[B, 1, d_model]``."""
        x_exo_enc = x_exo
        if x_exo_enc is not None and self._exo_indices is not None:
            assert x_exo_enc.shape == (x_endo.size(0), self.seq_len, self.d_exo), (
                f"Expected x_exo shape {(x_endo.size(0), self.seq_len, self.d_exo)}, "
                f"got {tuple(x_exo_enc.shape)}"
            )
            x_exo_enc = x_exo_enc[:, :, list(self._exo_indices)]

        x_num = prepare_numerical_input(
            x_endo, x_exo_enc, self.seq_len, self.d_endo, self.eff_d_exo
        )
        if self.use_instance_norm:
            x_num = selective_target_instance_norm(x_num, norm_scope=self.norm_scope)

        raw_tokens = self.variate_embed(x_num.transpose(1, 2))  # [B, C, D]
        if self.variate_id_emb is not None:
            raw_tokens = raw_tokens + self.variate_id_emb.to(
                device=raw_tokens.device, dtype=raw_tokens.dtype
            )
        variate_tokens = self.embed_dropout(raw_tokens)  # [B, C, D]

        if variate_tokens.size(1) > 1:
            target_tok_in = variate_tokens[:, 0:1, :]
            exo_tok_in = variate_tokens[:, 1:, :]
            if self.var_gate_net is not None:
                gate = torch.sigmoid(self.var_gate_net(exo_tok_in))
                exo_tok_in = gate * exo_tok_in
            if self.training and self.variate_dropout > 0.0:
                keep_prob = 1.0 - self.variate_dropout
                drop_mask = (
                    torch.rand(
                        (variate_tokens.size(0), exo_tok_in.size(1), 1),
                        device=variate_tokens.device,
                    )
                    < keep_prob
                ).to(dtype=exo_tok_in.dtype) / keep_prob
                exo_tok_in = exo_tok_in * drop_mask
            variate_tokens = torch.cat([target_tok_in, exo_tok_in], dim=1)

        encoded = self.encoder(variate_tokens)  # [B, C, D]
        target_tok = encoded[:, 0:1, :]  # [B, 1, D]
        assert target_tok.shape == (x_endo.size(0), 1, self.d_token)
        return target_tok

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, 1, d_model]`` target variate token into ``[B, d_model]``."""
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


__all__ = ["iTransformerBackbone"]
