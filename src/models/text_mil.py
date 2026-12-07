"""FinBERT layer mixer, regularized bottleneck, Gated Attention MIL, and Naive Mean text encoders."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


class FinBERTLayerMixer(nn.Module):
    """Select FinBERT layer 11 or learnable ELMo-style Scalar Mix across 4 top layers.

    Grounds 768D hidden size and 12-layer BERT-base structure in
    [FinBERT_Araci_2019.pdf | p. 4 | §3.1.5].
    """

    def __init__(
        self,
        layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        if layer_mode not in ("layer11", "scalar_mix"):
            raise ValueError(f"layer_mode must be 'layer11' or 'scalar_mix', got {layer_mode!r}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.layer_mode = layer_mode
        self.n_layers = int(n_layers)

        if layer_mode == "scalar_mix":
            self.layer_weights = nn.Parameter(torch.zeros(self.n_layers))
            self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer_mode == "layer11":
            # x: [..., 768]
            assert x.ndim >= 1, f"Expected >= 1D tensor for layer11, got {x.shape}"
            return x

        # x: [..., n_layers, 768] -> gamma * sum_l softmax(w)_l * h_l
        assert x.ndim >= 2 and x.shape[-2] == self.n_layers, (
            f"Expected [..., {self.n_layers}, D] for scalar_mix, got {x.shape}"
        )
        weights = torch.softmax(self.layer_weights, dim=0)  # [n_layers]
        mixed = (x * weights.unsqueeze(-1)).sum(dim=-2) * self.gamma  # [..., D]
        return mixed


class GatedAttentionMILTextEncoder(nn.Module):
    """Bottleneck + Gated Attention MIL encoder producing 16D text + ln(1 + MsgVol).

    Architecture follows [Ilse_2018_Attention_MIL.pdf | p. 4 | Eq. (9)],
    [Sawhney_2022_HYPHEN_Hawkes.pdf | pp. 3-4 | Eq. (9)], and
    [Драфт_отчета_v6.md | §3.3].
    """

    accepts_temporal_metadata: bool = True

    def __init__(
        self,
        raw_dim: int = 768,
        d_bot: int = 64,
        d_mil: int = 32,
        d_out: int = 16,
        dropout: float = 0.4,
        layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
        msg_vol_scale: float = 1.0,
        use_temporal_decay: bool = True,
        alpha_age_init: float = -1.5,
        carryover_threshold_hours: float = 24.0,
    ) -> None:
        super().__init__()
        if raw_dim < 1:
            raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")
        if d_bot not in (32, 64):
            raise ValueError(f"d_bot must be in {{32, 64}}, got {d_bot}")
        if d_mil < 1 or d_out < 1:
            raise ValueError(f"d_mil and d_out must be >= 1, got d_mil={d_mil}, d_out={d_out}")
        if not (0.3 <= float(dropout) <= 0.5):
            raise ValueError(f"dropout must be in [0.3, 0.5], got {dropout}")
        if float(msg_vol_scale) < 0.0:
            raise ValueError(f"msg_vol_scale must be >= 0.0, got {msg_vol_scale}")
        if not math.isfinite(float(alpha_age_init)):
            raise ValueError(f"alpha_age_init must be finite, got {alpha_age_init!r}")
        if (
            not math.isfinite(float(carryover_threshold_hours))
            or float(carryover_threshold_hours) <= 0.0
        ):
            raise ValueError(
                "carryover_threshold_hours must be finite and > 0.0, "
                f"got {carryover_threshold_hours!r}"
            )

        self.raw_dim = int(raw_dim)
        self.d_bot = int(d_bot)
        self.d_mil = int(d_mil)
        self.d_out = int(d_out)
        self.dropout_p = float(dropout)
        self.layer_mode = layer_mode
        self.msg_vol_scale = float(msg_vol_scale)
        self.use_temporal_decay = bool(use_temporal_decay)
        self.alpha_age_init = float(alpha_age_init)
        self.carryover_threshold_hours = float(carryover_threshold_hours)
        self._last_carryover_share: float = 0.0

        self.layer_mixer = FinBERTLayerMixer(layer_mode=layer_mode, n_layers=4)
        self.bottleneck = nn.Sequential(
            nn.Linear(self.raw_dim, self.d_bot),
            nn.LayerNorm(self.d_bot),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        # Ilse et al. (ICML 2018) Eq. (9): w^T (tanh(V h_tilde) * sigmoid(U h_tilde))
        self.attn_v = nn.Linear(self.d_bot, self.d_mil)
        self.attn_u = nn.Linear(self.d_bot, self.d_mil)
        self.attn_w = nn.Linear(self.d_mil, 1, bias=False)
        self.proj = nn.Linear(self.d_bot, self.d_out, bias=False)
        self.out_norm = nn.LayerNorm(self.d_out)

        self.alpha_age: nn.Parameter | None
        self.beta_carryover: nn.Parameter | None
        self.beta_offhours: nn.Parameter | None
        if self.use_temporal_decay:
            self.alpha_age = nn.Parameter(torch.tensor(self.alpha_age_init, dtype=torch.float32))
            self.beta_carryover = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.beta_offhours = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.register_parameter("alpha_age", None)
            self.register_parameter("beta_carryover", None)
            self.register_parameter("beta_offhours", None)

    def get_text_diagnostics(self) -> dict[str, float]:
        """Return detached Hawkes temporal-decay and carryover share diagnostics."""
        if (
            not self.use_temporal_decay
            or self.alpha_age is None
            or self.beta_carryover is None
            or self.beta_offhours is None
        ):
            return {}
        return {
            "text_hawkes_alpha": float(F.softplus(self.alpha_age.detach()).item()),
            "text_hawkes_beta_carryover": float(self.beta_carryover.detach().item()),
            "text_hawkes_beta_offhours": float(self.beta_offhours.detach().item()),
            "text_carryover_share": float(self._last_carryover_share),
        }

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        msg_count: torch.Tensor,
        *,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.layer_mode == "layer11":
            assert bag_embs.ndim == 4 and bag_embs.shape[-1] == self.raw_dim, (
                f"Expected bag_embs [B, L, M, {self.raw_dim}], got {bag_embs.shape}"
            )
        else:
            assert bag_embs.ndim == 5 and bag_embs.shape[-2:] == (
                self.layer_mixer.n_layers,
                self.raw_dim,
            ), (
                f"Expected bag_embs [B, L, M, {self.layer_mixer.n_layers}, {self.raw_dim}], "
                f"got {bag_embs.shape}"
            )

        bsz, seq_len, max_items = bag_embs.shape[:3]
        assert bag_mask.shape == (bsz, seq_len, max_items), (
            f"Expected bag_mask {(bsz, seq_len, max_items)}, got {bag_mask.shape}"
        )
        assert msg_count.shape == (bsz, seq_len), (
            f"Expected msg_count {(bsz, seq_len)}, got {msg_count.shape}"
        )
        if bag_age_hours is not None and bag_age_hours.shape != (bsz, seq_len, max_items):
            raise ValueError(
                f"Expected bag_age_hours {(bsz, seq_len, max_items)}, got {tuple(bag_age_hours.shape)}"
            )
        if bag_is_offhours is not None and bag_is_offhours.shape != (bsz, seq_len, max_items):
            raise ValueError(
                f"Expected bag_is_offhours {(bsz, seq_len, max_items)}, got {tuple(bag_is_offhours.shape)}"
            )

        bag_mask_bool = bag_mask.to(dtype=torch.bool)
        has_news = (bag_mask_bool.sum(dim=-1) > 0) & (msg_count > 0)  # [B, L]

        if max_items == 0:
            self._last_carryover_share = 0.0
            s_zero = bag_embs.new_zeros((bsz, seq_len, self.d_out))
            msg_vol = bag_embs.new_zeros((bsz, seq_len, 1))
            text_exo = torch.cat([s_zero, msg_vol], dim=-1)
            if return_weights:
                return text_exo, bag_embs.new_zeros((bsz, seq_len, 0))
            return text_exo

        mixed = self.layer_mixer(bag_embs)  # [B, L, M, raw_dim]
        h_tilde = self.bottleneck(mixed)  # [B, L, M, d_bot]
        h_tilde = h_tilde * bag_mask_bool.unsqueeze(-1).to(h_tilde.dtype)

        gated = torch.tanh(self.attn_v(h_tilde)) * torch.sigmoid(self.attn_u(h_tilde))
        attn_logits = self.attn_w(gated).squeeze(-1)  # [B, L, M]

        if (
            self.use_temporal_decay
            and self.alpha_age is not None
            and self.beta_carryover is not None
            and self.beta_offhours is not None
        ):
            if bag_age_hours is not None:
                age_safe = torch.nan_to_num(
                    bag_age_hours.to(device=attn_logits.device, dtype=attn_logits.dtype),
                    nan=0.0,
                    posinf=168.0,
                    neginf=0.0,
                ).clamp(0.0, 168.0)
                carryover = (age_safe > self.carryover_threshold_hours).to(
                    dtype=attn_logits.dtype
                )
                active_slots = bag_mask_bool & has_news.unsqueeze(-1)
                self._last_carryover_share = (
                    float(carryover[active_slots].detach().float().mean().item())
                    if bool(active_slots.any())
                    else 0.0
                )
                attn_logits = (
                    attn_logits
                    - F.softplus(self.alpha_age).to(dtype=attn_logits.dtype)
                    * torch.log1p(age_safe)
                    + self.beta_carryover.to(dtype=attn_logits.dtype) * carryover
                )
            else:
                self._last_carryover_share = 0.0

            if bag_is_offhours is not None:
                off_safe = torch.nan_to_num(
                    bag_is_offhours.to(device=attn_logits.device, dtype=attn_logits.dtype),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0.0, 1.0)
                mask_f = bag_mask_bool.to(dtype=attn_logits.dtype)
                off_mean = (off_safe * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1.0)
                off_centered = (off_safe - off_mean) * mask_f
                attn_logits = (
                    attn_logits
                    + self.beta_offhours.to(dtype=attn_logits.dtype) * off_centered
                )
        else:
            self._last_carryover_share = 0.0

        # Keep >= 1 finite entry per bag so softmax never produces 0/0 NaN in fwd or bwd.
        safe_mask = bag_mask_bool.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_news)
        attn_logits = attn_logits.masked_fill(~safe_mask, -torch.finfo(attn_logits.dtype).max)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # [B, L, M]
        attn_weights = attn_weights * has_news.unsqueeze(-1).to(attn_weights.dtype)

        bag_repr = torch.einsum("blm,blmd->bld", attn_weights, h_tilde)  # [B, L, d_bot]
        s_text = self.out_norm(self.proj(bag_repr))  # [B, L, d_out]
        s_text = s_text * has_news.unsqueeze(-1).to(s_text.dtype)  # s_empty = 0 in R^16

        if (
            self.use_temporal_decay
            and self.alpha_age is not None
            and self.beta_carryover is not None
            and self.beta_offhours is not None
        ):
            if bag_age_hours is None:
                s_text = s_text + (
                    0.0
                    * (
                        F.softplus(self.alpha_age).sum()
                        + F.softplus(self.beta_carryover).sum()
                    )
                ).to(dtype=s_text.dtype)
            if bag_is_offhours is None:
                s_text = s_text + (0.0 * F.softplus(self.beta_offhours).sum()).to(
                    dtype=s_text.dtype
                )

        effective_count = torch.where(
            has_news,
            msg_count.to(dtype=s_text.dtype).clamp_min(0.0),
            torch.zeros((bsz, seq_len), dtype=s_text.dtype, device=s_text.device),
        )
        msg_vol = (self.msg_vol_scale * torch.log1p(effective_count)).unsqueeze(-1)  # [B, L, 1]
        text_exo = torch.cat([s_text, msg_vol], dim=-1)  # [B, L, d_out + 1]

        assert text_exo.shape == (bsz, seq_len, self.d_out + 1)
        if return_weights:
            assert attn_weights.shape == (bsz, seq_len, max_items)
            return text_exo, attn_weights
        return text_exo


class NaiveMeanTextEncoder(nn.Module):
    """Axis 2 T1 baseline: uniform masked daily mean pooling + regularized projection + ln(1 + MsgVol).

    Architecture mirrors GatedAttentionMILTextEncoder's input/output contract without
    Gated Attention MIL, grounded in [Articles/text/Драфт_отчета_v6.md | Sec 5.2]
    and [Articles/text/Диплом_v2.md | Sec 5.2.2 Table 5.2].
    """

    accepts_temporal_metadata: bool = True

    def __init__(
        self,
        raw_dim: int = 768,
        d_bot: int = 64,
        d_out: int = 16,
        dropout: float = 0.4,
        layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
        msg_vol_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if raw_dim < 1:
            raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")
        if d_bot < 1 or d_out < 1:
            raise ValueError(f"d_bot and d_out must be >= 1, got d_bot={d_bot}, d_out={d_out}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if float(msg_vol_scale) < 0.0:
            raise ValueError(f"msg_vol_scale must be >= 0.0, got {msg_vol_scale}")

        self.raw_dim = int(raw_dim)
        self.d_bot = int(d_bot)
        self.d_out = int(d_out)
        self.dropout_p = float(dropout)
        self.layer_mode = layer_mode
        self.msg_vol_scale = float(msg_vol_scale)

        self.layer_mixer = FinBERTLayerMixer(layer_mode=layer_mode, n_layers=4)
        self.bottleneck = nn.Sequential(
            nn.Linear(self.raw_dim, self.d_bot),
            nn.LayerNorm(self.d_bot),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.proj = nn.Linear(self.d_bot, self.d_out, bias=False)
        self.out_norm = nn.LayerNorm(self.d_out)

    def get_text_diagnostics(self) -> dict[str, float]:
        """Return empty diagnostics dict for uniform encoder interface compatibility."""
        return {}

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        msg_count: torch.Tensor,
        *,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.layer_mode == "layer11":
            assert bag_embs.ndim == 4 and bag_embs.shape[-1] == self.raw_dim, (
                f"Expected bag_embs [B, L, M, {self.raw_dim}], got {bag_embs.shape}"
            )
        else:
            assert bag_embs.ndim == 5 and bag_embs.shape[-2:] == (
                self.layer_mixer.n_layers,
                self.raw_dim,
            ), (
                f"Expected bag_embs [B, L, M, {self.layer_mixer.n_layers}, {self.raw_dim}], "
                f"got {bag_embs.shape}"
            )

        bsz, seq_len, max_items = bag_embs.shape[:3]
        assert bag_mask.shape == (bsz, seq_len, max_items), (
            f"Expected bag_mask {(bsz, seq_len, max_items)}, got {bag_mask.shape}"
        )
        assert msg_count.shape == (bsz, seq_len), (
            f"Expected msg_count {(bsz, seq_len)}, got {msg_count.shape}"
        )
        if bag_age_hours is not None and bag_age_hours.shape != (bsz, seq_len, max_items):
            raise ValueError(
                f"Expected bag_age_hours {(bsz, seq_len, max_items)}, got {tuple(bag_age_hours.shape)}"
            )
        if bag_is_offhours is not None and bag_is_offhours.shape != (bsz, seq_len, max_items):
            raise ValueError(
                f"Expected bag_is_offhours {(bsz, seq_len, max_items)}, got {tuple(bag_is_offhours.shape)}"
            )

        bag_mask_bool = bag_mask.to(dtype=torch.bool)
        has_news = (bag_mask_bool.sum(dim=-1) > 0) & (msg_count > 0)  # [B, L]

        if max_items == 0:
            s_zero = bag_embs.new_zeros((bsz, seq_len, self.d_out), dtype=torch.float32)
            msg_vol = bag_embs.new_zeros((bsz, seq_len, 1), dtype=torch.float32)
            text_exo = torch.cat([s_zero, msg_vol], dim=-1)
            if return_weights:
                return text_exo, bag_embs.new_zeros((bsz, seq_len, 0), dtype=torch.float32)
            return text_exo

        mixed = self.layer_mixer(bag_embs)  # [B, L, M, raw_dim]
        target_dtype = self.proj.weight.dtype
        mixed = mixed.to(dtype=target_dtype)
        active_mask = bag_mask_bool & has_news.unsqueeze(-1)  # [B, L, M]
        mixed_safe = torch.where(active_mask.unsqueeze(-1), mixed, mixed.new_zeros(()))

        mask_f = active_mask.to(dtype=target_dtype)
        valid_counts = mask_f.sum(dim=-1, keepdim=True)  # [B, L, 1]
        weights = mask_f / valid_counts.clamp_min(1.0)  # [B, L, M]
        mean_emb = torch.einsum("blm,blmd->bld", weights, mixed_safe)  # [B, L, raw_dim]

        h_bot = self.bottleneck(mean_emb)  # [B, L, d_bot]
        s_text = self.out_norm(self.proj(h_bot))  # [B, L, d_out]
        s_text = s_text * has_news.unsqueeze(-1).to(dtype=s_text.dtype)

        effective_count = torch.where(
            has_news,
            msg_count.to(dtype=s_text.dtype).clamp_min(0.0),
            torch.zeros((bsz, seq_len), dtype=s_text.dtype, device=s_text.device),
        )
        msg_vol = (self.msg_vol_scale * torch.log1p(effective_count)).unsqueeze(-1)  # [B, L, 1]
        text_exo = torch.cat([s_text, msg_vol], dim=-1).to(dtype=torch.float32)  # [B, L, d_out + 1]

        assert text_exo.shape == (bsz, seq_len, self.d_out + 1)
        if return_weights:
            assert weights.shape == (bsz, seq_len, max_items)
            return text_exo, weights.to(dtype=torch.float32)
        return text_exo
