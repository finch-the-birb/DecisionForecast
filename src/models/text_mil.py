"""FinBERT layer mixer, regularized bottleneck, Gated Attention MIL, Set Transformer, and Naive Mean text encoders."""

from __future__ import annotations

import math
from typing import Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from src.stage1.registry import register_text_aggregator


def _normalize_bag_inputs(
    bag_embs: torch.Tensor,
    bag_mask: torch.Tensor,
    pos_third: torch.Tensor | None,
    *,
    layer_mode: Literal["layer11", "scalar_mix"],
    msg_count: torch.Tensor | None,
    bag_age_hours: torch.Tensor | None,
    bag_is_offhours: torch.Tensor | None,
) -> tuple[
    bool,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Normalize 3D ``[K, M, D]`` slot bags or legacy 4D/5D ``[B, L, M, ...]`` window bags."""
    is_slot_3d = (layer_mode == "layer11" and bag_embs.ndim == 3) or (
        layer_mode == "scalar_mix" and bag_embs.ndim == 4 and bag_mask.ndim == 2
    )
    if is_slot_3d:
        k_bags, max_items = bag_embs.shape[:2]
        assert bag_mask.shape == (k_bags, max_items), (
            f"Expected bag_mask {(k_bags, max_items)}, got {bag_mask.shape}"
        )
        ages_2d = bag_age_hours
        count_1d = msg_count
        if pos_third is not None:
            if pos_third.ndim == 2:
                if pos_third.shape != (k_bags, max_items):
                    raise ValueError(
                        f"Expected 2D bag_ages {(k_bags, max_items)}, got {tuple(pos_third.shape)}"
                    )
                ages_2d = pos_third
            elif pos_third.ndim == 1:
                if pos_third.shape != (k_bags,):
                    raise ValueError(
                        f"Expected 1D msg_count {(k_bags,)}, got {tuple(pos_third.shape)}"
                    )
                count_1d = pos_third
            else:
                raise ValueError(
                    f"Expected 2D bag_ages {(k_bags, max_items)} or 1D msg_count {(k_bags,)}, "
                    f"got {tuple(pos_third.shape)}"
                )
        if ages_2d is not None and ages_2d.shape != (k_bags, max_items):
            raise ValueError(
                f"Expected bag_ages {(k_bags, max_items)}, got {tuple(ages_2d.shape)}"
            )
        if bag_is_offhours is not None and bag_is_offhours.shape != (k_bags, max_items):
            raise ValueError(
                f"Expected bag_is_offhours {(k_bags, max_items)}, got {tuple(bag_is_offhours.shape)}"
            )
        if count_1d is None:
            count_2d = bag_mask.to(dtype=torch.bool).sum(dim=-1, keepdim=True)
        else:
            assert count_1d.shape == (k_bags,), (
                f"Expected msg_count {(k_bags,)}, got {count_1d.shape}"
            )
            count_2d = count_1d.unsqueeze(1)
        return (
            True,
            bag_embs.unsqueeze(1),
            bag_mask.unsqueeze(1),
            count_2d,
            ages_2d.unsqueeze(1) if ages_2d is not None else None,
            bag_is_offhours.unsqueeze(1) if bag_is_offhours is not None else None,
        )

    resolved_count = msg_count if msg_count is not None else pos_third
    if resolved_count is None:
        resolved_count = bag_mask.to(dtype=torch.bool).sum(dim=-1)
    return (
        False,
        bag_embs,
        bag_mask,
        resolved_count,
        bag_age_hours,
        bag_is_offhours,
    )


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


@register_text_aggregator("gated_mil")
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
        if d_bot < 1:
            raise ValueError(f"d_bot must be >= 1, got {d_bot}")
        if d_mil < 1 or d_out < 1:
            raise ValueError(f"d_mil and d_out must be >= 1, got d_mil={d_mil}, d_out={d_out}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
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
        self.out_dim: int = self.d_out + 1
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

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        (
            is_slot_3d,
            bag_embs_4d,
            bag_mask_3d,
            msg_count_2d,
            age_3d,
            off_3d,
        ) = _normalize_bag_inputs(
            bag_embs,
            bag_mask,
            bag_ages,
            layer_mode=self.layer_mode,
            msg_count=msg_count,
            bag_age_hours=bag_age_hours,
            bag_is_offhours=bag_is_offhours,
        )
        out = self._forward_4d(
            bag_embs_4d,
            bag_mask_3d,
            msg_count_2d,
            bag_age_hours=age_3d,
            bag_is_offhours=off_3d,
            return_weights=return_weights,
        )
        if not is_slot_3d:
            return out
        if isinstance(out, tuple):
            text_exo_2d = out[0].squeeze(1)
            weights_2d = out[1].squeeze(1)
            assert text_exo_2d.shape == (bag_embs.shape[0], self.out_dim)
            return text_exo_2d, weights_2d
        text_exo_2d = out.squeeze(1)
        assert text_exo_2d.shape == (bag_embs.shape[0], self.out_dim)
        return text_exo_2d

    def _forward_4d(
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


@register_text_aggregator("naive_mean")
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
        self.out_dim: int = self.d_out + 1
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

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        (
            is_slot_3d,
            bag_embs_4d,
            bag_mask_3d,
            msg_count_2d,
            age_3d,
            off_3d,
        ) = _normalize_bag_inputs(
            bag_embs,
            bag_mask,
            bag_ages,
            layer_mode=self.layer_mode,
            msg_count=msg_count,
            bag_age_hours=bag_age_hours,
            bag_is_offhours=bag_is_offhours,
        )
        out = self._forward_4d(
            bag_embs_4d,
            bag_mask_3d,
            msg_count_2d,
            bag_age_hours=age_3d,
            bag_is_offhours=off_3d,
            return_weights=return_weights,
        )
        if not is_slot_3d:
            return out
        if isinstance(out, tuple):
            text_exo_2d = out[0].squeeze(1)
            weights_2d = out[1].squeeze(1)
            assert text_exo_2d.shape == (bag_embs.shape[0], self.out_dim)
            return text_exo_2d, weights_2d
        text_exo_2d = out.squeeze(1)
        assert text_exo_2d.shape == (bag_embs.shape[0], self.out_dim)
        return text_exo_2d

    def _forward_4d(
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


class _SetMAB(nn.Module):
    """Multihead Attention Block ``MAB(X, Y)`` with safe key masking and additive key log-bias.

    Grounded in [Lee_2019_Set_Transformer.pdf | p. 3 | Eqs. (6)-(7)]:
    ``H = LayerNorm(X + Multihead(X, Y, Y))``, ``MAB(X, Y) = LayerNorm(H + rFF(H))``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be >= 1 and divisible by n_heads ({n_heads})"
            )
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.rff = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_model, self.d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        key_valid_mask: torch.Tensor | None = None,
        key_log_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``MAB(x, y)`` for ``x [N, L_q, D]`` and ``y [N, L_k, D]``."""
        assert x.ndim == 3 and y.ndim == 3, (
            f"Expected 3D x and y tensors, got {tuple(x.shape)} and {tuple(y.shape)}"
        )
        n_bags, len_q, dim_q = x.shape
        n_bags_y, len_k, dim_k = y.shape
        assert n_bags == n_bags_y and dim_q == self.d_model and dim_k == self.d_model, (
            f"Shape mismatch in _SetMAB: x={tuple(x.shape)}, y={tuple(y.shape)}, d={self.d_model}"
        )

        q = (
            self.q_proj(x)
            .view(n_bags, len_q, self.n_heads, self.d_head)
            .transpose(1, 2)
        )  # [N, H, L_q, d_h]
        k = (
            self.k_proj(y)
            .view(n_bags, len_k, self.n_heads, self.d_head)
            .transpose(1, 2)
        )  # [N, H, L_k, d_h]
        v = (
            self.v_proj(y)
            .view(n_bags, len_k, self.n_heads, self.d_head)
            .transpose(1, 2)
        )  # [N, H, L_k, d_h]

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [N, H, L_q, L_k]
        if key_log_bias is not None:
            assert key_log_bias.shape == (n_bags, len_k), (
                f"Expected key_log_bias {(n_bags, len_k)}, got {tuple(key_log_bias.shape)}"
            )
            logits = logits + key_log_bias.to(device=logits.device, dtype=logits.dtype).view(
                n_bags, 1, 1, len_k
            )
        if key_valid_mask is not None:
            assert key_valid_mask.shape == (n_bags, len_k), (
                f"Expected key_valid_mask {(n_bags, len_k)}, got {tuple(key_valid_mask.shape)}"
            )
            logits = logits.masked_fill(
                ~key_valid_mask.view(n_bags, 1, 1, len_k),
                -torch.finfo(logits.dtype).max,
            )

        attn_probs = torch.softmax(logits, dim=-1)  # [N, H, L_q, L_k]
        mean_attn = attn_probs.mean(dim=1)  # [N, L_q, L_k]
        ctx = torch.matmul(self.attn_drop(attn_probs), v)  # [N, H, L_q, d_h]
        ctx_merged = ctx.transpose(1, 2).contiguous().view(n_bags, len_q, self.d_model)
        attn_out = self.res_drop(self.out_proj(ctx_merged))

        h = self.ln1(x + attn_out)
        out = self.ln2(h + self.rff(h))
        assert out.shape == (n_bags, len_q, self.d_model)
        return out, mean_attn


@register_text_aggregator("set_transformer")
class SetTransformerTextEncoder(nn.Module):
    """Axis 2 T3 Set Transformer text-bag encoder (masked ``SAB + PMA_k`` + post-``SAB``).

    Models pairwise intra-bag headline interactions, multi-seed conflict/dispersion pooling,
    optional causal syndication near-duplicate discounting, and Hawkes temporal decay.
    Grounded in:
    - [Lee_2019_Set_Transformer.pdf | pp. 3-4 | Eqs. (6)-(12), (15)-(16)]
    - [Sawhney_2022_HYPHEN_Hawkes.pdf | pp. 3-4 | Eq. (9)]
    - [docs/specs/SPEC-SPRINT-4.14-TSLIB-PARITY-DIRECT-TIMEMMD.md | Sec. 4.3]
    """

    accepts_temporal_metadata: bool = True

    def __init__(
        self,
        raw_dim: int = 768,
        d_bot: int = 64,
        d_out: int = 16,
        n_heads: int = 4,
        n_seeds: int = 2,
        dropout: float = 0.4,
        layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
        msg_vol_scale: float = 1.0,
        dedup_intra_bag_cos_threshold: float = 0.0,
        dedup_duplicate_weight: float = 0.1,
        use_temporal_decay: bool = True,
        alpha_age_init: float = -1.5,
        carryover_threshold_hours: float = 24.0,
    ) -> None:
        super().__init__()
        if int(raw_dim) < 1:
            raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")
        if int(d_bot) < 1 or int(d_out) < 1:
            raise ValueError(f"d_bot and d_out must be >= 1, got d_bot={d_bot}, d_out={d_out}")
        if int(n_heads) < 1 or int(d_bot) % int(n_heads) != 0:
            raise ValueError(
                f"d_bot ({d_bot}) must be divisible by n_heads ({n_heads}) with n_heads >= 1"
            )
        if int(n_seeds) < 1:
            raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if float(msg_vol_scale) < 0.0:
            raise ValueError(f"msg_vol_scale must be >= 0.0, got {msg_vol_scale}")
        if (
            not math.isfinite(float(dedup_intra_bag_cos_threshold))
            or float(dedup_intra_bag_cos_threshold) > 1.0
        ):
            raise ValueError(
                "dedup_intra_bag_cos_threshold must be finite and <= 1.0, "
                f"got {dedup_intra_bag_cos_threshold!r}"
            )
        if not math.isfinite(float(dedup_duplicate_weight)) or not (
            0.0 < float(dedup_duplicate_weight) <= 1.0
        ):
            raise ValueError(
                "dedup_duplicate_weight must lie in (0.0, 1.0], "
                f"got {dedup_duplicate_weight!r}"
            )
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
        self.d_out = int(d_out)
        self.out_dim: int = self.d_out + 1
        self.n_heads = int(n_heads)
        self.n_seeds = int(n_seeds)
        self.dropout_p = float(dropout)
        self.layer_mode = layer_mode
        self.msg_vol_scale = float(msg_vol_scale)
        self.dedup_intra_bag_cos_threshold = float(dedup_intra_bag_cos_threshold)
        self.dedup_duplicate_weight = float(dedup_duplicate_weight)
        self.use_temporal_decay = bool(use_temporal_decay)
        self.alpha_age_init = float(alpha_age_init)
        self.carryover_threshold_hours = float(carryover_threshold_hours)
        self._last_carryover_share: float = 0.0
        self._last_syndication_dup_rate: float = 0.0

        self.layer_mixer = FinBERTLayerMixer(layer_mode=layer_mode, n_layers=4)
        self.bottleneck = nn.Sequential(
            nn.Linear(self.raw_dim, self.d_bot),
            nn.LayerNorm(self.d_bot),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        # [Lee_2019 | Eqs. (8), (11)-(12)] Masked SAB -> PMA_k(Z) = MAB(S, rFF(Z)) -> post-PMA SAB
        self.sab_in = _SetMAB(self.d_bot, self.n_heads, self.dropout_p)
        self.pma_rff = nn.Sequential(
            nn.Linear(self.d_bot, 2 * self.d_bot),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(2 * self.d_bot, self.d_bot),
        )
        self.seed_vectors = nn.Parameter(torch.randn(1, self.n_seeds, self.d_bot) * 0.02)
        self.pma = _SetMAB(self.d_bot, self.n_heads, self.dropout_p)
        self.sab_post: _SetMAB | None = (
            _SetMAB(self.d_bot, self.n_heads, self.dropout_p) if self.n_seeds >= 2 else None
        )
        self.proj = nn.Linear(self.n_seeds * self.d_bot, self.d_out, bias=False)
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
        """Return detached Hawkes temporal-decay, carryover share, and syndication dedup telemetry."""
        diag: dict[str, float] = {
            "text_syndication_dup_rate": float(self._last_syndication_dup_rate),
        }
        if (
            self.use_temporal_decay
            and self.alpha_age is not None
            and self.beta_carryover is not None
            and self.beta_offhours is not None
        ):
            diag["text_hawkes_alpha"] = float(F.softplus(self.alpha_age.detach()).item())
            diag["text_hawkes_beta_carryover"] = float(self.beta_carryover.detach().item())
            diag["text_hawkes_beta_offhours"] = float(self.beta_offhours.detach().item())
            diag["text_carryover_share"] = float(self._last_carryover_share)
        return diag

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
        *,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        (
            is_slot_3d,
            bag_embs_4d,
            bag_mask_3d,
            msg_count_2d,
            age_3d,
            off_3d,
        ) = _normalize_bag_inputs(
            bag_embs,
            bag_mask,
            bag_ages,
            layer_mode=self.layer_mode,
            msg_count=msg_count,
            bag_age_hours=bag_age_hours,
            bag_is_offhours=bag_is_offhours,
        )
        out = self._forward_4d(
            bag_embs_4d,
            bag_mask_3d,
            msg_count_2d,
            bag_age_hours=age_3d,
            bag_is_offhours=off_3d,
            return_weights=return_weights,
        )
        if not is_slot_3d:
            return out
        if isinstance(out, tuple):
            text_exo_2d = out[0].squeeze(1)
            weights_2d = out[1].squeeze(1)
            assert text_exo_2d.shape == (bag_embs.shape[0], self.out_dim)
            return text_exo_2d, weights_2d
        text_exo_2d = out.squeeze(1)
        assert text_exo_2d.shape == (bag_embs.shape[0], self.out_dim)
        return text_exo_2d

    def _forward_4d(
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
            self._last_syndication_dup_rate = 0.0
            s_zero = bag_embs.new_zeros((bsz, seq_len, self.d_out))
            msg_vol = bag_embs.new_zeros((bsz, seq_len, 1))
            text_exo = torch.cat([s_zero, msg_vol], dim=-1)
            if return_weights:
                return text_exo, bag_embs.new_zeros((bsz, seq_len, 0))
            return text_exo

        active_slots = bag_mask_bool & has_news.unsqueeze(-1)  # [B, L, M]
        mixed_raw = self.layer_mixer(bag_embs)  # [B, L, M, raw_dim]
        mixed = torch.where(
            active_slots.unsqueeze(-1),
            torch.nan_to_num(mixed_raw, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(mixed_raw),
        )

        # Optional causal intra-bag syndication near-duplicate discount (disabled when threshold <= 0.0)
        dedup_log_bias: torch.Tensor | None = None
        if self.dedup_intra_bag_cos_threshold > 0.0 and max_items >= 2:
            mixed_f = mixed.float()
            norms = torch.linalg.vector_norm(mixed_f, ord=2, dim=-1, keepdim=True).clamp_min(1e-8)
            mixed_norm = (mixed_f / norms) * active_slots.unsqueeze(-1).float()
            sim = torch.matmul(mixed_norm, mixed_norm.transpose(-2, -1))  # [B, L, M, M]
            tril = torch.tril(
                torch.ones((max_items, max_items), device=sim.device, dtype=torch.bool),
                diagonal=-1,
            )
            valid_pairs = (
                tril.view(1, 1, max_items, max_items)
                & active_slots.unsqueeze(-1)
                & active_slots.unsqueeze(-2)
            )
            max_prev_sim = sim.masked_fill(~valid_pairs, -2.0).amax(dim=-1)  # [B, L, M]
            is_dup = (max_prev_sim > self.dedup_intra_bag_cos_threshold) & active_slots
            self._last_syndication_dup_rate = (
                float(is_dup[active_slots].detach().float().mean().item())
                if bool(active_slots.any())
                else 0.0
            )
            log_w = math.log(self.dedup_duplicate_weight)
            dedup_log_bias = torch.where(
                is_dup,
                torch.full_like(max_prev_sim, log_w),
                torch.zeros_like(max_prev_sim),
            )
        else:
            self._last_syndication_dup_rate = 0.0

        h_tilde = self.bottleneck(mixed)  # [B, L, M, d_bot]
        active_f = active_slots.unsqueeze(-1).to(dtype=h_tilde.dtype)
        h_tilde = h_tilde * active_f

        # Keep >= 1 valid key slot on empty days (~has_news) to prevent 0/0 softmax NaNs in fwd & bwd.
        safe_mask = active_slots.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_news)
        flat_bl = bsz * seq_len
        safe_flat = safe_mask.reshape(flat_bl, max_items)
        dedup_flat = (
            dedup_log_bias.reshape(flat_bl, max_items) if dedup_log_bias is not None else None
        )

        # 1) Masked intra-bag SAB: Z = MAB(H_tilde, H_tilde) [Lee_2019 | Eq. (8)]
        z_flat, _ = self.sab_in(
            h_tilde.reshape(flat_bl, max_items, self.d_bot),
            h_tilde.reshape(flat_bl, max_items, self.d_bot),
            key_valid_mask=safe_flat,
            key_log_bias=dedup_flat,
        )
        z = z_flat.view(bsz, seq_len, max_items, self.d_bot) * active_f

        # 2) Optional Hawkes temporal bias + dedup bias on PMA_k attention logits
        pma_bias: torch.Tensor | None = dedup_log_bias
        if (
            self.use_temporal_decay
            and self.alpha_age is not None
            and self.beta_carryover is not None
            and self.beta_offhours is not None
        ):
            temporal_bias = z.new_zeros((bsz, seq_len, max_items), dtype=torch.float32)
            if bag_age_hours is not None:
                age_safe = torch.nan_to_num(
                    bag_age_hours.to(device=z.device, dtype=torch.float32),
                    nan=0.0,
                    posinf=168.0,
                    neginf=0.0,
                ).clamp(0.0, 168.0)
                carryover = (age_safe > self.carryover_threshold_hours).to(dtype=torch.float32)
                self._last_carryover_share = (
                    float(carryover[active_slots].detach().float().mean().item())
                    if bool(active_slots.any())
                    else 0.0
                )
                temporal_bias = (
                    temporal_bias
                    - F.softplus(self.alpha_age).float() * torch.log1p(age_safe)
                    + self.beta_carryover.float() * carryover
                )
            else:
                self._last_carryover_share = 0.0

            if bag_is_offhours is not None:
                off_safe = torch.nan_to_num(
                    bag_is_offhours.to(device=z.device, dtype=torch.float32),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0.0, 1.0)
                mask_f = active_slots.to(dtype=torch.float32)
                off_mean = (off_safe * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1.0)
                off_centered = (off_safe - off_mean) * mask_f
                temporal_bias = temporal_bias + self.beta_offhours.float() * off_centered

            pma_bias = temporal_bias if pma_bias is None else (pma_bias + temporal_bias)
        else:
            self._last_carryover_share = 0.0

        # 3) PMA_k(Z) = MAB(S, rFF(Z)) + post-PMA SAB [Lee_2019 | Eqs. (11)-(12)]
        z_pma = (self.pma_rff(z) * active_f).reshape(flat_bl, max_items, self.d_bot)
        seeds = self.seed_vectors.to(device=z_pma.device, dtype=z_pma.dtype).expand(
            flat_bl, self.n_seeds, self.d_bot
        )
        pma_bias_flat = pma_bias.reshape(flat_bl, max_items) if pma_bias is not None else None
        pooled_flat, pma_attn_flat = self.pma(
            seeds,
            z_pma,
            key_valid_mask=safe_flat,
            key_log_bias=pma_bias_flat,
        )  # [B*L, n_seeds, d_bot], [B*L, n_seeds, M]
        if self.sab_post is not None:
            pooled_flat, _ = self.sab_post(pooled_flat, pooled_flat)

        pooled_repr = pooled_flat.reshape(bsz, seq_len, self.n_seeds * self.d_bot)
        s_text = self.out_norm(self.proj(pooled_repr))  # [B, L, d_out]
        s_text = s_text * has_news.unsqueeze(-1).to(dtype=s_text.dtype)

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
            attn_weights = pma_attn_flat.mean(dim=1).view(bsz, seq_len, max_items)
            attn_weights = attn_weights * has_news.unsqueeze(-1).to(dtype=attn_weights.dtype)
            assert attn_weights.shape == (bsz, seq_len, max_items)
            return text_exo, attn_weights
        return text_exo
