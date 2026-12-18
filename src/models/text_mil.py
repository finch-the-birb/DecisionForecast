"""FinBERT layer mixer, Naive Mean, Gated Attention MIL, and Set Transformer text-bag aggregators.

Grounded in [FinBERT_Araci_2019.pdf | p. 4], [Ilse_2018_Attention_MIL.pdf | p. 4 | Eq. (9)],
[Lee_2019_Set_Transformer.pdf | pp. 3-4 | Eqs. (6)-(12)], and [Sawhney_2022_HYPHEN_Hawkes.pdf | Eq. (9)].
"""

from __future__ import annotations

import math
from typing import Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from src.stage1.registry import register_text_aggregator


def _normalize_bag_inputs(
    bag_embs: torch.Tensor, bag_mask: torch.Tensor, pos_third: torch.Tensor | None, *,
    layer_mode: Literal["layer11", "scalar_mix"], msg_count: torch.Tensor | None,
    bag_age_hours: torch.Tensor | None, bag_is_offhours: torch.Tensor | None,
) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    is_slot_3d = (layer_mode == "layer11" and bag_embs.ndim == 3) or (layer_mode == "scalar_mix" and bag_embs.ndim == 4 and bag_mask.ndim == 2)
    if is_slot_3d:
        k_bags, max_items = bag_embs.shape[:2]
        assert bag_mask.shape == (k_bags, max_items), f"Expected bag_mask {(k_bags, max_items)}, got {bag_mask.shape}"
        ages_2d, count_1d = bag_age_hours, msg_count
        if pos_third is not None:
            if pos_third.ndim == 2 and pos_third.shape == (k_bags, max_items):
                ages_2d = pos_third
            elif pos_third.ndim == 1 and pos_third.shape == (k_bags,):
                count_1d = pos_third
            else:
                raise ValueError(f"Expected 2D bag_ages {(k_bags, max_items)} or 1D msg_count {(k_bags,)}, got {tuple(pos_third.shape)}")
        if ages_2d is not None and ages_2d.shape != (k_bags, max_items):
            raise ValueError(f"Expected bag_ages {(k_bags, max_items)}, got {tuple(ages_2d.shape)}")
        if bag_is_offhours is not None and bag_is_offhours.shape != (k_bags, max_items):
            raise ValueError(f"Expected bag_is_offhours {(k_bags, max_items)}, got {tuple(bag_is_offhours.shape)}")
        if count_1d is None:
            count_2d = bag_mask.to(dtype=torch.bool).sum(dim=-1, keepdim=True)
        else:
            assert count_1d.shape == (k_bags,)
            count_2d = count_1d.unsqueeze(1)
        return (
            True, bag_embs.unsqueeze(1), bag_mask.unsqueeze(1), count_2d,
            ages_2d.unsqueeze(1) if ages_2d is not None else None,
            bag_is_offhours.unsqueeze(1) if bag_is_offhours is not None else None,
        )
    resolved_count = msg_count if msg_count is not None else pos_third
    if resolved_count is None:
        resolved_count = bag_mask.to(dtype=torch.bool).sum(dim=-1)
    return False, bag_embs, bag_mask, resolved_count, bag_age_hours, bag_is_offhours


def _validate_4d_bag_shapes(
    bag_embs: torch.Tensor, bag_mask: torch.Tensor, msg_count: torch.Tensor,
    bag_age_hours: torch.Tensor | None, bag_is_offhours: torch.Tensor | None, *,
    layer_mode: Literal["layer11", "scalar_mix"], n_layers: int, raw_dim: int,
) -> tuple[int, int, int]:
    if layer_mode == "layer11":
        assert bag_embs.ndim == 4 and bag_embs.shape[-1] == raw_dim, f"Expected [B, L, M, {raw_dim}], got {bag_embs.shape}"
    else:
        assert bag_embs.ndim == 5 and bag_embs.shape[-2:] == (n_layers, raw_dim)
    bsz, seq_len, max_items = bag_embs.shape[:3]
    assert bag_mask.shape == (bsz, seq_len, max_items) and msg_count.shape == (bsz, seq_len)
    if bag_age_hours is not None and bag_age_hours.shape != (bsz, seq_len, max_items):
        raise ValueError(f"Expected bag_age_hours {(bsz, seq_len, max_items)}, got {tuple(bag_age_hours.shape)}")
    if bag_is_offhours is not None and bag_is_offhours.shape != (bsz, seq_len, max_items):
        raise ValueError(f"Expected bag_is_offhours {(bsz, seq_len, max_items)}, got {tuple(bag_is_offhours.shape)}")
    return bsz, seq_len, max_items


def _append_msg_vol(s_text: torch.Tensor, has_news: torch.Tensor, msg_count: torch.Tensor, msg_vol_scale: float) -> torch.Tensor:
    bsz, seq_len = has_news.shape
    eff_cnt = torch.where(has_news, msg_count.to(dtype=s_text.dtype).clamp_min(0.0), torch.zeros((bsz, seq_len), dtype=s_text.dtype, device=s_text.device))
    return torch.cat([s_text, (msg_vol_scale * torch.log1p(eff_cnt)).unsqueeze(-1)], dim=-1)


def _compute_intra_bag_dedup_mask(
    mixed: torch.Tensor, bag_mask_bool: torch.Tensor, has_news: torch.Tensor, *, cos_threshold: float
) -> tuple[torch.Tensor | None, float]:
    if cos_threshold <= 0.0 or mixed.size(2) <= 1:
        return None, 0.0
    active_slots = bag_mask_bool & has_news.unsqueeze(-1)
    normed = F.normalize(mixed.float(), p=2.0, dim=-1, eps=1e-8) * active_slots.unsqueeze(-1).float()
    sim = torch.matmul(normed, normed.transpose(-1, -2))
    m_slots = mixed.size(2)
    lower = torch.tril(torch.ones((m_slots, m_slots), dtype=torch.bool, device=mixed.device), diagonal=-1)
    prior_active = active_slots.unsqueeze(-2) & active_slots.unsqueeze(-1) & lower
    max_prior_sim = sim.masked_fill(~prior_active, -2.0).amax(dim=-1)
    is_dup = active_slots & (max_prior_sim > cos_threshold)
    dup_rate = float(is_dup.float().sum().detach().item() / max(float(active_slots.float().sum().detach().item()), 1.0))
    return is_dup, dup_rate


class FinBERTLayerMixer(nn.Module):
    """Select FinBERT layer 11 or learnable ELMo-style Scalar Mix across ``n_layers`` top layers."""

    def __init__(self, layer_mode: Literal["layer11", "scalar_mix"] = "layer11", n_layers: int = 4) -> None:
        super().__init__()
        if layer_mode not in ("layer11", "scalar_mix") or n_layers < 1:
            raise ValueError("Invalid FinBERTLayerMixer arguments")
        self.layer_mode, self.n_layers = layer_mode, int(n_layers)
        if layer_mode == "scalar_mix":
            self.layer_weights = nn.Parameter(torch.zeros(self.n_layers))
            self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.layer_mode == "layer11":
            assert x.ndim >= 1
            return x
        assert x.ndim >= 2 and x.shape[-2] == self.n_layers
        return (x * torch.softmax(self.layer_weights, dim=0).unsqueeze(-1)).sum(dim=-2) * self.gamma


class _BaseTextBagEncoder(nn.Module):
    accepts_temporal_metadata: bool = True
    out_dim: int
    layer_mode: Literal["layer11", "scalar_mix"]

    def _forward_4d(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, msg_count: torch.Tensor, *,
        bag_age_hours: torch.Tensor | None = None, bag_is_offhours: torch.Tensor | None = None, return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @overload
    def forward(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, bag_ages: torch.Tensor | None = None, *,
        msg_count: torch.Tensor | None = None, bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None, return_weights: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, bag_ages: torch.Tensor | None = None, *,
        msg_count: torch.Tensor | None = None, bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None, return_weights: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, bag_ages: torch.Tensor | None = None, *,
        msg_count: torch.Tensor | None = None, bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None, return_weights: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, bag_ages: torch.Tensor | None = None, *,
        msg_count: torch.Tensor | None = None, bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None, return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        is_3d, embs_4d, mask_3d, cnt_2d, age_3d, off_3d = _normalize_bag_inputs(
            bag_embs, bag_mask, bag_ages, layer_mode=self.layer_mode,
            msg_count=msg_count, bag_age_hours=bag_age_hours, bag_is_offhours=bag_is_offhours,
        )
        out = self._forward_4d(embs_4d, mask_3d, cnt_2d, bag_age_hours=age_3d, bag_is_offhours=off_3d, return_weights=return_weights)
        if not is_3d:
            return out
        if isinstance(out, tuple):
            return out[0].squeeze(1), out[1].squeeze(1)
        return out.squeeze(1)


@register_text_aggregator("gated_mil")
class GatedAttentionMILTextEncoder(_BaseTextBagEncoder):
    """Bottleneck + Gated Attention MIL encoder producing ``d_out`` text + ``ln(1 + MsgVol)``."""

    def __init__(
        self, raw_dim: int = 768, d_bot: int = 64, d_mil: int = 32, d_out: int = 16, dropout: float = 0.4,
        layer_mode: Literal["layer11", "scalar_mix"] = "layer11", msg_vol_scale: float = 1.0,
        use_temporal_decay: bool = True, alpha_age_init: float = -1.5, carryover_threshold_hours: float = 24.0,
        *, dedup_intra_bag_cos_threshold: float = 0.0, dedup_duplicate_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if min(raw_dim, d_bot, d_mil, d_out) < 1 or not (0.0 <= float(dropout) < 1.0) or float(msg_vol_scale) < 0.0:
            raise ValueError("Invalid GatedAttentionMILTextEncoder dimensions or dropout")
        if not (0.0 <= float(dedup_intra_bag_cos_threshold) < 1.0) or not (0.0 < float(dedup_duplicate_weight) <= 1.0):
            raise ValueError(f"Invalid dedup parameters: threshold={dedup_intra_bag_cos_threshold!r}, weight={dedup_duplicate_weight!r}")
        if not math.isfinite(float(alpha_age_init)) or not math.isfinite(float(carryover_threshold_hours)) or float(carryover_threshold_hours) <= 0.0:
            raise ValueError("Invalid Hawkes temporal decay parameters")

        self.raw_dim, self.d_bot, self.d_mil, self.d_out = int(raw_dim), int(d_bot), int(d_mil), int(d_out)
        self.out_dim: int = self.d_out + 1
        self.dropout_p, self.layer_mode, self.msg_vol_scale = float(dropout), layer_mode, float(msg_vol_scale)
        self.dedup_intra_bag_cos_threshold, self.dedup_duplicate_weight = float(dedup_intra_bag_cos_threshold), float(dedup_duplicate_weight)
        self.use_temporal_decay = bool(use_temporal_decay)
        self.alpha_age_init, self.carryover_threshold_hours = float(alpha_age_init), float(carryover_threshold_hours)
        self._last_carryover_share, self._last_syndication_dup_rate = 0.0, 0.0

        self.layer_mixer = FinBERTLayerMixer(layer_mode=layer_mode, n_layers=4)
        self.bottleneck = nn.Sequential(nn.Linear(self.raw_dim, self.d_bot), nn.LayerNorm(self.d_bot), nn.GELU(), nn.Dropout(self.dropout_p))
        self.attn_v, self.attn_u, self.attn_w = nn.Linear(self.d_bot, self.d_mil), nn.Linear(self.d_bot, self.d_mil), nn.Linear(self.d_mil, 1, bias=False)
        self.proj, self.out_norm = nn.Linear(self.d_bot, self.d_out, bias=False), nn.LayerNorm(self.d_out)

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
        diag: dict[str, float] = {"text_syndication_dup_rate": float(self._last_syndication_dup_rate)}
        if self.use_temporal_decay and self.alpha_age is not None and self.beta_carryover is not None and self.beta_offhours is not None:
            diag["text_hawkes_alpha"] = float(F.softplus(self.alpha_age.detach()).item())
            diag["text_hawkes_beta_carryover"] = float(self.beta_carryover.detach().item())
            diag["text_hawkes_beta_offhours"] = float(self.beta_offhours.detach().item())
            diag["text_carryover_share"] = float(self._last_carryover_share)
        return diag

    def _forward_4d(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, msg_count: torch.Tensor, *,
        bag_age_hours: torch.Tensor | None = None, bag_is_offhours: torch.Tensor | None = None, return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, max_items = _validate_4d_bag_shapes(
            bag_embs, bag_mask, msg_count, bag_age_hours, bag_is_offhours,
            layer_mode=self.layer_mode, n_layers=self.layer_mixer.n_layers, raw_dim=self.raw_dim,
        )
        bag_mask_bool = bag_mask.to(dtype=torch.bool)
        has_news = (bag_mask_bool.sum(dim=-1) > 0) & (msg_count > 0)
        if max_items == 0:
            self._last_carryover_share, self._last_syndication_dup_rate = 0.0, 0.0
            text_exo = bag_embs.new_zeros((bsz, seq_len, self.out_dim))
            return (text_exo, bag_embs.new_zeros((bsz, seq_len, 0))) if return_weights else text_exo

        mixed = self.layer_mixer(bag_embs)
        is_dup, self._last_syndication_dup_rate = _compute_intra_bag_dedup_mask(mixed, bag_mask_bool, has_news, cos_threshold=self.dedup_intra_bag_cos_threshold)
        h_tilde = self.bottleneck(mixed)
        h_tilde = h_tilde * bag_mask_bool.unsqueeze(-1).to(h_tilde.dtype)
        attn_logits = self.attn_w(torch.tanh(self.attn_v(h_tilde)) * torch.sigmoid(self.attn_u(h_tilde))).squeeze(-1)

        if self.use_temporal_decay and self.alpha_age is not None and self.beta_carryover is not None and self.beta_offhours is not None:
            if bag_age_hours is not None:
                age_safe = torch.nan_to_num(bag_age_hours.to(device=attn_logits.device, dtype=attn_logits.dtype), nan=0.0, posinf=168.0, neginf=0.0).clamp(0.0, 168.0)
                carryover = (age_safe > self.carryover_threshold_hours).to(dtype=attn_logits.dtype)
                act = bag_mask_bool & has_news.unsqueeze(-1)
                self._last_carryover_share = float(carryover[act].detach().float().mean().item()) if bool(act.any()) else 0.0
                attn_logits = attn_logits - F.softplus(self.alpha_age).to(dtype=attn_logits.dtype) * torch.log1p(age_safe) + self.beta_carryover.to(dtype=attn_logits.dtype) * carryover
            else:
                self._last_carryover_share = 0.0
            if bag_is_offhours is not None:
                off_safe = torch.nan_to_num(bag_is_offhours.to(device=attn_logits.device, dtype=attn_logits.dtype), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                mask_f = bag_mask_bool.to(dtype=attn_logits.dtype)
                off_centered = (off_safe - (off_safe * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)) * mask_f
                attn_logits = attn_logits + self.beta_offhours.to(dtype=attn_logits.dtype) * off_centered
        else:
            self._last_carryover_share = 0.0

        if is_dup is not None:
            attn_logits = attn_logits + torch.where(is_dup, torch.full_like(attn_logits, math.log(self.dedup_duplicate_weight)), torch.zeros_like(attn_logits))
        safe_mask = bag_mask_bool.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_news)
        attn_weights = torch.softmax(attn_logits.masked_fill(~safe_mask, -torch.finfo(attn_logits.dtype).max), dim=-1) * has_news.unsqueeze(-1).to(attn_logits.dtype)
        s_text = self.out_norm(self.proj(torch.einsum("blm,blmd->bld", attn_weights, h_tilde)))
        s_text = s_text * has_news.unsqueeze(-1).to(s_text.dtype)
        if self.use_temporal_decay and self.alpha_age is not None and self.beta_carryover is not None and self.beta_offhours is not None:
            if bag_age_hours is None:
                s_text = s_text + (0.0 * (F.softplus(self.alpha_age).sum() + F.softplus(self.beta_carryover).sum())).to(dtype=s_text.dtype)
            if bag_is_offhours is None:
                s_text = s_text + (0.0 * F.softplus(self.beta_offhours).sum()).to(dtype=s_text.dtype)

        text_exo = _append_msg_vol(s_text, has_news, msg_count, self.msg_vol_scale)
        return (text_exo, attn_weights) if return_weights else text_exo


@register_text_aggregator("naive_mean")
class NaiveMeanTextEncoder(_BaseTextBagEncoder):
    """Uniform masked daily mean pooling + regularized projection + ``ln(1 + MsgVol)``."""

    def __init__(
        self, raw_dim: int = 768, d_bot: int = 64, d_out: int = 16, dropout: float = 0.4,
        layer_mode: Literal["layer11", "scalar_mix"] = "layer11", msg_vol_scale: float = 1.0,
        *, dedup_intra_bag_cos_threshold: float = 0.0, dedup_duplicate_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if min(raw_dim, d_bot, d_out) < 1 or not (0.0 <= float(dropout) < 1.0) or float(msg_vol_scale) < 0.0:
            raise ValueError("Invalid NaiveMeanTextEncoder dimensions or dropout")
        if not (0.0 <= float(dedup_intra_bag_cos_threshold) < 1.0) or not (0.0 < float(dedup_duplicate_weight) <= 1.0):
            raise ValueError(f"Invalid dedup parameters: threshold={dedup_intra_bag_cos_threshold!r}, weight={dedup_duplicate_weight!r}")
        self.raw_dim, self.d_bot, self.d_out = int(raw_dim), int(d_bot), int(d_out)
        self.out_dim: int = self.d_out + 1
        self.dropout_p, self.layer_mode, self.msg_vol_scale = float(dropout), layer_mode, float(msg_vol_scale)
        self.dedup_intra_bag_cos_threshold, self.dedup_duplicate_weight = float(dedup_intra_bag_cos_threshold), float(dedup_duplicate_weight)
        self._last_syndication_dup_rate: float = 0.0
        self.layer_mixer = FinBERTLayerMixer(layer_mode=layer_mode, n_layers=4)
        self.bottleneck = nn.Sequential(nn.Linear(self.raw_dim, self.d_bot), nn.LayerNorm(self.d_bot), nn.GELU(), nn.Dropout(self.dropout_p))
        self.proj, self.out_norm = nn.Linear(self.d_bot, self.d_out, bias=False), nn.LayerNorm(self.d_out)

    def get_text_diagnostics(self) -> dict[str, float]:
        return {"text_syndication_dup_rate": float(self._last_syndication_dup_rate)}

    def _forward_4d(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, msg_count: torch.Tensor, *,
        bag_age_hours: torch.Tensor | None = None, bag_is_offhours: torch.Tensor | None = None, return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, max_items = _validate_4d_bag_shapes(
            bag_embs, bag_mask, msg_count, bag_age_hours, bag_is_offhours,
            layer_mode=self.layer_mode, n_layers=self.layer_mixer.n_layers, raw_dim=self.raw_dim,
        )
        bag_mask_bool = bag_mask.to(dtype=torch.bool)
        has_news = (bag_mask_bool.sum(dim=-1) > 0) & (msg_count > 0)
        if max_items == 0:
            self._last_syndication_dup_rate = 0.0
            text_exo = bag_embs.new_zeros((bsz, seq_len, self.out_dim), dtype=torch.float32)
            return (text_exo, bag_embs.new_zeros((bsz, seq_len, 0), dtype=torch.float32)) if return_weights else text_exo

        target_dtype = self.proj.weight.dtype
        mixed = self.layer_mixer(bag_embs).to(dtype=target_dtype)
        is_dup, self._last_syndication_dup_rate = _compute_intra_bag_dedup_mask(mixed, bag_mask_bool, has_news, cos_threshold=self.dedup_intra_bag_cos_threshold)
        active_mask = bag_mask_bool & has_news.unsqueeze(-1)
        mixed_safe = torch.where(active_mask.unsqueeze(-1), mixed, mixed.new_zeros(()))
        mask_f = active_mask.to(dtype=target_dtype)
        if is_dup is not None:
            mask_f = mask_f * torch.where(is_dup, torch.full_like(mask_f, self.dedup_duplicate_weight), torch.ones_like(mask_f))
        weights = mask_f / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        s_text = self.out_norm(self.proj(self.bottleneck(torch.einsum("blm,blmd->bld", weights, mixed_safe)))) * has_news.unsqueeze(-1).to(dtype=target_dtype)
        text_exo = _append_msg_vol(s_text, has_news, msg_count, self.msg_vol_scale).to(dtype=torch.float32)
        return (text_exo, weights.to(dtype=torch.float32)) if return_weights else text_exo


class _SetMAB(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be >= 1 and divisible by n_heads ({n_heads})")
        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))
        self.q_proj, self.k_proj = nn.Linear(self.d_model, self.d_model), nn.Linear(self.d_model, self.d_model)
        self.v_proj, self.out_proj = nn.Linear(self.d_model, self.d_model), nn.Linear(self.d_model, self.d_model)
        self.attn_drop, self.res_drop, self.ln1 = nn.Dropout(dropout), nn.Dropout(dropout), nn.LayerNorm(self.d_model)
        self.rff = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * self.d_model, self.d_model), nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(self.d_model)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, *, key_valid_mask: torch.Tensor | None = None, key_log_bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_bags, len_q, _ = x.shape
        len_k = y.size(1)
        q = self.q_proj(x).view(n_bags, len_q, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(y).view(n_bags, len_k, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(y).view(n_bags, len_k, self.n_heads, self.d_head).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if key_log_bias is not None:
            logits = logits + key_log_bias.to(device=logits.device, dtype=logits.dtype).view(n_bags, 1, 1, len_k)
        if key_valid_mask is not None:
            logits = logits.masked_fill(~key_valid_mask.view(n_bags, 1, 1, len_k), -torch.finfo(logits.dtype).max)
        attn_probs = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(self.attn_drop(attn_probs), v).transpose(1, 2).contiguous().view(n_bags, len_q, self.d_model)
        h = self.ln1(x + self.res_drop(self.out_proj(ctx)))
        return self.ln2(h + self.rff(h)), attn_probs.mean(dim=1)


@register_text_aggregator("set_transformer")
class SetTransformerTextEncoder(_BaseTextBagEncoder):
    """Set Transformer text-bag encoder (masked ``SAB + PMA_k`` + post-``SAB`` + Hawkes decay)."""

    def __init__(
        self, raw_dim: int = 768, d_bot: int = 64, d_out: int = 16, n_heads: int = 4, n_seeds: int = 2,
        dropout: float = 0.4, layer_mode: Literal["layer11", "scalar_mix"] = "layer11", msg_vol_scale: float = 1.0,
        dedup_intra_bag_cos_threshold: float = 0.0, dedup_duplicate_weight: float = 0.1,
        use_temporal_decay: bool = True, alpha_age_init: float = -1.5, carryover_threshold_hours: float = 24.0,
    ) -> None:
        super().__init__()
        if min(int(raw_dim), int(d_bot), int(d_out), int(n_heads), int(n_seeds)) < 1 or int(d_bot) % int(n_heads) != 0:
            raise ValueError("Invalid SetTransformerTextEncoder dimensions or n_heads divisibility")
        if not (0.0 <= float(dropout) < 1.0) or float(msg_vol_scale) < 0.0:
            raise ValueError("Expected dropout in [0, 1) and msg_vol_scale >= 0")
        if not (0.0 <= float(dedup_intra_bag_cos_threshold) < 1.0):
            raise ValueError(f"Invalid dedup_intra_bag_cos_threshold {dedup_intra_bag_cos_threshold!r}")
        if not (0.0 < float(dedup_duplicate_weight) <= 1.0):
            raise ValueError(f"Invalid dedup_duplicate_weight {dedup_duplicate_weight!r}")
        if not math.isfinite(float(alpha_age_init)) or not math.isfinite(float(carryover_threshold_hours)) or float(carryover_threshold_hours) <= 0.0:
            raise ValueError("Invalid Hawkes temporal decay parameters")

        self.raw_dim, self.d_bot, self.d_out = int(raw_dim), int(d_bot), int(d_out)
        self.out_dim: int = self.d_out + 1
        self.n_heads, self.n_seeds, self.dropout_p = int(n_heads), int(n_seeds), float(dropout)
        self.layer_mode, self.msg_vol_scale = layer_mode, float(msg_vol_scale)
        self.dedup_intra_bag_cos_threshold, self.dedup_duplicate_weight = float(dedup_intra_bag_cos_threshold), float(dedup_duplicate_weight)
        self.use_temporal_decay = bool(use_temporal_decay)
        self.alpha_age_init, self.carryover_threshold_hours = float(alpha_age_init), float(carryover_threshold_hours)
        self._last_carryover_share, self._last_syndication_dup_rate = 0.0, 0.0

        self.layer_mixer = FinBERTLayerMixer(layer_mode=layer_mode, n_layers=4)
        self.bottleneck = nn.Sequential(nn.Linear(self.raw_dim, self.d_bot), nn.LayerNorm(self.d_bot), nn.GELU(), nn.Dropout(self.dropout_p))
        self.sab_in = _SetMAB(self.d_bot, self.n_heads, self.dropout_p)
        self.pma_rff = nn.Sequential(nn.Linear(self.d_bot, 2 * self.d_bot), nn.GELU(), nn.Dropout(self.dropout_p), nn.Linear(2 * self.d_bot, self.d_bot))
        self.seed_vectors = nn.Parameter(torch.randn(1, self.n_seeds, self.d_bot) * 0.02)
        self.pma = _SetMAB(self.d_bot, self.n_heads, self.dropout_p)
        self.sab_post: _SetMAB | None = _SetMAB(self.d_bot, self.n_heads, self.dropout_p) if self.n_seeds >= 2 else None
        self.proj, self.out_norm = nn.Linear(self.n_seeds * self.d_bot, self.d_out, bias=False), nn.LayerNorm(self.d_out)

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
        diag: dict[str, float] = {"text_syndication_dup_rate": float(self._last_syndication_dup_rate)}
        if self.use_temporal_decay and self.alpha_age is not None and self.beta_carryover is not None and self.beta_offhours is not None:
            diag["text_hawkes_alpha"] = float(F.softplus(self.alpha_age.detach()).item())
            diag["text_hawkes_beta_carryover"] = float(self.beta_carryover.detach().item())
            diag["text_hawkes_beta_offhours"] = float(self.beta_offhours.detach().item())
            diag["text_carryover_share"] = float(self._last_carryover_share)
        return diag

    def _forward_4d(
        self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, msg_count: torch.Tensor, *,
        bag_age_hours: torch.Tensor | None = None, bag_is_offhours: torch.Tensor | None = None, return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, max_items = _validate_4d_bag_shapes(
            bag_embs, bag_mask, msg_count, bag_age_hours, bag_is_offhours,
            layer_mode=self.layer_mode, n_layers=self.layer_mixer.n_layers, raw_dim=self.raw_dim,
        )
        bag_mask_bool = bag_mask.to(dtype=torch.bool)
        has_news = (bag_mask_bool.sum(dim=-1) > 0) & (msg_count > 0)
        if max_items == 0:
            self._last_carryover_share, self._last_syndication_dup_rate = 0.0, 0.0
            text_exo = bag_embs.new_zeros((bsz, seq_len, self.out_dim))
            return (text_exo, bag_embs.new_zeros((bsz, seq_len, 0))) if return_weights else text_exo

        active_slots = bag_mask_bool & has_news.unsqueeze(-1)
        mixed_raw = self.layer_mixer(bag_embs)
        mixed = torch.where(active_slots.unsqueeze(-1), torch.nan_to_num(mixed_raw, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(mixed_raw))

        is_dup, self._last_syndication_dup_rate = _compute_intra_bag_dedup_mask(mixed, bag_mask_bool, has_news, cos_threshold=self.dedup_intra_bag_cos_threshold)
        dedup_log_bias = (
            torch.where(is_dup, torch.full_like(mixed[..., 0], math.log(self.dedup_duplicate_weight)), torch.zeros_like(mixed[..., 0]))
            if is_dup is not None else None
        )

        h_tilde = self.bottleneck(mixed)
        active_f = active_slots.unsqueeze(-1).to(dtype=h_tilde.dtype)
        h_tilde = h_tilde * active_f

        safe_mask = active_slots.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_news)
        flat_bl = bsz * seq_len
        safe_flat = safe_mask.reshape(flat_bl, max_items)
        dedup_flat = dedup_log_bias.reshape(flat_bl, max_items) if dedup_log_bias is not None else None
        z_flat, _ = self.sab_in(
            h_tilde.reshape(flat_bl, max_items, self.d_bot), h_tilde.reshape(flat_bl, max_items, self.d_bot),
            key_valid_mask=safe_flat, key_log_bias=dedup_flat,
        )
        z = z_flat.view(bsz, seq_len, max_items, self.d_bot) * active_f

        pma_bias: torch.Tensor | None = dedup_log_bias
        if self.use_temporal_decay and self.alpha_age is not None and self.beta_carryover is not None and self.beta_offhours is not None:
            temporal_bias = z.new_zeros((bsz, seq_len, max_items), dtype=torch.float32)
            if bag_age_hours is not None:
                age_safe = torch.nan_to_num(bag_age_hours.to(device=z.device, dtype=torch.float32), nan=0.0, posinf=168.0, neginf=0.0).clamp(0.0, 168.0)
                carryover = (age_safe > self.carryover_threshold_hours).to(dtype=torch.float32)
                self._last_carryover_share = float(carryover[active_slots].detach().float().mean().item()) if bool(active_slots.any()) else 0.0
                temporal_bias = temporal_bias - F.softplus(self.alpha_age).float() * torch.log1p(age_safe) + self.beta_carryover.float() * carryover
            else:
                self._last_carryover_share = 0.0
            if bag_is_offhours is not None:
                off_safe = torch.nan_to_num(bag_is_offhours.to(device=z.device, dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                mask_f = active_slots.to(dtype=torch.float32)
                off_centered = (off_safe - (off_safe * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)) * mask_f
                temporal_bias = temporal_bias + self.beta_offhours.float() * off_centered
            pma_bias = temporal_bias if pma_bias is None else (pma_bias + temporal_bias)
        else:
            self._last_carryover_share = 0.0

        z_pma = (self.pma_rff(z) * active_f).reshape(flat_bl, max_items, self.d_bot)
        seeds = self.seed_vectors.to(device=z_pma.device, dtype=z_pma.dtype).expand(flat_bl, self.n_seeds, self.d_bot)
        pma_bias_flat = pma_bias.reshape(flat_bl, max_items) if pma_bias is not None else None
        pooled_flat, pma_attn_flat = self.pma(seeds, z_pma, key_valid_mask=safe_flat, key_log_bias=pma_bias_flat)
        if self.sab_post is not None:
            pooled_flat, _ = self.sab_post(pooled_flat, pooled_flat)

        s_text = self.out_norm(self.proj(pooled_flat.reshape(bsz, seq_len, self.n_seeds * self.d_bot)))
        s_text = s_text * has_news.unsqueeze(-1).to(dtype=s_text.dtype)
        if self.use_temporal_decay and self.alpha_age is not None and self.beta_carryover is not None and self.beta_offhours is not None:
            if bag_age_hours is None:
                s_text = s_text + (0.0 * (F.softplus(self.alpha_age).sum() + F.softplus(self.beta_carryover).sum())).to(dtype=s_text.dtype)
            if bag_is_offhours is None:
                s_text = s_text + (0.0 * F.softplus(self.beta_offhours).sum()).to(dtype=s_text.dtype)

        text_exo = _append_msg_vol(s_text, has_news, msg_count, self.msg_vol_scale)
        if return_weights:
            return text_exo, pma_attn_flat.mean(dim=1).view(bsz, seq_len, max_items) * has_news.unsqueeze(-1).to(dtype=pma_attn_flat.dtype)
        return text_exo


__all__ = ["FinBERTLayerMixer", "GatedAttentionMILTextEncoder", "NaiveMeanTextEncoder", "SetTransformerTextEncoder"]
