"""Stage 1 plug-in multimodal fusions and functional Excess-Loss OGM-GE modulation.

Eliminates ``inspect.signature`` probing and mutable ``self._latest_*`` side-channels by
returning immutable :class:`~src.stage1.contracts.FusionState` values and consuming
``Stage1Output.diagnostics["branch_preds"]``.

Grounded in:
- [models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, App. J]
- [models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]
- [models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)]
- [models/multimodal/Rahimikia_2024_Realised_Volatility_Word_Embedding.pdf | pp. 1, 6 | Sec. 1-2]
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from src.models.direct_quantile_heads import NEWS_SCALE_FEAT_DIM
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles
from src.stage1.contracts import FusionState, Stage1Output
from src.stage1.registry import register_fusion


def _sinusoidal_pos_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """Build deterministic sinusoidal positional encoding ``[1, seq_len, d_model]``."""
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    if d_model > 1:
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
    return pe.unsqueeze(0)


def compute_causal_news_scale_feats(
    x_text_clean: torch.Tensor,
    txt_repr: torch.Tensor,
    day_has_news: torch.Tensor,
    win_has_news_2d: torch.Tensor,
) -> torch.Tensor:
    """Build 4D causal news-volatility summary ``[B, 4]`` zeroed on empty-news windows.

    Grounded in [models/multimodal/Rahimikia_2024_Realised_Volatility_Word_Embedding.pdf | pp. 1, 6 | Sec. 1-2].
    """
    del day_has_news
    bsz = x_text_clean.size(0)
    dtype = x_text_clean.dtype
    device = x_text_clean.device

    win_mask = (win_has_news_2d > 0.0).to(device=device, dtype=dtype)
    if win_mask.ndim == 1:
        win_mask = win_mask.unsqueeze(-1)
    assert win_mask.shape == (bsz, 1), (
        f"Expected win_has_news_2d {(bsz, 1)}, got {tuple(win_mask.shape)}"
    )

    last_day_msg_vol = x_text_clean[:, -1:, -1].clamp(0.0, 10.0)  # [B, 1]
    txt_l2_norm = (
        txt_repr.to(device=device, dtype=dtype).norm(dim=-1, keepdim=True)
        / math.sqrt(max(int(txt_repr.size(-1)), 1))
    ).clamp(0.0, 10.0)  # [B, 1]
    recent_5d_msg_vol = (
        x_text_clean[:, -min(int(x_text_clean.size(1)), 5) :, -1]
        .clamp(0.0, 10.0)
        .mean(dim=1, keepdim=True)
    )  # [B, 1]

    feats = (
        torch.cat(
            [last_day_msg_vol, win_mask, txt_l2_norm, recent_5d_msg_vol],
            dim=-1,
        )
        * win_mask
    )  # [B, 4]
    assert feats.shape == (bsz, NEWS_SCALE_FEAT_DIM)
    return feats


@register_fusion("none")
class IdentityFusion(nn.Module):
    """Unimodal identity fusion pooling numerical tokens without text interaction."""

    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        """Pool ``tokens [B, T_tok, d_token]`` into ``FusionState(h_repr=[B, d_repr])``."""
        del x_text
        assert tokens.ndim == 3, f"Expected tokens [B, T_tok, d_token], got {tuple(tokens.shape)}"
        h_repr = pool_fn(tokens)  # [B, d_repr]
        assert h_repr.ndim == 2 and h_repr.size(0) == tokens.size(0)
        return FusionState(h_repr=h_repr)


@register_fusion("timemmd")
class TimeMMDFusion(nn.Module):
    """Time-MMD late fusion module producing masked text logits and causal news-scale features.

    Grounded in [models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, App. J]:
    - Masks empty days prior to temporal pooling and multiplies text logits by ``win_has_news``.
    - Initializes ``weight_num = 1.0``, ``weight_text = weight_text_init`` (0.0 by default)
      for zero-residual Epoch-0 unimodal parity.
    """

    def __init__(
        self,
        seq_len: int = 60,
        horizon: int = 10,
        d_text: int = 17,
        hidden_dim: int = 32,
        dropout: float = 0.0,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        weight_text_init: float = 0.0,
        *,
        use_news_scale: bool = True,
        pooling_mode: Literal["masked_recency", "linear"] = "linear",
        text_out_dim: int | None = None,
    ) -> None:
        super().__init__()
        if int(seq_len) < 1 or int(horizon) < 1 or int(d_text) < 1 or int(hidden_dim) < 1:
            raise ValueError("seq_len, horizon, d_text, and hidden_dim must be >= 1")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not math.isfinite(float(weight_text_init)):
            raise ValueError(f"weight_text_init must be finite, got {weight_text_init!r}")
        if pooling_mode not in ("masked_recency", "linear"):
            raise ValueError(
                f"Unsupported pooling_mode {pooling_mode!r}; expected 'masked_recency' or 'linear'"
            )

        self.seq_len: int = int(seq_len)
        self.horizon: int = int(horizon)
        self.d_text: int = int(d_text)
        self.hidden_dim: int = int(hidden_dim)
        self.dropout_p: float = float(dropout)
        self.quantiles: tuple[float, ...] = _validate_quantiles(quantiles)
        self.n_quantiles: int = len(self.quantiles)
        self.use_news_scale: bool = bool(use_news_scale)
        self.pooling_mode: Literal["masked_recency", "linear"] = pooling_mode
        resolved_out_dim = (
            int(text_out_dim) if text_out_dim is not None else self.horizon * self.n_quantiles
        )
        if resolved_out_dim < 1:
            raise ValueError(f"text_out_dim must be >= 1, got {resolved_out_dim}")
        self.text_out_dim: int = resolved_out_dim

        self.text_proj = nn.Sequential(
            nn.Linear(self.d_text, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.temporal_pool: nn.Linear | None
        self.recency_decay_raw: nn.Parameter | None
        if self.pooling_mode == "linear":
            self.temporal_pool = nn.Linear(self.seq_len, 1)
            self.recency_decay_raw = None
        else:
            self.temporal_pool = None
            self.recency_decay_raw = nn.Parameter(
                torch.tensor(math.log(math.expm1(math.log(2.0) / 5.0)), dtype=torch.float32)
            )
        self.text_head = nn.Sequential(
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.text_out_dim),
        )
        self.weight_num = nn.Parameter(torch.ones(1))
        self.weight_text = nn.Parameter(torch.full((1,), float(weight_text_init)))

    def get_fusion_diagnostics(self) -> dict[str, float]:
        """Return detached linear fusion weights for run telemetry."""
        diag: dict[str, float] = {
            "timemmd_weight_num_mean": float(self.weight_num.detach().float().mean().item()),
            "timemmd_weight_text_mean": float(self.weight_text.detach().float().mean().item()),
        }
        if self.recency_decay_raw is not None:
            diag["timemmd_recency_decay"] = float(
                F.softplus(self.recency_decay_raw.detach().float()).item()
            )
        return diag

    def _compute_empty_batch_zero_touch(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        zero_touch_mods: tuple[nn.Module | None, ...] = (
            self.text_proj,
            self.temporal_pool,
            self.text_head,
        )
        zero_touch = 0.0 * sum(
            (
                p.sum()
                for mod in zero_touch_mods
                if mod is not None
                for p in mod.parameters()
                if p.requires_grad
            ),
            start=self.weight_text.sum() * 0.0 + self.weight_num.sum() * 0.0,
        )
        if self.recency_decay_raw is not None and self.recency_decay_raw.requires_grad:
            zero_touch = zero_touch + 0.0 * self.recency_decay_raw.sum()
        return zero_touch.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        """Pool numerical ``tokens [B, T_tok, d_token]`` and encode ``x_text [B, L, d_text]``."""
        if x_text is None:
            raise ValueError("x_text is required for TimeMMDFusion")
        assert tokens.ndim == 3, f"Expected tokens [B, T_tok, d_token], got {tuple(tokens.shape)}"
        bsz = tokens.size(0)
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )

        h_repr = pool_fn(tokens)  # [B, d_repr]
        assert h_repr.ndim == 2 and h_repr.size(0) == bsz

        x_text_clean = torch.nan_to_num(x_text, nan=0.0, posinf=0.0, neginf=0.0)
        day_has_news = x_text_clean.abs().sum(dim=-1, keepdim=True) > 0  # [B, L, 1]
        win_has_news_b = day_has_news.any(dim=1, keepdim=True)  # [B, 1, 1] bool
        win_has_news = win_has_news_b.to(dtype=tokens.dtype)  # [B, 1, 1]

        txt_feat = self.text_proj(x_text_clean) * day_has_news.to(
            dtype=x_text_clean.dtype
        )  # [B, L, hidden_dim]
        if self.pooling_mode == "masked_recency":
            assert self.recency_decay_raw is not None
            lags = torch.arange(
                self.seq_len - 1, -1, -1, device=x_text_clean.device, dtype=x_text_clean.dtype
            ).view(1, self.seq_len, 1)
            decay = F.softplus(
                self.recency_decay_raw.to(device=x_text_clean.device, dtype=x_text_clean.dtype)
            )
            weights = day_has_news.to(dtype=x_text_clean.dtype) * torch.exp(-decay * lags)
            txt_pooled = (txt_feat * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(
                1e-6
            )  # [B, hidden_dim]
        else:
            assert self.temporal_pool is not None
            txt_pooled = self.temporal_pool(txt_feat.transpose(1, 2)).squeeze(
                -1
            )  # [B, hidden_dim]

        txt_out = self.text_head(txt_pooled)  # [B, text_out_dim]
        assert txt_out.shape == (bsz, self.text_out_dim)

        news_scale_feats = (
            compute_causal_news_scale_feats(
                x_text_clean,
                txt_pooled,
                day_has_news,
                win_has_news.squeeze(-1),
            )
            if self.use_news_scale
            else None
        )

        zero_touch: torch.Tensor | None = (
            self._compute_empty_batch_zero_touch(tokens)
            if (torch.is_grad_enabled() and not bool(day_has_news.any()))
            else None
        )

        branch_aux: dict[str, Any] = {
            "fusion_mode": "timemmd",
            "txt_out": txt_out,
            "weight_num": self.weight_num,
            "weight_text": self.weight_text,
            "win_has_news": win_has_news,
            "win_has_news_b": win_has_news_b,
            "win_has_news_mask": win_has_news_b.view(bsz),
            "zero_touch": zero_touch,
        }
        return FusionState(
            h_repr=h_repr,
            branch_aux=branch_aux,
            news_scale_feats=news_scale_feats,
            diagnostics=self.get_fusion_diagnostics(),
        )


@register_fusion("msgca")
class MSGCAFusion(nn.Module):
    """Multimodal Gated Cross-Attention (MSGCA) token-level fusion module.

    Grounded in [models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]:
    1. Numerical tokens ``H_i [B, T_tok, D]`` query daily projected + positionally encoded
       text sequence ``H_d [B, L, D]`` with ``safe_day`` empty-day key masking.
    2. Primary numerical modality gates cross-modal features:
       ``H_gated = proj_a(LayerNorm(H_att)) * sigmoid(proj_b(H_i))``.
    3. ``tanh(msgca_gate) * win_has_news`` residual guarantees exact Step-0 and empty-news
       unimodal parity.
    """

    pos_emb: torch.Tensor

    def __init__(
        self,
        d_token: int,
        seq_len: int = 60,
        horizon: int = 10,
        d_text: int = 17,
        n_heads: int = 4,
        dropout: float = 0.0,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        *,
        msgca_gate_init: float = 0.0,
        enable_text_aux: bool = False,
        use_news_scale: bool = True,
        text_out_dim: int | None = None,
    ) -> None:
        super().__init__()
        if int(seq_len) < 1 or int(horizon) < 1 or int(d_text) < 1 or int(n_heads) < 1:
            raise ValueError("seq_len, horizon, d_text, and n_heads must be >= 1")
        if int(d_token) < 1 or int(d_token) % int(n_heads) != 0:
            raise ValueError(
                f"d_token={d_token} must be >= 1 and divisible by n_heads={n_heads}"
            )
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not math.isfinite(float(msgca_gate_init)):
            raise ValueError(f"msgca_gate_init must be finite, got {msgca_gate_init!r}")

        self.d_token: int = int(d_token)
        self.seq_len: int = int(seq_len)
        self.horizon: int = int(horizon)
        self.d_text: int = int(d_text)
        self.n_heads: int = int(n_heads)
        self.dropout_p: float = float(dropout)
        self.quantiles: tuple[float, ...] = _validate_quantiles(quantiles)
        self.n_quantiles: int = len(self.quantiles)
        self.enable_text_aux: bool = bool(enable_text_aux)
        self.use_news_scale: bool = bool(use_news_scale)

        self.text_in_proj = nn.Sequential(
            nn.Linear(self.d_text, self.d_token),
            nn.LayerNorm(self.d_token),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.register_buffer(
            "pos_emb",
            _sinusoidal_pos_encoding(self.seq_len, self.d_token),
            persistent=False,
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_token,
            num_heads=self.n_heads,
            dropout=self.dropout_p,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(self.d_token)
        self.proj_a = nn.Linear(self.d_token, self.d_token)
        self.proj_b = nn.Linear(self.d_token, self.d_token)
        self.msgca_gate = nn.Parameter(torch.full((1,), float(msgca_gate_init)))

        resolved_out_dim = (
            int(text_out_dim) if text_out_dim is not None else self.horizon * self.n_quantiles
        )
        if resolved_out_dim < 1:
            raise ValueError(f"text_out_dim must be >= 1, got {resolved_out_dim}")
        self.text_out_dim: int = resolved_out_dim
        self.text_aux_head: nn.Linear | None = (
            nn.Linear(self.d_token, self.text_out_dim) if self.enable_text_aux else None
        )

    def get_fusion_diagnostics(self) -> dict[str, float]:
        """Return detached MSGCA gate diagnostics."""
        gate_raw = float(self.msgca_gate.detach().float().mean().item())
        gate_tanh = float(torch.tanh(self.msgca_gate.detach().float()).mean().item())
        return {
            "msgca_gate_raw": gate_raw,
            "msgca_gate_tanh": gate_tanh,
        }

    def _compute_empty_batch_zero_touch(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        zero_touch_mods: tuple[nn.Module | None, ...] = (
            self.text_in_proj,
            self.cross_attn,
            self.attn_norm,
            self.proj_a,
            self.proj_b,
            self.text_aux_head,
        )
        zero_touch = 0.0 * sum(
            (
                p.sum()
                for mod in zero_touch_mods
                if mod is not None
                for p in mod.parameters()
                if p.requires_grad
            ),
            start=self.msgca_gate.sum() * 0.0,
        )
        return zero_touch.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        """Fuse numerical ``tokens [B, T_tok, d_token]`` with ``x_text [B, L, d_text]``."""
        if x_text is None:
            raise ValueError("x_text is required for MSGCAFusion")
        bsz = tokens.size(0)
        assert tokens.ndim == 3 and tokens.size(-1) == self.d_token, (
            f"Expected tokens [B={bsz}, T_tok, {self.d_token}], got {tuple(tokens.shape)}"
        )
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )

        x_text_clean = torch.nan_to_num(
            x_text.to(device=tokens.device, dtype=tokens.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        day_has_news = x_text_clean.abs().sum(dim=-1) > 0  # [B, L]
        win_has_news = day_has_news.any(dim=-1)  # [B]

        pos = self.pos_emb.to(device=x_text_clean.device, dtype=x_text_clean.dtype)
        h_d_raw = self.text_in_proj(x_text_clean)  # [B, L, D]
        day_mask_f = day_has_news.unsqueeze(-1).to(dtype=x_text_clean.dtype)  # [B, L, 1]
        h_d = (h_d_raw + pos) * day_mask_f  # [B, L, D]
        txt_pooled = (h_d_raw * day_mask_f).sum(dim=1) / day_mask_f.sum(dim=1).clamp_min(
            1.0
        )  # [B, D]

        safe_day = day_has_news.clone()
        safe_day[:, 0] = safe_day[:, 0] | (~win_has_news)
        h_att, _ = self.cross_attn(
            query=tokens,
            key=h_d,
            value=h_d,
            key_padding_mask=~safe_day,
            need_weights=False,
        )  # [B, T_tok, D]

        h_a = self.proj_a(self.attn_norm(h_att))
        h_b = torch.sigmoid(self.proj_b(tokens))
        h_gated = h_a * h_b  # [B, T_tok, D]

        gate_scale = torch.tanh(self.msgca_gate).to(
            device=tokens.device, dtype=tokens.dtype
        ) * win_has_news.to(dtype=tokens.dtype).view(bsz, 1, 1)
        h_fused = tokens + gate_scale * h_gated  # [B, T_tok, D]

        h_repr = pool_fn(h_fused)  # [B, d_repr]
        assert h_repr.ndim == 2 and h_repr.size(0) == bsz

        news_scale_feats = (
            compute_causal_news_scale_feats(
                x_text_clean,
                txt_pooled,
                day_has_news.unsqueeze(-1),
                win_has_news.to(dtype=x_text_clean.dtype).unsqueeze(-1),
            )
            if self.use_news_scale
            else None
        )

        zero_touch: torch.Tensor | None = None
        if torch.is_grad_enabled() and not bool(win_has_news.any()):
            zero_touch = self._compute_empty_batch_zero_touch(tokens)
            h_repr = h_repr + zero_touch

        branch_aux: dict[str, Any] | None = None
        if self.training and self.text_aux_head is not None:
            with torch.no_grad():
                h_ts_repr_det = pool_fn(tokens.detach()).detach()
            txt_aux_raw = self.text_aux_head(txt_pooled)  # [B, text_out_dim]
            branch_aux = {
                "fusion_mode": "msgca_aux",
                "h_ts_repr_det": h_ts_repr_det,
                "txt_aux_raw": txt_aux_raw,
                "win_has_news_mask": win_has_news,
                "zero_touch": zero_touch,
            }
        elif zero_touch is not None:
            branch_aux = {
                "fusion_mode": "msgca",
                "zero_touch": zero_touch,
            }

        return FusionState(
            h_repr=h_repr,
            branch_aux=branch_aux,
            news_scale_feats=news_scale_feats,
            diagnostics=self.get_fusion_diagnostics(),
        )


def _pinball_branch_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
) -> torch.Tensor:
    taus = tuple(float(q) for q in quantiles)
    u = target.unsqueeze(-1) - pred  # [N_act, H, Q]
    tau_view = pred.new_tensor(taus).view(*((1,) * target.ndim), len(taus))
    return torch.maximum(tau_view * u, (tau_view - 1.0) * u).mean()


def compute_ogm_excess_ratio(
    loss_txt: float,
    loss_ts: float,
    loss_null: float,
    *,
    eps: float = 1e-4,
) -> float:
    """Compute prior-anchored excess-loss skill ratio ``rho_ts^ex = e_ts / e_txt``.

    Grounded in [models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)]:
    anchors modality skill gains ``e_m = max(L_0 - L_m, eps)`` against the zero-logit prior ``L_0``.
    """
    eps_f = max(float(eps), 1e-12)
    l0 = float(loss_null)
    e_ts = max(l0 - float(loss_ts), eps_f)
    e_txt = max(l0 - float(loss_txt), eps_f)
    return float(e_ts / e_txt)


def compute_ogm_modulation_factor(
    rho_modality: float,
    ogm_alpha: float,
    *,
    k_min: float = 0.5,
) -> float:
    """Compute bounded OGM gradient attenuation factor ``k_m in [k_min, 1]`` (Peng et al. Eq. (9))."""
    if ogm_alpha <= 0.0 or rho_modality <= 1.0:
        return 1.0
    clipped_excess = min(max(float(rho_modality) - 1.0, 0.0), 2.0)
    return float(max(float(k_min), 1.0 - math.tanh(float(ogm_alpha) * clipped_excess)))


def apply_excess_loss_ogm_ge(
    diagnostics_or_output: Mapping[str, Any] | Stage1Output,
    y_target: torch.Tensor,
    param_groups: Mapping[str, Sequence[nn.Parameter]],
    *,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ogm_alpha: float = 0.5,
    k_min: float = 0.5,
    ge_std: float = 0.0,
    eps: float = 1e-4,
    valid_mask: torch.Tensor | None = None,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Scale dominant modality gradients in-place using prior-anchored Excess-Loss OGM-GE.

    Reads ``branch_preds`` from ``Stage1Output.diagnostics["branch_preds"]`` (zero mutable
    ``self._latest_*`` side-channels) and modulates ``param_groups["backbone"]`` or
    ``param_groups["text_fusion"]`` following
    [models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)].
    """
    if not math.isfinite(float(ogm_alpha)) or float(ogm_alpha) < 0.0:
        raise ValueError(f"ogm_alpha must be finite and >= 0.0, got {ogm_alpha}")
    if not math.isfinite(float(k_min)) or not (0.0 < float(k_min) <= 1.0):
        raise ValueError(f"k_min must lie in (0.0, 1.0], got {k_min}")
    if not math.isfinite(float(ge_std)) or float(ge_std) < 0.0:
        raise ValueError(f"ge_std must be finite and >= 0.0, got {ge_std}")

    if isinstance(diagnostics_or_output, Stage1Output):
        diag_map: Mapping[str, Any] = diagnostics_or_output.diagnostics
        resolved_valid = (
            diagnostics_or_output.valid_mask if valid_mask is None else valid_mask
        )
    else:
        diag_map = diagnostics_or_output
        resolved_valid = valid_mask

    branch_preds = diag_map.get("branch_preds")
    if not isinstance(branch_preds, Mapping) or float(ogm_alpha) == 0.0:
        return {
            "k_ts": 1.0,
            "k_text": 1.0,
            "rho_ts_excess": 1.0,
            "active": 0.0,
        }

    q_hat_ts_det = branch_preds["q_hat_ts_det"]
    q_hat_txt_live = branch_preds["q_hat_txt_live"]
    q_hat_null = branch_preds["q_hat_null"]
    win_has_news = branch_preds["win_has_news"]
    assert isinstance(q_hat_ts_det, torch.Tensor)
    assert isinstance(q_hat_txt_live, torch.Tensor)
    assert isinstance(q_hat_null, torch.Tensor)
    assert isinstance(win_has_news, torch.Tensor)

    lead_shape = y_target.shape[:-1]
    if win_has_news.shape != lead_shape:
        raise ValueError(
            f"Expected win_has_news shape {lead_shape} matching y_target {tuple(y_target.shape)}, "
            f"got {tuple(win_has_news.shape)}"
        )

    active_mask = win_has_news.to(device=y_target.device, dtype=torch.bool)
    if resolved_valid is not None:
        if resolved_valid.shape != lead_shape:
            raise ValueError(
                f"Expected valid_mask shape {lead_shape}, got {tuple(resolved_valid.shape)}"
            )
        active_mask = active_mask & resolved_valid.to(device=y_target.device, dtype=torch.bool)

    if not bool(active_mask.any()):
        return {
            "k_ts": 1.0,
            "k_text": 1.0,
            "rho_ts_excess": 1.0,
            "active": 0.0,
        }

    eval_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        loss_fn
        if loss_fn is not None
        else lambda pred, tgt: _pinball_branch_loss(pred, tgt, quantiles=quantiles)
    )

    with torch.no_grad():
        y_act = y_target[active_mask]
        loss_ts = float(eval_loss_fn(q_hat_ts_det.detach()[active_mask], y_act).item())
        loss_txt = float(eval_loss_fn(q_hat_txt_live.detach()[active_mask], y_act).item())
        loss_null = float(eval_loss_fn(q_hat_null.detach()[active_mask], y_act).item())

    rho_ts = compute_ogm_excess_ratio(loss_txt, loss_ts, loss_null, eps=eps)
    rho_txt = 1.0 / max(rho_ts, 1e-12)
    k_ts = compute_ogm_modulation_factor(rho_ts, ogm_alpha, k_min=k_min)
    k_text = compute_ogm_modulation_factor(rho_txt, ogm_alpha, k_min=k_min)

    def _modulate_group(params: Sequence[nn.Parameter], factor: float) -> None:
        if factor >= 1.0:
            return
        for param in params:
            if param.grad is None:
                continue
            param.grad.mul_(factor)
            if float(ge_std) > 0.0:
                noise = torch.empty_like(param.grad).normal_(
                    mean=0.0, std=float(ge_std), generator=generator
                )
                param.grad.add_(noise)

    _modulate_group(param_groups.get("backbone", ()), k_ts)
    _modulate_group(param_groups.get("text_fusion", ()), k_text)

    return {
        "k_ts": float(k_ts),
        "k_text": float(k_text),
        "rho_ts_excess": float(rho_ts),
        "loss_ts": float(loss_ts),
        "loss_txt": float(loss_txt),
        "loss_null": float(loss_null),
        "active": 1.0,
    }


__all__ = [
    "IdentityFusion",
    "MSGCAFusion",
    "TimeMMDFusion",
    "apply_excess_loss_ogm_ge",
    "compute_causal_news_scale_feats",
    "compute_ogm_excess_ratio",
    "compute_ogm_modulation_factor",
]
