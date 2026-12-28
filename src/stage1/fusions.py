"""Stage 1 plug-in multimodal fusions and functional Excess-Loss OGM-GE modulation.

Grounded in [Time-MMD.pdf | pp. 7, 26], [MSGCA_2024 | pp. 6-7 | Eqs. (10)-(14)], and [Peng_2022 | p. 4 | Eqs. (8)-(11)].
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from src.models.direct_quantile_heads import NEWS_SCALE_FEAT_DIM
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    _validate_quantiles,
)
from src.stage1.contracts import FusionState, Stage1Output
from src.stage1.registry import register_fusion


def _sinusoidal_pos_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    if d_model > 1:
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
    return pe.unsqueeze(0)


def compute_causal_news_scale_feats(
    x_text_clean: torch.Tensor, txt_repr: torch.Tensor, day_has_news: torch.Tensor, win_has_news_2d: torch.Tensor
) -> torch.Tensor:
    del day_has_news
    bsz, dtype, device = x_text_clean.size(0), x_text_clean.dtype, x_text_clean.device
    win_mask = (win_has_news_2d > 0.0).to(device=device, dtype=dtype)
    if win_mask.ndim == 1:
        win_mask = win_mask.unsqueeze(-1)
    assert win_mask.shape == (bsz, 1)
    last_day = x_text_clean[:, -1:, -1].clamp(0.0, 10.0)
    txt_l2 = (txt_repr.to(device=device, dtype=dtype).norm(dim=-1, keepdim=True) / math.sqrt(max(int(txt_repr.size(-1)), 1))).clamp(0.0, 10.0)
    rec_5d = x_text_clean[:, -min(int(x_text_clean.size(1)), 5) :, -1].clamp(0.0, 10.0).mean(dim=1, keepdim=True)
    feats = torch.cat([last_day, win_mask, txt_l2, rec_5d], dim=-1) * win_mask
    assert feats.shape == (bsz, NEWS_SCALE_FEAT_DIM)
    return feats


@register_fusion("none")
class IdentityFusion(nn.Module):
    def forward(self, tokens: torch.Tensor, pool_fn: Callable[[torch.Tensor], torch.Tensor], x_text: torch.Tensor | None = None) -> FusionState:
        del x_text
        assert tokens.ndim == 3
        h_repr = pool_fn(tokens)
        assert h_repr.ndim == 2 and h_repr.size(0) == tokens.size(0)
        return FusionState(h_repr=h_repr)


@register_fusion("timemmd")
class TimeMMDFusion(nn.Module):
    def __init__(
        self, seq_len: int = 60, horizon: int = 10, d_text: int = 17, hidden_dim: int = 32,
        dropout: float = 0.0, quantiles: Sequence[float] = STAGE1_QUANTILES, weight_text_init: float = 0.0, *,
        use_news_scale: bool = True, pooling_mode: Literal["masked_recency", "linear"] = "linear", text_out_dim: int | None = None,
    ) -> None:
        super().__init__()
        if min(int(seq_len), int(horizon), int(d_text), int(hidden_dim)) < 1 or not (0.0 <= float(dropout) < 1.0):
            raise ValueError("Invalid TimeMMDFusion dimensions or dropout")
        if not math.isfinite(float(weight_text_init)) or pooling_mode not in ("masked_recency", "linear"):
            raise ValueError("Invalid weight_text_init or pooling_mode")
        self.seq_len, self.horizon, self.d_text, self.hidden_dim = int(seq_len), int(horizon), int(d_text), int(hidden_dim)
        self.dropout_p, self.use_news_scale = float(dropout), bool(use_news_scale)
        self.quantiles: tuple[float, ...] = _validate_quantiles(quantiles)
        self.n_quantiles: int = len(self.quantiles)
        self.pooling_mode: Literal["masked_recency", "linear"] = pooling_mode
        resolved_out = int(text_out_dim) if text_out_dim is not None else self.horizon * self.n_quantiles
        if resolved_out < 1:
            raise ValueError(f"text_out_dim must be >= 1, got {resolved_out}")
        self.text_out_dim: int = resolved_out

        self.text_proj = nn.Sequential(nn.Linear(self.d_text, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU(), nn.Dropout(self.dropout_p))
        self.temporal_pool: nn.Linear | None = nn.Linear(self.seq_len, 1) if self.pooling_mode == "linear" else None
        self.recency_decay_raw: nn.Parameter | None = (
            None if self.pooling_mode == "linear" else nn.Parameter(torch.tensor(math.log(math.expm1(math.log(2.0) / 5.0)), dtype=torch.float32))
        )
        self.text_head = nn.Sequential(nn.Dropout(self.dropout_p), nn.Linear(self.hidden_dim, self.text_out_dim))
        self.weight_num = nn.Parameter(torch.ones(1))
        self.weight_text = nn.Parameter(torch.full((1,), float(weight_text_init)))

    def get_fusion_diagnostics(self) -> dict[str, float]:
        diag = {
            "timemmd_weight_num_mean": float(self.weight_num.detach().float().mean().item()),
            "timemmd_weight_text_mean": float(self.weight_text.detach().float().mean().item()),
        }
        if self.recency_decay_raw is not None:
            diag["timemmd_recency_decay"] = float(F.softplus(self.recency_decay_raw.detach().float()).item())
        return diag

    def _compute_empty_batch_zero_touch(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        mods: tuple[nn.Module | None, ...] = (self.text_proj, self.temporal_pool, self.text_head)
        zt = 0.0 * sum((p.sum() for m in mods if m is not None for p in m.parameters() if p.requires_grad), start=self.weight_text.sum() * 0.0 + self.weight_num.sum() * 0.0)
        if self.recency_decay_raw is not None and self.recency_decay_raw.requires_grad:
            zt = zt + 0.0 * self.recency_decay_raw.sum()
        return zt.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def forward(self, tokens: torch.Tensor, pool_fn: Callable[[torch.Tensor], torch.Tensor], x_text: torch.Tensor | None = None) -> FusionState:
        if x_text is None:
            raise ValueError("x_text is required for TimeMMDFusion")
        bsz = tokens.size(0)
        assert tokens.ndim == 3 and x_text.shape == (bsz, self.seq_len, self.d_text)
        h_repr = pool_fn(tokens)

        x_text_clean = torch.nan_to_num(x_text.to(device=tokens.device, dtype=tokens.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        day_has_news = x_text_clean.abs().sum(dim=-1, keepdim=True) > 0
        win_has_news_b = day_has_news.any(dim=1, keepdim=True)
        win_has_news = win_has_news_b.to(dtype=tokens.dtype)

        txt_feat = self.text_proj(x_text_clean) * day_has_news.to(dtype=x_text_clean.dtype)
        if self.pooling_mode == "masked_recency":
            assert self.recency_decay_raw is not None
            lags = torch.arange(self.seq_len - 1, -1, -1, device=x_text_clean.device, dtype=x_text_clean.dtype).view(1, self.seq_len, 1)
            weights = day_has_news.to(dtype=x_text_clean.dtype) * torch.exp(-F.softplus(self.recency_decay_raw.to(device=x_text_clean.device, dtype=x_text_clean.dtype)) * lags)
            txt_pooled = (txt_feat * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
        else:
            assert self.temporal_pool is not None
            txt_pooled = self.temporal_pool(txt_feat.transpose(1, 2)).squeeze(-1)

        txt_out = self.text_head(txt_pooled)
        news_feats = compute_causal_news_scale_feats(x_text_clean, txt_pooled, day_has_news, win_has_news.squeeze(-1)) if self.use_news_scale else None
        zero_touch = self._compute_empty_batch_zero_touch(tokens) if (torch.is_grad_enabled() and not bool(day_has_news.any())) else None
        branch_aux: dict[str, Any] = {
            "fusion_mode": "timemmd", "txt_out": txt_out, "weight_num": self.weight_num, "weight_text": self.weight_text,
            "win_has_news": win_has_news, "win_has_news_b": win_has_news_b, "win_has_news_mask": win_has_news_b.view(bsz), "zero_touch": zero_touch,
        }
        return FusionState(h_repr=h_repr, branch_aux=branch_aux, news_scale_feats=news_feats, diagnostics=self.get_fusion_diagnostics())


@register_fusion("msgca")
class MSGCAFusion(nn.Module):
    pos_emb: torch.Tensor

    def __init__(
        self, d_token: int, seq_len: int = 60, horizon: int = 10, d_text: int = 17, n_heads: int = 4,
        dropout: float = 0.0, quantiles: Sequence[float] = STAGE1_QUANTILES, *, msgca_gate_init: float = 0.0,
        enable_text_aux: bool = False, use_news_scale: bool = True, text_out_dim: int | None = None,
    ) -> None:
        super().__init__()
        if min(int(seq_len), int(horizon), int(d_text), int(n_heads)) < 1 or int(d_token) < 1 or int(d_token) % int(n_heads) != 0:
            raise ValueError("Invalid MSGCAFusion dimensions or d_token % n_heads != 0")
        if not (0.0 <= float(dropout) < 1.0) or not math.isfinite(float(msgca_gate_init)):
            raise ValueError("Invalid dropout or msgca_gate_init")
        self.d_token, self.seq_len, self.horizon = int(d_token), int(seq_len), int(horizon)
        self.d_text, self.n_heads, self.dropout_p = int(d_text), int(n_heads), float(dropout)
        self.quantiles: tuple[float, ...] = _validate_quantiles(quantiles)
        self.n_quantiles: int = len(self.quantiles)
        self.enable_text_aux, self.use_news_scale = bool(enable_text_aux), bool(use_news_scale)

        self.text_in_proj = nn.Sequential(nn.Linear(self.d_text, self.d_token), nn.LayerNorm(self.d_token), nn.GELU(), nn.Dropout(self.dropout_p))
        self.register_buffer("pos_emb", _sinusoidal_pos_encoding(self.seq_len, self.d_token), persistent=False)
        self.cross_attn = nn.MultiheadAttention(embed_dim=self.d_token, num_heads=self.n_heads, dropout=self.dropout_p, batch_first=True)
        self.attn_norm, self.proj_a, self.proj_b = nn.LayerNorm(self.d_token), nn.Linear(self.d_token, self.d_token), nn.Linear(self.d_token, self.d_token)
        self.msgca_gate = nn.Parameter(torch.full((1,), float(msgca_gate_init)))

        resolved_out = int(text_out_dim) if text_out_dim is not None else self.horizon * self.n_quantiles
        if resolved_out < 1:
            raise ValueError(f"text_out_dim must be >= 1, got {resolved_out}")
        self.text_out_dim: int = resolved_out
        self.text_aux_head: nn.Linear | None = nn.Linear(self.d_token, self.text_out_dim) if self.enable_text_aux else None

    def get_fusion_diagnostics(self) -> dict[str, float]:
        return {
            "msgca_gate_raw": float(self.msgca_gate.detach().float().mean().item()),
            "msgca_gate_tanh": float(torch.tanh(self.msgca_gate.detach().float()).mean().item()),
        }

    def _compute_empty_batch_zero_touch(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        mods: tuple[nn.Module | None, ...] = (self.text_in_proj, self.cross_attn, self.attn_norm, self.proj_a, self.proj_b, self.text_aux_head)
        zt = 0.0 * sum((p.sum() for m in mods if m is not None for p in m.parameters() if p.requires_grad), start=self.msgca_gate.sum() * 0.0)
        return zt.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def forward(self, tokens: torch.Tensor, pool_fn: Callable[[torch.Tensor], torch.Tensor], x_text: torch.Tensor | None = None) -> FusionState:
        if x_text is None:
            raise ValueError("x_text is required for MSGCAFusion")
        bsz = tokens.size(0)
        assert tokens.ndim == 3 and tokens.size(-1) == self.d_token and x_text.shape == (bsz, self.seq_len, self.d_text)

        x_text_clean = torch.nan_to_num(x_text.to(device=tokens.device, dtype=tokens.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        day_has_news = x_text_clean.abs().sum(dim=-1) > 0
        win_has_news = day_has_news.any(dim=-1)

        pos = self.pos_emb.to(device=x_text_clean.device, dtype=x_text_clean.dtype)
        h_d_raw, day_mask_f = self.text_in_proj(x_text_clean), day_has_news.unsqueeze(-1).to(dtype=x_text_clean.dtype)
        h_d = (h_d_raw + pos) * day_mask_f
        txt_pooled = (h_d_raw * day_mask_f).sum(dim=1) / day_mask_f.sum(dim=1).clamp_min(1.0)

        safe_day = day_has_news.clone()
        safe_day[:, 0] = safe_day[:, 0] | (~win_has_news)
        h_att, _ = self.cross_attn(query=tokens, key=h_d, value=h_d, key_padding_mask=~safe_day, need_weights=False)
        h_gated = self.proj_a(self.attn_norm(h_att)) * torch.sigmoid(self.proj_b(tokens))
        gate_scale = torch.tanh(self.msgca_gate).to(device=tokens.device, dtype=tokens.dtype) * win_has_news.to(dtype=tokens.dtype).view(bsz, 1, 1)
        h_repr = pool_fn(tokens + gate_scale * h_gated)

        news_feats = compute_causal_news_scale_feats(x_text_clean, txt_pooled, day_has_news.unsqueeze(-1), win_has_news.to(dtype=x_text_clean.dtype).unsqueeze(-1)) if self.use_news_scale else None
        zero_touch: torch.Tensor | None = None
        if torch.is_grad_enabled() and not bool(win_has_news.any()):
            zero_touch = self._compute_empty_batch_zero_touch(tokens)
            h_repr = h_repr + zero_touch

        branch_aux: dict[str, Any] | None = None
        if self.training and self.text_aux_head is not None:
            with torch.no_grad():
                h_ts_det = pool_fn(tokens.detach()).detach()
            branch_aux = {"fusion_mode": "msgca_aux", "h_ts_repr_det": h_ts_det, "txt_aux_raw": self.text_aux_head(txt_pooled), "win_has_news_mask": win_has_news, "zero_touch": zero_touch}
        elif zero_touch is not None:
            branch_aux = {"fusion_mode": "msgca", "zero_touch": zero_touch}
        return FusionState(h_repr=h_repr, branch_aux=branch_aux, news_scale_feats=news_feats, diagnostics=self.get_fusion_diagnostics())


def causal_cross_day_surprise(
    h_txt: torch.Tensor,
    day_has_news: torch.Tensor,
    *,
    beta: float = 0.7,
    gamma_nov: float = 0.5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly causal cross-day news surprise innovation ``g_nov * h_perp``.

    For each day ``t`` in ``0..L-1``, reads the EMA prototype ``m_bar_t`` formed ONLY
    from strictly prior news-active days ``0..t-1`` (empty days never dilute the state).
    Updates the EMA state AFTER reading ``m_bar_t`` and ONLY when ``day_has_news[:, t]``.

    Returns ``(h_surprise [B, L, d], g_nov [B, L])``.
    """
    if h_txt.ndim != 3:
        raise ValueError(f"Expected h_txt [B, L, d], got {tuple(h_txt.shape)}")
    bsz, seq_len, dim = h_txt.shape
    if day_has_news.shape != (bsz, seq_len):
        raise ValueError(f"Expected day_has_news {(bsz, seq_len)}, got {tuple(day_has_news.shape)}")
    if not math.isfinite(float(beta)) or not (0.0 <= float(beta) < 1.0):
        raise ValueError(f"surprise beta must be in [0, 1), got {beta}")
    if not math.isfinite(float(gamma_nov)) or not (0.0 <= float(gamma_nov) <= 1.0):
        raise ValueError(f"surprise gamma_nov must be in [0, 1], got {gamma_nov}")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"surprise eps must be > 0, got {eps}")

    if bsz == 0 or seq_len == 0:
        return h_txt.clone(), torch.ones((bsz, seq_len), device=h_txt.device, dtype=h_txt.dtype)

    h_f = h_txt.float()
    news_b = day_has_news.to(device=h_txt.device, dtype=torch.bool)
    beta_f, gamma_f, eps_f = float(beta), float(gamma_nov), float(eps)

    m_state = torch.zeros((bsz, dim), device=h_txt.device, dtype=torch.float32)
    has_prior = torch.zeros((bsz,), device=h_txt.device, dtype=torch.bool)

    surp_steps: list[torch.Tensor] = []
    gnov_steps: list[torch.Tensor] = []
    for t in range(seq_len):
        h_t = h_f[:, t, :]
        active_t = news_b[:, t]

        m_norm = m_state.norm(dim=-1, keepdim=True)
        h_norm = h_t.norm(dim=-1, keepdim=True)
        use_prior = (has_prior & active_t & (m_norm.squeeze(-1) > eps_f)).unsqueeze(-1)

        u_hat = m_state / m_norm.clamp_min(eps_f)
        proj = (h_t * u_hat).sum(dim=-1, keepdim=True).clamp_min(0.0)
        h_perp = torch.where(use_prior, h_t - proj * u_hat, h_t)

        cos_sim = (h_t * m_state).sum(dim=-1, keepdim=True) / (h_norm * m_norm).clamp_min(eps_f)
        g_t = torch.where(use_prior, 1.0 - gamma_f * cos_sim.clamp(min=0.0, max=1.0), torch.ones_like(cos_sim))

        surp_steps.append(g_t * h_perp)
        gnov_steps.append(g_t.squeeze(-1))

        # Strictly causal post-read update: only news-active days update the EMA prototype.
        act_exp = active_t.unsqueeze(-1)
        has_p_exp = has_prior.unsqueeze(-1)
        new_m = torch.where(has_p_exp, beta_f * m_state + (1.0 - beta_f) * h_t, h_t)
        m_state = torch.where(act_exp, new_m, m_state)
        has_prior = has_prior | active_t

    h_surp = torch.stack(surp_steps, dim=1).to(dtype=h_txt.dtype)
    g_nov = torch.stack(gnov_steps, dim=1).to(dtype=h_txt.dtype)
    return h_surp, g_nov


@register_fusion("msgca_surprise")
class MSGCASurpriseFusion(MSGCAFusion):
    """MSGCA fusion with strictly causal cross-day news surprise orthogonalization (Track 06 T3)."""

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
        surprise_ema_beta: float = 0.7,
        surprise_gamma_nov: float = 0.5,
        surprise_eps: float = 1e-6,
    ) -> None:
        super().__init__(
            d_token=d_token,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            n_heads=n_heads,
            dropout=dropout,
            quantiles=quantiles,
            msgca_gate_init=msgca_gate_init,
            enable_text_aux=enable_text_aux,
            use_news_scale=use_news_scale,
            text_out_dim=text_out_dim,
        )
        if not math.isfinite(float(surprise_ema_beta)) or not (0.0 <= float(surprise_ema_beta) < 1.0):
            raise ValueError(f"surprise_ema_beta must be in [0, 1), got {surprise_ema_beta}")
        if not math.isfinite(float(surprise_gamma_nov)) or not (0.0 <= float(surprise_gamma_nov) <= 1.0):
            raise ValueError(f"surprise_gamma_nov must be in [0, 1], got {surprise_gamma_nov}")
        if not math.isfinite(float(surprise_eps)) or float(surprise_eps) <= 0.0:
            raise ValueError(f"surprise_eps must be > 0, got {surprise_eps}")
        self.surprise_ema_beta: float = float(surprise_ema_beta)
        self.surprise_gamma_nov: float = float(surprise_gamma_nov)
        self.surprise_eps: float = float(surprise_eps)
        self._last_mean_g_nov: float = 1.0

    def get_fusion_diagnostics(self) -> dict[str, float]:
        diag = super().get_fusion_diagnostics()
        diag["msgca_surprise_ema_beta"] = self.surprise_ema_beta
        diag["msgca_surprise_gamma_nov"] = self.surprise_gamma_nov
        diag["msgca_surprise_mean_g_nov"] = self._last_mean_g_nov
        return diag

    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        if x_text is None:
            raise ValueError("x_text is required for MSGCASurpriseFusion")
        bsz = tokens.size(0)
        assert tokens.ndim == 3 and tokens.size(-1) == self.d_token and x_text.shape == (bsz, self.seq_len, self.d_text)

        x_text_clean = torch.nan_to_num(x_text.to(device=tokens.device, dtype=tokens.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        day_has_news = x_text_clean.abs().sum(dim=-1) > 0
        win_has_news = day_has_news.any(dim=-1)

        if self.d_text > 1:
            h_emb, meta = x_text_clean[..., :-1], x_text_clean[..., -1:]
            h_surp, g_nov = causal_cross_day_surprise(
                h_emb, day_has_news, beta=self.surprise_ema_beta, gamma_nov=self.surprise_gamma_nov, eps=self.surprise_eps,
            )
            x_text_surp = torch.cat([h_surp, meta], dim=-1)
        else:
            h_surp, g_nov = causal_cross_day_surprise(
                x_text_clean, day_has_news, beta=self.surprise_ema_beta, gamma_nov=self.surprise_gamma_nov, eps=self.surprise_eps,
            )
            x_text_surp = h_surp

        if bool(day_has_news.any()):
            self._last_mean_g_nov = float(g_nov.detach().float()[day_has_news].mean().item())
        else:
            self._last_mean_g_nov = 1.0

        pos = self.pos_emb.to(device=x_text_clean.device, dtype=x_text_clean.dtype)
        h_d_raw, day_mask_f = self.text_in_proj(x_text_surp), day_has_news.unsqueeze(-1).to(dtype=x_text_clean.dtype)
        h_d = (h_d_raw + pos) * day_mask_f
        txt_pooled = (h_d_raw * day_mask_f).sum(dim=1) / day_mask_f.sum(dim=1).clamp_min(1.0)

        safe_day = day_has_news.clone()
        safe_day[:, 0] = safe_day[:, 0] | (~win_has_news)
        h_att, _ = self.cross_attn(query=tokens, key=h_d, value=h_d, key_padding_mask=~safe_day, need_weights=False)
        h_gated = self.proj_a(self.attn_norm(h_att)) * torch.sigmoid(self.proj_b(tokens))
        gate_scale = torch.tanh(self.msgca_gate).to(device=tokens.device, dtype=tokens.dtype) * win_has_news.to(dtype=tokens.dtype).view(bsz, 1, 1)
        h_repr = pool_fn(tokens + gate_scale * h_gated)

        news_feats = (
            compute_causal_news_scale_feats(x_text_clean, txt_pooled, day_has_news.unsqueeze(-1), win_has_news.to(dtype=x_text_clean.dtype).unsqueeze(-1))
            if self.use_news_scale else None
        )
        zero_touch: torch.Tensor | None = None
        if torch.is_grad_enabled() and not bool(win_has_news.any()):
            zero_touch = self._compute_empty_batch_zero_touch(tokens)
            h_repr = h_repr + zero_touch

        branch_aux: dict[str, Any] | None = None
        if self.training and self.text_aux_head is not None:
            with torch.no_grad():
                h_ts_det = pool_fn(tokens.detach()).detach()
            branch_aux = {
                "fusion_mode": "msgca_aux",
                "h_ts_repr_det": h_ts_det,
                "txt_aux_raw": self.text_aux_head(txt_pooled),
                "win_has_news_mask": win_has_news,
                "zero_touch": zero_touch,
            }
        elif zero_touch is not None:
            branch_aux = {"fusion_mode": "msgca_surprise", "zero_touch": zero_touch}
        return FusionState(h_repr=h_repr, branch_aux=branch_aux, news_scale_feats=news_feats, diagnostics=self.get_fusion_diagnostics())


def compute_ogm_excess_ratio(loss_txt: float, loss_ts: float, loss_null: float, *, eps: float = 1e-4) -> float:
    eps_f, l0 = max(float(eps), 1e-12), float(loss_null)
    return float(max(l0 - float(loss_ts), eps_f) / max(l0 - float(loss_txt), eps_f))


def compute_ogm_modulation_factor(rho_modality: float, ogm_alpha: float, *, k_min: float = 0.5) -> float:
    if ogm_alpha <= 0.0 or rho_modality <= 1.0:
        return 1.0
    return float(max(float(k_min), 1.0 - math.tanh(float(ogm_alpha) * min(max(float(rho_modality) - 1.0, 0.0), 2.0))))


def apply_excess_loss_ogm_ge(
    diagnostics_or_output: Mapping[str, Any] | Stage1Output, y_target: torch.Tensor,
    param_groups: Mapping[str, Sequence[nn.Parameter]], *,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ogm_alpha: float = 0.5, k_min: float = 0.5, ge_std: float = 0.0, eps: float = 1e-4,
    valid_mask: torch.Tensor | None = None,
    target_valid_mask: torch.Tensor | None = None,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    generator: torch.Generator | None = None,
    scale_sigma: torch.Tensor | None = None,
) -> dict[str, float]:
    if not math.isfinite(float(ogm_alpha)) or float(ogm_alpha) < 0.0 or not math.isfinite(float(k_min)) or not (0.0 < float(k_min) <= 1.0) or not math.isfinite(float(ge_std)) or float(ge_std) < 0.0:
        raise ValueError("Invalid OGM-GE parameters")
    diag_map: Mapping[str, Any] = diagnostics_or_output.diagnostics if isinstance(diagnostics_or_output, Stage1Output) else diagnostics_or_output
    resolved_valid = (diagnostics_or_output.valid_mask if valid_mask is None else valid_mask) if isinstance(diagnostics_or_output, Stage1Output) else valid_mask

    bp = diag_map.get("branch_preds")
    if not isinstance(bp, Mapping) or float(ogm_alpha) == 0.0:
        return {"k_ts": 1.0, "k_text": 1.0, "rho_ts_excess": 1.0, "active": 0.0}

    q_ts, q_txt, q_null, win_news = bp["q_hat_ts_det"], bp["q_hat_txt_live"], bp["q_hat_null"], bp["win_has_news"]
    assert isinstance(q_ts, torch.Tensor) and isinstance(q_txt, torch.Tensor) and isinstance(q_null, torch.Tensor) and isinstance(win_news, torch.Tensor)
    lead_shape = y_target.shape[:-1]
    if win_news.shape != lead_shape or (resolved_valid is not None and resolved_valid.shape != lead_shape):
        raise ValueError("win_has_news or valid_mask shape mismatch against y_target")
    active_mask = win_news.to(device=y_target.device, dtype=torch.bool)
    if resolved_valid is not None:
        active_mask = active_mask & resolved_valid.to(device=y_target.device, dtype=torch.bool)
    if not bool(active_mask.any()):
        return {"k_ts": 1.0, "k_text": 1.0, "rho_ts_excess": 1.0, "active": 0.0}

    use_elem_mask = False
    active_h_mask: torch.Tensor | None = None
    if target_valid_mask is not None:
        if target_valid_mask.shape != y_target.shape:
            raise ValueError("target_valid_mask shape mismatch against y_target")
        active_h_mask = active_mask.unsqueeze(-1) & target_valid_mask.to(device=y_target.device, dtype=torch.bool)
        if not bool(active_h_mask.any()):
            return {"k_ts": 1.0, "k_text": 1.0, "rho_ts_excess": 1.0, "active": 0.0}
        use_elem_mask = not bool((active_h_mask == active_mask.unsqueeze(-1).expand_as(y_target)).all())

    resolved_sigma: torch.Tensor | None = scale_sigma
    if resolved_sigma is None and isinstance(diagnostics_or_output, Stage1Output):
        resolved_sigma = diagnostics_or_output.sigma_h.detach()
    with torch.no_grad():
        if use_elem_mask and active_h_mask is not None:
            y_sel = y_target[active_h_mask].float()
            q_ts_sel = q_ts.detach()[active_h_mask].float()
            q_txt_sel = q_txt.detach()[active_h_mask].float()
            q_null_sel = q_null.detach()[active_h_mask].float()
            if loss_fn is not None:
                eval_fn = loss_fn
                loss_ts = float(eval_fn(q_ts_sel, y_sel).item())
                loss_txt = float(eval_fn(q_txt_sel, y_sel).item())
                loss_null = float(eval_fn(q_null_sel, y_sel).item())
            else:
                crps_fn = ScaleNormalizedTrapezoidalCRPSLoss(
                    quantiles=quantiles, delta=1e-3, lambda_cross=0.0, tail_weight=0.0, sigma_floor=1e-4, use_huber=False,
                ).to(device=y_sel.device)
                sig_sel = (
                    resolved_sigma.detach().to(device=y_target.device, dtype=torch.float32)[active_h_mask].unsqueeze(1)
                    if resolved_sigma is not None and resolved_sigma.shape == y_target.shape
                    else None
                )
                loss_ts = float(crps_fn(q_ts_sel.unsqueeze(1), y_sel.unsqueeze(1), scale_sigma=sig_sel)[0].item())
                loss_txt = float(crps_fn(q_txt_sel.unsqueeze(1), y_sel.unsqueeze(1), scale_sigma=sig_sel)[0].item())
                loss_null = float(crps_fn(q_null_sel.unsqueeze(1), y_sel.unsqueeze(1), scale_sigma=sig_sel)[0].item())
        else:
            y_act = y_target[active_mask].float()
            if loss_fn is not None:
                eval_fn = loss_fn
                loss_ts = float(eval_fn(q_ts.detach()[active_mask].float(), y_act).item())
                loss_txt = float(eval_fn(q_txt.detach()[active_mask].float(), y_act).item())
                loss_null = float(eval_fn(q_null.detach()[active_mask].float(), y_act).item())
            else:
                crps_fn = ScaleNormalizedTrapezoidalCRPSLoss(
                    quantiles=quantiles, delta=1e-3, lambda_cross=0.0, tail_weight=0.0, sigma_floor=1e-4, use_huber=False,
                ).to(device=y_act.device)
                sig_act = (
                    resolved_sigma.detach().to(device=y_target.device, dtype=torch.float32)[active_mask]
                    if resolved_sigma is not None and resolved_sigma.shape == y_target.shape
                    else None
                )
                loss_ts = float(crps_fn(q_ts.detach()[active_mask].float(), y_act, scale_sigma=sig_act)[0].item())
                loss_txt = float(crps_fn(q_txt.detach()[active_mask].float(), y_act, scale_sigma=sig_act)[0].item())
                loss_null = float(crps_fn(q_null.detach()[active_mask].float(), y_act, scale_sigma=sig_act)[0].item())

    rho_ts = compute_ogm_excess_ratio(loss_txt, loss_ts, loss_null, eps=eps)
    k_ts, k_text = compute_ogm_modulation_factor(rho_ts, ogm_alpha, k_min=k_min), compute_ogm_modulation_factor(1.0 / max(rho_ts, 1e-12), ogm_alpha, k_min=k_min)
    for grp_key, factor in (("backbone", k_ts), ("text_fusion", k_text)):
        if factor < 1.0:
            for param in param_groups.get(grp_key, ()):
                if param.grad is not None:
                    param.grad.mul_(factor)
                    if float(ge_std) > 0.0:
                        param.grad.add_(torch.empty_like(param.grad).normal_(mean=0.0, std=float(ge_std), generator=generator))

    return {"k_ts": float(k_ts), "k_text": float(k_text), "rho_ts_excess": float(rho_ts), "loss_ts": float(loss_ts), "loss_txt": float(loss_txt), "loss_null": float(loss_null), "active": 1.0}


__all__ = [
    "IdentityFusion",
    "MSGCAFusion",
    "MSGCASurpriseFusion",
    "TimeMMDFusion",
    "apply_excess_loss_ogm_ge",
    "causal_cross_day_surprise",
    "compute_causal_news_scale_feats",
    "compute_ogm_excess_ratio",
    "compute_ogm_modulation_factor",
]
