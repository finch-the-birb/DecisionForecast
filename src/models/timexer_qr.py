"""Stage 1 TimeXer-QR: Direct/Recursive Quantile Forecaster for M0/M1/M2/M3 and N0-N3 modes.

Grounded in:
- [models/TSmodels/TimeXer.pdf | page 4-6 | Eq. (2)-(8) & Fig. 2]
- [models/TSmodels/TimeMixer.pdf | pp. 3, 5 | Eq. (6)]
- [models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | page 3, 5, 19, 21 | Eq. (2.1)-(2.2)]
- [models/nonstationarity/NonStationary_Transformers_Liu_2022.pdf | p. 4-5 | Sec. 3.2, Eqs. (5)-(6)]
- [models/nonstationarity/GAS_Norm_Urettini_2024.pdf | p. 4-5 | Eqs. (3)-(4)]
- [models/nonstationarity/Dish_TS_Fan_2023.pdf | p. 4 | Eqs. (5)-(6)]
- [models/probabilistic_finance/Yan_2018_Parsimonious_Quantile_Tail_Dynamics.pdf | p. 4-5 | Fig. 1, Eqs. (6)-(9)]
- [models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | pp. 2, 4, 6]
- [models/probabilistic_finance/Garcia_2026_Low_SNR_Transformers_Benchmarking.pdf | p. 4-5, 7 | Sec. 2.5, 4.2]
- [models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | p. 8, 10 | Eqs. (7)-(13)]
- [models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]
- [models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | p. 3-6 | Eqs. (3)-(7), Table 4]
- [models/architecture_audit/Das_2023_TiDE_Time_Series_Dense_Encoder.pdf | p. 4-5 | Eq. (3)]
- [models/architecture_audit/Li_2024_MASTER_Market_Guided_Stock_Transformer.pdf | p. 3-4]
- [models/algo_traiding/FinTSB_2025.pdf | p. 7]
- [models/TSmodels/SOTA/Moirai_2024.pdf | p. 4 | Sec. 3.1.2]
- [models/TSmodels/SOTA/iTransformer_2024.pdf | p. 3-6]
- [models/TSmodels/TFT_2021.pdf | pp. 7-8 | Eqs. (6)-(8)]
- [models/TSmodels/Bachlechner_2021_ReZero.pdf | p. 3 | Eq. (4)]
- [Articles/text/Драфт_отчета_v6.md | Section 3.1-3.3, 5.2]
- [Articles/text/Диплом_v2.md | Section 5.2.2 Table 5.2]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import scipy.stats  # type: ignore[import-untyped]
import torch
import torch.nn.functional as F
from torch import nn

from src.features.orthogonal_basis import EXO_VOL_MACRO_INDICES
from src.models.direct_quantile_heads import (
    DirectHTQFHead,
    DirectIQFHead,
    NeuralHorizonScaleHead,
)
from src.models.quantile_losses import STAGE1_QUANTILES


def pava_isotonic_projection(q: torch.Tensor) -> torch.Tensor:
    """Exact L2 Pool Adjacent Violators Algorithm (PAVA) projection along the last dimension.

    Projects ``q`` of shape ``[..., Q]`` onto the non-decreasing monotone cone
    ``{q_1 <= ... <= q_Q}`` via the exact min-max block-mean representation
    (Chernozhukov et al., 2010, p. 3, 19, 21), preserving dtype and device and
    producing flat averaged plateaus on violated segments.
    """
    if q.ndim < 1:
        raise ValueError(f"Expected q with ndim >= 1, got shape {tuple(q.shape)}")
    n_q = q.size(-1)
    if n_q <= 1:
        return q.clone()

    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_work = q.to(dtype=work_dtype)
    zeros = q_work.new_zeros((*q_work.shape[:-1], 1))
    prefix = torch.cat([zeros, torch.cumsum(q_work, dim=-1)], dim=-1)  # [..., Q + 1]

    idx = torch.arange(n_q, device=q.device)
    u_idx = idx.view(n_q, 1)
    v_idx = idx.view(1, n_q)
    upper_mask = v_idx >= u_idx  # [Q, Q]

    lengths = (v_idx - u_idx + 1).clamp_min(1).to(dtype=work_dtype)
    sums = prefix[..., 1:].unsqueeze(-2) - prefix[..., :-1].unsqueeze(-1)  # [..., Q, Q]
    means = (sums / lengths).masked_fill(~upper_mask, float("-inf"))

    # For each m: min_{v >= m} max_{u <= m} mean(q[u..v])
    cum_max_u = torch.cummax(means, dim=-2).values  # [..., Q, Q]
    projected = cum_max_u.masked_fill(~upper_mask, float("inf")).amin(dim=-1)  # [..., Q]
    return projected.to(dtype=q.dtype)


def _apply_softplus_monotonicity(raw: torch.Tensor) -> torch.Tensor:
    """Enforce monotonicity via cumulative softplus increments anchored at tau_1."""
    if raw.size(-1) <= 1:
        return raw
    q0 = raw[..., :1]
    deltas = F.softplus(raw[..., 1:])
    return torch.cat([q0, q0 + torch.cumsum(deltas, dim=-1)], dim=-1)


def _sinusoidal_pos_encoding(length: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(length, d_model, dtype=torch.float32)
    position = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(-1)])
    return pe.unsqueeze(0)  # [1, N_p, D]


class _HorizonScaleHead(nn.Module):
    """Regime-conditioned horizon log-scale multiplier around baseline GJR/sqrt(h) scale."""

    h_feats: torch.Tensor

    def __init__(
        self,
        horizon: int,
        scale_head_hidden: int = 16,
        max_log_scale: float = 1.0,
        vix_exo_idx: int = 16,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.max_log_scale = float(max_log_scale)
        self.vix_exo_idx = int(vix_exo_idx)

        h_lin = torch.arange(self.horizon, dtype=torch.float32) / float(max(self.horizon - 1, 1))
        h_log = torch.log(torch.arange(1, self.horizon + 1, dtype=torch.float32)) / math.log(
            max(self.horizon, 2)
        )
        self.register_buffer(
            "h_feats",
            torch.stack([h_lin, h_log], dim=-1).unsqueeze(0),
            persistent=False,
        )

        self.in_proj = nn.Linear(5, int(scale_head_hidden))
        self.act = nn.GELU()
        self.out_proj = nn.Linear(int(scale_head_hidden), 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, regime_stats: torch.Tensor, x_exo: torch.Tensor | None) -> torch.Tensor:
        """Compute bounded log-scale multiplier ``[B, H, 1]``, strictly 0.0 at init."""
        bsz = regime_stats.size(0)
        device = regime_stats.device
        dtype = regime_stats.dtype

        h_feats = self.h_feats.to(device=device, dtype=dtype).expand(bsz, -1, -1)
        log_vol_ratio = (
            regime_stats[:, 1].to(device=device, dtype=dtype).view(bsz, 1, 1).expand(-1, self.horizon, 1)
        )
        shock_curr = (
            regime_stats[:, 3].to(device=device, dtype=dtype).view(bsz, 1, 1).expand(-1, self.horizon, 1)
        )
        if x_exo is not None and 0 <= self.vix_exo_idx < x_exo.size(-1):
            vix_t = (
                x_exo[:, -1, self.vix_exo_idx]
                .to(device=device, dtype=dtype)
                .view(bsz, 1, 1)
                .expand(-1, self.horizon, 1)
            )
        else:
            vix_t = torch.zeros((bsz, self.horizon, 1), device=device, dtype=dtype)

        feats = torch.cat([h_feats, log_vol_ratio, shock_curr, vix_t], dim=-1).clamp(-10.0, 10.0)
        raw = self.out_proj(self.act(self.in_proj(feats)))
        return self.max_log_scale * torch.tanh(raw / self.max_log_scale)


class _DeStationaryRegimeProjector(nn.Module):
    """Project causal regime statistics into De-stationary attention (tau, delta) and FiLM (gamma, beta)."""

    def __init__(
        self,
        n_patches: int,
        d_model: int,
        destat_hidden: int = 32,
    ) -> None:
        super().__init__()
        self.n_patches = int(n_patches)
        self.d_model = int(d_model)
        hidden = int(destat_hidden)

        self.trunk = nn.Sequential(
            nn.Linear(3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.log_tau_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, self.n_patches + 1)
        self.film_head = nn.Linear(hidden, 2 * self.d_model)

        for head in (self.log_tau_head, self.delta_head, self.film_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        regime_stats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(tau [B, 1, 1], delta [B, 1, N_p+1], gamma_g [B, 1, D], beta_g [B, 1, D])``."""
        s_regime = regime_stats[:, :3].clamp(-12.0, 12.0)
        h = self.trunk(s_regime)

        raw_tau = self.log_tau_head(h)
        tau = torch.exp(1.5 * torch.tanh(raw_tau / 1.5)).unsqueeze(-1)  # [B, 1, 1]

        raw_delta = self.delta_head(h)
        delta = (2.0 * torch.tanh(raw_delta / 2.0)).unsqueeze(1)  # [B, 1, N_p + 1]

        raw_film = self.film_head(h)
        gamma_raw, beta_raw = (0.5 * torch.tanh(raw_film / 0.5)).chunk(2, dim=-1)
        gamma_g = gamma_raw.unsqueeze(1)  # [B, 1, D]
        beta_g = beta_raw.unsqueeze(1)  # [B, 1, D]
        return tau, delta, gamma_g, beta_g


class _TiDEMarketExogenousEncoder(nn.Module):
    """TiDE low-rank variate + temporal exogenous encoder with MASTER market-guided gate.

    Grounded in:
    - [models/architecture_audit/Das_2023_TiDE_Time_Series_Dense_Encoder.pdf | p. 4-5 | Eq. (3)]
    - [models/architecture_audit/Li_2024_MASTER_Market_Guided_Stock_Transformer.pdf | p. 3]
    - [models/TSmodels/SOTA/Moirai_2024.pdf | p. 4 | Sec. 3.1.2]
    """

    _recency_weights: torch.Tensor

    def __init__(
        self,
        *,
        seq_len: int,
        d_exo: int,
        d_model: int,
        tide_rank: int = 8,
        dropout: float = 0.1,
        use_market_gate: bool = True,
        macro_exo_dim: int = 7,
        market_gate_temp: float = 1.0,
        use_variate_emb: bool = True,
    ) -> None:
        super().__init__()
        if int(seq_len) < 1 or int(d_exo) < 1 or int(d_model) < 1 or int(tide_rank) < 1:
            raise ValueError(
                f"seq_len={seq_len}, d_exo={d_exo}, d_model={d_model}, and tide_rank={tide_rank} must be >= 1"
            )
        if int(macro_exo_dim) < 1:
            raise ValueError(f"macro_exo_dim must be >= 1, got {macro_exo_dim}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if not math.isfinite(float(market_gate_temp)) or float(market_gate_temp) <= 0.0:
            raise ValueError(f"market_gate_temp must be finite and > 0.0, got {market_gate_temp}")

        self.seq_len = int(seq_len)
        self.d_exo = int(d_exo)
        self.d_model = int(d_model)
        self.tide_rank = int(tide_rank)
        self.dropout_p = float(dropout)
        self.use_market_gate = bool(use_market_gate)
        self.macro_exo_dim = int(macro_exo_dim)
        self.market_gate_temp = float(market_gate_temp)
        self.use_variate_emb = bool(use_variate_emb)
        self.m_dim = min(self.macro_exo_dim, self.d_exo)
        n_pool_scales = 3

        if self.use_market_gate:
            self.market_gate_proj: nn.Linear | None = nn.Linear(3 * self.m_dim, self.d_exo)
            nn.init.zeros_(self.market_gate_proj.weight)
            nn.init.zeros_(self.market_gate_proj.bias)
        else:
            self.market_gate_proj = None

        self.var_bottleneck = nn.Sequential(
            nn.Linear(self.seq_len, self.tide_rank),
            nn.GELU(),
            nn.Linear(self.tide_rank, self.d_model),
        )
        lags = torch.arange(self.seq_len - 1, -1, -1, dtype=torch.float32)
        w_fast = torch.exp(-math.log(2.0) * lags / 5.0)
        w_fast = w_fast / w_fast.sum().clamp_min(1e-8)
        w_slow = torch.exp(-math.log(2.0) * lags / 20.0)
        w_slow = w_slow / w_slow.sum().clamp_min(1e-8)
        self.register_buffer(
            "_recency_weights",
            torch.stack([w_fast, w_slow], dim=-1),
            persistent=False,
        )
        self.var_recency_skip = nn.Linear(2, self.d_model)

        self.step_skip = nn.Linear(self.d_exo, self.d_model)
        self.step_mlp = nn.Sequential(
            nn.Linear(self.d_exo, self.tide_rank),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.tide_rank, self.d_model),
        )
        self.step_norm = nn.LayerNorm(self.d_model)

        if self.use_variate_emb:
            self.variate_id_emb: nn.Parameter | None = nn.Parameter(
                torch.randn(1, self.d_exo, self.d_model) * 0.02
            )
            self.pool_scale_emb: nn.Parameter | None = nn.Parameter(
                torch.randn(1, n_pool_scales, self.d_model) * 0.02
            )
        else:
            self.variate_id_emb = None
            self.pool_scale_emb = None

    def forward(self, x_exo: torch.Tensor) -> torch.Tensor:
        """Encode ``x_exo [B, L, d_exo]`` into ``[B, d_exo + 3, d_model]`` exogenous tokens."""
        assert x_exo.ndim == 3 and x_exo.shape[1:] == (self.seq_len, self.d_exo), (
            f"Expected x_exo [B, {self.seq_len}, {self.d_exo}], got {tuple(x_exo.shape)}"
        )
        bsz = x_exo.size(0)
        dtype = x_exo.dtype

        if self.market_gate_proj is not None:
            # [MASTER Li et al. 2024 | p. 3] Market status m_tau = [current, lookback mean, lookback std]
            x_macro = x_exo[:, :, -self.m_dim :]  # [B, L, m_dim]
            x_macro_f = (
                x_macro.float() if dtype in (torch.float16, torch.bfloat16) else x_macro
            )
            m_curr = x_macro[:, -1, :]  # [B, m_dim]
            m_mean = x_macro_f.mean(dim=1).to(dtype=dtype)  # [B, m_dim]
            m_std = torch.sqrt(x_macro_f.var(dim=1, unbiased=False) + 1e-8).to(dtype=dtype)  # [B, m_dim]
            m_tau = torch.cat([m_curr, m_mean, m_std], dim=-1)  # [B, 3 * m_dim]
            logits = self.market_gate_proj(m_tau)  # [B, d_exo]
            alpha = (
                float(self.d_exo)
                * F.softmax(logits.float() / self.market_gate_temp, dim=-1)
            ).to(dtype=dtype)  # [B, d_exo], 1.0 everywhere at step 0
            x_gated = x_exo * alpha.unsqueeze(1)  # [B, L, d_exo]
        else:
            x_gated = x_exo

        x_var = x_gated.transpose(1, 2)  # [B, d_exo, L]
        recency_w = self._recency_weights.to(device=x_var.device, dtype=dtype)  # [L, 2]
        v_variate = self.var_bottleneck(x_var) + self.var_recency_skip(
            torch.matmul(x_var, recency_w)
        )  # [B, d_exo, D]
        if self.variate_id_emb is not None:
            v_variate = v_variate + self.variate_id_emb.to(
                device=v_variate.device, dtype=dtype
            )  # [B, d_exo, D]

        # [TiDE Das et al. 2023 | p. 4-5 | Eq. (3)] Per-step residual feature projection + causal pool
        step_h = self.step_norm(self.step_skip(x_gated) + self.step_mlp(x_gated))  # [B, L, D]
        k5 = min(5, self.seq_len)
        k20 = min(20, self.seq_len)
        v_temporal = torch.cat(
            [
                step_h[:, -1:, :],
                step_h[:, -k5:, :].mean(dim=1, keepdim=True),
                step_h[:, -k20:, :].mean(dim=1, keepdim=True),
            ],
            dim=1,
        )  # [B, 3, D]
        if self.pool_scale_emb is not None:
            v_temporal = v_temporal + self.pool_scale_emb.to(
                device=v_temporal.device, dtype=dtype
            )  # [B, 3, D]
        out = torch.cat([v_variate, v_temporal], dim=1)  # [B, d_exo + 3, D]
        assert out.shape == (bsz, self.d_exo + 3, self.d_model)
        return out


class _TimeXerEncoderBlock(nn.Module):
    """Self-attention on [E_patch; g], numeric variate-to-global, and gated text cross-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        use_cross_attn: bool,
        use_text_cross_attn: bool = False,
        text_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = (
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            if use_cross_attn
            else None
        )
        self.norm2 = nn.LayerNorm(d_model) if use_cross_attn else None
        self.norm_text = nn.LayerNorm(d_model) if use_text_cross_attn else None
        self.text_cross_attn = (
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            if use_text_cross_attn
            else None
        )
        self.text_gate = (
            nn.Parameter(torch.full((1,), float(text_gate_init)))
            if use_text_cross_attn
            else None
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _destationary_self_attn(
        self,
        tokens: torch.Tensor,
        destat_tau: torch.Tensor | None,
        destat_delta: torch.Tensor | None,
    ) -> torch.Tensor:
        """Liu et al. (2022) Eq. (6) De-stationary Attention on ``[E_patch; g]`` tokens."""
        if destat_tau is None and destat_delta is None:
            return self.self_attn(tokens, tokens, tokens, need_weights=False)[0]

        bsz, seq_tokens, d_model = tokens.shape
        n_heads = self.self_attn.num_heads
        d_k = d_model // n_heads

        qkv = F.linear(tokens, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_tokens, n_heads, d_k).transpose(1, 2)
        k = k.view(bsz, seq_tokens, n_heads, d_k).transpose(1, 2)
        v = v.view(bsz, seq_tokens, n_heads, d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1))
        if destat_tau is not None:
            scores = destat_tau.to(device=q.device, dtype=q.dtype).unsqueeze(1) * scores
        logits = scores / math.sqrt(d_k)
        if destat_delta is not None:
            logits = logits + destat_delta.to(device=q.device, dtype=q.dtype).unsqueeze(1)

        attn = F.softmax(logits, dim=-1)
        if self.training and self.self_attn.dropout > 0.0:
            attn = F.dropout(attn, p=self.self_attn.dropout, training=True)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_tokens, d_model)
        return F.linear(out, self.self_attn.out_proj.weight, self.self_attn.out_proj.bias)

    def forward(
        self,
        patches: torch.Tensor,
        g: torch.Tensor,
        v_exo: torch.Tensor | None,
        v_txt: torch.Tensor | None = None,
        text_has_news: torch.Tensor | None = None,
        destat_tau: torch.Tensor | None = None,
        destat_delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [TimeXer.pdf | p. 5 | Eq. (5)] Pre-LN self-attention over [P; G]
        tokens = torch.cat([patches, g], dim=1)  # [B, N_p + 1, D]
        tokens_norm = self.norm1(tokens)
        sa_out = self._destationary_self_attn(
            tokens_norm, destat_tau=destat_tau, destat_delta=destat_delta
        )
        tokens = tokens + self.dropout(sa_out)
        patches, g = tokens[:, :-1, :], tokens[:, -1:, :]

        # [TimeXer.pdf | p. 5 | Eq. (6)] Pre-LN numeric variate-to-global cross-attention updates ONLY g
        if self.cross_attn is not None and self.norm2 is not None and v_exo is not None:
            ca_out, _ = self.cross_attn(self.norm2(g), v_exo, v_exo, need_weights=False)
            g = g + self.dropout(ca_out)

        # Gated pre-norm text cross-attention with empty-news window zero-masking
        if (
            self.text_cross_attn is not None
            and self.norm_text is not None
            and self.text_gate is not None
            and v_txt is not None
        ):
            g_norm = self.norm_text(g)
            txt_out, _ = self.text_cross_attn(g_norm, v_txt, v_txt, need_weights=False)
            gate = torch.tanh(self.text_gate).to(device=g.device, dtype=g.dtype)
            if text_has_news is None:
                news_mask = g.new_ones((g.size(0), 1, 1))
            else:
                news_mask = text_has_news.to(device=g.device, dtype=g.dtype).view(g.size(0), 1, 1)
            g = g + gate * self.dropout(txt_out) * news_mask

        # [TimeXer.pdf | p. 6 | Eq. (7)] Pre-LN feed-forward block on patches and g
        y = torch.cat([patches, g], dim=1)  # [B, N_p + 1, D]
        y = y + self.ffn(self.norm3(y))
        return y[:, :-1, :], y[:, -1:, :]


def _normalize_anchor(
    tensor: torch.Tensor,
    bsz: int,
    horizon: int,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize an anchor tensor to ``[B, 1]`` or ``[B, H]``."""
    t = tensor.to(device=device, dtype=dtype)
    if t.shape == (bsz,):
        return t.view(bsz, 1)
    if t.shape == (bsz, 1) or t.shape == (bsz, horizon):
        return t
    if t.shape == (bsz, 1, 1) or t.shape == (bsz, horizon, 1):
        return t.squeeze(-1)
    raise ValueError(
        f"Expected {name} shape ({bsz},), ({bsz}, 1), ({bsz}, {horizon}), "
        f"or ({bsz}, {horizon}, 1), got {tuple(tensor.shape)}"
    )


def _flatten_panel_anchor(
    tensor: torch.Tensor | None,
    b_dates: int,
    n_assets: int,
    horizon: int,
    name: str,
) -> torch.Tensor | None:
    """Flatten a ``[B_dates, N, ...]`` panel anchor tensor to ``[B_dates * N, ...]``."""
    if tensor is None:
        return None
    flat_b = b_dates * n_assets
    if tensor.shape == (b_dates, n_assets):
        return tensor.reshape(flat_b)
    if tensor.shape == (b_dates, n_assets, 1):
        return tensor.reshape(flat_b, 1)
    if tensor.shape == (b_dates, n_assets, horizon):
        return tensor.reshape(flat_b, horizon)
    if tensor.shape == (b_dates, n_assets, horizon, 1):
        return tensor.reshape(flat_b, horizon, 1)
    raise ValueError(
        f"Expected {name} shape ({b_dates}, {n_assets}), ({b_dates}, {n_assets}, 1), "
        f"or ({b_dates}, {n_assets}, {horizon}), got {tuple(tensor.shape)}"
    )


def _flatten_panel_z_q(
    tensor: torch.Tensor | None,
    b_dates: int,
    n_assets: int,
    horizon: int,
    n_quantiles: int,
    name: str,
) -> torch.Tensor | None:
    """Flatten or broadcast a panel ``anchor_z_q`` tensor to ``[B_dates * N, ..., Q]``."""
    if tensor is None:
        return None
    flat_b = b_dates * n_assets
    if tensor.shape == (n_quantiles,):
        return tensor.view(1, n_quantiles)
    if tensor.shape == (1, n_quantiles):
        return tensor
    if tensor.shape == (n_assets, n_quantiles):
        return tensor.unsqueeze(0).expand(b_dates, n_assets, n_quantiles).reshape(flat_b, n_quantiles)
    if tensor.shape == (b_dates, n_assets, n_quantiles):
        return tensor.reshape(flat_b, n_quantiles)
    if tensor.shape == (b_dates, n_assets, 1, n_quantiles):
        return tensor.reshape(flat_b, 1, n_quantiles)
    if tensor.shape == (b_dates, n_assets, horizon, n_quantiles):
        return tensor.reshape(flat_b, horizon, n_quantiles)
    raise ValueError(
        f"Expected {name} shape ({n_quantiles},), ({n_assets}, {n_quantiles}), "
        f"({b_dates}, {n_assets}, {n_quantiles}), or "
        f"({b_dates}, {n_assets}, {horizon}, {n_quantiles}), got {tuple(tensor.shape)}"
    )


def _normalize_z_q(
    tensor: torch.Tensor,
    bsz: int,
    horizon: int,
    n_quantiles: int,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize ``anchor_z_q`` to broadcastable ``[1|B, 1|H, Q]``."""
    t = tensor.to(device=device, dtype=dtype)
    if t.shape == (n_quantiles,) or t.shape == (1, n_quantiles):
        return t.view(1, 1, n_quantiles)
    if t.shape == (bsz, n_quantiles):
        return t.view(bsz, 1, n_quantiles)
    if t.shape == (1, 1, n_quantiles) or t.shape == (bsz, 1, n_quantiles):
        return t
    if t.shape == (1, horizon, n_quantiles) or t.shape == (bsz, horizon, n_quantiles):
        return t
    raise ValueError(
        f"Expected {name} shape ({n_quantiles},), (1, {n_quantiles}), ({bsz}, {n_quantiles}), "
        f"({bsz}, 1, {n_quantiles}), or ({bsz}, {horizon}, {n_quantiles}), got {tuple(tensor.shape)}"
    )


class _IQFExpert(nn.Module):
    """Single stationary residual expert MLP with zero-initialized output layer."""

    def __init__(self, d_model: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, h_norm: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.act(self.fc1(h_norm)))


class IQFResidualMoEHead(nn.Module):
    """Median-anchored IQF non-crossing quantile head with RG-ResMoE soft regime routing.

    Grounded in:
    - [models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]
    - [models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | p. 3, 5 | Eqs. (4)-(7), Table 4]
    """

    _default_z_q: torch.Tensor

    def __init__(
        self,
        d_model: int,
        horizon: int,
        quantiles: Sequence[float],
        n_experts: int = 4,
        hidden_dim: int = 32,
        router_hidden: int = 32,
        d_har: int = 16,
        d_regime: int = 4,
        use_har_features: bool = True,
        max_delta_med: float = 0.5,
        max_log_inc: float = 0.6,
        alpha_res: float = 0.01,
        lambda_lb: float = 0.05,
    ) -> None:
        super().__init__()
        taus = [float(q) for q in quantiles]
        if not taus or any(not (0.0 < q < 1.0) for q in taus):
            raise ValueError(f"quantiles must be non-empty in (0, 1), got {quantiles!r}")
        if any(taus[i] >= taus[i + 1] for i in range(len(taus) - 1)):
            raise ValueError(f"quantiles must be strictly increasing, got {quantiles!r}")
        if (
            int(d_model) < 1
            or int(horizon) < 1
            or int(n_experts) < 1
            or int(hidden_dim) < 1
            or int(router_hidden) < 1
            or int(d_regime) < 1
        ):
            raise ValueError(
                "d_model, horizon, n_experts, hidden_dim, router_hidden, and d_regime must be >= 1"
            )
        if int(d_har) < 0 or (bool(use_har_features) and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={use_har_features}")
        for name, val in (
            ("max_delta_med", max_delta_med),
            ("max_log_inc", max_log_inc),
            ("alpha_res", alpha_res),
            ("lambda_lb", lambda_lb),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")

        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.quantiles = tuple(taus)
        self.n_quantiles = len(self.quantiles)
        self.n_experts = int(n_experts)
        self.hidden_dim = int(hidden_dim)
        self.router_hidden = int(router_hidden)
        self.d_har = int(d_har)
        self.d_regime = int(d_regime)
        self.use_har_features = bool(use_har_features)
        self.max_delta_med = float(max_delta_med)
        self.max_log_inc = float(max_log_inc)
        self.alpha_res = float(alpha_res)
        self.lambda_lb = float(lambda_lb)
        self.median_idx = min(
            range(self.n_quantiles), key=lambda idx: abs(self.quantiles[idx] - 0.5)
        )

        z_vals = scipy.stats.norm.ppf(taus)
        self.register_buffer(
            "_default_z_q",
            torch.tensor(z_vals.tolist(), dtype=torch.float32).view(1, -1),
            persistent=False,
        )

        # [Ye 2026 | p. 3, 5 | Table 4] K residual experts receive ONLY stationary h_enc
        self.expert_norm = nn.LayerNorm(self.d_model)
        out_dim = self.horizon * self.n_quantiles
        self.experts = nn.ModuleList(
            [_IQFExpert(self.d_model, self.hidden_dim, out_dim) for _ in range(self.n_experts)]
        )

        # Soft regime router with modality-isolated LayerNorms + projections
        self.router_norm_h = nn.LayerNorm(self.d_model)
        self.router_proj_h = nn.Linear(self.d_model, self.router_hidden)
        self.router_norm_reg = nn.LayerNorm(self.d_regime)
        self.router_proj_reg = nn.Linear(self.d_regime, self.router_hidden, bias=False)
        if self.use_har_features:
            self.router_norm_har: nn.LayerNorm | None = nn.LayerNorm(self.d_har)
            self.router_proj_har: nn.Linear | None = nn.Linear(
                self.d_har, self.router_hidden, bias=False
            )
        else:
            self.router_norm_har = None
            self.router_proj_har = None
        self.router_out = nn.Linear(self.router_hidden, self.n_experts)

        self._last_r_eff: torch.Tensor | None = None
        self._last_pi: torch.Tensor | None = None
        self._last_panel_shape: tuple[int, int] | None = None

    def clear_aux_cache(self) -> None:
        """Clear cached routing weights and residuals from the last forward pass."""
        self._last_r_eff = None
        self._last_pi = None
        self._last_panel_shape = None

    def forward(
        self,
        h_enc: torch.Tensor,
        *,
        anchor_mu: torch.Tensor,
        anchor_sigma: torch.Tensor,
        regime_stats: torch.Tensor,
        har_features: torch.Tensor | None = None,
        anchor_z_q: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Predict strictly non-crossing IQF quantiles ``[B, H, Q]`` around Skew-t anchor."""
        if h_enc.ndim != 2 or h_enc.size(1) != self.d_model:
            raise ValueError(
                f"Expected h_enc shape [B, {self.d_model}], got {tuple(h_enc.shape)}"
            )
        bsz = h_enc.size(0)
        device = h_enc.device
        feat_dtype = h_enc.dtype
        work_dtype = torch.float64 if feat_dtype == torch.float64 else torch.float32

        if regime_stats.shape != (bsz, self.d_regime):
            raise ValueError(
                f"Expected regime_stats shape {(bsz, self.d_regime)}, "
                f"got {tuple(regime_stats.shape)}"
            )
        reg = regime_stats.to(device=device, dtype=feat_dtype)

        # 1. Stationary residual experts: ONLY h_enc enters expert_norm / experts
        h_norm = self.expert_norm(h_enc)  # [B, D]
        expert_raw = torch.stack([exp(h_norm) for exp in self.experts], dim=1).view(
            bsz, self.n_experts, self.horizon, self.n_quantiles
        )  # [B, K, H, Q]

        # 2. Modality-isolated soft regime router
        router_sum = self.router_proj_h(self.router_norm_h(h_enc)) + self.router_proj_reg(
            self.router_norm_reg(reg)
        )
        if self.use_har_features:
            assert self.router_norm_har is not None and self.router_proj_har is not None
            if har_features is None:
                har = torch.zeros((bsz, self.d_har), device=device, dtype=feat_dtype)
            else:
                if har_features.shape != (bsz, self.d_har):
                    raise ValueError(
                        f"Expected har_features shape {(bsz, self.d_har)}, "
                        f"got {tuple(har_features.shape)}"
                    )
                har = har_features.to(device=device, dtype=feat_dtype)
            router_sum = router_sum + self.router_proj_har(self.router_norm_har(har))

        router_hid = F.gelu(router_sum)  # [B, router_hidden]
        pi = F.softmax(self.router_out(router_hid).to(dtype=work_dtype), dim=-1)  # [B, K]
        r_eff = torch.einsum(
            "bk,bkhq->bhq",
            pi,
            expert_raw.to(dtype=work_dtype),
        )  # [B, H, Q]

        if torch.is_grad_enabled():
            self._last_r_eff = r_eff
            self._last_pi = pi
        else:
            self._last_r_eff = r_eff.detach()
            self._last_pi = pi.detach()
        self._last_panel_shape = panel_shape

        # 3. Exact Skew-t anchor + Median-Anchored IQF reconstruction
        a_mu = _normalize_anchor(
            anchor_mu, bsz, self.horizon, "anchor_mu", device=device, dtype=work_dtype
        )
        if a_mu.size(1) == 1 and self.horizon > 1:
            a_mu = a_mu.expand(bsz, self.horizon)
        a_sig = _normalize_anchor(
            anchor_sigma, bsz, self.horizon, "anchor_sigma", device=device, dtype=work_dtype
        )
        if a_sig.size(1) == 1 and self.horizon > 1:
            a_sig = a_sig.expand(bsz, self.horizon)

        if anchor_z_q is None:
            a_zq = self._default_z_q.to(device=device, dtype=work_dtype).unsqueeze(1)  # [1, 1, Q]
        else:
            a_zq = _normalize_z_q(
                anchor_z_q,
                bsz,
                self.horizon,
                self.n_quantiles,
                "anchor_z_q",
                device=device,
                dtype=work_dtype,
            )

        sig_safe = a_sig.clamp_min(1e-6).unsqueeze(-1)  # [B, H, 1]
        q_anchor = a_mu.unsqueeze(-1) + sig_safe * a_zq  # [B, H, Q]
        if self.n_quantiles > 1 and bool((q_anchor[..., 1:] < q_anchor[..., :-1]).any()):
            q_anchor = torch.sort(q_anchor, dim=-1).values

        m_idx = self.median_idx
        q_med = (
            q_anchor[..., m_idx : m_idx + 1]
            + self.max_delta_med * torch.tanh(r_eff[..., :1]) * sig_safe
        )  # [B, H, 1]

        if self.n_quantiles == 1:
            q_work = q_med
        else:
            dq_anc = (q_anchor[..., 1:] - q_anchor[..., :-1]).clamp_min(1e-7)  # [B, H, Q - 1]
            dq = dq_anc * torch.exp(self.max_log_inc * torch.tanh(r_eff[..., 1:]))  # [B, H, Q - 1]
            parts: list[torch.Tensor] = []
            if m_idx > 0:
                left_cum = torch.flip(
                    torch.cumsum(torch.flip(dq[..., :m_idx], dims=[-1]), dim=-1),
                    dims=[-1],
                )
                parts.append(q_med - left_cum)
            parts.append(q_med)
            if m_idx < self.n_quantiles - 1:
                right_cum = torch.cumsum(dq[..., m_idx:], dim=-1)
                parts.append(q_med + right_cum)
            q_work = torch.cat(parts, dim=-1)  # [B, H, Q]

        assert q_work.shape == (bsz, self.horizon, self.n_quantiles)
        return q_work.to(dtype=feat_dtype)


class _LowRankExpert(nn.Module):
    """Stationary low-rank residual expert MLP with zero-bias small-init output layer."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        out_dim: int,
        init_std: float = 1e-3,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(hidden_dim, out_dim, bias=False)
        if init_std == 0.0:
            nn.init.zeros_(self.fc_out.weight)
        else:
            nn.init.orthogonal_(self.fc_out.weight, gain=float(init_std))

    def forward(self, h_norm: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.act(self.fc1(h_norm)))


class LowRankResidualMoEHead(nn.Module):
    """Low-rank horizon x decoupled body/tail IQF head with regime-safe soft routing.

    Grounded in:
    - [models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | p. 8, 10 | Eqs. (7)-(13)]
    - [models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]
    - [models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | p. 3-6 | Eqs. (3)-(7)]
    """

    _default_z_q: torch.Tensor
    _horizon_basis: torch.Tensor
    _left_inc_mask: torch.Tensor
    _right_inc_mask: torch.Tensor

    def __init__(
        self,
        d_model: int,
        horizon: int,
        quantiles: Sequence[float],
        n_experts: int = 4,
        hidden_dim: int = 32,
        router_hidden: int = 32,
        d_har: int = 16,
        d_regime: int = 4,
        use_har_features: bool = True,
        lowrank_modes: int = 3,
        init_std: float = 1e-3,
        max_delta_med: float = 0.5,
        max_log_inc: float = 0.6,
        alpha_res: float = 0.25,
        beta_smooth: float = 0.05,
        lambda_lb: float = 0.05,
        tail_tau_low: float = 0.05,
        tail_tau_high: float = 0.95,
    ) -> None:
        super().__init__()
        taus = [float(q) for q in quantiles]
        if not taus or any(not (0.0 < q < 1.0) for q in taus):
            raise ValueError(f"quantiles must be non-empty in (0, 1), got {quantiles!r}")
        if any(taus[i] >= taus[i + 1] for i in range(len(taus) - 1)):
            raise ValueError(f"quantiles must be strictly increasing, got {quantiles!r}")
        if (
            int(d_model) < 1
            or int(horizon) < 1
            or int(n_experts) < 1
            or int(hidden_dim) < 1
            or int(router_hidden) < 1
            or int(d_regime) < 1
            or int(lowrank_modes) < 1
        ):
            raise ValueError(
                "d_model, horizon, n_experts, hidden_dim, router_hidden, d_regime, and lowrank_modes must be >= 1"
            )
        if int(d_har) < 0 or (bool(use_har_features) and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={use_har_features}")
        for name, val in (
            ("init_std", init_std),
            ("max_delta_med", max_delta_med),
            ("max_log_inc", max_log_inc),
            ("alpha_res", alpha_res),
            ("beta_smooth", beta_smooth),
            ("lambda_lb", lambda_lb),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
        if not (0.0 < float(tail_tau_low) < float(tail_tau_high) < 1.0):
            raise ValueError(
                f"Expected 0 < tail_tau_low < tail_tau_high < 1, got {(tail_tau_low, tail_tau_high)}"
            )

        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.quantiles = tuple(taus)
        self.n_quantiles = len(self.quantiles)
        self.n_experts = int(n_experts)
        self.hidden_dim = int(hidden_dim)
        self.router_hidden = int(router_hidden)
        self.d_har = int(d_har)
        self.d_regime = int(d_regime)
        self.use_har_features = bool(use_har_features)
        self.lowrank_modes = int(lowrank_modes)
        self.n_basis = min(self.lowrank_modes, self.horizon)
        self.init_std = float(init_std)
        self.max_delta_med = float(max_delta_med)
        self.max_log_inc = float(max_log_inc)
        self.alpha_res = float(alpha_res)
        self.beta_smooth = float(beta_smooth)
        self.lambda_lb = float(lambda_lb)
        self.tail_tau_low = float(tail_tau_low)
        self.tail_tau_high = float(tail_tau_high)
        self.median_idx = min(
            range(self.n_quantiles), key=lambda idx: abs(self.quantiles[idx] - 0.5)
        )

        z_vals = scipy.stats.norm.ppf(taus)
        self.register_buffer(
            "_default_z_q",
            torch.tensor(z_vals.tolist(), dtype=torch.float32).view(1, -1),
            persistent=False,
        )

        # Deterministic smooth horizon basis [H, n_basis]: constant, slope, fast short-horizon decay, cosines
        h_idx = torch.arange(self.horizon, dtype=torch.float32)
        denom_h = float(max(self.horizon - 1, 1))
        basis_cols: list[torch.Tensor] = [torch.ones(self.horizon, dtype=torch.float32)]
        if self.n_basis >= 2:
            basis_cols.append(h_idx / denom_h - 0.5)
        if self.n_basis >= 3:
            basis_cols.append(torch.exp(-h_idx / 2.5))
        for col_idx in range(3, self.n_basis):
            basis_cols.append(torch.cos(float(col_idx - 1) * math.pi * h_idx / denom_h))
        horizon_basis = torch.stack(basis_cols[: self.n_basis], dim=-1)  # [H, n_basis]
        assert horizon_basis.shape == (self.horizon, self.n_basis)
        self.register_buffer("_horizon_basis", horizon_basis, persistent=False)

        # Decoupled Winkler [0.05, 0.95] body vs left/right tail increment masks [1, 1, Q - 1]
        tau_t = torch.tensor(taus, dtype=torch.float32)
        if self.n_quantiles > 1:
            left_mask = (tau_t[1:] <= (self.tail_tau_low + 1e-9)).to(dtype=torch.float32).view(1, 1, -1)
            right_mask = (tau_t[:-1] >= (self.tail_tau_high - 1e-9)).to(dtype=torch.float32).view(1, 1, -1)
        else:
            left_mask = torch.zeros((1, 1, 0), dtype=torch.float32)
            right_mask = torch.zeros((1, 1, 0), dtype=torch.float32)
        self.register_buffer("_left_inc_mask", left_mask, persistent=False)
        self.register_buffer("_right_inc_mask", right_mask, persistent=False)

        # [Ye 2026 | p. 3-5 | Eqs. (4)-(6)] Stationary experts output [n_basis, 4] without output bias
        self.expert_norm = nn.LayerNorm(self.d_model)
        out_dim = self.n_basis * 4
        self.experts = nn.ModuleList(
            [
                _LowRankExpert(
                    self.d_model,
                    self.hidden_dim,
                    out_dim,
                    init_std=self.init_std,
                )
                for _ in range(self.n_experts)
            ]
        )

        # Regime-safe soft router: elementwise scales on centered regime & HAR (no cross-feature LayerNorm!)
        self.router_norm_h = nn.LayerNorm(self.d_model)
        self.router_proj_h = nn.Linear(self.d_model, self.router_hidden)
        self.router_scale_reg = nn.Parameter(torch.ones(self.d_regime))
        self.router_proj_reg = nn.Linear(self.d_regime, self.router_hidden, bias=False)
        if self.use_har_features:
            self.router_scale_har: nn.Parameter | None = nn.Parameter(torch.ones(self.d_har))
            self.router_proj_har: nn.Linear | None = nn.Linear(
                self.d_har, self.router_hidden, bias=False
            )
        else:
            self.router_scale_har = None
            self.router_proj_har = None
        self.router_out = nn.Linear(self.router_hidden, self.n_experts)

        self._last_r_eff: torch.Tensor | None = None
        self._last_pi: torch.Tensor | None = None
        self._last_panel_shape: tuple[int, int] | None = None

    def clear_aux_cache(self) -> None:
        """Clear cached routing weights and low-rank residuals from the last forward pass."""
        self._last_r_eff = None
        self._last_pi = None
        self._last_panel_shape = None

    def forward(
        self,
        h_enc: torch.Tensor,
        *,
        anchor_mu: torch.Tensor,
        anchor_sigma: torch.Tensor,
        regime_stats: torch.Tensor,
        har_features: torch.Tensor | None = None,
        anchor_z_q: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Predict strictly non-crossing quantiles ``[B, H, Q]`` via low-rank body/tail modes."""
        if h_enc.ndim != 2 or h_enc.size(1) != self.d_model:
            raise ValueError(
                f"Expected h_enc shape [B, {self.d_model}], got {tuple(h_enc.shape)}"
            )
        bsz = h_enc.size(0)
        device = h_enc.device
        feat_dtype = h_enc.dtype
        work_dtype = torch.float64 if feat_dtype == torch.float64 else torch.float32

        if regime_stats.shape != (bsz, self.d_regime):
            raise ValueError(
                f"Expected regime_stats shape {(bsz, self.d_regime)}, "
                f"got {tuple(regime_stats.shape)}"
            )
        reg = regime_stats.to(device=device, dtype=feat_dtype)

        # 1. Stationary low-rank experts: ONLY h_enc enters expert_norm / experts -> [B, K, H, 4]
        h_norm = self.expert_norm(h_enc)  # [B, D]
        expert_coeffs = torch.stack([exp(h_norm) for exp in self.experts], dim=1).view(
            bsz, self.n_experts, self.n_basis, 4
        )  # [B, K, n_basis, 4]
        basis = self._horizon_basis.to(device=device, dtype=work_dtype)  # [H, n_basis]
        expert_modes = torch.einsum(
            "hr,bkrc->bkhc", basis, expert_coeffs.to(dtype=work_dtype)
        )  # [B, K, H, 4]

        # 2. Regime-safe soft router without cross-feature LayerNorm distortion
        reg_centered = reg.clone()
        reg_centered[:, 0] = reg_centered[:, 0] + 4.0
        reg_scaled = reg_centered.clamp(-25.0, 25.0) * self.router_scale_reg.to(
            device=device, dtype=feat_dtype
        )
        router_sum = self.router_proj_h(self.router_norm_h(h_enc)) + self.router_proj_reg(
            reg_scaled
        )
        if self.use_har_features:
            assert self.router_scale_har is not None and self.router_proj_har is not None
            if har_features is None:
                har = torch.zeros((bsz, self.d_har), device=device, dtype=feat_dtype)
            else:
                if har_features.shape != (bsz, self.d_har):
                    raise ValueError(
                        f"Expected har_features shape {(bsz, self.d_har)}, "
                        f"got {tuple(har_features.shape)}"
                    )
                har = har_features.to(device=device, dtype=feat_dtype)
            har_scaled = har.clamp(-25.0, 25.0) * self.router_scale_har.to(
                device=device, dtype=feat_dtype
            )
            router_sum = router_sum + self.router_proj_har(har_scaled)

        router_hid = F.gelu(router_sum)  # [B, router_hidden]
        pi = F.softmax(self.router_out(router_hid).to(dtype=work_dtype), dim=-1)  # [B, K]
        r_modes = torch.einsum("bk,bkhc->bhc", pi, expert_modes)  # [B, H, 4]
        assert r_modes.shape == (bsz, self.horizon, 4)

        if torch.is_grad_enabled():
            self._last_r_eff = r_modes
            self._last_pi = pi
        else:
            self._last_r_eff = r_modes.detach()
            self._last_pi = pi.detach()
        self._last_panel_shape = panel_shape

        # 3. Decoupled body vs tail non-crossing IQF reconstruction around Skew-t anchor
        a_mu = _normalize_anchor(
            anchor_mu, bsz, self.horizon, "anchor_mu", device=device, dtype=work_dtype
        )
        if a_mu.size(1) == 1 and self.horizon > 1:
            a_mu = a_mu.expand(bsz, self.horizon)
        a_sig = _normalize_anchor(
            anchor_sigma, bsz, self.horizon, "anchor_sigma", device=device, dtype=work_dtype
        )
        if a_sig.size(1) == 1 and self.horizon > 1:
            a_sig = a_sig.expand(bsz, self.horizon)

        if anchor_z_q is None:
            a_zq = self._default_z_q.to(device=device, dtype=work_dtype).unsqueeze(1)  # [1, 1, Q]
        else:
            a_zq = _normalize_z_q(
                anchor_z_q,
                bsz,
                self.horizon,
                self.n_quantiles,
                "anchor_z_q",
                device=device,
                dtype=work_dtype,
            )

        sig_safe = a_sig.clamp_min(1e-6).unsqueeze(-1)  # [B, H, 1]
        q_anchor = a_mu.unsqueeze(-1) + sig_safe * a_zq  # [B, H, Q]
        if self.n_quantiles > 1 and bool((q_anchor[..., 1:] < q_anchor[..., :-1]).any()):
            q_anchor = torch.sort(q_anchor, dim=-1).values

        m_idx = self.median_idx
        d_med = r_modes[..., 0:1]  # [B, H, 1]
        d_body = r_modes[..., 1:2]  # [B, H, 1]
        d_left = r_modes[..., 2:3]  # [B, H, 1]
        d_right = r_modes[..., 3:4]  # [B, H, 1]

        q_med = (
            q_anchor[..., m_idx : m_idx + 1]
            + self.max_delta_med * torch.tanh(d_med) * sig_safe
        )  # [B, H, 1]

        if self.n_quantiles == 1:
            q_work = q_med
        else:
            dq_anc = (q_anchor[..., 1:] - q_anchor[..., :-1]).clamp_min(1e-7)  # [B, H, Q - 1]
            left_m = self._left_inc_mask.to(device=device, dtype=work_dtype)
            right_m = self._right_inc_mask.to(device=device, dtype=work_dtype)
            log_inc_raw = d_body + d_left * left_m + d_right * right_m  # [B, H, Q - 1]
            dq = dq_anc * torch.exp(
                self.max_log_inc * torch.tanh(log_inc_raw)
            )  # [B, H, Q - 1]
            parts: list[torch.Tensor] = []
            if m_idx > 0:
                left_cum = torch.flip(
                    torch.cumsum(torch.flip(dq[..., :m_idx], dims=[-1]), dim=-1),
                    dims=[-1],
                )
                parts.append(q_med - left_cum)
            parts.append(q_med)
            if m_idx < self.n_quantiles - 1:
                right_cum = torch.cumsum(dq[..., m_idx:], dim=-1)
                parts.append(q_med + right_cum)
            q_work = torch.cat(parts, dim=-1)  # [B, H, Q]

        assert q_work.shape == (bsz, self.horizon, self.n_quantiles)
        return q_work.to(dtype=feat_dtype)


class _MultiScaleRegimeRouter(nn.Module):
    """Regime-conditioned scale router over ``M`` nested lookback summaries ``h_scales [B, M, D]``.

    Grounded in:
    - [models/TSmodels/TimeMixer.pdf | pp. 3, 5 | Eq. (6)]
    - [models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | pp. 3-4 | Eqs. (3)-(6)]
    """

    def __init__(
        self,
        *,
        n_scales: int,
        d_model: int,
        router_hidden: int = 32,
        d_regime: int = 4,
        d_har: int = 16,
        use_har_features: bool = False,
    ) -> None:
        super().__init__()
        if int(n_scales) < 2:
            raise ValueError(f"n_scales must be >= 2, got {n_scales}")
        if int(d_model) < 1 or int(router_hidden) < 1 or int(d_regime) < 1:
            raise ValueError("d_model, router_hidden, and d_regime must be >= 1")
        if int(d_har) < 0 or (bool(use_har_features) and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={use_har_features}")

        self.n_scales = int(n_scales)
        self.d_model = int(d_model)
        self.router_hidden = int(router_hidden)
        self.d_regime = int(d_regime)
        self.d_har = int(d_har)
        self.use_har_features = bool(use_har_features)

        self.router_norms_h = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(self.n_scales)]
        )
        self.router_projs_h = nn.ModuleList(
            [nn.Linear(self.d_model, self.router_hidden) for _ in range(self.n_scales)]
        )
        self.router_scale_reg = nn.Parameter(torch.ones(self.d_regime))
        self.router_proj_reg = nn.Linear(self.d_regime, self.router_hidden, bias=False)
        if self.use_har_features:
            self.router_scale_har: nn.Parameter | None = nn.Parameter(torch.ones(self.d_har))
            self.router_proj_har: nn.Linear | None = nn.Linear(
                self.d_har, self.router_hidden, bias=False
            )
        else:
            self.router_scale_har = None
            self.router_proj_har = None
        self.router_out = nn.Linear(self.router_hidden, self.n_scales)

    def forward(
        self,
        h_scales: torch.Tensor,
        *,
        regime_stats: torch.Tensor,
        har_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute soft scale mixture weights ``pi [B, M]`` in ``work_dtype``."""
        if h_scales.ndim != 3 or h_scales.shape[1:] != (self.n_scales, self.d_model):
            raise ValueError(
                f"Expected h_scales shape [B, {self.n_scales}, {self.d_model}], "
                f"got {tuple(h_scales.shape)}"
            )
        bsz = h_scales.size(0)
        device = h_scales.device
        feat_dtype = h_scales.dtype
        work_dtype = torch.float64 if feat_dtype == torch.float64 else torch.float32

        if regime_stats.shape != (bsz, self.d_regime):
            raise ValueError(
                f"Expected regime_stats shape {(bsz, self.d_regime)}, "
                f"got {tuple(regime_stats.shape)}"
            )
        reg = regime_stats.to(device=device, dtype=feat_dtype)
        reg_centered = reg.clone()
        reg_centered[:, 0] = reg_centered[:, 0] + 4.0
        reg_scaled = reg_centered.clamp(-25.0, 25.0) * self.router_scale_reg.to(
            device=device, dtype=feat_dtype
        )

        router_sum = self.router_proj_reg(reg_scaled)
        for m, (norm_m, proj_m) in enumerate(
            zip(self.router_norms_h, self.router_projs_h, strict=True)
        ):
            router_sum = router_sum + proj_m(norm_m(h_scales[:, m, :]))

        if self.use_har_features:
            assert self.router_scale_har is not None and self.router_proj_har is not None
            if har_features is None:
                har = torch.zeros((bsz, self.d_har), device=device, dtype=feat_dtype)
            else:
                if har_features.shape != (bsz, self.d_har):
                    raise ValueError(
                        f"Expected har_features shape {(bsz, self.d_har)}, "
                        f"got {tuple(har_features.shape)}"
                    )
                har = har_features.to(device=device, dtype=feat_dtype)
            har_scaled = har.clamp(-25.0, 25.0) * self.router_scale_har.to(
                device=device, dtype=feat_dtype
            )
            router_sum = router_sum + self.router_proj_har(har_scaled)

        router_hid = F.gelu(router_sum)
        return F.softmax(self.router_out(router_hid).to(dtype=work_dtype), dim=-1)


class MultiScaleLowRankMoEHead(nn.Module):
    """Scale-specialized low-rank body/tail IQF residual MoE head over nested lookback scales.

    Grounded in:
    - [models/TSmodels/TimeMixer.pdf | pp. 3, 5 | Eq. (6)]
    - [models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | pp. 3-4 | Eqs. (3)-(6)]
    - [models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | pp. 8, 10 | Eqs. (7)-(13)]
    - [models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]
    """

    _default_z_q: torch.Tensor
    _horizon_basis: torch.Tensor
    _left_inc_mask: torch.Tensor
    _right_inc_mask: torch.Tensor

    def __init__(
        self,
        d_model: int,
        horizon: int,
        quantiles: Sequence[float],
        scale_lengths: Sequence[int] = (20, 60, 120),
        hidden_dim: int = 32,
        router_hidden: int = 32,
        d_har: int = 16,
        d_regime: int = 4,
        use_har_features: bool = False,
        lowrank_modes: int = 3,
        init_std: float = 1e-3,
        max_delta_med: float = 0.5,
        max_log_inc: float = 0.6,
        alpha_res: float = 0.25,
        beta_smooth: float = 0.05,
        lambda_lb: float = 0.01,
        tail_tau_low: float = 0.05,
        tail_tau_high: float = 0.95,
    ) -> None:
        super().__init__()
        taus = [float(q) for q in quantiles]
        if not taus or any(not (0.0 < q < 1.0) for q in taus):
            raise ValueError(f"quantiles must be non-empty in (0, 1), got {quantiles!r}")
        if any(taus[i] >= taus[i + 1] for i in range(len(taus) - 1)):
            raise ValueError(f"quantiles must be strictly increasing, got {quantiles!r}")
        scales = tuple(int(s) for s in scale_lengths)
        if len(scales) < 2:
            raise ValueError(f"scale_lengths must have len >= 2, got {scales!r}")
        if (
            int(d_model) < 1
            or int(horizon) < 1
            or int(hidden_dim) < 1
            or int(router_hidden) < 1
            or int(d_regime) < 1
            or int(lowrank_modes) < 1
        ):
            raise ValueError(
                "d_model, horizon, hidden_dim, router_hidden, d_regime, and lowrank_modes must be >= 1"
            )
        if int(d_har) < 0 or (bool(use_har_features) and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={use_har_features}")
        for name, val in (
            ("init_std", init_std),
            ("max_delta_med", max_delta_med),
            ("max_log_inc", max_log_inc),
            ("alpha_res", alpha_res),
            ("beta_smooth", beta_smooth),
            ("lambda_lb", lambda_lb),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
        if not (0.0 < float(tail_tau_low) < float(tail_tau_high) < 1.0):
            raise ValueError(
                f"Expected 0 < tail_tau_low < tail_tau_high < 1, got {(tail_tau_low, tail_tau_high)}"
            )

        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.quantiles = tuple(taus)
        self.n_quantiles = len(self.quantiles)
        self.scale_lengths = scales
        self.n_scales = len(self.scale_lengths)
        self.n_experts = self.n_scales
        self.hidden_dim = int(hidden_dim)
        self.router_hidden = int(router_hidden)
        self.d_har = int(d_har)
        self.d_regime = int(d_regime)
        self.use_har_features = bool(use_har_features)
        self.lowrank_modes = int(lowrank_modes)
        self.n_basis = min(self.lowrank_modes, self.horizon)
        self.init_std = float(init_std)
        self.max_delta_med = float(max_delta_med)
        self.max_log_inc = float(max_log_inc)
        self.alpha_res = float(alpha_res)
        self.beta_smooth = float(beta_smooth)
        self.lambda_lb = float(lambda_lb)
        self.tail_tau_low = float(tail_tau_low)
        self.tail_tau_high = float(tail_tau_high)
        self.median_idx = min(
            range(self.n_quantiles), key=lambda idx: abs(self.quantiles[idx] - 0.5)
        )

        z_vals = scipy.stats.norm.ppf(taus)
        self.register_buffer(
            "_default_z_q",
            torch.tensor(z_vals.tolist(), dtype=torch.float32).view(1, -1),
            persistent=False,
        )

        h_idx = torch.arange(self.horizon, dtype=torch.float32)
        denom_h = float(max(self.horizon - 1, 1))
        basis_cols: list[torch.Tensor] = [torch.ones(self.horizon, dtype=torch.float32)]
        if self.n_basis >= 2:
            basis_cols.append(h_idx / denom_h - 0.5)
        if self.n_basis >= 3:
            basis_cols.append(torch.exp(-h_idx / 2.5))
        for col_idx in range(3, self.n_basis):
            basis_cols.append(torch.cos(float(col_idx - 1) * math.pi * h_idx / denom_h))
        horizon_basis = torch.stack(basis_cols[: self.n_basis], dim=-1)  # [H, n_basis]
        assert horizon_basis.shape == (self.horizon, self.n_basis)
        self.register_buffer("_horizon_basis", horizon_basis, persistent=False)

        tau_t = torch.tensor(taus, dtype=torch.float32)
        if self.n_quantiles > 1:
            left_mask = (tau_t[1:] <= (self.tail_tau_low + 1e-9)).to(dtype=torch.float32).view(1, 1, -1)
            right_mask = (tau_t[:-1] >= (self.tail_tau_high - 1e-9)).to(dtype=torch.float32).view(1, 1, -1)
        else:
            left_mask = torch.zeros((1, 1, 0), dtype=torch.float32)
            right_mask = torch.zeros((1, 1, 0), dtype=torch.float32)
        self.register_buffer("_left_inc_mask", left_mask, persistent=False)
        self.register_buffer("_right_inc_mask", right_mask, persistent=False)

        out_dim = self.n_basis * 4
        self.expert_norms = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(self.n_scales)]
        )
        self.experts = nn.ModuleList(
            [
                _LowRankExpert(
                    self.d_model,
                    self.hidden_dim,
                    out_dim,
                    init_std=self.init_std,
                )
                for _ in range(self.n_scales)
            ]
        )
        self.router = _MultiScaleRegimeRouter(
            n_scales=self.n_scales,
            d_model=self.d_model,
            router_hidden=self.router_hidden,
            d_regime=self.d_regime,
            d_har=self.d_har,
            use_har_features=self.use_har_features,
        )

        self._last_r_eff: torch.Tensor | None = None
        self._last_pi: torch.Tensor | None = None
        self._last_panel_shape: tuple[int, int] | None = None

    def clear_aux_cache(self) -> None:
        """Clear cached scale-routing weights and low-rank residuals from the last forward pass."""
        self._last_r_eff = None
        self._last_pi = None
        self._last_panel_shape = None

    def forward(
        self,
        h_scales: torch.Tensor,
        *,
        anchor_mu: torch.Tensor,
        anchor_sigma: torch.Tensor,
        regime_stats: torch.Tensor,
        har_features: torch.Tensor | None = None,
        anchor_z_q: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Predict strictly non-crossing quantiles ``[B, H, Q]`` from scale summaries ``[B, M, D]``."""
        if h_scales.ndim != 3 or h_scales.shape[1:] != (self.n_scales, self.d_model):
            raise ValueError(
                f"Expected h_scales shape [B, {self.n_scales}, {self.d_model}], "
                f"got {tuple(h_scales.shape)}"
            )
        bsz = h_scales.size(0)
        device = h_scales.device
        feat_dtype = h_scales.dtype
        work_dtype = torch.float64 if feat_dtype == torch.float64 else torch.float32

        # 1. Scale-specialized stationary low-rank experts: expert m sees ONLY h_scales[:, m, :]
        coeff_list: list[torch.Tensor] = []
        for m, (norm_m, exp_m) in enumerate(
            zip(self.expert_norms, self.experts, strict=True)
        ):
            c_m = exp_m(norm_m(h_scales[:, m, :])).view(bsz, self.n_basis, 4)
            coeff_list.append(c_m)
        expert_coeffs = torch.stack(coeff_list, dim=1)  # [B, M, n_basis, 4]
        basis = self._horizon_basis.to(device=device, dtype=work_dtype)  # [H, n_basis]
        expert_modes = torch.einsum(
            "hr,bmrc->bmhc", basis, expert_coeffs.to(dtype=work_dtype)
        )  # [B, M, H, 4]

        # 2. Regime-conditioned scale router
        pi = self.router(
            h_scales,
            regime_stats=regime_stats,
            har_features=har_features,
        )  # [B, M]
        r_eff = torch.einsum("bm,bmhc->bhc", pi, expert_modes)  # [B, H, 4]
        assert r_eff.shape == (bsz, self.horizon, 4)

        if torch.is_grad_enabled():
            self._last_r_eff = r_eff
            self._last_pi = pi
        else:
            self._last_r_eff = r_eff.detach()
            self._last_pi = pi.detach()
        self._last_panel_shape = panel_shape

        # 3. Decoupled body vs tail non-crossing IQF reconstruction around Skew-t anchor
        a_mu = _normalize_anchor(
            anchor_mu, bsz, self.horizon, "anchor_mu", device=device, dtype=work_dtype
        )
        if a_mu.size(1) == 1 and self.horizon > 1:
            a_mu = a_mu.expand(bsz, self.horizon)
        a_sig = _normalize_anchor(
            anchor_sigma, bsz, self.horizon, "anchor_sigma", device=device, dtype=work_dtype
        )
        if a_sig.size(1) == 1 and self.horizon > 1:
            a_sig = a_sig.expand(bsz, self.horizon)

        if anchor_z_q is None:
            a_zq = self._default_z_q.to(device=device, dtype=work_dtype).unsqueeze(1)  # [1, 1, Q]
        else:
            a_zq = _normalize_z_q(
                anchor_z_q,
                bsz,
                self.horizon,
                self.n_quantiles,
                "anchor_z_q",
                device=device,
                dtype=work_dtype,
            )

        sig_safe = a_sig.clamp_min(1e-6).unsqueeze(-1)  # [B, H, 1]
        q_anchor = a_mu.unsqueeze(-1) + sig_safe * a_zq  # [B, H, Q]
        if self.n_quantiles > 1 and bool((q_anchor[..., 1:] < q_anchor[..., :-1]).any()):
            q_anchor = torch.sort(q_anchor, dim=-1).values

        m_idx = self.median_idx
        d_med = r_eff[..., 0:1]  # [B, H, 1]
        d_body = r_eff[..., 1:2]  # [B, H, 1]
        d_left = r_eff[..., 2:3]  # [B, H, 1]
        d_right = r_eff[..., 3:4]  # [B, H, 1]

        q_med = (
            q_anchor[..., m_idx : m_idx + 1]
            + self.max_delta_med * torch.tanh(d_med) * sig_safe
        )  # [B, H, 1]

        if self.n_quantiles == 1:
            q_work = q_med
        else:
            dq_anc = (q_anchor[..., 1:] - q_anchor[..., :-1]).clamp_min(1e-7)  # [B, H, Q - 1]
            left_m = self._left_inc_mask.to(device=device, dtype=work_dtype)
            right_m = self._right_inc_mask.to(device=device, dtype=work_dtype)
            log_inc_raw = d_body + d_left * left_m + d_right * right_m  # [B, H, Q - 1]
            dq = dq_anc * torch.exp(
                self.max_log_inc * torch.tanh(log_inc_raw)
            )  # [B, H, Q - 1]
            parts: list[torch.Tensor] = []
            if m_idx > 0:
                left_cum = torch.flip(
                    torch.cumsum(torch.flip(dq[..., :m_idx], dims=[-1]), dim=-1),
                    dims=[-1],
                )
                parts.append(q_med - left_cum)
            parts.append(q_med)
            if m_idx < self.n_quantiles - 1:
                right_cum = torch.cumsum(dq[..., m_idx:], dim=-1)
                parts.append(q_med + right_cum)
            q_work = torch.cat(parts, dim=-1)  # [B, H, Q]

        assert q_work.shape == (bsz, self.horizon, self.n_quantiles)
        return q_work.to(dtype=feat_dtype)


class MultiScaleDirectLinearHead(nn.Module):
    """Multi-scale direct linear quantile head mixing per-scale standardized quantiles via ``_MultiScaleRegimeRouter``."""

    def __init__(
        self,
        d_model: int,
        horizon: int,
        n_quantiles: int,
        scale_lengths: Sequence[int] = (20, 60, 120),
        router_hidden: int = 32,
        d_har: int = 16,
        d_regime: int = 4,
        use_har_features: bool = False,
        lambda_lb: float = 0.01,
    ) -> None:
        super().__init__()
        scales = tuple(int(s) for s in scale_lengths)
        if len(scales) < 2:
            raise ValueError(f"scale_lengths must have len >= 2, got {scales!r}")
        if (
            int(d_model) < 1
            or int(horizon) < 1
            or int(n_quantiles) < 1
            or int(router_hidden) < 1
            or int(d_regime) < 1
        ):
            raise ValueError(
                "d_model, horizon, n_quantiles, router_hidden, and d_regime must be >= 1"
            )
        if int(d_har) < 0 or (bool(use_har_features) and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={use_har_features}")
        if not math.isfinite(float(lambda_lb)) or float(lambda_lb) < 0.0:
            raise ValueError(f"lambda_lb must be finite and >= 0.0, got {lambda_lb}")

        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.n_quantiles = int(n_quantiles)
        self.scale_lengths = scales
        self.n_scales = len(self.scale_lengths)
        self.n_experts = self.n_scales
        self.router_hidden = int(router_hidden)
        self.d_har = int(d_har)
        self.d_regime = int(d_regime)
        self.use_har_features = bool(use_har_features)
        self.lambda_lb = float(lambda_lb)

        self.scale_norms = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(self.n_scales)]
        )
        self.scale_heads = nn.ModuleList(
            [
                nn.Linear(self.d_model, self.horizon * self.n_quantiles)
                for _ in range(self.n_scales)
            ]
        )
        self.router = _MultiScaleRegimeRouter(
            n_scales=self.n_scales,
            d_model=self.d_model,
            router_hidden=self.router_hidden,
            d_regime=self.d_regime,
            d_har=self.d_har,
            use_har_features=self.use_har_features,
        )

        self._last_pi: torch.Tensor | None = None
        self._last_panel_shape: tuple[int, int] | None = None

    def clear_aux_cache(self) -> None:
        """Clear cached scale-routing weights from the last forward pass."""
        self._last_pi = None
        self._last_panel_shape = None

    def forward(
        self,
        h_scales: torch.Tensor,
        *,
        regime_stats: torch.Tensor,
        har_features: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Mix per-scale standardized quantile predictions ``q_tilde [B, H, Q]``."""
        if h_scales.ndim != 3 or h_scales.shape[1:] != (self.n_scales, self.d_model):
            raise ValueError(
                f"Expected h_scales shape [B, {self.n_scales}, {self.d_model}], "
                f"got {tuple(h_scales.shape)}"
            )
        bsz = h_scales.size(0)
        feat_dtype = h_scales.dtype
        work_dtype = torch.float64 if feat_dtype == torch.float64 else torch.float32

        q_list: list[torch.Tensor] = []
        for m, (norm_m, head_m) in enumerate(
            zip(self.scale_norms, self.scale_heads, strict=True)
        ):
            q_m = head_m(norm_m(h_scales[:, m, :])).view(bsz, self.horizon, self.n_quantiles)
            q_list.append(q_m)
        q_tilde_stack = torch.stack(q_list, dim=1).to(dtype=work_dtype)  # [B, M, H, Q]

        pi = self.router(
            h_scales,
            regime_stats=regime_stats,
            har_features=har_features,
        )  # [B, M]
        if torch.is_grad_enabled():
            self._last_pi = pi
        else:
            self._last_pi = pi.detach()
        self._last_panel_shape = panel_shape

        q_tilde = torch.einsum("bm,bmhq->bhq", pi, q_tilde_stack)  # [B, H, Q]
        assert q_tilde.shape == (bsz, self.horizon, self.n_quantiles)
        return q_tilde.to(dtype=feat_dtype)


class HTQFResidualHead(nn.Module):
    """Monotonic HTQF residual quantile head anchored at GJR/empirical parameters.

    Grounded in [Yan_2018_Parsimonious_Quantile_Tail_Dynamics.pdf | p. 4-5 | Eqs. (6)-(9)]:
    ``Q(tau | mu, sigma, u, v) = mu + sigma * 0.25 * Z_tau * (exp(u * Z_tau / A) + 1) * (exp(-v * Z_tau / A) + 1)``
    with ``A = 4.0``, ``u >= 0``, ``v >= 0``, guaranteeing strict monotonicity (zero crossings).
    """

    _z_tau: torch.Tensor

    def __init__(
        self,
        *,
        d_model: int,
        horizon: int,
        quantiles: Sequence[float],
        d_har: int = 16,
        d_regime: int = 4,
        use_har_features: bool = True,
        hidden_dim: int = 32,
        htqf_a: float = 4.0,
        max_delta_mu: float = 0.5,
        max_log_scale: float = 0.5,
        max_delta_tail: float = 0.5,
    ) -> None:
        super().__init__()
        taus = [float(q) for q in quantiles]
        if not taus or any(not (0.0 < q < 1.0) for q in taus):
            raise ValueError(f"quantiles must be non-empty in (0, 1), got {quantiles!r}")
        if int(d_model) < 1 or int(horizon) < 1 or int(d_regime) < 1 or int(hidden_dim) < 1:
            raise ValueError("d_model, horizon, d_regime, and hidden_dim must be >= 1")
        if int(d_har) < 0 or (bool(use_har_features) and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={use_har_features}")
        if not math.isfinite(float(htqf_a)) or float(htqf_a) <= 0.0:
            raise ValueError(f"htqf_a must be finite and > 0.0, got {htqf_a}")
        for name, val in (
            ("max_delta_mu", max_delta_mu),
            ("max_log_scale", max_log_scale),
            ("max_delta_tail", max_delta_tail),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")

        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.d_har = int(d_har)
        self.d_regime = int(d_regime)
        self.use_har_features = bool(use_har_features)
        self.hidden_dim = int(hidden_dim)
        self.htqf_a = float(htqf_a)
        self.max_delta_mu = float(max_delta_mu)
        self.max_log_scale = float(max_log_scale)
        self.max_delta_tail = float(max_delta_tail)

        z_vals = scipy.stats.norm.ppf(taus)
        self.register_buffer(
            "_z_tau",
            torch.tensor(z_vals.tolist(), dtype=torch.float32).view(1, 1, -1),
            persistent=False,
        )

        in_dim = self.d_model + self.d_regime + (self.d_har if self.use_har_features else 0)
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(self.hidden_dim, self.horizon * 4)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)
        self._last_r_eff: torch.Tensor | None = None
        self._last_pi: torch.Tensor | None = None

    def forward(
        self,
        g_feat: torch.Tensor,
        *,
        anchor_mu: torch.Tensor,
        anchor_sigma: torch.Tensor,
        anchor_u_init: torch.Tensor,
        anchor_v_init: torch.Tensor,
        regime_stats: torch.Tensor,
        har_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict strictly monotone HTQF quantiles ``[B, H, Q]`` in target return units."""
        if g_feat.ndim != 2 or g_feat.size(1) != self.d_model:
            raise ValueError(
                f"Expected g_feat shape [B, {self.d_model}], got {tuple(g_feat.shape)}"
            )
        bsz = g_feat.size(0)
        device = g_feat.device
        feat_dtype = g_feat.dtype

        if regime_stats.shape != (bsz, self.d_regime):
            raise ValueError(
                f"Expected regime_stats shape {(bsz, self.d_regime)}, "
                f"got {tuple(regime_stats.shape)}"
            )
        reg = regime_stats.to(device=device, dtype=feat_dtype)

        if self.use_har_features:
            if har_features is None:
                har = torch.zeros((bsz, self.d_har), device=device, dtype=feat_dtype)
            else:
                if har_features.shape != (bsz, self.d_har):
                    raise ValueError(
                        f"Expected har_features shape {(bsz, self.d_har)}, "
                        f"got {tuple(har_features.shape)}"
                    )
                har = har_features.to(device=device, dtype=feat_dtype)
            feats = torch.cat([g_feat, reg, har], dim=-1)
        else:
            feats = torch.cat([g_feat, reg], dim=-1)

        raw = self.fc_out(self.act(self.fc1(self.norm(feats)))).view(bsz, self.horizon, 4)

        work_dtype = torch.float64 if feat_dtype == torch.float64 else torch.float32
        raw_w = raw.to(dtype=work_dtype)
        self._last_r_eff = raw_w if torch.is_grad_enabled() else raw_w.detach()
        a_mu = _normalize_anchor(
            anchor_mu, bsz, self.horizon, "anchor_mu", device=device, dtype=work_dtype
        )
        a_sig = _normalize_anchor(
            anchor_sigma, bsz, self.horizon, "anchor_sigma", device=device, dtype=work_dtype
        )
        a_u = _normalize_anchor(
            anchor_u_init, bsz, self.horizon, "anchor_u_init", device=device, dtype=work_dtype
        )
        a_v = _normalize_anchor(
            anchor_v_init, bsz, self.horizon, "anchor_v_init", device=device, dtype=work_dtype
        )

        delta_mu = self.max_delta_mu * torch.tanh(raw_w[..., 0]) * a_sig
        log_scale = self.max_log_scale * torch.tanh(raw_w[..., 1])
        u = torch.clamp(a_u + self.max_delta_tail * torch.tanh(raw_w[..., 2]), min=0.0, max=2.5)
        v = torch.clamp(a_v + self.max_delta_tail * torch.tanh(raw_w[..., 3]), min=0.0, max=2.5)

        mu_eff = (a_mu + delta_mu).unsqueeze(-1)  # [B, H, 1]
        sigma_eff = (a_sig.clamp_min(1e-6) * torch.exp(log_scale)).unsqueeze(-1)  # [B, H, 1]

        z = self._z_tau.to(device=device, dtype=work_dtype)  # [1, 1, Q]
        arg_u = (u.unsqueeze(-1) * z / self.htqf_a).clamp(-12.0, 12.0)  # [B, H, Q]
        arg_v = (-v.unsqueeze(-1) * z / self.htqf_a).clamp(-12.0, 12.0)  # [B, H, Q]
        psi = 0.25 * z * (torch.exp(arg_u) + 1.0) * (torch.exp(arg_v) + 1.0)  # [B, H, Q]

        q_out = mu_eff + sigma_eff * psi  # [B, H, Q]
        return q_out.to(dtype=feat_dtype)


class SparseCrossSectionalBlock(nn.Module):
    """Cross-sectional C-block with Garcia (2026) Max Attention dynamic sparsification.

    Grounded in [Garcia_2026_Low_SNR_Transformers_Benchmarking.pdf | p. 4-5, 7 | Sec. 2.5, 4.2].
    Zero-initialized residual gate ``cs_gate`` ensures exact bypass at step 0.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int = 4,
        d_ff: int | None = None,
        dropout: float = 0.1,
        max_attn_k: float = 0.1,
        use_asset_embeddings: bool = False,
        max_assets: int = 128,
    ) -> None:
        super().__init__()
        if int(d_model) < 1 or int(n_heads) < 1 or int(d_model) % int(n_heads) != 0:
            raise ValueError(
                f"d_model={d_model} must be >= 1 and divisible by n_heads={n_heads}"
            )
        ff_dim = 2 * int(d_model) if d_ff is None else int(d_ff)
        if ff_dim < 1:
            raise ValueError(f"d_ff must be >= 1, got {ff_dim}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if not math.isfinite(float(max_attn_k)) or not (0.0 <= float(max_attn_k) <= 1.0):
            raise ValueError(f"max_attn_k must be in [0, 1], got {max_attn_k}")
        if int(max_assets) < 1:
            raise ValueError(f"max_assets must be >= 1, got {max_assets}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.dropout_p = float(dropout)
        self.max_attn_k = float(max_attn_k)
        self.use_asset_embeddings = bool(use_asset_embeddings)
        self.max_assets = int(max_assets)

        if self.use_asset_embeddings:
            self.asset_emb: nn.Embedding | None = nn.Embedding(self.max_assets, self.d_model)
            nn.init.normal_(self.asset_emb.weight, mean=0.0, std=0.02)
        else:
            self.asset_emb = None

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_dropout = nn.Dropout(self.dropout_p)
        self.resid_dropout = nn.Dropout(self.dropout_p)

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(ff_dim, self.d_model),
            nn.Dropout(self.dropout_p),
        )
        self.cs_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        g_panel: torch.Tensor,
        is_tradable: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply sparse cross-sectional attention across ``N`` tickers on ``[B_dates, N, D]``."""
        if g_panel.ndim != 3 or g_panel.size(-1) != self.d_model:
            raise ValueError(
                f"Expected g_panel shape [B_dates, N, {self.d_model}], got {tuple(g_panel.shape)}"
            )
        b_dates, n_assets, _ = g_panel.shape
        if self.asset_emb is not None and n_assets > self.max_assets:
            raise ValueError(
                f"n_assets={n_assets} exceeds SparseCrossSectionalBlock max_assets={self.max_assets}"
            )
        if n_assets <= 1:
            return g_panel

        device = g_panel.device
        out_dtype = g_panel.dtype
        work_dtype = (
            torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
        )

        if is_tradable is not None:
            if is_tradable.shape != (b_dates, n_assets):
                raise ValueError(
                    f"Expected is_tradable shape {(b_dates, n_assets)}, "
                    f"got {tuple(is_tradable.shape)}"
                )
            tradable_mask = is_tradable.to(device=device).bool()
        else:
            tradable_mask = torch.ones((b_dates, n_assets), device=device, dtype=torch.bool)

        if self.asset_emb is not None:
            asset_idx = torch.arange(n_assets, device=device)
            g_in = g_panel + self.asset_emb(asset_idx).unsqueeze(0).to(dtype=out_dtype)
        else:
            g_in = g_panel

        x_norm = self.norm1(g_in)
        qkv = self.qkv_proj(x_norm).view(
            b_dates, n_assets, 3, self.n_heads, self.d_head
        )
        q, k, v = qkv.unbind(dim=2)
        q_w = q.transpose(1, 2).to(dtype=work_dtype)  # [B_dates, H, N, d_k]
        k_w = k.transpose(1, 2).to(dtype=work_dtype)
        v_w = v.transpose(1, 2).to(dtype=work_dtype)

        logits = torch.matmul(q_w, k_w.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Keep dates with zero tradable tickers temporarily unmasked to avoid 0/0 NaNs in softmax;
        # non-tradable query positions are explicitly zeroed in delta below.
        date_has_valid = tradable_mask.any(dim=-1)  # [B_dates]
        key_valid = tradable_mask.view(b_dates, 1, 1, n_assets)
        safe_key_valid = key_valid | (~date_has_valid).view(b_dates, 1, 1, 1)

        logits_dense = logits.masked_fill(~safe_key_valid, float("-inf"))
        attn_dense = F.softmax(logits_dense, dim=-1)

        if self.max_attn_k > 0.0:
            row_valid_f = tradable_mask.view(b_dates, 1, n_assets, 1).to(dtype=work_dtype)
            valid_q_count = row_valid_f.sum(dim=0, keepdim=True)  # [1, 1, N, 1]
            p_sum_valid = (attn_dense * row_valid_f).sum(dim=0, keepdim=True)  # [1, H, N, N]
            p_bar_fallback = attn_dense.mean(dim=0, keepdim=True)  # [1, H, N, N]
            p_bar = torch.where(
                valid_q_count > 0.0,
                p_sum_valid / valid_q_count.clamp_min(1.0),
                p_bar_fallback,
            )  # [1, H, N, N]

            row_max = p_bar.max(dim=-1, keepdim=True).values  # [1, H, N, 1]
            keep_bar = p_bar >= (self.max_attn_k * row_max)  # [1, H, N, N]

            p_bar_valid = p_bar.expand(b_dates, -1, -1, -1).masked_fill(
                ~safe_key_valid, float("-inf")
            )
            valid_argmax_idx = p_bar_valid.argmax(dim=-1, keepdim=True)
            valid_argmax_mask = torch.zeros_like(p_bar_valid, dtype=torch.bool).scatter_(
                -1, valid_argmax_idx, True
            )
            final_keep = (keep_bar | valid_argmax_mask) & safe_key_valid
            logits_sparse = logits.masked_fill(~final_keep, float("-inf"))
            attn_probs = F.softmax(logits_sparse, dim=-1)
        else:
            attn_probs = attn_dense

        if self.training and self.dropout_p > 0.0:
            attn_probs = self.attn_dropout(attn_probs)

        attn_out = torch.matmul(attn_probs, v_w)  # [B_dates, H, N, d_k]
        attn_merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .reshape(b_dates, n_assets, self.d_model)
            .to(dtype=out_dtype)
        )
        attn_delta = self.resid_dropout(self.out_proj(attn_merged))
        ffn_delta = self.ffn(self.norm2(g_in + attn_delta))
        delta = attn_delta + ffn_delta

        if is_tradable is not None:
            delta = delta * tradable_mask.unsqueeze(-1).to(dtype=out_dtype)

        return g_panel + self.cs_gate.to(device=device, dtype=out_dtype) * delta


class TimeXerQR(nn.Module):
    """Stage 1 TimeXer-QR supporting M0/M1/M2/M3 fusion, N0-N3 monotonicity, and D1/D2 decoding."""

    pos_emb: torch.Tensor
    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self,
        seq_len: int = 96,
        horizon: int = 10,
        d_endo: int = 3,
        d_exo: int = 19,
        d_text: int = 17,
        mode: Literal["M0", "M1", "M2", "M3"] = "M3",
        patch_len: int = 16,
        patch_stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        monotonicity_mode: Literal["none", "softplus", "pava", "chernozhukov"] = "chernozhukov",
        decoding_mode: Literal["direct", "recursive"] = "direct",
        endo_ret_idx: int = 0,
        text_gate_init: float = 0.0,
        use_exo_instance_norm: bool = False,
        use_horizon_scale_head: bool = False,
        scale_head_hidden: int = 16,
        max_log_scale: float = 1.0,
        vix_exo_idx: int = 16,
        use_destat_conditioning: bool = False,
        destat_hidden: int = 32,
        rollout_step_clip: float = 6.0,
        head_type: Literal[
            "linear",
            "htqf_residual",
            "iqf_resmoe",
            "lowrank_resmoe",
            "multiscale_lowrank_resmoe",
            "multiscale_linear",
            "direct_iqf",
            "direct_htqf",
        ] = "linear",
        htqf_a: float = 4.0,
        htqf_hidden: int = 32,
        htqf_max_delta_mu: float = 0.5,
        htqf_max_log_scale: float = 0.5,
        htqf_max_delta_tail: float = 0.5,
        use_har_features: bool | None = None,
        d_har: int = 16,
        use_cross_sectional_attn: bool = False,
        cs_max_attn_k: float = 0.1,
        cs_use_asset_embeddings: bool = False,
        cs_max_assets: int = 128,
        exo_embed_mode: Literal["linear", "tide_gate"] = "linear",
        use_market_gate: bool = True,
        tide_rank: int = 8,
        macro_exo_dim: int = 7,
        market_gate_temp: float = 1.0,
        n_experts: int = 4,
        iqf_hidden: int = 32,
        router_hidden: int = 32,
        max_delta_med: float = 0.5,
        max_log_inc: float = 0.6,
        alpha_res: float | None = None,
        lambda_lb: float = 0.05,
        exo_use_variate_emb: bool = True,
        lowrank_modes: int = 3,
        lowrank_init_std: float = 1e-3,
        beta_smooth: float = 0.05,
        scale_lengths: Sequence[int] = (20, 60, 120),
        endo_target_only_to_exo: bool = False,
        direct_head_hidden: int = 64,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] | None = None,
        *,
        student_t_df: float = 5.0,
        student_t_df_end: float | None = None,
        init_residual_scale: float | None = 0.1,
        out_proj_init_std: float | None = None,
        scale_feature_mode: Literal["legacy4", "asym_har_v2"] = "legacy4",
        scale_use_enc_repr: bool = False,
        use_news_scale: bool = False,
        exo_subset: Literal["all", "vol_macro"] = "all",
        variate_dropout: float = 0.0,
        use_var_gate: bool = False,
        use_replication_pad: bool = False,
        pool_mode: Literal["flatten", "mean_last"] = "flatten",
    ) -> None:
        super().__init__()
        if mode not in ("M0", "M1", "M2", "M3"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'M0', 'M1', 'M2', or 'M3'")
        if monotonicity_mode not in ("none", "softplus", "pava", "chernozhukov"):
            raise ValueError(
                f"Unsupported monotonicity_mode {monotonicity_mode!r}; "
                "expected 'none', 'softplus', 'pava', or 'chernozhukov'"
            )
        if decoding_mode not in ("direct", "recursive"):
            raise ValueError(
                f"Unsupported decoding_mode {decoding_mode!r}; expected 'direct' or 'recursive'"
            )
        if head_type not in (
            "linear",
            "htqf_residual",
            "iqf_resmoe",
            "lowrank_resmoe",
            "multiscale_lowrank_resmoe",
            "multiscale_linear",
            "direct_iqf",
            "direct_htqf",
        ):
            raise ValueError(
                f"Unsupported head_type {head_type!r}; expected 'linear', 'htqf_residual', "
                "'iqf_resmoe', 'lowrank_resmoe', 'multiscale_lowrank_resmoe', "
                "'multiscale_linear', 'direct_iqf', or 'direct_htqf'"
            )
        if (
            head_type
            in (
                "htqf_residual",
                "iqf_resmoe",
                "lowrank_resmoe",
                "multiscale_lowrank_resmoe",
                "multiscale_linear",
                "direct_iqf",
                "direct_htqf",
            )
            and decoding_mode != "direct"
        ):
            raise ValueError(f"head_type={head_type!r} requires decoding_mode='direct'")
        if int(direct_head_hidden) < 1:
            raise ValueError(f"direct_head_hidden must be >= 1, got {direct_head_hidden}")
        if scale_source is not None and scale_source not in (
            "revin_neural",
            "revin_sqrt_h",
            "gjr",
        ):
            raise ValueError(
                f"Unsupported scale_source {scale_source!r}; "
                "expected 'revin_neural', 'revin_sqrt_h', 'gjr', or None"
            )
        resolved_scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = (
            ("revin_neural" if head_type in ("direct_iqf", "direct_htqf") else "gjr")
            if scale_source is None
            else scale_source
        )
        if exo_embed_mode not in ("linear", "tide_gate"):
            raise ValueError(
                f"Unsupported exo_embed_mode {exo_embed_mode!r}; expected 'linear' or 'tide_gate'"
            )
        if exo_subset not in ("all", "vol_macro"):
            raise ValueError(
                f"Unsupported exo_subset {exo_subset!r}; expected 'all' or 'vol_macro'"
            )
        if not (0.0 <= float(variate_dropout) < 1.0):
            raise ValueError(f"variate_dropout must lie in [0, 1), got {variate_dropout}")
        if pool_mode not in ("flatten", "mean_last"):
            raise ValueError(
                f"Unsupported pool_mode {pool_mode!r}; expected 'flatten' or 'mean_last'"
            )
        if patch_len <= 0 or patch_stride <= 0 or seq_len < patch_len:
            raise ValueError(
                f"Invalid patching params: seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride}"
            )
        if not use_replication_pad and (int(seq_len) - int(patch_len)) % int(patch_stride) != 0:
            raise ValueError(
                f"(seq_len - patch_len) must be divisible by patch_stride so unfold drops no recent bars; "
                f"got seq_len={seq_len}, patch_len={patch_len}, patch_stride={patch_stride}"
            )
        parsed_scales = tuple(int(s) for s in scale_lengths)
        is_multiscale = head_type in ("multiscale_lowrank_resmoe", "multiscale_linear")
        if is_multiscale and use_replication_pad:
            raise ValueError("use_replication_pad=True is not supported with multiscale_* heads")
        if is_multiscale:
            if len(parsed_scales) < 2:
                raise ValueError(
                    f"scale_lengths must have len >= 2 for head_type={head_type!r}, got {parsed_scales!r}"
                )
            if any(
                parsed_scales[idx] >= parsed_scales[idx + 1]
                for idx in range(len(parsed_scales) - 1)
            ):
                raise ValueError(
                    f"scale_lengths must be strictly increasing, got {parsed_scales!r}"
                )
            for s_len in parsed_scales:
                if s_len < int(patch_len) or s_len > int(seq_len):
                    raise ValueError(
                        f"Each scale length L_m must satisfy patch_len ({patch_len}) <= L_m <= seq_len ({seq_len}); "
                        f"got L_m={s_len} in scale_lengths={parsed_scales!r}"
                    )
                if (s_len - int(patch_len)) % int(patch_stride) != 0:
                    raise ValueError(
                        f"(L_m - patch_len) must be divisible by patch_stride ({patch_stride}); "
                        f"got L_m={s_len}, patch_len={patch_len} in scale_lengths={parsed_scales!r}"
                    )
        if horizon < 1 or d_endo < 1 or d_model < 1 or e_layers < 1 or d_ff < 1:
            raise ValueError("horizon, d_endo, d_model, e_layers, and d_ff must be >= 1")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if not 0 <= int(endo_ret_idx) < int(d_endo):
            raise ValueError(f"endo_ret_idx={endo_ret_idx} out of bounds for d_endo={d_endo}")
        if not math.isfinite(float(rollout_step_clip)) or float(rollout_step_clip) <= 0.0:
            raise ValueError(f"rollout_step_clip must be finite and > 0.0, got {rollout_step_clip}")
        if not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError(f"max_log_scale must be finite and > 0.0, got {max_log_scale}")
        if int(scale_head_hidden) < 1:
            raise ValueError(f"scale_head_hidden must be >= 1, got {scale_head_hidden}")
        if int(destat_hidden) < 1:
            raise ValueError(f"destat_hidden must be >= 1, got {destat_hidden}")
        if int(vix_exo_idx) < 0:
            raise ValueError(f"vix_exo_idx must be >= 0, got {vix_exo_idx}")
        if not math.isfinite(float(htqf_a)) or float(htqf_a) <= 0.0:
            raise ValueError(f"htqf_a must be finite and > 0.0, got {htqf_a}")
        if int(htqf_hidden) < 1:
            raise ValueError(f"htqf_hidden must be >= 1, got {htqf_hidden}")
        for name, val in (
            ("htqf_max_delta_mu", htqf_max_delta_mu),
            ("htqf_max_log_scale", htqf_max_log_scale),
            ("htqf_max_delta_tail", htqf_max_delta_tail),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
        resolved_use_har = (
            (
                head_type
                not in ("linear", "multiscale_linear", "direct_iqf", "direct_htqf")
            )
            if use_har_features is None
            else bool(use_har_features)
        )
        if int(d_har) < 0 or (resolved_use_har and int(d_har) < 1):
            raise ValueError(f"Invalid d_har={d_har} with use_har_features={resolved_use_har}")
        if not math.isfinite(float(cs_max_attn_k)) or not (0.0 <= float(cs_max_attn_k) <= 1.0):
            raise ValueError(f"cs_max_attn_k must be in [0, 1], got {cs_max_attn_k}")
        if int(cs_max_assets) < 1:
            raise ValueError(f"cs_max_assets must be >= 1, got {cs_max_assets}")
        if int(tide_rank) < 1:
            raise ValueError(f"tide_rank must be >= 1, got {tide_rank}")
        if int(macro_exo_dim) < 1:
            raise ValueError(f"macro_exo_dim must be >= 1, got {macro_exo_dim}")
        if not math.isfinite(float(market_gate_temp)) or float(market_gate_temp) <= 0.0:
            raise ValueError(f"market_gate_temp must be finite and > 0.0, got {market_gate_temp}")
        if (
            int(n_experts) < 1
            or int(iqf_hidden) < 1
            or int(router_hidden) < 1
            or int(lowrank_modes) < 1
        ):
            raise ValueError(
                "n_experts, iqf_hidden, router_hidden, and lowrank_modes must be >= 1"
            )
        resolved_alpha_res = (
            (0.25 if head_type in ("lowrank_resmoe", "multiscale_lowrank_resmoe") else 0.01)
            if alpha_res is None
            else float(alpha_res)
        )
        for name, val in (
            ("max_delta_med", max_delta_med),
            ("max_log_inc", max_log_inc),
            ("alpha_res", resolved_alpha_res),
            ("lambda_lb", lambda_lb),
            ("lowrank_init_std", lowrank_init_std),
            ("beta_smooth", beta_smooth),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.d_text = int(d_text)
        self.mode = mode
        self.monotonicity_mode = monotonicity_mode
        self.decoding_mode = decoding_mode
        self.endo_ret_idx = int(endo_ret_idx)
        self.text_gate_init = float(text_gate_init)
        self.use_exo_instance_norm = bool(use_exo_instance_norm)
        self.use_horizon_scale_head = bool(use_horizon_scale_head)
        self.scale_head_hidden = int(scale_head_hidden)
        self.max_log_scale = float(max_log_scale)
        self.vix_exo_idx = int(vix_exo_idx)
        self.use_destat_conditioning = bool(use_destat_conditioning)
        self.destat_hidden = int(destat_hidden)
        self.rollout_step_clip = float(rollout_step_clip)
        self.head_type = head_type
        self.htqf_a = float(htqf_a)
        self.htqf_hidden = int(htqf_hidden)
        self.htqf_max_delta_mu = float(htqf_max_delta_mu)
        self.htqf_max_log_scale = float(htqf_max_log_scale)
        self.htqf_max_delta_tail = float(htqf_max_delta_tail)
        self.use_har_features = resolved_use_har
        self.d_har = int(d_har)
        self.use_cross_sectional_attn = bool(use_cross_sectional_attn)
        self.cs_max_attn_k = float(cs_max_attn_k)
        self.cs_use_asset_embeddings = bool(cs_use_asset_embeddings)
        self.cs_max_assets = int(cs_max_assets)
        self.exo_embed_mode = exo_embed_mode
        self.use_market_gate = bool(use_market_gate)
        self.tide_rank = int(tide_rank)
        self.macro_exo_dim = int(macro_exo_dim)
        self.market_gate_temp = float(market_gate_temp)
        self.exo_use_variate_emb = bool(exo_use_variate_emb)
        self.n_experts = int(n_experts)
        self.iqf_hidden = int(iqf_hidden)
        self.router_hidden = int(router_hidden)
        self.max_delta_med = float(max_delta_med)
        self.max_log_inc = float(max_log_inc)
        self.alpha_res = float(resolved_alpha_res)
        self.lambda_lb = float(lambda_lb)
        self.lowrank_modes = int(lowrank_modes)
        self.lowrank_init_std = float(lowrank_init_std)
        self.beta_smooth = float(beta_smooth)
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        self.scale_lengths: tuple[int, ...] = parsed_scales
        self.endo_target_only_to_exo = bool(endo_target_only_to_exo)
        self.direct_head_hidden = int(direct_head_hidden)
        self.scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = resolved_scale_source
        self.student_t_df = float(student_t_df)
        self.student_t_df_end = None if student_t_df_end is None else float(student_t_df_end)
        self.init_residual_scale = (
            None if init_residual_scale is None else float(init_residual_scale)
        )
        self.out_proj_init_std = None if out_proj_init_std is None else float(out_proj_init_std)
        self.scale_feature_mode: Literal["legacy4", "asym_har_v2"] = scale_feature_mode
        self.scale_use_enc_repr = bool(scale_use_enc_repr)
        self.use_news_scale = bool(use_news_scale)
        self.exo_subset: Literal["all", "vol_macro"] = exo_subset
        self.variate_dropout = float(variate_dropout)
        self.use_var_gate = bool(use_var_gate)
        self._exo_indices: tuple[int, ...] | None = (
            EXO_VOL_MACRO_INDICES
            if (self.exo_subset == "vol_macro" and self.d_exo > max(EXO_VOL_MACRO_INDICES))
            else None
        )
        self.enc_d_exo = len(self._exo_indices) if self._exo_indices is not None else self.d_exo
        self.d_model = int(d_model)
        self.use_replication_pad = bool(use_replication_pad)
        self.pool_mode: Literal["flatten", "mean_last"] = pool_mode
        self.patch_pad: nn.ReplicationPad1d | None = (
            nn.ReplicationPad1d((0, self.patch_stride)) if self.use_replication_pad else None
        )
        self.n_patches = (
            (self.seq_len + self.patch_stride - self.patch_len) // self.patch_stride + 1
            if self.use_replication_pad
            else (self.seq_len - self.patch_len) // self.patch_stride + 1
        )
        self.d_token = self.d_model
        self.d_repr = (
            2 * self.d_model
            if self.pool_mode == "mean_last"
            else (self.n_patches + 1) * self.d_model
        )
        self.quantiles = tuple(float(q) for q in quantiles)
        self.n_quantiles = len(self.quantiles)
        if self.n_quantiles < 1:
            raise ValueError("quantiles must be non-empty")
        self._median_idx = min(
            range(self.n_quantiles), key=lambda idx: abs(self.quantiles[idx] - 0.5)
        )

        # [TimeXer.pdf | p. 4 | Eq. (2); TSLib TimeXer.py:167] Patch embedding; optional target-only routing
        if self.mode in ("M2", "M3") and self.d_text < 1:
            raise ValueError(f"d_text must be >= 1 for mode={self.mode!r}, got {self.d_text}")
        route_aux_endo = self.endo_target_only_to_exo and self.d_endo > 1
        eff_endo_patch_channels = 1 if route_aux_endo else self.d_endo
        aux_endo_channels = (self.d_endo - 1) if route_aux_endo else 0
        patch_channels = (
            eff_endo_patch_channels + self.d_text
            if self.mode == "M2"
            else eff_endo_patch_channels
        )
        self.patch_proj = nn.Linear(patch_channels * self.patch_len, self.d_model)
        self.register_buffer(
            "pos_emb", _sinusoidal_pos_encoding(self.n_patches, self.d_model), persistent=False
        )
        self.global_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)

        # [TimeXer.pdf | p. 4 | Eq. (3)] Exogenous embedding: Linear (L -> D) or TiDE + MASTER gate
        use_cross = self.mode in ("M1", "M2", "M3")
        self.eff_d_exo = (self.enc_d_exo + aux_endo_channels) if use_cross else self.enc_d_exo
        if use_cross and self.use_var_gate:
            gate_fc1 = nn.Linear(self.d_model, self.d_model)
            gate_fc2 = nn.Linear(self.d_model, self.d_model)
            nn.init.constant_(gate_fc2.bias, 1.0)
            self.var_gate_net: nn.Sequential | None = nn.Sequential(gate_fc1, nn.GELU(), gate_fc2)
        else:
            self.var_gate_net = None
        if use_cross:
            if self.eff_d_exo < 1 or self.d_exo < 0:
                raise ValueError(
                    f"Effective d_exo must be >= 1 for mode={self.mode}, got d_exo={self.d_exo}, "
                    f"eff_d_exo={self.eff_d_exo}"
                )
            if not route_aux_endo and self.d_exo < 1:
                raise ValueError(f"d_exo must be >= 1 for mode={self.mode}, got {self.d_exo}")
            if self.exo_embed_mode == "linear":
                self.exo_embed: nn.Module | None = nn.Linear(self.seq_len, self.d_model)
            else:
                self.exo_embed = _TiDEMarketExogenousEncoder(
                    seq_len=self.seq_len,
                    d_exo=self.eff_d_exo,
                    d_model=self.d_model,
                    tide_rank=self.tide_rank,
                    dropout=dropout,
                    use_market_gate=self.use_market_gate,
                    macro_exo_dim=self.macro_exo_dim,
                    market_gate_temp=self.market_gate_temp,
                    use_variate_emb=self.exo_use_variate_emb,
                )
        else:
            self.exo_embed = None

        if self.mode == "M3":
            self.text_embed: nn.Linear | None = nn.Linear(
                self.seq_len, self.d_model, bias=False
            )
            self.msg_vol_embed: nn.Linear | None = (
                nn.Linear(self.seq_len, self.d_model, bias=False) if self.d_text > 1 else None
            )
        else:
            self.text_embed = None
            self.msg_vol_embed = None

        self.layers = nn.ModuleList(
            [
                _TimeXerEncoderBlock(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    use_cross_attn=use_cross,
                    use_text_cross_attn=(self.mode == "M3"),
                    text_gate_init=self.text_gate_init,
                )
                for _ in range(e_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        # [TimeXer.pdf | p. 6 | Eq. (8)] Pooled [P_last, P_mean, G_last] summary for residual & multiscale heads
        self.enc_pool_proj: nn.Linear | None = (
            nn.Linear(3 * self.d_model, self.d_model)
            if (self.head_type in ("iqf_resmoe", "lowrank_resmoe") or is_multiscale)
            else None
        )
        self.scale_emb: nn.Parameter | None = (
            nn.Parameter(torch.zeros(len(self.scale_lengths), self.d_model))
            if is_multiscale
            else None
        )

        self.head: nn.Linear | None = None
        self.direct_head: DirectIQFHead | DirectHTQFHead | None = None
        self.linear_har_proj: nn.Sequential | None = None
        self.htqf_head: HTQFResidualHead | None = None
        self.iqf_head: IQFResidualMoEHead | None = None
        self.lowrank_head: LowRankResidualMoEHead | None = None
        self.multiscale_lowrank_head: MultiScaleLowRankMoEHead | None = None
        self.multiscale_linear_head: MultiScaleDirectLinearHead | None = None

        if self.head_type in ("linear", "multiscale_linear") and self.use_har_features:
            head_horizon = self.horizon if self.decoding_mode == "direct" else 1
            har_proj = nn.Sequential(
                nn.Linear(self.d_har, 32, bias=False),
                nn.GELU(),
                nn.Linear(32, head_horizon * self.n_quantiles, bias=False),
            )
            last_linear = har_proj[-1]
            assert isinstance(last_linear, nn.Linear)
            nn.init.normal_(last_linear.weight, mean=0.0, std=1e-3)
            self.linear_har_proj = har_proj

        # [TimeXer.pdf | p. 6 | Eq. (8)] Direct [H * Q] or 1-step recursive [1 * Q] linear quantile head,
        # compact monotonic HTQF residual head, IQF RG-ResMoE head, Low-Rank RG-ResMoE head, or Multi-Scale heads.
        if self.head_type == "linear":
            head_horizon = self.horizon if self.decoding_mode == "direct" else 1
            self.head = nn.Linear(self.d_repr, head_horizon * self.n_quantiles)
        elif self.head_type == "htqf_residual":
            self.htqf_head = HTQFResidualHead(
                d_model=self.d_model,
                horizon=self.horizon,
                quantiles=self.quantiles,
                d_har=self.d_har,
                d_regime=4,
                use_har_features=self.use_har_features,
                hidden_dim=self.htqf_hidden,
                htqf_a=self.htqf_a,
                max_delta_mu=self.htqf_max_delta_mu,
                max_log_scale=self.htqf_max_log_scale,
                max_delta_tail=self.htqf_max_delta_tail,
            )
        elif self.head_type == "iqf_resmoe":
            self.iqf_head = IQFResidualMoEHead(
                d_model=self.d_model,
                horizon=self.horizon,
                quantiles=self.quantiles,
                n_experts=self.n_experts,
                hidden_dim=self.iqf_hidden,
                router_hidden=self.router_hidden,
                d_har=self.d_har,
                d_regime=4,
                use_har_features=self.use_har_features,
                max_delta_med=self.max_delta_med,
                max_log_inc=self.max_log_inc,
                alpha_res=self.alpha_res,
                lambda_lb=self.lambda_lb,
            )
        elif self.head_type == "lowrank_resmoe":
            self.lowrank_head = LowRankResidualMoEHead(
                d_model=self.d_model,
                horizon=self.horizon,
                quantiles=self.quantiles,
                n_experts=self.n_experts,
                hidden_dim=self.iqf_hidden,
                router_hidden=self.router_hidden,
                d_har=self.d_har,
                d_regime=4,
                use_har_features=self.use_har_features,
                lowrank_modes=self.lowrank_modes,
                init_std=self.lowrank_init_std,
                max_delta_med=self.max_delta_med,
                max_log_inc=self.max_log_inc,
                alpha_res=self.alpha_res,
                beta_smooth=self.beta_smooth,
                lambda_lb=self.lambda_lb,
            )
        elif self.head_type == "multiscale_lowrank_resmoe":
            self.multiscale_lowrank_head = MultiScaleLowRankMoEHead(
                d_model=self.d_model,
                horizon=self.horizon,
                quantiles=self.quantiles,
                scale_lengths=self.scale_lengths,
                hidden_dim=self.iqf_hidden,
                router_hidden=self.router_hidden,
                d_har=self.d_har,
                d_regime=4,
                use_har_features=self.use_har_features,
                lowrank_modes=self.lowrank_modes,
                init_std=self.lowrank_init_std,
                max_delta_med=self.max_delta_med,
                max_log_inc=self.max_log_inc,
                alpha_res=self.alpha_res,
                beta_smooth=self.beta_smooth,
                lambda_lb=self.lambda_lb,
            )
        elif self.head_type == "multiscale_linear":
            self.multiscale_linear_head = MultiScaleDirectLinearHead(
                d_model=self.d_model,
                horizon=self.horizon,
                n_quantiles=self.n_quantiles,
                scale_lengths=self.scale_lengths,
                router_hidden=self.router_hidden,
                d_har=self.d_har,
                d_regime=4,
                use_har_features=self.use_har_features,
                lambda_lb=self.lambda_lb,
            )
        elif self.head_type == "direct_iqf":
            self.direct_head = DirectIQFHead(
                d_in=self.d_repr,
                horizon=self.horizon,
                quantiles=self.quantiles,
                hidden_dim=self.direct_head_hidden,
                dropout=dropout,
                student_t_df=self.student_t_df,
                student_t_df_end=self.student_t_df_end,
                init_residual_scale=self.init_residual_scale,
                out_proj_init_std=self.out_proj_init_std,
            )
        elif self.head_type == "direct_htqf":
            self.direct_head = DirectHTQFHead(
                d_in=self.d_repr,
                horizon=self.horizon,
                quantiles=self.quantiles,
                hidden_dim=self.direct_head_hidden,
                dropout=dropout,
                htqf_a=self.htqf_a,
            )

        self.cs_block: SparseCrossSectionalBlock | None = (
            SparseCrossSectionalBlock(
                d_model=self.d_model,
                n_heads=n_heads,
                d_ff=2 * self.d_model,
                dropout=dropout,
                max_attn_k=self.cs_max_attn_k,
                use_asset_embeddings=self.cs_use_asset_embeddings,
                max_assets=self.cs_max_assets,
            )
            if self.use_cross_sectional_attn
            else None
        )

        use_legacy_scale_head = (
            self.use_horizon_scale_head
            and self.head_type in ("linear", "multiscale_linear")
            and self.scale_source == "gjr"
        )
        use_neural_scale_head = (
            self.use_horizon_scale_head
            and self.head_type in ("linear", "multiscale_linear", "direct_iqf", "direct_htqf")
            and not use_legacy_scale_head
        )
        self.horizon_scale_head: _HorizonScaleHead | None = (
            _HorizonScaleHead(
                horizon=self.horizon,
                scale_head_hidden=self.scale_head_hidden,
                max_log_scale=self.max_log_scale,
                vix_exo_idx=self.vix_exo_idx,
            )
            if use_legacy_scale_head
            else None
        )
        self.neural_horizon_scale_head: NeuralHorizonScaleHead | None = (
            NeuralHorizonScaleHead(
                horizon=self.horizon,
                hidden_dim=self.scale_head_hidden,
                max_log_scale=self.max_log_scale,
                vix_exo_idx=self.vix_exo_idx,
                endo_ret_idx=self.endo_ret_idx,
                scale_source=self.scale_source,
                scale_feature_mode=self.scale_feature_mode,
                d_enc=(self.d_repr if self.scale_use_enc_repr else 0),
                use_news_scale=self.use_news_scale,
            )
            if use_neural_scale_head
            else None
        )
        self.destat_proj: _DeStationaryRegimeProjector | None = (
            _DeStationaryRegimeProjector(
                n_patches=self.n_patches,
                d_model=self.d_model,
                destat_hidden=self.destat_hidden,
            )
            if self.use_destat_conditioning
            else None
        )

        h_steps = torch.arange(1, self.horizon + 1, dtype=torch.float32)
        self.register_buffer("_h_steps", h_steps.view(1, self.horizon, 1), persistent=False)
        self.register_buffer(
            "_sqrt_h_steps", h_steps.sqrt().view(1, self.horizon, 1), persistent=False
        )

    @property
    def exo_encoder(self) -> nn.Module | None:
        """Read-only alias for ``exo_embed`` without registering a duplicate submodule."""
        return self.exo_embed

    def _split_endo_target_and_aux(
        self,
        x_endo: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Split ``x_endo [B, L, d_endo]`` into patched target slice and optional aux exo slice."""
        if not self.endo_target_only_to_exo or self.d_endo <= 1:
            return x_endo, None
        r_idx = self.endo_ret_idx
        target = x_endo[:, :, r_idx : r_idx + 1]
        if r_idx == 0:
            aux = x_endo[:, :, 1:]
        elif r_idx == self.d_endo - 1:
            aux = x_endo[:, :, :r_idx]
        else:
            aux = torch.cat([x_endo[:, :, :r_idx], x_endo[:, :, r_idx + 1 :]], dim=-1)
        return target, aux

    def _encode_exogenous(
        self,
        bsz: int,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None = None,
        *,
        x_endo_aux: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        del x_text  # M3 text channels are routed through _encode_text and text_cross_attn.
        if self.mode == "M0":
            return None

        if x_endo_aux is not None:
            if self.d_exo > 0:
                if x_exo is None:
                    raise ValueError(f"x_exo is required when mode={self.mode!r}")
                assert x_exo.shape == (bsz, self.seq_len, self.d_exo), (
                    f"Expected x_exo shape {(bsz, self.seq_len, self.d_exo)}, got {tuple(x_exo.shape)}"
                )
                x_exo_enc = (
                    x_exo[:, :, list(self._exo_indices)]
                    if self._exo_indices is not None
                    else x_exo
                )
                exo_in = torch.cat(
                    [x_endo_aux, x_exo_enc.to(device=x_endo_aux.device, dtype=x_endo_aux.dtype)],
                    dim=-1,
                )
            else:
                exo_in = x_endo_aux
        else:
            if x_exo is None:
                raise ValueError(f"x_exo is required when mode={self.mode!r}")
            assert x_exo.shape == (bsz, self.seq_len, self.d_exo), (
                f"Expected x_exo shape {(bsz, self.seq_len, self.d_exo)}, got {tuple(x_exo.shape)}"
            )
            exo_in = (
                x_exo[:, :, list(self._exo_indices)]
                if self._exo_indices is not None
                else x_exo
            )

        assert exo_in.shape == (bsz, self.seq_len, self.eff_d_exo), (
            f"Expected effective x_exo shape {(bsz, self.seq_len, self.eff_d_exo)}, "
            f"got {tuple(exo_in.shape)}"
        )
        assert self.exo_embed is not None
        if self.use_exo_instance_norm:
            exo_stats = exo_in.float() if exo_in.dtype in (torch.float16, torch.bfloat16) else exo_in
            exo_mean = exo_stats.mean(dim=1, keepdim=True).detach().to(dtype=exo_in.dtype)
            exo_var = exo_stats.var(dim=1, unbiased=False, keepdim=True)
            exo_std = torch.sqrt(exo_var + 1e-5).detach().to(dtype=exo_in.dtype)
            exo_in = (exo_in - exo_mean) / exo_std
        if self.exo_embed_mode == "linear":
            v_num = self.exo_embed(exo_in.transpose(1, 2))  # [B, eff_d_exo, D]
        else:
            v_num = self.exo_embed(exo_in)  # [B, eff_d_exo + 3, D]
        v_num = self.embed_dropout(v_num)
        if self.var_gate_net is not None:
            gate = torch.sigmoid(self.var_gate_net(v_num))
            v_num = gate * v_num
        if self.training and self.variate_dropout > 0.0 and v_num.size(1) > 0:
            keep_prob = 1.0 - self.variate_dropout
            drop_mask = (
                torch.rand((v_num.size(0), v_num.size(1), 1), device=v_num.device) < keep_prob
            ).to(dtype=v_num.dtype) / keep_prob
            v_num = v_num * drop_mask
        return v_num

    def _encode_text(
        self,
        bsz: int,
        x_text: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.mode != "M3":
            return None, None
        if x_text is None:
            raise ValueError("x_text is required when mode='M3'")
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )
        assert self.text_embed is not None
        if self.d_text > 1:
            assert self.msg_vol_embed is not None
            v_sem = self.text_embed(x_text[:, :, :-1].transpose(1, 2))
            v_vol = self.msg_vol_embed(x_text[:, :, -1:].transpose(1, 2))
            v_txt = torch.cat([v_sem, v_vol], dim=1)
        else:
            v_txt = self.text_embed(x_text.transpose(1, 2))
        text_has_news = (x_text.abs().amax(dim=(1, 2)) > 0).view(bsz, 1, 1)
        return self.embed_dropout(v_txt), text_has_news

    def get_text_gate_values(self) -> dict[str, float]:
        """Return per-layer tanh(text_gate) values and mean_abs for mode='M3'."""
        if self.mode != "M3":
            return {}
        out: dict[str, float] = {}
        abs_vals: list[float] = []
        for idx, layer in enumerate(self.layers):
            gate_param = getattr(layer, "text_gate", None)
            if gate_param is None:
                continue
            val = float(torch.tanh(gate_param.detach()).item())
            out[f"layer_{idx}"] = val
            abs_vals.append(abs(val))
        if abs_vals:
            out["mean_abs"] = sum(abs_vals) / len(abs_vals)
        return out

    def _resolve_regime_stats(
        self,
        x_endo: torch.Tensor,
        revin_sigma: torch.Tensor | None,
        regime_stats: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return ``[B, 4]`` regime statistics, deriving a causal fallback if omitted."""
        bsz = x_endo.size(0)
        device = x_endo.device
        dtype = x_endo.dtype
        if regime_stats is not None:
            assert regime_stats.shape == (bsz, 4), (
                f"Expected regime_stats shape {(bsz, 4)}, got {tuple(regime_stats.shape)}"
            )
            return regime_stats.to(device=device, dtype=dtype)

        if revin_sigma is not None:
            assert revin_sigma.shape == (bsz,), (
                f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
            )
            sigma_val = revin_sigma.to(device=device, dtype=dtype).clamp_min(1e-6)
        else:
            sigma_val = x_endo[:, :, self.endo_ret_idx].std(dim=1, unbiased=False).clamp_min(1e-6)

        ln_sigma = torch.log(sigma_val)
        log_vol_ratio = torch.zeros_like(ln_sigma)
        r_last = x_endo[:, -1, self.endo_ret_idx]
        return torch.stack([ln_sigma, log_vol_ratio, r_last, r_last], dim=-1)

    def _encode_temporal_features(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None,
        regime_stats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[B, L, d_endo]`` into ``(enc_tokens [B, N_p+1, D], g_last [B, D])``."""
        bsz = x_endo.size(0)
        x_endo_patch, x_endo_aux = self._split_endo_target_and_aux(x_endo)
        if self.mode == "M2":
            if x_text is None:
                raise ValueError("x_text is required when mode='M2'")
            assert x_text.shape == (bsz, self.seq_len, self.d_text), (
                f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
            )
            patch_input = torch.cat(
                [x_endo_patch, x_text.to(device=x_endo.device, dtype=x_endo.dtype)], dim=-1
            )
        else:
            patch_input = x_endo_patch

        if self.patch_pad is not None:
            patch_input = self.patch_pad(patch_input.transpose(1, 2)).transpose(1, 2)

        patches = patch_input.unfold(
            dimension=1, size=self.patch_len, step=self.patch_stride
        )  # [B, N_p, C_patch, P]
        patches_flat = patches.reshape(
            bsz, self.n_patches, patch_input.size(-1) * self.patch_len
        )
        pos_emb = self.pos_emb.to(device=x_endo.device, dtype=x_endo.dtype)
        patch_emb = self.embed_dropout(self.patch_proj(patches_flat) + pos_emb)  # [B, N_p, D]
        g = self.global_token.expand(bsz, 1, self.d_model).to(dtype=x_endo.dtype)  # [B, 1, D]

        destat_tau: torch.Tensor | None = None
        destat_delta: torch.Tensor | None = None
        if self.destat_proj is not None:
            resolved_regime = self._resolve_regime_stats(x_endo, None, regime_stats)
            destat_tau, destat_delta, gamma_g, beta_g = self.destat_proj(resolved_regime)
            g = (1.0 + gamma_g.to(device=g.device, dtype=g.dtype)) * g + beta_g.to(
                device=g.device, dtype=g.dtype
            )

        v_exo = self._encode_exogenous(bsz, x_exo, x_text, x_endo_aux=x_endo_aux)
        v_txt, text_has_news = self._encode_text(bsz, x_text)
        for layer in self.layers:
            patch_emb, g = layer(
                patch_emb,
                g,
                v_exo,
                v_txt=v_txt,
                text_has_news=text_has_news,
                destat_tau=destat_tau,
                destat_delta=destat_delta,
            )

        enc_tokens = self.final_norm(torch.cat([patch_emb, g], dim=1))  # [B, N_p + 1, D]
        return enc_tokens, enc_tokens[:, -1, :]

    def _encode_representation(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        enc_tokens, _ = self._encode_temporal_features(
            x_endo, x_exo, x_text, regime_stats=regime_stats
        )
        return self.pool_tokens_to_repr(enc_tokens)

    def _resolve_htqf_anchors(
        self,
        *,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None,
        anchor_mu: torch.Tensor | None = None,
        anchor_sigma: torch.Tensor | None = None,
        anchor_u_init: torch.Tensor | None = None,
        anchor_v_init: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve HTQF anchor tensors ``(mu, sigma, u_init, v_init)`` from explicit args or fallbacks."""
        if anchor_mu is not None:
            a_mu = anchor_mu.to(device=device, dtype=dtype)
        elif revin_mu is not None:
            h_steps = self._h_steps.to(device=device, dtype=dtype).squeeze(-1)  # [1, H]
            a_mu = h_steps * revin_mu.to(device=device, dtype=dtype).view(bsz, 1)
        else:
            a_mu = torch.zeros((bsz, self.horizon), device=device, dtype=dtype)

        if anchor_sigma is not None:
            a_sig = anchor_sigma.to(device=device, dtype=dtype)
        elif gjr_cum_sigma is not None:
            a_sig = gjr_cum_sigma.to(device=device, dtype=dtype)
        elif revin_sigma is not None:
            sqrt_h = self._sqrt_h_steps.to(device=device, dtype=dtype).squeeze(-1)  # [1, H]
            a_sig = sqrt_h * revin_sigma.to(device=device, dtype=dtype).view(bsz, 1)
        else:
            sqrt_h = self._sqrt_h_steps.to(device=device, dtype=dtype).squeeze(-1)  # [1, H]
            a_sig = sqrt_h.expand(bsz, self.horizon)

        a_u = (
            anchor_u_init.to(device=device, dtype=dtype)
            if anchor_u_init is not None
            else torch.zeros((bsz, self.horizon), device=device, dtype=dtype)
        )
        a_v = (
            anchor_v_init.to(device=device, dtype=dtype)
            if anchor_v_init is not None
            else torch.zeros((bsz, self.horizon), device=device, dtype=dtype)
        )
        return a_mu, a_sig, a_u, a_v

    def _apply_cs_to_tokens(
        self,
        enc_tokens: torch.Tensor,
        g_last: torch.Tensor,
        panel_shape: tuple[int, int] | None,
        is_tradable: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cs_block is None or panel_shape is None:
            return enc_tokens, g_last
        b_dates, n_assets = panel_shape
        g_panel = self.cs_block(
            g_last.view(b_dates, n_assets, self.d_model), is_tradable=is_tradable
        )
        g_updated = g_panel.reshape(b_dates * n_assets, self.d_model)
        tokens_updated = torch.cat([enc_tokens[:, :-1, :], g_updated.unsqueeze(1)], dim=1)
        return tokens_updated, g_updated

    def _encode_pooled_iqf_summary(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None,
        *,
        resolved_regime: torch.Tensor,
        panel_shape: tuple[int, int] | None = None,
        is_tradable: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode ``[P^L_last, P^L_mean, G^L]`` into ``h_enc [B, d_model]``."""
        bsz = x_endo.size(0)
        enc_tokens, g_last = self._encode_temporal_features(
            x_endo, x_exo, x_text, regime_stats=resolved_regime
        )
        patches = enc_tokens[:, :-1, :]  # [B, N_p, D]
        if self.cs_block is not None and panel_shape is not None:
            b_dates, n_assets = panel_shape
            g_last = self.cs_block(
                g_last.view(b_dates, n_assets, self.d_model), is_tradable=is_tradable
            ).reshape(bsz, self.d_model)
        patches_last = patches[:, -1, :]  # [B, D]
        patches_mean = patches.mean(dim=1)  # [B, D]
        assert self.enc_pool_proj is not None
        h_enc = self.enc_pool_proj(
            torch.cat([patches_last, patches_mean, g_last], dim=-1)
        )  # [B, D]
        assert h_enc.shape == (bsz, self.d_model)
        return h_enc

    def _encode_multiscale_summaries(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None,
        *,
        resolved_regime: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
        is_tradable: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode nested trailing lookbacks ``scale_lengths`` into ``h_scales [B, M, d_model]``.

        Computes exogenous and text variate tokens ONCE on full ``seq_len`` and encodes each
        endogenous trailing window ``x_endo[:, -L_m:, :]`` through the shared backbone with
        per-scale causal regime isolation so ``d h^(L_m) / d x_endo[:, :-L_m, :] == 0`` identically.
        """
        del resolved_regime  # Per-scale destat uses x_m + raw regime_stats to isolate receptive fields.
        bsz = x_endo.size(0)
        if self.mode == "M2":
            if x_text is None:
                raise ValueError("x_text is required when mode='M2'")
            assert x_text.shape == (bsz, self.seq_len, self.d_text), (
                f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
            )

        x_endo_patch_full, x_endo_aux = self._split_endo_target_and_aux(x_endo)
        v_exo = self._encode_exogenous(bsz, x_exo, x_text, x_endo_aux=x_endo_aux)
        v_txt, text_has_news = self._encode_text(bsz, x_text)

        assert self.enc_pool_proj is not None and self.scale_emb is not None
        h_list: list[torch.Tensor] = []
        for m, s_len in enumerate(self.scale_lengths):
            x_m = x_endo[:, -s_len:, :]
            x_m_patch = x_endo_patch_full[:, -s_len:, :]
            if self.mode == "M2":
                assert x_text is not None
                patch_input_m = torch.cat(
                    [x_m_patch, x_text[:, -s_len:, :].to(device=x_endo.device, dtype=x_endo.dtype)],
                    dim=-1,
                )
            else:
                patch_input_m = x_m_patch

            n_p_m = (s_len - self.patch_len) // self.patch_stride + 1
            patches_uf = patch_input_m.unfold(
                dimension=1, size=self.patch_len, step=self.patch_stride
            )
            patches_flat = patches_uf.reshape(
                bsz, n_p_m, patch_input_m.size(-1) * self.patch_len
            )
            pos_emb_m = self.pos_emb[:, -n_p_m:, :].to(device=x_endo.device, dtype=x_endo.dtype)
            patch_emb_m = self.embed_dropout(self.patch_proj(patches_flat) + pos_emb_m)
            g_m = self.global_token.expand(bsz, 1, self.d_model).to(dtype=x_endo.dtype)

            destat_tau: torch.Tensor | None = None
            destat_delta_m: torch.Tensor | None = None
            if self.destat_proj is not None:
                reg_m = self._resolve_regime_stats(x_m, revin_sigma, regime_stats)
                destat_tau, destat_delta_full, gamma_g, beta_g = self.destat_proj(reg_m)
                destat_delta_m = destat_delta_full[:, :, -(n_p_m + 1) :]
                g_m = (1.0 + gamma_g.to(device=g_m.device, dtype=g_m.dtype)) * g_m + beta_g.to(
                    device=g_m.device, dtype=g_m.dtype
                )

            for layer in self.layers:
                patch_emb_m, g_m = layer(
                    patch_emb_m,
                    g_m,
                    v_exo,
                    v_txt=v_txt,
                    text_has_news=text_has_news,
                    destat_tau=destat_tau,
                    destat_delta=destat_delta_m,
                )

            enc_tokens_m = self.final_norm(torch.cat([patch_emb_m, g_m], dim=1))
            patches_m = enc_tokens_m[:, :-1, :]
            g_last_m = enc_tokens_m[:, -1, :]
            if self.cs_block is not None and panel_shape is not None:
                b_dates, n_assets = panel_shape
                g_last_m = self.cs_block(
                    g_last_m.view(b_dates, n_assets, self.d_model), is_tradable=is_tradable
                ).reshape(bsz, self.d_model)

            h_m = self.enc_pool_proj(
                torch.cat([patches_m[:, -1, :], patches_m.mean(dim=1), g_last_m], dim=-1)
            ) + self.scale_emb[m].to(device=x_endo.device, dtype=x_endo.dtype).unsqueeze(0)
            h_list.append(h_m)

        h_scales = torch.stack(h_list, dim=1)  # [B, M, D]
        assert h_scales.shape == (bsz, len(self.scale_lengths), self.d_model)
        return h_scales

    def compute_aux_loss(
        self,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute RG-ResMoE / Multi-Scale residual L2, horizon smoothness, and load-balancing auxiliary loss."""
        device = next(self.parameters()).device
        if self.head_type == "multiscale_lowrank_resmoe":
            if (
                self.multiscale_lowrank_head is None
                or self.multiscale_lowrank_head._last_r_eff is None
                or self.multiscale_lowrank_head._last_pi is None
            ):
                zero = torch.zeros((), device=device, dtype=torch.float32)
                return zero, {
                    "l_aux_total": 0.0,
                    "l_aux_res": 0.0,
                    "l_aux_lb": 0.0,
                    "l_aux_smooth": 0.0,
                }

            r_modes = self.multiscale_lowrank_head._last_r_eff  # [B, H, 4]
            pi = self.multiscale_lowrank_head._last_pi  # [B, M]
            panel_shape = self.multiscale_lowrank_head._last_panel_shape
            bsz = r_modes.size(0)
            n_scales = self.multiscale_lowrank_head.n_scales

            res_sq = (r_modes**2).mean(dim=(-2, -1))  # [B]
            if self.horizon >= 3:
                d2 = r_modes[:, 2:, :] - 2.0 * r_modes[:, 1:-1, :] + r_modes[:, :-2, :]
                smooth_sq = (d2**2).mean(dim=(-2, -1))  # [B]
            else:
                smooth_sq = torch.zeros_like(res_sq)

            if valid_mask is not None:
                if (panel_shape is not None and valid_mask.shape == panel_shape) or (
                    valid_mask.numel() == bsz and valid_mask.ndim in (1, 2)
                ):
                    mask_flat = valid_mask.to(device=r_modes.device, dtype=torch.bool).reshape(bsz)
                else:
                    raise ValueError(
                        f"Expected valid_mask shape {(bsz,)} or {panel_shape}, "
                        f"got {tuple(valid_mask.shape)}"
                    )
                if not bool(mask_flat.any()):
                    zero_tot = r_modes.sum() * 0.0 + pi.sum() * 0.0
                    return zero_tot, {
                        "l_aux_total": 0.0,
                        "l_aux_res": 0.0,
                        "l_aux_lb": 0.0,
                        "l_aux_smooth": 0.0,
                    }
                mask_f = mask_flat.to(dtype=r_modes.dtype)
                denom = mask_f.sum().clamp_min(1.0)
                res_l2 = (res_sq * mask_f).sum() / denom
                smooth_l2 = (smooth_sq * mask_f).sum() / denom
                pi_bar = (pi * mask_f.unsqueeze(-1)).sum(dim=0) / denom  # [M]
            else:
                res_l2 = res_sq.mean()
                smooth_l2 = smooth_sq.mean()
                pi_bar = pi.mean(dim=0)  # [M]

            lb_loss = float(n_scales) * (pi_bar**2).sum()
            total_aux = (
                self.multiscale_lowrank_head.alpha_res * res_l2
                + self.multiscale_lowrank_head.beta_smooth * smooth_l2
                + self.multiscale_lowrank_head.lambda_lb * lb_loss
            )
            return total_aux, {
                "l_aux_total": float(total_aux.detach().item()),
                "l_aux_res": float(res_l2.detach().item()),
                "l_aux_lb": float(lb_loss.detach().item()),
                "l_aux_smooth": float(smooth_l2.detach().item()),
            }

        if self.head_type == "multiscale_linear":
            if (
                self.multiscale_linear_head is None
                or self.multiscale_linear_head._last_pi is None
            ):
                zero = torch.zeros((), device=device, dtype=torch.float32)
                return zero, {
                    "l_aux_total": 0.0,
                    "l_aux_res": 0.0,
                    "l_aux_lb": 0.0,
                    "l_aux_smooth": 0.0,
                }

            pi = self.multiscale_linear_head._last_pi  # [B, M]
            panel_shape = self.multiscale_linear_head._last_panel_shape
            bsz = pi.size(0)
            n_scales = self.multiscale_linear_head.n_scales

            if valid_mask is not None:
                if (panel_shape is not None and valid_mask.shape == panel_shape) or (
                    valid_mask.numel() == bsz and valid_mask.ndim in (1, 2)
                ):
                    mask_flat = valid_mask.to(device=pi.device, dtype=torch.bool).reshape(bsz)
                else:
                    raise ValueError(
                        f"Expected valid_mask shape {(bsz,)} or {panel_shape}, "
                        f"got {tuple(valid_mask.shape)}"
                    )
                if not bool(mask_flat.any()):
                    zero_tot = pi.sum() * 0.0
                    return zero_tot, {
                        "l_aux_total": 0.0,
                        "l_aux_res": 0.0,
                        "l_aux_lb": 0.0,
                        "l_aux_smooth": 0.0,
                    }
                mask_f = mask_flat.to(dtype=pi.dtype)
                denom = mask_f.sum().clamp_min(1.0)
                pi_bar = (pi * mask_f.unsqueeze(-1)).sum(dim=0) / denom  # [M]
            else:
                pi_bar = pi.mean(dim=0)  # [M]

            lb_loss = float(n_scales) * (pi_bar**2).sum()
            total_aux = self.multiscale_linear_head.lambda_lb * lb_loss
            return total_aux, {
                "l_aux_total": float(total_aux.detach().item()),
                "l_aux_res": 0.0,
                "l_aux_lb": float(lb_loss.detach().item()),
                "l_aux_smooth": 0.0,
            }

        if self.head_type == "lowrank_resmoe":
            if (
                self.lowrank_head is None
                or self.lowrank_head._last_r_eff is None
                or self.lowrank_head._last_pi is None
            ):
                zero = torch.zeros((), device=device, dtype=torch.float32)
                return zero, {
                    "l_aux_total": 0.0,
                    "l_aux_res": 0.0,
                    "l_aux_lb": 0.0,
                    "l_aux_smooth": 0.0,
                }

            r_modes = self.lowrank_head._last_r_eff  # [B, H, 4]
            pi = self.lowrank_head._last_pi  # [B, K]
            panel_shape = self.lowrank_head._last_panel_shape
            bsz = r_modes.size(0)
            n_experts = self.lowrank_head.n_experts

            res_sq = (r_modes**2).mean(dim=(-2, -1))  # [B]
            if self.horizon >= 3:
                d2 = r_modes[:, 2:, :] - 2.0 * r_modes[:, 1:-1, :] + r_modes[:, :-2, :]
                smooth_sq = (d2**2).mean(dim=(-2, -1))  # [B]
            else:
                smooth_sq = torch.zeros_like(res_sq)

            if valid_mask is not None:
                if (panel_shape is not None and valid_mask.shape == panel_shape) or (
                    valid_mask.numel() == bsz and valid_mask.ndim in (1, 2)
                ):
                    mask_flat = valid_mask.to(device=r_modes.device, dtype=torch.bool).reshape(bsz)
                else:
                    raise ValueError(
                        f"Expected valid_mask shape {(bsz,)} or {panel_shape}, "
                        f"got {tuple(valid_mask.shape)}"
                    )
                if not bool(mask_flat.any()):
                    zero_tot = r_modes.sum() * 0.0 + pi.sum() * 0.0
                    return zero_tot, {
                        "l_aux_total": 0.0,
                        "l_aux_res": 0.0,
                        "l_aux_lb": 0.0,
                        "l_aux_smooth": 0.0,
                    }
                mask_f = mask_flat.to(dtype=r_modes.dtype)
                denom = mask_f.sum().clamp_min(1.0)
                res_l2 = (res_sq * mask_f).sum() / denom
                smooth_l2 = (smooth_sq * mask_f).sum() / denom
                pi_bar = (pi * mask_f.unsqueeze(-1)).sum(dim=0) / denom  # [K]
            else:
                res_l2 = res_sq.mean()
                smooth_l2 = smooth_sq.mean()
                pi_bar = pi.mean(dim=0)  # [K]

            lb_loss = ((pi_bar - (1.0 / float(n_experts))) ** 2).sum()
            total_aux = (
                self.lowrank_head.alpha_res * res_l2
                + self.lowrank_head.beta_smooth * smooth_l2
                + self.lowrank_head.lambda_lb * lb_loss
            )
            return total_aux, {
                "l_aux_total": float(total_aux.detach().item()),
                "l_aux_res": float(res_l2.detach().item()),
                "l_aux_lb": float(lb_loss.detach().item()),
                "l_aux_smooth": float(smooth_l2.detach().item()),
            }

        if (
            self.head_type != "iqf_resmoe"
            or self.iqf_head is None
            or self.iqf_head._last_r_eff is None
            or self.iqf_head._last_pi is None
        ):
            zero = torch.zeros((), device=device, dtype=torch.float32)
            return zero, {"l_aux_total": 0.0, "l_aux_res": 0.0, "l_aux_lb": 0.0}

        r_eff = self.iqf_head._last_r_eff  # [B, H, Q]
        pi = self.iqf_head._last_pi  # [B, K]
        panel_shape = self.iqf_head._last_panel_shape
        bsz = r_eff.size(0)
        n_experts = self.iqf_head.n_experts

        res_sq = (r_eff ** 2).mean(dim=(-2, -1))  # [B]
        if valid_mask is not None:
            if (panel_shape is not None and valid_mask.shape == panel_shape) or (
                valid_mask.numel() == bsz and valid_mask.ndim in (1, 2)
            ):
                mask_flat = valid_mask.to(device=r_eff.device, dtype=torch.bool).reshape(bsz)
            else:
                raise ValueError(
                    f"Expected valid_mask shape {(bsz,)} or {panel_shape}, "
                    f"got {tuple(valid_mask.shape)}"
                )
            if not bool(mask_flat.any()):
                zero_res = r_eff.sum() * 0.0
                zero_lb = pi.sum() * 0.0
                zero_tot = zero_res + zero_lb
                return zero_tot, {"l_aux_total": 0.0, "l_aux_res": 0.0, "l_aux_lb": 0.0}
            mask_f = mask_flat.to(dtype=r_eff.dtype)
            denom = mask_f.sum().clamp_min(1.0)
            res_l2 = (res_sq * mask_f).sum() / denom
            pi_bar = (pi * mask_f.unsqueeze(-1)).sum(dim=0) / denom  # [K]
        else:
            res_l2 = res_sq.mean()
            pi_bar = pi.mean(dim=0)  # [K]

        lb_loss = ((pi_bar - (1.0 / float(n_experts))) ** 2).sum()
        total_aux = self.iqf_head.alpha_res * res_l2 + self.iqf_head.lambda_lb * lb_loss
        metrics = {
            "l_aux_total": float(total_aux.detach().item()),
            "l_aux_res": float(res_l2.detach().item()),
            "l_aux_lb": float(lb_loss.detach().item()),
        }
        return total_aux, metrics

    def get_head_diagnostics(self) -> dict[str, float]:
        """Inspect residual magnitudes, output-bias norm, and routing entropy on the active head."""
        active_head: nn.Module | None
        if self.head_type == "lowrank_resmoe":
            active_head = self.lowrank_head
        elif self.head_type == "multiscale_lowrank_resmoe":
            active_head = self.multiscale_lowrank_head
        elif self.head_type == "multiscale_linear":
            active_head = self.multiscale_linear_head
        elif self.head_type == "iqf_resmoe":
            active_head = self.iqf_head
        elif self.head_type == "htqf_residual":
            active_head = self.htqf_head
        else:
            return {}

        if active_head is None:
            return {}

        diag: dict[str, float] = {}
        last_r = getattr(active_head, "_last_r_eff", None)
        if isinstance(last_r, torch.Tensor) and last_r.numel() > 0:
            r_det = last_r.detach().float()
            diag["r_eff_mean_abs"] = float(r_det.abs().mean().item())
            diag["r_eff_l2"] = float(torch.sqrt((r_det**2).mean()).item())

        fc_out_biases = [
            mod.bias.detach().float().reshape(-1)
            for name, mod in active_head.named_modules()
            if isinstance(mod, nn.Linear)
            and (name == "fc_out" or name.endswith(".fc_out"))
            and mod.bias is not None
        ]
        diag["fc_out_bias_norm"] = (
            float(torch.linalg.vector_norm(torch.cat(fc_out_biases)).item())
            if fc_out_biases
            else 0.0
        )

        last_pi = getattr(active_head, "_last_pi", None)
        if isinstance(last_pi, torch.Tensor) and last_pi.numel() > 0:
            pi_det = last_pi.detach().float()  # [B, K] or [B, M]
            pi_safe = pi_det.clamp_min(0.0)
            entropy = -(pi_safe * torch.log(pi_safe + 1e-12)).sum(dim=-1).mean()
            diag["router_entropy"] = float(entropy.item())
            pi_mean = pi_safe.mean(dim=0)
            if self.head_type in ("multiscale_lowrank_resmoe", "multiscale_linear"):
                pi_std = pi_safe.std(dim=0, unbiased=False)
                for idx, s_len in enumerate(self.scale_lengths):
                    if idx < pi_mean.numel():
                        diag[f"pi_mean_scale_{s_len}"] = float(pi_mean[idx].item())
                        diag[f"pi_std_scale_{s_len}"] = float(pi_std[idx].item())
            else:
                for k in range(pi_mean.numel()):
                    diag[f"pi_mean_expert_{k}"] = float(pi_mean[k].item())

        return diag

    def _slide_endo_window(self, cur_endo: torch.Tensor, pred_median: torch.Tensor) -> torch.Tensor:
        """Slide endogenous lookback by 1 bar, feeding pred_median into endo_ret_idx."""
        bsz = cur_endo.size(0)
        median_col = pred_median.to(device=cur_endo.device, dtype=cur_endo.dtype).view(bsz, 1, 1)
        if self.d_endo == 1:
            next_bar = median_col
        else:
            parts: list[torch.Tensor] = []
            if self.endo_ret_idx > 0:
                parts.append(cur_endo[:, -1:, : self.endo_ret_idx])
            parts.append(median_col)
            if self.endo_ret_idx + 1 < self.d_endo:
                parts.append(cur_endo[:, -1:, self.endo_ret_idx + 1 :])
            next_bar = torch.cat(parts, dim=-1)
        return torch.cat([cur_endo[:, 1:, :], next_bar], dim=1)

    def _prepare_linear_har_input(
        self,
        har_features: torch.Tensor | None,
        *,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Sanitize and clamp optional HAR features to ``[-10, 10]`` for linear-head projection."""
        if har_features is None:
            return torch.zeros(bsz, self.d_har, device=device, dtype=dtype)
        assert har_features.shape == (bsz, self.d_har), (
            f"Expected har_features shape {(bsz, self.d_har)}, got {tuple(har_features.shape)}"
        )
        return torch.nan_to_num(
            har_features.to(device=device, dtype=dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(-10.0, 10.0)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        *,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        har_features: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
        is_tradable: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return standardized unsorted quantile predictions ``q_tilde`` of shape ``[B, H, Q]``."""
        assert x_endo.ndim == 3, f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}"
        bsz, seq_len, d_endo = x_endo.shape
        assert seq_len == self.seq_len and d_endo == self.d_endo, (
            f"Expected x_endo [B, {self.seq_len}, {self.d_endo}], got {tuple(x_endo.shape)}"
        )
        resolved_regime = self._resolve_regime_stats(x_endo, revin_sigma, regime_stats)

        if self.head_type == "multiscale_lowrank_resmoe":
            h_scales = self._encode_multiscale_summaries(
                x_endo,
                x_exo,
                x_text,
                resolved_regime=resolved_regime,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
                panel_shape=panel_shape,
                is_tradable=is_tradable,
            )
            a_mu, a_sig, _, _ = self._resolve_htqf_anchors(
                bsz=bsz,
                device=x_endo.device,
                dtype=x_endo.dtype,
                revin_mu=None,
                revin_sigma=revin_sigma,
                gjr_cum_sigma=gjr_cum_sigma,
            )
            assert self.multiscale_lowrank_head is not None
            return self.multiscale_lowrank_head(
                h_scales,
                anchor_mu=a_mu,
                anchor_sigma=a_sig,
                regime_stats=resolved_regime,
                har_features=har_features,
                panel_shape=panel_shape,
            )

        if self.head_type == "multiscale_linear":
            h_scales = self._encode_multiscale_summaries(
                x_endo,
                x_exo,
                x_text,
                resolved_regime=resolved_regime,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
                panel_shape=panel_shape,
                is_tradable=is_tradable,
            )
            assert self.multiscale_linear_head is not None
            raw_ms = self.multiscale_linear_head(
                h_scales,
                regime_stats=resolved_regime,
                har_features=har_features,
                panel_shape=panel_shape,
            )
            if self.linear_har_proj is not None:
                har_in = self._prepare_linear_har_input(
                    har_features, bsz=bsz, device=raw_ms.device, dtype=raw_ms.dtype
                )
                raw_ms = raw_ms + self.linear_har_proj(har_in).reshape(
                    bsz, self.horizon, self.n_quantiles
                )
            return (
                _apply_softplus_monotonicity(raw_ms)
                if self.monotonicity_mode == "softplus"
                else raw_ms
            )

        if self.head_type in ("iqf_resmoe", "lowrank_resmoe"):
            h_enc = self._encode_pooled_iqf_summary(
                x_endo,
                x_exo,
                x_text,
                resolved_regime=resolved_regime,
                panel_shape=panel_shape,
                is_tradable=is_tradable,
            )
            a_mu, a_sig, _, _ = self._resolve_htqf_anchors(
                bsz=bsz,
                device=x_endo.device,
                dtype=x_endo.dtype,
                revin_mu=None,
                revin_sigma=revin_sigma,
                gjr_cum_sigma=gjr_cum_sigma,
            )
            if self.head_type == "lowrank_resmoe":
                assert self.lowrank_head is not None
                return self.lowrank_head(
                    h_enc,
                    anchor_mu=a_mu,
                    anchor_sigma=a_sig,
                    regime_stats=resolved_regime,
                    panel_shape=panel_shape,
                )
            assert self.iqf_head is not None
            return self.iqf_head(
                h_enc,
                anchor_mu=a_mu,
                anchor_sigma=a_sig,
                regime_stats=resolved_regime,
                panel_shape=panel_shape,
            )

        if self.head_type == "htqf_residual":
            _, g_last = self._encode_temporal_features(
                x_endo, x_exo, x_text, regime_stats=resolved_regime
            )
            if self.cs_block is not None and panel_shape is not None:
                b_dates, n_assets = panel_shape
                g_last = self.cs_block(
                    g_last.view(b_dates, n_assets, self.d_model), is_tradable=is_tradable
                ).reshape(bsz, self.d_model)
            a_mu, a_sig, a_u, a_v = self._resolve_htqf_anchors(
                bsz=bsz,
                device=x_endo.device,
                dtype=x_endo.dtype,
                revin_mu=None,
                revin_sigma=revin_sigma,
                gjr_cum_sigma=gjr_cum_sigma,
            )
            assert self.htqf_head is not None
            return self.htqf_head(
                g_last,
                anchor_mu=a_mu,
                anchor_sigma=a_sig,
                anchor_u_init=a_u,
                anchor_v_init=a_v,
                regime_stats=resolved_regime,
            )

        if self.head_type in ("direct_iqf", "direct_htqf"):
            enc_tokens, g_last = self._encode_temporal_features(
                x_endo, x_exo, x_text, regime_stats=resolved_regime
            )
            enc_tokens, _ = self._apply_cs_to_tokens(enc_tokens, g_last, panel_shape, is_tradable)
            flat_repr = self.pool_tokens_to_repr(enc_tokens)
            assert self.direct_head is not None
            return self.direct_head(flat_repr, regime_stats=resolved_regime)

        assert self.head is not None
        if self.decoding_mode == "direct":
            enc_tokens, g_last = self._encode_temporal_features(
                x_endo, x_exo, x_text, regime_stats=resolved_regime
            )
            enc_tokens, _ = self._apply_cs_to_tokens(enc_tokens, g_last, panel_shape, is_tradable)
            flat_repr = self.pool_tokens_to_repr(enc_tokens)
            raw = self.head(flat_repr).reshape(bsz, self.horizon, self.n_quantiles)  # [B, H, Q]
            if self.linear_har_proj is not None:
                har_in = self._prepare_linear_har_input(
                    har_features, bsz=bsz, device=flat_repr.device, dtype=flat_repr.dtype
                )
                raw = raw + self.linear_har_proj(har_in).reshape(
                    bsz, self.horizon, self.n_quantiles
                )
            return (
                _apply_softplus_monotonicity(raw)
                if self.monotonicity_mode == "softplus"
                else raw
            )

        har_delta: torch.Tensor | None = None
        if self.linear_har_proj is not None:
            har_in = self._prepare_linear_har_input(
                har_features, bsz=bsz, device=x_endo.device, dtype=x_endo.dtype
            )
            har_delta = self.linear_har_proj(har_in).reshape(bsz, 1, self.n_quantiles)

        cur_endo = x_endo
        cur_exo = x_exo
        cur_text = x_text
        cum_q: torch.Tensor | None = None
        cum_steps: list[torch.Tensor] = []
        for step in range(self.horizon):
            enc_tokens, g_last = self._encode_temporal_features(
                cur_endo, cur_exo, cur_text, regime_stats=resolved_regime
            )
            enc_tokens, _ = self._apply_cs_to_tokens(enc_tokens, g_last, panel_shape, is_tradable)
            flat_repr = self.pool_tokens_to_repr(enc_tokens)
            raw_step = self.head(flat_repr).reshape(bsz, 1, self.n_quantiles)
            if har_delta is not None:
                raw_step = raw_step + har_delta.to(device=raw_step.device, dtype=raw_step.dtype)
            raw_step = 15.0 * torch.tanh(raw_step / 15.0)
            step_q = (
                _apply_softplus_monotonicity(raw_step)
                if self.monotonicity_mode == "softplus"
                else raw_step
            )
            cum_q = step_q if cum_q is None else (cum_q + step_q)
            cum_steps.append(cum_q)

            if step + 1 < self.horizon:
                pred_median = self.rollout_step_clip * torch.tanh(
                    step_q[:, 0, self._median_idx] / self.rollout_step_clip
                )
                cur_endo = self._slide_endo_window(cur_endo, pred_median)
                if cur_exo is not None:
                    cur_exo = torch.cat([cur_exo[:, 1:, :], cur_exo[:, -1:, :]], dim=1)
                if cur_text is not None:
                    cur_text = torch.cat([cur_text[:, 1:, :], cur_text[:, -1:, :]], dim=1)
        return torch.cat(cum_steps, dim=1)  # [B, H, Q]

    def _forward_impl(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        *,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        har_features: torch.Tensor | None = None,
        anchor_mu: torch.Tensor | None = None,
        anchor_sigma: torch.Tensor | None = None,
        anchor_u_init: torch.Tensor | None = None,
        anchor_v_init: torch.Tensor | None = None,
        anchor_gjr_mu: torch.Tensor | None = None,
        anchor_z_q: torch.Tensor | None = None,
        panel_shape: tuple[int, int] | None = None,
        is_tradable: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (revin_mu is None) != (revin_sigma is None):
            raise ValueError("revin_mu and revin_sigma must both be provided or both be None")
        assert x_endo.ndim == 3, f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}"
        bsz, seq_len, d_endo = x_endo.shape
        assert seq_len == self.seq_len and d_endo == self.d_endo, (
            f"Expected x_endo [B, {self.seq_len}, {self.d_endo}], got {tuple(x_endo.shape)}"
        )
        if revin_mu is not None and revin_sigma is not None:
            assert revin_mu.shape == (bsz,), (
                f"Expected revin_mu shape ({bsz},), got {tuple(revin_mu.shape)}"
            )
            assert revin_sigma.shape == (bsz,), (
                f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
            )
        if gjr_cum_sigma is not None:
            assert gjr_cum_sigma.shape == (bsz, self.horizon), (
                f"Expected gjr_cum_sigma shape {(bsz, self.horizon)}, "
                f"got {tuple(gjr_cum_sigma.shape)}"
            )

        resolved_regime = self._resolve_regime_stats(x_endo, revin_sigma, regime_stats)

        if self.head_type == "multiscale_lowrank_resmoe":
            h_scales = self._encode_multiscale_summaries(
                x_endo,
                x_exo,
                x_text,
                resolved_regime=resolved_regime,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
                panel_shape=panel_shape,
                is_tradable=is_tradable,
            )
            eff_anchor_mu = anchor_gjr_mu if anchor_gjr_mu is not None else anchor_mu
            eff_anchor_sigma = (
                gjr_cum_sigma
                if (anchor_gjr_mu is not None and gjr_cum_sigma is not None)
                else anchor_sigma
            )
            a_mu, a_sig, _, _ = self._resolve_htqf_anchors(
                bsz=bsz,
                device=x_endo.device,
                dtype=x_endo.dtype,
                revin_mu=revin_mu,
                revin_sigma=revin_sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                anchor_mu=eff_anchor_mu,
                anchor_sigma=eff_anchor_sigma,
            )
            assert self.multiscale_lowrank_head is not None
            q_hat = self.multiscale_lowrank_head(
                h_scales,
                anchor_mu=a_mu,
                anchor_sigma=a_sig,
                regime_stats=resolved_regime,
                har_features=har_features,
                anchor_z_q=anchor_z_q,
                panel_shape=panel_shape,
            )
            assert q_hat.shape == (bsz, self.horizon, self.n_quantiles)
            return q_hat

        if self.head_type in ("iqf_resmoe", "lowrank_resmoe"):
            h_enc = self._encode_pooled_iqf_summary(
                x_endo,
                x_exo,
                x_text,
                resolved_regime=resolved_regime,
                panel_shape=panel_shape,
                is_tradable=is_tradable,
            )
            eff_anchor_mu = anchor_gjr_mu if anchor_gjr_mu is not None else anchor_mu
            eff_anchor_sigma = (
                gjr_cum_sigma
                if (anchor_gjr_mu is not None and gjr_cum_sigma is not None)
                else anchor_sigma
            )
            a_mu, a_sig, _, _ = self._resolve_htqf_anchors(
                bsz=bsz,
                device=x_endo.device,
                dtype=x_endo.dtype,
                revin_mu=revin_mu,
                revin_sigma=revin_sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                anchor_mu=eff_anchor_mu,
                anchor_sigma=eff_anchor_sigma,
            )
            if self.head_type == "lowrank_resmoe":
                assert self.lowrank_head is not None
                q_hat = self.lowrank_head(
                    h_enc,
                    anchor_mu=a_mu,
                    anchor_sigma=a_sig,
                    regime_stats=resolved_regime,
                    har_features=har_features,
                    anchor_z_q=anchor_z_q,
                    panel_shape=panel_shape,
                )
            else:
                assert self.iqf_head is not None
                q_hat = self.iqf_head(
                    h_enc,
                    anchor_mu=a_mu,
                    anchor_sigma=a_sig,
                    regime_stats=resolved_regime,
                    har_features=har_features,
                    anchor_z_q=anchor_z_q,
                    panel_shape=panel_shape,
                )
            assert q_hat.shape == (bsz, self.horizon, self.n_quantiles)
            return q_hat

        if self.head_type == "htqf_residual":
            _, g_last = self._encode_temporal_features(
                x_endo, x_exo, x_text, regime_stats=resolved_regime
            )
            if self.cs_block is not None and panel_shape is not None:
                b_dates, n_assets = panel_shape
                g_last = self.cs_block(
                    g_last.view(b_dates, n_assets, self.d_model), is_tradable=is_tradable
                ).reshape(bsz, self.d_model)
            a_mu, a_sig, a_u, a_v = self._resolve_htqf_anchors(
                bsz=bsz,
                device=x_endo.device,
                dtype=x_endo.dtype,
                revin_mu=revin_mu,
                revin_sigma=revin_sigma,
                gjr_cum_sigma=gjr_cum_sigma,
                anchor_mu=anchor_mu,
                anchor_sigma=anchor_sigma,
                anchor_u_init=anchor_u_init,
                anchor_v_init=anchor_v_init,
            )
            assert self.htqf_head is not None
            # HTQFResidualHead outputs target-return quantiles directly and is strictly monotone.
            q_hat = self.htqf_head(
                g_last,
                anchor_mu=a_mu,
                anchor_sigma=a_sig,
                anchor_u_init=a_u,
                anchor_v_init=a_v,
                regime_stats=resolved_regime,
                har_features=har_features,
            )
            assert q_hat.shape == (bsz, self.horizon, self.n_quantiles)
            return q_hat

        scale_h_enc: torch.Tensor | None = None
        if self.scale_use_enc_repr and self.head_type in ("direct_iqf", "direct_htqf"):
            scale_h_enc = self._encode_representation(
                x_endo, x_exo, x_text, regime_stats=resolved_regime
            )
            q_tilde = self.project_repr_to_standardized_quantiles(
                scale_h_enc, regime_stats=resolved_regime
            )
        else:
            q_tilde = self._forward_raw(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                gjr_cum_sigma=gjr_cum_sigma,
                regime_stats=(
                    regime_stats if self.head_type == "multiscale_linear" else resolved_regime
                ),
                har_features=har_features,
                revin_sigma=revin_sigma,
                panel_shape=panel_shape,
                is_tradable=is_tradable,
            )
        return self.denormalize_standardized(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=resolved_regime,
            apply_eval_sort=True,
            h_enc=scale_h_enc,
            news_scale_feats=news_scale_feats,
        )

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, N_p + 1, d_model]`` patch+global tokens."""
        assert x_endo.ndim == 3, f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}"
        bsz, seq_len, d_endo = x_endo.shape
        assert seq_len == self.seq_len and d_endo == self.d_endo, (
            f"Expected x_endo [B, {self.seq_len}, {self.d_endo}], got {tuple(x_endo.shape)}"
        )
        resolved_regime = self._resolve_regime_stats(x_endo, revin_sigma, regime_stats)
        enc_tokens, _ = self._encode_temporal_features(
            x_endo, x_exo, None, regime_stats=resolved_regime
        )
        assert enc_tokens.shape == (bsz, self.n_patches + 1, self.d_token)
        return enc_tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, N_p + 1, d_model]`` tokens to ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_patches + 1, self.d_token), (
            f"Expected tokens [B, {self.n_patches + 1}, {self.d_token}], got {tuple(tokens.shape)}"
        )
        if self.pool_mode == "mean_last":
            pooled = torch.cat([tokens.mean(dim=1), tokens[:, -1, :]], dim=-1)
            assert pooled.shape == (tokens.size(0), self.d_repr)
            return pooled
        return tokens.reshape(tokens.size(0), self.d_repr)

    def encode_repr(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, (N_p + 1) * d_model]`` representation."""
        tokens = self.encode_tokens(
            x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=regime_stats
        )
        return self.pool_tokens_to_repr(tokens)

    def project_repr_to_standardized_quantiles(
        self,
        h_repr: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``h_repr [B, d_repr]`` to standardized quantiles ``q_tilde [B, H, Q]``."""
        assert h_repr.ndim == 2 and h_repr.size(1) == self.d_repr, (
            f"Expected h_repr [B, {self.d_repr}], got {tuple(h_repr.shape)}"
        )
        bsz = h_repr.size(0)
        if self.direct_head is not None:
            out = self.direct_head(h_repr, regime_stats=regime_stats)
            assert out.shape == (bsz, self.horizon, self.n_quantiles)
            return out
        if self.head is not None and self.decoding_mode == "direct":
            raw = self.head(h_repr).reshape(bsz, self.horizon, self.n_quantiles)
            return (
                _apply_softplus_monotonicity(raw)
                if self.monotonicity_mode == "softplus"
                else raw
            )
        raise RuntimeError(
            f"project_repr_to_standardized_quantiles requires direct head_type in "
            f"('linear', 'direct_iqf', 'direct_htqf'), got head_type={self.head_type!r}, "
            f"decoding_mode={self.decoding_mode!r}"
        )

    def forward_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return unsorted standardized quantile predictions ``q_tilde [B, H, Q]``."""
        if (
            self.head_type in ("direct_iqf", "direct_htqf")
            or (
                self.head_type == "linear"
                and self.decoding_mode == "direct"
                and self.linear_har_proj is None
                and self.mode in ("M0", "M1")
            )
        ):
            resolved_regime = self._resolve_regime_stats(x_endo, revin_sigma, regime_stats)
            h_repr = self.encode_repr(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
            )
            return self.project_repr_to_standardized_quantiles(h_repr, regime_stats=resolved_regime)
        return self._forward_raw(
            x_endo,
            x_exo=x_exo,
            revin_sigma=revin_sigma,
            regime_stats=regime_stats,
        )

    def denormalize_standardized(
        self,
        q_tilde: torch.Tensor,
        *,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        apply_eval_sort: bool = True,
        h_enc: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Denormalize standardized quantiles ``q_tilde [B, H, Q]`` into return units."""
        if (revin_mu is None) != (revin_sigma is None):
            raise ValueError("revin_mu and revin_sigma must both be provided or both be None")
        bsz = q_tilde.size(0)
        assert q_tilde.shape == (bsz, self.horizon, self.n_quantiles), (
            f"Expected q_tilde shape {(bsz, self.horizon, self.n_quantiles)}, "
            f"got {tuple(q_tilde.shape)}"
        )

        if revin_mu is not None and revin_sigma is not None:
            assert revin_mu.shape == (bsz,), (
                f"Expected revin_mu shape ({bsz},), got {tuple(revin_mu.shape)}"
            )
            assert revin_sigma.shape == (bsz,), (
                f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
            )
            mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
            h_steps = self._h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype)
            if self.neural_horizon_scale_head is not None:
                scale_2d = self.neural_horizon_scale_head(
                    x_endo=x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    gjr_cum_sigma=gjr_cum_sigma,
                    regime_stats=regime_stats,
                    h_enc=h_enc,
                    news_scale_feats=news_scale_feats,
                )
                base_scale = scale_2d.to(device=q_tilde.device, dtype=q_tilde.dtype).unsqueeze(-1)
            else:
                sigma = revin_sigma.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
                if self.scale_source == "gjr" and gjr_cum_sigma is not None:
                    assert gjr_cum_sigma.shape == (bsz, self.horizon), (
                        f"Expected gjr_cum_sigma shape {(bsz, self.horizon)}, "
                        f"got {tuple(gjr_cum_sigma.shape)}"
                    )
                    base_scale = gjr_cum_sigma.to(
                        device=q_tilde.device, dtype=q_tilde.dtype
                    ).unsqueeze(-1)
                else:
                    sqrt_h = self._sqrt_h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype)
                    base_scale = sqrt_h * sigma
                if self.horizon_scale_head is not None:
                    resolved_regime = self._resolve_regime_stats(x_endo, revin_sigma, regime_stats)
                    log_mult = self.horizon_scale_head(
                        resolved_regime.to(device=q_tilde.device, dtype=q_tilde.dtype),
                        x_exo,
                    )
                    base_scale = base_scale * torch.exp(log_mult)
            q_hat = h_steps * mu + base_scale * q_tilde  # [B, H, Q]
        else:
            q_hat = q_tilde

        if (
            apply_eval_sort
            and not self.training
            and self.head_type not in ("direct_iqf", "direct_htqf")
        ):
            if self.monotonicity_mode == "chernozhukov":
                q_hat = torch.sort(q_hat, dim=-1).values
            elif self.monotonicity_mode == "pava":
                q_hat = pava_isotonic_projection(q_hat)

        assert q_hat.shape == (bsz, self.horizon, self.n_quantiles)
        return q_hat

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        *,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        har_features: torch.Tensor | None = None,
        anchor_mu: torch.Tensor | None = None,
        anchor_sigma: torch.Tensor | None = None,
        anchor_u_init: torch.Tensor | None = None,
        anchor_v_init: torch.Tensor | None = None,
        anchor_gjr_mu: torch.Tensor | None = None,
        anchor_z_q: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] -> [B, H, Q]."""
        return self._forward_impl(
            x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            har_features=har_features,
            anchor_mu=anchor_mu,
            anchor_sigma=anchor_sigma,
            anchor_u_init=anchor_u_init,
            anchor_v_init=anchor_v_init,
            anchor_gjr_mu=anchor_gjr_mu,
            anchor_z_q=anchor_z_q,
            news_scale_feats=news_scale_feats,
        )

    def forward_panel(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        *,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        har_features: torch.Tensor | None = None,
        anchor_mu: torch.Tensor | None = None,
        anchor_sigma: torch.Tensor | None = None,
        anchor_u_init: torch.Tensor | None = None,
        anchor_v_init: torch.Tensor | None = None,
        anchor_gjr_mu: torch.Tensor | None = None,
        anchor_z_q: torch.Tensor | None = None,
        is_tradable: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        assert x_endo.ndim == 4, (
            f"Expected x_endo [B_dates, N, L, d_endo], got {tuple(x_endo.shape)}"
        )
        b_dates, n_assets, seq_len, d_endo = x_endo.shape
        flat_b = b_dates * n_assets

        x_endo_flat = x_endo.reshape(flat_b, seq_len, d_endo)
        if x_exo is not None:
            assert x_exo.ndim == 4 and x_exo.shape[:2] == (b_dates, n_assets), (
                f"Expected x_exo [B_dates, N, L, d_exo], got {tuple(x_exo.shape)}"
            )
            x_exo_flat: torch.Tensor | None = x_exo.reshape(flat_b, x_exo.size(2), x_exo.size(3))
        else:
            x_exo_flat = None

        if x_text is not None:
            assert x_text.ndim == 4 and x_text.shape[:2] == (b_dates, n_assets), (
                f"Expected x_text [B_dates, N, L, d_text], got {tuple(x_text.shape)}"
            )
            x_text_flat: torch.Tensor | None = x_text.reshape(
                flat_b, x_text.size(2), x_text.size(3)
            )
        else:
            x_text_flat = None

        if revin_mu is not None:
            assert revin_mu.shape == (b_dates, n_assets), (
                f"Expected revin_mu {(b_dates, n_assets)}, got {tuple(revin_mu.shape)}"
            )
            mu_flat: torch.Tensor | None = revin_mu.reshape(flat_b)
        else:
            mu_flat = None

        if revin_sigma is not None:
            assert revin_sigma.shape == (b_dates, n_assets), (
                f"Expected revin_sigma {(b_dates, n_assets)}, got {tuple(revin_sigma.shape)}"
            )
            sigma_flat: torch.Tensor | None = revin_sigma.reshape(flat_b)
        else:
            sigma_flat = None

        if gjr_cum_sigma is not None:
            assert gjr_cum_sigma.shape == (b_dates, n_assets, self.horizon), (
                f"Expected gjr_cum_sigma {(b_dates, n_assets, self.horizon)}, "
                f"got {tuple(gjr_cum_sigma.shape)}"
            )
            gjr_flat: torch.Tensor | None = gjr_cum_sigma.reshape(flat_b, self.horizon)
        else:
            gjr_flat = None

        if regime_stats is not None:
            assert regime_stats.shape == (b_dates, n_assets, 4), (
                f"Expected regime_stats {(b_dates, n_assets, 4)}, got {tuple(regime_stats.shape)}"
            )
            regime_flat: torch.Tensor | None = regime_stats.reshape(flat_b, 4)
        else:
            regime_flat = None

        if har_features is not None:
            assert har_features.shape == (b_dates, n_assets, self.d_har), (
                f"Expected har_features {(b_dates, n_assets, self.d_har)}, "
                f"got {tuple(har_features.shape)}"
            )
            har_flat: torch.Tensor | None = har_features.reshape(flat_b, self.d_har)
        else:
            har_flat = None

        anchor_mu_flat = _flatten_panel_anchor(
            anchor_mu, b_dates, n_assets, self.horizon, "anchor_mu"
        )
        anchor_sigma_flat = _flatten_panel_anchor(
            anchor_sigma, b_dates, n_assets, self.horizon, "anchor_sigma"
        )
        anchor_u_flat = _flatten_panel_anchor(
            anchor_u_init, b_dates, n_assets, self.horizon, "anchor_u_init"
        )
        anchor_v_flat = _flatten_panel_anchor(
            anchor_v_init, b_dates, n_assets, self.horizon, "anchor_v_init"
        )
        anchor_gjr_mu_flat = _flatten_panel_anchor(
            anchor_gjr_mu, b_dates, n_assets, self.horizon, "anchor_gjr_mu"
        )
        anchor_z_q_flat = _flatten_panel_z_q(
            anchor_z_q,
            b_dates,
            n_assets,
            self.horizon,
            self.n_quantiles,
            "anchor_z_q",
        )

        out_flat = self._forward_impl(
            x_endo_flat,
            x_exo=x_exo_flat,
            x_text=x_text_flat,
            revin_mu=mu_flat,
            revin_sigma=sigma_flat,
            gjr_cum_sigma=gjr_flat,
            regime_stats=regime_flat,
            har_features=har_flat,
            anchor_mu=anchor_mu_flat,
            anchor_sigma=anchor_sigma_flat,
            anchor_u_init=anchor_u_flat,
            anchor_v_init=anchor_v_flat,
            anchor_gjr_mu=anchor_gjr_mu_flat,
            anchor_z_q=anchor_z_q_flat,
            panel_shape=(b_dates, n_assets),
            is_tradable=is_tradable,
        )
        out = out_flat.reshape(b_dates, n_assets, self.horizon, self.n_quantiles)
        assert out.shape == (b_dates, n_assets, self.horizon, self.n_quantiles)
        return out
