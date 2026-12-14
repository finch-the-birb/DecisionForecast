"""Non-crossing Incremental Quantile Function head and causal multi-horizon volatility scale head.

Grounded in [Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)],
[Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)], and
[Rahimikia_2024_Realised_Volatility_Word_Embedding.pdf | pp. 1, 6 | Sec. 1-2].
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import scipy.stats  # type: ignore[import-untyped]
import torch
import torch.nn.functional as F
from torch import nn

from src.features.orthogonal_basis import (
    EXO_IDX_DOWNSIDE_SEMIVAR_20D,
    EXO_IDX_NEG_RET_EWMA_VOL,
    EXO_IDX_VIX_LOG_DELTA,
    EXO_IDX_VIX_LOG_LEVEL,
    EXO_IDX_VIX_SMA20_RATIO,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles

NEWS_SCALE_FEAT_DIM: int = 4
ASYM_HAR_V2_SCALE_DIM: int = 12


def compute_causal_revin_regime_stats(
    x_endo: torch.Tensor, revin_sigma: torch.Tensor | None = None,
    regime_stats: torch.Tensor | None = None, *, endo_ret_idx: int = 0,
) -> torch.Tensor:
    """Return causal 4D regime statistics ``[B, 4]`` ``(ln_sigma, log_vol_ratio, shock_prev, shock_curr)``."""
    if x_endo.ndim != 3:
        raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
    bsz, seq_len, d_endo = x_endo.shape
    if not (0 <= int(endo_ret_idx) < d_endo):
        raise ValueError(f"endo_ret_idx={endo_ret_idx} out of bounds for d_endo={d_endo}")

    device, dtype = x_endo.device, x_endo.dtype
    if regime_stats is not None:
        if regime_stats.shape != (bsz, 4):
            raise ValueError(f"Expected regime_stats shape {(bsz, 4)}, got {tuple(regime_stats.shape)}")
        return torch.nan_to_num(regime_stats.to(device=device, dtype=dtype), nan=0.0, posinf=10.0, neginf=-10.0)

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    r_series = torch.nan_to_num(x_endo[:, :, int(endo_ret_idx)].to(dtype=work_dtype), nan=0.0, posinf=10.0, neginf=-10.0)
    std_long = torch.sqrt(r_series.var(dim=1, unbiased=False) + 1e-8).clamp_min(1e-6)
    if revin_sigma is not None:
        if revin_sigma.shape != (bsz,):
            raise ValueError(f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}")
        sigma_val = revin_sigma.to(device=device, dtype=work_dtype).clamp_min(1e-6)
    else:
        sigma_val = std_long

    ln_sigma = torch.log(sigma_val).clamp(-12.0, 2.0)
    if seq_len >= 4:
        std_short = torch.sqrt(r_series[:, -min(5, max(2, seq_len // 4)) :].var(dim=1, unbiased=False) + 1e-8).clamp_min(1e-6)
        log_vol_ratio = torch.log(std_short / std_long).clamp(-6.0, 6.0)
    else:
        log_vol_ratio = torch.zeros_like(ln_sigma)

    r_last = r_series[:, -1]
    std_prev = torch.sqrt(r_series[:, :-1].var(dim=1, unbiased=False) + 1e-8).clamp_min(1e-6) if seq_len >= 3 else std_long
    return torch.stack(
        [ln_sigma, log_vol_ratio, (r_last / std_prev).clamp(-10.0, 10.0), (r_last / std_long).clamp(-10.0, 10.0)], dim=-1
    ).to(dtype=dtype)


class DirectIQFHead(nn.Module):
    """Median-centered Incremental Quantile Function head with zero crossings by construction."""

    _init_inc_bias: torch.Tensor

    def __init__(
        self, d_in: int, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES,
        hidden_dim: int = 64, dropout: float = 0.1, eps_delta: float = 1e-4, student_t_df: float = 5.0,
        use_regime_conditioning: bool = False, d_regime: int = 4, *, student_t_df_end: float | None = None,
        init_residual_scale: float | None = 0.1, out_proj_init_std: float | None = None,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        self.n_quantiles = len(self.quantiles)
        if min(int(d_in), int(horizon), int(hidden_dim)) < 1 or not (0.0 <= float(dropout) < 1.0):
            raise ValueError("Invalid DirectIQFHead dimensions or dropout")
        if not math.isfinite(float(student_t_df)) or float(student_t_df) <= 2.0:
            raise ValueError(f"student_t_df must be finite and > 2.0, got {student_t_df}")
        if student_t_df_end is not None and (not math.isfinite(float(student_t_df_end)) or float(student_t_df_end) <= 2.0):
            raise ValueError(f"student_t_df_end must be finite and > 2.0, got {student_t_df_end}")
        if init_residual_scale is not None and (not math.isfinite(float(init_residual_scale)) or float(init_residual_scale) < 0.0):
            raise ValueError(f"init_residual_scale must be >= 0.0, got {init_residual_scale}")
        if out_proj_init_std is not None and (not math.isfinite(float(out_proj_init_std)) or float(out_proj_init_std) <= 0.0):
            raise ValueError(f"out_proj_init_std must be > 0.0, got {out_proj_init_std}")
        if not math.isfinite(float(eps_delta)) or float(eps_delta) <= 0.0:
            raise ValueError(f"eps_delta must be finite and > 0.0, got {eps_delta}")
        if bool(use_regime_conditioning) and int(d_regime) < 1:
            raise ValueError(f"d_regime must be >= 1 when use_regime_conditioning=True, got {d_regime}")

        self.d_in, self.horizon, self.hidden_dim = int(d_in), int(horizon), int(hidden_dim)
        self.dropout_p, self.eps_delta, self.student_t_df = float(dropout), float(eps_delta), float(student_t_df)
        self.student_t_df_end: float | None = float(student_t_df_end) if student_t_df_end is not None else None
        self.use_regime_conditioning, self.d_regime = bool(use_regime_conditioning), int(d_regime)
        self.median_idx = min(range(self.n_quantiles), key=lambda k: abs(self.quantiles[k] - 0.5))

        if self.n_quantiles > 1:
            if self.student_t_df_end is not None:
                denom_h = max(math.sqrt(float(self.horizon)) - 1.0, 1.0)
                bias_rows: list[torch.Tensor] = []
                for h_step in range(1, self.horizon + 1):
                    nu_h = self.student_t_df + (self.student_t_df_end - self.student_t_df) * ((math.sqrt(float(h_step)) - 1.0) / denom_h)
                    scale_h = math.sqrt((nu_h - 2.0) / nu_h)
                    z_h = torch.tensor([float(scipy.stats.t.ppf(tau, df=nu_h)) * scale_h for tau in self.quantiles], dtype=torch.float32)
                    dz_h = torch.clamp(z_h[1:] - z_h[:-1], min=1e-3)
                    bias_rows.append(torch.where(dz_h > 20.0, dz_h, torch.log(torch.expm1(dz_h))))
                init_bias = torch.stack(bias_rows, dim=0).unsqueeze(0)
            else:
                unit_scale = math.sqrt((self.student_t_df - 2.0) / self.student_t_df)
                z_t = torch.tensor([float(scipy.stats.t.ppf(tau, df=self.student_t_df)) * unit_scale for tau in self.quantiles], dtype=torch.float32)
                dz = torch.clamp(z_t[1:] - z_t[:-1], min=1e-3)
                init_bias = torch.where(dz > 20.0, dz, torch.log(torch.expm1(dz))).view(1, 1, self.n_quantiles - 1)
        else:
            init_bias = torch.zeros((1, 1, 0), dtype=torch.float32)
        self.register_buffer("_init_inc_bias", init_bias, persistent=False)

        in_dim = self.d_in + (self.d_regime if self.use_regime_conditioning else 0)
        self.in_dim = in_dim
        self.norm, self.fc1, self.act, self.drop = nn.LayerNorm(in_dim), nn.Linear(in_dim, self.hidden_dim), nn.GELU(), nn.Dropout(self.dropout_p)
        self.out_proj = nn.Linear(self.hidden_dim, self.horizon * self.n_quantiles)
        if out_proj_init_std is not None:
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=float(out_proj_init_std))
        else:
            nn.init.xavier_uniform_(self.out_proj.weight, gain=1.0)
        nn.init.zeros_(self.out_proj.bias)
        self.residual_scale: nn.Parameter | None = (
            nn.Parameter(torch.tensor(float(init_residual_scale), dtype=torch.float32)) if init_residual_scale is not None else None
        )

    def _prepare_features(self, h_enc: torch.Tensor, regime_stats: torch.Tensor | None) -> torch.Tensor:
        if h_enc.ndim != 2 or h_enc.size(1) != self.d_in:
            raise ValueError(f"Expected h_enc shape [B, {self.d_in}], got {tuple(h_enc.shape)}")
        if not self.use_regime_conditioning:
            return h_enc
        bsz = h_enc.size(0)
        if regime_stats is None:
            return torch.cat([h_enc, h_enc.new_zeros((bsz, self.d_regime))], dim=-1)
        if regime_stats.shape != (bsz, self.d_regime):
            raise ValueError(f"Expected regime_stats {(bsz, self.d_regime)}, got {tuple(regime_stats.shape)}")
        return torch.cat([h_enc, regime_stats.to(device=h_enc.device, dtype=h_enc.dtype)], dim=-1)

    def forward_raw_logits(self, h_enc: torch.Tensor, *, regime_stats: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.drop(self.act(self.fc1(self.norm(self._prepare_features(h_enc, regime_stats)))))
        proj = self.out_proj(hidden)
        if self.residual_scale is not None:
            proj = proj * self.residual_scale.to(device=hidden.device, dtype=hidden.dtype)
        return proj.view(h_enc.size(0), self.horizon, self.n_quantiles)

    def reconstruct_from_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
        if raw_logits.ndim != 3 or raw_logits.shape[1:] != (self.horizon, self.n_quantiles):
            raise ValueError(f"Expected raw_logits [B, {self.horizon}, {self.n_quantiles}], got {tuple(raw_logits.shape)}")
        if self.n_quantiles == 1:
            return raw_logits
        work_dtype = torch.float64 if raw_logits.dtype == torch.float64 else torch.float32
        a, m_idx = raw_logits.to(dtype=work_dtype), self.median_idx
        q_med = a[..., m_idx : m_idx + 1]
        inc_logits = torch.cat([a[..., :m_idx], a[..., m_idx + 1 :]], dim=-1)
        dq = F.softplus(inc_logits + self._init_inc_bias.to(device=a.device, dtype=work_dtype)) + self.eps_delta
        parts: list[torch.Tensor] = []
        if m_idx > 0:
            parts.append(q_med - torch.flip(torch.cumsum(torch.flip(dq[..., :m_idx], dims=[-1]), dim=-1), dims=[-1]))
        parts.append(q_med)
        if m_idx < self.n_quantiles - 1:
            parts.append(q_med + torch.cumsum(dq[..., m_idx:], dim=-1))
        return torch.cat(parts, dim=-1).to(dtype=raw_logits.dtype)

    def forward(
        self, h_enc: torch.Tensor, *, regime_stats: torch.Tensor | None = None, return_raw_logits: bool = False
    ) -> torch.Tensor:
        raw_logits = self.forward_raw_logits(h_enc, regime_stats=regime_stats)
        return raw_logits if return_raw_logits else self.reconstruct_from_logits(raw_logits)


class NeuralHorizonScaleHead(nn.Module):
    """Backbone-agnostic causal multi-horizon volatility scale head producing ``sigma_h [B, H]``."""

    _sqrt_h: torch.Tensor

    def __init__(
        self, horizon: int = 10, hidden_dim: int = 32, max_log_scale: float = 1.0,
        vix_exo_idx: int = EXO_IDX_VIX_LOG_LEVEL, endo_ret_idx: int = 0,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = "revin_neural", *,
        scale_feature_mode: Literal["legacy4", "asym_har_v2"] = "legacy4", d_enc: int = 0,
        enc_gate_init: float = 0.5, use_news_scale: bool = False, d_news_scale: int = NEWS_SCALE_FEAT_DIM,
        news_gate_init: float = 0.5, scale_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        if int(horizon) < 1 or int(hidden_dim) < 1 or not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError("Invalid horizon, hidden_dim, or max_log_scale")
        if int(vix_exo_idx) < 0 or int(endo_ret_idx) < 0 or int(d_enc) < 0 or int(d_news_scale) < 1:
            raise ValueError("Invalid index or dimension in NeuralHorizonScaleHead")
        if scale_source not in ("revin_neural", "revin_sqrt_h", "gjr") or scale_feature_mode not in ("legacy4", "asym_har_v2"):
            raise ValueError("Unsupported scale_source or scale_feature_mode")
        if any(not math.isfinite(float(g)) for g in (enc_gate_init, news_gate_init, scale_gate_init)):
            raise ValueError("Gate initializations must be finite")

        self.horizon, self.hidden_dim, self.max_log_scale = int(horizon), int(hidden_dim), float(max_log_scale)
        self.vix_exo_idx, self.endo_ret_idx = int(vix_exo_idx), int(endo_ret_idx)
        self.scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = scale_source
        self.scale_feature_mode: Literal["legacy4", "asym_har_v2"] = scale_feature_mode
        self.d_enc, self.use_news_scale, self.d_news_scale = int(d_enc), bool(use_news_scale), int(d_news_scale)
        self.register_buffer("_sqrt_h", torch.arange(1, self.horizon + 1, dtype=torch.float32).sqrt().view(1, self.horizon), persistent=False)

        self.horizon_emb: nn.Parameter | None = None
        self.regime_proj: nn.Linear | None = None
        self.out_proj: nn.Linear | None = None
        self.scale_gate: nn.Parameter | None = None
        self.enc_norm: nn.LayerNorm | None = None
        self.enc_proj: nn.Linear | None = None
        self.alpha_enc: nn.Parameter | None = None
        self.news_scale_mlp: nn.Sequential | None = None
        self.alpha_news: nn.Parameter | None = None

        if self.scale_source != "revin_sqrt_h":
            reg_dim = ASYM_HAR_V2_SCALE_DIM if self.scale_feature_mode == "asym_har_v2" else 4
            self.horizon_emb = nn.Parameter(torch.randn(self.horizon, self.hidden_dim) * 0.02)
            self.regime_proj, self.out_proj = nn.Linear(reg_dim, self.hidden_dim), nn.Linear(self.hidden_dim, 1)
            nn.init.xavier_uniform_(self.out_proj.weight, gain=1.0)
            nn.init.zeros_(self.out_proj.bias)
            self.scale_gate = nn.Parameter(torch.full((1,), float(scale_gate_init), dtype=torch.float32))
            if self.d_enc > 0:
                self.enc_norm, self.enc_proj = nn.LayerNorm(self.d_enc), nn.Linear(self.d_enc, self.hidden_dim)
                self.alpha_enc = nn.Parameter(torch.tensor(float(enc_gate_init), dtype=torch.float32))
            if self.use_news_scale:
                self.news_scale_mlp = nn.Sequential(
                    nn.Linear(self.d_news_scale, self.hidden_dim), nn.GELU(), nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, self.hidden_dim)
                )
                self.alpha_news = nn.Parameter(torch.tensor(float(news_gate_init), dtype=torch.float32))
        self.act = nn.GELU()

    @staticmethod
    def _extract_exo_channel(x_exo: torch.Tensor | None, idx: int, bsz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if x_exo is not None and 0 <= idx < x_exo.size(-1):
            if x_exo.ndim != 3 or x_exo.size(0) != bsz:
                raise ValueError(f"Expected x_exo [B={bsz}, L, d_exo], got {tuple(x_exo.shape)}")
            return torch.nan_to_num(x_exo[:, -1, idx].to(device=device, dtype=dtype).view(bsz, 1), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        return torch.zeros((bsz, 1), device=device, dtype=dtype)

    def forward(
        self, *, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None, regime_stats: torch.Tensor | None = None,
        h_enc: torch.Tensor | None = None, news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_endo.ndim != 3:
            raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
        bsz, seq_len, d_endo = x_endo.shape
        device, dtype = x_endo.device, x_endo.dtype
        sqrt_h = self._sqrt_h.to(device=device, dtype=dtype)

        if self.scale_source == "gjr" and gjr_cum_sigma is not None:
            if gjr_cum_sigma.shape != (bsz, self.horizon):
                raise ValueError(f"Expected gjr_cum_sigma {(bsz, self.horizon)}, got {gjr_cum_sigma.shape}")
            base_scale = gjr_cum_sigma.to(device=device, dtype=dtype).clamp_min(1e-6)
        elif revin_sigma is not None:
            if revin_sigma.shape != (bsz,):
                raise ValueError(f"Expected revin_sigma ({bsz},), got {tuple(revin_sigma.shape)}")
            base_scale = sqrt_h * revin_sigma.to(device=device, dtype=dtype).clamp_min(1e-6).view(bsz, 1)
        else:
            base_scale = sqrt_h.expand(bsz, self.horizon)

        if self.scale_source == "revin_sqrt_h" or self.out_proj is None or self.scale_gate is None:
            return base_scale

        causal_reg = compute_causal_revin_regime_stats(x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats, endo_ret_idx=self.endo_ret_idx)
        ln_sigma, log_vol_ratio = causal_reg[:, 0:1], causal_reg[:, 1:2]
        vix_level = self._extract_exo_channel(x_exo, self.vix_exo_idx, bsz, device, dtype)

        if self.scale_feature_mode == "asym_har_v2":
            r_norm = torch.nan_to_num(x_endo[:, :, self.endo_ret_idx].to(device=device, dtype=dtype), nan=0.0, posinf=10.0, neginf=-10.0)
            pos_shock, neg_shock = F.relu(r_norm[:, -1:]).clamp_max(10.0), F.relu(-r_norm[:, -1:]).clamp_max(10.0)
            log_pk = (
                torch.log((torch.nan_to_num(x_endo[:, -1:, 1].to(device=device, dtype=dtype), nan=0.0, posinf=10.0, neginf=0.0).clamp_min(0.0) + 1e-4) / (1.0 + 1e-4)).clamp(-10.0, 10.0)
                if d_endo >= 2 else torch.zeros((bsz, 1), device=device, dtype=dtype)
            )
            log_gk = (
                torch.log((torch.nan_to_num(x_endo[:, -1:, 2].to(device=device, dtype=dtype), nan=0.0, posinf=10.0, neginf=0.0).clamp_min(0.0) + 1e-4) / (1.0 + 1e-4)).clamp(-10.0, 10.0)
                if d_endo >= 3 else torch.zeros((bsz, 1), device=device, dtype=dtype)
            )
            har_short = (0.5 * torch.log(r_norm[:, -min(seq_len, 5) :].pow(2).mean(dim=1, keepdim=True) + 1e-6)).clamp(-10.0, 10.0)
            har_med = (0.5 * torch.log(r_norm[:, -min(seq_len, 22) :].pow(2).mean(dim=1, keepdim=True) + 1e-6)).clamp(-10.0, 10.0)
            downside_exo = (
                0.5 * (
                    self._extract_exo_channel(x_exo, EXO_IDX_DOWNSIDE_SEMIVAR_20D, bsz, device, dtype)
                    + self._extract_exo_channel(x_exo, EXO_IDX_NEG_RET_EWMA_VOL, bsz, device, dtype)
                )
                if (x_exo is not None and x_exo.size(-1) > EXO_IDX_NEG_RET_EWMA_VOL) else torch.zeros((bsz, 1), device=device, dtype=dtype)
            )
            vix_delta = self._extract_exo_channel(x_exo, EXO_IDX_VIX_LOG_DELTA, bsz, device, dtype)
            vix_term = self._extract_exo_channel(x_exo, EXO_IDX_VIX_SMA20_RATIO, bsz, device, dtype)
            reg_vec = torch.cat(
                [ln_sigma, log_vol_ratio, pos_shock, neg_shock, log_pk, log_gk, har_short, har_med, downside_exo, vix_level, vix_delta, vix_term],
                dim=-1,
            ).clamp(-12.0, 12.0)
        else:
            reg_vec = torch.cat([ln_sigma, log_vol_ratio, causal_reg[:, 3:4], vix_level], dim=-1).clamp(-12.0, 12.0)

        assert self.regime_proj is not None and self.horizon_emb is not None
        h_total = self.regime_proj(reg_vec).unsqueeze(1) + self.horizon_emb.to(device=device, dtype=dtype).unsqueeze(0)
        if self.enc_proj is not None and self.enc_norm is not None and self.alpha_enc is not None and h_enc is not None:
            if h_enc.shape != (bsz, self.d_enc):
                raise ValueError(f"Expected h_enc {(bsz, self.d_enc)}, got {tuple(h_enc.shape)}")
            h_total = h_total + (self.alpha_enc.to(device=device, dtype=dtype) * self.enc_proj(self.enc_norm(h_enc.to(device=device, dtype=dtype)))).unsqueeze(1)
        if self.news_scale_mlp is not None and self.alpha_news is not None and news_scale_feats is not None:
            if news_scale_feats.shape != (bsz, self.d_news_scale):
                raise ValueError(f"Expected news_scale_feats {(bsz, self.d_news_scale)}, got {news_scale_feats.shape}")
            news_clean = torch.nan_to_num(news_scale_feats.to(device=device, dtype=dtype), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
            has_news = (news_clean[:, 1:2].abs() > 0.0).to(dtype=dtype)
            h_total = h_total + (self.alpha_news.to(device=device, dtype=dtype) * self.news_scale_mlp(news_clean) * has_news).unsqueeze(1)

        raw = self.scale_gate.to(device=device, dtype=dtype) * self.out_proj(self.act(h_total)).squeeze(-1)
        return base_scale * torch.exp(self.max_log_scale * torch.tanh(raw / self.max_log_scale))


__all__ = [
    "ASYM_HAR_V2_SCALE_DIM", "EXO_IDX_VIX_LOG_LEVEL", "NEWS_SCALE_FEAT_DIM",
    "DirectIQFHead", "NeuralHorizonScaleHead", "compute_causal_revin_regime_stats",
]
