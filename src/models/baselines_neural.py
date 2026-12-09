"""Stage 1 neural quantile baselines and Time-MMD Late Fusion wrapper (H=10, Q=15).

Grounded in:
- [models/TSmodels/Linear.pdf | p. 3-4 | Sec. 3] (DLinear moving-average decomposition)
- [models/TSmodels/PatchTST.pdf | p. 4-5 | Fig. 1 & Sec. 3] (Channel-independent patching)
- [models/TSmodels/SOTA/iTransformer_2024.pdf | p. 3-6 | Eq. (1) & Fig. 4] (Inverted variate tokenization)
- [models/TSmodels/SOTA/Moirai_2024.pdf | p. 4 | Sec. 3.1.2] (Variate identity disambiguation)
- [models/multimodal/Time-MMD.pdf | p. 6-7, 26 | Sec. 3.1-3.2 & Fig. 5] (Late fusion)
- [models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | p. 5 | Eq. (2.1)-(2.2)]
- [models/TSmodels/TFT_2021.pdf | pp. 7-8 | Eqs. (6)-(8)] (Gated variate selection)
- [models/TSmodels/Bachlechner_2021_ReZero.pdf | p. 3 | Eq. (4)] (ReZero residual scaling)
- [docs/specs/SPEC-SPRINT-4.14-TSLIB-PARITY-DIRECT-TIMEMMD.md | Sec. 2-4]
- [docs/specs/SPEC-SPRINT-4.15-SCALE-DYNAMICS-AND-MULTIMODAL-REMEDIATION.md | Sec. 3.2, 3.3, 3.5]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, cast

import torch
from torch import nn

from src.features.orthogonal_basis import EXO_VOL_MACRO_INDICES
from src.models.direct_quantile_heads import (
    DirectHTQFHead,
    DirectIQFHead,
    NeuralHorizonScaleHead,
    compute_causal_revin_regime_stats,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles
from src.models.timexer_qr import TimeXerQR


def _register_horizon_buffers(module: nn.Module, horizon: int) -> None:
    h_steps = torch.arange(1, horizon + 1, dtype=torch.float32)
    module.register_buffer("_h_steps", h_steps.view(1, horizon, 1), persistent=False)
    module.register_buffer("_sqrt_h_steps", h_steps.sqrt().view(1, horizon, 1), persistent=False)


def _diffusion_denormalize(
    q_tilde: torch.Tensor,
    revin_mu: torch.Tensor | None,
    revin_sigma: torch.Tensor | None,
    h_steps_buf: torch.Tensor,
    sqrt_h_buf: torch.Tensor,
) -> torch.Tensor:
    """Apply diffusion denormalization h*mu + sqrt(h)*sigma*q_tilde [Драфт_отчета_v6 | Sec 3.3]."""
    if (revin_mu is None) != (revin_sigma is None):
        raise ValueError("revin_mu and revin_sigma must both be provided or both be None")
    if revin_mu is None or revin_sigma is None:
        return q_tilde

    bsz = q_tilde.size(0)
    assert revin_mu.shape == (bsz,), f"Expected revin_mu shape ({bsz},), got {tuple(revin_mu.shape)}"
    assert revin_sigma.shape == (bsz,), (
        f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
    )
    mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
    sigma = revin_sigma.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
    h_steps = h_steps_buf.to(device=q_tilde.device, dtype=q_tilde.dtype)
    sqrt_h = sqrt_h_buf.to(device=q_tilde.device, dtype=q_tilde.dtype)
    return h_steps * mu + sqrt_h * sigma * q_tilde


NormScope = Literal["all", "non_target_only", "target_only", "none"]
_VALID_NORM_SCOPES: tuple[str, ...] = ("all", "non_target_only", "target_only", "none")


def _channel_instance_norm(
    x: torch.Tensor,
    eps: float = 1e-5,
    norm_scope: NormScope = "all",
    target_idx: int = 0,
) -> torch.Tensor:
    """Detached per-window, per-channel instance normalization along time [B, L, C]."""
    if norm_scope not in _VALID_NORM_SCOPES:
        raise ValueError(
            f"Unsupported norm_scope {norm_scope!r}; expected one of {_VALID_NORM_SCOPES}"
        )
    assert x.ndim == 3, f"Expected [B, L, C] tensor, got {tuple(x.shape)}"
    if norm_scope == "none":
        return x

    n_channels = x.size(-1)
    if norm_scope in ("non_target_only", "target_only"):
        if not (0 <= int(target_idx) < n_channels):
            raise ValueError(f"target_idx={target_idx} out of bounds for C={n_channels}")
        if norm_scope == "non_target_only" and n_channels == 1:
            return x

    t_idx = int(target_idx)
    if norm_scope == "target_only":
        target_slice = x[:, :, t_idx : t_idx + 1]
        x_stat = (
            target_slice.float()
            if target_slice.dtype in (torch.float16, torch.bfloat16)
            else target_slice
        )
        means = x_stat.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(torch.var(x_stat, dim=1, keepdim=True, unbiased=False) + eps).detach()
        normed_target = ((x_stat - means) / stdev).to(dtype=x.dtype)
        parts: list[torch.Tensor] = []
        if t_idx > 0:
            parts.append(x[:, :, :t_idx])
        parts.append(normed_target)
        if t_idx + 1 < n_channels:
            parts.append(x[:, :, t_idx + 1 :])
        return torch.cat(parts, dim=-1)

    x_stat = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    means = x_stat.mean(dim=1, keepdim=True).detach()
    stdev = torch.sqrt(torch.var(x_stat, dim=1, keepdim=True, unbiased=False) + eps).detach()
    normed = ((x_stat - means) / stdev).to(dtype=x.dtype)
    if norm_scope == "all":
        return normed

    parts = []
    if t_idx > 0:
        parts.append(normed[:, :, :t_idx])
    parts.append(x[:, :, t_idx : t_idx + 1])
    if t_idx + 1 < n_channels:
        parts.append(normed[:, :, t_idx + 1 :])
    return torch.cat(parts, dim=-1)


def _prepare_numerical_input(
    x_endo: torch.Tensor,
    x_exo: torch.Tensor | None,
    seq_len: int,
    d_endo: int,
    d_exo: int,
) -> torch.Tensor:
    """Validate and concatenate [B, L, d_endo] and optional [B, L, d_exo] -> [B, L, C]."""
    assert x_endo.ndim == 3, f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}"
    bsz, length, ch_endo = x_endo.shape
    assert length == seq_len and ch_endo == d_endo, (
        f"Expected x_endo [B, {seq_len}, {d_endo}], got {tuple(x_endo.shape)}"
    )
    if d_exo == 0:
        return x_endo

    if x_exo is None:
        exo_tensor = x_endo.new_zeros((bsz, seq_len, d_exo))
    else:
        assert x_exo.shape == (bsz, seq_len, d_exo), (
            f"Expected x_exo shape {(bsz, seq_len, d_exo)}, got {tuple(x_exo.shape)}"
        )
        exo_tensor = x_exo.to(device=x_endo.device, dtype=x_endo.dtype)
    return torch.cat([x_endo, exo_tensor], dim=-1)  # [B, L, d_endo + d_exo]


def _build_optional_direct_head(
    *,
    head_type: Literal["linear", "direct_iqf", "direct_htqf"],
    d_in: int,
    horizon: int,
    quantiles: tuple[float, ...],
    hidden_dim: int,
    dropout: float,
    htqf_a: float,
    student_t_df: float = 5.0,
    student_t_df_end: float | None = None,
    init_residual_scale: float | None = 0.1,
    out_proj_init_std: float | None = None,
) -> DirectIQFHead | DirectHTQFHead | None:
    if head_type == "linear":
        return None
    if head_type == "direct_iqf":
        return DirectIQFHead(
            d_in=d_in,
            horizon=horizon,
            quantiles=quantiles,
            hidden_dim=hidden_dim,
            dropout=dropout,
            student_t_df=student_t_df,
            student_t_df_end=student_t_df_end,
            init_residual_scale=init_residual_scale,
            out_proj_init_std=out_proj_init_std,
        )
    if head_type == "direct_htqf":
        return DirectHTQFHead(
            d_in=d_in,
            horizon=horizon,
            quantiles=quantiles,
            hidden_dim=hidden_dim,
            dropout=dropout,
            htqf_a=htqf_a,
        )
    raise ValueError(
        f"Unsupported head_type {head_type!r}; expected 'linear', 'direct_iqf', or 'direct_htqf'"
    )


def _build_var_gate_net(d_model: int) -> nn.Sequential:
    """Lightweight TFT-style variate selection gate [models/TSmodels/TFT_2021.pdf | p. 8 | Eqs. (6)-(8)]."""
    fc1 = nn.Linear(d_model, d_model)
    fc2 = nn.Linear(d_model, d_model)
    nn.init.constant_(fc2.bias, 1.0)
    return nn.Sequential(fc1, nn.GELU(), fc2)


def _denormalize_baseline_quantiles(
    q_tilde: torch.Tensor,
    *,
    x_endo: torch.Tensor,
    x_exo: torch.Tensor | None,
    revin_mu: torch.Tensor | None,
    revin_sigma: torch.Tensor | None,
    gjr_cum_sigma: torch.Tensor | None,
    regime_stats: torch.Tensor | None,
    horizon_scale_head: NeuralHorizonScaleHead | None,
    scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"],
    h_steps_buf: torch.Tensor,
    sqrt_h_buf: torch.Tensor,
    head_type: Literal["linear", "direct_iqf", "direct_htqf"],
    is_training: bool,
    apply_eval_sort: bool,
    h_enc: torch.Tensor | None = None,
    news_scale_feats: torch.Tensor | None = None,
) -> torch.Tensor:
    if (revin_mu is None) != (revin_sigma is None):
        raise ValueError("revin_mu and revin_sigma must both be provided or both be None")
    bsz, horizon, n_quantiles = q_tilde.shape
    assert x_endo.size(0) == bsz, (
        f"Batch mismatch between q_tilde ({bsz}) and x_endo ({x_endo.size(0)})"
    )

    if revin_mu is None or revin_sigma is None:
        q_hat = q_tilde
    elif horizon_scale_head is not None:
        assert revin_mu.shape == (bsz,), (
            f"Expected revin_mu shape ({bsz},), got {tuple(revin_mu.shape)}"
        )
        assert revin_sigma.shape == (bsz,), (
            f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
        )
        mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
        h_steps = h_steps_buf.to(device=q_tilde.device, dtype=q_tilde.dtype)
        sigma_h = horizon_scale_head(
            x_endo=x_endo,
            x_exo=x_exo,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            h_enc=h_enc,
            news_scale_feats=news_scale_feats,
        ).to(device=q_tilde.device, dtype=q_tilde.dtype)  # [B, H]
        q_hat = h_steps * mu + sigma_h.unsqueeze(-1) * q_tilde
    elif scale_source == "gjr" and gjr_cum_sigma is not None:
        assert revin_mu.shape == (bsz,), (
            f"Expected revin_mu shape ({bsz},), got {tuple(revin_mu.shape)}"
        )
        assert gjr_cum_sigma.shape == (bsz, horizon), (
            f"Expected gjr_cum_sigma shape {(bsz, horizon)}, got {tuple(gjr_cum_sigma.shape)}"
        )
        mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
        h_steps = h_steps_buf.to(device=q_tilde.device, dtype=q_tilde.dtype)
        base_scale = gjr_cum_sigma.to(device=q_tilde.device, dtype=q_tilde.dtype).unsqueeze(-1)
        q_hat = h_steps * mu + base_scale * q_tilde
    else:
        q_hat = _diffusion_denormalize(
            q_tilde, revin_mu, revin_sigma, h_steps_buf, sqrt_h_buf
        )

    if apply_eval_sort and not is_training and head_type == "linear":
        q_hat = torch.sort(q_hat, dim=-1).values
    assert q_hat.shape == (bsz, horizon, n_quantiles)
    return q_hat


def _forward_panel_adapter(
    module: nn.Module,
    x_endo: torch.Tensor,
    x_exo: torch.Tensor | None,
    x_text: torch.Tensor | None,
    revin_mu: torch.Tensor | None,
    revin_sigma: torch.Tensor | None,
    horizon: int,
    n_quantiles: int,
    *,
    gjr_cum_sigma: torch.Tensor | None = None,
    regime_stats: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flatten [B_dates, N, ...] -> [B_dates * N, ...], run forward, and reshape to [B_dates, N, H, Q]."""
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
        x_text_flat: torch.Tensor | None = x_text.reshape(flat_b, x_text.size(2), x_text.size(3))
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
        assert gjr_cum_sigma.shape == (b_dates, n_assets, horizon), (
            f"Expected gjr_cum_sigma {(b_dates, n_assets, horizon)}, got {tuple(gjr_cum_sigma.shape)}"
        )
        gjr_flat: torch.Tensor | None = gjr_cum_sigma.reshape(flat_b, horizon)
    else:
        gjr_flat = None

    if regime_stats is not None:
        assert regime_stats.shape == (b_dates, n_assets, 4), (
            f"Expected regime_stats {(b_dates, n_assets, 4)}, got {tuple(regime_stats.shape)}"
        )
        regime_flat: torch.Tensor | None = regime_stats.reshape(flat_b, 4)
    else:
        regime_flat = None

    extra_kwargs: dict[str, torch.Tensor | None] = {}
    if gjr_flat is not None:
        extra_kwargs["gjr_cum_sigma"] = gjr_flat
    if regime_flat is not None:
        extra_kwargs["regime_stats"] = regime_flat

    out_flat = module(
        x_endo_flat,
        x_exo=x_exo_flat,
        x_text=x_text_flat,
        revin_mu=mu_flat,
        revin_sigma=sigma_flat,
        **extra_kwargs,
    )
    out = out_flat.reshape(b_dates, n_assets, horizon, n_quantiles)
    assert out.shape == (b_dates, n_assets, horizon, n_quantiles)
    return out


class _SeriesDecomp(nn.Module):
    """Moving-average trend/seasonal decomposition [Linear.pdf | p. 3-4 | Sec. 3]."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, L, C] -> seasonal, trend: [B, L, C]
        if self.kernel_size == 1:
            trend = x
            seasonal = torch.zeros_like(x)
            return seasonal, trend

        left_pad = (self.kernel_size - 1) // 2
        right_pad = self.kernel_size // 2
        front = x[:, :1, :].expand(-1, left_pad, -1)
        end = x[:, -1:, :].expand(-1, right_pad, -1)
        x_padded = torch.cat([front, x, end], dim=1)  # [B, L + K - 1, C]
        trend = self.avg(x_padded.transpose(1, 2)).transpose(1, 2)  # [B, L, C]
        seasonal = x - trend
        return seasonal, trend


def _make_uniform_linear(in_features: int, out_features: int) -> nn.Linear:
    """Create Linear(in, out) initialized with 1/in_features weights and zero bias."""
    layer = nn.Linear(in_features, out_features)
    nn.init.constant_(layer.weight, 1.0 / in_features)
    nn.init.zeros_(layer.bias)
    return layer


class DLinearQR(nn.Module):
    """DLinear quantile forecaster with moving-average decomposition [Linear.pdf | Sec. 3]."""

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor
    linear_seasonal: nn.Linear | nn.ModuleList | None
    linear_trend: nn.Linear | nn.ModuleList | None

    def __init__(
        self,
        seq_len: int = 96,
        horizon: int = 10,
        d_endo: int = 3,
        d_exo: int = 19,
        kernel_size: int = 25,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        individual: bool = False,
        per_horizon_channel_agg: bool = False,
        use_instance_norm: bool = False,
        norm_scope: NormScope = "all",
        target_only_readout: bool = False,
        d_model: int = 64,
        dropout: float = 0.1,
        head_type: Literal["linear", "direct_iqf", "direct_htqf"] = "linear",
        direct_head_hidden: int = 64,
        use_horizon_scale_head: bool = False,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = "revin_neural",
        scale_head_hidden: int = 32,
        max_log_scale: float = 1.0,
        enable_token_repr: bool = False,
        htqf_a: float = 4.0,
        *,
        student_t_df: float = 5.0,
        student_t_df_end: float | None = None,
        init_residual_scale: float | None = 0.1,
        out_proj_init_std: float | None = None,
        scale_feature_mode: Literal["legacy4", "asym_har_v2"] = "legacy4",
        scale_use_enc_repr: bool = False,
        use_news_scale: bool = False,
    ) -> None:
        super().__init__()
        if seq_len < 1 or horizon < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len, horizon, d_endo must be >= 1 and d_exo >= 0")
        if int(kernel_size) < 1 or int(kernel_size) % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        if norm_scope not in _VALID_NORM_SCOPES:
            raise ValueError(
                f"Unsupported norm_scope {norm_scope!r}; expected one of {_VALID_NORM_SCOPES}"
            )
        if head_type not in ("linear", "direct_iqf", "direct_htqf"):
            raise ValueError(
                f"Unsupported head_type {head_type!r}; expected 'linear', 'direct_iqf', or 'direct_htqf'"
            )
        if int(d_model) < 1 or int(direct_head_hidden) < 1 or int(scale_head_hidden) < 1:
            raise ValueError("d_model, direct_head_hidden, and scale_head_hidden must be >= 1")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError(f"max_log_scale must be finite and > 0.0, got {max_log_scale}")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.kernel_size = int(kernel_size)
        max_odd_kernel = self.seq_len if self.seq_len % 2 == 1 else max(1, self.seq_len - 1)
        self.eff_kernel = min(self.kernel_size, max_odd_kernel)
        self.quantiles = _validate_quantiles(quantiles, strict=(head_type != "linear"))
        self.n_quantiles = len(self.quantiles)
        self.individual = bool(individual)
        self.per_horizon_channel_agg = bool(per_horizon_channel_agg)
        self.use_instance_norm = bool(use_instance_norm)
        self.norm_scope: NormScope = norm_scope
        self.target_only_readout = bool(target_only_readout)
        self.d_model = int(d_model)
        self.dropout_p = float(dropout)
        self.head_type: Literal["linear", "direct_iqf", "direct_htqf"] = head_type
        self.direct_head_hidden = int(direct_head_hidden)
        self.use_horizon_scale_head = bool(use_horizon_scale_head)
        self.scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = scale_source
        self.scale_head_hidden = int(scale_head_hidden)
        self.max_log_scale = float(max_log_scale)
        self.enable_token_repr = bool(enable_token_repr)
        self.htqf_a = float(htqf_a)
        self.student_t_df = float(student_t_df)
        self.student_t_df_end = None if student_t_df_end is None else float(student_t_df_end)
        self.init_residual_scale = (
            None if init_residual_scale is None else float(init_residual_scale)
        )
        self.out_proj_init_std = None if out_proj_init_std is None else float(out_proj_init_std)
        self.scale_feature_mode: Literal["legacy4", "asym_har_v2"] = scale_feature_mode
        self.scale_use_enc_repr = bool(scale_use_enc_repr)
        self.use_news_scale = bool(use_news_scale)

        self.decomp = _SeriesDecomp(self.eff_kernel)
        out_features = self.horizon * self.n_quantiles
        use_token_branch = (self.head_type in ("direct_iqf", "direct_htqf")) or self.enable_token_repr

        self.token_seasonal: nn.Linear | None = None
        self.token_trend: nn.Linear | None = None
        self.token_channel_agg: nn.Linear | None = None
        self.head: nn.Linear | None = None
        self.direct_head: DirectIQFHead | DirectHTQFHead | None = None
        self.channel_agg: nn.Linear | None = None
        self.channel_agg_h: nn.Parameter | None = None
        self.channel_agg_bias: nn.Parameter | None = None

        if use_token_branch:
            self.d_token = self.d_model
            self.d_repr = self.d_model
            self.linear_seasonal = None
            self.linear_trend = None
            self.token_seasonal = _make_uniform_linear(self.seq_len, self.d_model)
            self.token_trend = _make_uniform_linear(self.seq_len, self.d_model)
            if not self.target_only_readout:
                self.token_channel_agg = _make_uniform_linear(self.total_channels, 1)
            if self.head_type == "linear":
                self.head = nn.Linear(self.d_model, out_features)
            else:
                self.direct_head = _build_optional_direct_head(
                    head_type=self.head_type,
                    d_in=self.d_repr,
                    horizon=self.horizon,
                    quantiles=self.quantiles,
                    hidden_dim=self.direct_head_hidden,
                    dropout=self.dropout_p,
                    htqf_a=self.htqf_a,
                    student_t_df=self.student_t_df,
                    student_t_df_end=self.student_t_df_end,
                    init_residual_scale=self.init_residual_scale,
                    out_proj_init_std=self.out_proj_init_std,
                )
        else:
            self.d_token = out_features
            self.d_repr = out_features
            if self.target_only_readout:
                self.linear_seasonal = _make_uniform_linear(self.seq_len, out_features)
                self.linear_trend = _make_uniform_linear(self.seq_len, out_features)
            else:
                if self.individual:
                    self.linear_seasonal = nn.ModuleList(
                        [
                            _make_uniform_linear(self.seq_len, out_features)
                            for _ in range(self.total_channels)
                        ]
                    )
                    self.linear_trend = nn.ModuleList(
                        [
                            _make_uniform_linear(self.seq_len, out_features)
                            for _ in range(self.total_channels)
                        ]
                    )
                else:
                    self.linear_seasonal = _make_uniform_linear(self.seq_len, out_features)
                    self.linear_trend = _make_uniform_linear(self.seq_len, out_features)
                if self.per_horizon_channel_agg:
                    self.channel_agg_h = nn.Parameter(
                        torch.full(
                            (self.horizon, self.total_channels),
                            1.0 / float(self.total_channels),
                        )
                    )
                    self.channel_agg_bias = nn.Parameter(torch.zeros(self.horizon, 1))
                else:
                    self.channel_agg = _make_uniform_linear(self.total_channels, 1)

        self.horizon_scale_head: NeuralHorizonScaleHead | None = (
            NeuralHorizonScaleHead(
                horizon=self.horizon,
                hidden_dim=self.scale_head_hidden,
                max_log_scale=self.max_log_scale,
                scale_source=self.scale_source,
                scale_feature_mode=self.scale_feature_mode,
                d_enc=(self.d_repr if self.scale_use_enc_repr else 0),
                use_news_scale=self.use_news_scale,
            )
            if self.use_horizon_scale_head
            else None
        )
        _register_horizon_buffers(self, self.horizon)

    def _forward_legacy_linear(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_num = _prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = _channel_instance_norm(x_num, norm_scope=self.norm_scope)
        bsz = x_num.size(0)
        seasonal, trend = self.decomp(x_num)  # [B, L, C], [B, L, C]

        if self.target_only_readout:
            assert isinstance(self.linear_seasonal, nn.Linear)
            assert isinstance(self.linear_trend, nn.Linear)
            out_target = self.linear_seasonal(seasonal[:, :, 0]) + self.linear_trend(
                trend[:, :, 0]
            )  # [B, H * Q]
            return out_target.reshape(bsz, self.horizon, self.n_quantiles)

        s_ch = seasonal.transpose(1, 2)  # [B, C, L]
        t_ch = trend.transpose(1, 2)  # [B, C, L]
        if self.individual:
            assert isinstance(self.linear_seasonal, nn.ModuleList)
            assert isinstance(self.linear_trend, nn.ModuleList)
            per_ch = torch.stack(
                [
                    self.linear_seasonal[c](s_ch[:, c, :]) + self.linear_trend[c](t_ch[:, c, :])
                    for c in range(self.total_channels)
                ],
                dim=1,
            )  # [B, C, H * Q]
        else:
            assert isinstance(self.linear_seasonal, nn.Linear)
            assert isinstance(self.linear_trend, nn.Linear)
            per_ch = self.linear_seasonal(s_ch) + self.linear_trend(t_ch)  # [B, C, H * Q]
        if self.per_horizon_channel_agg:
            assert self.channel_agg_h is not None and self.channel_agg_bias is not None
            per_ch_hq = per_ch.view(
                bsz, self.total_channels, self.horizon, self.n_quantiles
            )  # [B, C, H, Q]
            agg_w = self.channel_agg_h.to(device=per_ch.device, dtype=per_ch.dtype)
            agg_b = self.channel_agg_bias.to(device=per_ch.device, dtype=per_ch.dtype)
            out_hq = torch.einsum("bchq,hc->bhq", per_ch_hq, agg_w) + agg_b
            assert out_hq.shape == (bsz, self.horizon, self.n_quantiles)
            return out_hq
        assert self.channel_agg is not None
        mixed_q = self.channel_agg(per_ch.transpose(1, 2)).squeeze(-1)  # [B, H * Q]
        return mixed_q.reshape(bsz, self.horizon, self.n_quantiles)

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, 1, d_token]`` representation tokens."""
        del revin_sigma, regime_stats
        if self.token_seasonal is None or self.token_trend is None:
            raw_q = self._forward_legacy_linear(x_endo, x_exo=x_exo)
            tok = raw_q.reshape(x_endo.size(0), 1, self.d_token)
            assert tok.shape == (x_endo.size(0), 1, self.d_token)
            return tok

        x_num = _prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = _channel_instance_norm(x_num, norm_scope=self.norm_scope)
        seasonal, trend = self.decomp(x_num)  # [B, L, C], [B, L, C]
        if self.target_only_readout:
            feat = self.token_seasonal(seasonal[:, :, 0]) + self.token_trend(
                trend[:, :, 0]
            )  # [B, d_model]
        else:
            assert self.token_channel_agg is not None
            per_ch_feat = self.token_seasonal(seasonal.transpose(1, 2)) + self.token_trend(
                trend.transpose(1, 2)
            )  # [B, C, d_model]
            feat = self.token_channel_agg(per_ch_feat.transpose(1, 2)).squeeze(-1)  # [B, d_model]
        tokens = feat.unsqueeze(1)  # [B, 1, d_model]
        assert tokens.shape == (x_endo.size(0), 1, self.d_token)
        return tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, 1, d_token]`` tokens to ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (1, self.d_token), (
            f"Expected tokens [B, 1, {self.d_token}], got {tuple(tokens.shape)}"
        )
        return tokens.reshape(tokens.size(0), self.d_repr)

    def encode_repr(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, d_repr]`` representation."""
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
        if self.head is not None:
            return self.head(h_repr).reshape(bsz, self.horizon, self.n_quantiles)
        return h_repr.reshape(bsz, self.horizon, self.n_quantiles)

    def forward_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return unsorted standardized quantiles ``q_tilde [B, H, Q]``."""
        if self.token_seasonal is None or self.token_trend is None:
            return self._forward_legacy_linear(x_endo, x_exo=x_exo)
        resolved_regime = (
            compute_causal_revin_regime_stats(
                x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
            )
            if self.direct_head is not None
            else regime_stats
        )
        h_repr = self.encode_repr(
            x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
        )
        return self.project_repr_to_standardized_quantiles(h_repr, regime_stats=resolved_regime)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_standardized(x_endo, x_exo=x_exo)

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
        return _denormalize_baseline_quantiles(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            horizon_scale_head=self.horizon_scale_head,
            scale_source=self.scale_source,
            h_steps_buf=self._h_steps,
            sqrt_h_buf=self._sqrt_h_steps,
            head_type=self.head_type,
            is_training=self.training,
            apply_eval_sort=apply_eval_sort,
            h_enc=h_enc,
            news_scale_feats=news_scale_feats,
        )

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
        news_scale_feats: torch.Tensor | None = None,
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] (+ optional x_exo) -> [B, H, Q]."""
        del x_text, _unused_kwargs
        h_enc: torch.Tensor | None = None
        if self.scale_use_enc_repr:
            resolved_regime = (
                compute_causal_revin_regime_stats(
                    x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
                )
                if self.direct_head is not None
                else regime_stats
            )
            h_enc = self.encode_repr(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
            )
            q_tilde = self.project_repr_to_standardized_quantiles(
                h_enc, regime_stats=resolved_regime
            )
        else:
            q_tilde = self.forward_standardized(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=regime_stats
            )
        return self.denormalize_standardized(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            apply_eval_sort=True,
            h_enc=h_enc,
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
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        del _unused_kwargs
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
        )


class PatchTSTQR(nn.Module):
    """Channel-independent PatchTST quantile forecaster [PatchTST.pdf | p. 4-5 | Fig. 1]."""

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self,
        seq_len: int = 96,
        horizon: int = 10,
        d_endo: int = 3,
        d_exo: int = 19,
        patch_len: int = 16,
        patch_stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        use_instance_norm: bool = True,
        per_horizon_channel_agg: bool = False,
        norm_scope: NormScope = "all",
        channel_readout: Literal["legacy_agg", "target_only", "weighted_concat"] = "legacy_agg",
        head_dropout: float = 0.0,
        post_ln: bool = False,
        head_type: Literal["linear", "direct_iqf", "direct_htqf"] = "linear",
        direct_head_hidden: int = 64,
        use_horizon_scale_head: bool = False,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = "revin_neural",
        scale_head_hidden: int = 32,
        max_log_scale: float = 1.0,
        htqf_a: float = 4.0,
        *,
        student_t_df: float = 5.0,
        student_t_df_end: float | None = None,
        init_residual_scale: float | None = 0.1,
        out_proj_init_std: float | None = None,
        scale_feature_mode: Literal["legacy4", "asym_har_v2"] = "legacy4",
        scale_use_enc_repr: bool = False,
        use_news_scale: bool = False,
        pool_mode: Literal["flatten", "mean_last"] = "flatten",
    ) -> None:
        super().__init__()
        if seq_len < patch_len or patch_len < 1 or patch_stride < 1:
            raise ValueError(
                f"Invalid patching params: seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride}"
            )
        if horizon < 1 or d_endo < 1 or d_exo < 0 or d_model < 1 or e_layers < 1 or d_ff < 1:
            raise ValueError("horizon, d_endo, d_model, e_layers, d_ff must be >= 1 and d_exo >= 0")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if norm_scope not in _VALID_NORM_SCOPES:
            raise ValueError(
                f"Unsupported norm_scope {norm_scope!r}; expected one of {_VALID_NORM_SCOPES}"
            )
        if channel_readout not in ("legacy_agg", "target_only", "weighted_concat"):
            raise ValueError(
                f"Unsupported channel_readout {channel_readout!r}; "
                "expected 'legacy_agg', 'target_only', or 'weighted_concat'"
            )
        if head_type not in ("linear", "direct_iqf", "direct_htqf"):
            raise ValueError(
                f"Unsupported head_type {head_type!r}; expected 'linear', 'direct_iqf', or 'direct_htqf'"
            )
        if pool_mode not in ("flatten", "mean_last"):
            raise ValueError(
                f"Unsupported pool_mode {pool_mode!r}; expected 'flatten' or 'mean_last'"
            )
        if not (0.0 <= float(head_dropout) < 1.0):
            raise ValueError(f"head_dropout must lie in [0, 1), got {head_dropout}")
        if int(direct_head_hidden) < 1 or int(scale_head_hidden) < 1:
            raise ValueError("direct_head_hidden and scale_head_hidden must be >= 1")
        if not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError(f"max_log_scale must be finite and > 0.0, got {max_log_scale}")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        self.d_model = int(d_model)
        # [PatchTST.pdf | p. 4; TSLib Embed.py:171] ReplicationPad1d((0, S)) -> floor((L + S - P)/S) + 1
        self.n_patches = (self.seq_len + self.patch_stride - self.patch_len) // self.patch_stride + 1
        self.quantiles = _validate_quantiles(quantiles, strict=(head_type != "linear"))
        self.n_quantiles = len(self.quantiles)
        self.use_instance_norm = bool(use_instance_norm)
        self.per_horizon_channel_agg = bool(per_horizon_channel_agg)
        self.norm_scope: NormScope = norm_scope
        self.channel_readout: Literal["legacy_agg", "target_only", "weighted_concat"] = (
            channel_readout
        )
        self.head_dropout_p = float(head_dropout)
        self.post_ln = bool(post_ln)
        self.head_type: Literal["linear", "direct_iqf", "direct_htqf"] = head_type
        self.direct_head_hidden = int(direct_head_hidden)
        self.use_horizon_scale_head = bool(use_horizon_scale_head)
        self.scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = scale_source
        self.scale_head_hidden = int(scale_head_hidden)
        self.max_log_scale = float(max_log_scale)
        self.htqf_a = float(htqf_a)
        self.student_t_df = float(student_t_df)
        self.student_t_df_end = None if student_t_df_end is None else float(student_t_df_end)
        self.init_residual_scale = (
            None if init_residual_scale is None else float(init_residual_scale)
        )
        self.out_proj_init_std = None if out_proj_init_std is None else float(out_proj_init_std)
        self.scale_feature_mode: Literal["legacy4", "asym_har_v2"] = scale_feature_mode
        self.scale_use_enc_repr = bool(scale_use_enc_repr)
        self.use_news_scale = bool(use_news_scale)
        self.pool_mode: Literal["flatten", "mean_last"] = pool_mode

        self.d_token = self.d_model
        self.d_repr = (
            2 * self.d_model if self.pool_mode == "mean_last" else self.n_patches * self.d_model
        )

        self.patch_proj = nn.Linear(self.patch_len, self.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, self.d_model) * 0.02)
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
        encoder_norm = nn.LayerNorm(self.d_model)
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=encoder_norm,
            enable_nested_tensor=False,
        )
        self.head_drop = nn.Dropout(self.head_dropout_p)

        if self.head_type == "linear":
            self.head: nn.Linear | None = nn.Linear(
                self.d_repr, self.horizon * self.n_quantiles
            )
            self.direct_head: DirectIQFHead | DirectHTQFHead | None = None
        else:
            self.head = None
            self.direct_head = _build_optional_direct_head(
                head_type=self.head_type,
                d_in=self.d_repr,
                horizon=self.horizon,
                quantiles=self.quantiles,
                hidden_dim=self.direct_head_hidden,
                dropout=dropout,
                htqf_a=self.htqf_a,
                student_t_df=self.student_t_df,
                student_t_df_end=self.student_t_df_end,
                init_residual_scale=self.init_residual_scale,
                out_proj_init_std=self.out_proj_init_std,
            )

        self.channel_agg: nn.Linear | None = None
        self.channel_agg_h: nn.Parameter | None = None
        self.channel_agg_bias: nn.Parameter | None = None
        self.channel_weights: nn.Parameter | None = None

        if self.channel_readout == "target_only":
            pass
        elif self.channel_readout == "weighted_concat":
            self.channel_weights = nn.Parameter(
                torch.full((self.total_channels,), 1.0 / float(self.total_channels))
            )
        else:
            if self.per_horizon_channel_agg and self.head_type == "linear":
                self.channel_agg_h = nn.Parameter(
                    torch.full(
                        (self.horizon, self.total_channels),
                        1.0 / float(self.total_channels),
                    )
                )
                self.channel_agg_bias = nn.Parameter(torch.zeros(self.horizon, 1))
            else:
                self.channel_agg = nn.Linear(self.total_channels, 1)

        self.horizon_scale_head: NeuralHorizonScaleHead | None = (
            NeuralHorizonScaleHead(
                horizon=self.horizon,
                hidden_dim=self.scale_head_hidden,
                max_log_scale=self.max_log_scale,
                scale_source=self.scale_source,
                scale_feature_mode=self.scale_feature_mode,
                d_enc=(self.d_repr if self.scale_use_enc_repr else 0),
                use_news_scale=self.use_news_scale,
            )
            if self.use_horizon_scale_head
            else None
        )
        _register_horizon_buffers(self, self.horizon)

    def _encode_patch_channels(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        *,
        target_only: bool,
    ) -> torch.Tensor:
        x_num = _prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = _channel_instance_norm(x_num, norm_scope=self.norm_scope)
        bsz = x_num.size(0)
        x_sel = x_num[:, :, 0:1] if target_only else x_num
        n_ch = 1 if target_only else self.total_channels

        tail = x_sel[:, -1:, :].expand(-1, self.patch_stride, -1)  # [B, S, C_sel]
        x_padded = torch.cat([x_sel, tail], dim=1)  # [B, L + S, C_sel]
        x_ci = x_padded.transpose(1, 2).reshape(bsz * n_ch, self.seq_len + self.patch_stride)
        patches = x_ci.unfold(
            dimension=1, size=self.patch_len, step=self.patch_stride
        )  # [B * C_sel, N_p, P]
        assert patches.shape == (bsz * n_ch, self.n_patches, self.patch_len)

        pos_emb = self.pos_emb.to(device=patches.device, dtype=patches.dtype)
        tokens = self.embed_dropout(self.patch_proj(patches) + pos_emb)  # [B * C_sel, N_p, D]
        encoded = self.encoder(tokens)  # [B * C_sel, N_p, D]
        if target_only:
            assert encoded.shape == (bsz, self.n_patches, self.d_model)
            return encoded
        return encoded.reshape(bsz, self.total_channels, self.n_patches, self.d_model)

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, N_p, d_model]`` patch tokens."""
        del revin_sigma, regime_stats
        bsz = x_endo.size(0)
        if self.channel_readout == "target_only":
            tokens = self._encode_patch_channels(x_endo, x_exo, target_only=True)
            assert tokens.shape == (bsz, self.n_patches, self.d_token)
            return tokens

        encoded_4d = self._encode_patch_channels(x_endo, x_exo, target_only=False)
        if self.channel_readout == "weighted_concat":
            assert self.channel_weights is not None
            w = self.channel_weights.to(device=encoded_4d.device, dtype=encoded_4d.dtype)
            tokens = torch.einsum("bcnd,c->bnd", encoded_4d, w)
            assert tokens.shape == (bsz, self.n_patches, self.d_token)
            return tokens

        if self.channel_agg is not None:
            tokens = self.channel_agg(encoded_4d.permute(0, 2, 3, 1)).squeeze(-1)
        else:
            tokens = encoded_4d[:, 0, :, :]
        assert tokens.shape == (bsz, self.n_patches, self.d_token)
        return tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, N_p, d_model]`` tokens with head dropout -> ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_patches, self.d_token), (
            f"Expected tokens [B, {self.n_patches}, {self.d_token}], got {tuple(tokens.shape)}"
        )
        if self.pool_mode == "mean_last":
            pooled = torch.cat([tokens.mean(dim=1), tokens[:, -1, :]], dim=-1)
            out = self.head_drop(pooled)
            assert out.shape == (tokens.size(0), self.d_repr)
            return out
        return self.head_drop(tokens.reshape(tokens.size(0), self.d_repr))

    def encode_repr(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, N_p * d_model]`` representation."""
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
        assert self.head is not None
        return self.head(h_repr).reshape(bsz, self.horizon, self.n_quantiles)

    def forward_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return unsorted standardized quantiles ``q_tilde [B, H, Q]``."""
        if self.channel_readout == "legacy_agg" and self.head_type == "linear":
            bsz = x_endo.size(0)
            encoded_4d = self._encode_patch_channels(x_endo, x_exo, target_only=False)
            flat_z = self.pool_tokens_to_repr(
                encoded_4d.reshape(bsz * self.total_channels, self.n_patches, self.d_model)
            )
            assert self.head is not None
            per_channel_q = self.head(flat_z).reshape(
                bsz, self.total_channels, self.horizon * self.n_quantiles
            )  # [B, C, H * Q]
            if self.per_horizon_channel_agg:
                assert self.channel_agg_h is not None and self.channel_agg_bias is not None
                per_ch_hq = per_channel_q.view(
                    bsz, self.total_channels, self.horizon, self.n_quantiles
                )  # [B, C, H, Q]
                agg_w = self.channel_agg_h.to(device=per_channel_q.device, dtype=per_channel_q.dtype)
                agg_b = self.channel_agg_bias.to(
                    device=per_channel_q.device, dtype=per_channel_q.dtype
                )
                out_hq = torch.einsum("bchq,hc->bhq", per_ch_hq, agg_w) + agg_b
                assert out_hq.shape == (bsz, self.horizon, self.n_quantiles)
                return out_hq
            assert self.channel_agg is not None
            mixed_q = self.channel_agg(per_channel_q.transpose(1, 2)).squeeze(-1)  # [B, H * Q]
            return mixed_q.reshape(bsz, self.horizon, self.n_quantiles)

        resolved_regime = (
            compute_causal_revin_regime_stats(
                x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
            )
            if self.direct_head is not None
            else regime_stats
        )
        h_repr = self.encode_repr(
            x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
        )
        return self.project_repr_to_standardized_quantiles(h_repr, regime_stats=resolved_regime)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_standardized(x_endo, x_exo=x_exo)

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
        return _denormalize_baseline_quantiles(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            horizon_scale_head=self.horizon_scale_head,
            scale_source=self.scale_source,
            h_steps_buf=self._h_steps,
            sqrt_h_buf=self._sqrt_h_steps,
            head_type=self.head_type,
            is_training=self.training,
            apply_eval_sort=apply_eval_sort,
            h_enc=h_enc,
            news_scale_feats=news_scale_feats,
        )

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
        news_scale_feats: torch.Tensor | None = None,
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] (+ optional x_exo) -> [B, H, Q]."""
        del x_text, _unused_kwargs
        h_enc: torch.Tensor | None = None
        if self.scale_use_enc_repr:
            resolved_regime = (
                compute_causal_revin_regime_stats(
                    x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
                )
                if self.direct_head is not None
                else regime_stats
            )
            h_enc = self.encode_repr(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
            )
            q_tilde = self.project_repr_to_standardized_quantiles(
                h_enc, regime_stats=resolved_regime
            )
        else:
            q_tilde = self.forward_standardized(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=regime_stats
            )
        return self.denormalize_standardized(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            apply_eval_sort=True,
            h_enc=h_enc,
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
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        del _unused_kwargs
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
        )


class iTransformerQR(nn.Module):
    """Inverted variate-token Transformer quantile forecaster [iTransformer.pdf | p. 4 | Eq. (1)]."""

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self,
        seq_len: int = 96,
        horizon: int = 10,
        d_endo: int = 3,
        d_exo: int = 19,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        use_instance_norm: bool = True,
        use_variate_emb: bool = False,
        norm_scope: NormScope = "all",
        post_ln: bool = False,
        head_type: Literal["linear", "direct_iqf", "direct_htqf"] = "linear",
        direct_head_hidden: int = 64,
        use_horizon_scale_head: bool = False,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = "revin_neural",
        scale_head_hidden: int = 32,
        max_log_scale: float = 1.0,
        htqf_a: float = 4.0,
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
    ) -> None:
        super().__init__()
        if seq_len < 1 or horizon < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len, horizon, d_endo must be >= 1 and d_exo >= 0")
        if d_model < 1 or e_layers < 1 or d_ff < 1 or d_model % n_heads != 0:
            raise ValueError("Invalid Transformer dimensions or n_heads divisibility")
        if exo_subset not in ("all", "vol_macro"):
            raise ValueError(
                f"Unsupported exo_subset {exo_subset!r}; expected 'all' or 'vol_macro'"
            )
        if not (0.0 <= float(variate_dropout) < 1.0):
            raise ValueError(f"variate_dropout must lie in [0, 1), got {variate_dropout}")
        if norm_scope not in _VALID_NORM_SCOPES:
            raise ValueError(
                f"Unsupported norm_scope {norm_scope!r}; expected one of {_VALID_NORM_SCOPES}"
            )
        if head_type not in ("linear", "direct_iqf", "direct_htqf"):
            raise ValueError(
                f"Unsupported head_type {head_type!r}; expected 'linear', 'direct_iqf', or 'direct_htqf'"
            )
        if int(direct_head_hidden) < 1 or int(scale_head_hidden) < 1:
            raise ValueError("direct_head_hidden and scale_head_hidden must be >= 1")
        if not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError(f"max_log_scale must be finite and > 0.0, got {max_log_scale}")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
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
        self.d_token = self.d_model
        self.d_repr = self.d_model
        self.quantiles = _validate_quantiles(quantiles, strict=(head_type != "linear"))
        self.n_quantiles = len(self.quantiles)
        self.use_instance_norm = bool(use_instance_norm)
        self.use_variate_emb = bool(use_variate_emb)
        self.norm_scope: NormScope = norm_scope
        self.post_ln = bool(post_ln)
        self.head_type: Literal["linear", "direct_iqf", "direct_htqf"] = head_type
        self.direct_head_hidden = int(direct_head_hidden)
        self.use_horizon_scale_head = bool(use_horizon_scale_head)
        self.scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = scale_source
        self.scale_head_hidden = int(scale_head_hidden)
        self.max_log_scale = float(max_log_scale)
        self.htqf_a = float(htqf_a)
        self.student_t_df = float(student_t_df)
        self.student_t_df_end = None if student_t_df_end is None else float(student_t_df_end)
        self.init_residual_scale = (
            None if init_residual_scale is None else float(init_residual_scale)
        )
        self.out_proj_init_std = None if out_proj_init_std is None else float(out_proj_init_std)
        self.scale_feature_mode: Literal["legacy4", "asym_har_v2"] = scale_feature_mode
        self.scale_use_enc_repr = bool(scale_use_enc_repr)
        self.use_news_scale = bool(use_news_scale)

        # [iTransformer_2024.pdf | p. 4 | Eq. (1)] Variate tokenization + optional variate ID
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

        if self.head_type == "linear":
            self.head: nn.Linear | None = nn.Linear(
                self.d_model, self.horizon * self.n_quantiles
            )
            self.direct_head: DirectIQFHead | DirectHTQFHead | None = None
        else:
            self.head = None
            self.direct_head = _build_optional_direct_head(
                head_type=self.head_type,
                d_in=self.d_repr,
                horizon=self.horizon,
                quantiles=self.quantiles,
                hidden_dim=self.direct_head_hidden,
                dropout=dropout,
                htqf_a=self.htqf_a,
                student_t_df=self.student_t_df,
                student_t_df_end=self.student_t_df_end,
                init_residual_scale=self.init_residual_scale,
                out_proj_init_std=self.out_proj_init_std,
            )

        self.horizon_scale_head: NeuralHorizonScaleHead | None = (
            NeuralHorizonScaleHead(
                horizon=self.horizon,
                hidden_dim=self.scale_head_hidden,
                max_log_scale=self.max_log_scale,
                scale_source=self.scale_source,
                scale_feature_mode=self.scale_feature_mode,
                d_enc=(self.d_repr if self.scale_use_enc_repr else 0),
                use_news_scale=self.use_news_scale,
            )
            if self.use_horizon_scale_head
            else None
        )
        _register_horizon_buffers(self, self.horizon)

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into target variate token ``[B, 1, d_model]``."""
        del revin_sigma, regime_stats
        x_exo_enc = x_exo
        if x_exo_enc is not None and self._exo_indices is not None:
            assert x_exo_enc.shape == (x_endo.size(0), self.seq_len, self.d_exo), (
                f"Expected x_exo shape {(x_endo.size(0), self.seq_len, self.d_exo)}, "
                f"got {tuple(x_exo_enc.shape)}"
            )
            x_exo_enc = x_exo_enc[:, :, list(self._exo_indices)]
        x_num = _prepare_numerical_input(x_endo, x_exo_enc, self.seq_len, self.d_endo, self.eff_d_exo)
        if self.use_instance_norm:
            x_num = _channel_instance_norm(x_num, norm_scope=self.norm_scope)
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
        """Pool ``[B, 1, d_model]`` target variate token -> ``[B, d_model]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (1, self.d_token), (
            f"Expected tokens [B, 1, {self.d_token}], got {tuple(tokens.shape)}"
        )
        return tokens.reshape(tokens.size(0), self.d_repr)

    def encode_repr(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into target variate representation ``[B, d_model]``."""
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
        """Project ``h_repr [B, d_model]`` to standardized quantiles ``q_tilde [B, H, Q]``."""
        assert h_repr.ndim == 2 and h_repr.size(1) == self.d_repr, (
            f"Expected h_repr [B, {self.d_repr}], got {tuple(h_repr.shape)}"
        )
        bsz = h_repr.size(0)
        if self.direct_head is not None:
            out = self.direct_head(h_repr, regime_stats=regime_stats)
            assert out.shape == (bsz, self.horizon, self.n_quantiles)
            return out
        assert self.head is not None
        return self.head(h_repr).reshape(bsz, self.horizon, self.n_quantiles)

    def forward_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return unsorted standardized quantiles ``q_tilde [B, H, Q]``."""
        resolved_regime = (
            compute_causal_revin_regime_stats(
                x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
            )
            if self.direct_head is not None
            else regime_stats
        )
        h_repr = self.encode_repr(
            x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
        )
        return self.project_repr_to_standardized_quantiles(h_repr, regime_stats=resolved_regime)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_standardized(x_endo, x_exo=x_exo)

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
        return _denormalize_baseline_quantiles(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            horizon_scale_head=self.horizon_scale_head,
            scale_source=self.scale_source,
            h_steps_buf=self._h_steps,
            sqrt_h_buf=self._sqrt_h_steps,
            head_type=self.head_type,
            is_training=self.training,
            apply_eval_sort=apply_eval_sort,
            h_enc=h_enc,
            news_scale_feats=news_scale_feats,
        )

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
        news_scale_feats: torch.Tensor | None = None,
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] (+ optional x_exo) -> [B, H, Q]."""
        del x_text, _unused_kwargs
        h_enc: torch.Tensor | None = None
        if self.scale_use_enc_repr:
            resolved_regime = (
                compute_causal_revin_regime_stats(
                    x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
                )
                if self.direct_head is not None
                else regime_stats
            )
            h_enc = self.encode_repr(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=resolved_regime
            )
            q_tilde = self.project_repr_to_standardized_quantiles(
                h_enc, regime_stats=resolved_regime
            )
        else:
            q_tilde = self.forward_standardized(
                x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=regime_stats
            )
        return self.denormalize_standardized(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
            apply_eval_sort=True,
            h_enc=h_enc,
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
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        del _unused_kwargs
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
        )


class TimeMMDLateFusionWrapper(nn.Module):
    """Model-agnostic Late Fusion wrapper [Time-MMD.pdf | p. 6-7, 26 | Fig. 5]."""

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self,
        backbone: nn.Module,
        seq_len: int = 96,
        horizon: int = 10,
        d_text: int = 17,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        weight_text_init: float = 0.1,
    ) -> None:
        super().__init__()
        if seq_len < 1 or horizon < 1 or d_text < 1 or hidden_dim < 1:
            raise ValueError("seq_len, horizon, d_text, hidden_dim must be >= 1")

        self.backbone = backbone
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_text = int(d_text)
        self.hidden_dim = int(hidden_dim)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)

        backbone_horizon = getattr(backbone, "horizon", None)
        if backbone_horizon is not None and int(backbone_horizon) != self.horizon:
            raise ValueError(
                f"Backbone horizon {backbone_horizon} does not match wrapper horizon {self.horizon}"
            )
        backbone_quantiles = getattr(backbone, "quantiles", None)
        if (
            backbone_quantiles is not None
            and tuple(float(q) for q in backbone_quantiles) != self.quantiles
        ):
            raise ValueError("Backbone quantiles do not match wrapper quantiles")

        self.text_proj = nn.Sequential(
            nn.Linear(self.d_text, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal_pool = nn.Linear(self.seq_len, 1)
        self.text_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.horizon * self.n_quantiles),
        )

        # [Time-MMD.pdf | p. 7 & 26] Learnable linear weighting initialized to favor numerical backbone
        self.weight_num = nn.Parameter(torch.ones(1))
        self.weight_text = nn.Parameter(torch.full((1,), float(weight_text_init)))
        _register_horizon_buffers(self, self.horizon)

    def _forward_backbone_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        forward_std = getattr(self.backbone, "forward_standardized", None)
        if callable(forward_std):
            return cast(
                torch.Tensor,
                forward_std(
                    x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    regime_stats=regime_stats,
                ),
            )
        forward_raw = getattr(self.backbone, "_forward_raw", None)
        if callable(forward_raw):
            return cast(torch.Tensor, forward_raw(x_endo, x_exo=x_exo))
        if isinstance(self.backbone, TimeXerQR) and self.backbone.head is not None:
            return self.backbone._forward_raw(
                x_endo,
                x_exo=x_exo,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
            )
        return cast(
            torch.Tensor,
            self.backbone(
                x_endo,
                x_exo=x_exo,
                x_text=None,
                revin_mu=None,
                revin_sigma=None,
            ),
        )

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
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Combine unimodal backbone and pooled text branch before single denorm + eval sort."""
        del _unused_kwargs
        if x_text is None:
            raise ValueError("x_text is required for TimeMMDLateFusionWrapper")
        bsz = x_endo.size(0)
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )

        q_num_tilde = self._forward_backbone_standardized(
            x_endo, x_exo=x_exo, revin_sigma=revin_sigma, regime_stats=regime_stats
        )  # [B, H, Q]
        assert q_num_tilde.shape == (bsz, self.horizon, self.n_quantiles)

        txt_feat = self.text_proj(x_text)  # [B, L, hidden_dim]
        txt_pooled = self.temporal_pool(txt_feat.transpose(1, 2)).squeeze(-1)  # [B, hidden_dim]
        q_txt_tilde = self.text_head(txt_pooled).reshape(
            bsz, self.horizon, self.n_quantiles
        )  # [B, H, Q]

        w_num = self.weight_num.to(device=q_num_tilde.device, dtype=q_num_tilde.dtype)
        w_txt = self.weight_text.to(device=q_num_tilde.device, dtype=q_num_tilde.dtype)
        q_tilde = w_num * q_num_tilde + w_txt * q_txt_tilde  # [B, H, Q]

        denorm_fn = getattr(self.backbone, "denormalize_standardized", None)
        if callable(denorm_fn):
            q_hat = cast(
                torch.Tensor,
                denorm_fn(
                    q_tilde,
                    x_endo=x_endo,
                    x_exo=x_exo,
                    revin_mu=revin_mu,
                    revin_sigma=revin_sigma,
                    gjr_cum_sigma=gjr_cum_sigma,
                    regime_stats=regime_stats,
                    apply_eval_sort=False,
                ),
            )
        else:
            q_hat = _diffusion_denormalize(
                q_tilde, revin_mu, revin_sigma, self._h_steps, self._sqrt_h_steps
            )
        if not self.training:
            q_hat = torch.sort(q_hat, dim=-1).values
        assert q_hat.shape == (bsz, self.horizon, self.n_quantiles)
        return q_hat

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
        **_unused_kwargs: object,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        del _unused_kwargs
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
        )


try:
    from src.models.multimodal_fusion import (  # type: ignore[import-not-found,import-untyped,no-redef,assignment]
        TimeMMDLateFusionWrapper as TimeMMDLateFusionWrapper,  # noqa: PLC0414
    )
except ImportError:
    pass
