"""Stage 1 neural quantile baselines and Time-MMD Late Fusion wrapper (H=10, Q=15).

Grounded in:
- [models/TSmodels/Linear.pdf | p. 3-4 | Sec. 3] (DLinear moving-average decomposition)
- [models/TSmodels/PatchTST.pdf | p. 4-5 | Fig. 1 & Sec. 3] (Channel-independent patching)
- [models/TSmodels/SOTA/iTransformer_2024.pdf | p. 3-6 | Eq. (1) & Fig. 4] (Inverted variate tokenization)
- [models/TSmodels/SOTA/Moirai_2024.pdf | p. 4 | Sec. 3.1.2] (Variate identity disambiguation)
- [models/multimodal/Time-MMD.pdf | p. 6-7, 26 | Sec. 3.1-3.2 & Fig. 5] (Late fusion)
- [models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | p. 5 | Eq. (2.1)-(2.2)]
- [Articles/text/Драфт_отчета_v6.md | Sec. 2, 3.3, 5.1]
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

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


def _channel_instance_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Detached per-window, per-channel instance normalization along time [B, L, C]."""
    assert x.ndim == 3, f"Expected [B, L, C] tensor, got {tuple(x.shape)}"
    x_stat = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    means = x_stat.mean(dim=1, keepdim=True).detach()
    stdev = torch.sqrt(torch.var(x_stat, dim=1, keepdim=True, unbiased=False) + eps).detach()
    normed = (x_stat - means) / stdev
    return normed.to(dtype=x.dtype)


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


def _forward_panel_adapter(
    module: nn.Module,
    x_endo: torch.Tensor,
    x_exo: torch.Tensor | None,
    x_text: torch.Tensor | None,
    revin_mu: torch.Tensor | None,
    revin_sigma: torch.Tensor | None,
    horizon: int,
    n_quantiles: int,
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

    out_flat = module(
        x_endo_flat,
        x_exo=x_exo_flat,
        x_text=x_text_flat,
        revin_mu=mu_flat,
        revin_sigma=sigma_flat,
    )
    out = out_flat.reshape(b_dates, n_assets, horizon, n_quantiles)
    assert out.shape == (b_dates, n_assets, horizon, n_quantiles)
    return out


class _SeriesDecomp(nn.Module):
    """Moving-average trend/seasonal decomposition [Linear.pdf | p. 3-4 | Sec. 3]."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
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
    linear_seasonal: nn.Linear | nn.ModuleList
    linear_trend: nn.Linear | nn.ModuleList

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
    ) -> None:
        super().__init__()
        if seq_len < 1 or horizon < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len, horizon, d_endo must be >= 1 and d_exo >= 0")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.kernel_size = int(kernel_size)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.individual = bool(individual)
        self.per_horizon_channel_agg = bool(per_horizon_channel_agg)

        self.decomp = _SeriesDecomp(self.kernel_size)
        out_features = self.horizon * self.n_quantiles
        if self.individual:
            self.linear_seasonal = nn.ModuleList(
                [_make_uniform_linear(self.seq_len, out_features) for _ in range(self.total_channels)]
            )
            self.linear_trend = nn.ModuleList(
                [_make_uniform_linear(self.seq_len, out_features) for _ in range(self.total_channels)]
            )
        else:
            self.linear_seasonal = _make_uniform_linear(self.seq_len, out_features)
            self.linear_trend = _make_uniform_linear(self.seq_len, out_features)
        if self.per_horizon_channel_agg:
            self.channel_agg: nn.Linear | None = None
            self.channel_agg_h: nn.Parameter | None = nn.Parameter(
                torch.full(
                    (self.horizon, self.total_channels),
                    1.0 / float(self.total_channels),
                )
            )
            self.channel_agg_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.horizon, 1)
            )
        else:
            self.channel_agg = _make_uniform_linear(self.total_channels, 1)
            self.channel_agg_h = None
            self.channel_agg_bias = None
        _register_horizon_buffers(self, self.horizon)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_num = _prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        bsz = x_num.size(0)
        seasonal, trend = self.decomp(x_num)  # [B, L, C], [B, L, C]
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

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] (+ optional x_exo) -> [B, H, Q]."""
        del x_text  # Unimodal Level 1 baseline ignores text input
        q_tilde = self._forward_raw(x_endo, x_exo=x_exo)
        q_hat = _diffusion_denormalize(
            q_tilde, revin_mu, revin_sigma, self._h_steps, self._sqrt_h_steps
        )
        # [Chernozhukov_2010 | p. 5] Sort strictly in eval() so lambda_cross keeps gradients
        if not self.training:
            q_hat = torch.sort(q_hat, dim=-1).values
        assert q_hat.shape == (x_endo.size(0), self.horizon, self.n_quantiles)
        return q_hat

    def forward_panel(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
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
    ) -> None:
        super().__init__()
        if seq_len < patch_len or patch_len < 1 or patch_stride < 1:
            raise ValueError(
                f"Invalid patching params: seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride}"
            )
        if (int(seq_len) - int(patch_len)) % int(patch_stride) != 0:
            raise ValueError(
                f"(seq_len - patch_len) must be divisible by patch_stride to prevent silent tail "
                f"truncation in unfold; got seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride} "
                f"(remainder={(int(seq_len) - int(patch_len)) % int(patch_stride)})"
            )
        if horizon < 1 or d_endo < 1 or d_exo < 0 or d_model < 1 or e_layers < 1 or d_ff < 1:
            raise ValueError("horizon, d_endo, d_model, e_layers, d_ff must be >= 1 and d_exo >= 0")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        self.d_model = int(d_model)
        # [PatchTST.pdf | p. 4] End-pad S repeated values of x_L -> N_p = floor((L - P)/S) + 2
        self.n_patches = (self.seq_len - self.patch_len) // self.patch_stride + 2
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.use_instance_norm = bool(use_instance_norm)
        self.per_horizon_channel_agg = bool(per_horizon_channel_agg)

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
            norm_first=True,
        )
        # [models/nonstationarity/Role_of_RevIN_Berthelier_2026.pdf | p. 9 | App. B]:
        # LayerNorm avoids biased BatchNorm running stats on non-i.i.d. time series.
        encoder_norm = nn.LayerNorm(self.d_model)
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=encoder_norm,
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(self.n_patches * self.d_model, self.horizon * self.n_quantiles)
        if self.per_horizon_channel_agg:
            self.channel_agg: nn.Linear | None = None
            self.channel_agg_h: nn.Parameter | None = nn.Parameter(
                torch.full(
                    (self.horizon, self.total_channels),
                    1.0 / float(self.total_channels),
                )
            )
            self.channel_agg_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.horizon, 1)
            )
        else:
            self.channel_agg = nn.Linear(self.total_channels, 1)
            self.channel_agg_h = None
            self.channel_agg_bias = None
        _register_horizon_buffers(self, self.horizon)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_num = _prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = _channel_instance_norm(x_num)
        bsz = x_num.size(0)

        # Pad S copies of last step along time and process all C channels independently
        tail = x_num[:, -1:, :].expand(-1, self.patch_stride, -1)  # [B, S, C]
        x_padded = torch.cat([x_num, tail], dim=1)  # [B, L + S, C]
        x_ci = x_padded.transpose(1, 2).reshape(bsz * self.total_channels, self.seq_len + self.patch_stride)
        patches = x_ci.unfold(
            dimension=1, size=self.patch_len, step=self.patch_stride
        )  # [B * C, N_p, P]
        assert patches.shape == (bsz * self.total_channels, self.n_patches, self.patch_len)

        pos_emb = self.pos_emb.to(device=patches.device, dtype=patches.dtype)
        tokens = self.embed_dropout(self.patch_proj(patches) + pos_emb)  # [B * C, N_p, D]
        encoded = self.encoder(tokens)  # [B * C, N_p, D]

        flat_z = encoded.reshape(bsz * self.total_channels, self.n_patches * self.d_model)
        per_channel_q = self.head(flat_z).reshape(
            bsz, self.total_channels, self.horizon * self.n_quantiles
        )  # [B, C, H * Q]
        if self.per_horizon_channel_agg:
            assert self.channel_agg_h is not None and self.channel_agg_bias is not None
            per_ch_hq = per_channel_q.view(
                bsz, self.total_channels, self.horizon, self.n_quantiles
            )  # [B, C, H, Q]
            agg_w = self.channel_agg_h.to(device=per_channel_q.device, dtype=per_channel_q.dtype)
            agg_b = self.channel_agg_bias.to(device=per_channel_q.device, dtype=per_channel_q.dtype)
            out_hq = torch.einsum("bchq,hc->bhq", per_ch_hq, agg_w) + agg_b
            assert out_hq.shape == (bsz, self.horizon, self.n_quantiles)
            return out_hq
        assert self.channel_agg is not None
        mixed_q = self.channel_agg(per_channel_q.transpose(1, 2)).squeeze(-1)  # [B, H * Q]
        return mixed_q.reshape(bsz, self.horizon, self.n_quantiles)

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] (+ optional x_exo) -> [B, H, Q]."""
        del x_text
        q_tilde = self._forward_raw(x_endo, x_exo=x_exo)
        q_hat = _diffusion_denormalize(
            q_tilde, revin_mu, revin_sigma, self._h_steps, self._sqrt_h_steps
        )
        if not self.training:
            q_hat = torch.sort(q_hat, dim=-1).values
        assert q_hat.shape == (x_endo.size(0), self.horizon, self.n_quantiles)
        return q_hat

    def forward_panel(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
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
    ) -> None:
        super().__init__()
        if seq_len < 1 or horizon < 1 or d_endo < 1 or d_exo < 0:
            raise ValueError("seq_len, horizon, d_endo must be >= 1 and d_exo >= 0")
        if d_model < 1 or e_layers < 1 or d_ff < 1 or d_model % n_heads != 0:
            raise ValueError("Invalid Transformer dimensions or n_heads divisibility")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.total_channels = self.d_endo + self.d_exo
        self.d_model = int(d_model)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.use_instance_norm = bool(use_instance_norm)
        self.use_variate_emb = bool(use_variate_emb)

        # [iTransformer_2024.pdf | p. 4 | Eq. (1)] Variate tokenization + optional variate ID
        self.variate_embed = nn.Linear(self.seq_len, self.d_model)
        self.variate_id_emb: nn.Parameter | None = (
            nn.Parameter(torch.randn(1, self.total_channels, self.d_model) * 0.02)
            if self.use_variate_emb
            else None
        )
        self.embed_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(self.d_model, self.horizon * self.n_quantiles)
        _register_horizon_buffers(self, self.horizon)

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_num = _prepare_numerical_input(x_endo, x_exo, self.seq_len, self.d_endo, self.d_exo)
        if self.use_instance_norm:
            x_num = _channel_instance_norm(x_num)
        bsz = x_num.size(0)
        raw_tokens = self.variate_embed(x_num.transpose(1, 2))  # [B, C, D]
        if self.variate_id_emb is not None:
            raw_tokens = raw_tokens + self.variate_id_emb.to(
                device=raw_tokens.device, dtype=raw_tokens.dtype
            )
        variate_tokens = self.embed_dropout(raw_tokens)  # [B, C, D]
        encoded = self.encoder(variate_tokens)  # [B, C, D]
        target_token = encoded[:, 0, :]  # [B, D] endogenous return variate token
        q_tilde = self.head(target_token).reshape(bsz, self.horizon, self.n_quantiles)  # [B, H, Q]
        return q_tilde

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] (+ optional x_exo) -> [B, H, Q]."""
        del x_text
        q_tilde = self._forward_raw(x_endo, x_exo=x_exo)
        q_hat = _diffusion_denormalize(
            q_tilde, revin_mu, revin_sigma, self._h_steps, self._sqrt_h_steps
        )
        if not self.training:
            q_hat = torch.sort(q_hat, dim=-1).values
        assert q_hat.shape == (x_endo.size(0), self.horizon, self.n_quantiles)
        return q_hat

    def forward_panel(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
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
        if backbone_quantiles is not None and tuple(float(q) for q in backbone_quantiles) != self.quantiles:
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
        self.weight_text = nn.Parameter(torch.full((1,), 0.1))
        _register_horizon_buffers(self, self.horizon)

    def _forward_backbone_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
    ) -> torch.Tensor:
        # Use unsorted standardized predictions when available so eval() sorting runs strictly once at exit
        forward_raw = getattr(self.backbone, "_forward_raw", None)
        if callable(forward_raw):
            return cast(torch.Tensor, forward_raw(x_endo, x_exo=x_exo))
        if isinstance(self.backbone, TimeXerQR) and self.backbone.head is not None:
            bsz, seq_len, d_endo = x_endo.shape
            assert seq_len == self.backbone.seq_len and d_endo == self.backbone.d_endo, (
                f"Expected x_endo [B, {self.backbone.seq_len}, {self.backbone.d_endo}], "
                f"got {tuple(x_endo.shape)}"
            )
            patches = x_endo.unfold(
                dimension=1, size=self.backbone.patch_len, step=self.backbone.patch_stride
            )
            patches_flat = patches.reshape(bsz, self.backbone.n_patches, d_endo * self.backbone.patch_len)
            pos_emb = self.backbone.pos_emb.to(device=x_endo.device, dtype=x_endo.dtype)
            patch_emb = self.backbone.embed_dropout(self.backbone.patch_proj(patches_flat) + pos_emb)
            g = self.backbone.global_token.expand(bsz, 1, self.backbone.d_model).to(
                dtype=x_endo.dtype
            )
            v_exo = self.backbone._encode_exogenous(bsz, x_exo, None)
            for layer in self.backbone.layers:
                patch_emb, g = layer(patch_emb, g, v_exo)
            enc_tokens = torch.cat([patch_emb, g], dim=1)
            flat_repr = enc_tokens.reshape(
                bsz, (self.backbone.n_patches + 1) * self.backbone.d_model
            )
            return self.backbone.head(flat_repr).reshape(
                bsz, self.backbone.horizon, self.backbone.n_quantiles
            )
        return self.backbone(
            x_endo,
            x_exo=x_exo,
            x_text=None,
            revin_mu=None,
            revin_sigma=None,
        )

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Combine unimodal backbone and pooled text branch before single denorm + eval sort."""
        if x_text is None:
            raise ValueError("x_text is required for TimeMMDLateFusionWrapper")
        bsz = x_endo.size(0)
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )

        q_num_tilde = self._forward_backbone_standardized(x_endo, x_exo=x_exo)  # [B, H, Q]
        assert q_num_tilde.shape == (bsz, self.horizon, self.n_quantiles)

        txt_feat = self.text_proj(x_text)  # [B, L, hidden_dim]
        txt_pooled = self.temporal_pool(txt_feat.transpose(1, 2)).squeeze(-1)  # [B, hidden_dim]
        q_txt_tilde = self.text_head(txt_pooled).reshape(
            bsz, self.horizon, self.n_quantiles
        )  # [B, H, Q]

        w_num = self.weight_num.to(device=q_num_tilde.device, dtype=q_num_tilde.dtype)
        w_txt = self.weight_text.to(device=q_num_tilde.device, dtype=q_num_tilde.dtype)
        q_tilde = w_num * q_num_tilde + w_txt * q_txt_tilde  # [B, H, Q]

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
    ) -> torch.Tensor:
        """Panel wrapper for [B_dates, N, L, d_endo] -> [B_dates, N, H, Q]."""
        return _forward_panel_adapter(
            self,
            x_endo,
            x_exo,
            x_text,
            revin_mu,
            revin_sigma,
            self.horizon,
            self.n_quantiles,
        )
