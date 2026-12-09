"""TimeMixer-QR: Multi-scale Past-Decomposable-Mixing (PDM) and Future-Multipredictor-Mixing (FMM)
distributional quantile forecaster for FNSPID Stage 1.

Literature & Reference Grounding
--------------------------------
- Wang et al. (ICLR 2024), *TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting*
  (`[models/TSmodels/TimeMixer.pdf | pp. 4-5 | Eqs. (1)-(6)]`).
- Official TSLib implementation: `thuml/Time-Series-Library/models/TimeMixer.py`.

Deliberate Stage 1 Adaptations
------------------------------
1. **Omission of per-window `Normalize` (`self.normalize_layers`) on volatility and exogenous
   channels:** In FNSPID Stage 1, the target return channel `x_endo[:, :, 0]` is already causally
   standardized by Selective RevIN (`ewma_full` / `pdv_asym`), non-negative intraday volatility
   channels (`parkinson_vol`, `gk_vol`) are scaled without mean-subtraction, and `x_exo` is
   causally standardized by `RobustExoScaler`. Omitting TSLib's per-window instance normalization
   prevents erasing sustained crisis volatility regimes (e.g., 2022 bear market high-VIX levels).
2. **Multi-scale latent tokens `[B, M + 1, d_model]` replacing point-forecast projections:**
   Instead of TSLib's point-forecast `predict_layers(L_m -> pred_len) + projection_layer(d_model -> c_out)`,
   each scale `m in {0, ..., M}` projects its temporal axis `L_m -> 1` via `predict_layers[m]: Linear(L_m, 1)`
   to produce a single scale token `z_m in R^{B x 1 x d_model}` (e.g., `daily=60`, `weekly=30`,
   `monthly=15` at `L=60, M=2, W=2`). Concatenating across scales yields `encode_tokens -> [B, M + 1, d_model]`,
   enabling `MSGCACrossModalFusionWrapper` and `TimeMMDLateFusionWrapper` to fuse news across
   distinct temporal horizons before pooling (`fmm_pool_mode="sum"` matching FMM Eq. (6)
   `sum_{m=0}^M x_hat_m`, or `"concat"` / `"mean_last"`) into `DirectIQFHead` / `DirectHTQFHead`
   + `NeuralHorizonScaleHead(asym_har_v2)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from src.features.orthogonal_basis import EXO_VOL_MACRO_INDICES
from src.models.baselines_neural import (
    _build_optional_direct_head,
    _denormalize_baseline_quantiles,
    _forward_panel_adapter,
    _register_horizon_buffers,
)
from src.models.direct_quantile_heads import (
    DirectHTQFHead,
    DirectIQFHead,
    NeuralHorizonScaleHead,
    compute_causal_revin_regime_stats,
)
from src.models.quantile_losses import STAGE1_QUANTILES


def _compute_scale_seq_lens(
    seq_len: int,
    down_sampling_layers: int,
    down_sampling_window: int,
    down_sampling_method: Literal["avg", "max", "conv"],
) -> tuple[int, ...]:
    """Precompute exact temporal sequence lengths `(L_0, L_1, ..., L_M)` for each scale."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    if down_sampling_layers < 0:
        raise ValueError(f"down_sampling_layers must be >= 0, got {down_sampling_layers}")
    if down_sampling_window < 1:
        raise ValueError(f"down_sampling_window must be >= 1, got {down_sampling_window}")

    lens = [seq_len]
    cur = seq_len
    for _ in range(down_sampling_layers):
        if down_sampling_method in ("avg", "max"):
            nxt = cur // down_sampling_window
        elif down_sampling_method == "conv":
            # Conv1d(kernel_size=3, padding=1, stride=W) output length
            nxt = (cur - 1) // down_sampling_window + 1
        else:
            raise ValueError(f"Unsupported down_sampling_method: {down_sampling_method!r}")
        if nxt < 1:
            raise ValueError(
                f"Scale length collapsed to {nxt} < 1 for seq_len={seq_len}, "
                f"down_sampling_layers={down_sampling_layers}, "
                f"down_sampling_window={down_sampling_window}"
            )
        lens.append(nxt)
        cur = nxt
    return tuple(lens)


class _MovingAvgSeriesDecomp(nn.Module):
    """Symmetric boundary-replicated moving-average series decomposition.

    Matches TSLib `layers/Autoformer_EncDec.py:moving_avg`, dynamically clamping the odd
    kernel size `eff_k` to `<= L_m` so coarse scales preserve exact temporal length `L_m`.
    """

    def __init__(self, moving_avg: int = 15) -> None:
        super().__init__()
        if moving_avg < 1:
            raise ValueError(f"moving_avg must be >= 1, got {moving_avg}")
        self.moving_avg = int(moving_avg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose `x [B, L_m, D]` into `(seasonal, trend)` both `[B, L_m, D]`."""
        seq_len = x.size(1)
        max_odd = seq_len if seq_len % 2 == 1 else max(1, seq_len - 1)
        eff_k = min(self.moving_avg, max_odd)
        if eff_k % 2 == 0:
            eff_k = max(1, eff_k - 1)

        if eff_k <= 1:
            trend = x
            season = torch.zeros_like(x)
            return season, trend

        pad = (eff_k - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)  # [B, L_m + 2*pad, D]
        trend = F.avg_pool1d(x_pad.permute(0, 2, 1), kernel_size=eff_k, stride=1).permute(0, 2, 1)
        season = x - trend
        assert trend.shape == x.shape and season.shape == x.shape
        return season, trend


class _DFTSeriesDecomp(nn.Module):
    """Top-k FFT frequency decomposition matching TSLib `DFT_series_decomp`.

    Passes `n=x.size(1)` to `torch.fft.irfft` so odd scale lengths (e.g., `L_2 = 15`)
    reconstruct their exact length without off-by-one truncation.
    """

    def __init__(self, top_k: int = 5) -> None:
        super().__init__()
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.top_k = int(top_k)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decompose `x [B, L_m, D]` into `(seasonal, trend)` both `[B, L_m, D]`."""
        seq_len = x.size(1)
        x_f32 = x.float()
        xf = torch.fft.rfft(x_f32, dim=1)  # [B, F, D]
        rfft_bins = xf.size(1)
        if rfft_bins <= 1:
            season = torch.zeros_like(x)
            return season, x

        freq = xf.abs()
        freq[:, 0, :] = 0.0
        eff_k = min(self.top_k, rfft_bins - 1)
        top_k_freq, _ = torch.topk(freq, k=eff_k, dim=1)
        threshold = top_k_freq.amin(dim=1, keepdim=True)
        xf_filtered = xf.masked_fill(freq < threshold, 0.0)
        x_season = torch.fft.irfft(xf_filtered, n=seq_len, dim=1).to(dtype=x.dtype)
        x_trend = x - x_season
        assert x_season.shape == x.shape and x_trend.shape == x.shape
        return x_season, x_trend


class MultiScaleSeasonMixing(nn.Module):
    """Bottom-up fine -> coarse seasonal mixing (`[TimeMixer.pdf | p. 5 | Eq. (4)]`).

    Matches TSLib `TimeMixer.py:29-65`. Operates on channel-first seasonal tensors
    `[B, D, L_m]` and returns sequence-first tensors `[B, L_m, D]`.
    """

    def __init__(self, scale_seq_lens: Sequence[int]) -> None:
        super().__init__()
        self.scale_seq_lens = tuple(int(v) for v in scale_seq_lens)
        self.down_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.scale_seq_lens[i], self.scale_seq_lens[i + 1]),
                    nn.GELU(),
                    nn.Linear(self.scale_seq_lens[i + 1], self.scale_seq_lens[i + 1]),
                )
                for i in range(len(self.scale_seq_lens) - 1)
            ]
        )

    def forward(self, season_list: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(season_list) == 1:
            return [season_list[0].permute(0, 2, 1)]

        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list: list[torch.Tensor] = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """Top-down coarse -> fine trend mixing (`[TimeMixer.pdf | p. 5 | Eq. (5)]`).

    Matches TSLib `TimeMixer.py:68-105`. Operates on channel-first trend tensors
    `[B, D, L_m]` and returns sequence-first tensors `[B, L_m, D]`.
    """

    def __init__(self, scale_seq_lens: Sequence[int]) -> None:
        super().__init__()
        self.scale_seq_lens = tuple(int(v) for v in scale_seq_lens)
        self.up_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.scale_seq_lens[i + 1], self.scale_seq_lens[i]),
                    nn.GELU(),
                    nn.Linear(self.scale_seq_lens[i], self.scale_seq_lens[i]),
                )
                for i in reversed(range(len(self.scale_seq_lens) - 1))
            ]
        )

    def forward(self, trend_list: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(trend_list) == 1:
            return [trend_list[0].permute(0, 2, 1)]

        trend_list_reverse = list(reversed(trend_list))
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list: list[torch.Tensor] = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    """Past-Decomposable-Mixing (PDM) block (`[TimeMixer.pdf | p. 4 | Eqs. (1), (3)]`).

    Matches TSLib `TimeMixer.py:108-170`, applying the residual channel FFN
    `ori + dropout(out_cross_layer(out_season + out_trend))` across all scales for both
    `channel_independence=True` and `channel_independence=False` to preserve clean
    residual gradient flow.
    """

    def __init__(
        self,
        scale_seq_lens: Sequence[int],
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        decomp_method: Literal["moving_avg", "dft_decomp"] = "moving_avg",
        moving_avg: int = 15,
        top_k: int = 5,
        channel_independence: bool = True,
    ) -> None:
        super().__init__()
        self.scale_seq_lens = tuple(int(v) for v in scale_seq_lens)
        self.dropout = nn.Dropout(dropout)
        self.channel_independence = bool(channel_independence)

        if decomp_method == "moving_avg":
            self.decomposition: nn.Module = _MovingAvgSeriesDecomp(moving_avg=moving_avg)
        elif decomp_method == "dft_decomp":
            self.decomposition = _DFTSeriesDecomp(top_k=top_k)
        else:
            raise ValueError(f"Unsupported decomp_method: {decomp_method!r}")

        self.cross_layer: nn.Sequential | None = (
            None
            if self.channel_independence
            else nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
            )
        )

        self.mixing_multi_scale_season = MultiScaleSeasonMixing(self.scale_seq_lens)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(self.scale_seq_lens)

        self.out_cross_layer = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x_list: list[torch.Tensor]) -> list[torch.Tensor]:
        length_list = [x.size(1) for x in x_list]

        season_list: list[torch.Tensor] = []
        trend_list: list[torch.Tensor] = []
        for x in x_list:
            season, trend = self.decomposition(x)
            if self.cross_layer is not None:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))  # [B, D, L_m]
            trend_list.append(trend.permute(0, 2, 1))  # [B, D, L_m]

        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list: list[torch.Tensor] = []
        for ori, out_season, out_trend, length in zip(
            x_list, out_season_list, out_trend_list, length_list, strict=True
        ):
            mixed = out_season + out_trend
            out = ori + self.dropout(self.out_cross_layer(mixed))
            out_list.append(out[:, :length, :])
        return out_list


class TimeMixerQR(nn.Module):
    """Multi-scale TimeMixer quantile forecaster implementing the FNSPID Stage 1 backbone protocol.

    Faithfully implements `[models/TSmodels/TimeMixer.pdf | pp. 4-5 | Eqs. (1)-(6)]` and
    TSLib `models/TimeMixer.py` with two deliberate Stage 1 adaptations:
    1. Per-window `Normalize` (`normalize_layers`) is omitted so Selective RevIN and
       `RobustExoScaler` preserve persistent volatility and macro crisis regimes.
    2. Scale-wise FMM temporal projections `predict_layers[m]: Linear(L_m, 1)` emit
       multi-scale latent tokens `[B, M + 1, d_model]` (`encode_tokens`) compatible with
       `MSGCACrossModalFusionWrapper` and `TimeMMDLateFusionWrapper`, pooled via
       `fmm_pool_mode` (`"sum"`, `"concat"`, or `"mean_last"`) into `DirectIQFHead` /
       `DirectHTQFHead` + `NeuralHorizonScaleHead(asym_har_v2)`.
    """

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self,
        seq_len: int = 60,
        horizon: int = 10,
        d_endo: int = 3,
        d_exo: int = 19,
        d_model: int = 64,
        d_ff: int = 128,
        e_layers: int = 2,
        dropout: float = 0.1,
        down_sampling_layers: int = 2,
        down_sampling_window: int = 2,
        down_sampling_method: Literal["avg", "max", "conv"] = "avg",
        decomp_method: Literal["moving_avg", "dft_decomp"] = "moving_avg",
        moving_avg: int = 15,
        top_k: int = 5,
        channel_independence: bool = True,
        fmm_pool_mode: Literal["sum", "concat", "mean_last"] = "sum",
        exo_subset: Literal["all", "vol_macro"] = "vol_macro",
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        *,
        head_type: Literal["direct_iqf", "direct_htqf", "linear"] = "direct_iqf",
        direct_head_hidden: int = 64,
        use_horizon_scale_head: bool = True,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = "revin_neural",
        scale_head_hidden: int = 32,
        max_log_scale: float = 1.25,
        htqf_a: float = 4.0,
        student_t_df: float = 5.0,
        student_t_df_end: float | None = 12.0,
        init_residual_scale: float | None = 0.1,
        out_proj_init_std: float | None = None,
        scale_feature_mode: Literal["legacy4", "asym_har_v2"] = "asym_har_v2",
        scale_use_enc_repr: bool = True,
        use_news_scale: bool = False,
    ) -> None:
        super().__init__()
        if fmm_pool_mode not in ("sum", "concat", "mean_last"):
            raise ValueError(f"Unsupported fmm_pool_mode: {fmm_pool_mode!r}")
        if exo_subset not in ("all", "vol_macro"):
            raise ValueError(f"Unsupported exo_subset: {exo_subset!r}")
        if head_type not in ("direct_iqf", "direct_htqf", "linear"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")

        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_endo = int(d_endo)
        self.d_exo = int(d_exo)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.e_layers = int(e_layers)
        self.dropout_p = float(dropout)
        self.down_sampling_layers = int(down_sampling_layers)
        self.down_sampling_window = int(down_sampling_window)
        self.down_sampling_method: Literal["avg", "max", "conv"] = down_sampling_method
        self.decomp_method: Literal["moving_avg", "dft_decomp"] = decomp_method
        self.moving_avg = int(moving_avg)
        self.top_k = int(top_k)
        self.channel_independence = bool(channel_independence)
        self.fmm_pool_mode: Literal["sum", "concat", "mean_last"] = fmm_pool_mode
        self.exo_subset: Literal["all", "vol_macro"] = exo_subset
        self.quantiles = tuple(float(q) for q in quantiles)
        self.n_quantiles = len(self.quantiles)

        self.head_type: Literal["direct_iqf", "direct_htqf", "linear"] = head_type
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

        self.scale_seq_lens: tuple[int, ...] = _compute_scale_seq_lens(
            seq_len=self.seq_len,
            down_sampling_layers=self.down_sampling_layers,
            down_sampling_window=self.down_sampling_window,
            down_sampling_method=self.down_sampling_method,
        )
        self.n_scales = self.down_sampling_layers + 1
        assert len(self.scale_seq_lens) == self.n_scales

        self._exo_indices: tuple[int, ...] = (
            EXO_VOL_MACRO_INDICES
            if (self.exo_subset == "vol_macro" and self.d_exo > max(EXO_VOL_MACRO_INDICES))
            else tuple(range(self.d_exo))
        )
        self.c_in = 1 if self.channel_independence else (self.d_endo + len(self._exo_indices))

        if self.down_sampling_method == "avg":
            self.down_pool: nn.Module = nn.AvgPool1d(
                kernel_size=self.down_sampling_window, stride=self.down_sampling_window
            )
        elif self.down_sampling_method == "max":
            self.down_pool = nn.MaxPool1d(
                kernel_size=self.down_sampling_window,
                stride=self.down_sampling_window,
                return_indices=False,
            )
        elif self.down_sampling_method == "conv":
            self.down_pool = nn.Conv1d(
                in_channels=self.c_in,
                out_channels=self.c_in,
                kernel_size=3,
                padding=1,
                stride=self.down_sampling_window,
                padding_mode="circular",
                bias=False,
            )
        else:
            raise ValueError(f"Unsupported down_sampling_method: {self.down_sampling_method!r}")

        self.enc_embedding = nn.Sequential(
            nn.Linear(self.c_in, self.d_model),
            nn.Dropout(self.dropout_p),
        )

        self.pdm_blocks = nn.ModuleList(
            [
                PastDecomposableMixing(
                    scale_seq_lens=self.scale_seq_lens,
                    d_model=self.d_model,
                    d_ff=self.d_ff,
                    dropout=self.dropout_p,
                    decomp_method=self.decomp_method,
                    moving_avg=self.moving_avg,
                    top_k=self.top_k,
                    channel_independence=self.channel_independence,
                )
                for _ in range(self.e_layers)
            ]
        )

        # FMM per-scale temporal predictors: [B, D, L_m] -> [B, D, 1]
        self.predict_layers = nn.ModuleList(
            [nn.Linear(scale_len, 1) for scale_len in self.scale_seq_lens]
        )

        self.d_token = self.d_model
        if self.fmm_pool_mode == "sum":
            self.d_repr = self.d_model
        elif self.fmm_pool_mode == "concat":
            self.d_repr = self.n_scales * self.d_model
        else:  # "mean_last"
            self.d_repr = 2 * self.d_model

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
                dropout=self.dropout_p,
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

    def _prepare_backbone_input(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
    ) -> torch.Tensor:
        """Assemble `[B, L, c_in]` backbone input without per-window instance normalization."""
        assert x_endo.ndim == 3 and x_endo.shape[1:] == (self.seq_len, self.d_endo), (
            f"Expected x_endo [B, {self.seq_len}, {self.d_endo}], got {tuple(x_endo.shape)}"
        )
        if self.channel_independence:
            return x_endo[:, :, 0:1]

        bsz = x_endo.size(0)
        if self.d_exo == 0:
            return x_endo
        if x_exo is None:
            exo_sel = x_endo.new_zeros((bsz, self.seq_len, len(self._exo_indices)))
        else:
            assert x_exo.ndim == 3 and x_exo.shape == (bsz, self.seq_len, self.d_exo), (
                f"Expected x_exo {(bsz, self.seq_len, self.d_exo)}, got {tuple(x_exo.shape)}"
            )
            if len(self._exo_indices) == self.d_exo:
                exo_sel = x_exo
            else:
                exo_sel = x_exo[:, :, list(self._exo_indices)]
        x_in = torch.cat([x_endo, exo_sel], dim=-1)
        assert x_in.shape == (bsz, self.seq_len, self.c_in)
        return x_in

    def _multi_scale_process_inputs(self, x_enc: torch.Tensor) -> list[torch.Tensor]:
        """Generate `M + 1` multi-scale series `[B, L_m, c_in]` (`TSLib TimeMixer.py:263-298`)."""
        x_cur = x_enc.permute(0, 2, 1)  # [B, c_in, L_0]
        x_sampling_list: list[torch.Tensor] = [x_enc]
        for _ in range(self.down_sampling_layers):
            x_cur = self.down_pool(x_cur)
            x_sampling_list.append(x_cur.permute(0, 2, 1))
        return x_sampling_list

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into `[B, M + 1, d_model]` multi-scale tokens."""
        del revin_sigma, regime_stats
        bsz = x_endo.size(0)
        x_in = self._prepare_backbone_input(x_endo, x_exo)
        x_list = self._multi_scale_process_inputs(x_in)

        enc_out_list = [self.enc_embedding(x_m) for x_m in x_list]
        for block in self.pdm_blocks:
            enc_out_list = block(enc_out_list)

        scale_tokens: list[torch.Tensor] = []
        for m, enc_m in enumerate(enc_out_list):
            # enc_m: [B, L_m, d_model] -> permute [B, d_model, L_m] -> Linear(L_m, 1) -> [B, 1, d_model]
            z_m = self.predict_layers[m](enc_m.permute(0, 2, 1)).permute(0, 2, 1)
            assert z_m.shape == (bsz, 1, self.d_model)
            scale_tokens.append(z_m)

        tokens = torch.cat(scale_tokens, dim=1)  # [B, M + 1, d_model]
        assert tokens.shape == (bsz, self.n_scales, self.d_token)
        return tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool `[B, M + 1, d_model]` scale tokens into `[B, d_repr]`."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_scales, self.d_token), (
            f"Expected tokens [B, {self.n_scales}, {self.d_token}], got {tuple(tokens.shape)}"
        )
        bsz = tokens.size(0)
        if self.fmm_pool_mode == "sum":
            h_repr = tokens.sum(dim=1)
        elif self.fmm_pool_mode == "concat":
            h_repr = tokens.reshape(bsz, self.d_repr)
        else:  # "mean_last" (tokens[:, 0, :] is finest daily scale m = 0)
            h_repr = torch.cat([tokens.mean(dim=1), tokens[:, 0, :]], dim=-1)
        assert h_repr.shape == (bsz, self.d_repr)
        return h_repr

    def encode_repr(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode numerical lookback into `[B, d_repr]` representation."""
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
        """Project `h_repr [B, d_repr]` to standardized quantiles `q_tilde [B, H, Q]`."""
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
        """Return unsorted standardized quantiles `q_tilde [B, H, Q]`."""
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
        """Denormalize standardized quantiles `q_tilde [B, H, Q]` into return units.

        Always passes the full unsliced `x_exo` to `self.horizon_scale_head`.
        """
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
        """Forward pass for `[B, L, d_endo]` (+ optional `x_exo`) -> `[B, H, Q]`."""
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
        """Panel wrapper for `[B_dates, N, L, d_endo]` -> `[B_dates, N, H, Q]`."""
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


__all__ = [
    "MultiScaleSeasonMixing",
    "MultiScaleTrendMixing",
    "PastDecomposableMixing",
    "TimeMixerQR",
]
