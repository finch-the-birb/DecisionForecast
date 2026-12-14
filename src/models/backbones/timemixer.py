"""Clean TimeMixer Stage 1 time-series backbone implementing ``TSBackboneProtocol``.

Grounded in:
- Wang et al. (ICLR 2024), *TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting*
  (`[models/TSmodels/TimeMixer.pdf | pp. 4-6 | Sec. 3.1-3.3]`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from src.features.orthogonal_basis import EXO_VOL_MACRO_INDICES
from src.models.backbones.norm import (
    BackboneNormScope,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)


def _compute_scale_seq_lens(
    seq_len: int,
    down_sampling_layers: int,
    down_sampling_window: int,
    down_sampling_method: Literal["avg", "max", "conv"],
) -> tuple[int, ...]:
    """Precompute exact temporal sequence lengths ``(L_0, L_1, ..., L_M)`` for each scale."""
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
    """Symmetric boundary-replicated moving-average series decomposition."""

    def __init__(self, moving_avg: int = 15) -> None:
        super().__init__()
        if moving_avg < 1:
            raise ValueError(f"moving_avg must be >= 1, got {moving_avg}")
        self.moving_avg = int(moving_avg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        max_odd = seq_len if seq_len % 2 == 1 else max(1, seq_len - 1)
        eff_k = min(self.moving_avg, max_odd)
        if eff_k % 2 == 0:
            eff_k = max(1, eff_k - 1)

        if eff_k <= 1:
            return torch.zeros_like(x), x

        pad = (eff_k - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x_pad = torch.cat([front, x, end], dim=1)  # [B, L_m + 2*pad, D]
        trend = F.avg_pool1d(x_pad.permute(0, 2, 1), kernel_size=eff_k, stride=1).permute(0, 2, 1)
        season = x - trend
        assert trend.shape == x.shape and season.shape == x.shape
        return season, trend


class _DFTSeriesDecomp(nn.Module):
    """Top-k FFT frequency decomposition preserving exact odd/even scale length ``L_m``."""

    def __init__(self, top_k: int = 5) -> None:
        super().__init__()
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.top_k = int(top_k)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        xf = torch.fft.rfft(x.float(), dim=1)  # [B, F, D]
        rfft_bins = xf.size(1)
        if rfft_bins <= 1:
            return torch.zeros_like(x), x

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
    """Bottom-up fine -> coarse seasonal mixing [models/TSmodels/TimeMixer.pdf | p. 5 | Eq. (4)]."""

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
    """Top-down coarse -> fine trend mixing [models/TSmodels/TimeMixer.pdf | p. 5 | Eq. (5)]."""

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
    """Past-Decomposable-Mixing (PDM) block [models/TSmodels/TimeMixer.pdf | p. 4 | Sec. 3.2]."""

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


class TimeMixerBackbone(nn.Module):
    """Pure multi-scale PDM/FMM TimeMixer encoder without quantile or scale heads."""

    def __init__(
        self,
        seq_len: int = 60,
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
        fmm_pool_mode: Literal["mean_last", "sum", "concat"] = "sum",
        exo_subset: Literal["all", "vol_macro"] = "vol_macro",
        *,
        use_instance_norm: bool = False,
        norm_scope: BackboneNormScope = "target_only",
    ) -> None:
        super().__init__()
        if d_endo < 1 or d_exo < 0 or d_model < 1 or d_ff < 1 or e_layers < 1:
            raise ValueError("d_endo, d_model, d_ff, e_layers must be >= 1 and d_exo >= 0")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if fmm_pool_mode not in ("sum", "concat", "mean_last"):
            raise ValueError(f"Unsupported fmm_pool_mode: {fmm_pool_mode!r}")
        if exo_subset not in ("all", "vol_macro"):
            raise ValueError(f"Unsupported exo_subset: {exo_subset!r}")
        validated_scope = validate_backbone_norm_scope(norm_scope)

        self.seq_len = int(seq_len)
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
        self.fmm_pool_mode: Literal["mean_last", "sum", "concat"] = fmm_pool_mode
        self.exo_subset: Literal["all", "vol_macro"] = exo_subset
        self.use_instance_norm = bool(use_instance_norm)
        self.norm_scope: BackboneNormScope = validated_scope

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

        self.predict_layers = nn.ModuleList(
            [nn.Linear(scale_len, 1) for scale_len in self.scale_seq_lens]
        )

        self.d_token: int = self.d_model
        if self.fmm_pool_mode == "sum":
            self.d_repr: int = self.d_model
        elif self.fmm_pool_mode == "concat":
            self.d_repr = self.n_scales * self.d_model
        else:
            self.d_repr = 2 * self.d_model

    def _prepare_backbone_input(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
    ) -> torch.Tensor:
        """Assemble ``[B, L, c_in]`` input, never instance-normalizing ``x_exo``."""
        assert x_endo.ndim == 3 and x_endo.shape[1:] == (self.seq_len, self.d_endo), (
            f"Expected x_endo [B, {self.seq_len}, {self.d_endo}], got {tuple(x_endo.shape)}"
        )
        if self.channel_independence:
            x_in = x_endo[:, :, 0:1]
        else:
            bsz = x_endo.size(0)
            if self.d_exo == 0:
                x_in = x_endo
            else:
                if x_exo is None:
                    exo_sel = x_endo.new_zeros((bsz, self.seq_len, len(self._exo_indices)))
                else:
                    assert x_exo.ndim == 3 and x_exo.shape == (bsz, self.seq_len, self.d_exo), (
                        f"Expected x_exo {(bsz, self.seq_len, self.d_exo)}, got {tuple(x_exo.shape)}"
                    )
                    exo_t = x_exo.to(device=x_endo.device, dtype=x_endo.dtype)
                    exo_sel = (
                        exo_t
                        if len(self._exo_indices) == self.d_exo
                        else exo_t[:, :, list(self._exo_indices)]
                    )
                x_in = torch.cat([x_endo, exo_sel], dim=-1)
            assert x_in.shape == (bsz, self.seq_len, self.c_in)

        if self.use_instance_norm and self.norm_scope == "target_only":
            x_in = selective_target_instance_norm(x_in, norm_scope="target_only", target_idx=0)
        return x_in

    def _multi_scale_process_inputs(self, x_enc: torch.Tensor) -> list[torch.Tensor]:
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
    ) -> torch.Tensor:
        """Encode numerical lookback into ``[B, M + 1, d_model]`` multi-scale tokens."""
        bsz = x_endo.size(0)
        x_in = self._prepare_backbone_input(x_endo, x_exo)
        x_list = self._multi_scale_process_inputs(x_in)

        enc_out_list = [self.enc_embedding(x_m) for x_m in x_list]
        for block in self.pdm_blocks:
            enc_out_list = block(enc_out_list)

        scale_tokens: list[torch.Tensor] = []
        for m, enc_m in enumerate(enc_out_list):
            z_m = self.predict_layers[m](enc_m.permute(0, 2, 1)).permute(0, 2, 1)  # [B, 1, D]
            assert z_m.shape == (bsz, 1, self.d_model)
            scale_tokens.append(z_m)

        tokens = torch.cat(scale_tokens, dim=1)  # [B, M + 1, d_model]
        assert tokens.shape == (bsz, self.n_scales, self.d_token)
        return tokens

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, M + 1, d_model]`` scale tokens into ``[B, d_repr]``."""
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.n_scales, self.d_token), (
            f"Expected tokens [B, {self.n_scales}, {self.d_token}], got {tuple(tokens.shape)}"
        )
        bsz = tokens.size(0)
        if self.fmm_pool_mode == "sum":
            h_repr = tokens.sum(dim=1)
        elif self.fmm_pool_mode == "concat":
            h_repr = tokens.reshape(bsz, self.d_repr)
        else:
            h_repr = torch.cat([tokens.mean(dim=1), tokens[:, 0, :]], dim=-1)
        assert h_repr.shape == (bsz, self.d_repr)
        return h_repr

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode and pool lookback into ``[B, d_repr]``."""
        return self.pool_tokens_to_repr(self.encode_tokens(x_endo, x_exo=x_exo))


__all__ = [
    "MultiScaleSeasonMixing",
    "MultiScaleTrendMixing",
    "PastDecomposableMixing",
    "TimeMixerBackbone",
]
