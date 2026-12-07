"""Anchor-free strictly monotonic direct quantile heads and neural horizon volatility scale.

Grounded in:
- [models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)]
- [models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | pp. 3, 8 | Eq. (5)]
- [models/probabilistic_finance/Yan_2018_Parsimonious_Quantile_Tail_Dynamics.pdf | p. 4 | Eq. (6)]
- [docs/specs/SPEC-SPRINT-4.14-TSLIB-PARITY-DIRECT-TIMEMMD.md | Sec. 3.2-3.3]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import scipy.stats  # type: ignore[import-untyped]
import torch
import torch.nn.functional as F
from torch import nn

from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles


def compute_causal_revin_regime_stats(
    x_endo: torch.Tensor,
    revin_sigma: torch.Tensor | None = None,
    regime_stats: torch.Tensor | None = None,
    *,
    endo_ret_idx: int = 0,
) -> torch.Tensor:
    """Return causal 4D regime statistics ``[B, 4]`` derived strictly without GJR anchors.

    Slots match ``build_regime_stats`` semantics:
    ``(ln_sigma, log_vol_ratio, shock_prev, shock_curr)``.
    """
    if x_endo.ndim != 3:
        raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
    bsz, seq_len, d_endo = x_endo.shape
    if not (0 <= int(endo_ret_idx) < d_endo):
        raise ValueError(f"endo_ret_idx={endo_ret_idx} out of bounds for d_endo={d_endo}")

    device = x_endo.device
    dtype = x_endo.dtype
    if regime_stats is not None:
        if regime_stats.shape != (bsz, 4):
            raise ValueError(
                f"Expected regime_stats shape {(bsz, 4)}, got {tuple(regime_stats.shape)}"
            )
        reg = torch.nan_to_num(
            regime_stats.to(device=device, dtype=dtype),
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        assert reg.shape == (bsz, 4)
        return reg

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    r_series = torch.nan_to_num(
        x_endo[:, :, int(endo_ret_idx)].to(dtype=work_dtype),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )  # [B, L]
    std_long = torch.sqrt(r_series.var(dim=1, unbiased=False) + 1e-8).clamp_min(1e-6)

    if revin_sigma is not None:
        if revin_sigma.shape != (bsz,):
            raise ValueError(
                f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
            )
        sigma_val = revin_sigma.to(device=device, dtype=work_dtype).clamp_min(1e-6)
    else:
        sigma_val = std_long

    ln_sigma = torch.log(sigma_val).clamp(-12.0, 2.0)
    if seq_len >= 4:
        k_short = min(5, max(2, seq_len // 4))
        std_short = torch.sqrt(
            r_series[:, -k_short:].var(dim=1, unbiased=False) + 1e-8
        ).clamp_min(1e-6)
        log_vol_ratio = torch.log(std_short / std_long).clamp(-6.0, 6.0)
    else:
        log_vol_ratio = torch.zeros_like(ln_sigma)

    r_last = r_series[:, -1]
    if seq_len >= 3:
        std_prev = torch.sqrt(r_series[:, :-1].var(dim=1, unbiased=False) + 1e-8).clamp_min(1e-6)
    else:
        std_prev = std_long
    shock_prev = (r_last / std_prev).clamp(-10.0, 10.0)
    shock_curr = (r_last / std_long).clamp(-10.0, 10.0)

    out = torch.stack([ln_sigma, log_vol_ratio, shock_prev, shock_curr], dim=-1).to(dtype=dtype)
    assert out.shape == (bsz, 4)
    return out


class DirectIQFHead(nn.Module):
    """Median-centered Incremental Quantile Function head with zero crossings by construction.

    Grounded in:
    - [Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)]
    - [Gasthaus_2019_Spline_Quantile_RNN.pdf | pp. 3, 8 | Eq. (5)]
    """

    _init_inc_bias: torch.Tensor

    def __init__(
        self,
        d_in: int,
        horizon: int = 10,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        eps_delta: float = 1e-4,
        student_t_df: float = 5.0,
        use_regime_conditioning: bool = False,
        d_regime: int = 4,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        self.n_quantiles = len(self.quantiles)
        if int(d_in) < 1 or int(horizon) < 1 or int(hidden_dim) < 1:
            raise ValueError("d_in, horizon, and hidden_dim must be >= 1")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not math.isfinite(float(student_t_df)) or float(student_t_df) <= 2.0:
            raise ValueError(f"student_t_df must be finite and > 2.0, got {student_t_df}")
        if not math.isfinite(float(eps_delta)) or float(eps_delta) <= 0.0:
            raise ValueError(f"eps_delta must be finite and > 0.0, got {eps_delta}")
        if bool(use_regime_conditioning) and int(d_regime) < 1:
            raise ValueError(f"d_regime must be >= 1 when use_regime_conditioning=True, got {d_regime}")

        self.d_in = int(d_in)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.eps_delta = float(eps_delta)
        self.student_t_df = float(student_t_df)
        self.use_regime_conditioning = bool(use_regime_conditioning)
        self.d_regime = int(d_regime)
        self.median_idx = min(
            range(self.n_quantiles), key=lambda k: abs(self.quantiles[k] - 0.5)
        )

        # Unit-variance Student-t_nu neutral spacings -> inverse-softplus bias offsets
        unit_var_scale = math.sqrt((self.student_t_df - 2.0) / self.student_t_df)
        z_t = torch.tensor(
            [
                float(scipy.stats.t.ppf(tau, df=self.student_t_df)) * unit_var_scale
                for tau in self.quantiles
            ],
            dtype=torch.float32,
        )
        if self.n_quantiles > 1:
            dz = torch.clamp(z_t[1:] - z_t[:-1], min=1e-3)
            init_bias = torch.where(dz > 20.0, dz, torch.log(torch.expm1(dz))).view(
                1, 1, self.n_quantiles - 1
            )
        else:
            init_bias = torch.zeros((1, 1, 0), dtype=torch.float32)
        self.register_buffer("_init_inc_bias", init_bias, persistent=False)

        in_dim = self.d_in + (self.d_regime if self.use_regime_conditioning else 0)
        self.in_dim = in_dim
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout_p)
        self.out_proj = nn.Linear(self.hidden_dim, self.horizon * self.n_quantiles)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)

    def _prepare_features(
        self,
        h_enc: torch.Tensor,
        regime_stats: torch.Tensor | None,
    ) -> torch.Tensor:
        if h_enc.ndim != 2 or h_enc.size(1) != self.d_in:
            raise ValueError(f"Expected h_enc shape [B, {self.d_in}], got {tuple(h_enc.shape)}")
        if not self.use_regime_conditioning:
            return h_enc
        bsz = h_enc.size(0)
        if regime_stats is None:
            reg = h_enc.new_zeros((bsz, self.d_regime))
        else:
            if regime_stats.shape != (bsz, self.d_regime):
                raise ValueError(
                    f"Expected regime_stats shape {(bsz, self.d_regime)}, "
                    f"got {tuple(regime_stats.shape)}"
                )
            reg = regime_stats.to(device=h_enc.device, dtype=h_enc.dtype)
        return torch.cat([h_enc, reg], dim=-1)

    def forward_raw_logits(
        self,
        h_enc: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``h_enc [B, d_in]`` to raw horizon logits ``a [B, H, Q]``."""
        feats = self._prepare_features(h_enc, regime_stats)
        hidden = self.drop(self.act(self.fc1(self.norm(feats))))  # [B, hidden_dim]
        raw_logits = self.out_proj(hidden).view(
            h_enc.size(0), self.horizon, self.n_quantiles
        )  # [B, H, Q]
        assert raw_logits.shape == (h_enc.size(0), self.horizon, self.n_quantiles)
        return raw_logits

    def reconstruct_from_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
        """Reconstruct strictly monotonic standardized quantiles ``[B, H, Q]`` from ``[B, H, Q]``."""
        if raw_logits.ndim != 3 or raw_logits.shape[1:] != (self.horizon, self.n_quantiles):
            raise ValueError(
                f"Expected raw_logits shape [B, {self.horizon}, {self.n_quantiles}], "
                f"got {tuple(raw_logits.shape)}"
            )
        if self.n_quantiles == 1:
            return raw_logits

        work_dtype = torch.float64 if raw_logits.dtype == torch.float64 else torch.float32
        a = raw_logits.to(dtype=work_dtype)  # [B, H, Q]
        m_idx = self.median_idx
        q_med = a[..., m_idx : m_idx + 1]  # [B, H, 1]
        inc_logits = torch.cat([a[..., :m_idx], a[..., m_idx + 1 :]], dim=-1)  # [B, H, Q - 1]

        b0 = self._init_inc_bias.to(device=a.device, dtype=work_dtype)  # [1, 1, Q - 1]
        dq = F.softplus(inc_logits + b0) + self.eps_delta  # [B, H, Q - 1]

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

        q_tilde = torch.cat(parts, dim=-1)  # [B, H, Q]
        assert q_tilde.shape == (raw_logits.size(0), self.horizon, self.n_quantiles)
        return q_tilde.to(dtype=raw_logits.dtype)

    def forward(
        self,
        h_enc: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict strictly monotonic standardized quantiles ``q_tilde [B, H, Q]``."""
        raw_logits = self.forward_raw_logits(h_enc, regime_stats=regime_stats)
        return self.reconstruct_from_logits(raw_logits)


class DirectHTQFHead(nn.Module):
    """Parsimonious 4-parameter Heavy-Tailed Quantile Function head without GJR anchors.

    Grounded in [Yan_2018_Parsimonious_Quantile_Tail_Dynamics.pdf | p. 4 | Eq. (6)]:
    ``q_tilde_h(tau) = mu_h + s_h * 0.25 * Z_tau * (exp(u_h * Z_tau / A) + 1) * (exp(-v_h * Z_tau / A) + 1)``
    Strictly increasing in ``tau`` on ``(0, 1)`` for all ``s_h > 0``, ``u_h, v_h >= 0``, ``A > 0``.
    """

    _z_tau: torch.Tensor

    def __init__(
        self,
        d_in: int,
        horizon: int = 10,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        htqf_a: float = 4.0,
        max_log_scale: float = 1.5,
        max_tail: float = 2.5,
        init_tail: float = 0.25,
        use_regime_conditioning: bool = False,
        d_regime: int = 4,
    ) -> None:
        super().__init__()
        self.quantiles = _validate_quantiles(quantiles, strict=True)
        self.n_quantiles = len(self.quantiles)
        if int(d_in) < 1 or int(horizon) < 1 or int(hidden_dim) < 1:
            raise ValueError("d_in, horizon, and hidden_dim must be >= 1")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not math.isfinite(float(htqf_a)) or float(htqf_a) <= 0.0:
            raise ValueError(f"htqf_a must be finite and > 0.0, got {htqf_a}")
        if not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError(f"max_log_scale must be finite and > 0.0, got {max_log_scale}")
        if not math.isfinite(float(max_tail)) or float(max_tail) <= 0.0:
            raise ValueError(f"max_tail must be finite and > 0.0, got {max_tail}")
        if not math.isfinite(float(init_tail)) or not (0.0 < float(init_tail) < float(max_tail)):
            raise ValueError(
                f"init_tail must satisfy 0.0 < init_tail < max_tail ({max_tail}), got {init_tail}"
            )
        if bool(use_regime_conditioning) and int(d_regime) < 1:
            raise ValueError(f"d_regime must be >= 1 when use_regime_conditioning=True, got {d_regime}")

        self.d_in = int(d_in)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.htqf_a = float(htqf_a)
        self.max_log_scale = float(max_log_scale)
        self.max_tail = float(max_tail)
        self.init_tail = float(init_tail)
        self.use_regime_conditioning = bool(use_regime_conditioning)
        self.d_regime = int(d_regime)
        self.tail_bias = math.log(self.init_tail / (self.max_tail - self.init_tail))

        z_vals = [float(scipy.stats.norm.ppf(tau)) for tau in self.quantiles]
        self.register_buffer(
            "_z_tau",
            torch.tensor(z_vals, dtype=torch.float32).view(1, 1, self.n_quantiles),
            persistent=False,
        )

        in_dim = self.d_in + (self.d_regime if self.use_regime_conditioning else 0)
        self.in_dim = in_dim
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout_p)
        self.out_proj = nn.Linear(self.hidden_dim, self.horizon * 4)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)

    def _prepare_features(
        self,
        h_enc: torch.Tensor,
        regime_stats: torch.Tensor | None,
    ) -> torch.Tensor:
        if h_enc.ndim != 2 or h_enc.size(1) != self.d_in:
            raise ValueError(f"Expected h_enc shape [B, {self.d_in}], got {tuple(h_enc.shape)}")
        if not self.use_regime_conditioning:
            return h_enc
        bsz = h_enc.size(0)
        if regime_stats is None:
            reg = h_enc.new_zeros((bsz, self.d_regime))
        else:
            if regime_stats.shape != (bsz, self.d_regime):
                raise ValueError(
                    f"Expected regime_stats shape {(bsz, self.d_regime)}, "
                    f"got {tuple(regime_stats.shape)}"
                )
            reg = regime_stats.to(device=h_enc.device, dtype=h_enc.dtype)
        return torch.cat([h_enc, reg], dim=-1)

    def forward_raw_params(
        self,
        h_enc: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``h_enc [B, d_in]`` to unconstrained HTQF logits ``[B, H, 4]``."""
        feats = self._prepare_features(h_enc, regime_stats)
        hidden = self.drop(self.act(self.fc1(self.norm(feats))))  # [B, hidden_dim]
        raw_params = self.out_proj(hidden).view(h_enc.size(0), self.horizon, 4)  # [B, H, 4]
        assert raw_params.shape == (h_enc.size(0), self.horizon, 4)
        return raw_params

    def reconstruct_from_params(self, raw_params: torch.Tensor) -> torch.Tensor:
        """Reconstruct strictly monotonic HTQF quantiles ``[B, H, Q]`` from ``[B, H, 4]``."""
        if raw_params.ndim != 3 or raw_params.shape[1:] != (self.horizon, 4):
            raise ValueError(
                f"Expected raw_params shape [B, {self.horizon}, 4], got {tuple(raw_params.shape)}"
            )
        work_dtype = torch.float64 if raw_params.dtype == torch.float64 else torch.float32
        p = raw_params.to(dtype=work_dtype)

        mu_tilde = p[..., 0:1]  # [B, H, 1]
        eta_s = p[..., 1:2]  # [B, H, 1]
        eta_u = p[..., 2:3]  # [B, H, 1]
        eta_v = p[..., 3:4]  # [B, H, 1]

        s_h = torch.exp(self.max_log_scale * torch.tanh(eta_s / self.max_log_scale))  # [B, H, 1]
        u_h = self.max_tail * torch.sigmoid(eta_u + self.tail_bias)  # [B, H, 1]
        v_h = self.max_tail * torch.sigmoid(eta_v + self.tail_bias)  # [B, H, 1]

        z_tau = self._z_tau.to(device=raw_params.device, dtype=work_dtype)  # [1, 1, Q]
        arg_u = (u_h * z_tau / self.htqf_a).clamp(-20.0, 20.0)
        arg_v = (-v_h * z_tau / self.htqf_a).clamp(-20.0, 20.0)
        q_tilde = mu_tilde + s_h * 0.25 * z_tau * (torch.exp(arg_u) + 1.0) * (
            torch.exp(arg_v) + 1.0
        )  # [B, H, Q]
        assert q_tilde.shape == (raw_params.size(0), self.horizon, self.n_quantiles)
        return q_tilde.to(dtype=raw_params.dtype)

    def forward(
        self,
        h_enc: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict strictly monotonic standardized HTQF quantiles ``q_tilde [B, H, Q]``."""
        raw_params = self.forward_raw_params(h_enc, regime_stats=regime_stats)
        return self.reconstruct_from_params(raw_params)


class NeuralHorizonScaleHead(nn.Module):
    """Backbone-agnostic multi-horizon volatility scale head built on causal ``revin_sigma``.

    Zero-initialized ``out_proj`` guarantees exact ``sqrt(h) * revin_sigma`` parity at Epoch 0.
    """

    _sqrt_h: torch.Tensor

    def __init__(
        self,
        horizon: int = 10,
        hidden_dim: int = 32,
        max_log_scale: float = 1.0,
        vix_exo_idx: int = 15,
        endo_ret_idx: int = 0,
        scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = "revin_neural",
    ) -> None:
        super().__init__()
        if int(horizon) < 1 or int(hidden_dim) < 1:
            raise ValueError("horizon and hidden_dim must be >= 1")
        if not math.isfinite(float(max_log_scale)) or float(max_log_scale) <= 0.0:
            raise ValueError(f"max_log_scale must be finite and > 0.0, got {max_log_scale}")
        if int(vix_exo_idx) < 0:
            raise ValueError(f"vix_exo_idx must be >= 0, got {vix_exo_idx}")
        if int(endo_ret_idx) < 0:
            raise ValueError(f"endo_ret_idx must be >= 0, got {endo_ret_idx}")
        if scale_source not in ("revin_neural", "revin_sqrt_h", "gjr"):
            raise ValueError(
                f"Unsupported scale_source {scale_source!r}; "
                "expected 'revin_neural', 'revin_sqrt_h', or 'gjr'"
            )

        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        self.max_log_scale = float(max_log_scale)
        self.vix_exo_idx = int(vix_exo_idx)
        self.endo_ret_idx = int(endo_ret_idx)
        self.scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = scale_source

        sqrt_h = torch.arange(1, self.horizon + 1, dtype=torch.float32).sqrt().view(1, self.horizon)
        self.register_buffer("_sqrt_h", sqrt_h, persistent=False)

        if self.scale_source == "revin_sqrt_h":
            self.horizon_emb: nn.Parameter | None = None
            self.regime_proj: nn.Linear | None = None
            self.out_proj: nn.Linear | None = None
        else:
            self.horizon_emb = nn.Parameter(torch.randn(self.horizon, self.hidden_dim) * 0.02)
            self.regime_proj = nn.Linear(4, self.hidden_dim)
            self.out_proj = nn.Linear(self.hidden_dim, 1)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        self.act = nn.GELU()

    def forward(
        self,
        *,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute multi-horizon positive volatility scale ``sigma_h [B, H]``."""
        if x_endo.ndim != 3:
            raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
        bsz = x_endo.size(0)
        device = x_endo.device
        dtype = x_endo.dtype
        sqrt_h = self._sqrt_h.to(device=device, dtype=dtype)  # [1, H]

        if self.scale_source == "gjr" and gjr_cum_sigma is not None:
            if gjr_cum_sigma.shape != (bsz, self.horizon):
                raise ValueError(
                    f"Expected gjr_cum_sigma shape {(bsz, self.horizon)}, "
                    f"got {tuple(gjr_cum_sigma.shape)}"
                )
            base_scale = gjr_cum_sigma.to(device=device, dtype=dtype).clamp_min(1e-6)
        elif revin_sigma is not None:
            if revin_sigma.shape != (bsz,):
                raise ValueError(
                    f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
                )
            base_scale = sqrt_h * revin_sigma.to(device=device, dtype=dtype).clamp_min(1e-6).view(
                bsz, 1
            )
        else:
            base_scale = sqrt_h.expand(bsz, self.horizon)

        if self.scale_source == "revin_sqrt_h" or self.out_proj is None:
            assert base_scale.shape == (bsz, self.horizon)
            return base_scale

        causal_reg = compute_causal_revin_regime_stats(
            x_endo,
            revin_sigma=revin_sigma,
            regime_stats=regime_stats,
            endo_ret_idx=self.endo_ret_idx,
        )  # [B, 4]
        ln_sigma = causal_reg[:, 0:1]
        log_vol_ratio = causal_reg[:, 1:2]
        shock = causal_reg[:, 3:4]
        if x_exo is not None and 0 <= self.vix_exo_idx < x_exo.size(-1):
            if x_exo.ndim != 3 or x_exo.size(0) != bsz:
                raise ValueError(
                    f"Expected x_exo [B={bsz}, L, d_exo], got {tuple(x_exo.shape)}"
                )
            vix_last = torch.nan_to_num(
                x_exo[:, -1, self.vix_exo_idx].to(device=device, dtype=dtype).view(bsz, 1),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            )
        else:
            vix_last = torch.zeros((bsz, 1), device=device, dtype=dtype)

        reg_vec = torch.cat([ln_sigma, log_vol_ratio, shock, vix_last], dim=-1).clamp(-12.0, 12.0)
        assert self.regime_proj is not None and self.horizon_emb is not None
        h_reg = self.regime_proj(reg_vec).unsqueeze(1)  # [B, 1, hidden_dim]
        e_h = self.horizon_emb.to(device=device, dtype=dtype).unsqueeze(0)  # [1, H, hidden_dim]
        raw = self.out_proj(self.act(h_reg + e_h)).squeeze(-1)  # [B, H]
        log_mult = self.max_log_scale * torch.tanh(raw / self.max_log_scale)  # [B, H]
        sigma_h = base_scale * torch.exp(log_mult)  # [B, H]
        assert sigma_h.shape == (bsz, self.horizon)
        return sigma_h
