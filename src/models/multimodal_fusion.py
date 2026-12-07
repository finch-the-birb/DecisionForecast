"""Model-agnostic multimodal fusion wrappers: Time-MMD Late Fusion and MSGCA Gated Cross-Attention.

Grounded in:
- [models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, Fig. 5, App. J]
- [models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]
- [docs/specs/SPEC-SPRINT-4.14-TSLIB-PARITY-DIRECT-TIMEMMD.md | Sec. 4.1-4.2]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol, cast

import torch
from torch import nn

from src.models.direct_quantile_heads import (
    DirectHTQFHead,
    DirectIQFHead,
    compute_causal_revin_regime_stats,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles


class _TokenFusionBackbone(Protocol):
    d_token: int

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor: ...

    def project_repr_to_standardized_quantiles(
        self,
        h_repr: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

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
    ) -> torch.Tensor: ...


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
    """Fallback diffusion denormalization ``h * mu + sqrt(h) * sigma * q_tilde``."""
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


def _sinusoidal_pos_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """Create deterministic sinusoidal positional encoding ``[1, seq_len, d_model]``."""
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    if d_model > 1:
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
    return pe.unsqueeze(0)


def _resolve_backbone_regime_stats(
    backbone: nn.Module,
    x_endo: torch.Tensor,
    revin_sigma: torch.Tensor | None,
    regime_stats: torch.Tensor | None,
) -> torch.Tensor | None:
    resolve_fn = getattr(backbone, "_resolve_regime_stats", None)
    if callable(resolve_fn):
        return cast(torch.Tensor, resolve_fn(x_endo, revin_sigma, regime_stats))
    if getattr(backbone, "direct_head", None) is not None:
        return compute_causal_revin_regime_stats(
            x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats
        )
    return regime_stats


def _forward_fusion_panel_adapter(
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
    """Flatten ``[B_dates, N, ...]`` -> ``[B_dates * N, ...]``, call ``module``, and reshape."""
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

    out_flat = module(
        x_endo_flat,
        x_exo=x_exo_flat,
        x_text=x_text_flat,
        revin_mu=mu_flat,
        revin_sigma=sigma_flat,
        gjr_cum_sigma=gjr_flat,
        regime_stats=regime_flat,
    )
    out = out_flat.reshape(b_dates, n_assets, horizon, n_quantiles)
    assert out.shape == (b_dates, n_assets, horizon, n_quantiles)
    return out


class TimeMMDLateFusionWrapper(nn.Module):
    """Model-agnostic Time-MMD Late Fusion wrapper with empty-news zero-masking and direct-head parity.

    Grounded in [Time-MMD.pdf | pp. 7, 26 | Sec. 3, Fig. 5, App. J] and [SPEC §4.1]:
    - Masks empty days prior to temporal pooling and multiplies text logits by ``win_has_news``
      so zero-article windows match the unimodal numerical backbone bit-for-bit.
    - Initializes ``weight_num = 1.0``, ``weight_text = 0.0`` (zero-residual init at Epoch 0).
    - Fuses in pre-reconstruction increment/HTQF parameter space when wrapping ``DirectIQFHead`` or
      ``DirectHTQFHead`` (preserving 0% quantile crossings in both ``train()`` and ``eval()``), and
      denormalizes via ``backbone.denormalize_standardized`` (supporting ``NeuralHorizonScaleHead``).
    """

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
        weight_text_init: float = 0.0,
    ) -> None:
        super().__init__()
        if int(seq_len) < 1 or int(horizon) < 1 or int(d_text) < 1 or int(hidden_dim) < 1:
            raise ValueError("seq_len, horizon, d_text, hidden_dim must be >= 1")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
        if not math.isfinite(float(weight_text_init)):
            raise ValueError(f"weight_text_init must be finite, got {weight_text_init!r}")

        self.backbone = backbone
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_text = int(d_text)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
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

        direct_head = getattr(self.backbone, "direct_head", None)
        text_out_dim = (
            self.horizon * 4
            if isinstance(direct_head, DirectHTQFHead)
            else self.horizon * self.n_quantiles
        )
        self.text_out_dim = text_out_dim

        self.text_proj = nn.Sequential(
            nn.Linear(self.d_text, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.temporal_pool = nn.Linear(self.seq_len, 1)
        self.text_head = nn.Sequential(
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, text_out_dim),
        )

        # [Time-MMD.pdf | pp. 7, 26 | App. J] Zero-residual text weight init preserves unimodal Epoch-0 parity
        self.weight_num = nn.Parameter(torch.ones(1))
        self.weight_text = nn.Parameter(torch.full((1,), float(weight_text_init)))
        _register_horizon_buffers(self, self.horizon)

    def get_fusion_diagnostics(self) -> dict[str, float]:
        """Return detached linear fusion weights for run telemetry."""
        return {
            "timemmd_weight_num_mean": float(self.weight_num.detach().float().mean().item()),
            "timemmd_weight_text_mean": float(self.weight_text.detach().float().mean().item()),
        }

    def _forward_backbone_standardized(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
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
        """Fuse numerical backbone and masked text branch prior to single horizon-scale denorm."""
        del _unused_kwargs
        if x_text is None:
            raise ValueError("x_text is required for TimeMMDLateFusionWrapper")
        bsz = x_endo.size(0)
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )

        x_text_clean = torch.nan_to_num(x_text, nan=0.0, posinf=0.0, neginf=0.0)
        day_has_news = x_text_clean.abs().sum(dim=-1, keepdim=True) > 0  # [B, L, 1]
        win_has_news = day_has_news.any(dim=1, keepdim=True).to(dtype=x_endo.dtype)  # [B, 1, 1]

        txt_feat = self.text_proj(x_text_clean) * day_has_news.to(
            dtype=x_text_clean.dtype
        )  # [B, L, hidden_dim]
        txt_pooled = self.temporal_pool(txt_feat.transpose(1, 2)).squeeze(-1)  # [B, hidden_dim]
        txt_out = self.text_head(txt_pooled)  # [B, H * Q] or [B, H * 4]

        resolved_regime = _resolve_backbone_regime_stats(
            self.backbone, x_endo, revin_sigma, regime_stats
        )
        direct_head = getattr(self.backbone, "direct_head", None)
        encode_repr_fn = getattr(self.backbone, "encode_repr", None)

        w_num = self.weight_num.to(device=x_endo.device, dtype=x_endo.dtype)
        w_txt = self.weight_text.to(device=x_endo.device, dtype=x_endo.dtype)
        txt_scale = w_txt * win_has_news  # [B, 1, 1]

        if isinstance(direct_head, DirectIQFHead) and callable(encode_repr_fn):
            h_repr = cast(
                torch.Tensor,
                encode_repr_fn(
                    x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    regime_stats=resolved_regime,
                ),
            )
            a_num = direct_head.forward_raw_logits(h_repr, regime_stats=resolved_regime)  # [B, H, Q]
            a_txt = txt_out.to(device=a_num.device, dtype=a_num.dtype).reshape(
                bsz, self.horizon, self.n_quantiles
            )
            a_fused = w_num * a_num + txt_scale * a_txt
            q_tilde = direct_head.reconstruct_from_logits(a_fused)  # [B, H, Q]
        elif isinstance(direct_head, DirectHTQFHead) and callable(encode_repr_fn):
            h_repr = cast(
                torch.Tensor,
                encode_repr_fn(
                    x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    regime_stats=resolved_regime,
                ),
            )
            p_num = direct_head.forward_raw_params(h_repr, regime_stats=resolved_regime)  # [B, H, 4]
            p_txt = txt_out.to(device=p_num.device, dtype=p_num.dtype).reshape(
                bsz, self.horizon, 4
            )
            p_fused = w_num * p_num + txt_scale * p_txt
            q_tilde = direct_head.reconstruct_from_params(p_fused)  # [B, H, Q]
        else:
            q_num_tilde = self._forward_backbone_standardized(
                x_endo,
                x_exo=x_exo,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
            )  # [B, H, Q]
            assert q_num_tilde.shape == (bsz, self.horizon, self.n_quantiles)
            q_txt_tilde = txt_out.to(device=q_num_tilde.device, dtype=q_num_tilde.dtype).reshape(
                bsz, self.horizon, self.n_quantiles
            )
            q_tilde = w_num * q_num_tilde + txt_scale * q_txt_tilde

        if torch.is_grad_enabled() and not bool(day_has_news.any()):
            zero_touch = 0.0 * sum(
                (
                    p.sum()
                    for mod in (self.text_proj, self.temporal_pool, self.text_head)
                    for p in mod.parameters()
                    if p.requires_grad
                ),
                start=self.weight_text.sum() * 0.0,
            )
            q_tilde = q_tilde + zero_touch.to(device=q_tilde.device, dtype=q_tilde.dtype)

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
                    regime_stats=resolved_regime,
                    apply_eval_sort=True,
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
        """Panel wrapper for ``[B_dates, N, L, d_endo]`` -> ``[B_dates, N, H, Q]``."""
        del _unused_kwargs
        return _forward_fusion_panel_adapter(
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


class MSGCACrossModalFusionWrapper(nn.Module):
    """Backbone-agnostic Multimodal Gated Cross-Attention wrapper across all 4 TSLib backbones.

    Grounded in [MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]
    and [SPEC §4.2]:
    1. Numerical encoder tokens ``H_i [B, T_tok, D]`` query daily projected + positionally
       encoded text sequence ``H_d [B, L, D]`` with empty-day key masking.
    2. Primary numerical modality gates unstable cross-modal features:
       ``H_gated = (LayerNorm(H_att) W_a + b_a) * sigmoid(H_i W_b + b_b)``.
    3. Zero-initialized residual ``tanh(msgca_gate)`` + ``win_has_news`` guard guarantees exact
       bit-for-bit unimodal parity at Step 0 and on empty-news windows, with non-zero
       ``msgca_gate.grad`` at Step 0 (``sech^2(0) = 1``).
    """

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor
    pos_emb: torch.Tensor

    def __init__(
        self,
        backbone: nn.Module,
        seq_len: int = 96,
        horizon: int = 10,
        d_text: int = 17,
        n_heads: int = 4,
        dropout: float = 0.1,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
    ) -> None:
        super().__init__()
        if int(seq_len) < 1 or int(horizon) < 1 or int(d_text) < 1 or int(n_heads) < 1:
            raise ValueError("seq_len, horizon, d_text, and n_heads must be >= 1")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must lie in [0, 1), got {dropout}")

        for req_attr in (
            "d_token",
            "encode_tokens",
            "pool_tokens_to_repr",
            "project_repr_to_standardized_quantiles",
            "denormalize_standardized",
        ):
            if not hasattr(backbone, req_attr):
                raise TypeError(
                    f"Backbone {type(backbone).__name__} must implement {req_attr!r} "
                    "for MSGCACrossModalFusionWrapper"
                )

        proto_backbone = cast(Any, backbone)
        d_tok = int(proto_backbone.d_token)
        if d_tok < 1 or d_tok % int(n_heads) != 0:
            hint = ""
            if (
                getattr(backbone, "enable_token_repr", None) is False
                and getattr(backbone, "head_type", None) == "linear"
            ):
                hint = " (for DLinearQR with head_type='linear', pass enable_token_repr=True)"
            raise ValueError(
                f"backbone.d_token={d_tok} must be >= 1 and divisible by n_heads={n_heads}{hint}"
            )

        self.backbone = backbone
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)
        self.d_text = int(d_text)
        self.d_token = d_tok
        self.n_heads = int(n_heads)
        self.dropout_p = float(dropout)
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
        self.msgca_gate = nn.Parameter(torch.zeros(1))
        _register_horizon_buffers(self, self.horizon)

    def get_fusion_diagnostics(self) -> dict[str, float]:
        """Return detached MSGCA gate diagnostics (raw scalar and ``tanh`` scale)."""
        gate_raw = float(self.msgca_gate.detach().float().mean().item())
        gate_tanh = float(torch.tanh(self.msgca_gate.detach().float()).mean().item())
        return {
            "msgca_gate_raw": gate_raw,
            "msgca_gate_tanh": gate_tanh,
        }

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
        """Fuse numerical tokens with gated daily text cross-attention prior to shared direct head."""
        del _unused_kwargs
        if x_text is None:
            raise ValueError("x_text is required for MSGCACrossModalFusionWrapper")
        bsz = x_endo.size(0)
        assert x_text.shape == (bsz, self.seq_len, self.d_text), (
            f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
        )

        resolved_regime = _resolve_backbone_regime_stats(
            self.backbone, x_endo, revin_sigma, regime_stats
        )
        proto_bb = cast(_TokenFusionBackbone, self.backbone)

        h_i = proto_bb.encode_tokens(
            x_endo,
            x_exo=x_exo,
            revin_sigma=revin_sigma,
            regime_stats=resolved_regime,
        )  # [B, T_tok, D]
        assert h_i.ndim == 3 and h_i.size(0) == bsz and h_i.size(-1) == self.d_token, (
            f"Expected h_i [B={bsz}, T_tok, {self.d_token}], got {tuple(h_i.shape)}"
        )

        x_text_clean = torch.nan_to_num(
            x_text.to(device=h_i.device, dtype=h_i.dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        day_has_news = x_text_clean.abs().sum(dim=-1) > 0  # [B, L]
        win_has_news = day_has_news.any(dim=-1)  # [B]

        pos = self.pos_emb.to(device=x_text_clean.device, dtype=x_text_clean.dtype)
        h_d = (self.text_in_proj(x_text_clean) + pos) * day_has_news.unsqueeze(-1).to(
            dtype=x_text_clean.dtype
        )  # [B, L, D]

        # Keep >= 1 unmasked key on all-empty windows so MultiheadAttention never computes 0/0 NaNs.
        safe_day = day_has_news.clone()
        safe_day[:, 0] = safe_day[:, 0] | (~win_has_news)
        h_att, _ = self.cross_attn(
            query=h_i,
            key=h_d,
            value=h_d,
            key_padding_mask=~safe_day,
            need_weights=False,
        )  # [B, T_tok, D]

        # [MSGCA_2024 | Eqs. (12)-(14)] Stable gated feature selection + zero-init residual
        h_a = self.proj_a(self.attn_norm(h_att))
        h_b = torch.sigmoid(self.proj_b(h_i))
        h_gated = h_a * h_b  # [B, T_tok, D]

        gate_scale = torch.tanh(self.msgca_gate).to(
            device=h_i.device, dtype=h_i.dtype
        ) * win_has_news.to(dtype=h_i.dtype).view(bsz, 1, 1)
        h_fused = h_i + gate_scale * h_gated  # [B, T_tok, D]

        h_repr = proto_bb.pool_tokens_to_repr(h_fused)  # [B, d_repr]
        q_tilde = proto_bb.project_repr_to_standardized_quantiles(
            h_repr, regime_stats=resolved_regime
        )  # [B, H, Q]

        if torch.is_grad_enabled() and not bool(win_has_news.any()):
            zero_touch = 0.0 * sum(
                (
                    p.sum()
                    for mod in (
                        self.text_in_proj,
                        self.cross_attn,
                        self.attn_norm,
                        self.proj_a,
                        self.proj_b,
                    )
                    for p in mod.parameters()
                    if p.requires_grad
                ),
                start=self.msgca_gate.sum() * 0.0,
            )
            q_tilde = q_tilde + zero_touch.to(device=q_tilde.device, dtype=q_tilde.dtype)

        q_hat = proto_bb.denormalize_standardized(
            q_tilde,
            x_endo=x_endo,
            x_exo=x_exo,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=resolved_regime,
            apply_eval_sort=True,
        )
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
        """Panel wrapper for ``[B_dates, N, L, d_endo]`` -> ``[B_dates, N, H, Q]``."""
        del _unused_kwargs
        return _forward_fusion_panel_adapter(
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
