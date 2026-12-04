"""Stage 1 TimeXer-QR: Direct/Recursive Quantile Forecaster for M0/M1/M2/M3 and N0-N3 modes.

Grounded in:
- [models/TSmodels/TimeXer.pdf | page 4-6 | Eq. (2)-(8) & Fig. 2]
- [models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | page 3, 5, 19, 21 | Eq. (2.1)-(2.2)]
- [Articles/text/Драфт_отчета_v6.md | Section 3.1-3.3, 5.2]
- [Articles/text/Диплом_v2.md | Section 5.2.2 Table 5.2]
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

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

    def forward(
        self,
        patches: torch.Tensor,
        g: torch.Tensor,
        v_exo: torch.Tensor | None,
        v_txt: torch.Tensor | None = None,
        text_has_news: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [TimeXer.pdf | p. 5 | Eq. (5)] Self-attention over [P; G]
        tokens = torch.cat([patches, g], dim=1)  # [B, N_p + 1, D]
        sa_out, _ = self.self_attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm1(tokens + self.dropout(sa_out))
        patches, g = tokens[:, :-1, :], tokens[:, -1:, :]

        # [TimeXer.pdf | p. 5 | Eq. (6)] Numeric variate-to-global cross-attention updates ONLY g
        if self.cross_attn is not None and self.norm2 is not None and v_exo is not None:
            ca_out, _ = self.cross_attn(g, v_exo, v_exo, need_weights=False)
            g = self.norm2(g + self.dropout(ca_out))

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

        # [TimeXer.pdf | p. 6 | Eq. (7)] Feed-forward block on patches and g
        y = torch.cat([patches, g], dim=1)  # [B, N_p + 1, D]
        y = self.norm3(y + self.ffn(y))
        return y[:, :-1, :], y[:, -1:, :]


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
        if patch_len <= 0 or patch_stride <= 0 or seq_len < patch_len:
            raise ValueError(
                f"Invalid patching params: seq_len={seq_len}, patch_len={patch_len}, "
                f"patch_stride={patch_stride}"
            )
        if horizon < 1 or d_endo < 1 or d_model < 1 or e_layers < 1 or d_ff < 1:
            raise ValueError("horizon, d_endo, d_model, e_layers, and d_ff must be >= 1")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if not 0 <= int(endo_ret_idx) < int(d_endo):
            raise ValueError(f"endo_ret_idx={endo_ret_idx} out of bounds for d_endo={d_endo}")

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
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        self.d_model = int(d_model)
        self.n_patches = (self.seq_len - self.patch_len) // self.patch_stride + 1
        self.quantiles = tuple(float(q) for q in quantiles)
        self.n_quantiles = len(self.quantiles)
        if self.n_quantiles < 1:
            raise ValueError("quantiles must be non-empty")
        self._median_idx = min(
            range(self.n_quantiles), key=lambda idx: abs(self.quantiles[idx] - 0.5)
        )

        # [TimeXer.pdf | p. 4 | Eq. (2)] Patch embedding; M2 concatenates x_text before patch_proj
        if self.mode in ("M2", "M3") and self.d_text < 1:
            raise ValueError(f"d_text must be >= 1 for mode={self.mode!r}, got {self.d_text}")
        patch_channels = self.d_endo + self.d_text if self.mode == "M2" else self.d_endo
        self.patch_proj = nn.Linear(patch_channels * self.patch_len, self.d_model)
        self.register_buffer(
            "pos_emb", _sinusoidal_pos_encoding(self.n_patches, self.d_model), persistent=False
        )
        self.global_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)

        # [TimeXer.pdf | p. 4 | Eq. (3)] Variate-level exogenous embedding (Linear: L -> D)
        use_cross = self.mode in ("M1", "M2", "M3")
        if use_cross:
            if self.d_exo < 1:
                raise ValueError(f"d_exo must be >= 1 for mode={self.mode}, got {self.d_exo}")
            self.exo_embed: nn.Linear | None = nn.Linear(self.seq_len, self.d_model)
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

        # [TimeXer.pdf | p. 6 | Eq. (8)] Direct [H * Q] or 1-step recursive [1 * Q] linear quantile head
        head_horizon = self.horizon if self.decoding_mode == "direct" else 1
        self.head = nn.Linear((self.n_patches + 1) * self.d_model, head_horizon * self.n_quantiles)

        h_steps = torch.arange(1, self.horizon + 1, dtype=torch.float32)
        self.register_buffer("_h_steps", h_steps.view(1, self.horizon, 1), persistent=False)
        self.register_buffer(
            "_sqrt_h_steps", h_steps.sqrt().view(1, self.horizon, 1), persistent=False
        )

    def _encode_exogenous(
        self,
        bsz: int,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        del x_text  # M3 text channels are routed through _encode_text and text_cross_attn.
        if self.mode == "M0":
            return None

        if x_exo is None:
            raise ValueError(f"x_exo is required when mode={self.mode!r}")
        assert x_exo.shape == (bsz, self.seq_len, self.d_exo), (
            f"Expected x_exo shape {(bsz, self.seq_len, self.d_exo)}, got {tuple(x_exo.shape)}"
        )
        assert self.exo_embed is not None
        exo_in = x_exo
        if self.use_exo_instance_norm:
            exo_stats = exo_in.float() if exo_in.dtype in (torch.float16, torch.bfloat16) else exo_in
            exo_mean = exo_stats.mean(dim=1, keepdim=True).detach().to(dtype=exo_in.dtype)
            exo_var = exo_stats.var(dim=1, unbiased=False, keepdim=True)
            exo_std = torch.sqrt(exo_var + 1e-5).detach().to(dtype=exo_in.dtype)
            exo_in = (exo_in - exo_mean) / exo_std
        v_num = self.exo_embed(exo_in.transpose(1, 2))  # [B, d_exo, D]
        return self.embed_dropout(v_num)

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

    def _encode_representation(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None,
        x_text: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz = x_endo.size(0)
        if self.mode == "M2":
            if x_text is None:
                raise ValueError("x_text is required when mode='M2'")
            assert x_text.shape == (bsz, self.seq_len, self.d_text), (
                f"Expected x_text shape {(bsz, self.seq_len, self.d_text)}, got {tuple(x_text.shape)}"
            )
            patch_input = torch.cat(
                [x_endo, x_text.to(device=x_endo.device, dtype=x_endo.dtype)], dim=-1
            )
        else:
            patch_input = x_endo

        patches = patch_input.unfold(
            dimension=1, size=self.patch_len, step=self.patch_stride
        )  # [B, N_p, C_patch, P]
        patches_flat = patches.reshape(
            bsz, self.n_patches, patch_input.size(-1) * self.patch_len
        )
        pos_emb = self.pos_emb.to(device=x_endo.device, dtype=x_endo.dtype)
        patch_emb = self.embed_dropout(self.patch_proj(patches_flat) + pos_emb)  # [B, N_p, D]
        g = self.global_token.expand(bsz, 1, self.d_model).to(dtype=x_endo.dtype)  # [B, 1, D]

        v_exo = self._encode_exogenous(bsz, x_exo, x_text)
        v_txt, text_has_news = self._encode_text(bsz, x_text)
        for layer in self.layers:
            patch_emb, g = layer(
                patch_emb,
                g,
                v_exo,
                v_txt=v_txt,
                text_has_news=text_has_news,
            )

        enc_tokens = self.final_norm(torch.cat([patch_emb, g], dim=1))  # [B, N_p + 1, D]
        return enc_tokens.reshape(bsz, (self.n_patches + 1) * self.d_model)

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

    def _forward_raw(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return standardized unsorted quantile predictions ``q_tilde`` of shape ``[B, H, Q]``."""
        assert x_endo.ndim == 3, f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}"
        bsz, seq_len, d_endo = x_endo.shape
        assert seq_len == self.seq_len and d_endo == self.d_endo, (
            f"Expected x_endo [B, {self.seq_len}, {self.d_endo}], got {tuple(x_endo.shape)}"
        )

        if self.decoding_mode == "direct":
            flat_repr = self._encode_representation(x_endo, x_exo, x_text)
            raw = self.head(flat_repr).reshape(bsz, self.horizon, self.n_quantiles)  # [B, H, Q]
            return (
                _apply_softplus_monotonicity(raw)
                if self.monotonicity_mode == "softplus"
                else raw
            )

        cur_endo = x_endo
        cur_exo = x_exo
        cur_text = x_text
        cum_q: torch.Tensor | None = None
        cum_steps: list[torch.Tensor] = []
        for step in range(self.horizon):
            flat_repr = self._encode_representation(cur_endo, cur_exo, cur_text)
            raw_step = self.head(flat_repr).reshape(bsz, 1, self.n_quantiles)
            step_q = (
                _apply_softplus_monotonicity(raw_step)
                if self.monotonicity_mode == "softplus"
                else raw_step
            )
            cum_q = step_q if cum_q is None else (cum_q + step_q)
            cum_steps.append(cum_q)

            if step + 1 < self.horizon:
                pred_median = step_q[:, 0, self._median_idx]
                cur_endo = self._slide_endo_window(cur_endo, pred_median)
                if cur_exo is not None:
                    cur_exo = torch.cat([cur_exo[:, 1:, :], cur_exo[:, -1:, :]], dim=1)
                if cur_text is not None:
                    cur_text = torch.cat([cur_text[:, 1:, :], cur_text[:, -1:, :]], dim=1)
        return torch.cat(cum_steps, dim=1)  # [B, H, Q]

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for [B, L, d_endo] -> [B, H, Q]."""
        q_tilde = self._forward_raw(x_endo, x_exo=x_exo, x_text=x_text)
        bsz = q_tilde.size(0)

        if (revin_mu is None) != (revin_sigma is None):
            raise ValueError("revin_mu and revin_sigma must both be provided or both be None")
        if revin_mu is not None and revin_sigma is not None:
            assert revin_mu.shape == (bsz,), (
                f"Expected revin_mu shape ({bsz},), got {tuple(revin_mu.shape)}"
            )
            assert revin_sigma.shape == (bsz,), (
                f"Expected revin_sigma shape ({bsz},), got {tuple(revin_sigma.shape)}"
            )
            # [Драфт_отчета_v6 | Sec 3.3] Diffusion denormalization: h*mu + sqrt(h)*sigma*q_tilde
            mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
            sigma = revin_sigma.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
            h_steps = self._h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype)
            sqrt_h = self._sqrt_h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype)
            q_hat = h_steps * mu + sqrt_h * sigma * q_tilde  # [B, H, Q]
        else:
            q_hat = q_tilde

        # Post-hoc monotonicity strictly in eval() so lambda_cross keeps gradients in train()
        if not self.training:
            if self.monotonicity_mode == "chernozhukov":
                q_hat = torch.sort(q_hat, dim=-1).values
            elif self.monotonicity_mode == "pava":
                q_hat = pava_isotonic_projection(q_hat)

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

        out_flat = self.forward(
            x_endo_flat,
            x_exo=x_exo_flat,
            x_text=x_text_flat,
            revin_mu=mu_flat,
            revin_sigma=sigma_flat,
        )
        out = out_flat.reshape(b_dates, n_assets, self.horizon, self.n_quantiles)
        assert out.shape == (b_dates, n_assets, self.horizon, self.n_quantiles)
        return out
