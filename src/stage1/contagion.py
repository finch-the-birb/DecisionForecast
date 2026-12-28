"""N_t-agnostic permutation-equivariant cross-asset contagion block (Track 06 T4).

Combines two compatible levels grounded in [Lee_2019_Set_Transformer.pdf | pp. 3-4 | Eqs. (9)-(10)]:
1. Causal cross-sectional tail & news context (median, IQR, 5%-left-tail crash quantile,
   fraction of -2sigma breakdowns, and cross-ticker news surge at origin bar ``L - 1``).
2. Induced-Point Set-Attention Block (``ISAB``, ``M = 8`` inducing points, ``O(N_t * M)``),
   masked by ``valid_mask`` so invalid/delisted tickers never contaminate active assets.
Both are merged onto ``h_repr`` through a zero-initialized ``tanh(alpha_cs)`` residual gate.
"""

from __future__ import annotations

import math

import torch
from torch import nn

CS_CONTEXT_DIM: int = 5


def compute_cross_sectional_context(
    x_endo: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    x_text: torch.Tensor | None = None,
    *,
    endo_ret_idx: int = 0,
    std_floor: float = 1e-6,
) -> torch.Tensor:
    """Compute strictly causal permutation-invariant cross-sectional statistics ``[B, 5]``.

    Stats computed across active tradable tickers at origin bar ``t = L - 1`` (never peeking
    past ``L - 1``). ``x_endo[:, :, :, endo_ret_idx]`` returns are expected to be
    standardized return shocks (RevIN-normalized / standardized scale rather than raw
    unscaled returns):
      0. Cross-sectional median standardized return shock.
      1. Cross-sectional IQR (``q75 - q25``).
      2. 5%-left-tail market crash quantile (``q05``).
      3. Fraction of active tickers with ``r_{L-1} <= -2 * sigma_window``.
      4. Cross-ticker news surge (fraction of active tickers with ``msg_count > 0`` at ``L - 1``;
         ``0.0`` when ``x_text is None``).
    """
    if x_endo.ndim != 4:
        raise ValueError(f"Expected x_endo [B, N, L, D_endo], got {tuple(x_endo.shape)}")
    bsz, n_assets, seq_len, d_endo = x_endo.shape
    if not (0 <= int(endo_ret_idx) < d_endo):
        raise ValueError(f"endo_ret_idx={endo_ret_idx} out of range for d_endo={d_endo}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if valid_mask is None:
        mask = torch.ones((bsz, n_assets), device=x_endo.device, dtype=torch.bool)
    else:
        if valid_mask.shape != (bsz, n_assets):
            raise ValueError(f"Expected valid_mask {(bsz, n_assets)}, got {tuple(valid_mask.shape)}")
        mask = valid_mask.to(device=x_endo.device, dtype=torch.bool)

    if x_text is not None and (x_text.ndim != 4 or x_text.shape[:3] != (bsz, n_assets, seq_len)):
        raise ValueError(f"Expected x_text [B={bsz}, N={n_assets}, L={seq_len}, D_text], got {tuple(x_text.shape)}")

    ret_win = x_endo[:, :, :, int(endo_ret_idx)].float()
    r_last = ret_win[:, :, -1]
    clean_win = torch.nan_to_num(ret_win, nan=0.0, posinf=0.0, neginf=0.0)
    win_std = clean_win.std(dim=-1, unbiased=False).clamp_min(float(std_floor))
    if x_text is not None:
        news_last = torch.nan_to_num(x_text[:, :, -1, -1].float(), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        news_last = None

    q_levels = torch.tensor([0.05, 0.25, 0.50, 0.75], device=x_endo.device, dtype=torch.float32)
    out = torch.zeros((bsz, CS_CONTEXT_DIM), device=x_endo.device, dtype=torch.float32)

    for b in range(bsz):
        active = mask[b] & torch.isfinite(r_last[b])
        if not bool(active.any()):
            continue
        vals = r_last[b, active]
        qs = torch.quantile(vals, q_levels)
        q05, q25, q50, q75 = qs[0], qs[1], qs[2], qs[3]
        frac_neg2sig = (vals <= -2.0 * win_std[b, active]).float().mean()
        news_surge = (news_last[b, active] > 0.0).float().mean() if news_last is not None else vals.new_tensor(0.0)
        out[b, 0] = q50
        out[b, 1] = q75 - q25
        out[b, 2] = q05
        out[b, 3] = frac_neg2sig
        out[b, 4] = news_surge

    return out.to(dtype=x_endo.dtype)


class _MultiheadAttentionBlock(nn.Module):
    """Set-Transformer Multihead Attention Block (``MAB``) with pre-LN residual FFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(query=q, key=k, value=k, key_padding_mask=key_padding_mask, need_weights=False)
        h = self.norm1(q + attn_out)
        return self.norm2(h + self.ffn(h))


class CrossAssetContagionBlock(nn.Module):
    """Permutation-equivariant, ``N_t``-agnostic cross-asset contagion layer.

    Uses zero-initialized ``tanh(alpha_cs)`` residual gating so initialization matches
    the Channel-Independent baseline identically before smoothly learning contagion.
    """

    def __init__(
        self,
        d_repr: int,
        *,
        n_inducing: int = 8,
        n_heads: int = 4,
        dropout: float = 0.1,
        endo_ret_idx: int = 0,
    ) -> None:
        super().__init__()
        if int(d_repr) < 1 or int(n_inducing) < 1 or int(n_heads) < 1 or int(d_repr) % int(n_heads) != 0:
            raise ValueError("Invalid CrossAssetContagionBlock dimensions or d_repr % n_heads != 0")
        if not math.isfinite(float(dropout)) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.d_repr: int = int(d_repr)
        self.n_inducing: int = int(n_inducing)
        self.n_heads: int = int(n_heads)
        self.dropout_p: float = float(dropout)
        self.endo_ret_idx: int = int(endo_ret_idx)

        self.inducing_points = nn.Parameter(torch.randn(1, self.n_inducing, self.d_repr) * (1.0 / math.sqrt(self.d_repr)))
        self.mab_ind = _MultiheadAttentionBlock(self.d_repr, self.n_heads, self.dropout_p)
        self.mab_out = _MultiheadAttentionBlock(self.d_repr, self.n_heads, self.dropout_p)
        self.cs_proj = nn.Sequential(
            nn.LayerNorm(CS_CONTEXT_DIM),
            nn.Linear(CS_CONTEXT_DIM, self.d_repr),
            nn.GELU(),
            nn.Linear(self.d_repr, self.d_repr),
        )
        self.alpha_cs = nn.Parameter(torch.zeros(1))

    def get_contagion_diagnostics(self) -> dict[str, float]:
        alpha = self.alpha_cs.detach().float()
        return {
            "contagion_alpha_raw": float(alpha.mean().item()),
            "contagion_alpha_tanh": float(torch.tanh(alpha).mean().item()),
        }

    def forward(
        self,
        h_repr: torch.Tensor,
        x_endo: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        x_text: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if h_repr.ndim != 3 or h_repr.size(-1) != self.d_repr:
            raise ValueError(f"Expected h_repr [B, N, {self.d_repr}], got {tuple(h_repr.shape)}")
        bsz, n_assets, _ = h_repr.shape
        if x_endo.ndim != 4 or x_endo.shape[:2] != (bsz, n_assets):
            raise ValueError(f"Expected x_endo leading shape {(bsz, n_assets)}, got {tuple(x_endo.shape)}")

        if valid_mask is None:
            mask = torch.ones((bsz, n_assets), device=h_repr.device, dtype=torch.bool)
        else:
            if valid_mask.shape != (bsz, n_assets):
                raise ValueError(f"Expected valid_mask {(bsz, n_assets)}, got {tuple(valid_mask.shape)}")
            mask = valid_mask.to(device=h_repr.device, dtype=torch.bool)

        row_has_valid = mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~row_has_valid)

        # Scope non-finite sanitization strictly to inactive (~mask) ticker positions so
        # active-ticker NaN/Inf values propagate loudly while inactive padding never triggers
        # 0 * NaN gradient leakage in backward for direct callers outside SynchronizedPanelDataset.
        mask_exp = mask.unsqueeze(-1)
        h_safe = torch.where(mask_exp, h_repr, torch.nan_to_num(h_repr, nan=0.0, posinf=0.0, neginf=0.0))
        h_clean = torch.where(mask_exp, h_safe, torch.zeros_like(h_safe))
        inducing = self.inducing_points.to(device=h_repr.device, dtype=h_repr.dtype).expand(bsz, -1, -1)
        h_ind = self.mab_ind(inducing, h_clean, key_padding_mask=~safe_mask)
        isab_out = self.mab_out(h_clean, h_ind)

        cs_stats = compute_cross_sectional_context(
            x_endo, valid_mask=mask, x_text=x_text, endo_ret_idx=self.endo_ret_idx,
        ).to(device=h_repr.device, dtype=h_repr.dtype)
        cs_ctx = self.cs_proj(cs_stats).unsqueeze(1)

        active_out = (mask & row_has_valid.unsqueeze(1)).unsqueeze(-1).to(dtype=h_repr.dtype)
        delta = (isab_out + cs_ctx) * active_out
        gate = torch.tanh(self.alpha_cs).to(device=h_repr.device, dtype=h_repr.dtype)
        return h_safe + gate * delta


__all__ = ["CS_CONTEXT_DIM", "CrossAssetContagionBlock", "compute_cross_sectional_context"]
