"""Phase 0 deterministic golden snapshot across all retained Stage 1 combinations.

Captures the seed-42 5-step train-mode forward + pinball loss + backward + AdamW
reference trajectory across the 5 retained time-series backbones x 3 fusions x
3 text-bag aggregators (35 unique combinations covering the 5 x 3 x 3 grid)
using the untouched legacy Stage 1 implementations prior to framework pruning.

Grounded in:
- [models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)]
- [models/probabilistic_finance/Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)]
- [models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, App. J]
- [models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from src.models.baselines_neural import DLinearQR, PatchTSTQR, iTransformerQR
from src.models.direct_quantile_heads import (
    DirectHTQFHead,
    DirectIQFHead,
    NeuralHorizonScaleHead,
    compute_causal_revin_regime_stats,
)
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
    compute_causal_news_scale_feats,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.models.text_mil import (
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)
from src.models.timemixer_qr import TimeMixerQR
from src.models.timexer_qr import TimeXerQR

RETAINED_BACKBONES: tuple[str, ...] = (
    "dlinear",
    "patchtst",
    "timemixer",
    "timexer",
    "itransformer",
)
RETAINED_FUSIONS: tuple[str, ...] = (
    "none",
    "timemmd",
    "msgca",
)
RETAINED_AGGREGATORS: tuple[str, ...] = (
    "naive_mean",
    "gated_mil",
    "set_transformer",
)
GOLDEN_GRAD_GROUPS: tuple[str, ...] = (
    "backbone",
    "head",
    "scale",
    "fusion",
    "aggregator",
)

_CANONICAL_MAIN_REPO = Path("/home/finch/dev/DecisionForecast")
_LOCAL_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN_PATH: Path = (
    _CANONICAL_MAIN_REPO / "artifacts" / "golden" / "stage1_golden_s42.npz"
    if _CANONICAL_MAIN_REPO.exists()
    else _LOCAL_REPO_ROOT / "artifacts" / "golden" / "stage1_golden_s42.npz"
)

_SNAPSHOT_FIELDS: tuple[str, ...] = (
    "q_hat_steps",
    "sigma_h_steps",
    "loss_steps",
    "grad_norms",
    "step0_grad_norm",
    "step0_group_grad_norms",
)


def resolve_golden_key(
    backbone_name: str,
    fusion_name: str,
    aggregator_name: str = "none",
) -> str:
    """Map any ``(backbone, fusion, aggregator)`` triple to its canonical snapshot key."""
    bb = backbone_name.strip().lower()
    fus = fusion_name.strip().lower()
    agg = aggregator_name.strip().lower()
    if bb not in RETAINED_BACKBONES:
        raise ValueError(
            f"Unknown backbone_name {backbone_name!r}; expected one of {RETAINED_BACKBONES}"
        )
    if fus not in RETAINED_FUSIONS:
        raise ValueError(
            f"Unknown fusion_name {fusion_name!r}; expected one of {RETAINED_FUSIONS}"
        )
    if fus == "none":
        if agg not in ("none", *RETAINED_AGGREGATORS):
            raise ValueError(
                f"Unknown aggregator_name {aggregator_name!r}; "
                f"expected 'none' or one of {RETAINED_AGGREGATORS}"
            )
        return f"{bb}__none__none"
    if agg not in RETAINED_AGGREGATORS:
        raise ValueError(
            f"Multimodal fusion {fusion_name!r} requires aggregator_name in "
            f"{RETAINED_AGGREGATORS}, got {aggregator_name!r}"
        )
    return f"{bb}__{fus}__{agg}"


def iter_canonical_golden_combos() -> tuple[tuple[str, str, str], ...]:
    """Return the 35 unique canonical ``(backbone, fusion, aggregator)`` triples."""
    combos: list[tuple[str, str, str]] = []
    for bb in RETAINED_BACKBONES:
        combos.append((bb, "none", "none"))
        for fus in RETAINED_FUSIONS:
            if fus == "none":
                continue
            for agg in RETAINED_AGGREGATORS:
                combos.append((bb, fus, agg))
    assert len(combos) == 35
    return tuple(combos)


def lookup_golden_combo(
    snapshot: Mapping[str, dict[str, np.ndarray]],
    backbone_name: str,
    fusion_name: str,
    aggregator_name: str = "none",
) -> dict[str, np.ndarray]:
    """Resolve any of the 45 ``5 x 3 x 3`` triples (or ``'none'``) against ``snapshot``."""
    key = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    if key not in snapshot:
        raise KeyError(f"Canonical golden key {key!r} not found in snapshot")
    return snapshot[key]


def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
) -> torch.Tensor:
    """Exact multi-quantile pinball loss ``mean(max(tau * u, (tau - 1) * u))``."""
    taus = tuple(float(q) for q in quantiles)
    if len(taus) == 0:
        raise ValueError("quantiles must be non-empty")
    if pred.ndim == target.ndim:
        pred_q = pred.unsqueeze(-1)
    elif pred.ndim == target.ndim + 1 and pred.size(-1) == len(taus):
        pred_q = pred
    else:
        raise ValueError(
            f"Expected pred shape {(*target.shape, len(taus))}, got {tuple(pred.shape)}"
        )
    u = target.unsqueeze(-1) - pred_q  # [B, H, Q]
    tau_view = pred_q.new_tensor(taus).view(*((1,) * target.ndim), len(taus))
    loss_elem = torch.maximum(tau_view * u, (tau_view - 1.0) * u)  # [B, H, Q]
    return loss_elem.mean()


def build_synthetic_golden_batch(
    seed: int = 42,
    batch_size: int = 4,
    seq_len: int = 60,
    horizon: int = 10,
    d_endo: int = 1,
    d_exo: int = 12,
    max_bag: int = 4,
    raw_dim: int = 768,
) -> dict[str, torch.Tensor]:
    """Build deterministic synthetic Stage 1 batch covering empty, sparse, and dense news."""
    if batch_size < 1 or seq_len < 1 or horizon < 1 or d_endo < 1 or d_exo < 0:
        raise ValueError("batch_size, seq_len, horizon, d_endo must be >= 1 and d_exo >= 0")
    if max_bag < 1 or raw_dim < 1:
        raise ValueError("max_bag and raw_dim must be >= 1")

    gen = torch.Generator().manual_seed(int(seed))

    x_endo = torch.randn((batch_size, seq_len, d_endo), generator=gen, dtype=torch.float32)
    x_exo = torch.randn((batch_size, seq_len, d_exo), generator=gen, dtype=torch.float32)
    revin_mu = 0.0005 * torch.randn((batch_size,), generator=gen, dtype=torch.float32)
    revin_sigma = 0.012 + 0.018 * torch.rand((batch_size,), generator=gen, dtype=torch.float32)

    h_steps = torch.arange(1, horizon + 1, dtype=torch.float32).unsqueeze(0)  # [1, H]
    z_target = 0.6 * torch.randn((batch_size, horizon), generator=gen, dtype=torch.float32)
    y_target = (
        h_steps * revin_mu.unsqueeze(1)
        + h_steps.sqrt() * revin_sigma.unsqueeze(1) * z_target
    )  # [B, H]

    bag_embs = torch.randn(
        (batch_size, seq_len, max_bag, raw_dim), generator=gen, dtype=torch.float32
    )
    bag_age_raw = 0.5 + 39.5 * torch.rand(
        (batch_size, seq_len, max_bag), generator=gen, dtype=torch.float32
    )
    bag_off_raw = (
        torch.rand((batch_size, seq_len, max_bag), generator=gen, dtype=torch.float32) > 0.55
    ).to(dtype=torch.float32)
    extra_count_raw = torch.randint(
        0, 3, (batch_size, seq_len), generator=gen, dtype=torch.int64
    ).to(dtype=torch.float32)

    bag_mask = torch.zeros((batch_size, seq_len, max_bag), dtype=torch.bool)

    # b = 0: strictly 100% empty-news window (locks zero-residual unimodal parity)
    # b = 1: sparse-news window (exactly 3 active days)
    if batch_size >= 2:
        sparse_days = sorted({min(10, seq_len - 1), min(35, seq_len - 1), seq_len - 1})
        for idx, day in enumerate(sparse_days):
            n_active = min(max_bag, 1 + (idx % 2))
            bag_mask[1, day, :n_active] = True
            if n_active >= 2:
                bag_off_raw[1, day, 0] = 0.0
                bag_off_raw[1, day, 1] = 1.0
            bag_age_raw[1, day, 0] = 30.0 if idx == 0 else 4.0

    # b >= 2: dense news across days with non-zero ages, carryover (>24h), off-hours, and syndication dup
    dense_counts = torch.randint(
        0, max_bag + 1, (batch_size, seq_len), generator=gen, dtype=torch.int64
    )
    for b_idx in range(2, batch_size):
        for day in range(seq_len):
            cnt = int(dense_counts[b_idx, day].item())
            if day >= max(0, seq_len - 5):
                cnt = max(cnt, min(max_bag, 2))
            elif cnt == 0 and (day + b_idx) % 3 != 0:
                cnt = min(max_bag, 1 + ((day + b_idx) % max_bag))
            if cnt > 0:
                bag_mask[b_idx, day, :cnt] = True
                if cnt >= 2:
                    bag_off_raw[b_idx, day, 0] = 0.0
                    bag_off_raw[b_idx, day, 1] = 1.0
        # Inject an explicit near-duplicate headline pair (cos_sim > 0.90) on the final bar
        if max_bag >= 2:
            last_d = seq_len - 1
            bag_embs[b_idx, last_d, 1] = (
                0.98 * bag_embs[b_idx, last_d, 0] + 0.02 * bag_embs[b_idx, last_d, 1]
            )
            bag_age_raw[b_idx, last_d, 0] = 3.5
            bag_age_raw[b_idx, last_d, 1] = 28.0

    mask_f = bag_mask.to(dtype=torch.float32)
    bag_embs = bag_embs * mask_f.unsqueeze(-1)
    bag_age_hours = bag_age_raw * mask_f
    bag_is_offhours = bag_off_raw * mask_f

    slot_counts = mask_f.sum(dim=-1)  # [B, L]
    msg_count = torch.where(slot_counts > 0.0, slot_counts + extra_count_raw, torch.zeros_like(slot_counts))
    msg_count[0].zero_()

    assert x_endo.shape == (batch_size, seq_len, d_endo)
    assert x_exo.shape == (batch_size, seq_len, d_exo)
    assert y_target.shape == (batch_size, horizon)
    assert revin_mu.shape == (batch_size,)
    assert revin_sigma.shape == (batch_size,)
    assert bag_embs.shape == (batch_size, seq_len, max_bag, raw_dim)
    assert bag_mask.shape == (batch_size, seq_len, max_bag)
    assert msg_count.shape == (batch_size, seq_len)
    assert bag_age_hours.shape == (batch_size, seq_len, max_bag)
    assert bag_is_offhours.shape == (batch_size, seq_len, max_bag)
    assert not bool(bag_mask[0].any()) and float(msg_count[0].sum().item()) == 0.0

    return {
        "x_endo": x_endo,
        "x_exo": x_exo,
        "y_target": y_target,
        "revin_mu": revin_mu,
        "revin_sigma": revin_sigma,
        "bag_embs": bag_embs,
        "bag_mask": bag_mask,
        "msg_count": msg_count,
        "bag_age_hours": bag_age_hours,
        "bag_is_offhours": bag_is_offhours,
    }


def _build_legacy_text_aggregator(
    aggregator_name: str,
    *,
    raw_dim: int,
    dropout: float,
) -> nn.Module:
    agg = aggregator_name.strip().lower()
    if agg == "naive_mean":
        return NaiveMeanTextEncoder(
            raw_dim=raw_dim,
            d_bot=32,
            d_out=16,
            dropout=dropout,
        )
    if agg == "gated_mil":
        try:
            return GatedAttentionMILTextEncoder(
                raw_dim=raw_dim,
                d_bot=32,
                d_mil=32,
                d_out=16,
                dropout=dropout,
            )
        except ValueError:
            # Legacy GatedAttentionMILTextEncoder enforces dropout in [0.3, 0.5] before super().__init__().
            # nn.Dropout.__init__ consumes zero RNG, so initializing at 0.3 and setting p=dropout is bit-exact.
            enc = GatedAttentionMILTextEncoder(
                raw_dim=raw_dim,
                d_bot=32,
                d_mil=32,
                d_out=16,
                dropout=0.3,
            )
            enc.dropout_p = float(dropout)
            for mod in enc.modules():
                if isinstance(mod, nn.Dropout):
                    mod.p = float(dropout)
            return enc
    if agg == "set_transformer":
        return SetTransformerTextEncoder(
            raw_dim=raw_dim,
            d_bot=32,
            d_out=16,
            n_heads=4,
            n_seeds=2,
            dropout=dropout,
            dedup_intra_bag_cos_threshold=0.90,
        )
    raise ValueError(
        f"Unknown aggregator_name {aggregator_name!r}; expected one of {RETAINED_AGGREGATORS}"
    )


def build_legacy_combo(
    backbone_name: str,
    fusion_name: str,
    aggregator_name: str = "none",
    *,
    seed: int = 42,
    seq_len: int = 60,
    horizon: int = 10,
    d_endo: int = 1,
    d_exo: int = 12,
    raw_dim: int = 768,
    dropout: float = 0.0,
) -> tuple[nn.Module, nn.Module | None]:
    """Instantiate canonical legacy ``(forecaster, text_aggregator)`` seeded with ``seed``."""
    _ = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    bb = backbone_name.strip().lower()
    fus = fusion_name.strip().lower()
    use_news_scale = fus != "none"

    torch.manual_seed(int(seed))

    backbone: nn.Module
    if bb == "dlinear":
        backbone = DLinearQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            d_model=32,
            dropout=dropout,
            use_instance_norm=True,
            norm_scope="target_only",
            enable_token_repr=True,
            head_type="direct_iqf",
            direct_head_hidden=64,
            use_horizon_scale_head=True,
            scale_head_hidden=32,
            max_log_scale=1.0,
            student_t_df=5.0,
            student_t_df_end=None,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=use_news_scale,
        )
    elif bb == "patchtst":
        backbone = PatchTSTQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=dropout,
            use_instance_norm=True,
            norm_scope="target_only",
            pool_mode="mean_last",
            head_type="direct_iqf",
            direct_head_hidden=64,
            use_horizon_scale_head=True,
            scale_head_hidden=32,
            max_log_scale=1.0,
            student_t_df=5.0,
            student_t_df_end=None,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=use_news_scale,
        )
    elif bb == "timemixer":
        backbone = TimeMixerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            d_model=32,
            d_ff=64,
            e_layers=1,
            dropout=dropout,
            down_sampling_layers=2,
            down_sampling_window=2,
            fmm_pool_mode="mean_last",
            head_type="direct_iqf",
            direct_head_hidden=64,
            use_horizon_scale_head=True,
            scale_head_hidden=32,
            max_log_scale=1.0,
            student_t_df=5.0,
            student_t_df_end=None,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=use_news_scale,
        )
    elif bb == "timexer":
        backbone = TimeXerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            d_text=17,
            mode="M1",
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=dropout,
            use_exo_instance_norm=False,
            use_destat_conditioning=False,
            use_replication_pad=True,
            pool_mode="mean_last",
            exo_embed_mode="linear",
            head_type="direct_iqf",
            direct_head_hidden=64,
            use_horizon_scale_head=True,
            scale_head_hidden=32,
            max_log_scale=1.0,
            student_t_df=5.0,
            student_t_df_end=None,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=use_news_scale,
        )
    elif bb == "itransformer":
        backbone = iTransformerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=dropout,
            use_instance_norm=True,
            norm_scope="target_only",
            head_type="direct_iqf",
            direct_head_hidden=64,
            use_horizon_scale_head=True,
            scale_head_hidden=32,
            max_log_scale=1.0,
            student_t_df=5.0,
            student_t_df_end=None,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=use_news_scale,
        )
    else:
        raise ValueError(f"Unhandled backbone_name {backbone_name!r}")

    if fus == "none":
        return backbone, None

    model: nn.Module
    if fus == "timemmd":
        model = TimeMMDLateFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=17,
            hidden_dim=32,
            dropout=dropout,
            quantiles=STAGE1_QUANTILES,
            use_news_scale=True,
        )
    elif fus == "msgca":
        model = MSGCACrossModalFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=17,
            n_heads=4,
            dropout=dropout,
            quantiles=STAGE1_QUANTILES,
            use_news_scale=True,
        )
    else:
        raise ValueError(f"Unhandled fusion_name {fusion_name!r}")

    text_agg = _build_legacy_text_aggregator(
        aggregator_name,
        raw_dim=raw_dim,
        dropout=dropout,
    )
    return model, text_agg


def _get_legacy_scale_head(backbone: nn.Module) -> NeuralHorizonScaleHead:
    scale_head = getattr(backbone, "horizon_scale_head", None)
    if isinstance(scale_head, NeuralHorizonScaleHead):
        return scale_head
    scale_head = getattr(backbone, "neural_horizon_scale_head", None)
    if isinstance(scale_head, NeuralHorizonScaleHead):
        return scale_head
    raise TypeError(f"Backbone {type(backbone).__name__} has no NeuralHorizonScaleHead")


def extract_legacy_sigma_h(
    model: nn.Module,
    *,
    x_endo: torch.Tensor,
    x_exo: torch.Tensor | None,
    x_text: torch.Tensor | None,
    revin_mu: torch.Tensor,
    revin_sigma: torch.Tensor,
    regime_stats: torch.Tensor | None = None,
    q_hat_ref: torch.Tensor | None = None,
    atol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact ``(sigma_h [B, H], q_tilde [B, H, Q])`` and verify denorm identity."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        resolved_regime = compute_causal_revin_regime_stats(
            x_endo,
            revin_sigma=revin_sigma,
            regime_stats=regime_stats,
        )

        if isinstance(model, TimeMMDLateFusionWrapper):
            if x_text is None:
                raise ValueError("x_text is required for TimeMMDLateFusionWrapper")
            backbone = model.backbone
            bb_any = cast(Any, backbone)
            bsz = x_endo.size(0)

            x_text_clean = torch.nan_to_num(x_text, nan=0.0, posinf=0.0, neginf=0.0)
            day_has_news = x_text_clean.abs().sum(dim=-1, keepdim=True) > 0  # [B, L, 1]
            win_has_news = day_has_news.any(dim=1, keepdim=True).to(dtype=x_endo.dtype)
            txt_feat = model.text_proj(x_text_clean) * day_has_news.to(dtype=x_text_clean.dtype)
            if model.pooling_mode == "masked_recency":
                assert model.recency_decay_raw is not None
                lags = torch.arange(
                    model.seq_len - 1,
                    -1,
                    -1,
                    device=x_text_clean.device,
                    dtype=x_text_clean.dtype,
                ).view(1, model.seq_len, 1)
                decay = torch.nn.functional.softplus(
                    model.recency_decay_raw.to(
                        device=x_text_clean.device, dtype=x_text_clean.dtype
                    )
                )
                weights = day_has_news.to(dtype=x_text_clean.dtype) * torch.exp(-decay * lags)
                txt_pooled = (txt_feat * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
            else:
                assert model.temporal_pool is not None
                txt_pooled = model.temporal_pool(txt_feat.transpose(1, 2)).squeeze(-1)
            txt_out = model.text_head(txt_pooled)

            h_repr = cast(
                torch.Tensor,
                bb_any.encode_repr(
                    x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    regime_stats=resolved_regime,
                ),
            )
            direct_head = getattr(backbone, "direct_head", None)
            w_num = model.weight_num.to(device=x_endo.device, dtype=x_endo.dtype)
            w_txt = model.weight_text.to(device=x_endo.device, dtype=x_endo.dtype)
            win_has_news_b = day_has_news.any(dim=1, keepdim=True)
            txt_scale = w_txt * win_has_news

            if isinstance(direct_head, DirectIQFHead):
                a_num = direct_head.forward_raw_logits(h_repr, regime_stats=resolved_regime)
                a_txt = txt_out.to(device=a_num.device, dtype=a_num.dtype).reshape(
                    bsz, model.horizon, model.n_quantiles
                )
                a_fused = torch.where(win_has_news_b, w_num * a_num + txt_scale * a_txt, a_num)
                q_tilde = direct_head.reconstruct_from_logits(a_fused)
            elif isinstance(direct_head, DirectHTQFHead):
                p_num = direct_head.forward_raw_params(h_repr, regime_stats=resolved_regime)
                p_txt = txt_out.to(device=p_num.device, dtype=p_num.dtype).reshape(
                    bsz, model.horizon, 4
                )
                p_fused = torch.where(win_has_news_b, w_num * p_num + txt_scale * p_txt, p_num)
                q_tilde = direct_head.reconstruct_from_params(p_fused)
            else:
                q_num = cast(
                    torch.Tensor,
                    bb_any.project_repr_to_standardized_quantiles(
                        h_repr, regime_stats=resolved_regime
                    ),
                )
                q_txt = txt_out.to(device=q_num.device, dtype=q_num.dtype).reshape(
                    bsz, model.horizon, model.n_quantiles
                )
                q_tilde = torch.where(win_has_news_b, w_num * q_num + txt_scale * q_txt, q_num)

            h_enc: torch.Tensor | None = h_repr
            news_scale_feats = (
                compute_causal_news_scale_feats(
                    x_text_clean,
                    txt_pooled,
                    day_has_news,
                    win_has_news.squeeze(-1),
                )
                if model.use_news_scale
                else None
            )
            scale_head = _get_legacy_scale_head(backbone)
            horizon = model.horizon

        elif isinstance(model, MSGCACrossModalFusionWrapper):
            if x_text is None:
                raise ValueError("x_text is required for MSGCACrossModalFusionWrapper")
            backbone = model.backbone
            bb_any = cast(Any, backbone)
            bsz = x_endo.size(0)

            h_i = cast(
                torch.Tensor,
                bb_any.encode_tokens(
                    x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    regime_stats=resolved_regime,
                ),
            )
            x_text_clean = torch.nan_to_num(
                x_text.to(device=h_i.device, dtype=h_i.dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            day_has_news_2d = x_text_clean.abs().sum(dim=-1) > 0  # [B, L]
            win_has_news_1d = day_has_news_2d.any(dim=-1)  # [B]

            pos = model.pos_emb.to(device=x_text_clean.device, dtype=x_text_clean.dtype)
            h_d_raw = model.text_in_proj(x_text_clean)
            day_mask_f = day_has_news_2d.unsqueeze(-1).to(dtype=x_text_clean.dtype)
            h_d = (h_d_raw + pos) * day_mask_f
            txt_pooled = (h_d_raw * day_mask_f).sum(dim=1) / day_mask_f.sum(dim=1).clamp_min(1.0)

            safe_day = day_has_news_2d.clone()
            safe_day[:, 0] = safe_day[:, 0] | (~win_has_news_1d)
            h_att, _ = model.cross_attn(
                query=h_i,
                key=h_d,
                value=h_d,
                key_padding_mask=~safe_day,
                need_weights=False,
            )
            h_gated = model.proj_a(model.attn_norm(h_att)) * torch.sigmoid(model.proj_b(h_i))
            gate_scale = torch.tanh(model.msgca_gate).to(
                device=h_i.device, dtype=h_i.dtype
            ) * win_has_news_1d.to(dtype=h_i.dtype).view(bsz, 1, 1)
            h_fused = h_i + gate_scale * h_gated

            h_repr = cast(torch.Tensor, bb_any.pool_tokens_to_repr(h_fused))
            q_tilde = cast(
                torch.Tensor,
                bb_any.project_repr_to_standardized_quantiles(
                    h_repr, regime_stats=resolved_regime
                ),
            )
            h_enc = h_repr
            news_scale_feats = (
                compute_causal_news_scale_feats(
                    x_text_clean,
                    txt_pooled,
                    day_has_news_2d.unsqueeze(-1),
                    win_has_news_1d.to(dtype=x_text_clean.dtype).unsqueeze(-1),
                )
                if model.use_news_scale
                else None
            )
            scale_head = _get_legacy_scale_head(backbone)
            horizon = model.horizon

        else:
            bb_any = cast(Any, model)
            h_repr = cast(
                torch.Tensor,
                bb_any.encode_repr(
                    x_endo,
                    x_exo=x_exo,
                    revin_sigma=revin_sigma,
                    regime_stats=resolved_regime,
                ),
            )
            q_tilde = cast(
                torch.Tensor,
                bb_any.project_repr_to_standardized_quantiles(
                    h_repr, regime_stats=resolved_regime
                ),
            )
            h_enc = h_repr if bool(getattr(model, "scale_use_enc_repr", False)) else None
            news_scale_feats = None
            scale_head = _get_legacy_scale_head(model)
            horizon = int(bb_any.horizon)

        sigma_h = scale_head(
            x_endo=x_endo,
            x_exo=x_exo,
            revin_sigma=revin_sigma,
            regime_stats=resolved_regime,
            h_enc=h_enc,
            news_scale_feats=news_scale_feats,
        )  # [B, H]
        assert sigma_h.shape == (x_endo.size(0), horizon)

        if q_hat_ref is not None:
            h_steps = torch.arange(
                1, horizon + 1, device=q_tilde.device, dtype=q_tilde.dtype
            ).view(1, horizon, 1)
            mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(-1, 1, 1)
            q_recon = h_steps * mu + sigma_h.to(
                device=q_tilde.device, dtype=q_tilde.dtype
            ).unsqueeze(-1) * q_tilde
            max_err = float((q_hat_ref.detach() - q_recon).abs().max().item())
            if max_err >= atol:
                raise AssertionError(
                    f"Denormalization parity check failed for {type(model).__name__}: "
                    f"max |q_hat - (h*mu + sigma_h*q_tilde)| = {max_err:.3e} >= {atol:.3e}"
                )

        return sigma_h.detach().clone(), q_tilde.detach().clone()


def _classify_param_group(param_key: str, *, is_wrapped: bool) -> str:
    if param_key.startswith("aggregator."):
        return "aggregator"
    rel = param_key.removeprefix("model.")
    if is_wrapped and not rel.startswith("backbone."):
        return "fusion"
    bb_rel = rel.removeprefix("backbone.") if is_wrapped else rel
    if bb_rel.startswith(("horizon_scale_head.", "neural_horizon_scale_head.")):
        return "scale"
    if bb_rel.startswith(("direct_head.", "head.")):
        return "head"
    return "backbone"


def _compute_grad_norms(
    model: nn.Module,
    text_agg: nn.Module | None,
) -> tuple[float, dict[str, float], dict[str, float]]:
    is_wrapped = isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
    named_params: list[tuple[str, nn.Parameter]] = [
        (f"model.{name}", p) for name, p in model.named_parameters() if p.requires_grad
    ]
    if text_agg is not None:
        named_params.extend(
            (f"aggregator.{name}", p)
            for name, p in text_agg.named_parameters()
            if p.requires_grad
        )

    total_sq = 0.0
    group_sq: dict[str, float] = {grp: 0.0 for grp in GOLDEN_GRAD_GROUPS}
    per_param: dict[str, float] = {}

    for key, param in named_params:
        if param.grad is None:
            norm_val = 0.0
        else:
            norm_val = float(torch.linalg.vector_norm(param.grad.detach().float()).item())
        per_param[key] = norm_val
        sq = norm_val * norm_val
        total_sq += sq
        grp = _classify_param_group(key, is_wrapped=is_wrapped)
        group_sq[grp] += sq

    total_norm = math.sqrt(total_sq)
    group_norms = {grp: math.sqrt(val) for grp, val in group_sq.items()}
    return total_norm, group_norms, per_param


def run_legacy_5step_trajectory(
    backbone_name: str,
    fusion_name: str,
    aggregator_name: str = "none",
    *,
    seed: int = 42,
    n_steps: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run deterministic ``n_steps`` train-mode forward + pinball + backward + AdamW trajectory."""
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")

    combo_key = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    resolved_batch = (
        build_synthetic_golden_batch(seed=seed) if batch is None else dict(batch)
    )

    x_endo = resolved_batch["x_endo"]
    x_exo = resolved_batch["x_exo"]
    y_target = resolved_batch["y_target"]
    revin_mu = resolved_batch["revin_mu"]
    revin_sigma = resolved_batch["revin_sigma"]
    bag_embs = resolved_batch["bag_embs"]
    bag_mask = resolved_batch["bag_mask"]
    msg_count = resolved_batch["msg_count"]
    bag_age_hours = resolved_batch["bag_age_hours"]
    bag_is_offhours = resolved_batch["bag_is_offhours"]

    bsz, seq_len, d_endo = x_endo.shape
    d_exo = x_exo.size(-1)
    horizon = y_target.size(-1)
    raw_dim = bag_embs.size(-1)
    n_quantiles = len(STAGE1_QUANTILES)

    model, text_agg = build_legacy_combo(
        backbone_name,
        fusion_name,
        aggregator_name,
        seed=seed,
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        raw_dim=raw_dim,
        dropout=0.0,
    )
    model.train()
    if text_agg is not None:
        text_agg.train()

    trainable_params: list[nn.Parameter] = [
        p for p in model.parameters() if p.requires_grad
    ]
    if text_agg is not None:
        trainable_params.extend(p for p in text_agg.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    regime_stats = compute_causal_revin_regime_stats(x_endo, revin_sigma=revin_sigma)

    q_hat_list: list[np.ndarray] = []
    sigma_h_list: list[np.ndarray] = []
    loss_list: list[float] = []
    grad_norm_list: list[float] = []
    step0_group_norms: dict[str, float] = {}
    step0_param_norms: dict[str, float] = {}

    for step_idx in range(n_steps):
        optimizer.zero_grad(set_to_none=True)

        x_text: torch.Tensor | None
        if text_agg is not None:
            x_text = cast(
                torch.Tensor,
                text_agg(
                    bag_embs,
                    bag_mask,
                    msg_count,
                    bag_age_hours=bag_age_hours,
                    bag_is_offhours=bag_is_offhours,
                ),
            )
            assert x_text.shape == (bsz, seq_len, 17)
        else:
            x_text = None

        q_hat = cast(
            torch.Tensor,
            model(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=revin_mu,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
            ),
        )  # [B, H, Q]
        assert q_hat.shape == (bsz, horizon, n_quantiles)

        sigma_h, _ = extract_legacy_sigma_h(
            model,
            x_endo=x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            regime_stats=regime_stats,
            q_hat_ref=q_hat,
            atol=1e-6,
        )  # [B, H]
        assert sigma_h.shape == (bsz, horizon)

        loss = pinball_loss(q_hat, y_target, quantiles=STAGE1_QUANTILES)
        loss.backward()

        total_gnorm, grp_gnorms, param_gnorms = _compute_grad_norms(model, text_agg)
        if step_idx == 0:
            step0_group_norms = grp_gnorms
            step0_param_norms = param_gnorms

        optimizer.step()

        q_hat_list.append(q_hat.detach().cpu().to(dtype=torch.float32).numpy())
        sigma_h_list.append(sigma_h.detach().cpu().to(dtype=torch.float32).numpy())
        loss_list.append(float(loss.detach().cpu().item()))
        grad_norm_list.append(float(total_gnorm))

    q_hat_steps = np.stack(q_hat_list, axis=0).astype(np.float32)  # [5, B, H, Q]
    sigma_h_steps = np.stack(sigma_h_list, axis=0).astype(np.float32)  # [5, B, H]
    loss_steps = np.asarray(loss_list, dtype=np.float32)  # [5]
    grad_norms = np.asarray(grad_norm_list, dtype=np.float32)  # [5]
    step0_grad_norm = np.asarray([grad_norm_list[0]], dtype=np.float32)  # [1]
    step0_group_arr = np.asarray(
        [step0_group_norms[grp] for grp in GOLDEN_GRAD_GROUPS], dtype=np.float32
    )  # [5]

    assert q_hat_steps.shape == (n_steps, bsz, horizon, n_quantiles)
    assert sigma_h_steps.shape == (n_steps, bsz, horizon)
    assert loss_steps.shape == (n_steps,)
    assert grad_norms.shape == (n_steps,)
    assert step0_grad_norm.shape == (1,)
    assert step0_group_arr.shape == (len(GOLDEN_GRAD_GROUPS),)

    return {
        "combo_key": combo_key,
        "q_hat_steps": q_hat_steps,
        "sigma_h_steps": sigma_h_steps,
        "loss_steps": loss_steps,
        "grad_norms": grad_norms,
        "step0_grad_norm": step0_grad_norm,
        "step0_group_grad_norms": step0_group_arr,
        "step0_group_grad_norms_dict": step0_group_norms,
        "step0_param_grad_norms": step0_param_norms,
    }


def _load_golden_npz(path: Path) -> dict[str, dict[str, np.ndarray]] | None:
    if not path.is_file():
        return None
    expected_keys = [
        resolve_golden_key(bb, fus, agg)
        for bb, fus, agg in iter_canonical_golden_combos()
    ]
    with np.load(path, allow_pickle=False) as archive:
        files = set(archive.files)
        out: dict[str, dict[str, np.ndarray]] = {}
        for combo_key in expected_keys:
            entry: dict[str, np.ndarray] = {}
            for field in _SNAPSHOT_FIELDS:
                npz_key = f"{combo_key}__{field}"
                if npz_key not in files:
                    return None
                entry[field] = np.asarray(archive[npz_key], dtype=np.float32)
            out[combo_key] = entry
    return out


def generate_or_load_golden_snapshot(
    snapshot_path: Path | None = None,
    *,
    force_rebuild: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Load or deterministically build & save all 35 canonical seed-42 trajectories."""
    target_path = DEFAULT_GOLDEN_PATH if snapshot_path is None else Path(snapshot_path)
    if not force_rebuild:
        loaded = _load_golden_npz(target_path)
        if loaded is not None:
            return loaded

    batch = build_synthetic_golden_batch(seed=42)
    snapshot: dict[str, dict[str, np.ndarray]] = {}
    flat_arrays: dict[str, np.ndarray] = {}

    for bb, fus, agg in iter_canonical_golden_combos():
        traj = run_legacy_5step_trajectory(
            bb,
            fus,
            agg,
            seed=42,
            n_steps=5,
            lr=1e-3,
            weight_decay=1e-4,
            batch=batch,
        )
        combo_key = str(traj["combo_key"])
        entry: dict[str, np.ndarray] = {
            field: np.asarray(traj[field], dtype=np.float32)
            for field in _SNAPSHOT_FIELDS
        }
        snapshot[combo_key] = entry
        for field, arr in entry.items():
            flat_arrays[f"{combo_key}__{field}"] = arr

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.stem}.tmp.npz")
    cast(Any, np.savez_compressed)(tmp_path, **flat_arrays)
    tmp_path.replace(target_path)
    return snapshot


__all__ = [
    "DEFAULT_GOLDEN_PATH",
    "GOLDEN_GRAD_GROUPS",
    "RETAINED_AGGREGATORS",
    "RETAINED_BACKBONES",
    "RETAINED_FUSIONS",
    "build_legacy_combo",
    "build_synthetic_golden_batch",
    "extract_legacy_sigma_h",
    "generate_or_load_golden_snapshot",
    "iter_canonical_golden_combos",
    "lookup_golden_combo",
    "pinball_loss",
    "resolve_golden_key",
    "run_legacy_5step_trajectory",
]
