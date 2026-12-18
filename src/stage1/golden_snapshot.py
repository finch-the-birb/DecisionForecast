"""Standalone deterministic Stage 1 golden snapshot and 35-combo parity harness (zero legacy imports)."""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from src.models.backbones import (
    DLinearBackbone,
    PatchTSTBackbone,
    TimeMixerBackbone,
    TimeXerBackbone,
    iTransformerBackbone,
)
from src.models.direct_quantile_heads import compute_causal_revin_regime_stats
from src.models.quantile_losses import STAGE1_QUANTILES, pinball_loss
from src.models.text_mil import (
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)
from src.stage1.contracts import TSBackboneProtocol
from src.stage1.forecaster import Stage1Forecaster
from src.stage1.fusions import IdentityFusion, MSGCAFusion, TimeMMDFusion
from src.stage1.heads import AsymHARScaleHead, DirectIQFQuantileHead

RETAINED_BACKBONES: tuple[str, ...] = ("dlinear", "patchtst", "timemixer", "timexer", "itransformer")
RETAINED_FUSIONS: tuple[str, ...] = ("none", "timemmd", "msgca")
RETAINED_AGGREGATORS: tuple[str, ...] = ("naive_mean", "gated_mil", "set_transformer")
GOLDEN_GRAD_GROUPS: tuple[str, ...] = ("backbone", "head", "scale", "fusion", "aggregator")

_MAIN_REPO = Path("/home/finch/dev/DecisionForecast")
_GOLDEN_DIR = (_MAIN_REPO if _MAIN_REPO.exists() else Path(__file__).resolve().parents[2]) / "artifacts" / "golden"
DEFAULT_GOLDEN_PATH: Path = _GOLDEN_DIR / "stage1_golden_s42.npz"
DEFAULT_GOLDEN_INIT_WEIGHTS_PATH: Path = _GOLDEN_DIR / "stage1_golden_init_weights_s42.npz"
_SNAPSHOT_FIELDS = ("q_hat_steps", "sigma_h_steps", "loss_steps", "grad_norms", "step0_grad_norm", "step0_group_grad_norms")
_INIT_WEIGHTS_CACHE: dict[Path, dict[str, np.ndarray]] = {}


def resolve_golden_key(backbone_name: str, fusion_name: str, aggregator_name: str = "none") -> str:
    bb, fus, agg = backbone_name.strip().lower(), fusion_name.strip().lower(), aggregator_name.strip().lower()
    if bb not in RETAINED_BACKBONES or fus not in RETAINED_FUSIONS:
        raise ValueError(f"Unknown backbone={backbone_name!r} or fusion={fusion_name!r}")
    if fus == "none":
        if agg not in ("none", *RETAINED_AGGREGATORS):
            raise ValueError(f"Unknown aggregator_name {aggregator_name!r}")
        return f"{bb}__none__none"
    if agg not in RETAINED_AGGREGATORS:
        raise ValueError(f"Multimodal fusion {fusion_name!r} requires aggregator in {RETAINED_AGGREGATORS}, got {aggregator_name!r}")
    return f"{bb}__{fus}__{agg}"


def iter_canonical_golden_combos() -> tuple[tuple[str, str, str], ...]:
    combos = [(bb, f, a) for bb in RETAINED_BACKBONES for f, a in (("none", "none"), *((fu, ag) for fu in ("timemmd", "msgca") for ag in RETAINED_AGGREGATORS))]
    assert len(combos) == 35
    return tuple(combos)


def lookup_golden_combo(snapshot: Mapping[str, dict[str, np.ndarray]], backbone_name: str, fusion_name: str, aggregator_name: str = "none") -> dict[str, np.ndarray]:
    key = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    if key not in snapshot:
        raise KeyError(f"Canonical golden key {key!r} not found in snapshot")
    return snapshot[key]


def build_synthetic_golden_batch(
    seed: int = 42, batch_size: int = 4, seq_len: int = 60, horizon: int = 10,
    d_endo: int = 1, d_exo: int = 12, max_bag: int = 4, raw_dim: int = 768,
) -> dict[str, torch.Tensor]:
    if min(batch_size, seq_len, horizon, d_endo, max_bag, raw_dim) < 1 or d_exo < 0:
        raise ValueError("Invalid batch dimensions in build_synthetic_golden_batch")
    gen = torch.Generator().manual_seed(int(seed))
    x_endo = torch.randn((batch_size, seq_len, d_endo), generator=gen, dtype=torch.float32)
    x_exo = torch.randn((batch_size, seq_len, d_exo), generator=gen, dtype=torch.float32)
    revin_mu = 0.0005 * torch.randn((batch_size,), generator=gen, dtype=torch.float32)
    revin_sigma = 0.012 + 0.018 * torch.rand((batch_size,), generator=gen, dtype=torch.float32)
    h_steps = torch.arange(1, horizon + 1, dtype=torch.float32).unsqueeze(0)
    y_target = h_steps * revin_mu.unsqueeze(1) + h_steps.sqrt() * revin_sigma.unsqueeze(1) * (0.6 * torch.randn((batch_size, horizon), generator=gen, dtype=torch.float32))
    bag_embs = torch.randn((batch_size, seq_len, max_bag, raw_dim), generator=gen, dtype=torch.float32)
    bag_age_raw = 0.5 + 39.5 * torch.rand((batch_size, seq_len, max_bag), generator=gen, dtype=torch.float32)
    bag_off_raw = (torch.rand((batch_size, seq_len, max_bag), generator=gen, dtype=torch.float32) > 0.55).float()
    extra_cnt = torch.randint(0, 3, (batch_size, seq_len), generator=gen, dtype=torch.int64).float()
    bag_mask = torch.zeros((batch_size, seq_len, max_bag), dtype=torch.bool)
    if batch_size >= 2:
        for idx, day in enumerate(sorted({min(10, seq_len - 1), min(35, seq_len - 1), seq_len - 1})):
            n_act = min(max_bag, 1 + (idx % 2))
            bag_mask[1, day, :n_act] = True
            if n_act >= 2:
                bag_off_raw[1, day, 0], bag_off_raw[1, day, 1] = 0.0, 1.0
            bag_age_raw[1, day, 0] = 30.0 if idx == 0 else 4.0
    dense_counts = torch.randint(0, max_bag + 1, (batch_size, seq_len), generator=gen, dtype=torch.int64)
    for b_idx in range(2, batch_size):
        for day in range(seq_len):
            cnt = int(dense_counts[b_idx, day].item())
            cnt = max(cnt, min(max_bag, 2)) if day >= max(0, seq_len - 5) else (min(max_bag, 1 + ((day + b_idx) % max_bag)) if (cnt == 0 and (day + b_idx) % 3 != 0) else cnt)
            if cnt > 0:
                bag_mask[b_idx, day, :cnt] = True
                if cnt >= 2:
                    bag_off_raw[b_idx, day, 0], bag_off_raw[b_idx, day, 1] = 0.0, 1.0
        if max_bag >= 2:
            bag_embs[b_idx, seq_len - 1, 1] = 0.98 * bag_embs[b_idx, seq_len - 1, 0] + 0.02 * bag_embs[b_idx, seq_len - 1, 1]
            bag_age_raw[b_idx, seq_len - 1, 0], bag_age_raw[b_idx, seq_len - 1, 1] = 3.5, 28.0
    mask_f = bag_mask.float()
    slot_cnt = mask_f.sum(dim=-1)
    msg_count = torch.where(slot_cnt > 0.0, slot_cnt + extra_cnt, torch.zeros_like(slot_cnt))
    msg_count[0].zero_()
    return {
        "x_endo": x_endo, "x_exo": x_exo, "y_target": y_target, "revin_mu": revin_mu, "revin_sigma": revin_sigma,
        "bag_embs": bag_embs * mask_f.unsqueeze(-1), "bag_mask": bag_mask, "msg_count": msg_count,
        "bag_age_hours": bag_age_raw * mask_f, "bag_is_offhours": bag_off_raw * mask_f,
    }


def _load_init_archive(path: Path) -> dict[str, np.ndarray] | None:
    resolved = path.resolve()
    if resolved not in _INIT_WEIGHTS_CACHE:
        if not resolved.is_file():
            return None
        with np.load(resolved, allow_pickle=False) as archive:
            _INIT_WEIGHTS_CACHE[resolved] = {k: np.asarray(archive[k]) for k in archive.files}
    return _INIT_WEIGHTS_CACHE[resolved]


def build_clean_golden_forecaster(
    backbone_name: str, fusion_name: str, aggregator_name: str = "none", *,
    seed: int = 42, seq_len: int = 60, horizon: int = 10, d_endo: int = 1, d_exo: int = 12,
    raw_dim: int = 768, dropout: float = 0.0, init_weights_path: Path | None = DEFAULT_GOLDEN_INIT_WEIGHTS_PATH,
) -> Stage1Forecaster:
    combo_key = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    bb, fus, agg = backbone_name.strip().lower(), fusion_name.strip().lower(), aggregator_name.strip().lower()
    use_news = fus != "none"
    torch.manual_seed(int(seed))
    backbone: nn.Module = (
        DLinearBackbone(seq_len=seq_len, d_endo=d_endo, d_exo=d_exo, d_model=32, dropout=dropout, use_instance_norm=True, norm_scope="target_only") if bb == "dlinear"
        else PatchTSTBackbone(seq_len=seq_len, d_endo=d_endo, d_exo=d_exo, patch_len=12, patch_stride=6, d_model=32, n_heads=4, e_layers=1, d_ff=64, dropout=dropout, use_instance_norm=True, norm_scope="target_only", channel_readout="legacy_agg", pool_mode="mean_last") if bb == "patchtst"
        else TimeMixerBackbone(seq_len=seq_len, d_endo=d_endo, d_exo=d_exo, d_model=32, d_ff=64, e_layers=1, dropout=dropout, down_sampling_layers=2, down_sampling_window=2, fmm_pool_mode="mean_last") if bb == "timemixer"
        else TimeXerBackbone(seq_len=seq_len, d_endo=d_endo, d_exo=d_exo, patch_len=12, patch_stride=6, d_model=32, n_heads=4, e_layers=1, d_ff=64, dropout=dropout, use_replication_pad=True, pool_mode="mean_last") if bb == "timexer"
        else iTransformerBackbone(seq_len=seq_len, d_endo=d_endo, d_exo=d_exo, d_model=32, n_heads=4, e_layers=1, d_ff=64, dropout=dropout, use_instance_norm=True, norm_scope="target_only")
    )
    bb_proto = cast(TSBackboneProtocol, backbone)
    d_tok, d_rep = int(bb_proto.d_token), int(bb_proto.d_repr)
    q_head = DirectIQFQuantileHead(d_in=d_rep, horizon=horizon, quantiles=STAGE1_QUANTILES, hidden_dim=64, dropout=dropout)
    s_head = AsymHARScaleHead(horizon=horizon, hidden_dim=32, max_log_scale=1.0, d_enc=d_rep, use_news_scale=use_news)
    if fus == "none":
        fusion: nn.Module = IdentityFusion()
        text_agg: nn.Module | None = None
    else:
        fusion = TimeMMDFusion(seq_len=seq_len, horizon=horizon, d_text=17, hidden_dim=32, dropout=dropout, quantiles=STAGE1_QUANTILES, use_news_scale=True) if fus == "timemmd" else MSGCAFusion(d_token=d_tok, seq_len=seq_len, horizon=horizon, d_text=17, n_heads=4, dropout=dropout, quantiles=STAGE1_QUANTILES, use_news_scale=True)
        text_agg = NaiveMeanTextEncoder(raw_dim=raw_dim, d_bot=32, d_out=16, dropout=dropout) if agg == "naive_mean" else (GatedAttentionMILTextEncoder(raw_dim=raw_dim, d_bot=32, d_mil=32, d_out=16, dropout=dropout) if agg == "gated_mil" else SetTransformerTextEncoder(raw_dim=raw_dim, d_bot=32, d_out=16, n_heads=4, n_seeds=2, dropout=dropout, dedup_intra_bag_cos_threshold=0.90))
    fc = Stage1Forecaster(backbone=backbone, quantile_head=q_head, scale_head=s_head, fusion=fusion, text_aggregator=text_agg)
    if init_weights_path is not None and int(seed) == 42:
        arc, sd, pfx = _load_init_archive(Path(init_weights_path)), fc.state_dict(), f"{combo_key}__"
        if arc is not None and all((pfx + k) in arc and arc[pfx + k].shape == tuple(v.shape) for k, v in sd.items()):
            fc.load_state_dict({k: torch.from_numpy(arc[pfx + k]).to(device=v.device, dtype=v.dtype) for k, v in sd.items()}, strict=True)
    return fc


def run_stage1_5step_trajectory(
    backbone_name: str, fusion_name: str, aggregator_name: str = "none", *,
    seed: int = 42, n_steps: int = 5, lr: float = 1e-3, weight_decay: float = 1e-4,
    batch: Mapping[str, torch.Tensor] | None = None, init_weights_path: Path | None = DEFAULT_GOLDEN_INIT_WEIGHTS_PATH,
) -> dict[str, Any]:
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    combo_key = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    b = build_synthetic_golden_batch(seed=seed) if batch is None else dict(batch)
    x_endo, x_exo, y_target, mu, sig = b["x_endo"], b["x_exo"], b["y_target"], b["revin_mu"], b["revin_sigma"]
    use_txt = fusion_name.strip().lower() != "none"
    fc = build_clean_golden_forecaster(
        backbone_name, fusion_name, aggregator_name, seed=seed, seq_len=x_endo.size(1), horizon=y_target.size(-1),
        d_endo=x_endo.size(-1), d_exo=x_exo.size(-1), raw_dim=b["bag_embs"].size(-1), dropout=0.0, init_weights_path=init_weights_path,
    )
    fc.train()
    opt = torch.optim.AdamW([p for p in fc.parameters() if p.requires_grad], lr=float(lr), weight_decay=float(weight_decay))
    reg_stats = compute_causal_revin_regime_stats(x_endo, revin_sigma=sig)
    mods: dict[str, nn.Module | None] = {"backbone": fc.backbone, "head": fc.quantile_head, "scale": fc.scale_head, "fusion": fc.fusion, "aggregator": fc.text_aggregator}
    q_list, sig_list, losses, gnorms, step0_grp = [], [], [], [], {}
    for step_idx in range(n_steps):
        opt.zero_grad(set_to_none=True)
        out = fc(
            x_endo, x_exo, bag_embs=b["bag_embs"] if use_txt else None, bag_mask=b["bag_mask"] if use_txt else None,
            msg_count=b["msg_count"] if use_txt else None, bag_age_hours=b["bag_age_hours"] if use_txt else None,
            bag_is_offhours=b["bag_is_offhours"] if use_txt else None, revin_mu=mu, revin_sigma=sig, regime_stats=reg_stats,
        )
        loss = pinball_loss(out.q_hat, y_target, quantiles=STAGE1_QUANTILES)
        loss.backward()
        grp_sq = {g: sum(float(torch.linalg.vector_norm(p.grad.detach().float()).item()) ** 2 for p in (m.parameters() if m is not None else ()) if p.requires_grad and p.grad is not None) for g, m in mods.items()}
        if step_idx == 0:
            step0_grp = {g: math.sqrt(v) for g, v in grp_sq.items()}
        opt.step()
        q_list.append(out.q_hat.detach().cpu().float().numpy())
        sig_list.append(out.sigma_h.detach().cpu().float().numpy())
        losses.append(float(loss.detach().cpu().item()))
        gnorms.append(math.sqrt(sum(grp_sq.values())))
    return {
        "combo_key": combo_key, "q_hat_steps": np.stack(q_list, axis=0).astype(np.float32),
        "sigma_h_steps": np.stack(sig_list, axis=0).astype(np.float32), "loss_steps": np.asarray(losses, dtype=np.float32),
        "grad_norms": np.asarray(gnorms, dtype=np.float32), "step0_grad_norm": np.asarray([gnorms[0]], dtype=np.float32),
        "step0_group_grad_norms": np.asarray([step0_grp[g] for g in GOLDEN_GRAD_GROUPS], dtype=np.float32),
        "step0_group_grad_norms_dict": step0_grp,
    }


def generate_or_load_golden_snapshot(snapshot_path: Path | None = None, *, force_rebuild: bool = False) -> dict[str, dict[str, np.ndarray]]:
    target = DEFAULT_GOLDEN_PATH if snapshot_path is None else Path(snapshot_path)
    if not force_rebuild and target.is_file():
        expected = [resolve_golden_key(bb, fus, agg) for bb, fus, agg in iter_canonical_golden_combos()]
        with np.load(target, allow_pickle=False) as arc:
            if all(f"{ck}__{fld}" in set(arc.files) for ck in expected for fld in _SNAPSHOT_FIELDS):
                return {ck: {fld: np.asarray(arc[f"{ck}__{fld}"], dtype=np.float32) for fld in _SNAPSHOT_FIELDS} for ck in expected}
    batch, snap, flat = build_synthetic_golden_batch(seed=42), {}, {}
    for bb, fus, agg in iter_canonical_golden_combos():
        traj = run_stage1_5step_trajectory(bb, fus, agg, seed=42, batch=batch)
        ck = str(traj["combo_key"])
        snap[ck] = {fld: np.asarray(traj[fld], dtype=np.float32) for fld in _SNAPSHOT_FIELDS}
        flat.update({f"{ck}__{fld}": arr for fld, arr in snap[ck].items()})
    if snapshot_path is not None or force_rebuild:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.stem}.tmp.npz")
        cast(Any, np.savez_compressed)(tmp, **flat)
        tmp.replace(target)
    return snap


__all__ = [
    "DEFAULT_GOLDEN_INIT_WEIGHTS_PATH", "DEFAULT_GOLDEN_PATH", "GOLDEN_GRAD_GROUPS", "RETAINED_AGGREGATORS",
    "RETAINED_BACKBONES", "RETAINED_FUSIONS", "build_clean_golden_forecaster", "build_synthetic_golden_batch",
    "generate_or_load_golden_snapshot", "iter_canonical_golden_combos", "lookup_golden_combo", "pinball_loss",
    "resolve_golden_key", "run_stage1_5step_trajectory",
]
