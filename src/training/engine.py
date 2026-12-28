"""Stage 1 training engine: single-epoch optimization, walk-forward fit loop, and synthetic dry-run."""

from __future__ import annotations

import contextlib
import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import (
    RobustExoScaler,
    compute_har_range_vol_panel,
    compute_stationary_har_features_panel,
)
from src.data.stage1_cache import (
    load_clean_universe_manifest,
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.features.orthogonal_basis import EXO_MACRO_COLUMNS, EXO_TECH_COLUMNS
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedCRPSWinklerLoss,
    ScaleNormalizedTrapezoidalCRPSLoss,
)
from src.stage1 import Stage1Forecaster, apply_excess_loss_ogm_ge
from src.training.builder import (
    build_optimizer_and_scheduler,
    build_stage1_forecaster,
    build_stage1_loss,
    cfg_section_to_dict,
    resolve_cfg_quantiles,
)
from src.training.evaluator import (
    evaluate_and_export_fold,
    evaluate_forecaster_split,
    forward_stage1_batch,
    resolve_amp_bf16,
    resolve_loader_text_store,
    resolve_run_target,
)
from src.utils.device import resolve_device
from src.utils.run_summary import (
    classify_exception_status,
    sanitize_flat_metrics,
    write_run_summary,
)
from src.utils.seed import set_seed

log = logging.getLogger(__name__)
MAX_GPU_TEXT_STORE_BYTES: int = 4_000_000_000


def maybe_stage_text_store_on_device(
    store: IndexedTextBagStore | None, device: torch.device, *, max_bytes: int = MAX_GPU_TEXT_STORE_BYTES
) -> IndexedTextBagStore | None:
    if store is not None and device.type == "cuda" and int(store.nbytes) <= int(max_bytes):
        to_fn = getattr(store, "to", None)
        return cast(IndexedTextBagStore, to_fn(device)) if callable(to_fn) else store
    return store


def _group_grad_norm(params: Sequence[nn.Parameter]) -> float:
    return math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None))


def _is_nan_exc(exc: BaseException) -> bool:
    if isinstance(exc, FloatingPointError):
        return True
    msg = str(exc).lower()
    return ("non-finite" in msg or "nonfinite" in msg) or bool(set(re.findall(r"[a-z0-9_]+", msg)) & {"nan", "inf"})


def train_one_epoch(
    forecaster: Stage1Forecaster, loader: DataLoader[Any], optimizer: torch.optim.Optimizer,
    criterion: nn.Module, device: torch.device, *, quantiles: Sequence[float] = STAGE1_QUANTILES,
    grad_clip: float = 1.0, lambda_text_aux: float = 0.0, ogm_alpha: float = 0.0,
    ogm_k_min: float = 0.5, ogm_ge_std: float = 0.0, text_bag_store: IndexedTextBagStore | None = None,
    amp_bf16: bool = True,
) -> dict[str, float]:
    """Execute one Stage 1 training epoch with optional text-aux CRPS and Excess-Loss OGM-GE."""
    forecaster.train()
    use_bf16 = resolve_amp_bf16(device, amp_bf16)
    store = text_bag_store if text_bag_store is not None else resolve_loader_text_store(loader)
    pgroups = forecaster.parameter_groups()
    trainable = [p for plist in pgroups.values() for p in plist]
    aux_fn = (
        ScaleNormalizedTrapezoidalCRPSLoss(quantiles=quantiles, delta=1e-3, lambda_cross=0.0, tail_weight=0.0).to(device)
        if float(lambda_text_aux) > 0.0 else None
    )
    sum_loss = sum_aux = sum_k_ts = sum_k_txt = sum_rho = 0.0
    n_ogm = n_batches = 0
    step0_norms: dict[str, float] = {}

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext():
            out, y_target, valid_mask, scale_sigma, _ = forward_stage1_batch(forecaster, batch, device, text_bag_store=store)
        y_f32, sig_f32 = y_target.float(), scale_sigma.float()
        if "target_valid_mask" in batch:
            tvm = batch["target_valid_mask"].to(device=device, dtype=torch.bool)
            if tvm.shape == y_f32.shape:
                target_valid_mask = tvm & valid_mask.unsqueeze(-1)
            else:
                target_valid_mask = valid_mask.unsqueeze(-1).expand_as(y_f32) & torch.isfinite(y_f32)
        else:
            target_valid_mask = valid_mask.unsqueeze(-1).expand_as(y_f32) & torch.isfinite(y_f32)
        loss_mask = target_valid_mask if isinstance(criterion, ScaleNormalizedCRPSWinklerLoss) else valid_mask
        loss, _ = criterion(out.q_hat.float(), y_f32, valid_mask=loss_mask, scale_sigma=sig_f32)
        total_loss, step_aux = loss, 0.0

        bp = out.diagnostics.get("branch_preds")
        if aux_fn is not None and isinstance(bp, Mapping):
            news_valid = cast(torch.Tensor, bp["win_has_news"]).to(device=device, dtype=torch.bool) & valid_mask
            news_h_mask = news_valid.unsqueeze(-1) & target_valid_mask
            if bool(news_h_mask.any()):
                q_aux = cast(torch.Tensor, bp["q_hat_txt_live"]).float()[news_h_mask].unsqueeze(1)
                y_aux = y_f32[news_h_mask].unsqueeze(1)
                sig_aux = sig_f32[news_h_mask].unsqueeze(1)
                loss_aux, _ = aux_fn(q_aux, y_aux, valid_mask=None, scale_sigma=sig_aux)
                step_aux = float(loss_aux.detach().item())
                total_loss = total_loss + float(lambda_text_aux) * loss_aux

        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite training loss encountered: {total_loss.item()}")
        total_loss.backward()

        if float(ogm_alpha) > 0.0:
            ogm = apply_excess_loss_ogm_ge(
                out, y_f32, pgroups, ogm_alpha=float(ogm_alpha), k_min=float(ogm_k_min),
                ge_std=float(ogm_ge_std), valid_mask=valid_mask,
                target_valid_mask=target_valid_mask, quantiles=quantiles,
                scale_sigma=sig_f32,
            )
            if ogm.get("active", 0.0) > 0.0:
                sum_k_ts, sum_k_txt, sum_rho = sum_k_ts + float(ogm["k_ts"]), sum_k_txt + float(ogm["k_text"]), sum_rho + float(ogm["rho_ts_excess"])
                n_ogm += 1

        if n_batches == 0:
            step0_norms = {
                "grad_norm_backbone_step0": _group_grad_norm(pgroups["backbone"]),
                "grad_norm_head_step0": _group_grad_norm([*pgroups["head"], *pgroups["scale"]]),
                "grad_norm_text_step0": _group_grad_norm(pgroups["text_fusion"]),
            }
        if float(grad_clip) > 0.0 and trainable:
            torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
        optimizer.step()
        sum_loss, sum_aux, n_batches = sum_loss + float(loss.detach().item()), sum_aux + step_aux, n_batches + 1

    if n_batches == 0:
        raise ValueError("Training DataLoader yielded zero batches")
    stats: dict[str, float] = {"loss": sum_loss / n_batches, "loss_text_aux_mean": sum_aux / n_batches, **step0_norms}
    if float(ogm_alpha) > 0.0:
        stats["ogm_k_ts_mean"] = sum_k_ts / n_ogm if n_ogm > 0 else 1.0
        stats["ogm_k_text_mean"] = sum_k_txt / n_ogm if n_ogm > 0 else 1.0
        stats["ogm_rho_excess_mean"] = sum_rho / n_ogm if n_ogm > 0 else 1.0
    return stats


def _knob(tc: Mapping[str, Any], fc: Mapping[str, Any], key: str, default: float) -> float:
    val = tc.get(key)
    return float(val if val is not None else fc.get(key, default))


def fit_stage1_forecaster(
    cfg: DictConfig | Mapping[str, Any], forecaster: Stage1Forecaster,
    train_loader: DataLoader[Any], val1_loader: DataLoader[Any], val2_loader: DataLoader[Any], test_loader: DataLoader[Any],
    *, device: torch.device | None = None, text_bag_store: IndexedTextBagStore | None = None,
    output_dir: Path | str | None = None, run_id: str | None = None, runs_dir: Path | str | None = None,
) -> dict[str, float]:
    """Train ``forecaster`` with Val-1 early stopping, calibrate on Val-2, and export Test fold."""
    out_dir, resolved_run_id, resolved_runs_dir = resolve_run_target(cfg, output_dir=output_dir, run_id=run_id, runs_dir=runs_dir)
    tc, fc, pc = cfg_section_to_dict(cfg.get("train")), cfg_section_to_dict(cfg.get("fusion")), cfg_section_to_dict(cfg.get("paths"))
    last_metrics: dict[str, float] = {}
    try:
        set_seed(int(tc.get("seed", 42)))
        dev = device if device is not None else resolve_device(str(tc.get("device", "auto")))
        staged_store, amp_bf16 = maybe_stage_text_store_on_device(text_bag_store, dev), bool(tc.get("amp_bf16", True))
        forecaster, criterion = forecaster.to(dev), build_stage1_loss(cfg).to(dev)
        optimizer, scheduler = build_optimizer_and_scheduler(forecaster, cfg)
        quantiles = resolve_cfg_quantiles(cfg)

        alpha = float(cfg_section_to_dict(tc.get("calibration")).get("alpha", 0.10))
        val_metric = str(tc.get("val_metric", "crps_norm")).strip().lower()
        epochs, patience = max(1, int(tc.get("epochs", 20))), max(1, int(tc.get("patience", 5)))
        eval_every, grad_clip = max(1, int(tc.get("eval_every", 1))), float(tc.get("grad_clip", 1.0))
        l_aux, o_alpha = _knob(tc, fc, "lambda_text_aux", 0.0), _knob(tc, fc, "ogm_alpha", 0.0)
        o_kmin, o_gestd = _knob(tc, fc, "ogm_k_min", 0.5), _knob(tc, fc, "ogm_ge_std", 0.0)

        ckpt_dir = Path(str(pc.get("checkpoint_dir", out_dir / "checkpoints")))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best.pt"

        val1_ep0 = evaluate_forecaster_split(forecaster, val1_loader, criterion, dev, quantiles=quantiles, alpha=alpha, text_bag_store=staged_store, amp_bf16=amp_bf16)
        if val_metric not in val1_ep0:
            raise KeyError(f"val_metric={val_metric!r} missing from {sorted(val1_ep0)}")
        best_val, best_epoch, epochs_trained, patience_left = float("inf"), 0, 0, patience
        extra: dict[str, float] = {"epoch_0_val1_crps": float(val1_ep0["crps"]), "epoch_0_val1_crps_norm": float(val1_ep0["crps_norm"])}

        for epoch in range(1, epochs + 1):
            tr_stats = train_one_epoch(
                forecaster, train_loader, optimizer, criterion, dev, quantiles=quantiles, grad_clip=grad_clip,
                lambda_text_aux=l_aux, ogm_alpha=o_alpha, ogm_k_min=o_kmin, ogm_ge_std=o_gestd, text_bag_store=staged_store, amp_bf16=amp_bf16,
            )
            epochs_trained = epoch
            if scheduler is not None:
                scheduler.step()
            if epoch == 1:
                for gk in ("grad_norm_backbone_step0", "grad_norm_head_step0", "grad_norm_text_step0"):
                    extra[gk] = float(tr_stats.get(gk, 0.0))
            for tk in ("loss_text_aux_mean", "ogm_k_ts_mean", "ogm_rho_excess_mean"):
                if tk in tr_stats:
                    extra[tk] = float(tr_stats[tk])
            if epoch % eval_every != 0:
                continue

            val1_m = evaluate_forecaster_split(forecaster, val1_loader, criterion, dev, quantiles=quantiles, alpha=alpha, text_bag_store=staged_store, amp_bf16=amp_bf16)
            cur = float(val1_m[val_metric])
            last_metrics = {f"val1_{k}": float(v) for k, v in val1_m.items()}
            log.info("Epoch %d/%d — train_loss=%.5f val1_%s=%.5f", epoch, epochs, tr_stats["loss"], val_metric, cur)
            if cur < best_val:
                best_val, best_epoch, patience_left = cur, epoch, patience
                torch.save({"forecaster": forecaster.state_dict()}, best_path)
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_path.is_file():
            forecaster.load_state_dict(torch.load(best_path, map_location=dev, weights_only=True)["forecaster"])
        val1_final = evaluate_forecaster_split(forecaster, val1_loader, criterion, dev, quantiles=quantiles, alpha=alpha, text_bag_store=staged_store, amp_bf16=amp_bf16)
        extra["best_epoch"], extra["epochs_trained"] = float(best_epoch), float(epochs_trained)
        return evaluate_and_export_fold(
            forecaster, val2_loader, test_loader, criterion, cfg, dev,
            val1_metrics=val1_final, extra_metrics=extra, text_bag_store=staged_store,
            output_dir=out_dir, run_id=resolved_run_id, runs_dir=resolved_runs_dir,
        )
    except BaseException as exc:
        _, has_non_finite = sanitize_flat_metrics(last_metrics)
        write_run_summary(resolved_run_id, last_metrics, status=classify_exception_status(exc), nan_detected=bool(has_non_finite or _is_nan_exc(exc)), runs_dir=resolved_runs_dir)
        raise


def _cap_idx(indices: np.ndarray, limit: Any) -> np.ndarray:
    if limit is None:
        return indices
    if int(limit) < 1:
        raise ValueError(f"max_*_windows must be >= 1 when set, got {limit}")
    return indices[: int(limit)]


def _make_loader(ds: Dataset[Any], bs: int, shuffle: bool, nw: int, pin: bool) -> DataLoader[Any]:
    w = max(0, int(nw))
    kw: dict[str, Any] = {"dataset": ds, "batch_size": int(bs), "shuffle": shuffle, "num_workers": w, "pin_memory": pin}
    if w > 0:
        kw.update({"persistent_workers": True, "prefetch_factor": 2})
    return DataLoader(**kw)


def fit_reference_exo_scaler(
    panel_cache: Mapping[str, Any],
    *,
    fold_id: int,
    lookback: int = 60,
    horizon: int = 10,
    embargo_bars: int = 14,
    exo_clip: float | None = 10.0,
) -> tuple[RobustExoScaler, np.ndarray]:
    """Fit RobustExoScaler and train-split volatility strictly on a reference panel's Fold-Train slice."""
    calendar = pd.DatetimeIndex(pd.to_datetime(panel_cache["calendar"])).normalize()
    exo_raw = np.asarray(panel_cache["exo_panel"], dtype=np.float32)
    endo_p = np.asarray(panel_cache["endo_panel"], dtype=np.float32)
    trad_p = np.asarray(panel_cache["is_tradable_panel"], dtype=bool)
    fw = stage1_walk_forward_splits(
        calendar, horizon=int(horizon), embargo=int(embargo_bars), lookback=int(lookback), folds=(DEFAULT_FOLDS[int(fold_id) - 1],)
    )[0]
    tr_last = int(fw.train_end_idx.max())
    tr_mask = np.zeros(len(calendar), dtype=bool)
    tr_mask[:tr_last] = True
    scaler = RobustExoScaler(clip_value=None if exo_clip is None else float(exo_clip)).fit(
        exo_raw, list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS), tr_mask, is_tradable=trad_p
    )
    n_tickers = int(endo_p.shape[1])
    sig_tr = np.ones(n_tickers, dtype=np.float64)
    for k in range(n_tickers):
        vr = endo_p[:tr_last, k, 0][trad_p[:tr_last, k]]
        vr = vr[np.isfinite(vr)]
        sig_tr[k] = max(float(np.std(vr, ddof=0)) if vr.size > 1 else 0.015, 1e-6)
    return scaler, sig_tr


def build_stage1_dataloaders(
    cfg: DictConfig | Mapping[str, Any],
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any], DataLoader[Any], IndexedTextBagStore | None, dict[str, Any]]:
    """Load fold-isolated FNSPID panel/text caches and build 4-split DataLoaders + metadata."""
    dc, tc, fc = cfg_section_to_dict(cfg.get("data")), cfg_section_to_dict(cfg.get("train")), cfg_section_to_dict(cfg.get("fusion"))
    quantiles = resolve_cfg_quantiles(cfg)
    root, fold_id = Path(str(dc.get("root", "Data/FNSPID"))), int(dc.get("fold", 3))
    if fold_id < 1 or fold_id > len(DEFAULT_FOLDS):
        raise ValueError(f"Unsupported Stage 1 fold {fold_id}; expected 1..{len(DEFAULT_FOLDS)}")
    lookback, horizon, embargo = int(dc.get("lookback_T", 60)), int(dc.get("horizon", 10)), int(dc.get("embargo_bars", 14))
    ticker_set = str(tc.get("ticker_set") or dc.get("ticker_set", "paper_clean_300"))

    panel_path = stage1_panel_cache_path(root, ticker_set, fold_id)
    if not panel_path.is_file():
        raise FileNotFoundError(f"Stage 1 panel cache not found at {panel_path}")
    panel = load_stage1_panel_cache(panel_path)
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    tickers = [str(t) for t in panel["tickers"].tolist()]
    manifest_raw = dc.get("universe_manifest") or dc.get("clean_universe_manifest")
    if manifest_raw and Path(str(manifest_raw)).is_file():
        m_tickers = [str(t) for t in load_clean_universe_manifest(Path(str(manifest_raw))).get("tickers", [])]
        if m_tickers == tickers:
            tickers = m_tickers

    endo_p, exo_raw = np.asarray(panel["endo_panel"], dtype=np.float32), np.asarray(panel["exo_panel"], dtype=np.float32)
    close_p, trad_p = np.asarray(panel["close_panel"], dtype=np.float64), np.asarray(panel["is_tradable_panel"], dtype=bool)

    txt_cfg = cfg_section_to_dict(dc.get("text"))
    cache_meta: dict[str, Any] = {}
    text_store: IndexedTextBagStore | None = None
    bag_embs_p = bag_mask_p = msg_cnt_p = None
    if str(fc.get("name", "none")).strip().lower() != "none" and bool(txt_cfg.get("enabled", True)):
        l_mode = cast(Literal["layer11", "scalar_mix"], str(txt_cfg.get("layer_mode", "layer11")))
        txt_path = stage1_text_bag_cache_path(root, ticker_set, fold_id, layer_mode=l_mode)
        if not txt_path.is_file():
            raise FileNotFoundError(f"Fold-isolated Stage 1 text-bag cache not found at {txt_path}")
        txt_cache = load_stage1_text_bag_cache(txt_path)
        raw_embs = np.asarray(txt_cache["bag_embs"], dtype=np.float32)
        cache_meta["raw_dim"] = int(txt_cache.get("raw_dim", raw_embs.shape[-1]))
        cache_meta["embedding_provider"] = str(txt_cache.get("embedding_provider", "finbert"))
        if bool(txt_cfg.get("indexed", True)):
            st_dtype = cast(Literal["float16", "float32"], str(txt_cfg.get("storage_dtype", "float16")))
            text_store = IndexedTextBagStore.from_dense_arrays(
                raw_embs, np.asarray(txt_cache["bag_mask"], dtype=bool), np.asarray(txt_cache["msg_count"], dtype=np.int64),
                bag_age_hours=txt_cache.get("bag_age_hours"), bag_is_offhours=txt_cache.get("bag_is_offhours"), storage_dtype=st_dtype,
            )
        else:
            bag_embs_p, bag_mask_p, msg_cnt_p = raw_embs, np.asarray(txt_cache["bag_mask"], dtype=bool), np.asarray(txt_cache["msg_count"], dtype=np.int64)

    fw = stage1_walk_forward_splits(calendar, horizon=horizon, embargo=embargo, lookback=lookback, folds=(DEFAULT_FOLDS[fold_id - 1],))[0]
    splits = (_cap_idx(fw.train_end_idx, tc.get("max_train_windows")), _cap_idx(fw.val1_end_idx, tc.get("max_val_windows")), _cap_idx(fw.val2_end_idx, tc.get("max_val_windows")), _cap_idx(fw.test_end_idx, tc.get("max_test_windows")))
    tr_last = int(splits[0].max())
    tr_mask = np.zeros(len(calendar), dtype=bool)
    tr_mask[:tr_last] = True
    clip_raw = dc.get("exo_clip", 10.0)
    exo_clip_val = None if clip_raw is None else float(clip_raw)
    scaler, sig_tr = fit_reference_exo_scaler(
        {"calendar": calendar, "endo_panel": endo_p, "exo_panel": exo_raw, "is_tradable_panel": trad_p},
        fold_id=fold_id, lookback=lookback, horizon=horizon, embargo_bars=embargo, exo_clip=exo_clip_val,
    )
    exo_scaled = scaler.transform(exo_raw)
    shift_news_days = int(dc.get("shift_news_days", 0))

    har_mode = cast(Literal["raw_scaled", "stationary_log_ratio"], str(dc.get("har_mode", "stationary_log_ratio")))
    har_p = compute_stationary_har_features_panel(endo_p, trad_p) if har_mode == "stationary_log_ratio" else compute_har_range_vol_panel(endo_p, trad_p, sig_tr)
    datasets = [
        SynchronizedPanelDataset(
            calendar=calendar, tickers=tickers, endo_panel=endo_p, exo_panel=exo_scaled, close_panel=close_p, is_tradable_panel=trad_p,
            sample_indices=s_idx, lookback=lookback, horizon=horizon, quantiles=quantiles,
            revin_vol_mode=cast(Any, str(dc.get("revin_vol_mode", "ewma_full"))), revin_ewma_span=int(dc.get("revin_ewma_span", 20)),
            zero_drift_denorm=bool(dc.get("zero_drift_denorm", True)), sigma_train_per_ticker=sig_tr, har_features_panel=har_p, har_mode=har_mode,
            bag_embs_panel=bag_embs_p, bag_mask_panel=bag_mask_p, msg_count_panel=msg_cnt_p,
            text_bag_mode="indexed" if text_store is not None else "dense", text_bag_store=text_store,
            shift_news_days=shift_news_days,
        )
        for s_idx in splits
    ]
    if text_store is not None and shift_news_days > 0:
        text_store = datasets[0].text_bag_store
    pin = resolve_device(str(tc.get("device", "auto"))).type == "cuda"
    bs, nw = int(tc.get("batch_size", 16)), int(tc.get("num_workers", 4))
    return (_make_loader(datasets[0], bs, True, nw, pin), _make_loader(datasets[1], bs, False, nw, pin), _make_loader(datasets[2], bs, False, nw, pin), _make_loader(datasets[3], bs, False, nw, pin), text_store, cache_meta)


def _make_synthetic_items(
    n_dates: int, n_assets: int, seq_len: int, horizon: int, d_endo: int, d_exo: int, raw_dim: int, seed: int
) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(int(seed))
    h_sqrt = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().unsqueeze(0)
    items: list[dict[str, torch.Tensor]] = []
    for _ in range(n_dates):
        revin_sigma = 0.012 + 0.010 * torch.rand((n_assets,), generator=gen)
        gjr_cum = revin_sigma.unsqueeze(1) * h_sqrt
        bag_mask = torch.zeros((n_assets, seq_len, 3), dtype=torch.bool)
        if n_assets >= 2:
            bag_mask[1:, -3:, :2] = True
        mf = bag_mask.float()
        items.append({
            "x_endo": torch.randn((n_assets, seq_len, d_endo), generator=gen), "x_exo": torch.randn((n_assets, seq_len, d_exo), generator=gen),
            "y": gjr_cum * (0.6 * torch.randn((n_assets, horizon), generator=gen)), "revin_mu": torch.zeros((n_assets,), dtype=torch.float32),
            "revin_sigma": revin_sigma, "gjr_cum_sigma": gjr_cum, "is_tradable": torch.ones((n_assets,), dtype=torch.bool),
            "bag_embs": torch.randn((n_assets, seq_len, 3, raw_dim), generator=gen) * mf.unsqueeze(-1),
            "bag_mask": bag_mask, "msg_count": mf.sum(dim=-1),
            "bag_age_hours": (2.0 + 30.0 * torch.rand((n_assets, seq_len, 3), generator=gen)) * mf,
            "bag_is_offhours": (torch.rand((n_assets, seq_len, 3), generator=gen) > 0.5).float() * mf,
        })
    return items


def run_synthetic_dry_run(cfg: DictConfig | Mapping[str, Any]) -> dict[str, float]:
    """Run deterministic 1-batch synthetic forward+backward+eval smoke pass without disk data."""
    dc, tc = cfg_section_to_dict(cfg.get("data")), cfg_section_to_dict(cfg.get("train"))
    ec, fc = cfg_section_to_dict(cfg.get("embedding")), cfg_section_to_dict(cfg.get("fusion"))
    seed = int(tc.get("seed", 42))
    set_seed(seed)
    dev = resolve_device(str(tc.get("device", "cpu")))
    seq_len, horizon = int(dc.get("lookback_T", 60)), int(dc.get("horizon", 10))
    d_endo, d_exo, raw_dim = int(dc.get("d_endo", 3)), int(dc.get("d_exo", 19)), int(ec.get("raw_dim", 768))
    quantiles = resolve_cfg_quantiles(cfg)

    forecaster, criterion = build_stage1_forecaster(cfg).to(dev), build_stage1_loss(cfg).to(dev)
    optimizer, _ = build_optimizer_and_scheduler(forecaster, cfg)
    tr_items = cast(Dataset[Any], _make_synthetic_items(2, 3, seq_len, horizon, d_endo, d_exo, raw_dim, seed))
    ev_items = cast(Dataset[Any], _make_synthetic_items(4, 3, seq_len, horizon, d_endo, d_exo, raw_dim, seed + 101))
    tr_l, ev_l = DataLoader(tr_items, batch_size=2, num_workers=0), DataLoader(ev_items, batch_size=4, num_workers=0)

    amp_bf16 = bool(tc.get("amp_bf16", True))
    tr_stats = train_one_epoch(
        forecaster, tr_l, optimizer, criterion, dev, quantiles=quantiles,
        grad_clip=float(tc.get("grad_clip", 1.0)), lambda_text_aux=float(fc.get("lambda_text_aux", 0.0)),
        ogm_alpha=float(fc.get("ogm_alpha", 0.0)), ogm_k_min=float(fc.get("ogm_k_min", 0.5)),
        ogm_ge_std=float(fc.get("ogm_ge_std", 0.0)), amp_bf16=amp_bf16,
    )
    assert math.isfinite(tr_stats["loss"])
    assert tr_stats.get("grad_norm_backbone_step0", 0.0) + tr_stats.get("grad_norm_head_step0", 0.0) > 0.0
    val1_m = evaluate_forecaster_split(forecaster, ev_l, criterion, dev, quantiles=quantiles, amp_bf16=amp_bf16)
    return evaluate_and_export_fold(forecaster, ev_l, ev_l, criterion, cfg, dev, val1_metrics=val1_m, extra_metrics={"dry_run": 1.0, "epochs_trained": 1.0, **tr_stats})
