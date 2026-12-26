"""Zero-shot Stage 1 OOD & split inference CLI with frozen Fold-Train RobustExoScaler.

Runs frozen Channel-Independent (CI) Stage 1 checkpoints on any target panel cache (e.g.,
bankrupt/distressed, M&A buyout, rank 301-400 mid-cap, or PIT-300 OOD caches) without
ever refitting RobustExoScaler on target tickers. Supports:
- --export-val1 (Val-1 predictions for Val-1 LoRA fitting)
- --export-embargo (23-bar Val-2 -> Test gap for causal state warmup)
- --shift-news-days {0, 1} (D-1 FNSPID 00:00:00 UTC sensitivity bound)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import (
    RobustExoScaler,
    compute_har_range_vol_panel,
    compute_stationary_har_features_panel,
)
from src.data.stage1_cache import load_stage1_panel_cache, load_stage1_text_bag_cache
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.stage1 import Stage1Forecaster
from src.training.builder import (
    build_stage1_forecaster,
    cfg_section_to_dict,
    resolve_cfg_quantiles,
)
from src.training.engine import fit_reference_exo_scaler
from src.training.evaluator import (
    _extract_h_repr_cpu,
    _extract_origin_news_cpu,
    _extract_target_valid_mask_cpu,
    _masked_cs_mean,
    forward_stage1_batch,
    resolve_amp_bf16,
    resolve_loader_text_store,
)
from src.utils.device import resolve_device

log = logging.getLogger(__name__)


def _adapt_legacy_state_dict(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Map legacy Sprint 4.16 ``{'model', 'text_encoder'}`` checkpoints to ``Stage1Forecaster`` keys."""
    if "forecaster" in payload and isinstance(payload["forecaster"], Mapping):
        return cast(Mapping[str, Any], payload["forecaster"])
    if "model" not in payload or not isinstance(payload["model"], Mapping):
        return payload
    raw_model = cast(Mapping[str, Any], payload["model"])
    raw_txt = payload.get("text_encoder")
    has_txt = isinstance(raw_txt, Mapping)
    mapped: dict[str, Any] = {}
    if has_txt:
        for k, v in cast(Mapping[str, Any], raw_txt).items():
            mapped[f"text_aggregator.{k}"] = v
    for k, v in raw_model.items():
        ks = str(k)
        if ks.startswith("backbone.direct_head."):
            mapped["quantile_head." + ks[len("backbone.direct_head.") :]] = v
        elif ks.startswith("backbone.horizon_scale_head."):
            mapped["scale_head." + ks[len("backbone.horizon_scale_head.") :]] = v
        elif ks.startswith("direct_head."):
            mapped["quantile_head." + ks[len("direct_head.") :]] = v
        elif ks.startswith("horizon_scale_head."):
            mapped["scale_head." + ks[len("horizon_scale_head.") :]] = v
        elif ks.startswith("backbone."):
            mapped[ks] = v
        elif has_txt:
            mapped[f"fusion.{ks}"] = v
        else:
            mapped[f"backbone.{ks}"] = v
    return mapped


def _normalize_legacy_cfg(cfg: DictConfig) -> DictConfig:
    """Adapt legacy Sprint 4.16 ``model.*`` resolved configs to modular ``Stage1Forecaster`` sections."""
    if cfg.get("backbone") is not None:
        return cfg
    mc = cfg_section_to_dict(cfg.get("model"))
    if not mc:
        return cfg
    dc = cfg_section_to_dict(cfg.get("data"))
    tc = cfg_section_to_dict(dc.get("text"))
    mname = str(mc.get("name", mc.get("variant", "patchtst"))).strip().lower()
    if "timemixer" in mname:
        bb_name = "timemixer"
    elif "timexer" in mname:
        bb_name = "timexer"
    elif "itransformer" in mname:
        bb_name = "itransformer"
    elif "dlinear" in mname:
        bb_name = "dlinear"
    else:
        bb_name = "patchtst"
    raw_fusion = str(mc.get("fusion_mode", "none")).strip().lower()
    fusion_name = "none" if raw_fusion in ("", "none", "direct") else raw_fusion
    dc_out = dict(dc)
    dc_out.setdefault("d_endo", int(mc.get("d_endo", 3)))
    dc_out.setdefault("d_exo", int(mc.get("d_exo", 19)))
    channel_readout = str(mc.get("channel_readout", "target_only")).strip().lower()
    raw_norm_scope = str(mc.get("norm_scope", "target_only")).strip().lower()
    if raw_norm_scope == "all" and (channel_readout == "target_only" or bb_name == "patchtst"):
        raw_norm_scope = "target_only"
    bb_cfg: dict[str, Any] = {
        "name": bb_name,
        "d_model": int(mc.get("d_model", 64)),
        "n_heads": int(mc.get("n_heads", 4)),
        "e_layers": int(mc.get("e_layers", 2)),
        "d_ff": int(mc.get("d_ff", 256)),
        "dropout": float(mc.get("dropout", 0.1)),
        "patch_len": int(mc.get("patch_len", dc.get("patch_len", 12))),
        "patch_stride": int(mc.get("patch_stride", dc.get("patch_stride", 12))),
        "use_instance_norm": bool(mc.get("use_instance_norm", bb_name != "timemixer")),
        "norm_scope": raw_norm_scope,
        "allow_unsafe_norm_scope": raw_norm_scope == "all",
        "channel_readout": channel_readout,
        "post_ln": bool(mc.get("post_ln", False)),
    }
    if "pool_mode" in mc or bb_name == "patchtst":
        bb_cfg["pool_mode"] = str(mc.get("pool_mode", "mean_last"))
    for extra in (
        "down_sampling_layers",
        "down_sampling_window",
        "down_sampling_method",
        "decomp_method",
        "moving_avg",
        "top_k",
        "fmm_pool_mode",
        "channel_independence",
        "channel_independent",
        "exo_subset",
    ):
        if extra in mc:
            bb_cfg[extra] = mc[extra]
    fus_cfg: dict[str, Any] = {
        "name": fusion_name,
        "d_text": int(mc.get("d_text", 17)),
        "n_heads": int(mc.get("fusion_n_heads", 4)),
        "dropout": float(mc.get("fusion_dropout", 0.2)),
        "gate_init": float(mc.get("msgca_gate_init", 0.05)),
        "enable_text_aux": bool(mc.get("enable_text_aux", True)),
        "use_news_scale": bool(mc.get("use_news_scale", fusion_name != "none")),
    }
    agg_cfg: dict[str, Any] = {
        "name": str(tc.get("aggregation", "set_transformer")) if fusion_name != "none" else "none",
        "raw_dim": int(tc.get("raw_dim", 768)),
        "d_bot": int(tc.get("d_bot", 64)),
        "d_mil": int(tc.get("d_mil", 32)),
        "text_dim": int(tc.get("text_dim", 16)),
        "n_heads": int(tc.get("n_heads", 4)),
        "n_seeds": int(tc.get("n_seeds", 2)),
        "dropout": float(tc.get("dropout", 0.4)),
        "use_temporal_decay": bool(tc.get("use_temporal_decay", True)),
        "alpha_age_init": float(tc.get("alpha_age_init", -1.5)),
        "dedup_intra_bag_cos_threshold": float(tc.get("dedup_intra_bag_cos_threshold", 0.9)),
        "dedup_duplicate_weight": float(tc.get("dedup_duplicate_weight", 0.1)),
    }
    head_cfg: dict[str, Any] = {
        "type": str(mc.get("head_type", "direct_iqf")),
        "hidden_dim": int(mc.get("direct_head_hidden", 64)),
        "dropout": float(mc.get("head_dropout", 0.1)),
        "student_t_df": float(mc.get("student_t_df", 5.0)),
        "student_t_df_end": float(mc.get("student_t_df_end", 12.0)),
        "init_residual_scale": float(mc.get("init_residual_scale", 0.25)),
    }
    scale_cfg: dict[str, Any] = {
        "type": str(mc.get("scale_feature_mode", "asym_har_v2")),
        "hidden_dim": int(mc.get("scale_head_hidden", 32)),
        "max_log_scale": float(mc.get("max_log_scale", 1.25)),
        "use_enc_repr": bool(mc.get("scale_use_enc_repr", True)),
        "use_news_scale": bool(mc.get("use_news_scale", fusion_name != "none")),
    }
    quantiles = mc.get("quantiles", cfg.get("quantiles"))
    rebuilt: dict[str, Any] = {
        "data": dc_out,
        "backbone": bb_cfg,
        "fusion": fus_cfg,
        "aggregator": agg_cfg,
        "head": head_cfg,
        "scale": scale_cfg,
        "model": {"enable_contagion": False},
    }
    if quantiles is not None:
        rebuilt["quantiles"] = quantiles
    return cast(DictConfig, OmegaConf.create(rebuilt))


def _load_checkpoint_weights(forecaster: Stage1Forecaster, checkpoint_path: Path, device: torch.device) -> None:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(payload, Mapping):
        forecaster.load_state_dict(_adapt_legacy_state_dict(payload))
    else:
        raise TypeError(f"Unsupported checkpoint payload type at {checkpoint_path}: {type(payload)!r}")


@torch.no_grad()
def predict_split_with_target_mask(
    forecaster: Stage1Forecaster,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    amp_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Run eval inference returning causal ``valid_mask`` [T, N], 2D ``target_valid_mask`` [T, N, H], and optional ``h_repr``/news metadata."""
    forecaster.eval()
    use_bf16 = resolve_amp_bf16(device, amp_bf16)
    store = resolve_loader_text_store(loader)
    preds_l: list[torch.Tensor] = []
    sig_h_l: list[torch.Tensor] = []
    sig_p_l: list[torch.Tensor] = []
    tgt_l: list[torch.Tensor] = []
    val_l: list[torch.Tensor] = []
    tval_l: list[torch.Tensor] = []
    didx_l: list[torch.Tensor] = []
    hr_l: list[torch.Tensor] = []
    msg_l: list[torch.Tensor] = []
    mc_l: list[torch.Tensor] = []
    dhn_l: list[torch.Tensor] = []
    has_msg = True
    has_mc = True
    has_hr = True

    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext():
            out, y_t, v_m, sc_s, x_text = forward_stage1_batch(forecaster, batch, device, text_bag_store=store)
        is_panel = v_m.ndim == 2
        v_p = v_m.unsqueeze(1) if not is_panel else v_m
        y_p = y_t.unsqueeze(1) if y_t.ndim == 2 else y_t
        tv_p = _extract_target_valid_mask_cpu(batch, v_p, y_p)
        preds_l.append((out.q_hat.unsqueeze(1) if out.q_hat.ndim == 3 else out.q_hat).detach().float().cpu())
        sig_h_l.append((out.sigma_h.unsqueeze(1) if out.sigma_h.ndim == 2 else out.sigma_h).detach().float().cpu())
        sig_p_l.append((sc_s.unsqueeze(1) if sc_s.ndim == 2 else sc_s).detach().float().cpu())
        tgt_l.append(y_p.detach().float().cpu())
        val_l.append(v_p.detach().cpu())
        tval_l.append(tv_p)
        if "date_idx" in batch:
            didx_l.append(batch["date_idx"].detach().to(device="cpu", dtype=torch.int64).reshape(-1))
        if has_hr:
            hr_cpu = _extract_h_repr_cpu(out, is_panel=is_panel)
            if hr_cpu is not None:
                hr_l.append(hr_cpu)
            else:
                has_hr = False
        if x_text is not None and has_msg:
            xt_p = x_text.unsqueeze(1) if x_text.ndim == 3 else x_text
            msg_l.append(_masked_cs_mean(xt_p[:, :, -1, -1], v_p))
        else:
            has_msg = False
        if has_mc:
            news_pair = _extract_origin_news_cpu(batch, store, x_text)
            if news_pair is not None:
                mc_l.append(news_pair[0])
                dhn_l.append(news_pair[1])
            else:
                has_mc = False

    if not preds_l:
        raise ValueError("Evaluation DataLoader yielded zero batches")
    payload: dict[str, torch.Tensor] = {
        "preds": torch.cat(preds_l, dim=0),
        "sigma_h": torch.cat(sig_h_l, dim=0),
        "sigma_panel": torch.cat(sig_p_l, dim=0),
        "targets": torch.cat(tgt_l, dim=0),
        "valid_mask": torch.cat(val_l, dim=0),
        "target_valid_mask": torch.cat(tval_l, dim=0),
    }
    if didx_l:
        payload["date_idx"] = torch.cat(didx_l, dim=0)
    if has_hr and hr_l:
        payload["h_repr"] = torch.cat(hr_l, dim=0)
    if has_msg and msg_l:
        payload["msg_vol"] = torch.cat(msg_l, dim=0)
    if has_mc and mc_l:
        payload["msg_count"] = torch.cat(mc_l, dim=0)
        payload["day_has_news"] = torch.cat(dhn_l, dim=0)
    return payload


def _resolve_config_path(checkpoint: Path, config_path: Path | None) -> Path:
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return config_path
    candidates = (
        checkpoint.parent.parent / "config_resolved.yaml",
        checkpoint.parent / "config_resolved.yaml",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not auto-locate config_resolved.yaml near {checkpoint}; pass --config explicitly."
    )


def _compute_causal_target_sig_train(
    endo_p: np.ndarray,
    trad_p: np.ndarray,
    tr_last: int,
    fallback_sigma: float,
) -> np.ndarray:
    n_tickers = int(endo_p.shape[1])
    sig_tr = np.full(n_tickers, max(float(fallback_sigma), 1e-6), dtype=np.float64)
    if tr_last <= 1:
        return sig_tr
    for k in range(n_tickers):
        vr = endo_p[:tr_last, k, 0][trad_p[:tr_last, k]]
        vr = vr[np.isfinite(vr)]
        if vr.size >= 2 and np.isfinite(sk := float(np.std(vr, ddof=0))) and sk > 0.0:
            sig_tr[k] = max(sk, 1e-6)
    return sig_tr


def run_stage1_ood_inference(
    *,
    checkpoint: Path,
    target_panel_cache: Path,
    output_dir: Path,
    config_path: Path | None = None,
    ref_panel_cache: Path | None = None,
    scaler_json: Path | None = None,
    save_scaler_json: Path | None = None,
    target_text_cache: Path | None = None,
    zero_text: bool = False,
    fold_id: int | None = None,
    export_val1: bool = False,
    export_embargo: bool = False,
    export_val2: bool = True,
    export_test: bool = True,
    shift_news_days: int = 0,
    batch_size: int = 16,
    device: str = "auto",
    amp_bf16: bool = True,
    lookback: int | None = None,
    horizon: int | None = None,
    embargo_bars: int | None = None,
    preloaded_target_panel: Mapping[str, Any] | None = None,
    preloaded_ref_panel: Mapping[str, Any] | None = None,
    preloaded_text_store: IndexedTextBagStore | None = None,
    preloaded_text_meta: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Run zero-shot Stage 1 CI inference using a frozen Fold-Train RobustExoScaler."""
    if (ref_panel_cache is None) == (scaler_json is None):
        raise ValueError("Provide exactly one of ref_panel_cache or scaler_json to freeze RobustExoScaler.")
    if isinstance(shift_news_days, bool) or int(shift_news_days) < 0:
        raise ValueError(f"shift_news_days must be >= 0, got {shift_news_days!r}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not target_panel_cache.is_file():
        raise FileNotFoundError(f"Target panel cache not found: {target_panel_cache}")

    cfg_path = _resolve_config_path(checkpoint, config_path)
    cfg = OmegaConf.load(cfg_path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected DictConfig from {cfg_path}, got {type(cfg)!r}")
    cfg = _normalize_legacy_cfg(cfg)
    dc, fc = cfg_section_to_dict(cfg.get("data")), cfg_section_to_dict(cfg.get("fusion"))
    fid = int(fold_id if fold_id is not None else dc.get("fold", 3))
    if fid < 1 or fid > len(DEFAULT_FOLDS):
        raise ValueError(f"Unsupported fold_id={fid}; expected 1..{len(DEFAULT_FOLDS)}")
    lb = int(lookback if lookback is not None else dc.get("lookback_T", 60))
    hz = int(horizon if horizon is not None else dc.get("horizon", 10))
    emb = int(embargo_bars if embargo_bars is not None else dc.get("embargo_bars", 14))
    quantiles = resolve_cfg_quantiles(cfg)
    clip_raw = dc.get("exo_clip", 10.0)
    exo_clip_val = None if clip_raw is None else float(clip_raw)

    if scaler_json is not None:
        if not scaler_json.is_file():
            raise FileNotFoundError(f"Frozen scaler JSON not found: {scaler_json}")
        scaler = RobustExoScaler.from_dict(json.loads(scaler_json.read_text(encoding="utf-8")))
        ref_sigma_med = 0.015
        scaler_source = f"scaler_json:{scaler_json}"
    else:
        assert ref_panel_cache is not None
        if not ref_panel_cache.is_file():
            raise FileNotFoundError(f"Reference panel cache not found: {ref_panel_cache}")
        ref_panel = (
            preloaded_ref_panel
            if preloaded_ref_panel is not None
            else load_stage1_panel_cache(ref_panel_cache)
        )
        scaler, ref_sig_tr = fit_reference_exo_scaler(
            ref_panel, fold_id=fid, lookback=lb, horizon=hz, embargo_bars=emb, exo_clip=exo_clip_val
        )
        ref_sigma_med = float(np.median(ref_sig_tr)) if ref_sig_tr.size > 0 else 0.015
        scaler_source = f"ref_panel_fold_train:{ref_panel_cache}:fold{fid}"

    if save_scaler_json is not None:
        save_scaler_json.parent.mkdir(parents=True, exist_ok=True)
        save_scaler_json.write_text(json.dumps(scaler.to_dict(), indent=2) + "\n", encoding="utf-8")

    target_panel = (
        preloaded_target_panel
        if preloaded_target_panel is not None
        else load_stage1_panel_cache(target_panel_cache)
    )
    calendar = pd.DatetimeIndex(pd.to_datetime(target_panel["calendar"])).normalize()
    tickers = [str(t) for t in target_panel["tickers"].tolist()]
    endo_p = np.asarray(target_panel["endo_panel"], dtype=np.float32)
    exo_raw = np.asarray(target_panel["exo_panel"], dtype=np.float32)
    close_p = np.asarray(target_panel["close_panel"], dtype=np.float64)
    trad_p = np.asarray(target_panel["is_tradable_panel"], dtype=bool)
    exo_scaled = scaler.transform(exo_raw)

    fw = stage1_walk_forward_splits(
        calendar, horizon=hz, embargo=emb, lookback=lb, folds=(DEFAULT_FOLDS[fid - 1],)
    )[0]
    tr_last = int(fw.train_end_idx.max())
    sig_tr = _compute_causal_target_sig_train(endo_p, trad_p, tr_last, ref_sigma_med)

    har_mode = cast(Literal["raw_scaled", "stationary_log_ratio"], str(dc.get("har_mode", "stationary_log_ratio")))
    har_p = (
        compute_stationary_har_features_panel(endo_p, trad_p)
        if har_mode == "stationary_log_ratio"
        else compute_har_range_vol_panel(endo_p, trad_p, sig_tr)
    )

    fusion_name = str(fc.get("name", "none")).strip().lower()
    cache_meta: dict[str, Any] = {}
    text_store: IndexedTextBagStore | None = None
    if fusion_name != "none" and not zero_text:
        if preloaded_text_store is not None:
            text_store = preloaded_text_store
            cache_meta = (
                dict(preloaded_text_meta)
                if preloaded_text_meta is not None
                else {"raw_dim": int(getattr(text_store, "emb_dim", 768)), "embedding_provider": "finbert"}
            )
        else:
            if target_text_cache is None:
                raise ValueError(
                    f"Multimodal checkpoint (fusion={fusion_name!r}) requires --target-text-cache or --zero-text."
                )
            if not target_text_cache.is_file():
                raise FileNotFoundError(f"Target text-bag cache not found: {target_text_cache}")
            txt_cache = load_stage1_text_bag_cache(target_text_cache)
            raw_embs = np.asarray(txt_cache["bag_embs"], dtype=np.float32)
            cache_meta["raw_dim"] = int(txt_cache.get("raw_dim", raw_embs.shape[-1]))
            cache_meta["embedding_provider"] = str(txt_cache.get("embedding_provider", "finbert"))
            txt_cfg = cfg_section_to_dict(dc.get("text"))
            st_dtype = cast(Literal["float16", "float32"], str(txt_cfg.get("storage_dtype", "float16")))
            text_store = IndexedTextBagStore.from_dense_arrays(
                raw_embs,
                np.asarray(txt_cache["bag_mask"], dtype=bool),
                np.asarray(txt_cache["msg_count"], dtype=np.int64),
                bag_age_hours=txt_cache.get("bag_age_hours"),
                bag_is_offhours=txt_cache.get("bag_is_offhours"),
                storage_dtype=st_dtype,
            )

    dev = resolve_device(device)
    forecaster = build_stage1_forecaster(cfg, cache_meta=cache_meta or None).to(dev)
    _load_checkpoint_weights(forecaster, checkpoint, dev)
    forecaster.eval()

    split_map: list[tuple[str, str, np.ndarray]] = []
    if export_val1:
        split_map.append(("val1", "val1_predictions.pt", fw.val1_end_idx))
    if export_val2:
        split_map.append(("val2", "val2_predictions.pt", fw.val2_end_idx))
    if export_embargo:
        emb_start = int(fw.val2_end_idx[-1]) + 1
        emb_stop = int(fw.test_end_idx[0])
        emb_idx = np.arange(emb_start, emb_stop, dtype=np.int64)
        if emb_idx.size > 0:
            split_map.append(("embargo", "embargo_predictions.pt", emb_idx))
    if export_test:
        split_map.append(("test", "test_predictions.pt", fw.test_end_idx))

    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    split_counts: dict[str, int] = {}
    for split_name, fname, s_idx in split_map:
        ds = SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo_p,
            exo_panel=exo_scaled,
            close_panel=close_p,
            is_tradable_panel=trad_p,
            sample_indices=s_idx,
            lookback=lb,
            horizon=hz,
            quantiles=quantiles,
            revin_vol_mode=cast(Any, str(dc.get("revin_vol_mode", "ewma_full"))),
            revin_ewma_span=int(dc.get("revin_ewma_span", 20)),
            zero_drift_denorm=bool(dc.get("zero_drift_denorm", True)),
            sigma_train_per_ticker=sig_tr,
            har_features_panel=har_p,
            har_mode=har_mode,
            text_bag_mode="indexed" if text_store is not None else "dense",
            text_bag_store=text_store,
            shift_news_days=int(shift_news_days),
        )
        loader = DataLoader(ds, batch_size=max(1, int(batch_size)), shuffle=False, num_workers=0)
        bundle = predict_split_with_target_mask(forecaster, loader, dev, amp_bf16=bool(amp_bf16))
        out_pt = output_dir / fname
        torch.save(bundle, out_pt)
        written[split_name] = out_pt
        split_counts[split_name] = int(s_idx.size)
        log.info("Exported %s (%d bars, N=%d) -> %s", split_name, int(s_idx.size), len(tickers), out_pt)

    meta = {
        "checkpoint": str(checkpoint),
        "config": str(cfg_path),
        "target_panel_cache": str(target_panel_cache),
        "target_text_cache": str(target_text_cache) if target_text_cache is not None else None,
        "zero_text": bool(zero_text),
        "scaler_source": scaler_source,
        "fold_id": fid,
        "lookback": lb,
        "horizon": hz,
        "embargo_bars": emb,
        "shift_news_days": int(shift_news_days),
        "tickers": tickers,
        "n_tickers": len(tickers),
        "split_counts": split_counts,
    }
    meta_path = output_dir / "ood_inference_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    written["meta"] = meta_path
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-shot Stage 1 OOD & split inference with frozen Fold-Train RobustExoScaler.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to Stage 1 .pt checkpoint (e.g. checkpoints/best.pt).")
    p.add_argument("--config", type=Path, default=None, help="Path to config_resolved.yaml (auto-detected if omitted).")
    p.add_argument("--ref-panel-cache", type=Path, default=None, help="Reference paper_clean_300 panel cache for fitting Fold-Train RobustExoScaler.")
    p.add_argument("--scaler-json", type=Path, default=None, help="Pre-frozen RobustExoScaler JSON (mutually exclusive with --ref-panel-cache).")
    p.add_argument("--save-scaler-json", type=Path, default=None, help="Optional path to persist frozen Fold-Train RobustExoScaler JSON.")
    p.add_argument("--target-panel-cache", type=Path, required=True, help="Target panel cache .npz to run CI inference on.")
    p.add_argument("--target-text-cache", type=Path, default=None, help="Optional target text-bag cache .npz.")
    p.add_argument("--zero-text", action="store_true", help="Pass zero text bags even for multimodal checkpoints.")
    p.add_argument("--fold", type=int, default=None, help="Walk-forward fold id (1..3); defaults to config data.fold.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write exported .pt prediction bundles.")
    p.add_argument("--export-val1", action="store_true", help="Export val1_predictions.pt (for Val-1 LoRA fitting).")
    p.add_argument("--export-embargo", action="store_true", help="Export embargo_predictions.pt (23-bar Val-2->Test gap).")
    p.add_argument("--skip-val2", action="store_true", help="Skip exporting val2_predictions.pt.")
    p.add_argument("--skip-test", action="store_true", help="Skip exporting test_predictions.pt.")
    p.add_argument("--shift-news-days", type=int, default=0, help="Shift indexed daily news bags backward by K sessions (0 or 1 for D-1 bound).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lookback", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--embargo-bars", type=int, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    run_stage1_ood_inference(
        checkpoint=args.checkpoint,
        target_panel_cache=args.target_panel_cache,
        output_dir=args.output_dir,
        config_path=args.config,
        ref_panel_cache=args.ref_panel_cache,
        scaler_json=args.scaler_json,
        save_scaler_json=args.save_scaler_json,
        target_text_cache=args.target_text_cache,
        zero_text=bool(args.zero_text),
        fold_id=args.fold,
        export_val1=bool(args.export_val1),
        export_embargo=bool(args.export_embargo),
        export_val2=not bool(args.skip_val2),
        export_test=not bool(args.skip_test),
        shift_news_days=int(args.shift_news_days),
        batch_size=int(args.batch_size),
        device=str(args.device),
        amp_bf16=bool(args.amp_bf16),
        lookback=args.lookback,
        horizon=args.horizon,
        embargo_bars=args.embargo_bars,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
