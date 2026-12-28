"""Stage 1 split prediction, asymmetric sigma-CQR calibration, scoring, and fold export."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from src.data.indexed_text_bags import IndexedTextBagStore

from src.evaluation.asymmetric_cqr_aci import CALIBRATION_MODES, AsymmetricCQRACIResult, ScoreScaleMode, TailShiftMode, calibrate_panel_asymmetric_cqr_aci, calibrate_panel_raw_passthrough, calibrate_panel_static_split_cqr  # isort: skip
from src.evaluation.stage1_scoring import evaluate_stage1_scores

from src.models.quantile_losses import STAGE1_QUANTILES, ScaleNormalizedCRPSWinklerLoss  # isort: skip
from src.stage1 import IdentityFusion as _IdentityFusion
from src.stage1 import Stage1Forecaster, Stage1Output
from src.training.builder import cfg_section_to_dict, resolve_cfg_quantiles
from src.utils.run_summary import sanitize_flat_metrics, write_run_summary


def resolve_amp_bf16(device: torch.device, amp_bf16: bool = True) -> bool:
    return bool(amp_bf16) and device.type == "cuda" and torch.cuda.is_available() and bool(torch.cuda.is_bf16_supported())


def resolve_loader_text_store(loader: DataLoader[Any]) -> IndexedTextBagStore | None:
    ds: Any = getattr(loader, "dataset", None)
    while ds is not None:
        store = getattr(ds, "text_bag_store", None)
        if isinstance(store, IndexedTextBagStore):
            return store
        ds = getattr(ds, "dataset", None)
    return None


def _opt_f32(batch: Mapping[str, torch.Tensor], key: str, device: torch.device) -> torch.Tensor | None:
    val = batch.get(key)
    return val.to(device=device, dtype=torch.float32) if val is not None else None


def forward_stage1_batch(
    forecaster: Stage1Forecaster, batch: Mapping[str, torch.Tensor], device: torch.device,
    *, text_bag_store: IndexedTextBagStore | None = None,
) -> tuple[Stage1Output, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run ``forecaster`` on a 4D panel ``[B, K, L, C]`` or 3D window ``[B, L, C]`` batch."""
    x_endo = batch["x_endo"].to(device=device, dtype=torch.float32)
    is_panel = x_endo.ndim == 4
    if x_endo.ndim not in (3, 4):
        raise ValueError(f"Expected x_endo 3D or 4D tensor, got {tuple(x_endo.shape)}")

    y_target = (batch["y"] if "y" in batch else batch["y_target"]).to(device=device, dtype=torch.float32)
    valid_raw = batch.get("is_tradable", batch.get("valid_mask"))
    valid_mask = valid_raw.to(device=device, dtype=torch.bool) if valid_raw is not None else torch.ones(y_target.shape[:-1], device=device, dtype=torch.bool)

    x_text = bag_embs = bag_mask = msg_count = bag_age = bag_off = None
    if not isinstance(forecaster.fusion, _IdentityFusion):
        if "x_text" in batch:
            x_text = batch["x_text"].to(device=device, dtype=torch.float32)
        elif is_panel and text_bag_store is not None and forecaster.text_aggregator is not None and "date_idx" in batch:
            x_text = text_bag_store.encode_windows(batch["date_idx"], lookback=int(x_endo.size(2)), text_encoder=forecaster.text_aggregator, device=device)
        elif "bag_embs" in batch:
            bag_embs, bag_mask = batch["bag_embs"].to(device=device, dtype=torch.float32), batch["bag_mask"].to(device=device, dtype=torch.bool)
            msg_count, bag_age, bag_off = _opt_f32(batch, "msg_count", device), _opt_f32(batch, "bag_age_hours", device), _opt_f32(batch, "bag_is_offhours", device)
        else:
            lead = x_endo.shape[:3] if is_panel else x_endo.shape[:2]
            x_text = torch.zeros((*lead, int(getattr(forecaster.fusion, "d_text", 17))), device=device, dtype=torch.float32)

    fwd_fn = forecaster.forward_panel if is_panel else forecaster.forward
    out = fwd_fn(
        x_endo, _opt_f32(batch, "x_exo", device), x_text=x_text, bag_embs=bag_embs, bag_mask=bag_mask,
        msg_count=msg_count, bag_age_hours=bag_age, bag_is_offhours=bag_off,
        revin_mu=_opt_f32(batch, "revin_mu", device), revin_sigma=_opt_f32(batch, "revin_sigma", device),
        gjr_cum_sigma=_opt_f32(batch, "gjr_cum_sigma", device), regime_stats=_opt_f32(batch, "regime_stats", device),
        valid_mask=valid_mask,
    )
    scale_raw = batch.get("anchor_gjr_sigma", batch.get("gjr_cum_sigma"))
    scale_sigma = scale_raw.to(device=device, dtype=torch.float32) if scale_raw is not None else out.sigma_h.detach()
    return out, y_target, valid_mask, scale_sigma, x_text


def _masked_cs_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    vals = values.detach().to(device="cpu", dtype=torch.float32)
    mask = valid_mask.detach().to(device="cpu", dtype=torch.bool) & torch.isfinite(vals)
    cnt = mask.sum(dim=1)
    return torch.where(cnt > 0, torch.where(mask, vals, torch.zeros_like(vals)).sum(dim=1) / cnt.clamp_min(1).float(), torch.zeros(vals.size(0)))


def _extract_target_valid_mask_cpu(
    batch: Mapping[str, Any], v_p: torch.Tensor, y_p: torch.Tensor,
) -> torch.Tensor:
    v_cpu = v_p.detach().to(device="cpu", dtype=torch.bool)
    y_cpu = y_p.detach().to(device="cpu")
    if "target_valid_mask" in batch:
        tv_raw = batch["target_valid_mask"].detach().to(device="cpu", dtype=torch.bool)
        tv_p = tv_raw.unsqueeze(1) if tv_raw.ndim == 2 else tv_raw
        if tv_p.shape == y_cpu.shape:
            return tv_p & v_cpu.unsqueeze(-1)
    return v_cpu.unsqueeze(-1).expand_as(y_cpu) & torch.isfinite(y_cpu)


def _extract_h_repr_cpu(out: Stage1Output, is_panel: bool) -> torch.Tensor | None:
    hr = getattr(out, "h_repr", None)
    if hr is None and isinstance(out.diagnostics, Mapping):
        hr = out.diagnostics.get("h_repr")
    if not isinstance(hr, torch.Tensor):
        return None
    hr_p = hr.unsqueeze(1) if (not is_panel and hr.ndim == 2) else hr
    return hr_p.detach().float().cpu()


def _extract_origin_news_cpu(
    batch: Mapping[str, Any],
    store: IndexedTextBagStore | None,
    x_text: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return per-ticker ``(msg_count [B, N] float32, day_has_news [B, N] bool)`` at ``t_origin``."""
    if "msg_count" in batch:
        mc_raw = batch["msg_count"].detach().to(device="cpu", dtype=torch.float32)
        if mc_raw.ndim == 3:
            mc = mc_raw[:, :, -1]
        elif mc_raw.ndim == 2:
            mc = mc_raw[:, -1].unsqueeze(1)
        elif mc_raw.ndim == 1:
            mc = mc_raw.unsqueeze(1)
        else:
            return None
        return mc, mc > 0.0
    if store is not None and "date_idx" in batch:
        didx = batch["date_idx"].detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        t_orig = (didx - 1).clamp(min=0, max=int(store.cell_to_slot.size(0)) - 1)
        slots = store.cell_to_slot.detach().cpu()[t_orig]
        has_slot = slots >= 0
        safe_slots = slots.clamp_min(0)
        mc = torch.where(
            has_slot,
            store.slot_msg_count.detach().cpu()[safe_slots].to(dtype=torch.float32),
            torch.zeros_like(safe_slots, dtype=torch.float32),
        )
        return mc, mc > 0.0
    if x_text is not None:
        xt_p = x_text.unsqueeze(1) if x_text.ndim == 3 else x_text
        mc = xt_p[:, :, -1, -1].detach().to(device="cpu", dtype=torch.float32)
        return mc, mc > 0.0
    return None


@torch.no_grad()
def predict_forecaster_split(
    forecaster: Stage1Forecaster, loader: DataLoader[Any], device: torch.device,
    *, text_bag_store: IndexedTextBagStore | None = None, amp_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Predict ``[T, N, H, Q]`` quantiles, ``[T, N, H]`` ``sigma_h``, 2D ``target_valid_mask``, and optional ``h_repr``/news metadata."""
    forecaster.eval()
    use_bf16 = resolve_amp_bf16(device, amp_bf16)
    store = text_bag_store if text_bag_store is not None else resolve_loader_text_store(loader)
    preds_l, sig_h_l, sig_p_l, tgt_l, val_l, tval_l, didx_l, hr_l, msg_l, mc_l, dhn_l = (
        [], [], [], [], [], [], [], [], [], [], [],
    )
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
        "preds": torch.cat(preds_l, dim=0), "sigma_h": torch.cat(sig_h_l, dim=0),
        "sigma_panel": torch.cat(sig_p_l, dim=0), "targets": torch.cat(tgt_l, dim=0),
        "valid_mask": torch.cat(val_l, dim=0), "target_valid_mask": torch.cat(tval_l, dim=0),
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


@torch.no_grad()
def _score_split_tensors(
    tensors: Mapping[str, torch.Tensor], criterion: nn.Module, device: torch.device,
    *, quantiles: Sequence[float], alpha: float,
) -> dict[str, float]:
    vm = tensors["valid_mask"]
    tvm = tensors.get("target_valid_mask")
    eval_mask = tvm if (tvm is not None and tvm.shape == tensors["targets"].shape) else vm
    crit_mask = eval_mask if isinstance(criterion, ScaleNormalizedCRPSWinklerLoss) else vm
    loss_val, loss_metrics = criterion(
        tensors["preds"].to(device), tensors["targets"].to(device),
        valid_mask=crit_mask.to(device), scale_sigma=tensors["sigma_panel"].to(device),
    )
    crps_fn = ScaleNormalizedCRPSWinklerLoss(
        quantiles=quantiles, lambda_winkler=0.0, lambda_sym_tail=0.0, lambda_cross=0.0, sigma_floor=1e-4, use_huber=False,
    )
    crps_val, _ = crps_fn(tensors["preds"], tensors["targets"], valid_mask=eval_mask, scale_sigma=tensors["sigma_panel"])
    scores = evaluate_stage1_scores(tensors["preds"].numpy(), tensors["targets"].numpy(), quantiles=quantiles, alpha=alpha, valid_mask=eval_mask.numpy())
    exact_loss = float(loss_val.detach().cpu().item())
    return {"loss": exact_loss, "loss_total": exact_loss, "crps_norm": float(crps_val.detach().item()), **{str(k): float(v) for k, v in loss_metrics.items()}, **scores}


@torch.no_grad()
def evaluate_forecaster_split(
    forecaster: Stage1Forecaster, loader: DataLoader[Any], criterion: nn.Module, device: torch.device,
    *, quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10, text_bag_store: IndexedTextBagStore | None = None, amp_bf16: bool = True,
) -> dict[str, float]:
    """Score ``forecaster`` on ``loader`` with Stage 1 proper scoring rules and criterion."""
    return _score_split_tensors(predict_forecaster_split(forecaster, loader, device, text_bag_store=text_bag_store, amp_bf16=amp_bf16), criterion, device, quantiles=quantiles, alpha=alpha)


def _calibrate_test_split(
    val2_t: Mapping[str, torch.Tensor], test_t: Mapping[str, torch.Tensor],
    *, quantiles: Sequence[float], cal_cfg: Mapping[str, Any],
) -> tuple[AsymmetricCQRACIResult, dict[str, float]]:
    mode = str(cal_cfg.get("mode", "asymmetric_cqr_aci")).strip().lower()
    if mode not in CALIBRATION_MODES:
        raise ValueError(f"Unsupported calibration.mode {mode!r}; expected {sorted(CALIBRATION_MODES)}")
    alpha, gamma, win = float(cal_cfg.get("alpha", 0.10)), float(cal_cfg.get("gamma", 0.0)), int(cal_cfg.get("window_size", 250))
    sc_gamma = bool(cal_cfg.get("scale_gamma_by_horizon", True))
    sc_mode = cast(ScoreScaleMode, str(cal_cfg.get("score_scale_mode", "sigma")).strip().lower())
    tail = cast(TailShiftMode, str(cal_cfg.get("tail_mode", "endpoint_only")).strip().lower())
    vp, vt_raw, vv = val2_t["preds"].numpy(), val2_t["targets"].numpy(), val2_t["valid_mask"].numpy()
    tp, tt_raw, tv = test_t["preds"].numpy(), test_t["targets"].numpy(), test_t["valid_mask"].numpy()
    vp_tvm = val2_t.get("target_valid_mask")
    tp_tvm = test_t.get("target_valid_mask")
    vt_mask = vp_tvm.numpy() if (vp_tvm is not None and vp_tvm.shape == val2_t["targets"].shape) else (vv[..., None] & np.isfinite(vt_raw))
    tt_mask = tp_tvm.numpy() if (tp_tvm is not None and tp_tvm.shape == test_t["targets"].shape) else (tv[..., None] & np.isfinite(tt_raw))
    vt = np.where(vt_mask, vt_raw, np.nan)
    tt = np.where(tt_mask, tt_raw, np.nan)
    v_sig, t_sig = val2_t.get("sigma_panel", val2_t["sigma_h"]), test_t.get("sigma_panel", test_t["sigma_h"])

    if mode == "raw":
        cal_res = calibrate_panel_raw_passthrough(tp, tt, quantiles=quantiles, alpha=alpha, test_valid_mask=tv)
    elif mode == "static_split_cqr":
        cal_res = calibrate_panel_static_split_cqr(
            vp, vt, tp, tt, quantiles=quantiles, alpha=alpha, val_valid_mask=vv, test_valid_mask=tv, score_scale_mode=sc_mode,
            scale_cal=v_sig.numpy() if sc_mode == "sigma" else None,
            scale_test=t_sig.numpy() if sc_mode == "sigma" else None, tail_mode=tail,
        )
    else:
        eff: ScoreScaleMode = "spread" if (mode == "vol_scaled_cqr_aci" and sc_mode == "none") else sc_mode
        cal_res = calibrate_panel_asymmetric_cqr_aci(
            vp, vt, tp, tt, quantiles=quantiles, alpha=alpha, gamma=gamma, window_size=win, valid_cal=vv, valid_test=tv,
            scale_gamma_by_horizon=sc_gamma, score_scale_mode=eff,
            scale_cal=v_sig.numpy() if eff == "sigma" else None,
            scale_test=t_sig.numpy() if eff == "sigma" else None, tail_mode=tail,
        )
    assert cal_res.quantiles_cal is not None
    cal_scores = evaluate_stage1_scores(cal_res.quantiles_cal, tt, quantiles=quantiles, alpha=alpha, valid_mask=tt_mask)
    return cal_res, {**{f"cal_{k}": float(v) for k, v in cal_scores.items()}, **{f"aci_{k}": float(v) for k, v in cal_res.summary.items()}}


def resolve_run_target(
    cfg: DictConfig | Mapping[str, Any], *, output_dir: Path | str | None = None,
    run_id: str | None = None, runs_dir: Path | str | None = None,
) -> tuple[Path, str, Path]:
    paths_cfg, exp_cfg = cfg_section_to_dict(cfg.get("paths")), cfg_section_to_dict(cfg.get("experiment"))
    out_dir = Path(str(output_dir if output_dir is not None else paths_cfg.get("output_dir", "outputs/run")))
    raw_id = str(run_id if run_id is not None else (exp_cfg.get("run_id") or exp_cfg.get("name") or "stage1_run")).strip()
    resolved_runs = Path(str(runs_dir if runs_dir is not None else paths_cfg.get("runs_dir", out_dir / "runs")))
    return out_dir, raw_id, resolved_runs


def evaluate_and_export_fold(
    forecaster: Stage1Forecaster, val2_loader: DataLoader[Any], test_loader: DataLoader[Any],
    criterion: nn.Module, cfg: DictConfig | Mapping[str, Any], device: torch.device, *,
    val1_metrics: Mapping[str, float] | None = None, extra_metrics: Mapping[str, float] | None = None,
    text_bag_store: IndexedTextBagStore | None = None, output_dir: Path | str | None = None,
    run_id: str | None = None, runs_dir: Path | str | None = None,
) -> dict[str, float]:
    """Calibrate ``val_2 -> test``, export ``.pt`` bundles, and write RFC-8259 ``summary.json``."""
    quantiles, train_cfg = resolve_cfg_quantiles(cfg), cfg_section_to_dict(cfg.get("train"))
    cal_cfg = cfg_section_to_dict(train_cfg.get("calibration"))
    alpha, amp_bf16 = float(cal_cfg.get("alpha", 0.10)), bool(train_cfg.get("amp_bf16", True))

    val2_t = predict_forecaster_split(forecaster, val2_loader, device, text_bag_store=text_bag_store, amp_bf16=amp_bf16)
    test_t = predict_forecaster_split(forecaster, test_loader, device, text_bag_store=text_bag_store, amp_bf16=amp_bf16)
    val2_m = _score_split_tensors(val2_t, criterion, device, quantiles=quantiles, alpha=alpha)
    test_raw_m = _score_split_tensors(test_t, criterion, device, quantiles=quantiles, alpha=alpha)
    cal_res, cal_m = _calibrate_test_split(val2_t, test_t, quantiles=quantiles, cal_cfg=cal_cfg)

    out_dir, resolved_run_id, resolved_runs_dir = resolve_run_target(cfg, output_dir=output_dir, run_id=run_id, runs_dir=runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val2_pt, val2_compat_pt = out_dir / "val_2_predictions.pt", out_dir / "val2_predictions.pt"
    torch.save(val2_t, val2_pt)
    val2_compat_pt.unlink(missing_ok=True)
    try:
        os.link(val2_pt, val2_compat_pt)
    except OSError:
        shutil.copyfile(val2_pt, val2_compat_pt)

    torch.save(test_t, out_dir / "test_predictions.pt")
    torch.save({
        "quantiles_cal": torch.from_numpy(cal_res.quantiles_cal) if cal_res.quantiles_cal is not None else None,
        "lower_cal": torch.from_numpy(cal_res.lower_cal), "upper_cal": torch.from_numpy(cal_res.upper_cal),
        "es_cal": torch.from_numpy(cal_res.es_cal) if cal_res.es_cal is not None else None,
    }, out_dir / "calibrated_predictions.pt")

    combined: dict[str, float] = {}
    if val1_metrics is not None:
        combined.update({f"val1_{k}": float(v) for k, v in val1_metrics.items()})
    combined.update({f"val2_{k}": float(v) for k, v in val2_m.items()})
    combined.update({f"test_raw_{k}": float(v) for k, v in test_raw_m.items()})
    combined.update(cal_m)
    if extra_metrics is not None:
        combined.update({str(k): float(v) for k, v in extra_metrics.items()})
    combined["n_active_tickers"] = float(int((test_t["valid_mask"].sum(dim=0) >= 2).sum().item()))

    effective_amp_bf16 = bool(resolve_amp_bf16(device, amp_bf16))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    clean_combined, has_non_finite = sanitize_flat_metrics(combined)
    metrics_payload: dict[str, Any] = {
        "backbone": str(cfg_section_to_dict(cfg.get("backbone")).get("name", "unknown")),
        "fusion": str(cfg_section_to_dict(cfg.get("fusion")).get("name", "none")),
        "horizon": int(cfg_section_to_dict(cfg.get("data")).get("horizon", 10)),
        "seed": int(train_cfg.get("seed", 42)),
        "effective_amp_bf16": effective_amp_bf16,
        "gpu_name": gpu_name,
        **clean_combined,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if OmegaConf.is_config(cfg):
        OmegaConf.save(cfg, out_dir / "config_resolved.yaml")

    summary_path = write_run_summary(
        resolved_run_id,
        combined,
        status="ok",
        nan_detected=has_non_finite,
        runs_dir=resolved_runs_dir,
        extra_fields={"effective_amp_bf16": effective_amp_bf16, "gpu_name": gpu_name},
    )
    direct_summary = out_dir / "summary.json"
    if summary_path.resolve() != direct_summary.resolve():
        shutil.copyfile(summary_path, direct_summary)
    return combined


calibrate_and_export_fold = evaluate_and_export_fold
