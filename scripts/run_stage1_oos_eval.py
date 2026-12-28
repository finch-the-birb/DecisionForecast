"""CLI runner for Stage 1 OOS (2021-2023) stitched statistical evaluation."""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
import yaml  # type: ignore[import-untyped]

from src.data.selective_norm import (
    FrozenGJRAnchorPanel,
    precompute_frozen_gjr_anchor_panel,
)
from src.data.stage1_cache import load_stage1_panel_cache, stage1_panel_cache_path
from src.data.walk_forward import (
    DEFAULT_FOLDS,
    EMBARGO_BARS,
    FourStageFoldWindows,
    stage1_walk_forward_splits,
)
from src.evaluation.asymmetric_cqr_aci import (
    _TAIL_SHIFT_MODES,
    CALIBRATION_MODES,
    UNIFIED_CAL_SCALE_MODES,
    ScoreScaleMode,
    compute_shared_ewma_calibration_scale,
    evaluate_aci_gamma_grid,
)
from src.evaluation.econometric_tests import VALID_COMBINATION_MODES, VALID_HAC_MODES
from src.evaluation.oos_pipeline import (
    FoldPredictions,
    _derive_fold_boundaries,
    _extract_stitched_arrays,
    _loss_cubes,
    run_oos_evaluation_and_emit_summary,
    stitch_calibrated_oos_folds,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.utils.run_summary import classify_exception_status, write_run_summary

log = logging.getLogger("run_stage1_oos_eval")

_FOLD_NAME_RE = re.compile(r"fold([1-9]\d*)", re.IGNORECASE)


def _to_numpy(value: Any, *, dtype: np.dtype[Any] | type[Any] | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def _load_prediction_bundle(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {path}, got {type(payload).__name__}")
    for key in ("preds", "targets"):
        if key not in payload:
            raise KeyError(f"Missing {key!r} in {path}")
    return payload


def _parse_model_spec(spec: str) -> tuple[str, list[Path]]:
    if "=" not in spec:
        raise ValueError(
            f"Invalid --model-spec {spec!r}; expected NAME=FOLD1_DIR,FOLD2_DIR,FOLD3_DIR"
        )
    name_raw, dirs_raw = spec.split("=", 1)
    name = name_raw.strip()
    if not name:
        raise ValueError(f"Empty model name in --model-spec {spec!r}")
    fold_dirs = [Path(part.strip()) for part in dirs_raw.split(",") if part.strip()]
    if not fold_dirs:
        raise ValueError(f"No fold directories provided in --model-spec {spec!r}")
    return name, fold_dirs


def _resolve_panel_cache_file(
    data_root: Path | None,
    ticker_set: str,
    fold_id: int,
    *,
    panel_cache_dir: Path | None = None,
    panel_cache_pattern: str | None = None,
) -> Path:
    fid = int(fold_id)
    ts = ticker_set.strip()
    if panel_cache_pattern is not None:
        formatted = str(panel_cache_pattern).format(ticker_set=ts, fold_id=fid, fold=fid)
        p_fmt = Path(formatted)
        if p_fmt.is_absolute():
            return p_fmt
        base = panel_cache_dir if panel_cache_dir is not None else data_root
        return (Path(base) / p_fmt) if base is not None else p_fmt
    if panel_cache_dir is not None:
        c_dir = Path(panel_cache_dir)
        for cand in (
            c_dir / f"stage1_panel_{ts}_fold{fid}.npz",
            c_dir / f"fold{fid}.npz",
            stage1_panel_cache_path(c_dir, ts, fid),
        ):
            if cand.is_file():
                return cand
        return c_dir / f"stage1_panel_{ts}_fold{fid}.npz"
    if data_root is None:
        raise ValueError("One of data_root, panel_cache_dir, or panel_cache_pattern must be provided")
    canonical = stage1_panel_cache_path(Path(data_root), ts, fid)
    if canonical.is_file():
        return canonical
    flat_alt = Path(data_root) / f"stage1_panel_{ts}_fold{fid}.npz"
    if flat_alt.is_file():
        return flat_alt
    return canonical


def _infer_fold_id_for_cache(
    fold_dir: Path,
    default_fold_id: int,
    data_root: Path | None,
    ticker_set: str,
    *,
    panel_cache_dir: Path | None = None,
    panel_cache_pattern: str | None = None,
) -> int:
    match = _FOLD_NAME_RE.search(fold_dir.name)
    if match is not None:
        parsed = int(match.group(1))
        if 1 <= parsed <= len(DEFAULT_FOLDS):
            cand = _resolve_panel_cache_file(
                data_root, ticker_set, parsed,
                panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
            )
            if cand.is_file():
                return parsed
    return int(default_fold_id)


def _read_optional_fold_split_hints(fold_dir: Path | None) -> tuple[int | None, int]:
    if fold_dir is None:
        return None, EMBARGO_BARS
    cfg_path = fold_dir / "config_resolved.yaml"
    if not cfg_path.is_file():
        return None, EMBARGO_BARS
    try:
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw_cfg, dict):
            data_cfg = raw_cfg.get("data", {})
            if isinstance(data_cfg, dict):
                lb_raw = data_cfg.get("lookback_T")
                emb_raw = data_cfg.get("embargo_bars", EMBARGO_BARS)
                lb = int(lb_raw) if lb_raw is not None else None
                emb = int(emb_raw) if emb_raw is not None else EMBARGO_BARS
                return lb, emb
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        log.debug("Ignoring unreadable fold config %s: %s", cfg_path, exc)
    return None, EMBARGO_BARS


def _load_aligned_fold_panel(
    data_root: Path | None, *, ticker_set: str, fold_id: int, t_val2: int, t_test: int,
    n_tickers: int, horizon: int, fold_dir: Path | None, anchor_cache: dict[tuple[Any, ...], Any] | None,
    panel_cache_dir: Path | None = None, panel_cache_pattern: str | None = None,
) -> tuple[Path, pd.DatetimeIndex, np.ndarray, np.ndarray, FourStageFoldWindows]:
    if fold_id < 1 or fold_id > len(DEFAULT_FOLDS):
        raise ValueError(f"Unsupported Stage 1 fold_id={fold_id}; expected 1..{len(DEFAULT_FOLDS)}")
    cache_path = _resolve_panel_cache_file(
        data_root, ticker_set, fold_id,
        panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
    )
    if not cache_path.is_file():
        raise FileNotFoundError(f"Stage 1 panel cache not found at {cache_path}")
    resolved = cache_path.resolve()
    panel_key = ("panel", str(resolved))
    if anchor_cache is not None and panel_key in anchor_cache:
        panel = anchor_cache[panel_key]
    else:
        panel = load_stage1_panel_cache(cache_path)
        if anchor_cache is not None:
            anchor_cache[panel_key] = panel
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    endo_panel = np.asarray(panel["endo_panel"], dtype=np.float32)
    is_tradable_panel = np.asarray(panel["is_tradable_panel"], dtype=bool)
    if endo_panel.shape[1] != n_tickers:
        raise ValueError(f"Cached panel tickers N={endo_panel.shape[1]} in {cache_path} != prediction N={n_tickers}")
    hint_lb, embargo = _read_optional_fold_split_hints(fold_dir)
    cands = ([hint_lb] if (hint_lb is not None and hint_lb >= 1) else []) + [lb for lb in (60, 96, 36, 20, 10, 5, 1) if lb != hint_lb]
    selected_fw: FourStageFoldWindows | None = None
    fallback_fw: FourStageFoldWindows | None = None
    for lb in cands:
        try:
            fw = stage1_walk_forward_splits(calendar, horizon=int(horizon), embargo=int(embargo), lookback=int(lb), folds=(DEFAULT_FOLDS[int(fold_id) - 1],))[0]
        except ValueError:
            continue
        if int(fw.val2_end_idx.size) == int(t_val2) and int(fw.test_end_idx.size) == int(t_test):
            selected_fw = fw
            break
        if fallback_fw is None and int(fw.val2_end_idx.size) >= int(t_val2) and int(fw.test_end_idx.size) >= int(t_test):
            fallback_fw = fw
    fw_use = selected_fw if selected_fw is not None else fallback_fw
    if fw_use is None:
        raise ValueError(f"Could not align fold {fold_id} splits in {cache_path} to T_val2={t_val2}, T_test={t_test}")
    return resolved, calendar, endo_panel, is_tradable_panel, fw_use


def _load_panel_tickers(
    data_root: Path | None, *, ticker_set: str, fold_id: int,
    anchor_cache: dict[tuple[Any, ...], Any] | None,
    panel_cache_dir: Path | None = None, panel_cache_pattern: str | None = None,
) -> list[str] | None:
    if data_root is None and panel_cache_dir is None and panel_cache_pattern is None:
        return None
    cache_path = _resolve_panel_cache_file(
        data_root, ticker_set, fold_id,
        panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
    )
    if not cache_path.is_file():
        return None
    resolved = cache_path.resolve()
    panel_key = ("panel", str(resolved))
    if anchor_cache is not None and panel_key in anchor_cache:
        panel = anchor_cache[panel_key]
    else:
        panel = load_stage1_panel_cache(cache_path)
        if anchor_cache is not None:
            anchor_cache[panel_key] = panel
    raw_t = panel.get("tickers")
    if raw_t is None:
        return None
    return [str(t).strip().upper() for t in np.asarray(raw_t).tolist()]


def reconstruct_fold_anchor_gjr_sigma(
    data_root: Path | None, *, ticker_set: str, fold_id: int, t_val2: int, t_test: int,
    n_tickers: int, horizon: int, fold_dir: Path | None = None,
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
    panel_cache_dir: Path | None = None, panel_cache_pattern: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact causal 3D ``[T_val2, N, H]`` & ``[T_test, N, H]`` ``anchor_gjr_sigma``."""
    resolved, calendar, endo_panel, is_tradable_panel, fw_use = _load_aligned_fold_panel(
        data_root, ticker_set=ticker_set, fold_id=fold_id, t_val2=t_val2, t_test=t_test,
        n_tickers=n_tickers, horizon=horizon, fold_dir=fold_dir, anchor_cache=anchor_cache,
        panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
    )
    slice_key = ("slice", str(resolved), int(fold_id), int(t_val2), int(t_test), int(n_tickers), int(horizon))
    if anchor_cache is not None and slice_key in anchor_cache:
        cached_pair = anchor_cache[slice_key]
        return cached_pair[0], cached_pair[1]
    train_last = int(fw_use.train_end_idx.max())
    anchor_key = ("anchor", str(resolved), int(fold_id), train_last, int(horizon))
    if anchor_cache is not None and anchor_key in anchor_cache:
        anchor_panel: FrozenGJRAnchorPanel = anchor_cache[anchor_key]
    else:
        train_mask = np.zeros(len(calendar), dtype=bool)
        train_mask[:train_last] = True
        anchor_panel = precompute_frozen_gjr_anchor_panel(endo_panel, is_tradable_panel, train_mask, horizon=int(horizon), quantiles=STAGE1_QUANTILES)
        if anchor_cache is not None:
            anchor_cache[anchor_key] = anchor_panel
    sigma_val2 = np.maximum(np.asarray(anchor_panel.anchor_gjr_sigma[fw_use.val2_end_idx[: int(t_val2)] - 1], dtype=np.float64), 1e-6)
    sigma_test = np.maximum(np.asarray(anchor_panel.anchor_gjr_sigma[fw_use.test_end_idx[: int(t_test)] - 1], dtype=np.float64), 1e-6)
    if anchor_cache is not None:
        anchor_cache[slice_key] = (sigma_val2, sigma_test)
    return sigma_val2, sigma_test


def reconstruct_fold_shared_ewma_scale(
    data_root: Path | None, *, ticker_set: str, fold_id: int, t_val2: int, t_test: int,
    n_tickers: int, horizon: int, fold_dir: Path | None = None,
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
    panel_cache_dir: Path | None = None, panel_cache_pattern: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct shared causal EWMA ``sqrt(h)*sigma_EWMA`` scale ``[T_val2, N, H]`` & ``[T_test, N, H]``."""
    resolved, _, endo_panel, is_tradable_panel, fw_use = _load_aligned_fold_panel(
        data_root, ticker_set=ticker_set, fold_id=fold_id, t_val2=t_val2, t_test=t_test,
        n_tickers=n_tickers, horizon=horizon, fold_dir=fold_dir, anchor_cache=anchor_cache,
        panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
    )
    ewma_key = ("ewma_full", str(resolved), int(horizon))
    if anchor_cache is not None and ewma_key in anchor_cache:
        ewma_full: np.ndarray = anchor_cache[ewma_key]
    else:
        rets_2d = np.where(is_tradable_panel, endo_panel[:, :, 0].astype(np.float64), np.nan)
        ewma_full = compute_shared_ewma_calibration_scale(rets_2d, horizon=int(horizon))
        if anchor_cache is not None:
            anchor_cache[ewma_key] = ewma_full
    return ewma_full[fw_use.val2_end_idx[: int(t_val2)] - 1], ewma_full[fw_use.test_end_idx[: int(t_test)] - 1]


def _extract_bundle_sigma(bundle: dict[str, Any], fallback_key: str) -> np.ndarray | None:
    for key in ("sigma_panel", "sigma", fallback_key):
        val = bundle.get(key)
        if val is not None:
            return _to_numpy(val, dtype=np.float64)
    return None


def _extract_bundle_tickers(bundle: dict[str, Any]) -> list[str] | None:
    raw_t = bundle.get("tickers")
    if raw_t is None:
        return None
    if isinstance(raw_t, np.ndarray):
        return [str(t).strip().upper() for t in raw_t.tolist()]
    if isinstance(raw_t, (list, tuple)):
        return [str(t).strip().upper() for t in raw_t]
    return None


def _extract_bundle_end_idx(bundle: dict[str, Any], expected_len: int) -> np.ndarray | None:
    for key in ("date_idx", "end_idx"):
        raw_e = bundle.get(key)
        if raw_e is None:
            continue
        arr = _to_numpy(raw_e)
        if arr.shape == (int(expected_len),) and np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.int64, copy=False)
    return None


def _extract_bundle_target_valid_mask(
    bundle: Mapping[str, Any], valid_mask: np.ndarray, targets: np.ndarray,
) -> np.ndarray:
    """Load 2D-per-bar ``[T, N, H]`` ``target_valid_mask`` with legacy fallback."""
    raw_tv = bundle.get("target_valid_mask")
    if raw_tv is not None:
        tv = _to_numpy(raw_tv, dtype=bool)
        if tv.shape == targets.shape:
            return tv & valid_mask[..., None]
        if tv.shape == valid_mask.shape:
            return tv[..., None] & np.isfinite(targets)
        raise ValueError(f"target_valid_mask shape {tv.shape} incompatible with targets {targets.shape}")
    return valid_mask[..., None] & np.isfinite(targets)


def _parse_exclude_tickers(raw: Sequence[str] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    seen: list[str] = []
    seen_set: set[str] = set()
    for entry in raw:
        for part in str(entry).split(","):
            sym = part.strip().upper()
            if sym and sym not in seen_set:
                seen_set.add(sym)
                seen.append(sym)
    return tuple(seen)


def _filter_fold_by_keep_mask(
    fold: FoldPredictions, keep_mask: np.ndarray,
) -> FoldPredictions:
    sig_c = fold.sigma_cal[:, keep_mask, ...] if (fold.sigma_cal is not None and fold.sigma_cal.ndim >= 2) else fold.sigma_cal
    sig_t = fold.sigma_test[:, keep_mask, ...] if (fold.sigma_test is not None and fold.sigma_test.ndim >= 2) else fold.sigma_test
    return FoldPredictions(
        fold_id=fold.fold_id,
        val2_preds=fold.val2_preds[:, keep_mask, :, :],
        val2_targets=fold.val2_targets[:, keep_mask, :],
        val2_valid=fold.val2_valid[:, keep_mask],
        test_preds=fold.test_preds[:, keep_mask, :, :],
        test_targets=fold.test_targets[:, keep_mask, :],
        test_valid=fold.test_valid[:, keep_mask],
        msg_vol_test=fold.msg_vol_test,
        sigma_test=sig_t,
        sigma_cal=sig_c,
        cal_end_idx=fold.cal_end_idx,
        test_end_idx=fold.test_end_idx,
    )


def _load_model_folds(
    fold_dirs: Sequence[Path],
    *,
    data_root: Path | None = None,
    ticker_set: str = "paper",
    score_scale_mode: str = "none",
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
    panel_cache_dir: Path | None = None,
    panel_cache_pattern: str | None = None,
) -> list[FoldPredictions]:
    has_cache_src = data_root is not None or panel_cache_dir is not None or panel_cache_pattern is not None
    folds: list[FoldPredictions] = []
    for idx, fold_dir in enumerate(fold_dirs, start=1):
        val2_data = _load_prediction_bundle(fold_dir / "val2_predictions.pt")
        test_data = _load_prediction_bundle(fold_dir / "test_predictions.pt")

        val2_preds = _to_numpy(val2_data["preds"], dtype=np.float64)
        val2_targets = _to_numpy(val2_data["targets"], dtype=np.float64)
        val2_valid = (
            _to_numpy(val2_data["valid_mask"], dtype=bool)
            if val2_data.get("valid_mask") is not None
            else np.ones(val2_preds.shape[:2], dtype=bool)
        )

        test_preds = _to_numpy(test_data["preds"], dtype=np.float64)
        test_targets = _to_numpy(test_data["targets"], dtype=np.float64)
        test_valid = (
            _to_numpy(test_data["valid_mask"], dtype=bool)
            if test_data.get("valid_mask") is not None
            else np.ones(test_preds.shape[:2], dtype=bool)
        )

        val2_tvm = _extract_bundle_target_valid_mask(val2_data, val2_valid, val2_targets)
        test_tvm = _extract_bundle_target_valid_mask(test_data, test_valid, test_targets)
        val2_valid_eff = val2_valid & np.any(val2_tvm, axis=-1)
        test_valid_eff = test_valid & np.any(test_tvm, axis=-1)
        val2_targets = np.where(val2_tvm, val2_targets, np.nan)
        test_targets = np.where(test_tvm, test_targets, np.nan)

        msg_vol_raw = test_data.get("msg_vol", test_data.get("msg_vol_test"))
        msg_vol_test = (
            _to_numpy(msg_vol_raw, dtype=np.float64) if msg_vol_raw is not None else None
        )
        sigma_cal = _extract_bundle_sigma(val2_data, "sigma_cal")
        sigma_test = _extract_bundle_sigma(test_data, "sigma_test")
        cal_end_idx = _extract_bundle_end_idx(val2_data, int(val2_preds.shape[0]))
        test_end_idx = _extract_bundle_end_idx(test_data, int(test_preds.shape[0]))

        if has_cache_src and (cal_end_idx is None or test_end_idx is None):
            cache_fid = _infer_fold_id_for_cache(
                fold_dir, idx, data_root, ticker_set,
                panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
            )
            cache_path = _resolve_panel_cache_file(
                data_root, ticker_set, cache_fid,
                panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
            )
            if cache_path.is_file():
                try:
                    _, _, _, _, fw_use = _load_aligned_fold_panel(
                        data_root, ticker_set=ticker_set, fold_id=cache_fid,
                        t_val2=int(val2_preds.shape[0]), t_test=int(test_preds.shape[0]),
                        n_tickers=int(val2_preds.shape[1]), horizon=int(val2_preds.shape[2]),
                        fold_dir=fold_dir, anchor_cache=anchor_cache,
                        panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
                    )
                    cal_end_idx = np.asarray(fw_use.val2_end_idx[: int(val2_preds.shape[0])], dtype=np.int64)
                    test_end_idx = np.asarray(fw_use.test_end_idx[: int(test_preds.shape[0])], dtype=np.int64)
                except ValueError as exc:
                    log.debug("Could not align calendar end_idx for fold %d (%s): %s", idx, fold_dir, exc)

        needs_3d_sigma = (
            has_cache_src
            and str(score_scale_mode) == "sigma"
            and (
                sigma_cal is None
                or sigma_cal.ndim == 1
                or sigma_test is None
                or sigma_test.ndim == 1
            )
        )
        if needs_3d_sigma:
            cache_fid = _infer_fold_id_for_cache(
                fold_dir, idx, data_root, ticker_set,
                panel_cache_dir=panel_cache_dir, panel_cache_pattern=panel_cache_pattern,
            )
            rec_val2, rec_test = reconstruct_fold_anchor_gjr_sigma(
                data_root,
                ticker_set=ticker_set,
                fold_id=cache_fid,
                t_val2=int(val2_preds.shape[0]),
                t_test=int(test_preds.shape[0]),
                n_tickers=int(val2_preds.shape[1]),
                horizon=int(val2_preds.shape[2]),
                fold_dir=fold_dir,
                anchor_cache=anchor_cache,
                panel_cache_dir=panel_cache_dir,
                panel_cache_pattern=panel_cache_pattern,
            )
            if sigma_cal is None or sigma_cal.ndim == 1:
                sigma_cal = rec_val2
            if sigma_test is None or sigma_test.ndim == 1:
                sigma_test = rec_test

        folds.append(
            FoldPredictions(
                fold_id=idx,
                val2_preds=val2_preds,
                val2_targets=val2_targets,
                val2_valid=val2_valid_eff,
                test_preds=test_preds,
                test_targets=test_targets,
                test_valid=test_valid_eff,
                msg_vol_test=msg_vol_test,
                sigma_test=sigma_test,
                sigma_cal=sigma_cal,
                cal_end_idx=cal_end_idx,
                test_end_idx=test_end_idx,
            )
        )
    return folds


def _export_oos_losses_npz(
    output_path: Path,
    stitched: Mapping[str, np.ndarray],
    *,
    tickers: Sequence[str] | None,
    anchor_horizons: Sequence[int],
    alpha: float,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
) -> Path:
    taus = np.asarray([float(q) for q in quantiles], dtype=np.float64)
    _, cal_p, targets, vm, lc, uc, esc = _extract_stitched_arrays(stitched, taus, alpha)
    cubes = _loss_cubes(cal_p, targets, vm, lc, uc, esc, taus, alpha)
    t_oos, n_tickers, n_h = targets.shape
    act_hi = [int(h) - 1 for h in anchor_horizons if 1 <= int(h) <= n_h]
    if not act_hi:
        act_hi = list(range(n_h))
    vm_3d = np.broadcast_to(vm[:, :, None], (t_oos, n_tickers, n_h))
    crps_3d = np.where(vm_3d & np.isfinite(cubes["crps"]), cubes["crps"], np.nan)
    fz0_3d = np.where(vm_3d & np.isfinite(cubes["fz0"]), cubes["fz0"], np.nan)
    crps_sub = crps_3d[:, :, act_hi]
    fz0_sub = fz0_3d[:, :, act_hi]
    c_cnt = np.sum(np.isfinite(crps_sub), axis=2)
    f_cnt = np.sum(np.isfinite(fz0_sub), axis=2)
    crps_2d = np.where(c_cnt > 0, np.nansum(crps_sub, axis=2) / np.maximum(c_cnt, 1), np.nan)
    fz0_2d = np.where(f_cnt > 0, np.nansum(fz0_sub, axis=2) / np.maximum(f_cnt, 1), np.nan)
    t_arr = np.asarray(
        list(tickers) if (tickers is not None and len(tickers) == n_tickers) else [f"T{k}" for k in range(n_tickers)],
        dtype=str,
    )
    fids = np.asarray(stitched["fold_ids"], dtype=np.int64) if "fold_ids" in stitched else np.ones(t_oos, dtype=np.int64)
    fb = _derive_fold_boundaries(stitched, t_oos)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        oos_losses=crps_2d.astype(np.float64),
        crps_2d=crps_2d.astype(np.float64),
        fz0_2d=fz0_2d.astype(np.float64),
        crps_losses=crps_3d.astype(np.float64),
        fz0_losses=fz0_3d.astype(np.float64),
        valid_mask=vm.astype(bool),
        tickers=t_arr,
        ticker_order=t_arr,
        fold_ids=fids,
        fold_boundaries=np.asarray(fb if fb is not None else [0, t_oos], dtype=np.int64),
        anchor_horizons=np.asarray([hi + 1 for hi in act_hi], dtype=np.int64),
    )
    return out


def _parse_anchor_horizons(raw: str) -> tuple[int, ...]:
    horizons = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not horizons:
        raise ValueError("--anchor-horizons must specify at least one positive integer")
    return horizons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage 1 fold-isolated CQR+ACI OOS stitching and econometric evaluation.")
    parser.add_argument("--run-id", required=True, help="Run identifier for artifacts/runs/<run_id>/{summary.json,oos_report.json}.")
    parser.add_argument("--model-spec", nargs="+", action="extend", required=True, help="Model fold directories as NAME=FOLD1_DIR,FOLD2_DIR,FOLD3_DIR.")
    parser.add_argument("--reference-model", default=None, help="Primary reference model name for pairwise DM/GW tests.")
    parser.add_argument("--reference-models", nargs="*", default=None, help="Optional additional reference model names for multi-reference DM/GW suites.")
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"), help="Output root directory for run summaries.")
    parser.add_argument("--alpha", type=float, default=0.10, help="Two-sided miscoverage level (default: 0.10 -> beta=0.05 per tail).")
    parser.add_argument("--gamma", type=float, default=0.005, help="Online ACI step size (default: 0.005).")
    parser.add_argument("--aci-gamma-grid", default=None, help="Optional comma-separated ACI gamma grid (e.g. 0.0,0.002,0.005,0.01).")
    parser.add_argument("--window-size", type=int, default=250, help="Rolling conformal residual window size M (default: 250).")
    parser.add_argument("--calibration-mode", choices=("raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"), default="asymmetric_cqr_aci", help="Axis 4 calibration mode.")
    parser.add_argument("--score-scale-mode", choices=("none", "spread", "sigma"), default="none", help="Conformity score scale normalization.")
    parser.add_argument("--unified-cal-scale", choices=UNIFIED_CAL_SCALE_MODES, default="model_native", help="Scale source: model_native or ewma_shared.")
    parser.add_argument("--pool-shrink-lambda", type=float, default=0.0, help="Panel conformal quantile shrinkage lambda in [0, 1] (default: 0.0).")
    parser.add_argument("--non-overlapping-blocks", action="store_true", help="Thin conformal score buffer to non-overlapping stride-h blocks.")
    parser.add_argument("--tail-mode", choices=_TAIL_SHIFT_MODES, default="flat", help="Tail quantile shift rule (flat, proportional, endpoint_only, left_tail_smooth).")
    parser.add_argument("--hac-mode", choices=VALID_HAC_MODES, default="auto_nw94", help="HAC lag rule for DM/GW/Z2 (default: auto_nw94).")
    parser.add_argument("--no-hln-adjust", action="store_true", help="Disable Harvey-Leybourne-Newbold finite-sample DM scaling.")
    parser.add_argument(
        "--pareto-tail",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Diagnostic metadata toggle setting pareto_tail_enabled (default: --no-pareto-tail). "
            "Note: oos_pipeline always emits both flat-tail (cal_fz0*) and Pareto-tail (cal_fz0_pareto*) diagnostics."
        ),
    )
    parser.add_argument("--data-root", type=Path, default=None, help="Optional FNSPID data root for anchor_gjr_sigma or ewma_shared reconstruction.")
    parser.add_argument("--panel-cache-dir", type=Path, default=None, help="Optional directory override for panel cache .npz files (e.g. OOD caches).")
    parser.add_argument("--panel-cache-pattern", default=None, help="Optional format template for panel cache .npz paths ({ticker_set}, {fold_id}).")
    parser.add_argument("--ticker-set", default="paper", help="Stage 1 panel cache ticker_set name when --data-root is supplied.")
    parser.add_argument("--exclude-tickers", action="append", default=None, help="Tickers to exclude across all models (comma-separated or repeated, e.g. --exclude-tickers BSV).")
    parser.add_argument("--combination-mode", choices=VALID_COMBINATION_MODES, default="hommel", help="Non-overlapping p-value combination rule (default: hommel).")
    parser.add_argument("--export-oos-losses-npz", type=Path, default=None, help="Optional path to export reference-model [T, N] CRPS/FZ0 OOS loss NPZ for export_dataset_stats.py.")
    parser.add_argument("--mc-samples", type=int, default=2500, help="Monte-Carlo draws for non-overlapping CC/DQ tests.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Block bootstrap replications for Hansen MCS.")
    parser.add_argument("--anchor-horizons", default="1,5,10", help="Comma-separated 1-based anchor horizons (default: 1,5,10).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic PRNG seed for Monte-Carlo combination and MCS bootstrap.")
    return parser


def _eval_model_gamma_grid(
    folds: Sequence[FoldPredictions], gammas: Sequence[float], *, alpha: float, window_size: int,
    eff_sm: ScoreScaleMode, tail_mode: Any, pool_shrink_lambda: float, non_overlapping_blocks: bool,
    shared_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] | None,
) -> dict[str, Any]:
    by_fold: dict[str, dict[str, dict[str, float]]] = {}
    for fold in folds:
        sc, st = shared_by_fold[fold.fold_id] if (shared_by_fold is not None and fold.fold_id in shared_by_fold) else (fold.sigma_cal, fold.sigma_test)
        if eff_sm != "sigma":
            sc = st = None
        by_fold[f"fold_{fold.fold_id}"] = evaluate_aci_gamma_grid(
            fold.val2_preds, fold.val2_targets, fold.test_preds, fold.test_targets, gammas=gammas,
            quantiles=STAGE1_QUANTILES, alpha=alpha, window_size=window_size, valid_cal=fold.val2_valid,
            valid_test=fold.test_valid, score_scale_mode=eff_sm, scale_cal=sc, scale_test=st,
            tail_mode=tail_mode, pool_shrink_lambda=pool_shrink_lambda, non_overlapping_blocks=non_overlapping_blocks,
            cal_end_idx=fold.cal_end_idx, test_end_idx=fold.test_end_idx,
        )
    first_f = next(iter(by_fold.values()))
    agg: dict[str, Any] = {
        gk: {mk: float(np.mean([fg[gk][mk] for fg in by_fold.values()])) for mk in g_rec}
        for gk, g_rec in first_f.items()
    }
    agg["by_fold"] = by_fold
    return agg


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    summary_emitted = False
    try:
        model_specs: dict[str, list[Path]] = {}
        for spec in args.model_spec:
            name, fold_dirs = _parse_model_spec(spec)
            if name in model_specs:
                raise ValueError(f"Duplicate model name {name!r} in --model-spec")
            model_specs[name] = fold_dirs

        reference_model = str(args.reference_model).strip() if args.reference_model is not None else next(iter(model_specs.keys()))
        extra_refs = [p.strip() for raw in (args.reference_models or ()) for p in str(raw).split(",") if p.strip()]
        for ref in [reference_model, *extra_refs]:
            if ref not in model_specs:
                raise KeyError(f"Reference model {ref!r} not found in {list(model_specs.keys())}")

        anchor_horizons = _parse_anchor_horizons(args.anchor_horizons)
        excluded_tickers = _parse_exclude_tickers(args.exclude_tickers)
        exclude_set = set(excluded_tickers)
        has_cache_src = args.data_root is not None or args.panel_cache_dir is not None or args.panel_cache_pattern is not None
        if str(args.calibration_mode) not in CALIBRATION_MODES:
            raise ValueError(f"Unsupported --calibration-mode {args.calibration_mode!r}")
        if args.unified_cal_scale == "ewma_shared" and not has_cache_src:
            raise ValueError("--data-root (or --panel-cache-dir/--panel-cache-pattern) is required when --unified-cal-scale=ewma_shared")
        gamma_grid = tuple(float(x.strip()) for x in str(args.aci_gamma_grid).split(",") if x.strip()) if args.aci_gamma_grid else None

        anchor_cache: dict[tuple[Any, ...], Any] = {}
        stitched_by_model: dict[str, dict[str, np.ndarray]] = {}
        kept_tickers_by_model: dict[str, list[str] | None] = {}
        aci_grid_out: dict[str, Any] | None = {} if gamma_grid is not None else None
        for name, fold_dirs in model_specs.items():
            folds = _load_model_folds(
                fold_dirs, data_root=args.data_root, ticker_set=str(args.ticker_set),
                score_scale_mode=str(args.score_scale_mode), anchor_cache=anchor_cache,
                panel_cache_dir=args.panel_cache_dir, panel_cache_pattern=args.panel_cache_pattern,
            )
            shared_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
            if args.unified_cal_scale == "ewma_shared":
                shared_by_fold = {
                    fold.fold_id: reconstruct_fold_shared_ewma_scale(
                        args.data_root, ticker_set=str(args.ticker_set),
                        fold_id=_infer_fold_id_for_cache(
                            fdir, fold.fold_id, args.data_root, str(args.ticker_set),
                            panel_cache_dir=args.panel_cache_dir, panel_cache_pattern=args.panel_cache_pattern,
                        ),
                        t_val2=int(fold.val2_preds.shape[0]), t_test=int(fold.test_preds.shape[0]),
                        n_tickers=int(fold.val2_preds.shape[1]), horizon=int(fold.val2_preds.shape[2]),
                        fold_dir=fdir, anchor_cache=anchor_cache,
                        panel_cache_dir=args.panel_cache_dir, panel_cache_pattern=args.panel_cache_pattern,
                    )
                    for fold, fdir in zip(folds, fold_dirs, strict=True)
                }

            kept_tickers_model: list[str] | None = None
            if exclude_set or args.export_oos_losses_npz is not None:
                filtered_folds: list[FoldPredictions] = []
                for fold, fdir in zip(folds, fold_dirs, strict=True):
                    te_bundle = _load_prediction_bundle(fdir / "test_predictions.pt")
                    f_tickers = _extract_bundle_tickers(te_bundle)
                    if f_tickers is None:
                        va_bundle = _load_prediction_bundle(fdir / "val2_predictions.pt")
                        f_tickers = _extract_bundle_tickers(va_bundle)
                    if f_tickers is None and has_cache_src:
                        cache_fid = _infer_fold_id_for_cache(
                            fdir, fold.fold_id, args.data_root, str(args.ticker_set),
                            panel_cache_dir=args.panel_cache_dir, panel_cache_pattern=args.panel_cache_pattern,
                        )
                        f_tickers = _load_panel_tickers(
                            args.data_root, ticker_set=str(args.ticker_set), fold_id=cache_fid,
                            anchor_cache=anchor_cache,
                            panel_cache_dir=args.panel_cache_dir, panel_cache_pattern=args.panel_cache_pattern,
                        )
                    if exclude_set:
                        if f_tickers is None:
                            raise ValueError(
                                f"--exclude-tickers {list(excluded_tickers)} requires ticker metadata in "
                                f"prediction bundles or panel cache for model {name!r} fold {fold.fold_id}"
                            )
                        n_t = int(fold.test_preds.shape[1])
                        if len(f_tickers) != n_t:
                            raise ValueError(f"Ticker count {len(f_tickers)} != prediction N={n_t} for model {name!r} fold {fold.fold_id}")
                        keep_mask = np.asarray([t not in exclude_set for t in f_tickers], dtype=bool)
                        if not np.any(keep_mask):
                            raise ValueError(f"--exclude-tickers {list(excluded_tickers)} excluded all tickers for model {name!r}")
                        fold = _filter_fold_by_keep_mask(fold, keep_mask)
                        if shared_by_fold is not None and fold.fold_id in shared_by_fold:
                            sh_c, sh_t = shared_by_fold[fold.fold_id]
                            shared_by_fold[fold.fold_id] = (
                                sh_c[:, keep_mask, ...] if sh_c.ndim >= 2 else sh_c,
                                sh_t[:, keep_mask, ...] if sh_t.ndim >= 2 else sh_t,
                            )
                        f_kept = [t for t, km in zip(f_tickers, keep_mask.tolist(), strict=True) if km]
                    else:
                        f_kept = f_tickers if f_tickers is not None else []
                    if f_kept:
                        if kept_tickers_model is not None and kept_tickers_model != f_kept:
                            raise ValueError(f"Mismatched ticker order across folds for model {name!r}")
                        kept_tickers_model = f_kept
                    filtered_folds.append(fold)
                folds = filtered_folds
            kept_tickers_by_model[name] = kept_tickers_model

            stitched_by_model[name] = stitch_calibrated_oos_folds(
                folds, quantiles=STAGE1_QUANTILES, alpha=float(args.alpha), gamma=float(args.gamma),
                window_size=int(args.window_size), calibration_mode=args.calibration_mode,
                score_scale_mode=args.score_scale_mode, tail_mode=args.tail_mode,
                pool_shrink_lambda=float(args.pool_shrink_lambda), non_overlapping_blocks=bool(args.non_overlapping_blocks),
                unified_cal_scale=args.unified_cal_scale, shared_scale_by_fold=shared_by_fold,
            )
            if gamma_grid is not None and aci_grid_out is not None:
                eff_sm_val = str(np.asarray(stitched_by_model[name]["effective_score_scale_mode"]).item())
                eff_sm_lit: ScoreScaleMode = "sigma" if eff_sm_val == "sigma" else ("spread" if eff_sm_val == "spread" else "none")
                aci_grid_out[name] = _eval_model_gamma_grid(
                    folds, gamma_grid, alpha=float(args.alpha), window_size=int(args.window_size),
                    eff_sm=eff_sm_lit, tail_mode=args.tail_mode, pool_shrink_lambda=float(args.pool_shrink_lambda),
                    non_overlapping_blocks=bool(args.non_overlapping_blocks), shared_by_fold=shared_by_fold,
                )

        if args.export_oos_losses_npz is not None:
            exp_p = _export_oos_losses_npz(
                args.export_oos_losses_npz,
                stitched_by_model[reference_model],
                tickers=kept_tickers_by_model.get(reference_model),
                anchor_horizons=anchor_horizons,
                alpha=float(args.alpha),
                quantiles=STAGE1_QUANTILES,
            )
            log.info("Exported OOS loss NPZ for %s to %s", reference_model, exp_p)

        summary_emitted = True
        report, summary_path = run_oos_evaluation_and_emit_summary(
            args.run_id, stitched_by_model, reference_model=reference_model,
            reference_models=extra_refs or None, runs_dir=args.runs_dir, quantiles=STAGE1_QUANTILES,
            alpha=float(args.alpha), anchor_horizons=anchor_horizons, mc_samples=int(args.mc_samples),
            n_boot=int(args.n_boot), seed=int(args.seed), tail_mode=args.tail_mode,
            hac_mode=args.hac_mode, hln_adjust=not bool(args.no_hln_adjust), aci_gamma_grid=aci_grid_out,
            combination_mode=args.combination_mode, gamma=float(args.gamma), window_size=int(args.window_size),
            calibration_mode=str(args.calibration_mode), excluded_tickers=excluded_tickers,
            pareto_tail=bool(args.pareto_tail),
        )
        ref_metrics = report["models"][reference_model]
        log.info(
            "Stage 1 OOS evaluation complete: run_id=%s ref=%s cal_wql=%.5f cal_fz0=%.5f cal_coverage=%.4f summary=%s",
            args.run_id,
            reference_model,
            ref_metrics["cal_wql"],
            ref_metrics["cal_fz0"],
            ref_metrics["cal_coverage"],
            summary_path,
        )
        return 0
    except Exception as exc:
        if not summary_emitted:
            try:
                write_run_summary(
                    args.run_id,
                    {},
                    status=classify_exception_status(exc),
                    runs_dir=args.runs_dir,
                )
            except (OSError, ValueError, TypeError) as summary_exc:
                log.warning("Could not write failure summary.json: %s", summary_exc)
        log.exception("Stage 1 OOS evaluation failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
