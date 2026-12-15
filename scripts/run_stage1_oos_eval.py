"""CLI runner for Stage 1 OOS (2021-2023) stitched statistical evaluation."""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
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
from src.evaluation.econometric_tests import VALID_HAC_MODES
from src.evaluation.oos_pipeline import (
    FoldPredictions,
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


def _resolve_panel_cache_file(data_root: Path, ticker_set: str, fold_id: int) -> Path:
    canonical = stage1_panel_cache_path(Path(data_root), ticker_set, fold_id)
    if canonical.is_file():
        return canonical
    flat_alt = Path(data_root) / f"stage1_panel_{ticker_set.strip()}_fold{int(fold_id)}.npz"
    if flat_alt.is_file():
        return flat_alt
    return canonical


def _infer_fold_id_for_cache(fold_dir: Path, default_fold_id: int, data_root: Path, ticker_set: str) -> int:
    match = _FOLD_NAME_RE.search(fold_dir.name)
    if match is not None:
        parsed = int(match.group(1))
        if 1 <= parsed <= len(DEFAULT_FOLDS):
            cand = _resolve_panel_cache_file(data_root, ticker_set, parsed)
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
    data_root: Path, *, ticker_set: str, fold_id: int, t_val2: int, t_test: int,
    n_tickers: int, horizon: int, fold_dir: Path | None, anchor_cache: dict[tuple[Any, ...], Any] | None,
) -> tuple[Path, pd.DatetimeIndex, np.ndarray, np.ndarray, FourStageFoldWindows]:
    if fold_id < 1 or fold_id > len(DEFAULT_FOLDS):
        raise ValueError(f"Unsupported Stage 1 fold_id={fold_id}; expected 1..{len(DEFAULT_FOLDS)}")
    cache_path = _resolve_panel_cache_file(Path(data_root), ticker_set, fold_id)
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
    cands = ([hint_lb] if (hint_lb is not None and hint_lb >= 1) else []) + [lb for lb in (96, 60, 36, 20, 10, 5, 1) if lb != hint_lb]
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


def reconstruct_fold_anchor_gjr_sigma(
    data_root: Path, *, ticker_set: str, fold_id: int, t_val2: int, t_test: int,
    n_tickers: int, horizon: int, fold_dir: Path | None = None,
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact causal 3D ``[T_val2, N, H]`` & ``[T_test, N, H]`` ``anchor_gjr_sigma``."""
    resolved, calendar, endo_panel, is_tradable_panel, fw_use = _load_aligned_fold_panel(
        data_root, ticker_set=ticker_set, fold_id=fold_id, t_val2=t_val2, t_test=t_test,
        n_tickers=n_tickers, horizon=horizon, fold_dir=fold_dir, anchor_cache=anchor_cache,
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
    data_root: Path, *, ticker_set: str, fold_id: int, t_val2: int, t_test: int,
    n_tickers: int, horizon: int, fold_dir: Path | None = None,
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct shared causal EWMA ``sqrt(h)*sigma_EWMA`` scale ``[T_val2, N, H]`` & ``[T_test, N, H]``."""
    resolved, _, endo_panel, is_tradable_panel, fw_use = _load_aligned_fold_panel(
        data_root, ticker_set=ticker_set, fold_id=fold_id, t_val2=t_val2, t_test=t_test,
        n_tickers=n_tickers, horizon=horizon, fold_dir=fold_dir, anchor_cache=anchor_cache,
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


def _load_model_folds(
    fold_dirs: Sequence[Path],
    *,
    data_root: Path | None = None,
    ticker_set: str = "paper",
    score_scale_mode: str = "none",
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
) -> list[FoldPredictions]:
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

        msg_vol_raw = test_data.get("msg_vol", test_data.get("msg_vol_test"))
        msg_vol_test = (
            _to_numpy(msg_vol_raw, dtype=np.float64) if msg_vol_raw is not None else None
        )
        sigma_cal = _extract_bundle_sigma(val2_data, "sigma_cal")
        sigma_test = _extract_bundle_sigma(test_data, "sigma_test")

        needs_3d_sigma = (
            data_root is not None
            and str(score_scale_mode) == "sigma"
            and (
                sigma_cal is None
                or sigma_cal.ndim == 1
                or sigma_test is None
                or sigma_test.ndim == 1
            )
        )
        if needs_3d_sigma:
            assert data_root is not None
            cache_fid = _infer_fold_id_for_cache(fold_dir, idx, data_root, ticker_set)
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
                val2_valid=val2_valid,
                test_preds=test_preds,
                test_targets=test_targets,
                test_valid=test_valid,
                msg_vol_test=msg_vol_test,
                sigma_test=sigma_test,
                sigma_cal=sigma_cal,
            )
        )
    return folds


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
    parser.add_argument("--data-root", type=Path, default=None, help="Optional FNSPID data root for anchor_gjr_sigma or ewma_shared reconstruction.")
    parser.add_argument("--ticker-set", default="paper", help="Stage 1 panel cache ticker_set name when --data-root is supplied.")
    parser.add_argument("--mc-samples", type=int, default=500, help="Monte-Carlo draws for non-overlapping CC/DQ HMP tests.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Block bootstrap replications for Hansen MCS.")
    parser.add_argument("--anchor-horizons", default="1,5,10", help="Comma-separated 1-based anchor horizons (default: 1,5,10).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic PRNG seed for Monte-Carlo HMP and MCS bootstrap.")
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
        if str(args.calibration_mode) not in CALIBRATION_MODES:
            raise ValueError(f"Unsupported --calibration-mode {args.calibration_mode!r}")
        if args.unified_cal_scale == "ewma_shared" and args.data_root is None:
            raise ValueError("--data-root is required when --unified-cal-scale=ewma_shared")
        gamma_grid = tuple(float(x.strip()) for x in str(args.aci_gamma_grid).split(",") if x.strip()) if args.aci_gamma_grid else None

        anchor_cache: dict[tuple[Any, ...], Any] = {}
        stitched_by_model: dict[str, dict[str, np.ndarray]] = {}
        aci_grid_out: dict[str, Any] | None = {} if gamma_grid is not None else None
        for name, fold_dirs in model_specs.items():
            folds = _load_model_folds(
                fold_dirs, data_root=args.data_root, ticker_set=str(args.ticker_set),
                score_scale_mode=str(args.score_scale_mode), anchor_cache=anchor_cache,
            )
            shared_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
            if args.unified_cal_scale == "ewma_shared":
                assert args.data_root is not None
                shared_by_fold = {
                    fold.fold_id: reconstruct_fold_shared_ewma_scale(
                        args.data_root, ticker_set=str(args.ticker_set),
                        fold_id=_infer_fold_id_for_cache(fdir, fold.fold_id, args.data_root, str(args.ticker_set)),
                        t_val2=int(fold.val2_preds.shape[0]), t_test=int(fold.test_preds.shape[0]),
                        n_tickers=int(fold.val2_preds.shape[1]), horizon=int(fold.val2_preds.shape[2]),
                        fold_dir=fdir, anchor_cache=anchor_cache,
                    )
                    for fold, fdir in zip(folds, fold_dirs, strict=True)
                }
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

        summary_emitted = True
        report, summary_path = run_oos_evaluation_and_emit_summary(
            args.run_id, stitched_by_model, reference_model=reference_model,
            reference_models=extra_refs or None, runs_dir=args.runs_dir, quantiles=STAGE1_QUANTILES,
            alpha=float(args.alpha), anchor_horizons=anchor_horizons, mc_samples=int(args.mc_samples),
            n_boot=int(args.n_boot), seed=int(args.seed), tail_mode=args.tail_mode,
            hac_mode=args.hac_mode, hln_adjust=not bool(args.no_hln_adjust), aci_gamma_grid=aci_grid_out,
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
