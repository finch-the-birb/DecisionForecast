"""Offline zero-GPU diagnostic audit for Stage 1 CQR scale modes, ACI gammas, and tail shifts."""

from __future__ import annotations

import argparse
import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.selective_norm import (
    FrozenGJRAnchorPanel,
    precompute_frozen_gjr_anchor_panel,
)
from src.data.stage1_cache import load_stage1_panel_cache, stage1_panel_cache_path
from src.data.walk_forward import (
    DEFAULT_FOLDS,
    EMBARGO_BARS,
    stage1_walk_forward_splits,
)
from src.evaluation.asymmetric_cqr_aci import (
    _SCORE_SCALE_MODES,
    _TAIL_SHIFT_MODES,
    ScoreScaleMode,
    TailShiftMode,
)
from src.evaluation.econometric_tests import model_confidence_set
from src.evaluation.oos_pipeline import (
    FoldPredictions,
    _sanitize_json_tree,
    _write_json_atomic,
    stitch_calibrated_oos_folds,
)
from src.evaluation.stage1_scoring import evaluate_stage1_scores, winkler_interval_score
from src.models.quantile_losses import STAGE1_QUANTILES

log = logging.getLogger("audit_cqr_modes")

_FOLD_NAME_RE = re.compile(r"fold([1-9]\d*)", re.IGNORECASE)
_PREFERRED_MODEL_PREFIXES: tuple[str, ...] = (
    "gjr_garch_frozen",
    "timexer_m1",
    "itransformer_qr",
)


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


def _parse_anchor_horizons(raw: str) -> tuple[int, ...]:
    horizons = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not horizons:
        raise ValueError("--anchor-horizons must specify at least one positive integer")
    return horizons


def _resolve_panel_cache_file(data_root: Path, ticker_set: str, fold_id: int) -> Path:
    canonical = stage1_panel_cache_path(Path(data_root), ticker_set, fold_id)
    if canonical.is_file():
        return canonical
    flat_alt = Path(data_root) / f"stage1_panel_{ticker_set.strip()}_fold{int(fold_id)}.npz"
    if flat_alt.is_file():
        return flat_alt
    return canonical


def _infer_fold_id_for_cache(
    fold_dir: Path, default_fold_id: int, data_root: Path, ticker_set: str
) -> int:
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


def _reconstruct_fold_anchor_gjr_sigma(
    data_root: Path,
    *,
    ticker_set: str,
    fold_id: int,
    t_val2: int,
    t_test: int,
    n_tickers: int,
    horizon: int,
    fold_dir: Path | None = None,
    anchor_cache: dict[tuple[Any, ...], Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if fold_id < 1 or fold_id > len(DEFAULT_FOLDS):
        raise ValueError(
            f"Unsupported Stage 1 fold_id={fold_id}; expected 1..{len(DEFAULT_FOLDS)}"
        )
    cache_path = _resolve_panel_cache_file(Path(data_root), ticker_set, fold_id)
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Stage 1 panel cache not found at {cache_path} for reconstructing anchor_gjr_sigma"
        )

    resolved_cache_path = cache_path.resolve()
    slice_key = (
        "slice",
        str(resolved_cache_path),
        int(fold_id),
        int(t_val2),
        int(t_test),
        int(n_tickers),
        int(horizon),
    )
    if anchor_cache is not None and slice_key in anchor_cache:
        cached_pair = anchor_cache[slice_key]
        return cached_pair[0], cached_pair[1]

    panel_key = ("panel", str(resolved_cache_path))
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
        raise ValueError(
            f"Cached panel tickers N={endo_panel.shape[1]} in {cache_path} do not match prediction N={n_tickers}"
        )

    hint_lb, embargo = _read_optional_fold_split_hints(fold_dir)
    candidate_lbs: list[int] = []
    if hint_lb is not None and hint_lb >= 1:
        candidate_lbs.append(hint_lb)
    for lb in (96, 60, 36, 20, 10, 5, 1):
        if lb not in candidate_lbs:
            candidate_lbs.append(lb)

    selected_fw = None
    fallback_fw = None
    for lb in candidate_lbs:
        try:
            fw = stage1_walk_forward_splits(
                calendar,
                horizon=int(horizon),
                embargo=int(embargo),
                lookback=int(lb),
                folds=(DEFAULT_FOLDS[int(fold_id) - 1],),
            )[0]
        except ValueError:
            continue
        if int(fw.val2_end_idx.size) == int(t_val2) and int(fw.test_end_idx.size) == int(t_test):
            selected_fw = fw
            break
        if (
            fallback_fw is None
            and int(fw.val2_end_idx.size) >= int(t_val2)
            and int(fw.test_end_idx.size) >= int(t_test)
        ):
            fallback_fw = fw

    fw_use = selected_fw if selected_fw is not None else fallback_fw
    if fw_use is None:
        raise ValueError(
            f"Could not align fold {fold_id} splits in {cache_path} to T_val2={t_val2}, T_test={t_test}"
        )

    train_last = int(fw_use.train_end_idx.max())
    anchor_key = ("anchor", str(resolved_cache_path), int(fold_id), train_last, int(horizon))
    if anchor_cache is not None and anchor_key in anchor_cache:
        anchor_panel: FrozenGJRAnchorPanel = anchor_cache[anchor_key]
    else:
        train_mask = np.zeros(len(calendar), dtype=bool)
        train_mask[:train_last] = True
        anchor_panel = precompute_frozen_gjr_anchor_panel(
            endo_panel,
            is_tradable_panel,
            train_mask,
            horizon=int(horizon),
            quantiles=STAGE1_QUANTILES,
        )
        if anchor_cache is not None:
            anchor_cache[anchor_key] = anchor_panel

    val2_origins = fw_use.val2_end_idx[: int(t_val2)] - 1
    test_origins = fw_use.test_end_idx[: int(t_test)] - 1
    sigma_val2 = np.maximum(
        np.asarray(anchor_panel.anchor_gjr_sigma[val2_origins], dtype=np.float64),
        1e-6,
    )
    sigma_test = np.maximum(
        np.asarray(anchor_panel.anchor_gjr_sigma[test_origins], dtype=np.float64),
        1e-6,
    )
    if anchor_cache is not None:
        anchor_cache[slice_key] = (sigma_val2, sigma_test)
    return sigma_val2, sigma_test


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
            rec_val2, rec_test = _reconstruct_fold_anchor_gjr_sigma(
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


@dataclass(frozen=True)
class AuditConfigSpec:
    """One calibration cell in the CQR mode diagnostic grid."""

    label: str
    calibration_mode: Literal["raw", "static_split_cqr", "asymmetric_cqr_aci"]
    score_scale_mode: ScoreScaleMode
    gamma: float
    tail_mode: TailShiftMode


def _parse_csv_modes(raw: str) -> tuple[ScoreScaleMode, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--modes must specify at least one mode in {none,spread,sigma}")
    out: list[ScoreScaleMode] = []
    for item in items:
        if item not in _SCORE_SCALE_MODES:
            raise ValueError(
                f"Unsupported score_scale_mode {item!r} in --modes; expected {sorted(_SCORE_SCALE_MODES)}"
            )
        mode_typed = cast(ScoreScaleMode, item)
        if mode_typed not in out:
            out.append(mode_typed)
    return tuple(out)


def _parse_csv_gammas(raw: str) -> tuple[float, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--gammas must specify at least one non-negative float")
    out: list[float] = []
    for item in items:
        val = float(item)
        if val < 0.0 or not np.isfinite(val):
            raise ValueError(f"Each gamma in --gammas must be finite and >= 0, got {item!r}")
        if val not in out:
            out.append(val)
    return tuple(out)


def _parse_csv_tail_modes(raw: str) -> tuple[TailShiftMode, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(
            "--tail-modes must specify at least one tail mode in {flat,proportional,endpoint_only}"
        )
    out: list[TailShiftMode] = []
    for item in items:
        if item not in _TAIL_SHIFT_MODES:
            raise ValueError(
                f"Unsupported tail_mode {item!r} in --tail-modes; expected {sorted(_TAIL_SHIFT_MODES)}"
            )
        tm_typed = cast(TailShiftMode, item)
        if tm_typed not in out:
            out.append(tm_typed)
    return tuple(out)


def discover_model_specs(
    outputs_root: Path,
    *,
    ticker_set: str = "paper",
) -> dict[str, list[Path]]:
    """Auto-discover complete walk-forward fold directories under ``outputs_root``."""
    root = Path(outputs_root)
    if not root.is_dir():
        raise FileNotFoundError(f"--outputs-root directory does not exist: {root}")

    pattern = re.compile(
        rf"^(?P<base>.+)_{re.escape(ticker_set.strip())}_fold(?P<fold>[1-9]\d*)(?:_(?P<suffix>.+))?$"
    )
    grouped: dict[tuple[str, str], dict[int, Path]] = defaultdict(dict)
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if not ((child / "val2_predictions.pt").is_file() and (child / "test_predictions.pt").is_file()):
            continue
        m = pattern.match(child.name)
        if m is None:
            continue
        base = m.group("base")
        fold = int(m.group("fold"))
        suffix = m.group("suffix") or ""
        grouped[(base, suffix)][fold] = child

    if not grouped:
        raise ValueError(
            f"No prediction directories matching '*_{ticker_set}_fold*' found under {root}"
        )

    complete_3fold = {
        key: folds_map
        for key, folds_map in grouped.items()
        if {1, 2, 3}.issubset(folds_map.keys())
    }
    if complete_3fold:
        selected_groups = {
            key: [folds_map[1], folds_map[2], folds_map[3]]
            for key, folds_map in complete_3fold.items()
        }
    else:
        max_len = max(len(v) for v in grouped.values())
        selected_groups = {
            key: [folds_map[fid] for fid in sorted(folds_map.keys())]
            for key, folds_map in grouped.items()
            if len(folds_map) == max_len
        }

    suffixes_by_base: dict[str, list[str]] = defaultdict(list)
    for base, suffix in selected_groups:
        suffixes_by_base[base].append(suffix)

    def _sort_key(item: tuple[tuple[str, str], list[Path]]) -> tuple[int, str, str]:
        base, suffix = item[0]
        rank = len(_PREFERRED_MODEL_PREFIXES)
        for idx, pref in enumerate(_PREFERRED_MODEL_PREFIXES):
            if base == pref or base.startswith(pref + "_"):
                rank = idx
                break
        return (rank, base, suffix)

    discovered: dict[str, list[Path]] = {}
    for (base, suffix), fold_dirs in sorted(selected_groups.items(), key=_sort_key):
        if len(suffixes_by_base[base]) == 1 or not suffix:
            name = base
        else:
            name = f"{base}_{suffix}"
        discovered[name] = fold_dirs
    return discovered


def _can_reconstruct_all_folds(
    fold_dirs: Sequence[Path],
    data_root: Path | None,
    ticker_set: str,
) -> bool:
    if data_root is None or not Path(data_root).exists():
        return False
    for idx, fold_dir in enumerate(fold_dirs, start=1):
        fid = _infer_fold_id_for_cache(fold_dir, idx, Path(data_root), ticker_set)
        if not _resolve_panel_cache_file(Path(data_root), ticker_set, fid).is_file():
            return False
    return True


def _build_config_grid(
    *,
    modes: Sequence[ScoreScaleMode],
    gammas: Sequence[float],
    tail_modes: Sequence[TailShiftMode],
    calibration_mode: Literal["asymmetric_cqr_aci", "static_split_cqr"],
    include_raw: bool,
) -> list[AuditConfigSpec]:
    grid: list[AuditConfigSpec] = []
    if include_raw:
        grid.append(
            AuditConfigSpec(
                label="raw",
                calibration_mode="raw",
                score_scale_mode="none",
                gamma=0.0,
                tail_mode="flat",
            )
        )
    eff_gammas: Sequence[float] = (0.0,) if calibration_mode == "static_split_cqr" else gammas
    for mode in modes:
        for gamma in eff_gammas:
            for tail_mode in tail_modes:
                prefix = "split" if calibration_mode == "static_split_cqr" else "aci"
                label = f"{prefix}:{mode}:g={gamma:g}:{tail_mode}"
                grid.append(
                    AuditConfigSpec(
                        label=label,
                        calibration_mode=calibration_mode,
                        score_scale_mode=mode,
                        gamma=float(gamma),
                        tail_mode=tail_mode,
                    )
                )
    return grid


def _format_stitched_markdown(rows: Sequence[dict[str, Any]]) -> str:
    headers = (
        "model",
        "cal_config",
        "eff_scale",
        "coverage_h1",
        "cal_winkler_h1",
        "cal_winkler",
        "cal_crps",
        "cal_wql",
        "cal_fz0",
        "mcs_p_winkler_h1",
    )
    lines = [
        "### Stitched OOS CQR Audit Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", "---", "---"] + ["---:"] * 7) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['cal_config']} | {r['effective_score_scale_mode']} "
            f"| {r['coverage_h1']:.4f} | {r['cal_winkler_h1']:.5f} | {r['cal_winkler']:.5f} "
            f"| {r['cal_crps']:.5f} | {r['cal_wql']:.5f} | {r['cal_fz0']:.5f} "
            f"| {r['mcs_p_winkler_h1']:.4f} |"
        )
    return "\n".join(lines)


def _format_per_fold_markdown(rows: Sequence[dict[str, Any]]) -> str:
    headers = (
        "model",
        "cal_config",
        "fold",
        "coverage_h1",
        "cal_winkler_h1",
        "cal_winkler",
        "cal_crps",
        "cal_wql",
        "cal_fz0",
    )
    lines = [
        "### Per-Fold OOS Breakdown (Fold 1, 2, 3)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", "---", "---:"] + ["---:"] * 6) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['cal_config']} | Fold {int(r['fold'])} "
            f"| {r['coverage_h1']:.4f} | {r['cal_winkler_h1']:.5f} | {r['cal_winkler']:.5f} "
            f"| {r['cal_crps']:.5f} | {r['cal_wql']:.5f} | {r['cal_fz0']:.5f} |"
        )
    return "\n".join(lines)


def run_cqr_audit(
    model_specs: dict[str, list[Path]],
    *,
    data_root: Path | None = Path("Data/FNSPID"),
    data_root_explicit: bool = False,
    ticker_set: str = "paper",
    modes: Sequence[ScoreScaleMode] = ("none", "spread", "sigma"),
    gammas: Sequence[float] = (0.0, 0.005, 0.01),
    tail_modes: Sequence[TailShiftMode] = ("flat", "proportional", "endpoint_only"),
    calibration_mode: Literal["asymmetric_cqr_aci", "static_split_cqr"] = "asymmetric_cqr_aci",
    include_raw: bool = True,
    alpha: float = 0.10,
    window_size: int = 250,
    anchor_horizons: Sequence[int] = (1, 5, 10),
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run offline CQR mode audit across models, modes, gammas, and tail shift rules."""
    if not model_specs:
        raise ValueError("model_specs must be non-empty")

    horizons_with_h1 = tuple(dict.fromkeys([1, *(int(h) for h in anchor_horizons)]))
    anchor_cache: dict[tuple[Any, ...], Any] = {}
    folds_by_model: dict[str, list[FoldPredictions]] = {}
    want_sigma = "sigma" in modes

    for model_name, fold_dirs in model_specs.items():
        if want_sigma and data_root is not None:
            if data_root_explicit:
                use_root: Path | None = Path(data_root)
            else:
                use_root = (
                    Path(data_root)
                    if _can_reconstruct_all_folds(fold_dirs, data_root, ticker_set)
                    else None
                )
        else:
            use_root = None

        folds_by_model[model_name] = _load_model_folds(
            fold_dirs,
            data_root=use_root,
            ticker_set=ticker_set,
            score_scale_mode="sigma" if want_sigma else "none",
            anchor_cache=anchor_cache,
        )

    grid = _build_config_grid(
        modes=modes,
        gammas=gammas,
        tail_modes=tail_modes,
        calibration_mode=calibration_mode,
        include_raw=include_raw,
    )

    stitched_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    winkler_h1_by_entry: dict[tuple[str, str], np.ndarray] = {}
    valid_by_entry: dict[tuple[str, str], np.ndarray] = {}

    model_names = list(model_specs.keys())
    for cfg in grid:
        for model_name in model_names:
            folds = folds_by_model[model_name]
            stitched = stitch_calibrated_oos_folds(
                folds,
                quantiles=STAGE1_QUANTILES,
                alpha=alpha,
                gamma=cfg.gamma,
                window_size=window_size,
                calibration_mode=cfg.calibration_mode,
                score_scale_mode=cfg.score_scale_mode,
                tail_mode=cfg.tail_mode,
            )
            cal_preds = stitched["cal_preds"]
            targets = stitched["targets"]
            valid_mask = stitched["valid_mask"]
            fold_ids = stitched["fold_ids"]

            oos_scores = evaluate_stage1_scores(
                cal_preds,
                targets,
                quantiles=STAGE1_QUANTILES,
                alpha=alpha,
                anchor_horizons=horizons_with_h1,
                valid_mask=valid_mask,
            )
            w_h1_2d = winkler_interval_score(
                stitched["lower_cal"][:, :, 0],
                stitched["upper_cal"][:, :, 0],
                targets[:, :, 0],
                alpha=alpha,
            )
            winkler_h1_by_entry[(model_name, cfg.label)] = w_h1_2d
            valid_by_entry[(model_name, cfg.label)] = valid_mask & np.isfinite(w_h1_2d)

            eff_scale = str(np.asarray(stitched["effective_score_scale_mode"]).item())
            sigma_cal_present = bool(np.all(np.asarray(stitched["sigma_cal_present"], dtype=bool)))

            stitched_rows.append(
                {
                    "model": model_name,
                    "cal_config": cfg.label,
                    "calibration_mode": cfg.calibration_mode,
                    "score_scale_mode": cfg.score_scale_mode,
                    "effective_score_scale_mode": eff_scale,
                    "sigma_cal_present": sigma_cal_present,
                    "gamma": float(cfg.gamma),
                    "tail_mode": cfg.tail_mode,
                    "coverage_h1": float(oos_scores["coverage_h1"]),
                    "cal_coverage": float(oos_scores["coverage"]),
                    "cal_winkler_h1": float(oos_scores["winkler_h1"]),
                    "cal_winkler": float(oos_scores["winkler"]),
                    "cal_crps": float(oos_scores["crps"]),
                    "cal_wql": float(oos_scores["wql"]),
                    "cal_fz0": float(oos_scores["fz0"]),
                    "cal_fz0_clipped_rate": float(oos_scores["fz0_clipped_rate"]),
                    "mcs_p_winkler_h1": 1.0,
                    "mcs_p_winkler_h1_joint": 1.0,
                    "in_mcs_winkler_h1": True,
                }
            )

            for fid in sorted(int(x) for x in np.unique(fold_ids)):
                f_mask = fold_ids == fid
                fold_scores = evaluate_stage1_scores(
                    cal_preds[f_mask],
                    targets[f_mask],
                    quantiles=STAGE1_QUANTILES,
                    alpha=alpha,
                    anchor_horizons=horizons_with_h1,
                    valid_mask=valid_mask[f_mask],
                )
                per_fold_rows.append(
                    {
                        "model": model_name,
                        "cal_config": cfg.label,
                        "fold": int(fid),
                        "coverage_h1": float(fold_scores["coverage_h1"]),
                        "cal_winkler_h1": float(fold_scores["winkler_h1"]),
                        "cal_winkler": float(fold_scores["winkler"]),
                        "cal_crps": float(fold_scores["crps"]),
                        "cal_wql": float(fold_scores["wql"]),
                        "cal_fz0": float(fold_scores["fz0"]),
                        "cal_fz0_clipped_rate": float(fold_scores["fz0_clipped_rate"]),
                    }
                )

    # Joint mask across all entries for Hansen MCS on CAL Winkler h=1.
    first_vm = next(iter(valid_by_entry.values()))
    joint_valid = first_vm.copy()
    for vm in valid_by_entry.values():
        if vm.shape != joint_valid.shape:
            raise ValueError(
                f"Mismatched stitched OOS panel shapes across models: {vm.shape} vs {joint_valid.shape}"
            )
        joint_valid &= vm
    keep_days = np.any(joint_valid, axis=1)
    if not np.any(keep_days):
        raise ValueError("No valid days shared across audited configurations for Winkler h=1 MCS")

    joint_losses: dict[str, np.ndarray] = {}
    for (m_name, cfg_lbl), w_mat in winkler_h1_by_entry.items():
        joint_key = f"{m_name}|{cfg_lbl}"
        joint_losses[joint_key] = np.where(
            joint_valid[keep_days],
            w_mat[keep_days],
            np.nan,
        )
    mcs_joint = model_confidence_set(
        joint_losses,
        alpha=alpha,
        horizon=1,
        n_boot=n_boot,
        block_len=10,
        seed=seed + 1,
    )
    joint_p = {str(k): float(v) for k, v in mcs_joint["p_values_by_name"].items()}
    joint_mcs_set = {str(x) for x in mcs_joint["mcs_names"]}

    mcs_by_config: dict[str, dict[str, Any]] = {}
    if len(model_names) >= 2:
        for cfg in grid:
            cfg_losses = {
                m_name: np.where(
                    joint_valid[keep_days],
                    winkler_h1_by_entry[(m_name, cfg.label)][keep_days],
                    np.nan,
                )
                for m_name in model_names
            }
            mcs_cfg = model_confidence_set(
                cfg_losses,
                alpha=alpha,
                horizon=1,
                n_boot=n_boot,
                block_len=10,
                seed=seed + 1,
            )
            mcs_by_config[cfg.label] = {
                "mcs_names": list(mcs_cfg["mcs_names"]),
                "p_values_by_name": {
                    str(k): float(v) for k, v in mcs_cfg["p_values_by_name"].items()
                },
            }

    for row in stitched_rows:
        m_name = str(row["model"])
        cfg_lbl = str(row["cal_config"])
        j_key = f"{m_name}|{cfg_lbl}"
        row["mcs_p_winkler_h1_joint"] = joint_p[j_key]
        if len(model_names) >= 2:
            cfg_entry = mcs_by_config[cfg_lbl]
            row["mcs_p_winkler_h1"] = float(cfg_entry["p_values_by_name"][m_name])
            row["in_mcs_winkler_h1"] = bool(m_name in cfg_entry["mcs_names"])
        else:
            row["mcs_p_winkler_h1"] = joint_p[j_key]
            row["in_mcs_winkler_h1"] = bool(j_key in joint_mcs_set)

    return {
        "config": {
            "models": model_names,
            "ticker_set": ticker_set,
            "modes": list(modes),
            "gammas": [float(g) for g in gammas],
            "tail_modes": list(tail_modes),
            "calibration_mode": calibration_mode,
            "include_raw": bool(include_raw),
            "alpha": float(alpha),
            "window_size": int(window_size),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "n_oos_days": int(first_vm.shape[0]),
        },
        "stitched_rows": stitched_rows,
        "per_fold_rows": per_fold_rows,
        "mcs_winkler_h1": {
            "by_config": mcs_by_config,
            "joint": {
                "mcs_names": list(mcs_joint["mcs_names"]),
                "p_values_by_name": joint_p,
            },
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline zero-GPU audit of Stage 1 CQR modes (none/spread/sigma), ACI gammas, and tail shifts."
    )
    parser.add_argument(
        "--model-spec",
        nargs="+",
        action="extend",
        default=[],
        help="Repeatable NAME=FOLD1_DIR,FOLD2_DIR,FOLD3_DIR specifications.",
    )
    parser.add_argument(
        "--auto-discover",
        action="store_true",
        default=False,
        help="Auto-discover complete walk-forward model fold directories under --outputs-root.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs/stage1_matrix"),
        help="Root directory for auto-discovering model fold outputs (default: outputs/stage1_matrix).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional FNSPID root (default: Data/FNSPID if present) to reconstruct 3D anchor_gjr_sigma once per fold.",
    )
    parser.add_argument(
        "--ticker-set",
        default="paper",
        help="Stage 1 panel cache ticker_set (default: paper).",
    )
    parser.add_argument(
        "--modes",
        default="none,spread,sigma",
        help="Comma-separated score_scale_mode values (default: none,spread,sigma).",
    )
    parser.add_argument(
        "--gammas",
        default="0.0,0.005,0.01",
        help="Comma-separated ACI gamma values (default: 0.0,0.005,0.01).",
    )
    parser.add_argument(
        "--tail-modes",
        default="flat,proportional,endpoint_only",
        help="Comma-separated tail_mode values (default: flat,proportional,endpoint_only).",
    )
    parser.add_argument(
        "--calibration-mode",
        choices=("asymmetric_cqr_aci", "static_split_cqr"),
        default="asymmetric_cqr_aci",
        help="Panel CQR mode family (default: asymmetric_cqr_aci).",
    )
    parser.add_argument(
        "--include-raw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include raw uncalibrated baseline row per model (default: true).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Two-sided miscoverage level (default: 0.10).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=250,
        help="Rolling conformal residual window size M (default: 250).",
    )
    parser.add_argument(
        "--anchor-horizons",
        default="1,5,10",
        help="Comma-separated 1-based anchor horizons (default: 1,5,10).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Block bootstrap replications for CAL Winkler h=1 MCS (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for MCS block bootstrap (default: 0).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full audit JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        model_specs: dict[str, list[Path]] = {}
        if args.model_spec:
            for spec in args.model_spec:
                name, fold_dirs = _parse_model_spec(spec)
                if name in model_specs:
                    raise ValueError(f"Duplicate model name {name!r} in --model-spec")
                model_specs[name] = fold_dirs
        if args.auto_discover or not model_specs:
            discovered = discover_model_specs(
                args.outputs_root,
                ticker_set=str(args.ticker_set),
            )
            for name, fold_dirs in discovered.items():
                model_specs.setdefault(name, fold_dirs)

        modes = _parse_csv_modes(args.modes)
        gammas = _parse_csv_gammas(args.gammas)
        tail_modes = _parse_csv_tail_modes(args.tail_modes)
        anchor_horizons = _parse_anchor_horizons(args.anchor_horizons)

        data_root_explicit = args.data_root is not None
        resolved_data_root = args.data_root if data_root_explicit else Path("Data/FNSPID")

        audit_payload = run_cqr_audit(
            model_specs,
            data_root=resolved_data_root,
            data_root_explicit=data_root_explicit,
            ticker_set=str(args.ticker_set),
            modes=modes,
            gammas=gammas,
            tail_modes=tail_modes,
            calibration_mode=args.calibration_mode,
            include_raw=bool(args.include_raw),
            alpha=float(args.alpha),
            window_size=int(args.window_size),
            anchor_horizons=anchor_horizons,
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )

        print(_format_stitched_markdown(audit_payload["stitched_rows"]))
        print()
        print(_format_per_fold_markdown(audit_payload["per_fold_rows"]))

        if args.output_json is not None:
            clean_payload, _ = _sanitize_json_tree(audit_payload)
            _write_json_atomic(Path(args.output_json), clean_payload)
            log.info("Wrote CQR audit JSON report to %s", args.output_json)

        return 0
    except Exception:
        log.exception("CQR mode audit failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
