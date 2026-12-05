"""Stage 1 out-of-sample (2021-2023) stitched statistical evaluation pipeline.

Grounded in:
- [Articles/text/Диплом_v2.md | Section 5.1.2 & 5.2.1-5.2.3] (Expanding Walk-Forward OOS
  2021-2023 stitching, fold-isolated M=250 warmup, exact/MC non-overlapping Wilson HMP,
  left-tail Z2, panel DM/GW NW-HAC, Holm-Bonferroni, Hansen MCS)
- [Articles/text/Драфт_отчета_v6.md | Section 4.1-4.4] (Separate left/right tails,
  L_FZ0/WQL/Winkler/CRPS scoring, block_len=max(h, 10))
- [.agent/skills/05-remote-experiments/references/metrics-contract.md] (Minimal Envelope Schema)
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.evaluation.asymmetric_cqr_aci import (
    _TAIL_SHIFT_MODES,
    CALIBRATION_MODES,
    ScoreScaleMode,
    TailShiftMode,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_raw_passthrough,
    calibrate_panel_static_split_cqr,
)
from src.evaluation.econometric_tests import (
    acerbi_szekely_z2,
    holm_bonferroni,
    model_confidence_set,
    non_overlapping_hmp_test,
    panel_diebold_mariano,
    panel_giacomini_white,
)
from src.evaluation.stage1_scoring import (
    evaluate_stage1_scores,
    patton_fz0_loss,
    trapezoidal_crps,
    trapezoidal_es,
    winkler_interval_score,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.utils.run_summary import classify_exception_status, write_run_summary

_COMPARISON_METRICS: tuple[str, ...] = ("fz0", "wql", "winkler", "crps")
_PASS_RATE_ALPHA: float = 0.05


def _validate_fold_sigma_shape(
    sigma: np.ndarray,
    *,
    t_len: int,
    n_assets: int,
    n_horizons: int,
    name: str,
) -> None:
    sg = np.asarray(sigma)
    allowed = (
        (t_len,),
        (t_len, n_assets),
        (t_len, n_assets, n_horizons),
    )
    if sg.shape not in allowed:
        raise ValueError(
            f"{name} must have shape {(t_len,)}, {(t_len, n_assets)}, or {(t_len, n_assets, n_horizons)}, got {sg.shape}"
        )


def _reduce_sigma_to_1d(
    sigma: np.ndarray,
    valid_mask: np.ndarray,
    *,
    name: str = "sigma",
) -> np.ndarray:
    """Reduce 1D ``[T]``, 2D ``[T, N]``, or 3D ``[T, N, H]`` volatility to 1D ``[T]`` GW instrument."""
    arr = np.asarray(sigma, dtype=np.float64)
    vm = np.asarray(valid_mask, dtype=bool)
    t_len, n_tickers = vm.shape
    if arr.ndim == 1:
        if arr.shape != (t_len,):
            raise ValueError(f"{name} must have shape ({t_len},), got {arr.shape}")
        return arr
    if arr.ndim == 2:
        if arr.shape != (t_len, n_tickers):
            raise ValueError(
                f"{name} must have shape {(t_len, n_tickers)}, got {arr.shape}"
            )
        panel_2d = arr
    elif arr.ndim == 3:
        if arr.shape[:2] != (t_len, n_tickers) or arr.shape[2] < 1:
            raise ValueError(
                f"{name} must have leading shape {(t_len, n_tickers)} and H>=1, got {arr.shape}"
            )
        panel_2d = arr[:, :, 0]
    else:
        raise ValueError(f"{name} must be 1D, 2D, or 3D, got shape {arr.shape}")

    finite_valid = vm & np.isfinite(panel_2d)
    counts = np.sum(finite_valid, axis=1)
    sums = np.sum(np.where(finite_valid, panel_2d, 0.0), axis=1)

    finite_any = np.isfinite(panel_2d)
    any_counts = np.sum(finite_any, axis=1)
    fallback = np.where(
        any_counts > 0,
        np.sum(np.where(finite_any, panel_2d, 0.0), axis=1) / np.maximum(any_counts, 1),
        0.0,
    )
    return np.asarray(
        np.where(counts > 0, sums / np.maximum(counts, 1), fallback),
        dtype=np.float64,
    )


@dataclass(frozen=True)
class FoldPredictions:
    """Validation-2 and Test predictions for one walk-forward fold."""

    fold_id: int
    val2_preds: np.ndarray  # [T_val2, N, H, Q]
    val2_targets: np.ndarray  # [T_val2, N, H]
    val2_valid: np.ndarray  # [T_val2, N]
    test_preds: np.ndarray  # [T_test, N, H, Q]
    test_targets: np.ndarray  # [T_test, N, H]
    test_valid: np.ndarray  # [T_test, N]
    msg_vol_test: np.ndarray | None = None  # [T_test]
    sigma_test: np.ndarray | None = None  # [T_test] | [T_test, N] | [T_test, N, H]
    sigma_cal: np.ndarray | None = None  # [T_val2] | [T_val2, N] | [T_val2, N, H]

    def __post_init__(self) -> None:
        if int(self.fold_id) < 1:
            raise ValueError(f"fold_id must be >= 1, got {self.fold_id}")
        vp = np.asarray(self.val2_preds)
        vt = np.asarray(self.val2_targets)
        vv = np.asarray(self.val2_valid)
        tp = np.asarray(self.test_preds)
        tt = np.asarray(self.test_targets)
        tv = np.asarray(self.test_valid)

        if vp.ndim != 4:
            raise ValueError(f"val2_preds must be 4D [T_val2, N, H, Q], got {vp.shape}")
        if tp.ndim != 4:
            raise ValueError(f"test_preds must be 4D [T_test, N, H, Q], got {tp.shape}")

        t_val2, n_assets, n_horizons, n_q = vp.shape
        t_test, n_assets_t, n_horizons_t, n_q_t = tp.shape
        if (n_assets, n_horizons, n_q) != (n_assets_t, n_horizons_t, n_q_t):
            raise ValueError(
                f"Mismatched panel dims between val2_preds {vp.shape} and test_preds {tp.shape}"
            )
        if vt.shape != (t_val2, n_assets, n_horizons):
            raise ValueError(
                f"val2_targets must have shape {(t_val2, n_assets, n_horizons)}, got {vt.shape}"
            )
        if vv.shape != (t_val2, n_assets):
            raise ValueError(
                f"val2_valid must have shape {(t_val2, n_assets)}, got {vv.shape}"
            )
        if tt.shape != (t_test, n_assets, n_horizons):
            raise ValueError(
                f"test_targets must have shape {(t_test, n_assets, n_horizons)}, got {tt.shape}"
            )
        if tv.shape != (t_test, n_assets):
            raise ValueError(
                f"test_valid must have shape {(t_test, n_assets)}, got {tv.shape}"
            )
        if self.msg_vol_test is not None:
            mv = np.asarray(self.msg_vol_test)
            if mv.shape != (t_test,):
                raise ValueError(
                    f"msg_vol_test must have shape ({t_test},), got {mv.shape}"
                )
        if self.sigma_test is not None:
            _validate_fold_sigma_shape(
                self.sigma_test,
                t_len=t_test,
                n_assets=n_assets,
                n_horizons=n_horizons,
                name="sigma_test",
            )
        if self.sigma_cal is not None:
            _validate_fold_sigma_shape(
                self.sigma_cal,
                t_len=t_val2,
                n_assets=n_assets,
                n_horizons=n_horizons,
                name="sigma_cal",
            )


def _validate_quantiles(quantiles: Sequence[float]) -> np.ndarray:
    taus = np.asarray([float(q) for q in quantiles], dtype=np.float64)
    if taus.ndim != 1 or taus.size == 0:
        raise ValueError("quantiles must be a non-empty 1D sequence")
    if np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError(f"All quantiles must lie in (0, 1), got {taus.tolist()}")
    if taus.size > 1 and np.any(np.diff(taus) <= 0.0):
        raise ValueError(f"Quantiles must be strictly increasing, got {taus.tolist()}")
    return taus


def _find_quantile_index(taus: np.ndarray, target_tau: float) -> int:
    diffs = np.abs(taus - float(target_tau))
    idx = int(np.argmin(diffs))
    if diffs[idx] > 1e-6:
        raise ValueError(f"Target quantile {target_tau} not found in {taus.tolist()}")
    return idx


def stitch_calibrated_oos_folds(
    folds: Sequence[FoldPredictions],
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window_size: int = 250,
    calibration_mode: Literal[
        "raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"
    ] = "asymmetric_cqr_aci",
    score_scale_mode: ScoreScaleMode = "none",
    tail_mode: TailShiftMode = "flat",
) -> dict[str, np.ndarray]:
    """Calibrate each fold isolated on its own Val-2 split and stitch Test trajectories chronologically."""
    if not folds:
        raise ValueError("folds must be a non-empty sequence")
    if calibration_mode not in CALIBRATION_MODES:
        raise ValueError(
            f"Unsupported calibration_mode {calibration_mode!r}; expected one of {sorted(CALIBRATION_MODES)}"
        )
    if score_scale_mode not in ("none", "spread", "sigma"):
        raise ValueError(
            f"Unsupported score_scale_mode {score_scale_mode!r}; expected one of ['none', 'sigma', 'spread']"
        )
    if tail_mode not in _TAIL_SHIFT_MODES:
        raise ValueError(
            f"Unsupported tail_mode {tail_mode!r}; expected one of {sorted(_TAIL_SHIFT_MODES)}"
        )

    taus = _validate_quantiles(quantiles)
    ordered_folds = sorted(folds, key=lambda f: int(f.fold_id))

    seen_ids: set[int] = set()
    ref_shape: tuple[int, int, int] | None = None
    has_msg_vol: list[bool] = []
    has_sigma: list[bool] = []
    has_sigma_cal: list[bool] = []
    fold_eff_modes: list[ScoreScaleMode] = []

    raw_preds_parts: list[np.ndarray] = []
    cal_preds_parts: list[np.ndarray] = []
    targets_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    lower_parts: list[np.ndarray] = []
    upper_parts: list[np.ndarray] = []
    es_cal_parts: list[np.ndarray] = []
    eta_left_parts: list[np.ndarray] = []
    eta_right_parts: list[np.ndarray] = []
    alpha_left_parts: list[np.ndarray] = []
    alpha_right_parts: list[np.ndarray] = []
    fold_id_parts: list[np.ndarray] = []
    msg_vol_parts: list[np.ndarray] = []
    sigma_parts: list[np.ndarray] = []

    for fold in ordered_folds:
        fid = int(fold.fold_id)
        if fid in seen_ids:
            raise ValueError(f"Duplicate fold_id {fid} in folds")
        seen_ids.add(fid)

        test_preds = np.asarray(fold.test_preds, dtype=np.float64)
        test_targets = np.asarray(fold.test_targets, dtype=np.float64)
        test_valid = np.asarray(fold.test_valid, dtype=bool)
        val2_preds = np.asarray(fold.val2_preds, dtype=np.float64)
        val2_targets = np.asarray(fold.val2_targets, dtype=np.float64)
        val2_valid = np.asarray(fold.val2_valid, dtype=bool)

        panel_dims = test_preds.shape[1:]
        if panel_dims[2] != taus.size:
            raise ValueError(
                f"Fold {fid} quantile dim {panel_dims[2]} does not match len(quantiles)={taus.size}"
            )
        if ref_shape is None:
            ref_shape = panel_dims
        elif panel_dims != ref_shape:
            raise ValueError(
                f"Fold {fid} dims (N, H, Q)={panel_dims} do not match fold 1 dims {ref_shape}"
            )

        has_sigma_cal.append(fold.sigma_cal is not None)
        # Strictly fold-isolated Val-2 -> Test Axis 4 calibration (zero cross-fold leakage).
        if calibration_mode == "raw":
            fold_eff_modes.append("none")
            cal_res = calibrate_panel_raw_passthrough(
                test_preds,
                test_targets,
                quantiles=taus.tolist(),
                alpha=alpha,
                test_valid_mask=test_valid,
            )
        elif calibration_mode == "static_split_cqr":
            can_use_sigma = (
                score_scale_mode == "sigma"
                and fold.sigma_cal is not None
                and fold.sigma_test is not None
            )
            effective_scale_mode: ScoreScaleMode = (
                "spread"
                if (score_scale_mode == "sigma" and not can_use_sigma)
                else score_scale_mode
            )
            fold_eff_modes.append(effective_scale_mode)
            scale_cal_fold = (
                fold.sigma_cal
                if (effective_scale_mode == "sigma" and fold.sigma_cal is not None)
                else None
            )
            scale_test_fold = (
                fold.sigma_test
                if (effective_scale_mode == "sigma" and fold.sigma_test is not None)
                else None
            )
            cal_res = calibrate_panel_static_split_cqr(
                val2_preds,
                val2_targets,
                test_preds,
                test_targets,
                quantiles=taus.tolist(),
                alpha=alpha,
                val_valid_mask=val2_valid,
                test_valid_mask=test_valid,
                score_scale_mode=effective_scale_mode,
                scale_cal=scale_cal_fold,
                scale_test=scale_test_fold,
                tail_mode=tail_mode,
            )
        else:
            requested_scale_mode: ScoreScaleMode = (
                "spread"
                if (calibration_mode == "vol_scaled_cqr_aci" and score_scale_mode == "none")
                else score_scale_mode
            )
            can_use_sigma = (
                requested_scale_mode == "sigma"
                and fold.sigma_cal is not None
                and fold.sigma_test is not None
            )
            effective_scale_mode = (
                "spread"
                if (requested_scale_mode == "sigma" and not can_use_sigma)
                else requested_scale_mode
            )
            fold_eff_modes.append(effective_scale_mode)
            scale_cal_fold = (
                fold.sigma_cal
                if (effective_scale_mode == "sigma" and fold.sigma_cal is not None)
                else None
            )
            scale_test_fold = (
                fold.sigma_test
                if (effective_scale_mode == "sigma" and fold.sigma_test is not None)
                else None
            )
            cal_res = calibrate_panel_asymmetric_cqr_aci(
                val2_preds,
                val2_targets,
                test_preds,
                test_targets,
                quantiles=taus.tolist(),
                alpha=alpha,
                gamma=gamma,
                window_size=window_size,
                valid_cal=val2_valid,
                valid_test=test_valid,
                score_scale_mode=effective_scale_mode,
                scale_cal=scale_cal_fold,
                scale_test=scale_test_fold,
                tail_mode=tail_mode,
            )
        assert cal_res.quantiles_cal is not None
        assert cal_res.es_cal is not None

        t_test = int(test_preds.shape[0])
        raw_preds_parts.append(test_preds)
        cal_preds_parts.append(np.asarray(cal_res.quantiles_cal, dtype=np.float64))
        targets_parts.append(test_targets)
        valid_parts.append(test_valid)
        lower_parts.append(np.asarray(cal_res.lower_cal, dtype=np.float64))
        upper_parts.append(np.asarray(cal_res.upper_cal, dtype=np.float64))
        es_cal_parts.append(np.asarray(cal_res.es_cal, dtype=np.float64))
        eta_left_parts.append(np.asarray(cal_res.eta_left, dtype=np.float64))
        eta_right_parts.append(np.asarray(cal_res.eta_right, dtype=np.float64))
        alpha_left_parts.append(np.asarray(cal_res.alpha_left_traj, dtype=np.float64))
        alpha_right_parts.append(np.asarray(cal_res.alpha_right_traj, dtype=np.float64))
        fold_id_parts.append(np.full(t_test, fid, dtype=np.int64))

        has_msg_vol.append(fold.msg_vol_test is not None)
        if fold.msg_vol_test is not None:
            msg_vol_parts.append(np.asarray(fold.msg_vol_test, dtype=np.float64))

        has_sigma.append(fold.sigma_test is not None)
        if fold.sigma_test is not None:
            sigma_parts.append(
                _reduce_sigma_to_1d(fold.sigma_test, test_valid, name="sigma_test")
            )

    if any(has_msg_vol) and not all(has_msg_vol):
        raise ValueError("msg_vol_test must be provided for either all folds or none")
    if any(has_sigma) and not all(has_sigma):
        raise ValueError("sigma_test must be provided for either all folds or none")

    resolved_eff_mode = (
        fold_eff_modes[0]
        if fold_eff_modes and len(set(fold_eff_modes)) == 1
        else ("spread" if "spread" in fold_eff_modes else score_scale_mode)
    )
    stitched: dict[str, np.ndarray] = {
        "raw_preds": np.concatenate(raw_preds_parts, axis=0),
        "cal_preds": np.concatenate(cal_preds_parts, axis=0),
        "targets": np.concatenate(targets_parts, axis=0),
        "valid_mask": np.concatenate(valid_parts, axis=0),
        "lower_cal": np.concatenate(lower_parts, axis=0),
        "upper_cal": np.concatenate(upper_parts, axis=0),
        "es_cal": np.concatenate(es_cal_parts, axis=0),
        "eta_left": np.concatenate(eta_left_parts, axis=0),
        "eta_right": np.concatenate(eta_right_parts, axis=0),
        "alpha_left_traj": np.concatenate(alpha_left_parts, axis=0),
        "alpha_right_traj": np.concatenate(alpha_right_parts, axis=0),
        "fold_ids": np.concatenate(fold_id_parts, axis=0),
        "effective_score_scale_mode": np.asarray(resolved_eff_mode),
        "sigma_cal_present": np.asarray(bool(all(has_sigma_cal)), dtype=bool),
        "tail_mode": np.asarray(str(tail_mode)),
    }
    if msg_vol_parts:
        stitched["msg_vol"] = np.concatenate(msg_vol_parts, axis=0)
    if sigma_parts:
        stitched["sigma"] = np.concatenate(sigma_parts, axis=0)
    return stitched


def _extract_stitched_arrays(
    stitched: Mapping[str, np.ndarray],
    taus: np.ndarray,
    alpha: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    for req_key in ("raw_preds", "cal_preds", "targets"):
        if req_key not in stitched:
            raise KeyError(f"stitched mapping missing required key {req_key!r}")

    raw_preds = np.asarray(stitched["raw_preds"], dtype=np.float64)
    cal_preds = np.asarray(stitched["cal_preds"], dtype=np.float64)
    targets = np.asarray(stitched["targets"], dtype=np.float64)

    if raw_preds.ndim != 4 or cal_preds.shape != raw_preds.shape:
        raise ValueError(
            f"raw_preds {raw_preds.shape} and cal_preds {cal_preds.shape} must have identical 4D shape [T, N, H, Q]"
        )
    if raw_preds.shape[-1] != taus.size:
        raise ValueError(
            f"Quantile dim {raw_preds.shape[-1]} does not match len(quantiles)={taus.size}"
        )
    if targets.shape != raw_preds.shape[:3]:
        raise ValueError(
            f"targets must have shape {raw_preds.shape[:3]}, got {targets.shape}"
        )

    t_oos, n_tickers, n_horizons, _ = raw_preds.shape
    if "valid_mask" in stitched:
        valid_mask = np.asarray(stitched["valid_mask"], dtype=bool)
        if valid_mask.shape != (t_oos, n_tickers):
            raise ValueError(
                f"valid_mask must have shape {(t_oos, n_tickers)}, got {valid_mask.shape}"
            )
    else:
        valid_mask = np.ones((t_oos, n_tickers), dtype=bool)

    beta = 0.5 * float(alpha)
    low_idx = _find_quantile_index(taus, beta)
    high_idx = _find_quantile_index(taus, 1.0 - beta)

    if "lower_cal" in stitched:
        lower_cal = np.asarray(stitched["lower_cal"], dtype=np.float64)
        if lower_cal.shape != (t_oos, n_tickers, n_horizons):
            raise ValueError(
                f"lower_cal must have shape {(t_oos, n_tickers, n_horizons)}, got {lower_cal.shape}"
            )
    else:
        lower_cal = cal_preds[..., low_idx]

    if "upper_cal" in stitched:
        upper_cal = np.asarray(stitched["upper_cal"], dtype=np.float64)
        if upper_cal.shape != (t_oos, n_tickers, n_horizons):
            raise ValueError(
                f"upper_cal must have shape {(t_oos, n_tickers, n_horizons)}, got {upper_cal.shape}"
            )
    else:
        upper_cal = cal_preds[..., high_idx]

    if "es_cal" in stitched:
        es_cal = np.asarray(stitched["es_cal"], dtype=np.float64)
        if es_cal.shape != (t_oos, n_tickers, n_horizons):
            raise ValueError(
                f"es_cal must have shape {(t_oos, n_tickers, n_horizons)}, got {es_cal.shape}"
            )
    else:
        es_cal = trapezoidal_es(cal_preds, taus.tolist(), beta=beta)

    return raw_preds, cal_preds, targets, valid_mask, lower_cal, upper_cal, es_cal


def audit_stitched_oos_model(
    stitched: Mapping[str, np.ndarray],
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    anchor_horizons: Sequence[int] = (1, 5, 10),
    mc_samples: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Compute Phase 1 raw_*, Phase 2 cal_*, per-ticker tail HMP & left-tail Z2 pass rates."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if int(mc_samples) < 1:
        raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")

    taus = _validate_quantiles(quantiles)
    raw_preds, cal_preds, targets, valid_mask, lower_cal, upper_cal, es_cal = (
        _extract_stitched_arrays(stitched, taus, alpha)
    )
    t_oos, n_tickers, n_horizons, _ = raw_preds.shape
    beta = 0.5 * float(alpha)

    raw_scores = evaluate_stage1_scores(
        raw_preds,
        targets,
        quantiles=taus.tolist(),
        alpha=alpha,
        anchor_horizons=anchor_horizons,
        valid_mask=valid_mask,
    )
    cal_scores = evaluate_stage1_scores(
        cal_preds,
        targets,
        quantiles=taus.tolist(),
        alpha=alpha,
        anchor_horizons=anchor_horizons,
        valid_mask=valid_mask,
    )

    n_active_tickers = int(np.sum(np.sum(valid_mask, axis=0) >= 2))
    out: dict[str, float] = {
        "n_oos_days": float(t_oos),
        "n_tickers": float(n_tickers),
        "n_active_tickers": float(n_active_tickers),
    }
    out.update({f"raw_{k}": float(v) for k, v in raw_scores.items()})
    out.update({f"cal_{k}": float(v) for k, v in cal_scores.items()})

    pass_rate_accum: dict[str, list[float]] = {
        "left_lr_uc_pass_rate": [],
        "right_lr_uc_pass_rate": [],
        "left_lr_cc_pass_rate": [],
        "right_lr_cc_pass_rate": [],
        "left_dq_oos_pass_rate": [],
        "right_dq_oos_pass_rate": [],
        "left_z2_pass_rate": [],
    }
    z2_mean_accum: list[float] = []

    for h in anchor_horizons:
        h_int = int(h)
        if not (1 <= h_int <= n_horizons):
            continue
        h_idx = h_int - 1

        n_eval = 0
        passes_uc_l = 0
        passes_uc_r = 0
        passes_cc_l = 0
        passes_cc_r = 0
        passes_dq_l = 0
        passes_dq_r = 0
        passes_z2_l = 0
        z2_stats_h: list[float] = []

        for k in range(n_tickers):
            mask_k = (
                valid_mask[:, k]
                & np.isfinite(targets[:, k, h_idx])
                & np.isfinite(lower_cal[:, k, h_idx])
                & np.isfinite(upper_cal[:, k, h_idx])
                & np.isfinite(es_cal[:, k, h_idx])
            )
            if int(np.sum(mask_k)) < 2:
                continue

            y_k = targets[mask_k, k, h_idx]
            l_k = lower_cal[mask_k, k, h_idx]
            u_k = upper_cal[mask_k, k, h_idx]
            es_k = es_cal[mask_k, k, h_idx]

            left_hits = y_k < l_k
            right_hits = y_k > u_k
            ticker_seed = int(seed) + h_int * 1009 + k

            uc_l = non_overlapping_hmp_test(
                left_hits, horizon=h_int, test_type="uc", beta=beta, seed=ticker_seed
            )
            uc_r = non_overlapping_hmp_test(
                right_hits, horizon=h_int, test_type="uc", beta=beta, seed=ticker_seed
            )
            cc_l = non_overlapping_hmp_test(
                left_hits,
                horizon=h_int,
                test_type="cc",
                beta=beta,
                n_mc=mc_samples,
                seed=ticker_seed,
            )
            cc_r = non_overlapping_hmp_test(
                right_hits,
                horizon=h_int,
                test_type="cc",
                beta=beta,
                n_mc=mc_samples,
                seed=ticker_seed,
            )
            dq_l = non_overlapping_hmp_test(
                left_hits,
                horizon=h_int,
                test_type="dq",
                beta=beta,
                forecast_var=l_k,
                n_mc=mc_samples,
                seed=ticker_seed,
            )
            dq_r = non_overlapping_hmp_test(
                right_hits,
                horizon=h_int,
                test_type="dq",
                beta=beta,
                forecast_var=u_k,
                n_mc=mc_samples,
                seed=ticker_seed,
            )
            # Strictly one-sided left-tail Acerbi-Szekely Z2 test (never applied to right tail).
            z2_l = acerbi_szekely_z2(y_k, l_k, es_k, beta=beta, horizon=h_int)

            n_eval += 1
            passes_uc_l += int(float(uc_l["p_value"]) >= _PASS_RATE_ALPHA)
            passes_uc_r += int(float(uc_r["p_value"]) >= _PASS_RATE_ALPHA)
            passes_cc_l += int(float(cc_l["p_value"]) >= _PASS_RATE_ALPHA)
            passes_cc_r += int(float(cc_r["p_value"]) >= _PASS_RATE_ALPHA)
            passes_dq_l += int(float(dq_l["p_value"]) >= _PASS_RATE_ALPHA)
            passes_dq_r += int(float(dq_r["p_value"]) >= _PASS_RATE_ALPHA)
            passes_z2_l += int(float(z2_l["p_value"]) >= _PASS_RATE_ALPHA)
            z2_stat = float(z2_l["statistic"])
            if math.isfinite(z2_stat):
                z2_stats_h.append(z2_stat)

        denom = float(n_eval) if n_eval > 0 else 1.0
        rates_h = {
            "left_lr_uc_pass_rate": (passes_uc_l / denom) if n_eval > 0 else 0.0,
            "right_lr_uc_pass_rate": (passes_uc_r / denom) if n_eval > 0 else 0.0,
            "left_lr_cc_pass_rate": (passes_cc_l / denom) if n_eval > 0 else 0.0,
            "right_lr_cc_pass_rate": (passes_cc_r / denom) if n_eval > 0 else 0.0,
            "left_dq_oos_pass_rate": (passes_dq_l / denom) if n_eval > 0 else 0.0,
            "right_dq_oos_pass_rate": (passes_dq_r / denom) if n_eval > 0 else 0.0,
            "left_z2_pass_rate": (passes_z2_l / denom) if n_eval > 0 else 0.0,
        }
        for key, rate in rates_h.items():
            out[f"{key}_h{h_int}"] = float(rate)
            pass_rate_accum[key].append(float(rate))

        left_z2_mean_h = float(np.mean(z2_stats_h)) if z2_stats_h else 0.0
        out[f"left_z2_mean_h{h_int}"] = left_z2_mean_h
        if z2_stats_h:
            z2_mean_accum.append(left_z2_mean_h)

    for key, values in pass_rate_accum.items():
        if values:
            out[key] = float(np.mean(values))
    out["left_z2_mean"] = float(np.mean(z2_mean_accum)) if z2_mean_accum else 0.0

    return out


def _compute_loss_cubes_from_arrays(
    preds: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    es: np.ndarray,
    taus: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray]:
    """Compute pointwise panel loss cubes [T, N, H] for L_FZ0, WQL, Winkler, and CRPS."""
    beta = 0.5 * float(alpha)

    fz0 = patton_fz0_loss(targets, lower, -es, beta=beta)  # [T, N, H]
    winkler = winkler_interval_score(lower, upper, targets, alpha=alpha)  # [T, N, H]
    crps = trapezoidal_crps(preds, targets, taus.tolist())  # [T, N, H]

    u = targets[..., None] - preds  # [T, N, H, Q]
    rho = np.maximum(taus * u, (taus - 1.0) * u)  # [T, N, H, Q]
    pinball_2x = 2.0 * np.mean(rho, axis=-1)  # [T, N, H]
    wql = np.empty_like(pinball_2x)
    has_valid = bool(np.any(valid_mask))
    for h_idx in range(targets.shape[2]):
        if has_valid:
            mean_abs_y = float(np.mean(np.abs(targets[:, :, h_idx])[valid_mask]))
        else:
            mean_abs_y = 0.0
        scale = max(mean_abs_y, 1e-8)
        wql[:, :, h_idx] = pinball_2x[:, :, h_idx] / scale

    return {
        "fz0": fz0,
        "wql": wql,
        "winkler": winkler,
        "crps": crps,
    }


def _compute_panel_loss_cubes(
    stitched: Mapping[str, np.ndarray],
    taus: np.ndarray,
    alpha: float,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute calibrated pointwise panel loss cubes [T, N, H]."""
    _, cal_preds, targets, valid_mask, lower_cal, upper_cal, es_cal = (
        _extract_stitched_arrays(stitched, taus, alpha)
    )
    cubes = _compute_loss_cubes_from_arrays(
        cal_preds, targets, valid_mask, lower_cal, upper_cal, es_cal, taus, alpha
    )
    return cubes, valid_mask


def _compute_both_panel_loss_cubes(
    stitched: Mapping[str, np.ndarray],
    taus: np.ndarray,
    alpha: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Compute calibrated and raw pointwise panel loss cubes [T, N, H]."""
    raw_preds, cal_preds, targets, valid_mask, lower_cal, upper_cal, es_cal = (
        _extract_stitched_arrays(stitched, taus, alpha)
    )
    beta = 0.5 * float(alpha)
    low_idx = _find_quantile_index(taus, beta)
    high_idx = _find_quantile_index(taus, 1.0 - beta)
    lower_raw = raw_preds[..., low_idx]
    upper_raw = raw_preds[..., high_idx]
    es_raw = trapezoidal_es(raw_preds, taus.tolist(), beta=beta)

    cal_cubes = _compute_loss_cubes_from_arrays(
        cal_preds, targets, valid_mask, lower_cal, upper_cal, es_cal, taus, alpha
    )
    raw_cubes = _compute_loss_cubes_from_arrays(
        raw_preds, targets, valid_mask, lower_raw, upper_raw, es_raw, taus, alpha
    )
    return cal_cubes, raw_cubes, valid_mask


def _resolve_gw_instruments(
    stitched_ref: Mapping[str, np.ndarray],
    valid_mask: np.ndarray,
) -> np.ndarray | None:
    t_oos = int(valid_mask.shape[0])
    keep_days = np.any(valid_mask, axis=1)
    cols: list[np.ndarray] = []

    for key in ("msg_vol", "sigma"):
        if key in stitched_ref and stitched_ref[key] is not None:
            raw_arr = np.asarray(stitched_ref[key], dtype=np.float64)
            if key == "sigma" and raw_arr.ndim in (2, 3):
                arr = _reduce_sigma_to_1d(raw_arr, valid_mask, name="sigma")
            else:
                arr = raw_arr
            if arr.shape != (t_oos,):
                raise ValueError(f"{key} must have shape ({t_oos},), got {arr.shape}")
            cols.append(arr[keep_days])

    if not cols:
        return None
    n_kept = int(np.sum(keep_days))
    return np.column_stack([np.ones(n_kept, dtype=np.float64), *cols])


def _run_panel_comparison_suite(
    loss_cubes: Mapping[str, Mapping[str, np.ndarray]],
    *,
    model_names: Sequence[str],
    reference_model: str,
    active_horizons: Sequence[int],
    joint_valid: np.ndarray,
    keep_days: np.ndarray,
    instruments: np.ndarray | None,
    alpha: float,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run pairwise DM/GW, Holm-Bonferroni FWER adjustment, and Hansen MCS on one loss cube set."""
    pairwise: dict[str, dict[str, Any]] = {}
    other_models = [name for name in model_names if name != reference_model]

    for other in other_models:
        pairwise[other] = {}
        for h_int in active_horizons:
            h_idx = h_int - 1
            h_key = f"h{h_int}"
            pairwise[other][h_key] = {}
            for metric in _COMPARISON_METRICS:
                loss_cand = loss_cubes[other][metric][:, :, h_idx]
                loss_ref = loss_cubes[reference_model][metric][:, :, h_idx]
                dm_res = panel_diebold_mariano(
                    loss_cand,
                    loss_ref,
                    horizon=h_int,
                    alternative="two-sided",
                    valid_mask=joint_valid,
                )
                gw_res = panel_giacomini_white(
                    loss_cand,
                    loss_ref,
                    instruments=instruments,
                    horizon=h_int,
                    valid_mask=joint_valid,
                )
                pairwise[other][h_key][metric] = {
                    "dm_statistic": float(dm_res["statistic"]),
                    "dm_p_value": float(dm_res["p_value"]),
                    "dm_mean_diff": float(dm_res["mean_diff"]),
                    "dm_hac_se": float(dm_res["hac_se"]),
                    "dm_lags": float(dm_res["lags"]),
                    "gw_statistic": float(gw_res["statistic"]),
                    "gw_p_value": float(gw_res["p_value"]),
                    "gw_df": float(gw_res["df"]),
                    "gw_lags": float(gw_res["lags"]),
                }

    # Holm-Bonferroni FWER adjustment per metric family across (other_model, horizon).
    holm_summary: dict[str, dict[str, Any]] = {}
    if other_models and active_horizons:
        for metric in _COMPARISON_METRICS:
            keys_order: list[tuple[str, str]] = []
            dm_pvals: list[float] = []
            gw_pvals: list[float] = []
            for other in other_models:
                for h_int in active_horizons:
                    h_key = f"h{h_int}"
                    rec = pairwise[other][h_key][metric]
                    keys_order.append((other, h_key))
                    dm_pvals.append(float(rec["dm_p_value"]))
                    gw_pvals.append(float(rec["gw_p_value"]))

            dm_holm = holm_bonferroni(dm_pvals, alpha=_PASS_RATE_ALPHA)
            gw_holm = holm_bonferroni(gw_pvals, alpha=_PASS_RATE_ALPHA)
            dm_adj = dm_holm["adjusted_p_values"]
            dm_rej = dm_holm["reject"]
            gw_adj = gw_holm["adjusted_p_values"]
            gw_rej = gw_holm["reject"]

            family_entries: dict[str, dict[str, Any]] = {}
            for idx, (other, h_key) in enumerate(keys_order):
                rec = pairwise[other][h_key][metric]
                rec["dm_p_value_holm"] = float(dm_adj[idx])
                rec["dm_reject_holm"] = bool(dm_rej[idx])
                rec["gw_p_value_holm"] = float(gw_adj[idx])
                rec["gw_reject_holm"] = bool(gw_rej[idx])
                family_entries[f"{other}_{h_key}"] = {
                    "dm_p_value_holm": float(dm_adj[idx]),
                    "dm_reject_holm": bool(dm_rej[idx]),
                    "gw_p_value_holm": float(gw_adj[idx]),
                    "gw_reject_holm": bool(gw_rej[idx]),
                }
            holm_summary[metric] = family_entries

    # Hansen Model Confidence Set (block_len = max(h, 10)) per anchor horizon & loss metric.
    mcs_results: dict[str, dict[str, Any]] = {}
    for h_int in active_horizons:
        h_idx = h_int - 1
        h_key = f"h{h_int}"
        mcs_results[h_key] = {}
        block_len = max(h_int, 10)
        for metric in _COMPARISON_METRICS:
            loss_dict: dict[str, np.ndarray] = {}
            for name in model_names:
                masked_slice = np.where(
                    joint_valid[keep_days],
                    loss_cubes[name][metric][keep_days, :, h_idx],
                    np.nan,
                )
                loss_dict[name] = masked_slice
            mcs_raw = model_confidence_set(
                loss_dict,
                alpha=alpha,
                horizon=h_int,
                n_boot=n_boot,
                block_len=block_len,
                seed=seed + h_int,
            )
            mcs_results[h_key][metric] = {
                "mcs_names": list(mcs_raw["mcs_names"]),
                "p_values_by_name": {
                    str(k): float(v) for k, v in mcs_raw["p_values_by_name"].items()
                },
                "elimination_order": [
                    model_names[int(idx)] for idx in mcs_raw["elimination_order"]
                ],
                "alpha": float(mcs_raw["alpha"]),
                "block_len": int(mcs_raw["block_len"]),
            }

    return pairwise, holm_summary, mcs_results


def compare_stitched_oos_models(
    stitched_by_model: Mapping[str, Mapping[str, np.ndarray]],
    *,
    reference_model: str,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    anchor_horizons: Sequence[int] = (1, 5, 10),
    mc_samples: int = 500,
    n_boot: int = 1000,
    seed: int = 0,
    tail_mode: TailShiftMode = "flat",
) -> dict[str, Any]:
    """Audit each model and run raw + calibrated pairwise DM/GW (NW-HAC), Holm, and Hansen MCS."""
    if not stitched_by_model:
        raise ValueError("stitched_by_model must be non-empty")
    if reference_model not in stitched_by_model:
        raise KeyError(
            f"reference_model {reference_model!r} not in stitched_by_model {list(stitched_by_model)}"
        )
    if tail_mode not in _TAIL_SHIFT_MODES:
        raise ValueError(
            f"Unsupported tail_mode {tail_mode!r}; expected one of {sorted(_TAIL_SHIFT_MODES)}"
        )

    taus = _validate_quantiles(quantiles)
    model_names = list(stitched_by_model.keys())

    audits: dict[str, dict[str, float]] = {}
    cal_loss_cubes: dict[str, dict[str, np.ndarray]] = {}
    raw_loss_cubes: dict[str, dict[str, np.ndarray]] = {}
    valid_masks: dict[str, np.ndarray] = {}

    ref_shape: tuple[int, int, int] | None = None
    for name in model_names:
        stitched = stitched_by_model[name]
        audits[name] = audit_stitched_oos_model(
            stitched,
            quantiles=taus.tolist(),
            alpha=alpha,
            anchor_horizons=anchor_horizons,
            mc_samples=mc_samples,
            seed=seed,
        )
        cal_cubes, raw_cubes, vmask = _compute_both_panel_loss_cubes(stitched, taus, alpha)
        shape_3d = cal_cubes["fz0"].shape
        if ref_shape is None:
            ref_shape = shape_3d
        elif shape_3d != ref_shape:
            raise ValueError(
                f"Model {name!r} panel shape {shape_3d} does not match {ref_shape}"
            )
        cal_loss_cubes[name] = cal_cubes
        raw_loss_cubes[name] = raw_cubes
        valid_masks[name] = vmask

    assert ref_shape is not None
    t_oos, _, n_horizons = ref_shape
    active_horizons = [int(h) for h in anchor_horizons if 1 <= int(h) <= n_horizons]

    joint_valid = valid_masks[reference_model].copy()
    for name in model_names:
        joint_valid &= valid_masks[name]
        for cubes in (cal_loss_cubes[name], raw_loss_cubes[name]):
            for metric in _COMPARISON_METRICS:
                for h_int in active_horizons:
                    joint_valid &= np.isfinite(cubes[metric][:, :, h_int - 1])

    keep_days = np.any(joint_valid, axis=1)
    if not np.any(keep_days):
        raise ValueError("No valid days shared across models for panel comparison")

    instruments = _resolve_gw_instruments(stitched_by_model[reference_model], joint_valid)
    pairwise, holm_summary, mcs_results = _run_panel_comparison_suite(
        cal_loss_cubes,
        model_names=model_names,
        reference_model=reference_model,
        active_horizons=active_horizons,
        joint_valid=joint_valid,
        keep_days=keep_days,
        instruments=instruments,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
    )
    pairwise_raw, holm_raw, mcs_raw = _run_panel_comparison_suite(
        raw_loss_cubes,
        model_names=model_names,
        reference_model=reference_model,
        active_horizons=active_horizons,
        joint_valid=joint_valid,
        keep_days=keep_days,
        instruments=instruments,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
    )

    ref_stitched = stitched_by_model[reference_model]
    eff_scale_mode = (
        str(np.asarray(ref_stitched["effective_score_scale_mode"]).item())
        if "effective_score_scale_mode" in ref_stitched
        else "none"
    )
    sigma_cal_present = (
        bool(np.all(np.asarray(ref_stitched["sigma_cal_present"], dtype=bool)))
        if "sigma_cal_present" in ref_stitched
        else False
    )
    eff_tail_mode = (
        str(np.asarray(ref_stitched["tail_mode"]).item())
        if "tail_mode" in ref_stitched and str(tail_mode) == "flat"
        else str(tail_mode)
    )

    return {
        "reference_model": reference_model,
        "models": audits,
        "pairwise": pairwise,
        "holm": holm_summary,
        "mcs": mcs_results,
        "pairwise_raw": pairwise_raw,
        "holm_raw": holm_raw,
        "mcs_raw": mcs_raw,
        "config": {
            "alpha": float(alpha),
            "anchor_horizons": active_horizons,
            "mc_samples": int(mc_samples),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "n_oos_days": int(t_oos),
            "gw_has_instruments": bool(instruments is not None),
            "effective_score_scale_mode": eff_scale_mode,
            "sigma_cal_present": sigma_cal_present,
            "tail_mode": eff_tail_mode,
        },
    }


run_oos_evaluation = compare_stitched_oos_models


def _sanitize_json_tree(obj: Any) -> tuple[Any, bool]:
    """Recursively convert numpy/torch objects to RFC-8259 JSON primitives and flag non-finite floats."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj, False
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None, True
        return obj, False
    if isinstance(obj, np.generic):
        return _sanitize_json_tree(obj.item())
    if isinstance(obj, np.ndarray):
        return _sanitize_json_tree(obj.tolist())
    if isinstance(obj, Mapping):
        clean_map: dict[str, Any] = {}
        has_nan = False
        for k, v in obj.items():
            clean_v, v_nan = _sanitize_json_tree(v)
            clean_map[str(k)] = clean_v
            has_nan = has_nan or v_nan
        return clean_map, has_nan
    if isinstance(obj, (list, tuple)):
        clean_list: list[Any] = []
        has_nan = False
        for item in obj:
            clean_item, item_nan = _sanitize_json_tree(item)
            clean_list.append(clean_item)
            has_nan = has_nan or item_nan
        return clean_list, has_nan
    return str(obj), False


def _write_json_atomic(target_path: Path, payload: Mapping[str, Any]) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}-", suffix=".tmp", dir=target_path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _build_flat_summary_metrics(
    report: Mapping[str, Any],
    *,
    reference_model: str,
) -> dict[str, float | int | bool | None]:
    flat: dict[str, float | int | bool | None] = {}
    models_dict: Mapping[str, Mapping[str, float]] = report["models"]
    flat["n_models"] = len(models_dict)

    ref_audit = models_dict[reference_model]
    for key, val in ref_audit.items():
        flat[str(key)] = float(val)

    config_dict: Mapping[str, Any] = report.get("config", {})
    flat["gw_has_instruments"] = bool(config_dict.get("gw_has_instruments", False))
    flat["sigma_cal_present"] = bool(config_dict.get("sigma_cal_present", False))

    for prefix, mcs_key, emit_legacy in (
        ("cal", "mcs", True),
        ("raw", "mcs_raw", False),
    ):
        mcs_dict: Mapping[str, Mapping[str, Mapping[str, Any]]] = report.get(mcs_key, {})
        for h_key, metrics_map in mcs_dict.items():
            for metric_name, mcs_entry in metrics_map.items():
                p_by_name = mcs_entry["p_values_by_name"]
                in_mcs = bool(reference_model in mcs_entry["mcs_names"])
                ref_p = float(p_by_name[reference_model])
                comp_ps = [
                    float(p) for name, p in p_by_name.items() if name != reference_model
                ]
                best_comp_p = max(comp_ps) if comp_ps else 0.0
                if emit_legacy:
                    flat[f"ref_mcs_{metric_name}_{h_key}"] = in_mcs
                    flat[f"ref_mcs_p_{metric_name}_{h_key}"] = ref_p
                flat[f"{prefix}_mcs_{metric_name}_{h_key}"] = in_mcs
                flat[f"{prefix}_mcs_p_{metric_name}_{h_key}"] = ref_p
                flat[f"best_comp_{prefix}_mcs_p_{metric_name}_{h_key}"] = best_comp_p

    for prefix, pair_key in (("cal", "pairwise"), ("raw", "pairwise_raw")):
        pairwise_dict: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]] = (
            report.get(pair_key, {})
        )
        for other, h_map in pairwise_dict.items():
            for h_key, metrics_map in h_map.items():
                for metric_name, rec in metrics_map.items():
                    flat[f"{prefix}_dm_p_holm_{other}_{metric_name}_{h_key}"] = float(
                        rec["dm_p_value_holm"]
                    )
                    flat[f"{prefix}_gw_p_holm_{other}_{metric_name}_{h_key}"] = float(
                        rec["gw_p_value_holm"]
                    )

    return flat


def run_oos_evaluation_and_emit_summary(
    run_id: str,
    stitched_by_model: Mapping[str, Mapping[str, np.ndarray]],
    *,
    reference_model: str,
    runs_dir: Path | str = Path("artifacts/runs"),
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    anchor_horizons: Sequence[int] = (1, 5, 10),
    mc_samples: int = 500,
    n_boot: int = 1000,
    seed: int = 0,
    tail_mode: TailShiftMode = "flat",
) -> tuple[dict[str, Any], Path]:
    """Run OOS evaluation, write oos_report.json, and emit deterministic summary.json."""
    try:
        report = compare_stitched_oos_models(
            stitched_by_model,
            reference_model=reference_model,
            quantiles=quantiles,
            alpha=alpha,
            anchor_horizons=anchor_horizons,
            mc_samples=mc_samples,
            n_boot=n_boot,
            seed=seed,
            tail_mode=tail_mode,
        )
        clean_report, report_has_nan = _sanitize_json_tree(report)
        flat_metrics = _build_flat_summary_metrics(
            clean_report, reference_model=reference_model
        )

        run_dir = Path(runs_dir) / run_id.strip()
        _write_json_atomic(run_dir / "oos_report.json", clean_report)
        summary_path = write_run_summary(
            run_id,
            flat_metrics,
            status="ok",
            nan_detected=report_has_nan,
            runs_dir=runs_dir,
        )
        return clean_report, summary_path
    except Exception as exc:
        status = classify_exception_status(exc)
        write_run_summary(
            run_id,
            {},
            status=status,
            runs_dir=runs_dir,
        )
        raise
