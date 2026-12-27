"""Stage 1 out-of-sample (2021-2023) stitched statistical evaluation pipeline."""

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

from src.evaluation import asymmetric_cqr_aci as _cqr
from src.evaluation import econometric_tests as _et
from src.evaluation import stage1_scoring as _sc
from src.models.quantile_losses import STAGE1_QUANTILES
from src.utils.run_summary import classify_exception_status, write_run_summary

_COMPARISON_METRICS: tuple[str, ...] = ("fz0", "wql", "winkler", "crps")
_PASS_RATE_ALPHA: float = 0.05
_FOLD_LABELS: dict[int, str] = {1: "fold_1_2021", 2: "fold_2_2022", 3: "fold_3_2023"}
_AMBER_PLUS: dict[int, float] = {5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}


def _validate_fold_sigma_shape(sigma: np.ndarray, *, t_len: int, n_assets: int, n_horizons: int, name: str) -> None:
    sg = np.asarray(sigma)
    if sg.shape not in ((t_len,), (t_len, n_assets), (t_len, n_assets, n_horizons)):
        raise ValueError(f"{name} shape {sg.shape} incompatible with ({t_len}, {n_assets}, {n_horizons})")


def _reduce_sigma_to_1d(sigma: np.ndarray, valid_mask: np.ndarray, *, name: str = "sigma") -> np.ndarray:
    arr, vm = np.asarray(sigma, dtype=np.float64), np.asarray(valid_mask, dtype=bool)
    t_len, n_tickers = vm.shape
    if arr.ndim == 1:
        if arr.shape != (t_len,):
            raise ValueError(f"{name} must have shape ({t_len},), got {arr.shape}")
        return arr
    if arr.ndim == 2 and arr.shape == (t_len, n_tickers):
        panel_2d = arr
    elif arr.ndim == 3 and arr.shape[:2] == (t_len, n_tickers) and arr.shape[2] >= 1:
        panel_2d = arr[:, :, 0]
    else:
        raise ValueError(f"{name} shape {arr.shape} incompatible with ({t_len}, {n_tickers})")

    fv = vm & np.isfinite(panel_2d)
    cnts, sums = np.sum(fv, axis=1), np.sum(np.where(fv, panel_2d, 0.0), axis=1)
    fa = np.isfinite(panel_2d)
    ac = np.sum(fa, axis=1)
    fb = np.where(ac > 0, np.sum(np.where(fa, panel_2d, 0.0), axis=1) / np.maximum(ac, 1), 0.0)
    return np.asarray(np.where(cnts > 0, sums / np.maximum(cnts, 1), fb), dtype=np.float64)


@dataclass(frozen=True)
class FoldPredictions:
    """Validation-2 and Test predictions for one walk-forward fold."""

    fold_id: int
    val2_preds: np.ndarray
    val2_targets: np.ndarray
    val2_valid: np.ndarray
    test_preds: np.ndarray
    test_targets: np.ndarray
    test_valid: np.ndarray
    msg_vol_test: np.ndarray | None = None
    sigma_test: np.ndarray | None = None
    sigma_cal: np.ndarray | None = None
    cal_end_idx: np.ndarray | None = None
    test_end_idx: np.ndarray | None = None

    def __post_init__(self) -> None:
        if int(self.fold_id) < 1:
            raise ValueError(f"fold_id must be >= 1, got {self.fold_id}")
        vp, vt, vv = np.asarray(self.val2_preds), np.asarray(self.val2_targets), np.asarray(self.val2_valid)
        tp, tt, tv = np.asarray(self.test_preds), np.asarray(self.test_targets), np.asarray(self.test_valid)
        if vp.ndim != 4 or tp.ndim != 4 or vp.shape[1:] != tp.shape[1:]:
            raise ValueError(f"Invalid 4D fold prediction shapes: val2={vp.shape}, test={tp.shape}")
        t_v2, n_a, n_h, _ = vp.shape
        t_te = tp.shape[0]
        if vt.shape != (t_v2, n_a, n_h) or vv.shape != (t_v2, n_a) or tt.shape != (t_te, n_a, n_h) or tv.shape != (t_te, n_a):
            raise ValueError("Mismatched fold targets or valid_mask shapes")
        if self.msg_vol_test is not None and np.asarray(self.msg_vol_test).shape != (t_te,):
            raise ValueError(f"msg_vol_test must have shape ({t_te},)")
        if self.sigma_test is not None:
            _validate_fold_sigma_shape(self.sigma_test, t_len=t_te, n_assets=n_a, n_horizons=n_h, name="sigma_test")
        if self.sigma_cal is not None:
            _validate_fold_sigma_shape(self.sigma_cal, t_len=t_v2, n_assets=n_a, n_horizons=n_h, name="sigma_cal")
        if (self.cal_end_idx is None) != (self.test_end_idx is None):
            raise ValueError("cal_end_idx and test_end_idx must both be provided or both be None")
        if self.cal_end_idx is not None and self.test_end_idx is not None:
            c_idx, te_idx = np.asarray(self.cal_end_idx), np.asarray(self.test_end_idx)
            if c_idx.shape != (t_v2,) or te_idx.shape != (t_te,):
                raise ValueError(f"Expected cal_end_idx ({t_v2},) and test_end_idx ({t_te},), got {c_idx.shape} and {te_idx.shape}")
            if not (np.issubdtype(c_idx.dtype, np.integer) and np.issubdtype(te_idx.dtype, np.integer)):
                raise ValueError("cal_end_idx and test_end_idx must be integer arrays")


def _validate_quantiles(quantiles: Sequence[float]) -> np.ndarray:
    taus = np.asarray([float(q) for q in quantiles], dtype=np.float64)
    if taus.ndim != 1 or taus.size == 0 or np.any((taus <= 0.0) | (taus >= 1.0)) or (taus.size > 1 and np.any(np.diff(taus) <= 0.0)):
        raise ValueError("quantiles must be strictly increasing in (0, 1)")
    return taus


def _find_quantile_index(taus: np.ndarray, target_tau: float) -> int:
    diffs = np.abs(taus - float(target_tau))
    idx = int(np.argmin(diffs))
    if diffs[idx] > 1e-6:
        raise ValueError(f"Target quantile {target_tau} not found in {taus.tolist()}")
    return idx


def _derive_fold_boundaries(stitched: Mapping[str, np.ndarray], t_oos: int) -> list[int] | None:
    """Resolve monotonic fold seam boundaries ``[0, b1, ..., T]`` from stitched metadata."""
    if "fold_boundaries" in stitched and stitched["fold_boundaries"] is not None:
        raw = np.asarray(stitched["fold_boundaries"])
        if raw.ndim != 1 or raw.size < 2 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"fold_boundaries must be a 1D integer array of length >= 2, got shape {raw.shape}")
        pts = sorted({0, int(t_oos), *(int(x) for x in raw.tolist())})
        if pts[0] < 0 or pts[-1] > int(t_oos):
            raise ValueError(f"fold_boundaries {pts} out of range [0, {t_oos}]")
        return pts
    if "fold_ids" in stitched and stitched["fold_ids"] is not None:
        fids = np.asarray(stitched["fold_ids"], dtype=np.int64)
        if fids.shape != (int(t_oos),) or int(t_oos) == 0:
            return None
        cuts = (np.flatnonzero(fids[1:] != fids[:-1]) + 1).tolist()
        return [0, *(int(c) for c in cuts), int(t_oos)]
    return None


def stitch_calibrated_oos_folds(
    folds: Sequence[FoldPredictions], *, quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10, gamma: float = 0.005, window_size: int = 250,
    calibration_mode: Literal["raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"] = "asymmetric_cqr_aci",
    score_scale_mode: _cqr.ScoreScaleMode = "none", tail_mode: _cqr.TailShiftMode = "flat",
    pool_shrink_lambda: float = 0.0, non_overlapping_blocks: bool = False,
    unified_cal_scale: _cqr.UnifiedCalScaleMode = "model_native",
    shared_scale_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    """Calibrate each fold isolated on its own Val-2 split and stitch Test trajectories chronologically."""
    lam = float(pool_shrink_lambda)
    if (
        not folds or calibration_mode not in _cqr.CALIBRATION_MODES or score_scale_mode not in ("none", "spread", "sigma")
        or tail_mode not in _cqr._TAIL_SHIFT_MODES or unified_cal_scale not in _cqr.UNIFIED_CAL_SCALE_MODES
        or not np.isfinite(lam) or not (0.0 <= lam <= 1.0)
    ):
        raise ValueError("Invalid folds or calibration/scale/tail/shrinkage parameters")

    taus = _validate_quantiles(quantiles)
    seen_ids: set[int] = set()
    ref_shape: tuple[int, int, int] | None = None
    has_mv, has_sig, has_sig_cal, eff_modes = [], [], [], []
    fold_boundaries: list[int] = [0]
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("raw_preds", "cal_preds", "targets", "valid_mask", "lower_cal", "upper_cal", "es_cal", "eta_left", "eta_right", "alpha_left_traj", "alpha_right_traj", "fold_ids", "msg_vol", "sigma")
    }

    for fold in sorted(folds, key=lambda f: int(f.fold_id)):
        fid = int(fold.fold_id)
        if fid in seen_ids:
            raise ValueError(f"Duplicate fold_id {fid} in folds")
        seen_ids.add(fid)
        tp, tt, tv = np.asarray(fold.test_preds, dtype=np.float64), np.asarray(fold.test_targets, dtype=np.float64), np.asarray(fold.test_valid, dtype=bool)
        vp, vt, vv = np.asarray(fold.val2_preds, dtype=np.float64), np.asarray(fold.val2_targets, dtype=np.float64), np.asarray(fold.val2_valid, dtype=bool)
        p_dims = tp.shape[1:]
        if p_dims[2] != taus.size or (ref_shape is not None and p_dims != ref_shape):
            raise ValueError(f"Fold {fid} dims {p_dims} mismatch")
        ref_shape = p_dims
        sig_cal_f, sig_te_f = fold.sigma_cal, fold.sigma_test
        if unified_cal_scale == "ewma_shared" and shared_scale_by_fold is not None and fid in shared_scale_by_fold:
            sh_cal, sh_te = shared_scale_by_fold[fid]
            _validate_fold_sigma_shape(sh_cal, t_len=vp.shape[0], n_assets=p_dims[0], n_horizons=p_dims[1], name="shared_scale_cal")
            _validate_fold_sigma_shape(sh_te, t_len=tp.shape[0], n_assets=p_dims[0], n_horizons=p_dims[1], name="shared_scale_test")
            sig_cal_f, sig_te_f = np.asarray(sh_cal, dtype=np.float64), np.asarray(sh_te, dtype=np.float64)
        has_sig_cal.append(sig_cal_f is not None)

        if calibration_mode == "raw":
            eff_modes.append("none")
            cal_res = _cqr.calibrate_panel_raw_passthrough(tp, tt, quantiles=taus.tolist(), alpha=alpha, test_valid_mask=tv)
        else:
            if unified_cal_scale == "ewma_shared" and score_scale_mode == "none" and sig_cal_f is not None and sig_te_f is not None:
                req_sm: _cqr.ScoreScaleMode = "sigma"
            else:
                req_sm = "spread" if (calibration_mode == "vol_scaled_cqr_aci" and score_scale_mode == "none") else score_scale_mode
            can_sig = req_sm == "sigma" and sig_cal_f is not None and sig_te_f is not None
            eff_sm: _cqr.ScoreScaleMode = "spread" if (req_sm == "sigma" and not can_sig) else req_sm
            eff_modes.append(eff_sm)
            sc_f = sig_cal_f if (eff_sm == "sigma" and sig_cal_f is not None) else None
            st_f = sig_te_f if (eff_sm == "sigma" and sig_te_f is not None) else None
            if calibration_mode == "static_split_cqr":
                cal_res = _cqr.calibrate_panel_static_split_cqr(
                    vp, vt, tp, tt, quantiles=taus.tolist(), alpha=alpha, val_valid_mask=vv, test_valid_mask=tv,
                    score_scale_mode=eff_sm, scale_cal=sc_f, scale_test=st_f, tail_mode=tail_mode,
                    pool_shrink_lambda=lam, non_overlapping_blocks=non_overlapping_blocks,
                )
            else:
                cal_res = _cqr.calibrate_panel_asymmetric_cqr_aci(
                    vp, vt, tp, tt, quantiles=taus.tolist(), alpha=alpha, gamma=gamma, window_size=window_size,
                    valid_cal=vv, valid_test=tv, score_scale_mode=eff_sm, scale_cal=sc_f, scale_test=st_f, tail_mode=tail_mode,
                    pool_shrink_lambda=lam, non_overlapping_blocks=non_overlapping_blocks,
                    cal_end_idx=fold.cal_end_idx, test_end_idx=fold.test_end_idx,
                )
        assert cal_res.quantiles_cal is not None and cal_res.es_cal is not None
        for pk, pv in (
            ("raw_preds", tp), ("cal_preds", np.asarray(cal_res.quantiles_cal, dtype=np.float64)), ("targets", tt),
            ("valid_mask", tv), ("lower_cal", np.asarray(cal_res.lower_cal, dtype=np.float64)), ("upper_cal", np.asarray(cal_res.upper_cal, dtype=np.float64)),
            ("es_cal", np.asarray(cal_res.es_cal, dtype=np.float64)), ("eta_left", np.asarray(cal_res.eta_left, dtype=np.float64)),
            ("eta_right", np.asarray(cal_res.eta_right, dtype=np.float64)), ("alpha_left_traj", np.asarray(cal_res.alpha_left_traj, dtype=np.float64)),
            ("alpha_right_traj", np.asarray(cal_res.alpha_right_traj, dtype=np.float64)), ("fold_ids", np.full(int(tp.shape[0]), fid, dtype=np.int64)),
        ):
            parts[pk].append(pv)
        fold_boundaries.append(fold_boundaries[-1] + int(tp.shape[0]))
        has_mv.append(fold.msg_vol_test is not None)
        if fold.msg_vol_test is not None:
            parts["msg_vol"].append(np.asarray(fold.msg_vol_test, dtype=np.float64))
        has_sig.append(sig_te_f is not None)
        if sig_te_f is not None:
            parts["sigma"].append(_reduce_sigma_to_1d(sig_te_f, tv, name="sigma_test"))

    if (any(has_mv) and not all(has_mv)) or (any(has_sig) and not all(has_sig)):
        raise ValueError("msg_vol_test and sigma_test must be provided for either all folds or none")
    res_eff = eff_modes[0] if (eff_modes and len(set(eff_modes)) == 1) else ("spread" if "spread" in eff_modes else score_scale_mode)
    stitched: dict[str, np.ndarray] = {k: np.concatenate(parts[k], axis=0) for k in ("raw_preds", "cal_preds", "targets", "valid_mask", "lower_cal", "upper_cal", "es_cal", "eta_left", "eta_right", "alpha_left_traj", "alpha_right_traj", "fold_ids")}
    stitched.update({
        "effective_score_scale_mode": np.asarray(res_eff), "sigma_cal_present": np.asarray(bool(all(has_sig_cal)), dtype=bool),
        "tail_mode": np.asarray(str(tail_mode)), "pool_shrink_lambda": np.asarray(lam, dtype=np.float64),
        "unified_cal_scale": np.asarray(str(unified_cal_scale)), "non_overlapping_blocks": np.asarray(bool(non_overlapping_blocks), dtype=bool),
        "fold_boundaries": np.asarray(fold_boundaries, dtype=np.int64),
        "gamma": np.asarray(float(gamma), dtype=np.float64),
        "window_size": np.asarray(int(window_size), dtype=np.int64),
        "calibration_mode": np.asarray(str(calibration_mode)),
    })
    if parts["msg_vol"]:
        stitched["msg_vol"] = np.concatenate(parts["msg_vol"], axis=0)
    if parts["sigma"]:
        stitched["sigma"] = np.concatenate(parts["sigma"], axis=0)
    return stitched


def _extract_stitched_arrays(stitched: Mapping[str, np.ndarray], taus: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    for req_k in ("raw_preds", "cal_preds", "targets"):
        if req_k not in stitched:
            raise KeyError(f"stitched mapping missing required key {req_k!r}")
    raw_p, cal_p, targets = np.asarray(stitched["raw_preds"], dtype=np.float64), np.asarray(stitched["cal_preds"], dtype=np.float64), np.asarray(stitched["targets"], dtype=np.float64)
    if raw_p.ndim != 4 or cal_p.shape != raw_p.shape or raw_p.shape[-1] != taus.size or targets.shape != raw_p.shape[:3]:
        raise ValueError("Invalid stitched array shapes")
    t_oos, n_t, n_h, _ = raw_p.shape
    vm = np.asarray(stitched["valid_mask"], dtype=bool) if "valid_mask" in stitched else np.ones((t_oos, n_t), dtype=bool)
    if vm.shape != (t_oos, n_t):
        raise ValueError(f"valid_mask shape {vm.shape} != {(t_oos, n_t)}")
    beta = 0.5 * float(alpha)
    low_i, high_i = _find_quantile_index(taus, beta), _find_quantile_index(taus, 1.0 - beta)
    lc = np.asarray(stitched["lower_cal"], dtype=np.float64) if "lower_cal" in stitched else cal_p[..., low_i]
    uc = np.asarray(stitched["upper_cal"], dtype=np.float64) if "upper_cal" in stitched else cal_p[..., high_i]
    esc = np.asarray(stitched["es_cal"], dtype=np.float64) if "es_cal" in stitched else _sc.trapezoidal_es(cal_p, taus.tolist(), beta=beta)
    if lc.shape != (t_oos, n_t, n_h) or uc.shape != (t_oos, n_t, n_h) or esc.shape != (t_oos, n_t, n_h):
        raise ValueError("lower_cal / upper_cal / es_cal shape mismatch")
    return raw_p, cal_p, targets, vm, lc, uc, esc


def audit_stitched_oos_model(
    stitched: Mapping[str, np.ndarray], *, quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10, anchor_horizons: Sequence[int] = (1, 5, 10), mc_samples: int = 2500, seed: int = 0,
    hac_mode: _et.HACMode = "auto_nw94", combination_mode: _et.CombinationMode = "hommel",
    pareto_tail: bool = False,
) -> dict[str, float]:
    """Compute Phase 1 ``raw_*``, Phase 2 ``cal_*``, per-ticker tail combined & left-tail Z2 pass rates."""
    if (
        not (0.0 < float(alpha) < 1.0) or int(mc_samples) < 1
        or hac_mode not in _et.VALID_HAC_MODES or combination_mode not in _et.VALID_COMBINATION_MODES
    ):
        raise ValueError("Invalid alpha, mc_samples, hac_mode, or combination_mode")
    taus = _validate_quantiles(quantiles)
    raw_p, cal_p, targets, vm, lc, uc, esc = _extract_stitched_arrays(stitched, taus, alpha)
    t_oos, n_tickers, n_horizons, _ = raw_p.shape
    fold_boundaries = _derive_fold_boundaries(stitched, t_oos)
    beta = 0.5 * float(alpha)
    low_i = _find_quantile_index(taus, beta)
    mask_full = vm[..., None] & np.isfinite(targets)

    raw_s = _sc.evaluate_stage1_scores(raw_p, targets, quantiles=taus.tolist(), alpha=alpha, anchor_horizons=anchor_horizons, valid_mask=mask_full)
    cal_s = _sc.evaluate_stage1_scores(cal_p, targets, quantiles=taus.tolist(), alpha=alpha, anchor_horizons=anchor_horizons, valid_mask=mask_full)

    raw_es_flat = _sc.trapezoidal_es(raw_p, taus.tolist(), beta=beta, pareto_tail=False)
    raw_es_par = _sc.trapezoidal_es(raw_p, taus.tolist(), beta=beta, pareto_tail=True)
    cal_es_par = _sc.trapezoidal_es(cal_p, taus.tolist(), beta=beta, pareto_tail=True)
    raw_fzg = _sc.patton_fzg_loss(targets, raw_p[..., low_i], -raw_es_flat, beta=beta)
    cal_fzg = _sc.patton_fzg_loss(targets, lc, -esc, beta=beta)
    raw_fz0_par = _sc.patton_fz0_loss(targets, raw_p[..., low_i], -raw_es_par, beta=beta)
    cal_fz0_par = _sc.patton_fz0_loss(targets, lc, -cal_es_par, beta=beta)

    def _safe_mean(arr: np.ndarray, m: np.ndarray) -> float:
        mf = m & np.isfinite(arr)
        return float(np.mean(arr[mf])) if bool(np.any(mf)) else 0.0

    out: dict[str, float] = {
        "n_oos_days": float(t_oos), "n_tickers": float(n_tickers), "n_active_tickers": float(int(np.sum(np.sum(vm, axis=0) >= 2))),
        **{f"raw_{k}": float(v) for k, v in raw_s.items()}, **{f"cal_{k}": float(v) for k, v in cal_s.items()},
        "raw_fzg": _safe_mean(raw_fzg, mask_full),
        "cal_fzg": _safe_mean(cal_fzg, mask_full),
        "raw_es_pareto": _safe_mean(raw_es_par, mask_full),
        "cal_es_pareto": _safe_mean(cal_es_par, mask_full),
        "raw_fz0_pareto": _safe_mean(raw_fz0_par, mask_full),
        "cal_fz0_pareto": _safe_mean(cal_fz0_par, mask_full),
        "pareto_tail_enabled": float(bool(pareto_tail)),
    }
    for h in anchor_horizons:
        h_int = int(h)
        if not (1 <= h_int <= n_horizons):
            continue
        hi = h_int - 1
        m_h = mask_full[..., hi]
        out[f"raw_fzg_h{h_int}"] = _safe_mean(raw_fzg[..., hi], m_h)
        out[f"cal_fzg_h{h_int}"] = _safe_mean(cal_fzg[..., hi], m_h)
        out[f"raw_es_pareto_h{h_int}"] = _safe_mean(raw_es_par[..., hi], m_h)
        out[f"cal_es_pareto_h{h_int}"] = _safe_mean(cal_es_par[..., hi], m_h)
        out[f"raw_fz0_pareto_h{h_int}"] = _safe_mean(raw_fz0_par[..., hi], m_h)
        out[f"cal_fz0_pareto_h{h_int}"] = _safe_mean(cal_fz0_par[..., hi], m_h)

    rate_keys = ("left_lr_uc_pass_rate", "right_lr_uc_pass_rate", "left_lr_cc_pass_rate", "right_lr_cc_pass_rate", "left_dq_oos_pass_rate", "right_dq_oos_pass_rate", "left_z2_pass_rate", "left_z2_boot_pass_rate")
    accum: dict[str, list[float]] = {k: [] for k in rate_keys}
    z2_means: list[float] = []
    z2_boot_medians: list[float] = []
    no_accum: dict[str, list[float]] = {"left_z2_nonoverlap_pass_rate": [], "left_z2_nonoverlap_boot_pass_rate": []}
    z2_no_means: list[float] = []
    z2_no_med_ps: list[float] = []

    for h in anchor_horizons:
        h_int = int(h)
        if not (1 <= h_int <= n_horizons):
            continue
        hi = h_int - 1
        counts = {k: 0 for k in rate_keys}
        n_eval = 0
        z2_h: list[float] = []
        z2_boot_p_h: list[float] = []
        no_counts = {"left_z2_nonoverlap_pass_rate": 0, "left_z2_nonoverlap_boot_pass_rate": 0}
        n_eval_no = 0
        z2_no_h: list[float] = []
        z2_no_med_p_h: list[float] = []
        for k in range(n_tickers):
            mk = vm[:, k] & np.isfinite(targets[:, k, hi]) & np.isfinite(lc[:, k, hi]) & np.isfinite(uc[:, k, hi]) & np.isfinite(esc[:, k, hi])
            if int(np.sum(mk)) < 2:
                continue
            yk, lk, uk, esk = targets[mk, k, hi], lc[mk, k, hi], uc[mk, k, hi], esc[mk, k, hi]
            lh, rh, ts = yk < lk, yk > uk, int(seed) + h_int * 1009 + k
            mk_bounds = _et._remap_fold_boundaries(mk, fold_boundaries)
            n_eval += 1
            counts["left_lr_uc_pass_rate"] += int(float(_et.non_overlapping_hmp_test(lh, horizon=h_int, test_type="uc", beta=beta, seed=ts, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            counts["right_lr_uc_pass_rate"] += int(float(_et.non_overlapping_hmp_test(rh, horizon=h_int, test_type="uc", beta=beta, seed=ts, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            counts["left_lr_cc_pass_rate"] += int(float(_et.non_overlapping_hmp_test(lh, horizon=h_int, test_type="cc", beta=beta, n_mc=mc_samples, seed=ts, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            counts["right_lr_cc_pass_rate"] += int(float(_et.non_overlapping_hmp_test(rh, horizon=h_int, test_type="cc", beta=beta, n_mc=mc_samples, seed=ts, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            counts["left_dq_oos_pass_rate"] += int(float(_et.non_overlapping_hmp_test(lh, horizon=h_int, test_type="dq", beta=beta, forecast_var=lk, n_mc=mc_samples, seed=ts, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            counts["right_dq_oos_pass_rate"] += int(float(_et.non_overlapping_hmp_test(rh, horizon=h_int, test_type="dq", beta=beta, forecast_var=uk, n_mc=mc_samples, seed=ts, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            z2_l = _et.acerbi_szekely_z2(yk, lk, esk, beta=beta, horizon=h_int, hac_mode=hac_mode, fold_boundaries=mk_bounds, n_boot=mc_samples, seed=ts)
            counts["left_z2_pass_rate"] += int(float(z2_l["p_value"]) >= _PASS_RATE_ALPHA)
            counts["left_z2_boot_pass_rate"] += int(float(z2_l["z2_boot_pvalue"]) >= _PASS_RATE_ALPHA)
            if math.isfinite(z2_bp := float(z2_l["z2_boot_pvalue"])):
                z2_boot_p_h.append(z2_bp)
            if math.isfinite(z2_st := float(z2_l["statistic"])):
                z2_h.append(z2_st)
            if h_int > 1 and int(yk.size) >= h_int + 1:
                z2_no = _et.acerbi_szekely_z2_nonoverlapping(
                    yk, lk, esk, beta=beta, horizon=h_int, n_boot=mc_samples,
                    seed=ts, combination_mode=combination_mode, fold_boundaries=mk_bounds,
                )
                n_eval_no += 1
                no_counts["left_z2_nonoverlap_pass_rate"] += int(float(z2_no["p_value"]) >= _PASS_RATE_ALPHA)
                no_counts["left_z2_nonoverlap_boot_pass_rate"] += int(float(z2_no["z2_boot_pvalue"]) >= _PASS_RATE_ALPHA)
                if math.isfinite(z2_no_mp := float(z2_no["median_boot_pvalue"])):
                    z2_no_med_p_h.append(z2_no_mp)
                if math.isfinite(z2_no_st := float(z2_no["statistic"])):
                    z2_no_h.append(z2_no_st)

        for rk in rate_keys:
            rate = (counts[rk] / float(n_eval)) if n_eval > 0 else 0.0
            out[f"{rk}_h{h_int}"] = float(rate)
            accum[rk].append(float(rate))
        out[f"dq_left_pass_h{h_int}"] = out[f"left_dq_oos_pass_rate_h{h_int}"]
        z2_m = float(np.mean(z2_h)) if z2_h else 0.0
        out[f"left_z2_mean_h{h_int}"] = z2_m
        if z2_h:
            z2_means.append(z2_m)
        z2_bp_med = float(np.median(z2_boot_p_h)) if z2_boot_p_h else 0.0
        out[f"left_z2_boot_median_p_h{h_int}"] = z2_bp_med
        if z2_boot_p_h:
            z2_boot_medians.append(z2_bp_med)
        if h_int > 1:
            for rk, cnt_no in no_counts.items():
                rate_no = (cnt_no / float(n_eval_no)) if n_eval_no > 0 else 0.0
                out[f"{rk}_h{h_int}"] = float(rate_no)
                no_accum[rk].append(float(rate_no))
            z2_no_m = float(np.mean(z2_no_h)) if z2_no_h else 0.0
            out[f"left_z2_nonoverlap_mean_h{h_int}"] = z2_no_m
            if z2_no_h:
                z2_no_means.append(z2_no_m)
            z2_no_mp_med = float(np.median(z2_no_med_p_h)) if z2_no_med_p_h else 0.0
            out[f"left_z2_nonoverlap_median_p_h{h_int}"] = z2_no_mp_med
            if z2_no_med_p_h:
                z2_no_med_ps.append(z2_no_mp_med)

    for rk, vals in accum.items():
        if vals:
            out[rk] = float(np.mean(vals))
    out["left_z2_mean"] = float(np.mean(z2_means)) if z2_means else 0.0
    out["left_z2_boot_median_p"] = float(np.mean(z2_boot_medians)) if z2_boot_medians else 0.0
    for rk, vals in no_accum.items():
        if vals:
            out[rk] = float(np.mean(vals))
    if z2_no_means:
        out["left_z2_nonoverlap_mean"] = float(np.mean(z2_no_means))
    if z2_no_med_ps:
        out["left_z2_nonoverlap_median_p"] = float(np.mean(z2_no_med_ps))
    return out


def compute_per_fold_oos_breakdown(
    stitched_by_model: Mapping[str, Mapping[str, np.ndarray]], *,
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10, mc_samples: int = 2500, seed: int = 0,
    combination_mode: _et.CombinationMode = "hommel",
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute per-fold (2021/2022/2023) OOS scoring and h=1 DQ pass rates for each model."""
    if combination_mode not in _et.VALID_COMBINATION_MODES:
        raise ValueError(f"Unsupported combination_mode={combination_mode!r}")
    taus, beta = _validate_quantiles(quantiles), 0.5 * float(alpha)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, st in stitched_by_model.items():
        if "fold_ids" not in st:
            out[name] = {}
            continue
        raw_p, cal_p, targets, vm, lc, _, _ = _extract_stitched_arrays(st, taus, alpha)
        fids = np.asarray(st["fold_ids"], dtype=np.int64)
        if fids.shape != (raw_p.shape[0],):
            raise ValueError(f"fold_ids shape {fids.shape} != ({raw_p.shape[0]},)")
        m_folds: dict[str, dict[str, float]] = {}
        for fid in (int(x) for x in np.unique(fids)):
            rm = fids == fid
            mask_rm = vm[rm, :, None] & np.isfinite(targets[rm])
            cal_s = _sc.evaluate_stage1_scores(cal_p[rm], targets[rm], quantiles=taus.tolist(), alpha=alpha, anchor_horizons=(1,), valid_mask=mask_rm)
            raw_s = _sc.evaluate_stage1_scores(raw_p[rm], targets[rm], quantiles=taus.tolist(), alpha=alpha, anchor_horizons=(1,), valid_mask=mask_rm)
            dq_ok, n_ev = 0, 0
            for k in range(raw_p.shape[1]):
                mk = vm[rm, k] & np.isfinite(targets[rm, k, 0]) & np.isfinite(lc[rm, k, 0])
                if int(np.sum(mk)) < 2:
                    continue
                n_ev += 1
                lh = targets[rm, k, 0][mk] < lc[rm, k, 0][mk]
                dq_ok += int(float(_et.non_overlapping_hmp_test(lh, horizon=1, test_type="dq", beta=beta, forecast_var=lc[rm, k, 0][mk], n_mc=mc_samples, seed=int(seed) + 1009 + fid * 131 + k, combination_mode=combination_mode)["p_value"]) >= _PASS_RATE_ALPHA)
            m_folds[_FOLD_LABELS.get(fid, f"fold_{fid}")] = {
                "n_days": float(int(np.sum(rm))), "cal_crps": float(cal_s["crps"]), "cal_winkler": float(cal_s["winkler"]),
                "cal_fz0": float(cal_s["fz0"]), "cal_coverage": float(cal_s["coverage"]), "cal_es": float(cal_s["es"]),
                "raw_crps": float(raw_s["crps"]), "raw_winkler": float(raw_s["winkler"]), "raw_fz0": float(raw_s["fz0"]),
                "raw_coverage": float(raw_s["coverage"]), "raw_es": float(raw_s["es"]),
                "dq_h1_pass_rate": (dq_ok / float(n_ev)) if n_ev > 0 else 0.0,
            }
        out[name] = m_folds
    return out


def _basel_h1_stats(
    q_h1: np.ndarray, y_h1: np.ndarray, vm: np.ndarray, taus: np.ndarray, alpha: float, window: int,
    fold_boundaries: Sequence[int] | None = None,
) -> dict[str, float]:
    beta = 0.5 * float(alpha)
    i1 = _find_quantile_index(taus, 0.01 if float(np.min(np.abs(taus - 0.01))) <= 1e-6 else beta)
    i5 = _find_quantile_index(taus, 0.05 if float(np.min(np.abs(taus - 0.05))) <= 1e-6 else beta)
    es_b = 0.025 if float(np.min(np.abs(taus - 0.025))) <= 1e-6 else beta
    v1, v5, es25 = q_h1[..., i1], q_h1[..., i5], np.abs(_sc.trapezoidal_es(q_h1, taus.tolist(), beta=es_b))
    segs = _et._resolve_fold_segments(int(q_h1.shape[0]), fold_boundaries)
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(q_h1.shape[1]):
        for s, e in segs:
            mk = vm[s:e, k] & np.isfinite(y_h1[s:e, k]) & np.isfinite(v1[s:e, k]) & np.isfinite(v5[s:e, k]) & np.isfinite(es25[s:e, k])
            if (nv := int(np.sum(mk))) == 0:
                continue
            yk_s, v1_s, v5_s, es_s = y_h1[s:e, k][mk], v1[s:e, k][mk], v5[s:e, k][mk], es25[s:e, k][mk]
            h1, h5 = (yk_s < v1_s).astype(np.int64), (yk_s < v5_s).astype(np.int64)
            av1 = np.maximum(-v1_s, 0.0)
            if nv >= window:
                c1, c5 = np.concatenate(([0], np.cumsum(h1))), np.concatenate(([0], np.cumsum(h5)))
                cv, ce = np.concatenate(([0.0], np.cumsum(av1))), np.concatenate(([0.0], np.cumsum(es_s)))
                b1, b5 = c1[window:] - c1[:-window], (c5[window:] - c5[:-window]).astype(np.float64)
                mv1, mes = (cv[window:] - cv[:-window]) / float(window), (ce[window:] - ce[:-window]) / float(window)
            else:
                b1 = np.array([round(int(np.sum(h1)) * float(window) / float(nv))], dtype=np.int64)
                b5 = np.array([float(round(int(np.sum(h5)) * float(window) / float(nv)))], dtype=np.float64)
                mv1, mes = np.array([float(np.mean(av1))], dtype=np.float64), np.array([float(np.mean(es_s))], dtype=np.float64)
            mult = np.where(b1 <= 4, 3.00, np.where(b1 >= 10, 4.00, np.vectorize(lambda x: _AMBER_PLUS.get(int(x), 3.00), otypes=[np.float64])(b1)))
            rows.append((b1, b5, mult, mult * mv1, mes))
    if not rows:
        return {"green_zone_share": 0.0, "amber_zone_share": 0.0, "red_zone_share": 0.0, "mean_multiplier_k": 3.0, "mean_var_1pct_breaches_250d": 0.0, "mean_var_5pct_breaches_250d": 0.0, "mean_implied_capital_var": 0.0, "mean_stressed_es_250bp": 0.0, "n_asset_windows": 0.0}
    b1_c, b5_c, m_c, cap_c, es_c = (np.concatenate([r[i] for r in rows]) for i in range(5))
    return {
        "green_zone_share": float(np.mean(b1_c <= 4)), "amber_zone_share": float(np.mean((b1_c >= 5) & (b1_c <= 9))),
        "red_zone_share": float(np.mean(b1_c >= 10)), "mean_multiplier_k": float(np.mean(m_c)),
        "mean_var_1pct_breaches_250d": float(np.mean(b1_c)), "mean_var_5pct_breaches_250d": float(np.mean(b5_c)),
        "mean_implied_capital_var": float(np.mean(cap_c)), "mean_stressed_es_250bp": float(np.mean(es_c)),
        "n_asset_windows": float(b1_c.size),
    }


def compute_basel_traffic_light_audit(
    stitched_by_model: Mapping[str, Mapping[str, np.ndarray]], *,
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10, window: int = 250,
) -> dict[str, dict[str, float]]:
    """Seam-free 250-day rolling 1%-VaR traffic-light proxy, multiplier k, and 2.5%-ES audit."""
    if int(window) < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    taus = _validate_quantiles(quantiles)
    out: dict[str, dict[str, float]] = {}
    for name, st in stitched_by_model.items():
        raw_p, cal_p, targets, vm, _, _, _ = _extract_stitched_arrays(st, taus, alpha)
        f_bounds = _derive_fold_boundaries(st, int(raw_p.shape[0]))
        cal_b = _basel_h1_stats(cal_p[:, :, 0, :], targets[:, :, 0], vm, taus, alpha, int(window), fold_boundaries=f_bounds)
        raw_b = _basel_h1_stats(raw_p[:, :, 0, :], targets[:, :, 0], vm, taus, alpha, int(window), fold_boundaries=f_bounds)
        out[name] = {**cal_b, **{f"raw_{k}": v for k, v in raw_b.items() if k != "n_asset_windows"}}
    return out


def _loss_cubes(preds: np.ndarray, targets: np.ndarray, vm: np.ndarray, lower: np.ndarray, upper: np.ndarray, es: np.ndarray, taus: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    beta = 0.5 * float(alpha)
    u = targets[..., None] - preds
    pin_2x = 2.0 * np.mean(np.maximum(taus * u, (taus - 1.0) * u), axis=-1)
    wql = np.empty_like(pin_2x)
    for hi in range(targets.shape[2]):
        m_hi = vm & np.isfinite(targets[:, :, hi])
        scale = max(float(np.mean(np.abs(targets[:, :, hi])[m_hi])) if bool(np.any(m_hi)) else 0.0, 1e-8)
        wql[:, :, hi] = pin_2x[:, :, hi] / scale
    return {
        "fz0": _sc.patton_fz0_loss(targets, lower, -es, beta=beta),
        "fzg": _sc.patton_fzg_loss(targets, lower, -es, beta=beta),
        "wql": wql,
        "winkler": _sc.winkler_interval_score(lower, upper, targets, alpha=alpha),
        "crps": _sc.trapezoidal_crps(preds, targets, taus.tolist()),
    }


def _compute_panel_loss_cubes(stitched: Mapping[str, np.ndarray], taus: np.ndarray, alpha: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    _, cal_p, targets, vm, lc, uc, esc = _extract_stitched_arrays(stitched, taus, alpha)
    return _loss_cubes(cal_p, targets, vm, lc, uc, esc, taus, alpha), vm


def _resolve_gw_instruments(stitched_ref: Mapping[str, np.ndarray], valid_mask: np.ndarray) -> np.ndarray | None:
    t_oos = int(valid_mask.shape[0])
    keep = np.any(valid_mask, axis=1)
    cols: list[np.ndarray] = []
    for key in ("msg_vol", "sigma"):
        if key in stitched_ref and stitched_ref[key] is not None:
            raw = np.asarray(stitched_ref[key], dtype=np.float64)
            arr = _reduce_sigma_to_1d(raw, valid_mask, name="sigma") if (key == "sigma" and raw.ndim in (2, 3)) else raw
            if arr.shape != (t_oos,):
                raise ValueError(f"{key} must have shape ({t_oos},), got {arr.shape}")
            cols.append(arr[keep])
    return np.column_stack([np.ones(int(np.sum(keep)), dtype=np.float64), *cols]) if cols else None


def _run_pairwise_and_holm(
    loss_cubes: Mapping[str, Mapping[str, np.ndarray]], *, model_names: Sequence[str], reference_model: str,
    active_horizons: Sequence[int], joint_valid: np.ndarray, instruments: np.ndarray | None,
    hac_mode: _et.HACMode = "auto_nw94", hln_adjust: bool = True,
    fold_boundaries: Sequence[int] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    pairwise: dict[str, dict[str, Any]] = {}
    others = [n for n in model_names if n != reference_model]
    for other in others:
        pairwise[other] = {}
        for h_int in active_horizons:
            hi, hk = h_int - 1, f"h{h_int}"
            pairwise[other][hk] = {}
            for m in _COMPARISON_METRICS:
                dm = _et.panel_diebold_mariano(loss_cubes[other][m][:, :, hi], loss_cubes[reference_model][m][:, :, hi], horizon=h_int, alternative="two-sided", valid_mask=joint_valid, hac_mode=hac_mode, hln_adjust=hln_adjust, fold_boundaries=fold_boundaries)
                gw = _et.panel_giacomini_white(loss_cubes[other][m][:, :, hi], loss_cubes[reference_model][m][:, :, hi], instruments=instruments, horizon=h_int, valid_mask=joint_valid, hac_mode=hac_mode, fold_boundaries=fold_boundaries)
                pairwise[other][hk][m] = {
                    "dm_statistic": float(dm["statistic"]), "dm_p_value": float(dm["p_value"]), "dm_mean_diff": float(dm["mean_diff"]),
                    "dm_hac_se": float(dm["hac_se"]), "dm_lags": float(dm["lags"]), "dm_hln_factor": float(dm["hln_factor"]),
                    "gw_statistic": float(gw["statistic"]), "gw_p_value": float(gw["p_value"]), "gw_df": float(gw["df"]), "gw_lags": float(gw["lags"]),
                }
    holm_summary: dict[str, dict[str, Any]] = {}
    if others and active_horizons:
        for m in _COMPARISON_METRICS:
            k_ord = [(o, f"h{h}") for o in others for h in active_horizons]
            dm_h = _et.holm_bonferroni([float(pairwise[o][hk][m]["dm_p_value"]) for o, hk in k_ord], alpha=_PASS_RATE_ALPHA)
            gw_h = _et.holm_bonferroni([float(pairwise[o][hk][m]["gw_p_value"]) for o, hk in k_ord], alpha=_PASS_RATE_ALPHA)
            fam: dict[str, dict[str, Any]] = {}
            for idx, (o, hk) in enumerate(k_ord):
                entry = {
                    "dm_p_value_holm": float(dm_h["adjusted_p_values"][idx]), "dm_reject_holm": bool(dm_h["reject"][idx]),
                    "gw_p_value_holm": float(gw_h["adjusted_p_values"][idx]), "gw_reject_holm": bool(gw_h["reject"][idx]),
                }
                pairwise[o][hk][m].update(entry)
                fam[f"{o}_{hk}"] = dict(entry)
            holm_summary[m] = fam
    return pairwise, holm_summary


def _run_mcs_suite(
    loss_cubes: Mapping[str, Mapping[str, np.ndarray]], *, model_names: Sequence[str],
    active_horizons: Sequence[int], joint_valid: np.ndarray, keep_days: np.ndarray,
    alpha: float, n_boot: int, seed: int, fold_boundaries: Sequence[int] | None = None,
) -> dict[str, dict[str, Any]]:
    mcs_bounds = _et._remap_fold_boundaries(keep_days, fold_boundaries)
    mcs_results: dict[str, dict[str, Any]] = {}
    for h_int in active_horizons:
        hi, hk = h_int - 1, f"h{h_int}"
        mcs_results[hk] = {}
        for m in _COMPARISON_METRICS:
            ld = {n: np.where(joint_valid[keep_days], loss_cubes[n][m][keep_days, :, hi], np.nan) for n in model_names}
            mr = _et.model_confidence_set(ld, alpha=alpha, horizon=h_int, n_boot=n_boot, block_len=None, seed=seed + h_int, fold_boundaries=mcs_bounds)
            mcs_results[hk][m] = {
                "mcs_names": list(mr["mcs_names"]),
                "p_values_by_name": {str(k): float(v) for k, v in mr["p_values_by_name"].items()},
                "elimination_order": [model_names[int(i)] for i in mr["elimination_order"]],
                "alpha": float(mr["alpha"]),
                "block_len": int(mr["block_len"]),
            }
    return mcs_results


def compare_stitched_oos_models(
    stitched_by_model: Mapping[str, Mapping[str, np.ndarray]], *, reference_model: str,
    reference_models: Sequence[str] | None = None, quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10, anchor_horizons: Sequence[int] = (1, 5, 10), mc_samples: int = 2500, n_boot: int = 1000,
    seed: int = 0, tail_mode: _cqr.TailShiftMode = "flat", hac_mode: _et.HACMode = "auto_nw94", hln_adjust: bool = True,
    combination_mode: _et.CombinationMode = "hommel", gamma: float | None = None, window_size: int | None = None,
    calibration_mode: str | None = None, excluded_tickers: Sequence[str] | None = None,
    pareto_tail: bool = False,
) -> dict[str, Any]:
    """Audit each model and run raw + calibrated pairwise DM/GW (seam-free NW-HAC), Holm, MCS, per-fold, and Basel proxy suites."""
    if not stitched_by_model:
        raise ValueError("stitched_by_model must be non-empty")
    ref_list = list(dict.fromkeys([reference_model, *(reference_models or ())]))
    for ref in ref_list:
        if ref not in stitched_by_model:
            raise KeyError(f"reference model {ref!r} not in {list(stitched_by_model)}")
    if tail_mode not in _cqr._TAIL_SHIFT_MODES or hac_mode not in _et.VALID_HAC_MODES or combination_mode not in _et.VALID_COMBINATION_MODES:
        raise ValueError(f"Unsupported tail_mode={tail_mode!r}, hac_mode={hac_mode!r}, or combination_mode={combination_mode!r}")

    taus = _validate_quantiles(quantiles)
    model_names = list(stitched_by_model.keys())
    audits: dict[str, dict[str, float]] = {}
    cal_cubes_all: dict[str, dict[str, np.ndarray]] = {}
    raw_cubes_all: dict[str, dict[str, np.ndarray]] = {}
    valid_masks: dict[str, np.ndarray] = {}
    ref_shape: tuple[int, int, int] | None = None
    beta = 0.5 * float(alpha)
    low_i, high_i = _find_quantile_index(taus, beta), _find_quantile_index(taus, 1.0 - beta)

    for name in model_names:
        st = stitched_by_model[name]
        audits[name] = audit_stitched_oos_model(
            st, quantiles=taus.tolist(), alpha=alpha, anchor_horizons=anchor_horizons,
            mc_samples=mc_samples, seed=seed, hac_mode=hac_mode, combination_mode=combination_mode,
            pareto_tail=pareto_tail,
        )
        raw_p, cal_p, targets, vm, lc, uc, esc = _extract_stitched_arrays(st, taus, alpha)
        cc = _loss_cubes(cal_p, targets, vm, lc, uc, esc, taus, alpha)
        rc = _loss_cubes(raw_p, targets, vm, raw_p[..., low_i], raw_p[..., high_i], _sc.trapezoidal_es(raw_p, taus.tolist(), beta=beta), taus, alpha)
        if ref_shape is not None and cc["fz0"].shape != ref_shape:
            raise ValueError(f"Model {name!r} panel shape {cc['fz0'].shape} != {ref_shape}")
        ref_shape = cc["fz0"].shape
        cal_cubes_all[name], raw_cubes_all[name], valid_masks[name] = cc, rc, vm

    assert ref_shape is not None
    t_oos, _, n_horizons = ref_shape
    ref_st = stitched_by_model[reference_model]
    fold_boundaries = _derive_fold_boundaries(ref_st, int(t_oos))
    act_h = [int(h) for h in anchor_horizons if 1 <= int(h) <= n_horizons]
    joint_valid = valid_masks[reference_model].copy()
    for name in model_names:
        joint_valid &= valid_masks[name]
        for cb in (cal_cubes_all[name], raw_cubes_all[name]):
            for m in _COMPARISON_METRICS:
                for h_int in act_h:
                    joint_valid &= np.isfinite(cb[m][:, :, h_int - 1])
    keep_days = np.any(joint_valid, axis=1)
    if not np.any(keep_days):
        raise ValueError("No valid days shared across models for panel comparison")

    pw_by_ref, hm_by_ref, pw_raw_by_ref, hm_raw_by_ref = {}, {}, {}, {}
    inst_primary: np.ndarray | None = None
    for ref in ref_list:
        inst_r = _resolve_gw_instruments(stitched_by_model[ref], joint_valid)
        if ref == reference_model:
            inst_primary = inst_r
        pw_by_ref[ref], hm_by_ref[ref] = _run_pairwise_and_holm(cal_cubes_all, model_names=model_names, reference_model=ref, active_horizons=act_h, joint_valid=joint_valid, instruments=inst_r, hac_mode=hac_mode, hln_adjust=hln_adjust, fold_boundaries=fold_boundaries)
        pw_raw_by_ref[ref], hm_raw_by_ref[ref] = _run_pairwise_and_holm(raw_cubes_all, model_names=model_names, reference_model=ref, active_horizons=act_h, joint_valid=joint_valid, instruments=inst_r, hac_mode=hac_mode, hln_adjust=hln_adjust, fold_boundaries=fold_boundaries)
    mcs = _run_mcs_suite(cal_cubes_all, model_names=model_names, active_horizons=act_h, joint_valid=joint_valid, keep_days=keep_days, alpha=alpha, n_boot=n_boot, seed=seed, fold_boundaries=fold_boundaries)
    mcs_r = _run_mcs_suite(raw_cubes_all, model_names=model_names, active_horizons=act_h, joint_valid=joint_valid, keep_days=keep_days, alpha=alpha, n_boot=n_boot, seed=seed, fold_boundaries=fold_boundaries)

    eff_sm = str(np.asarray(ref_st["effective_score_scale_mode"]).item()) if "effective_score_scale_mode" in ref_st else "none"
    sig_cal_p = bool(np.all(np.asarray(ref_st["sigma_cal_present"], dtype=bool))) if "sigma_cal_present" in ref_st else False
    eff_tm = str(np.asarray(ref_st["tail_mode"]).item()) if ("tail_mode" in ref_st and str(tail_mode) == "flat") else str(tail_mode)
    eff_ucs = str(np.asarray(ref_st["unified_cal_scale"]).item()) if "unified_cal_scale" in ref_st else "model_native"
    eff_psl = float(np.asarray(ref_st["pool_shrink_lambda"]).item()) if "pool_shrink_lambda" in ref_st else 0.0
    eff_nob = bool(np.asarray(ref_st["non_overlapping_blocks"]).item()) if "non_overlapping_blocks" in ref_st else False
    eff_gamma = float(gamma) if gamma is not None else (float(np.asarray(ref_st["gamma"]).item()) if "gamma" in ref_st else None)
    eff_win = int(window_size) if window_size is not None else (int(np.asarray(ref_st["window_size"]).item()) if "window_size" in ref_st else None)
    eff_cm = str(calibration_mode) if calibration_mode is not None else (str(np.asarray(ref_st["calibration_mode"]).item()) if "calibration_mode" in ref_st else None)
    excl_list = [str(t) for t in excluded_tickers] if excluded_tickers is not None else []
    return {
        "reference_model": reference_model, "reference_models": ref_list, "models": audits,
        "pairwise": pw_by_ref[reference_model], "holm": hm_by_ref[reference_model], "mcs": mcs,
        "pairwise_raw": pw_raw_by_ref[reference_model], "holm_raw": hm_raw_by_ref[reference_model], "mcs_raw": mcs_r,
        "pairwise_by_reference": pw_by_ref, "holm_by_reference": hm_by_ref,
        "pairwise_raw_by_reference": pw_raw_by_ref, "holm_raw_by_reference": hm_raw_by_ref,
        "per_fold": compute_per_fold_oos_breakdown(stitched_by_model, quantiles=taus.tolist(), alpha=alpha, mc_samples=mc_samples, seed=seed, combination_mode=combination_mode),
        "basel_traffic_light": compute_basel_traffic_light_audit(stitched_by_model, quantiles=taus.tolist(), alpha=alpha),
        "config": {
            "alpha": float(alpha), "anchor_horizons": act_h, "mc_samples": int(mc_samples), "n_boot": int(n_boot),
            "seed": int(seed), "n_oos_days": int(t_oos), "gw_has_instruments": bool(inst_primary is not None),
            "effective_score_scale_mode": eff_sm, "sigma_cal_present": sig_cal_p, "tail_mode": eff_tm,
            "hac_mode": str(hac_mode), "hln_adjust": bool(hln_adjust), "unified_cal_scale": eff_ucs,
            "pool_shrink_lambda": eff_psl, "non_overlapping_blocks": eff_nob,
            "gamma": eff_gamma, "window_size": eff_win, "calibration_mode": eff_cm,
            "combination_mode": str(combination_mode), "excluded_tickers": excl_list,
            "fold_boundaries": list(fold_boundaries) if fold_boundaries is not None else None,
            "pareto_tail": bool(pareto_tail),
        },
    }


run_oos_evaluation = compare_stitched_oos_models


def _sanitize_json_tree(obj: Any) -> tuple[Any, bool]:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj, False
    if isinstance(obj, float):
        return (obj, False) if math.isfinite(obj) else (None, True)
    if isinstance(obj, (np.generic, np.ndarray)):
        return _sanitize_json_tree(obj.item() if isinstance(obj, np.generic) else obj.tolist())
    if isinstance(obj, Mapping):
        pairs = [(str(k), *_sanitize_json_tree(v)) for k, v in obj.items()]
        return {k: v for k, v, _ in pairs}, any(hn for _, _, hn in pairs)
    if isinstance(obj, (list, tuple)):
        items = [_sanitize_json_tree(it) for it in obj]
        return [v for v, _ in items], any(hn for _, hn in items)
    return str(obj), False


def _write_json_atomic(target_path: Path, payload: Mapping[str, Any]) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}-", suffix=".tmp", dir=target_path.parent)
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


def _build_flat_summary_metrics(report: Mapping[str, Any], *, reference_model: str) -> dict[str, float | int | bool | None]:
    models_dict: Mapping[str, Mapping[str, float]] = report["models"]
    flat: dict[str, float | int | bool | None] = {"n_models": len(models_dict), **{str(k): float(v) for k, v in models_dict[reference_model].items()}}
    cfg_d: Mapping[str, Any] = report.get("config", {})
    flat["gw_has_instruments"] = bool(cfg_d.get("gw_has_instruments", False))
    flat["sigma_cal_present"] = bool(cfg_d.get("sigma_cal_present", False))

    for pref, mcs_k, legacy in (("cal", "mcs", True), ("raw", "mcs_raw", False)):
        for hk, m_map in report.get(mcs_k, {}).items():
            for mn, entry in m_map.items():
                p_by_n = entry["p_values_by_name"]
                in_m, ref_p = bool(reference_model in entry["mcs_names"]), float(p_by_n[reference_model])
                comp_ps = [float(p) for n, p in p_by_n.items() if n != reference_model]
                if legacy:
                    flat[f"ref_mcs_{mn}_{hk}"], flat[f"ref_mcs_p_{mn}_{hk}"] = in_m, ref_p
                flat[f"{pref}_mcs_{mn}_{hk}"], flat[f"{pref}_mcs_p_{mn}_{hk}"] = in_m, ref_p
                flat[f"best_comp_{pref}_mcs_p_{mn}_{hk}"] = max(comp_ps) if comp_ps else 0.0

    for pref, pk in (("cal", "pairwise"), ("raw", "pairwise_raw")):
        for other, h_map in report.get(pk, {}).items():
            for hk, m_map in h_map.items():
                for mn, rec in m_map.items():
                    flat[f"{pref}_dm_p_holm_{other}_{mn}_{hk}"] = float(rec["dm_p_value_holm"])
                    flat[f"{pref}_gw_p_holm_{other}_{mn}_{hk}"] = float(rec["gw_p_value_holm"])
    return flat


def run_oos_evaluation_and_emit_summary(
    run_id: str, stitched_by_model: Mapping[str, Mapping[str, np.ndarray]], *, reference_model: str,
    reference_models: Sequence[str] | None = None, runs_dir: Path | str = Path("artifacts/runs"),
    quantiles: Sequence[float] = STAGE1_QUANTILES, alpha: float = 0.10, anchor_horizons: Sequence[int] = (1, 5, 10),
    mc_samples: int = 2500, n_boot: int = 1000, seed: int = 0, tail_mode: _cqr.TailShiftMode = "flat",
    hac_mode: _et.HACMode = "auto_nw94", hln_adjust: bool = True, aci_gamma_grid: Mapping[str, Any] | None = None,
    combination_mode: _et.CombinationMode = "hommel", gamma: float | None = None, window_size: int | None = None,
    calibration_mode: str | None = None, excluded_tickers: Sequence[str] | None = None,
    pareto_tail: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Run OOS evaluation, write ``oos_report.json``, and emit deterministic ``summary.json``."""
    try:
        report = compare_stitched_oos_models(
            stitched_by_model, reference_model=reference_model, reference_models=reference_models, quantiles=quantiles,
            alpha=alpha, anchor_horizons=anchor_horizons, mc_samples=mc_samples, n_boot=n_boot, seed=seed,
            tail_mode=tail_mode, hac_mode=hac_mode, hln_adjust=hln_adjust, combination_mode=combination_mode,
            gamma=gamma, window_size=window_size, calibration_mode=calibration_mode, excluded_tickers=excluded_tickers,
            pareto_tail=pareto_tail,
        )
        if aci_gamma_grid is not None:
            report["aci_gamma_grid"] = aci_gamma_grid
        clean_report, has_nan = _sanitize_json_tree(report)
        flat = _build_flat_summary_metrics(clean_report, reference_model=reference_model)
        _write_json_atomic(Path(runs_dir) / run_id.strip() / "oos_report.json", clean_report)
        summary_path = write_run_summary(run_id, flat, status="ok", nan_detected=has_nan, runs_dir=runs_dir)
        return clean_report, summary_path
    except Exception as exc:
        write_run_summary(run_id, {}, status=classify_exception_status(exc), runs_dir=runs_dir)
        raise
