"""Synthetic smoke and invariant tests for Axis 4 calibration modes (C0, C1, C2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from scripts.compare_runs import load_run_summary
from scripts.run_stage1_oos_eval import main as cli_main
from src.evaluation.asymmetric_cqr_aci import (
    CALIBRATION_MODES,
    AsymmetricCQRACIResult,
    _trapezoidal_left_tail_es,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_raw_passthrough,
    calibrate_panel_static_split_cqr,
    finite_sample_conformal_quantile,
)
from src.evaluation.oos_pipeline import FoldPredictions, stitch_calibrated_oos_folds
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke


def _make_synthetic_panel(
    *,
    seed: int,
    t_val: int = 60,
    t_test: int = 45,
    n_tickers: int = 3,
    n_horizons: int = 10,
    bias: float = 0.0,
    scale_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)
    horizons = np.arange(1, n_horizons + 1, dtype=np.float64)
    sigma_h = 0.015 * np.sqrt(horizons)

    def _split(t_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.normal(0.0, 1.0, size=(t_len, n_tickers, n_horizons)) * sigma_h[None, None, :]
        q = (
            bias
            + scale_mult * sigma_h[None, None, :, None] * z_taus[None, None, None, :]
            + rng.normal(0.0, 0.001, size=(t_len, n_tickers, n_horizons, taus.size))
        )
        q = np.sort(q, axis=-1)
        valid = np.ones((t_len, n_tickers), dtype=bool)
        return q, y, valid

    val_q, val_y, val_mask = _split(t_val)
    test_q, test_y, test_mask = _split(t_test)
    return val_q, val_y, val_mask, test_q, test_y, test_mask


def test_calibration_modes_constant() -> None:
    assert CALIBRATION_MODES == frozenset(
        {"raw", "static_split_cqr", "asymmetric_cqr_aci", "vol_scaled_cqr_aci"}
    )


def test_c0_raw_passthrough_zero_shift_and_identities() -> None:
    _, _, _, test_q, test_y, test_mask = _make_synthetic_panel(seed=11, scale_mult=0.7)
    test_mask[3, 1] = False

    res = calibrate_panel_raw_passthrough(
        test_q,
        test_y,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        test_valid_mask=test_mask,
    )
    assert isinstance(res, AsymmetricCQRACIResult)

    idx_low = STAGE1_QUANTILES.index(0.05)
    idx_high = STAGE1_QUANTILES.index(0.95)
    es_raw = _trapezoidal_left_tail_es(test_q, STAGE1_QUANTILES, beta=0.05)

    np.testing.assert_array_equal(res.eta_left, 0.0)
    np.testing.assert_array_equal(res.eta_right, 0.0)
    np.testing.assert_array_equal(res.lower_cal, test_q[..., idx_low])
    np.testing.assert_array_equal(res.upper_cal, test_q[..., idx_high])
    np.testing.assert_allclose(res.alpha_left_traj, 0.05)
    np.testing.assert_allclose(res.alpha_right_traj, 0.05)
    assert res.es_cal is not None
    np.testing.assert_allclose(res.es_cal, es_raw, atol=1e-12)
    assert res.quantiles_cal is not None
    np.testing.assert_array_equal(res.quantiles_cal, test_q)

    assert res.summary["mean_eta_left"] == 0.0
    assert res.summary["mean_eta_right"] == 0.0
    assert res.summary["gamma"] == 0.0
    assert math.isclose(res.summary["picp_cal"], res.summary["picp_raw"], rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(res.summary["mpiw_cal"], res.summary["mpiw_raw"], rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(
        res.summary["mean_es_cal"], res.summary["mean_es_raw"], rel_tol=0.0, abs_tol=1e-12
    )


def test_c1_static_split_cqr_constant_eta_zero_leakage_and_ticker_isolation() -> None:
    val_q, val_y, val_mask, test_q, test_y, test_mask = _make_synthetic_panel(
        seed=23, t_val=70, t_test=40, n_tickers=3, n_horizons=10, scale_mult=0.5
    )
    val_mask[5, 0] = False
    val_y[12, 2, 4] = np.nan
    test_mask[7, 1] = False

    res = calibrate_panel_static_split_cqr(
        val_q,
        val_y,
        test_q,
        test_y,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        val_valid_mask=val_mask,
        test_valid_mask=test_mask,
    )
    assert isinstance(res, AsymmetricCQRACIResult)
    t_test, n_tickers, n_horizons, n_q = test_q.shape
    assert res.lower_cal.shape == (t_test, n_tickers, n_horizons)
    assert res.upper_cal.shape == (t_test, n_tickers, n_horizons)
    assert res.eta_left.shape == (t_test, n_tickers, n_horizons)
    assert res.eta_right.shape == (t_test, n_tickers, n_horizons)
    assert res.es_cal is not None and res.es_cal.shape == (t_test, n_tickers, n_horizons)
    assert res.quantiles_cal is not None and res.quantiles_cal.shape == (
        t_test,
        n_tickers,
        n_horizons,
        n_q,
    )

    # Constant eta over Test time axis t and constant alpha_traj == alpha/2 (zero online ACI).
    np.testing.assert_array_equal(
        res.eta_left, np.broadcast_to(res.eta_left[:1, :, :], res.eta_left.shape)
    )
    np.testing.assert_array_equal(
        res.eta_right, np.broadcast_to(res.eta_right[:1, :, :], res.eta_right.shape)
    )
    np.testing.assert_allclose(res.alpha_left_traj, 0.05)
    np.testing.assert_allclose(res.alpha_right_traj, 0.05)
    assert res.summary["gamma"] == 0.0

    # Exact parity against finite_sample_conformal_quantile on Val-2 residuals per (k, h).
    idx_low = STAGE1_QUANTILES.index(0.05)
    idx_high = STAGE1_QUANTILES.index(0.95)
    for k in range(n_tickers):
        for h_idx in range(n_horizons):
            e_l = val_q[:, k, h_idx, idx_low] - val_y[:, k, h_idx]
            e_r = val_y[:, k, h_idx] - val_q[:, k, h_idx, idx_high]
            valid_kh = val_mask[:, k] & np.isfinite(e_l) & np.isfinite(e_r)
            exp_l = finite_sample_conformal_quantile(e_l[valid_kh], 0.05)
            exp_r = finite_sample_conformal_quantile(e_r[valid_kh], 0.05)
            np.testing.assert_allclose(res.eta_left[:, k, h_idx], exp_l, atol=1e-12)
            np.testing.assert_allclose(res.eta_right[:, k, h_idx], exp_r, atol=1e-12)

    # Exact tail-shift and ES identities.
    es_raw = _trapezoidal_left_tail_es(test_q, STAGE1_QUANTILES, beta=0.05)
    np.testing.assert_allclose(res.es_cal, es_raw + res.eta_left, atol=1e-12)
    np.testing.assert_allclose(
        _trapezoidal_left_tail_es(res.quantiles_cal, STAGE1_QUANTILES, beta=0.05),
        res.es_cal,
        atol=1e-12,
    )
    np.testing.assert_allclose(res.lower_cal, test_q[..., idx_low] - res.eta_left, atol=1e-12)
    np.testing.assert_allclose(res.upper_cal, test_q[..., idx_high] + res.eta_right, atol=1e-12)

    tau_arr = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    middle_mask = (tau_arr > 0.05 + 1e-9) & (tau_arr < 0.95 - 1e-9)
    np.testing.assert_array_equal(res.quantiles_cal[..., middle_mask], test_q[..., middle_mask])

    # Zero Test leakage: arbitrary perturbation of test_targets cannot change calibrated intervals/shifts.
    test_y_pert = np.full_like(test_y, 123.456)
    test_y_pert[::3, :, :] = np.nan
    res_test_pert = calibrate_panel_static_split_cqr(
        val_q,
        val_y,
        test_q,
        test_y_pert,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        val_valid_mask=val_mask,
        test_valid_mask=test_mask,
    )
    np.testing.assert_array_equal(res_test_pert.eta_left, res.eta_left)
    np.testing.assert_array_equal(res_test_pert.eta_right, res.eta_right)
    np.testing.assert_array_equal(res_test_pert.lower_cal, res.lower_cal)
    np.testing.assert_array_equal(res_test_pert.upper_cal, res.upper_cal)
    assert res_test_pert.es_cal is not None and res.es_cal is not None
    np.testing.assert_array_equal(res_test_pert.es_cal, res.es_cal)
    assert res_test_pert.quantiles_cal is not None and res.quantiles_cal is not None
    np.testing.assert_array_equal(res_test_pert.quantiles_cal, res.quantiles_cal)

    # Strict ticker isolation: corrupting ticker k=1 leaves k=0 and k=2 bit-identical.
    val_q_p = val_q.copy()
    val_y_p = val_y.copy()
    val_mask_p = val_mask.copy()
    test_q_p = test_q.copy()
    test_y_p = test_y.copy()
    test_mask_p = test_mask.copy()
    val_q_p[:, 1, :, :] += 10.0
    val_y_p[:, 1, :] = -25.0
    val_mask_p[::2, 1] = False
    test_q_p[:, 1, :, :] -= 4.0
    test_y_p[:, 1, :] = 15.0
    test_mask_p[:, 1] = False

    res_ticker_pert = calibrate_panel_static_split_cqr(
        val_q_p,
        val_y_p,
        test_q_p,
        test_y_p,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        val_valid_mask=val_mask_p,
        test_valid_mask=test_mask_p,
    )
    for k in (0, 2):
        np.testing.assert_array_equal(res_ticker_pert.eta_left[:, k, :], res.eta_left[:, k, :])
        np.testing.assert_array_equal(res_ticker_pert.eta_right[:, k, :], res.eta_right[:, k, :])
        np.testing.assert_array_equal(res_ticker_pert.lower_cal[:, k, :], res.lower_cal[:, k, :])
        np.testing.assert_array_equal(res_ticker_pert.upper_cal[:, k, :], res.upper_cal[:, k, :])
        assert res_ticker_pert.es_cal is not None
        np.testing.assert_array_equal(res_ticker_pert.es_cal[:, k, :], res.es_cal[:, k, :])
        assert res_ticker_pert.quantiles_cal is not None
        np.testing.assert_array_equal(
            res_ticker_pert.quantiles_cal[:, k, :, :], res.quantiles_cal[:, k, :, :]
        )

    # All-masked Val-2 ticker falls back cleanly to zero shift.
    val_mask_zero = val_mask.copy()
    val_mask_zero[:, 1] = False
    res_zero = calibrate_panel_static_split_cqr(
        val_q,
        val_y,
        test_q,
        test_y,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        val_valid_mask=val_mask_zero,
        test_valid_mask=test_mask,
    )
    np.testing.assert_array_equal(res_zero.eta_left[:, 1, :], 0.0)
    np.testing.assert_array_equal(res_zero.eta_right[:, 1, :], 0.0)


def test_oos_pipeline_stitching_dispatches_all_axis4_modes() -> None:
    folds: list[FoldPredictions] = []
    for fid in (1, 2, 3):
        val_q, val_y, val_m, test_q, test_y, test_m = _make_synthetic_panel(
            seed=100 + fid, t_val=50, t_test=40, n_tickers=3, n_horizons=10, scale_mult=0.5
        )
        folds.append(
            FoldPredictions(
                fold_id=fid,
                val2_preds=val_q,
                val2_targets=val_y,
                val2_valid=val_m,
                test_preds=test_q,
                test_targets=test_y,
                test_valid=test_m,
            )
        )

    stitched_default = stitch_calibrated_oos_folds(folds, window_size=30)
    stitched_c2 = stitch_calibrated_oos_folds(
        folds, window_size=30, calibration_mode="asymmetric_cqr_aci"
    )
    for key in ("cal_preds", "lower_cal", "upper_cal", "es_cal", "eta_left", "eta_right"):
        np.testing.assert_array_equal(stitched_default[key], stitched_c2[key])

    stitched_c0 = stitch_calibrated_oos_folds(folds, calibration_mode="raw")
    np.testing.assert_array_equal(stitched_c0["cal_preds"], stitched_c0["raw_preds"])
    np.testing.assert_array_equal(stitched_c0["eta_left"], 0.0)
    np.testing.assert_array_equal(stitched_c0["eta_right"], 0.0)

    stitched_c1 = stitch_calibrated_oos_folds(folds, calibration_mode="static_split_cqr")
    fold_ids = stitched_c1["fold_ids"]
    for fid in (1, 2, 3):
        f_mask = fold_ids == fid
        eta_l_f = stitched_c1["eta_left"][f_mask]
        eta_r_f = stitched_c1["eta_right"][f_mask]
        np.testing.assert_array_equal(eta_l_f, np.broadcast_to(eta_l_f[:1], eta_l_f.shape))
        np.testing.assert_array_equal(eta_r_f, np.broadcast_to(eta_r_f[:1], eta_r_f.shape))
    np.testing.assert_allclose(stitched_c1["alpha_left_traj"], 0.05)
    np.testing.assert_allclose(stitched_c1["alpha_right_traj"], 0.05)

    # Fold 2 Val-2 perturbation under C1 leaves Fold 1 and Fold 3 bit-identical.
    f2 = folds[1]
    pert_f2 = FoldPredictions(
        fold_id=f2.fold_id,
        val2_preds=f2.val2_preds - 5.0,
        val2_targets=f2.val2_targets + 10.0,
        val2_valid=f2.val2_valid,
        test_preds=f2.test_preds,
        test_targets=f2.test_targets,
        test_valid=f2.test_valid,
    )
    stitched_c1_pert = stitch_calibrated_oos_folds(
        [folds[0], pert_f2, folds[2]], calibration_mode="static_split_cqr"
    )
    for key in ("cal_preds", "lower_cal", "upper_cal", "es_cal", "eta_left", "eta_right"):
        np.testing.assert_array_equal(
            stitched_c1_pert[key][fold_ids == 1], stitched_c1[key][fold_ids == 1]
        )
        np.testing.assert_array_equal(
            stitched_c1_pert[key][fold_ids == 3], stitched_c1[key][fold_ids == 3]
        )

    # C1 static shifts are independent of C2 direct call parity on fold 1.
    c2_f1 = calibrate_panel_asymmetric_cqr_aci(
        folds[0].val2_preds,
        folds[0].val2_targets,
        folds[0].test_preds,
        folds[0].test_targets,
        window_size=30,
    )
    np.testing.assert_array_equal(
        stitched_c2["eta_left"][fold_ids == 1], c2_f1.eta_left
    )

    with pytest.raises(ValueError, match="Unsupported calibration_mode"):
        stitch_calibrated_oos_folds(folds, calibration_mode="invalid_mode")  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", ["raw", "static_split_cqr"])
def test_cli_end_to_end_axis4_modes(tmp_path: Path, mode: str) -> None:
    def _write_model(name: str, seed_offset: int, scale_mult: float) -> str:
        fold_dirs: list[str] = []
        for fid in (1, 2, 3):
            val_q, val_y, val_m, test_q, test_y, test_m = _make_synthetic_panel(
                seed=seed_offset + fid,
                t_val=50,
                t_test=50,
                n_tickers=3,
                n_horizons=10,
                scale_mult=scale_mult,
            )
            fdir = tmp_path / "preds" / mode / name / f"fold{fid}"
            fdir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "preds": torch.from_numpy(val_q),
                    "targets": torch.from_numpy(val_y),
                    "valid_mask": torch.from_numpy(val_m),
                },
                fdir / "val2_predictions.pt",
            )
            torch.save(
                {
                    "preds": torch.from_numpy(test_q),
                    "targets": torch.from_numpy(test_y),
                    "valid_mask": torch.from_numpy(test_m),
                },
                fdir / "test_predictions.pt",
            )
            fold_dirs.append(str(fdir))
        return f"{name}={','.join(fold_dirs)}"

    spec_ref = _write_model("m3_ref", seed_offset=300, scale_mult=0.8)
    spec_alt = _write_model("m3_alt", seed_offset=500, scale_mult=1.4)
    runs_dir = tmp_path / "runs"
    run_id = f"oos_axis4_{mode}"

    rc = cli_main(
        [
            "--run-id",
            run_id,
            "--model-spec",
            spec_ref,
            spec_alt,
            "--reference-model",
            "m3_ref",
            "--runs-dir",
            str(runs_dir),
            "--calibration-mode",
            mode,
            "--alpha",
            "0.10",
            "--mc-samples",
            "60",
            "--n-boot",
            "80",
        ]
    )
    assert rc == 0

    summary_path = runs_dir / run_id / "summary.json"
    report_path = runs_dir / run_id / "oos_report.json"
    assert summary_path.is_file()
    assert report_path.is_file()

    loaded = load_run_summary(summary_path)
    assert loaded.status_label == "OK"
    assert all(
        np.isfinite(v) for v in loaded.metrics.values() if isinstance(v, (int, float))
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    ref_metrics = report["models"]["m3_ref"]
    if mode == "raw":
        for metric in ("wql", "crps", "winkler", "fz0", "es", "coverage"):
            assert math.isclose(
                ref_metrics[f"cal_{metric}"],
                ref_metrics[f"raw_{metric}"],
                rel_tol=0.0,
                abs_tol=1e-12,
            )
