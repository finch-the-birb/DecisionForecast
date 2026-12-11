"""Sprint 4.7 smoke tests for A1/A4 calibration fixes, PatchTSTQR LayerNorm, and left-tail loss."""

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
    _trapezoidal_left_tail_es,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_static_split_cqr,
    calibrate_series_asymmetric_cqr_aci,
)
from src.evaluation.oos_pipeline import FoldPredictions, stitch_calibrated_oos_folds
from src.evaluation.stage1_scoring import evaluate_stage1_scores, patton_fz0_loss
from src.models.baselines_neural import PatchTSTQR
from src.models.quantile_losses import STAGE1_QUANTILES, Stage1QuantileHuberLoss

pytestmark = pytest.mark.smoke


def _make_monotone_panel(
    *,
    t_len: int,
    n_tickers: int,
    n_horizons: int,
    center: float,
    half_width: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)
    horizons = np.sqrt(np.arange(1, n_horizons + 1, dtype=np.float64))
    q = (
        center
        + half_width * horizons[None, None, :, None] * z_taus[None, None, None, :]
        + rng.normal(0.0, 0.0003, size=(t_len, n_tickers, n_horizons, taus.size))
    )
    return np.sort(q, axis=-1)


def test_c1_static_split_cqr_domain_guards_and_rearrangement() -> None:
    """A1: C1 guards extreme negative eta_left, degenerate q_low_raw >= 0 / es_raw <= 0, and inversions."""
    rng = np.random.default_rng(2027)
    t_val, t_test, n_tickers, n_horizons = 60, 30, 2, 4

    # Val-2: very wide intervals on quiet bullish returns -> strongly negative eta_left & eta_right.
    val_q = _make_monotone_panel(
        t_len=t_val,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        center=0.0,
        half_width=0.05,
        seed=1,
    )
    val_y = rng.normal(0.02, 0.003, size=(t_val, n_tickers, n_horizons))
    val_valid = np.ones((t_val, n_tickers), dtype=bool)

    # Case 1: calm Test with q_low_raw < 0 -> cal_fz0 must stay finite & non-explosive.
    test_q_calm = _make_monotone_panel(
        t_len=t_test,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        center=0.0,
        half_width=0.01,
        seed=2,
    )
    test_y_calm = rng.normal(0.003, 0.004, size=(t_test, n_tickers, n_horizons))
    test_valid = np.ones((t_test, n_tickers), dtype=bool)

    res_calm = calibrate_panel_static_split_cqr(
        val_q,
        val_y,
        test_q_calm,
        test_y_calm,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        val_valid_mask=val_valid,
        test_valid_mask=test_valid,
    )
    assert res_calm.quantiles_cal is not None
    assert res_calm.es_cal is not None
    assert res_calm.summary["neg_es_rate"] > 0.0
    assert res_calm.summary["inversion_rate_pre_fix"] > 0.0
    assert np.all(res_calm.es_cal > 0.0)
    assert np.all(res_calm.lower_cal <= -1e-4 + 1e-12)
    assert np.all(res_calm.lower_cal <= res_calm.upper_cal)
    assert np.all(res_calm.quantiles_cal[..., :-1] <= res_calm.quantiles_cal[..., 1:])

    calm_scores = evaluate_stage1_scores(
        res_calm.quantiles_cal,
        test_y_calm,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 4),
        valid_mask=test_valid,
    )
    assert np.isfinite(calm_scores["fz0"]) and calm_scores["fz0"] < 100.0
    assert calm_scores["fz0_clipped_rate"] == 0.0

    # Case 2: degenerate raw test with q_low_raw >= 0 and es_raw <= 0 (bullish shifted raw curve).
    test_q_deg = _make_monotone_panel(
        t_len=t_test,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        center=0.04,
        half_width=0.005,
        seed=3,
    )
    idx_low = STAGE1_QUANTILES.index(0.05)
    es_raw_deg = _trapezoidal_left_tail_es(test_q_deg, STAGE1_QUANTILES, beta=0.05)
    assert np.all(test_q_deg[..., idx_low] >= 0.0)
    assert np.all(es_raw_deg <= 0.0)

    res_deg = calibrate_panel_static_split_cqr(
        val_q,
        val_y,
        test_q_deg,
        test_y_calm,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        val_valid_mask=val_valid,
        test_valid_mask=test_valid,
    )
    assert res_deg.quantiles_cal is not None
    assert res_deg.es_cal is not None
    assert np.all(res_deg.es_cal > 0.0)
    assert np.all(res_deg.lower_cal <= -1e-4 + 1e-12)
    assert np.all(res_deg.lower_cal <= res_deg.upper_cal)
    assert np.all(res_deg.quantiles_cal[..., :-1] <= res_deg.quantiles_cal[..., 1:])

    fz0_deg = patton_fz0_loss(test_y_calm, res_deg.lower_cal, -res_deg.es_cal, beta=0.05)
    assert np.all(np.isfinite(fz0_deg))


def test_vol_scaled_cqr_aci_adapts_immediately_to_regime_jump_and_cli(tmp_path: Path) -> None:
    """A4: vol_scaled_cqr_aci scales shift immediately at t=0 of a 3x vol jump and runs via CLI."""
    rng = np.random.default_rng(77)
    t_val, t_test, n_tickers, n_horizons = 80, 60, 2, 3
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)

    # Raw model predicts 0.65x of true vol (under-dispersed), and Test jumps 3x in volatility at t=0.
    sigma_val = 0.01
    sigma_test = 0.03
    y_val = rng.normal(0.0, sigma_val, size=(t_val, n_tickers, n_horizons))
    q_val = 0.65 * sigma_val * z_taus[None, None, None, :] + rng.normal(
        0.0, 1e-4, size=(t_val, n_tickers, n_horizons, taus.size)
    )
    q_val = np.sort(q_val, axis=-1)

    y_test = rng.normal(0.0, sigma_test, size=(t_test, n_tickers, n_horizons))
    q_test = 0.65 * sigma_test * z_taus[None, None, None, :] + rng.normal(
        0.0, 1e-4, size=(t_test, n_tickers, n_horizons, taus.size)
    )
    q_test = np.sort(q_test, axis=-1)

    valid_val = np.ones((t_val, n_tickers), dtype=bool)
    valid_test = np.ones((t_test, n_tickers), dtype=bool)

    res_unscaled = calibrate_panel_asymmetric_cqr_aci(
        q_val,
        y_val,
        q_test,
        y_test,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
        valid_cal=valid_val,
        valid_test=valid_test,
        score_scale_mode="none",
    )
    res_scaled = calibrate_panel_asymmetric_cqr_aci(
        q_val,
        y_val,
        q_test,
        y_test,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
        valid_cal=valid_val,
        valid_test=valid_test,
        score_scale_mode="spread",
    )

    # Immediate adaptation on day t=0 of the 3x jump: conformal margin & calibrated width jump immediately.
    shift_unscaled_t0 = float(np.mean(res_unscaled.eta_left[0] + res_unscaled.eta_right[0]))
    shift_scaled_t0 = float(np.mean(res_scaled.eta_left[0] + res_scaled.eta_right[0]))
    assert shift_scaled_t0 > 2.2 * shift_unscaled_t0

    idx_low = STAGE1_QUANTILES.index(0.05)
    idx_high = STAGE1_QUANTILES.index(0.95)
    val_raw_width = float(np.mean(q_val[..., idx_high] - q_val[..., idx_low]))
    width_unscaled_t0 = float(np.mean(res_unscaled.upper_cal[0] - res_unscaled.lower_cal[0]))
    width_scaled_t0 = float(np.mean(res_scaled.upper_cal[0] - res_scaled.lower_cal[0]))
    assert width_scaled_t0 > width_unscaled_t0
    assert width_scaled_t0 > 2.2 * val_raw_width

    # Improved Test coverage under the regime jump.
    assert res_scaled.summary["picp_cal"] > res_unscaled.summary["picp_cal"]

    # Also verify 1D series sigma mode with explicit scale_cal/scale_test.
    res_sigma = calibrate_series_asymmetric_cqr_aci(
        q_val[:, 0, 0, STAGE1_QUANTILES.index(0.05)],
        q_val[:, 0, 0, STAGE1_QUANTILES.index(0.95)],
        y_val[:, 0, 0],
        q_test[:, 0, 0, STAGE1_QUANTILES.index(0.05)],
        q_test[:, 0, 0, STAGE1_QUANTILES.index(0.95)],
        y_test[:, 0, 0],
        horizon=1,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
        score_scale_mode="sigma",
        scale_cal=np.full(t_val, sigma_val, dtype=np.float64),
        scale_test=np.full(t_test, sigma_test, dtype=np.float64),
    )
    assert float(res_sigma.eta_left[0] + res_sigma.eta_right[0]) > 2.2 * float(
        res_unscaled.eta_left[0, 0, 0] + res_unscaled.eta_right[0, 0, 0]
    )

    # Stitcher parity for calibration_mode="vol_scaled_cqr_aci".
    fold = FoldPredictions(
        fold_id=1,
        val2_preds=q_val,
        val2_targets=y_val,
        val2_valid=valid_val,
        test_preds=q_test,
        test_targets=y_test,
        test_valid=valid_test,
    )
    stitched = stitch_calibrated_oos_folds(
        [fold],
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
        calibration_mode="vol_scaled_cqr_aci",
    )
    np.testing.assert_array_equal(stitched["lower_cal"], res_scaled.lower_cal)
    np.testing.assert_array_equal(stitched["upper_cal"], res_scaled.upper_cal)

    # End-to-end CLI smoke with --calibration-mode vol_scaled_cqr_aci.
    fold_dir = tmp_path / "preds" / "m_ref" / "fold1"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "preds": torch.from_numpy(q_val),
            "targets": torch.from_numpy(y_val),
            "valid_mask": torch.from_numpy(valid_val),
        },
        fold_dir / "val2_predictions.pt",
    )
    torch.save(
        {
            "preds": torch.from_numpy(q_test),
            "targets": torch.from_numpy(y_test),
            "valid_mask": torch.from_numpy(valid_test),
        },
        fold_dir / "test_predictions.pt",
    )

    runs_dir = tmp_path / "runs"
    run_id = "sprint47_vol_scaled_smoke"
    rc = cli_main(
        [
            "--run-id",
            run_id,
            "--model-spec",
            f"m_ref={fold_dir}",
            "--runs-dir",
            str(runs_dir),
            "--calibration-mode",
            "vol_scaled_cqr_aci",
            "--window-size",
            "60",
            "--anchor-horizons",
            "1,3",
            "--mc-samples",
            "40",
            "--n-boot",
            "50",
        ]
    )
    assert rc == 0
    summary = load_run_summary(runs_dir / run_id / "summary.json")
    assert summary.status_label == "OK"
    report = json.loads((runs_dir / run_id / "oos_report.json").read_text(encoding="utf-8"))
    assert math.isfinite(report["models"]["m_ref"]["cal_coverage"])


def test_stage1_quantile_huber_loss_reduces_left_tail_crossing_gradient() -> None:
    """A3: Default lambda_cross=0.05 + delta_tau scaling reduces q_0.005 crossing grad by >20x."""
    n_q = len(STAGE1_QUANTILES)
    base = torch.linspace(-0.02, 0.05, n_q, dtype=torch.float32).view(1, 1, n_q)
    # Cross only q_0.005 > q_0.01 by 0.01.
    crossed = base.clone()
    crossed[0, 0, 0] = crossed[0, 0, 1] + 0.01

    # Choose y == q_0.005 so Huber gradient wrt q_0.005 is 0 and crossing gradient is isolated.
    target = crossed[..., :1].squeeze(-1).detach()

    pred_new = crossed.clone().detach().requires_grad_(True)
    loss_new_fn = Stage1QuantileHuberLoss()  # default lambda_cross=0.05, scale_cross_by_delta_tau=True
    assert loss_new_fn.lambda_cross == pytest.approx(0.05)
    assert loss_new_fn.scale_cross_by_delta_tau is True
    loss_new, _ = loss_new_fn(pred_new, target)
    loss_new.backward()
    assert pred_new.grad is not None
    grad_new_q0 = float(pred_new.grad[0, 0, 0].item())

    pred_legacy = crossed.clone().detach().requires_grad_(True)
    loss_legacy_fn = Stage1QuantileHuberLoss(lambda_cross=1.0, scale_cross_by_delta_tau=False)
    loss_legacy, _ = loss_legacy_fn(pred_legacy, target)
    loss_legacy.backward()
    assert pred_legacy.grad is not None
    grad_legacy_q0 = float(pred_legacy.grad[0, 0, 0].item())

    assert grad_new_q0 > 0.0
    assert grad_legacy_q0 / grad_new_q0 > 20.0


def test_patchtst_qr_layernorm_bit_identical_train_vs_eval_under_shift() -> None:
    """A2: LayerNorm eliminates BatchNorm1d running-stat drift under shifted distributions."""
    torch.manual_seed(47)
    model = PatchTSTQR(
        seq_len=32,
        horizon=4,
        d_endo=3,
        d_exo=5,
        patch_len=8,
        patch_stride=4,
        d_model=16,
        n_heads=2,
        e_layers=2,
        d_ff=32,
        dropout=0.0,
        use_instance_norm=False,
    )
    assert isinstance(model.encoder.norm, torch.nn.LayerNorm)
    # Bias output head strictly monotone so eval()'s post-hoc sort is a no-op.
    with torch.no_grad():
        mono_bias = torch.linspace(-50.0, 50.0, len(STAGE1_QUANTILES)).repeat(4)
        model.head.bias.copy_(mono_bias)

    x_endo = torch.randn(3, 32, 3)
    x_exo = torch.randn(3, 32, 5)
    norm_probe = torch.randn(6, 8, model.d_model)

    model.eval()
    with torch.no_grad():
        out_eval_before = model(x_endo, x_exo=x_exo)
        norm_eval = model.encoder.norm(norm_probe)

    # Warm train() on drastically shifted inputs (mean +500, std 100) that would poison BatchNorm1d stats.
    model.train()
    with torch.no_grad():
        out_train_before = model(x_endo, x_exo=x_exo)
        for step in range(5):
            _ = model(x_endo * 100.0 + 500.0 * (step + 1), x_exo=x_exo * 50.0 - 200.0)
        out_train_after = model(x_endo, x_exo=x_exo)
        norm_train = model.encoder.norm(norm_probe)

    model.eval()
    with torch.no_grad():
        out_eval_after = model(x_endo, x_exo=x_exo)

    assert torch.equal(norm_train, norm_eval)
    assert torch.equal(out_eval_before, out_eval_after)
    assert torch.equal(out_train_before, out_train_after)
    assert torch.allclose(out_train_after, out_eval_after, atol=1e-5, rtol=0.0)
