"""Smoke and invariant regression tests for CQR/ACI hardening and FZ0 domain guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluation.asymmetric_cqr_aci import (
    _trapezoidal_left_tail_es,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_series_asymmetric_cqr_aci,
)
from src.evaluation.stage1_scoring import evaluate_stage1_scores, patton_fz0_loss
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke


def _make_monotone_quantile_panel(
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
    # Piecewise profile spanning [-half_width, +half_width] around center
    rel = np.interp(taus, [0.005, 0.05, 0.50, 0.95, 0.99], [-1.35, -1.0, 0.0, 1.0, 1.35])
    horizons = np.sqrt(np.arange(1, n_horizons + 1, dtype=np.float64))
    q = (
        center
        + half_width * horizons[None, None, :, None] * rel[None, None, None, :]
        + rng.normal(0.0, 0.0005, size=(t_len, n_tickers, n_horizons, taus.size))
    )
    return np.sort(q, axis=-1)


def test_regime_shift_high_vol_val_to_quiet_bull_test_invariants() -> None:
    """High-vol Val-2 -> quiet bull rally Test must never invert, cross, or blow up cal_fz0."""
    rng = np.random.default_rng(2026)
    t_val, t_test, n_tickers, n_horizons = 90, 90, 3, 10

    # Val-2: very wide raw forecasts over quiet/bullish returns -> strongly negative e_left / e_right.
    q_val = _make_monotone_quantile_panel(
        t_len=t_val,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        center=0.0,
        half_width=0.045,
        seed=10,
    )
    y_val = rng.normal(0.015, 0.004, size=(t_val, n_tickers, n_horizons))

    # Test: quiet/bull rally with moderately negative raw q_0.05 and positive raw ES.
    q_test = _make_monotone_quantile_panel(
        t_len=t_test,
        n_tickers=n_tickers,
        n_horizons=n_horizons,
        center=0.0,
        half_width=0.012,
        seed=20,
    )
    y_test = rng.normal(0.005, 0.004, size=(t_test, n_tickers, n_horizons))

    valid_val = np.ones((t_val, n_tickers), dtype=bool)
    valid_test = np.ones((t_test, n_tickers), dtype=bool)
    valid_test[4, 1] = False
    y_test[4, 1, :] = np.nan

    res = calibrate_panel_asymmetric_cqr_aci(
        q_val,
        y_val,
        q_test,
        y_test,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.01,
        window_size=60,
        valid_cal=valid_val,
        valid_test=valid_test,
        scale_gamma_by_horizon=True,
    )

    assert res.quantiles_cal is not None
    assert res.es_cal is not None

    # Confirm the stress scenario actually triggered pre-fix inversions / negative-ES shifts.
    assert res.summary["inversion_rate_pre_fix"] > 0.0
    assert res.summary["neg_es_rate"] > 0.0

    # Zero quantile crossings across all 15 quantiles and zero interval inversions.
    crossing_rate = float(np.mean(res.quantiles_cal[..., :-1] > res.quantiles_cal[..., 1:]))
    assert crossing_rate == 0.0
    assert np.all(res.lower_cal <= res.upper_cal)

    # Strictly positive calibrated ES and negative calibrated VaR (Patton Eq. 6 domain).
    assert np.all(res.es_cal > 0.0)
    assert np.all(res.lower_cal < 0.0)

    idx_low = STAGE1_QUANTILES.index(0.05)
    idx_high = STAGE1_QUANTILES.index(0.95)
    np.testing.assert_allclose(res.lower_cal, res.quantiles_cal[..., idx_low], atol=1e-12)
    np.testing.assert_allclose(res.upper_cal, res.quantiles_cal[..., idx_high], atol=1e-12)
    np.testing.assert_allclose(
        res.es_cal,
        _trapezoidal_left_tail_es(res.quantiles_cal, STAGE1_QUANTILES, beta=0.05),
        atol=1e-12,
    )

    # Stage 1 scoring invariants: coverage + tails == 1, finite cal_fz0 < 100, zero clipping.
    cal_scores = evaluate_stage1_scores(
        res.quantiles_cal,
        y_test,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        valid_mask=valid_test,
    )
    tail_sum = (
        cal_scores["coverage"] + cal_scores["left_tail_rate"] + cal_scores["right_tail_rate"]
    )
    assert abs(tail_sum - 1.0) < 1e-12
    assert np.isfinite(cal_scores["fz0"]) and cal_scores["fz0"] < 100.0
    assert cal_scores["fz0_clipped_rate"] == 0.0
    for h in (1, 5, 10):
        assert cal_scores[f"fz0_clipped_rate_h{h}"] == 0.0
        assert np.isfinite(cal_scores[f"fz0_h{h}"]) and cal_scores[f"fz0_h{h}"] < 100.0

    # Zero pointwise > 1e2 FZ0 blow-ups on valid test observations.
    valid_3d = np.broadcast_to(valid_test[:, :, None], y_test.shape)
    fz0_elem = patton_fz0_loss(y_test, res.lower_cal, -res.es_cal, beta=0.05)
    assert np.all(np.isfinite(fz0_elem[valid_3d]))
    assert np.all(fz0_elem[valid_3d] < 100.0)


def test_series_online_loop_inversion_collapse_and_es_guard() -> None:
    """1D series online loop collapses inverted intervals and keeps ES/VaR in FZ0 domain."""
    t_cal, t_test = 60, 40
    # Calibration residuals strongly negative on both tails -> extreme negative eta_l and eta_r.
    q_low_cal = np.full(t_cal, -0.08, dtype=np.float64)
    q_high_cal = np.full(t_cal, 0.08, dtype=np.float64)
    y_cal = np.zeros(t_cal, dtype=np.float64)

    q_low_test = np.full(t_test, -0.02, dtype=np.float64)
    q_high_test = np.full(t_test, 0.02, dtype=np.float64)
    y_test = np.zeros(t_test, dtype=np.float64)
    es_raw_test = np.full(t_test, 0.03, dtype=np.float64)

    res = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=1,
        alpha=0.10,
        gamma=0.005,
        window_size=50,
        es_raw_test=es_raw_test,
    )

    assert np.all(res.lower_cal <= res.upper_cal)
    assert res.summary["inversion_count"] > 0.0
    assert res.summary["inversion_rate_pre_fix"] > 0.0
    assert res.summary["neg_es_rate"] > 0.0
    assert res.es_cal is not None
    assert np.all(res.es_cal >= np.maximum(1e-4, 0.05 * es_raw_test) - 1e-12)
    assert np.all(res.lower_cal <= -1e-4 + 1e-12)


def test_horizon_gamma_scaling_reduces_alpha_floor_under_overlapping_bursts() -> None:
    """At h=10, gamma_eff = gamma / 10 keeps frac_alpha_at_floor strictly lower under bursts."""
    t_cal, t_test = 80, 60
    q_low_cal = np.full(t_cal, -0.02, dtype=np.float64)
    q_high_cal = np.full(t_cal, 0.02, dtype=np.float64)
    y_cal = np.zeros(t_cal, dtype=np.float64)

    # Identical behavior at h=1 regardless of scale_gamma_by_horizon.
    q_low_test = np.full(t_test, -0.02, dtype=np.float64)
    q_high_test = np.full(t_test, 0.02, dtype=np.float64)
    y_test = np.zeros(t_test, dtype=np.float64)
    y_test[5:25] = -0.05  # overlapping 20-day left-tail exceedance burst

    res_h1_scaled = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=1,
        alpha=0.10,
        gamma=0.01,
        window_size=50,
        scale_gamma_by_horizon=True,
    )
    res_h1_unscaled = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=1,
        alpha=0.10,
        gamma=0.01,
        window_size=50,
        scale_gamma_by_horizon=False,
    )
    np.testing.assert_array_equal(res_h1_scaled.lower_cal, res_h1_unscaled.lower_cal)
    np.testing.assert_array_equal(res_h1_scaled.alpha_left_traj, res_h1_unscaled.alpha_left_traj)
    assert res_h1_scaled.summary["gamma"] == 0.01
    assert res_h1_scaled.summary["gamma_eff"] == 0.01

    # At h=10 under overlapping bursts, unscaled gamma=0.01 hits alpha_min=0.001 rapidly.
    res_h10_scaled = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=10,
        alpha=0.10,
        gamma=0.01,
        window_size=50,
        scale_gamma_by_horizon=True,
    )
    res_h10_unscaled = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=10,
        alpha=0.10,
        gamma=0.01,
        window_size=50,
        scale_gamma_by_horizon=False,
    )
    assert res_h10_scaled.summary["gamma"] == 0.01
    assert math.isclose(res_h10_scaled.summary["gamma_eff"], 0.001, rel_tol=0.0, abs_tol=1e-12)
    assert res_h10_unscaled.summary["gamma_eff"] == 0.01
    assert (
        res_h10_scaled.summary["frac_alpha_at_floor"]
        < res_h10_unscaled.summary["frac_alpha_at_floor"]
    )

    # Panel API also respects scale_gamma_by_horizon at H=10.
    q_val_p = _make_monotone_quantile_panel(
        t_len=t_cal, n_tickers=2, n_horizons=10, center=0.0, half_width=0.02, seed=31
    )
    y_val_p = np.zeros((t_cal, 2, 10), dtype=np.float64)
    q_test_p = _make_monotone_quantile_panel(
        t_len=t_test, n_tickers=2, n_horizons=10, center=0.0, half_width=0.02, seed=32
    )
    y_test_p = np.zeros((t_test, 2, 10), dtype=np.float64)
    y_test_p[5:35, :, :] = -0.20

    panel_scaled = calibrate_panel_asymmetric_cqr_aci(
        q_val_p,
        y_val_p,
        q_test_p,
        y_test_p,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.01,
        window_size=50,
        scale_gamma_by_horizon=True,
    )
    panel_unscaled = calibrate_panel_asymmetric_cqr_aci(
        q_val_p,
        y_val_p,
        q_test_p,
        y_test_p,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.01,
        window_size=50,
        scale_gamma_by_horizon=False,
    )
    assert panel_scaled.summary["gamma"] == 0.01
    assert panel_scaled.summary["gamma_eff"] < panel_unscaled.summary["gamma_eff"]
    assert (
        panel_scaled.summary["frac_alpha_at_floor"]
        < panel_unscaled.summary["frac_alpha_at_floor"]
    )


def test_stage1_scoring_fz0_clipped_rate_and_masking() -> None:
    """evaluate_stage1_scores tracks Patton Eq. (6) domain violations via fz0_clipped_rate."""
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    q_preds = np.broadcast_to((taus - 0.5)[None, None, :] * 0.04, (4, 10, 15)).copy()
    # Row 0: valid (negative left tail, ES > -lower > 0)
    # Row 1: lower >= 0 violation (positive left tail)
    q_preds[1, :, :] = np.broadcast_to((taus + 0.1)[None, :] * 0.02, (10, 15))
    # Row 2: valid
    # Row 3: corrupted positive left tail, but masked out by valid_mask
    q_preds[3, :, :] = 1.0

    y = np.zeros((4, 10), dtype=np.float64)
    mask = np.array([True, True, True, False], dtype=bool)

    scores = evaluate_stage1_scores(
        q_preds,
        y,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        valid_mask=mask,
    )
    # 1 out of 3 valid rows violates e <= v < 0
    assert math.isclose(scores["fz0_clipped_rate"], 1.0 / 3.0, rel_tol=0.0, abs_tol=1e-12)
    for h in (1, 5, 10):
        assert math.isclose(
            scores[f"fz0_clipped_rate_h{h}"], 1.0 / 3.0, rel_tol=0.0, abs_tol=1e-12
        )
