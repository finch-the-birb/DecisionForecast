"""Synthetic smoke and invariant tests for Asymmetric h-lagged CQR + Online ACI."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.asymmetric_cqr_aci import (
    AsymmetricCQRACIResult,
    _trapezoidal_left_tail_es,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_series_asymmetric_cqr_aci,
    finite_sample_conformal_quantile,
)
from src.models.quantile_losses import STAGE1_QUANTILES


@pytest.mark.smoke
def test_finite_sample_conformal_quantile_exact() -> None:
    scores = np.arange(1.0, 251.0, dtype=np.float64)
    # M=250, alpha_tail=0.05 -> ceil(0.95 * 251) = 239 -> 239.0
    q_val = finite_sample_conformal_quantile(scores, alpha_tail=0.05)
    assert q_val == 239.0

    # Small buffer with NaN/Inf ignored -> M=4: [10, 20, 30, 40], alpha_tail=0.25 -> ceil(0.75 * 5)=4 -> 40.0
    small = np.array([30.0, np.nan, 10.0, np.inf, 40.0, 20.0], dtype=np.float64)
    assert finite_sample_conformal_quantile(small, alpha_tail=0.25) == 40.0
    assert finite_sample_conformal_quantile(small, alpha_tail=0.0) == 40.0
    assert finite_sample_conformal_quantile(small, alpha_tail=1.0) == 10.0

    # Exact parity against order-statistic definition across random M and alpha_tail
    rng = np.random.default_rng(7)
    for m in (1, 5, 17, 64):
        buf = rng.normal(size=m)
        sorted_buf = np.sort(buf)
        for alpha_tail in (0.01, 0.05, 0.10, 0.25, 0.49):
            k = min(m, max(1, math.ceil((1.0 - alpha_tail) * (m + 1))))
            expected = float(sorted_buf[k - 1])
            assert finite_sample_conformal_quantile(buf, alpha_tail) == expected


@pytest.mark.smoke
def test_zero_norm_ppf_usage() -> None:
    module_path = Path(__file__).resolve().parents[1] / "src" / "evaluation" / "asymmetric_cqr_aci.py"
    source = module_path.read_text(encoding="utf-8")
    assert "norm.ppf" not in source
    assert "scipy" not in source
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("scipy")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("scipy")


@pytest.mark.smoke
@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_zero_lookahead_invariant(horizon: int) -> None:
    rng = np.random.default_rng(100 + horizon)
    t_cal, t_test = 60, 40
    q_low_cal = rng.normal(-0.02, 0.005, size=t_cal)
    q_high_cal = rng.normal(0.02, 0.005, size=t_cal)
    y_cal = rng.normal(0.0, 0.015, size=t_cal)

    q_low_test = rng.normal(-0.02, 0.005, size=t_test)
    q_high_test = rng.normal(0.02, 0.005, size=t_test)
    y_test = rng.normal(0.0, 0.018, size=t_test)
    es_raw_test = -q_low_test + 0.005

    base = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=horizon,
        alpha=0.10,
        gamma=0.01,
        window_size=30,
        es_raw_test=es_raw_test,
    )
    assert isinstance(base, AsymmetricCQRACIResult)

    for t in (0, horizon - 1, horizon, t_test - 1):
        cutoff = max(0, t - horizon + 1)
        y_perturbed = y_test.copy()
        y_perturbed[cutoff:] = 99.0  # massive future perturbation at >= t - h + 1

        pert = calibrate_series_asymmetric_cqr_aci(
            q_low_cal,
            q_high_cal,
            y_cal,
            q_low_test,
            q_high_test,
            y_perturbed,
            horizon=horizon,
            alpha=0.10,
            gamma=0.01,
            window_size=30,
            es_raw_test=es_raw_test,
        )

        np.testing.assert_array_equal(pert.lower_cal[: t + 1], base.lower_cal[: t + 1])
        np.testing.assert_array_equal(pert.upper_cal[: t + 1], base.upper_cal[: t + 1])
        np.testing.assert_array_equal(pert.eta_left[: t + 1], base.eta_left[: t + 1])
        np.testing.assert_array_equal(pert.eta_right[: t + 1], base.eta_right[: t + 1])
        np.testing.assert_array_equal(pert.alpha_left_traj[: t + 1], base.alpha_left_traj[: t + 1])
        np.testing.assert_array_equal(pert.alpha_right_traj[: t + 1], base.alpha_right_traj[: t + 1])
        assert pert.es_cal is not None and base.es_cal is not None
        np.testing.assert_array_equal(pert.es_cal[: t + 1], base.es_cal[: t + 1])


@pytest.mark.smoke
def test_gamma_zero_vs_asymmetric_aci_adaptation() -> None:
    rng = np.random.default_rng(42)
    t_cal, t_test = 120, 40
    q_low_cal = np.full(t_cal, -0.02, dtype=np.float64)
    q_high_cal = np.full(t_cal, 0.02, dtype=np.float64)
    y_cal = rng.normal(0.0, 0.01, size=t_cal)

    q_low_test = np.full(t_test, -0.02, dtype=np.float64)
    q_high_test = np.full(t_test, 0.02, dtype=np.float64)
    # Escalating asymmetric left-tail drawdown; right tail stays well inside q_high_test
    y_test = -0.03 - 0.002 * np.arange(t_test, dtype=np.float64)
    es_raw_test = np.full(t_test, 0.03, dtype=np.float64)

    res_static = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=5,
        alpha=0.10,
        gamma=0.0,
        window_size=100,
        es_raw_test=es_raw_test,
    )
    np.testing.assert_allclose(res_static.alpha_left_traj, 0.05)
    np.testing.assert_allclose(res_static.alpha_right_traj, 0.05)

    res_aci = calibrate_series_asymmetric_cqr_aci(
        q_low_cal,
        q_high_cal,
        y_cal,
        q_low_test,
        q_high_test,
        y_test,
        horizon=5,
        alpha=0.10,
        gamma=0.01,
        window_size=100,
        es_raw_test=es_raw_test,
    )
    assert res_aci.alpha_left_traj[-1] < res_aci.alpha_left_traj[0]
    assert res_aci.eta_left[-1] > res_static.eta_left[-1]
    assert res_aci.alpha_right_traj[-1] > res_aci.alpha_left_traj[-1]

    # Exact series identities
    assert res_aci.es_cal is not None
    np.testing.assert_allclose(res_aci.es_cal, es_raw_test + res_aci.eta_left, atol=1e-12)
    expected_mpiw = (
        res_aci.summary["mpiw_raw"]
        + res_aci.summary["mean_eta_left"]
        + res_aci.summary["mean_eta_right"]
    )
    assert math.isclose(res_aci.summary["mpiw_cal"], expected_mpiw, rel_tol=0.0, abs_tol=1e-12)


@pytest.mark.smoke
def test_panel_ticker_isolation_and_exact_identities() -> None:
    rng = np.random.default_rng(123)
    t_cal, t_test, n_tickers, n_horizons = 80, 45, 3, 10
    n_q = len(STAGE1_QUANTILES)

    tau_arr = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    # Monotone synthetic quantile curves [T, N, H, Q]
    base_offsets = np.linspace(-0.04, 0.04, n_q)[None, None, None, :]
    q_cal = base_offsets + rng.normal(0.0, 0.002, size=(t_cal, n_tickers, n_horizons, n_q))
    q_cal = np.sort(q_cal, axis=-1)
    y_cal = rng.normal(0.0, 0.02, size=(t_cal, n_tickers, n_horizons))

    q_test = base_offsets + rng.normal(0.0, 0.002, size=(t_test, n_tickers, n_horizons, n_q))
    q_test = np.sort(q_test, axis=-1)
    y_test = rng.normal(0.0, 0.022, size=(t_test, n_tickers, n_horizons))

    valid_cal = np.ones((t_cal, n_tickers), dtype=bool)
    valid_test = np.ones((t_test, n_tickers), dtype=bool)
    valid_cal[10, 0] = False
    y_cal[10, 0, :] = np.nan

    res = calibrate_panel_asymmetric_cqr_aci(
        q_cal,
        y_cal,
        q_test,
        y_test,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
        valid_cal=valid_cal,
        valid_test=valid_test,
    )

    assert res.lower_cal.shape == (t_test, n_tickers, n_horizons)
    assert res.upper_cal.shape == (t_test, n_tickers, n_horizons)
    assert res.eta_left.shape == (t_test, n_tickers, n_horizons)
    assert res.eta_right.shape == (t_test, n_tickers, n_horizons)
    assert res.alpha_left_traj.shape == (t_test, n_tickers, n_horizons)
    assert res.alpha_right_traj.shape == (t_test, n_tickers, n_horizons)
    assert res.es_cal is not None and res.es_cal.shape == (t_test, n_tickers, n_horizons)
    assert res.quantiles_cal is not None
    assert res.quantiles_cal.shape == (t_test, n_tickers, n_horizons, n_q)

    # Exact ES shift & trapezoidal consistency
    es_raw = _trapezoidal_left_tail_es(q_test, STAGE1_QUANTILES, beta=0.05)
    np.testing.assert_allclose(res.es_cal, es_raw + res.eta_left, atol=1e-12)
    es_from_qcal = _trapezoidal_left_tail_es(res.quantiles_cal, STAGE1_QUANTILES, beta=0.05)
    np.testing.assert_allclose(res.es_cal, es_from_qcal, atol=1e-12)

    idx_low = STAGE1_QUANTILES.index(0.05)
    idx_high = STAGE1_QUANTILES.index(0.95)
    np.testing.assert_allclose(res.quantiles_cal[..., idx_low], res.lower_cal, atol=1e-12)
    np.testing.assert_allclose(res.quantiles_cal[..., idx_high], res.upper_cal, atol=1e-12)

    left_mask = tau_arr <= 0.05 + 1e-9
    np.testing.assert_allclose(
        res.quantiles_cal[..., left_mask],
        q_test[..., left_mask] - res.eta_left[..., None],
        atol=1e-12,
    )

    # Exact MPIW_cal identity in summary
    expected_mpiw = (
        res.summary["mpiw_raw"] + res.summary["mean_eta_left"] + res.summary["mean_eta_right"]
    )
    assert math.isclose(res.summary["mpiw_cal"], expected_mpiw, rel_tol=0.0, abs_tol=1e-12)
    assert all(np.isfinite(val) for val in res.summary.values())

    # Strict ticker isolation: corrupt ticker k=1 completely and verify k=0 and k=2 unchanged
    q_cal_pert = q_cal.copy()
    y_cal_pert = y_cal.copy()
    q_test_pert = q_test.copy()
    y_test_pert = y_test.copy()
    valid_test_pert = valid_test.copy()
    q_cal_pert[:, 1, :, :] += 5.0
    y_cal_pert[:, 1, :] = -10.0
    q_test_pert[:, 1, :, :] -= 3.0
    y_test_pert[:, 1, :] = 25.0
    valid_test_pert[::2, 1] = False

    res_pert = calibrate_panel_asymmetric_cqr_aci(
        q_cal_pert,
        y_cal_pert,
        q_test_pert,
        y_test_pert,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=60,
        valid_cal=valid_cal,
        valid_test=valid_test_pert,
    )

    for k in (0, 2):
        np.testing.assert_array_equal(res_pert.lower_cal[:, k, :], res.lower_cal[:, k, :])
        np.testing.assert_array_equal(res_pert.upper_cal[:, k, :], res.upper_cal[:, k, :])
        np.testing.assert_array_equal(res_pert.eta_left[:, k, :], res.eta_left[:, k, :])
        np.testing.assert_array_equal(res_pert.eta_right[:, k, :], res.eta_right[:, k, :])
        np.testing.assert_array_equal(
            res_pert.alpha_left_traj[:, k, :], res.alpha_left_traj[:, k, :]
        )
        np.testing.assert_array_equal(
            res_pert.alpha_right_traj[:, k, :], res.alpha_right_traj[:, k, :]
        )
        assert res_pert.es_cal is not None and res.es_cal is not None
        np.testing.assert_array_equal(res_pert.es_cal[:, k, :], res.es_cal[:, k, :])
        assert res_pert.quantiles_cal is not None and res.quantiles_cal is not None
        np.testing.assert_array_equal(
            res_pert.quantiles_cal[:, k, :, :], res.quantiles_cal[:, k, :, :]
        )
