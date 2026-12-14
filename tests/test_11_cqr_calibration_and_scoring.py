"""Contract suite 11: Asymmetric CQR+ACI calibration modes, lag=g-H causality, and FZ0 scoring."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats  # type: ignore[import-untyped]

from src.evaluation.asymmetric_cqr_aci import (
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_raw_passthrough,
    calibrate_panel_static_split_cqr,
    calibrate_series_asymmetric_cqr_aci,
)
from src.evaluation.stage1_scoring import (
    evaluate_stage1_scores,
    patton_fz0_loss,
    trapezoidal_es,
    winkler_interval_score,
)
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke


def _synthetic_quantile_panel(
    t_len: int, n_assets: int, horizon: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_q = stats.norm.ppf(taus)
    sigma = rng.uniform(0.012, 0.028, size=(t_len, n_assets, horizon))
    mu = rng.normal(0.0, 0.002, size=(t_len, n_assets, horizon))
    # Slightly under-dispersed raw forecasts (0.75 * sigma) so CQR widens intervals meaningfully
    q_preds = mu[..., None] + (0.75 * sigma[..., None]) * z_q[None, None, None, :]
    targets = mu + sigma * rng.standard_normal((t_len, n_assets, horizon))
    valid = np.ones((t_len, n_assets), dtype=bool)
    valid[-1, -1] = False
    return q_preds, targets, sigma, valid


def test_cqr_calibration_modes_sigma_scale_and_endpoint_only_tail() -> None:
    q_val, y_val, sig_val, v_val = _synthetic_quantile_panel(60, 3, 10, seed=11)
    q_te, y_te, sig_te, v_te = _synthetic_quantile_panel(40, 3, 10, seed=22)

    raw_res = calibrate_panel_raw_passthrough(q_te, y_te, quantiles=STAGE1_QUANTILES, alpha=0.10, test_valid_mask=v_te)
    assert raw_res.quantiles_cal is not None
    np.testing.assert_allclose(raw_res.quantiles_cal, q_te)
    assert np.all(raw_res.eta_left == 0.0) and np.all(raw_res.eta_right == 0.0)

    static_res = calibrate_panel_static_split_cqr(
        q_val, y_val, q_te, y_te, quantiles=STAGE1_QUANTILES, alpha=0.10,
        val_valid_mask=v_val, test_valid_mask=v_te,
        score_scale_mode="sigma", scale_cal=sig_val, scale_test=sig_te, tail_mode="endpoint_only",
    )
    assert static_res.quantiles_cal is not None
    assert float(np.min(np.diff(static_res.quantiles_cal, axis=-1))) >= 0.0
    assert static_res.summary["picp_cal"] > raw_res.summary["picp_cal"]

    aci_res = calibrate_panel_asymmetric_cqr_aci(
        q_val, y_val, q_te, y_te, quantiles=STAGE1_QUANTILES, alpha=0.10, gamma=0.02, window_size=50,
        valid_cal=v_val, valid_test=v_te, score_scale_mode="sigma",
        scale_cal=sig_val, scale_test=sig_te, tail_mode="endpoint_only",
    )
    assert aci_res.quantiles_cal is not None and aci_res.es_cal is not None
    assert aci_res.quantiles_cal.shape == q_te.shape
    assert np.isfinite(aci_res.quantiles_cal).all() and np.isfinite(aci_res.es_cal).all()
    assert float(np.min(np.diff(aci_res.quantiles_cal, axis=-1))) >= 0.0
    # Interior quantiles (0.10..0.90 -> indices 7..11) remain untouched under endpoint_only unless clipped
    np.testing.assert_allclose(aci_res.quantiles_cal[..., 9], q_te[..., 9], atol=1e-12)


def test_aci_causal_lag_g_minus_horizon_zero_lookahead() -> None:
    rng = np.random.default_rng(7)
    horizon = 5
    ql_cal = np.full(30, -0.02)
    qh_cal = np.full(30, 0.02)
    y_cal = rng.normal(0.0, 0.015, size=30)

    ql_te = np.full(25, -0.02)
    qh_te = np.full(25, 0.02)
    y_te_base = rng.normal(0.0, 0.015, size=25)

    res_base = calibrate_series_asymmetric_cqr_aci(
        ql_cal, qh_cal, y_cal, ql_te, qh_te, y_te_base, horizon=horizon, alpha=0.10, gamma=0.05, window_size=25,
    )

    # Inject an extreme crash shock starting at test index t_shock = 10.
    # Because y_te[10] settles over [10, 10 + horizon], lag = g - horizon means test steps 0..14 MUST NOT change!
    t_shock = 10
    y_te_shock = y_te_base.copy()
    y_te_shock[t_shock:] = -5.0
    res_shock = calibrate_series_asymmetric_cqr_aci(
        ql_cal, qh_cal, y_cal, ql_te, qh_te, y_te_shock, horizon=horizon, alpha=0.10, gamma=0.05, window_size=25,
    )

    safe_until = t_shock + horizon  # index 15 is the earliest step where y_te[10] is settled
    assert float(np.max(np.abs(res_shock.lower_cal[:safe_until] - res_base.lower_cal[:safe_until]))) == 0.0
    assert float(np.max(np.abs(res_shock.upper_cal[:safe_until] - res_base.upper_cal[:safe_until]))) == 0.0
    assert float(np.max(np.abs(res_shock.alpha_left_traj[:safe_until] - res_base.alpha_left_traj[:safe_until]))) == 0.0
    assert float(np.max(np.abs(res_shock.lower_cal[safe_until:] - res_base.lower_cal[safe_until:]))) > 1e-3


def test_stage1_scoring_trapezoidal_es_winkler_and_fz0_joint_elicitability() -> None:
    q_preds, targets, _, valid = _synthetic_quantile_panel(30, 3, 10, seed=99)
    scores = evaluate_stage1_scores(q_preds, targets, quantiles=STAGE1_QUANTILES, alpha=0.10, valid_mask=valid)
    for key in ("wql", "mean_pinball", "crps", "winkler", "fz0", "es", "coverage", "crps_h1", "fz0_h5", "winkler_h10"):
        assert key in scores and np.isfinite(scores[key])

    es_vals = trapezoidal_es(q_preds, STAGE1_QUANTILES, beta=0.05)
    assert es_vals.shape == (30, 3, 10) and bool((es_vals > 0.0).all())

    wink_inside = winkler_interval_score(np.array([-1.0]), np.array([1.0]), np.array([0.2]), alpha=0.10)
    wink_outside = winkler_interval_score(np.array([-1.0]), np.array([1.0]), np.array([-2.0]), alpha=0.10)
    assert float(wink_inside[0]) == pytest.approx(2.0)
    assert float(wink_outside[0]) == pytest.approx(2.0 + (2.0 / 0.10) * 1.0)

    # Patton et al. (2019) FZ0 joint elicitability: true (VaR_0.05, -ES_0.05) of N(0, sigma^2) beats misspecified pairs
    rng = np.random.default_rng(2026)
    sigma = 0.03
    y_mc = rng.normal(0.0, sigma, size=40_000)
    beta = 0.05
    true_var = sigma * float(stats.norm.ppf(beta))
    true_neg_es = -sigma * float(stats.norm.pdf(stats.norm.ppf(beta)) / beta)

    loss_true = float(np.mean(patton_fz0_loss(y_mc, np.full_like(y_mc, true_var), np.full_like(y_mc, true_neg_es), beta=beta)))
    for v_mult, e_mult in ((0.6, 0.6), (1.5, 1.5), (1.0, 1.4), (0.7, 1.0)):
        loss_bad = float(
            np.mean(patton_fz0_loss(y_mc, np.full_like(y_mc, true_var * v_mult), np.full_like(y_mc, true_neg_es * e_mult), beta=beta))
        )
        assert loss_true < loss_bad, f"True (VaR, ES) did not minimize FZ0 against mult=({v_mult}, {e_mult})"
