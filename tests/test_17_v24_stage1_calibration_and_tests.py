"""Contract suite 17: Wave 5.1 S1-C1 & S1-C2 CQR/ACI, econometric backtests, and proper scoring hardening."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
from scipy import stats  # type: ignore[import-untyped]

from src.evaluation.asymmetric_cqr_aci import (
    _apply_tail_calibration_shifts,
    _guard_negative_eta_left,
    _left_tail_es_shift_coef,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_series_asymmetric_cqr_aci,
)
from src.evaluation.econometric_tests import (
    _newey_west_hac_cov,
    acerbi_szekely_z2,
    dynamic_quantile_oos_test,
    model_confidence_set,
    newey_west_hac_var,
    non_overlapping_hmp_test,
    panel_bregman_clark_west,
    panel_diebold_mariano,
    panel_giacomini_white,
    wilson_hmp,
)
from src.evaluation.stage1_scoring import (
    patton_fz0_loss,
    patton_fzg_loss,
    trapezoidal_es,
)
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke


# --- S1-C1: Asymmetric CQR + ACI ---


@pytest.mark.parametrize("tail_mode", ("flat", "endpoint_only", "left_tail_smooth", "proportional"))
def test_negative_eta_monotone_interior_compression_preserves_exact_endpoints(tail_mode: str) -> None:
    taus = STAGE1_QUANTILES
    idx_low, med_idx, idx_high = 5, 9, 12  # 0.05, 0.50, 0.95
    q_raw = np.array(
        [-0.10, -0.09, -0.08, -0.07, -0.06, -0.05, -0.04, -0.03, -0.01, 0.00, 0.01, 0.03, 0.05, 0.07, 0.09],
        dtype=np.float64,
    )[None, :]
    # Negative shifts push lower_t from -0.05 -> -0.02 (past raw -0.04, -0.03) and upper_t from 0.05 -> 0.02 (past raw 0.03)
    eta_l = np.array([-0.03], dtype=np.float64)
    eta_r = np.array([-0.03], dtype=np.float64)
    shifted = _apply_tail_calibration_shifts(
        q_raw, taus, idx_low, idx_high, eta_l, eta_r, alpha=0.10, tail_mode=tail_mode,  # type: ignore[arg-type]
    )
    sorted_q = np.sort(shifted, axis=-1)
    assert float(sorted_q[0, idx_low]) == pytest.approx(-0.02, abs=1e-12)
    assert float(sorted_q[0, idx_high]) == pytest.approx(0.02, abs=1e-12)
    assert float(sorted_q[0, med_idx]) == pytest.approx(0.00, abs=1e-12)
    # Interior nodes must be strictly increasing (zero flat plateau / ratchet)
    assert float(np.min(np.diff(sorted_q[0, idx_low : idx_high + 1]))) > 1e-6


def test_negative_eta_left_guard_aligned_with_tail_mode() -> None:
    c_flat = _left_tail_es_shift_coef("flat", STAGE1_QUANTILES, 5)
    c_smooth = _left_tail_es_shift_coef("left_tail_smooth", STAGE1_QUANTILES, 5)
    c_end = _left_tail_es_shift_coef("endpoint_only", STAGE1_QUANTILES, 5)
    assert c_flat == pytest.approx(1.0)
    assert c_smooth == pytest.approx(0.505, abs=1e-6)
    assert c_end == pytest.approx(0.15, abs=1e-6)

    # With es_raw = 0.02, eta_l = -0.02:
    # - flat predicts es_cal = 0.00 < es_floor = 0.001 -> clamped to -0.019
    # - left_tail_smooth predicts es_cal = 0.0099 > 0.001 -> NOT clamped
    # - endpoint_only predicts es_cal = 0.0170 > 0.001 -> NOT clamped
    g_flat = _guard_negative_eta_left(-0.02, -0.05, 0.02, tail_mode="flat", es_shift_coef=c_flat)
    g_smooth = _guard_negative_eta_left(-0.02, -0.05, 0.02, tail_mode="left_tail_smooth", es_shift_coef=c_smooth)
    g_end = _guard_negative_eta_left(-0.02, -0.05, 0.02, tail_mode="endpoint_only", es_shift_coef=c_end)
    assert g_flat > -0.0195
    assert g_smooth == pytest.approx(-0.02)
    assert g_end == pytest.approx(-0.02)


def test_calendar_maturity_recovers_all_9_val2_scores_at_test0_h10() -> None:
    # Val-2 has 30 bars ending at te_o - 24 (index 76); Test starts at te_o = 100.
    # For h = 10, the last 9 Val-2 bars contain huge tail misses (0.10).
    # Contiguous lag g - 10 hides them at Test[0], while calendar maturity recovers all 9!
    t_cal, t_test, n_k, n_h = 30, 15, 2, 10
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    q_cal = np.broadcast_to((0.01 * z_q)[None, None, None, :], (t_cal, n_k, n_h, len(STAGE1_QUANTILES))).copy()
    y_cal = np.zeros((t_cal, n_k, n_h), dtype=np.float64)
    y_cal[-9:, :, 9] = -0.25  # huge left-tail miss strictly in the last 9 Val-2 origins
    q_test = np.broadcast_to((0.01 * z_q)[None, None, None, :], (t_test, n_k, n_h, len(STAGE1_QUANTILES))).copy()
    y_test = np.zeros((t_test, n_k, n_h), dtype=np.float64)

    cal_end_idx = np.arange(47, 47 + t_cal, dtype=np.int64)  # ends at 76 = 100 - 24
    test_end_idx = np.arange(100, 100 + t_test, dtype=np.int64)

    res_contig = calibrate_panel_asymmetric_cqr_aci(
        q_cal, y_cal, q_test, y_test, alpha=0.10, gamma=0.0, window_size=30, tail_mode="endpoint_only",
    )
    res_cal = calibrate_panel_asymmetric_cqr_aci(
        q_cal, y_cal, q_test, y_test, alpha=0.10, gamma=0.0, window_size=30, tail_mode="endpoint_only",
        cal_end_idx=cal_end_idx, test_end_idx=test_end_idx,
    )
    # Contiguous lag misses all 9 late Val-2 shocks at Test[0], h=10
    assert float(res_contig.eta_left[0, 0, 9]) < 0.05
    # Calendar maturity sees ALL 30 Val-2 scores (incl. the 9 shocks) right at Test[0], h=10
    assert float(res_cal.eta_left[0, 0, 9]) > 0.20

    # Zero lookahead check for h = 1 in calendar mode
    ql_c, qh_c, yc = np.full(15, -0.02), np.full(15, 0.02), np.zeros(15)
    ql_t, qh_t, yt_base = np.full(15, -0.02), np.full(15, 0.02), np.zeros(15)
    yt_shock = yt_base.copy()
    yt_shock[5] = -5.0
    c_idx, t_idx = np.arange(0, 15, dtype=np.int64), np.arange(40, 55, dtype=np.int64)
    r1_base = calibrate_series_asymmetric_cqr_aci(ql_c, qh_c, yc, ql_t, qh_t, yt_base, horizon=1, gamma=0.05, cal_end_idx=c_idx, test_end_idx=t_idx)
    r1_shk = calibrate_series_asymmetric_cqr_aci(ql_c, qh_c, yc, ql_t, qh_t, yt_shock, horizon=1, gamma=0.05, cal_end_idx=c_idx, test_end_idx=t_idx)
    # Shock at test index 5 must NOT affect indices 0..5 (only index >= 6)
    assert float(np.max(np.abs(r1_shk.lower_cal[:6] - r1_base.lower_cal[:6]))) == 0.0
    assert float(abs(r1_shk.lower_cal[6] - r1_base.lower_cal[6])) > 1e-3

    # Mismatched optional arg raises ValueError
    with pytest.raises(ValueError, match="both be provided"):
        calibrate_series_asymmetric_cqr_aci(ql_c, qh_c, yc, ql_t, qh_t, yt_base, horizon=1, cal_end_idx=c_idx)


def test_pooled_aci_uses_dynamic_per_ticker_alpha_quantiles() -> None:
    rng = np.random.default_rng(123)
    t_cal, t_test, n_k, n_h = 40, 60, 2, 1
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    q_cal = np.broadcast_to((0.02 * z_q)[None, None, None, :], (t_cal, n_k, n_h, len(STAGE1_QUANTILES))).copy()
    q_test = np.broadcast_to((0.02 * z_q)[None, None, None, :], (t_test, n_k, n_h, len(STAGE1_QUANTILES))).copy()
    y_cal = rng.normal(0.0, 0.02, size=(t_cal, n_k, n_h))
    y_test = np.zeros((t_test, n_k, n_h), dtype=np.float64)
    # Ticker 0 repeatedly breaches with varied severities; ticker 1 never breaches -> diverging a_left[0] < a_left[1]
    y_test[:, 0, 0] = rng.uniform(-0.18, -0.05, size=t_test)
    y_test[:, 1, 0] = 0.0

    # With pool_shrink_lambda=1.0, per-ticker raw_el equals the POOLED quantile evaluated at dynamic a_left[k]!
    # Under the old static 0.05 bug, eta_left[:, 0, 0] and eta_left[:, 1, 0] would be IDENTICAL.
    res = calibrate_panel_asymmetric_cqr_aci(
        q_cal, y_cal, q_test, y_test, alpha=0.10, gamma=0.04, window_size=40,
        pool_shrink_lambda=1.0, tail_mode="endpoint_only",
    )
    assert float(res.alpha_left_traj[-1, 0, 0]) < float(res.alpha_left_traj[-1, 1, 0])
    assert float(res.eta_left[-1, 0, 0]) > float(res.eta_left[-1, 1, 0]) + 1e-3


# --- S1-C2: Econometric tests ---


def test_wilson_hmp_exact_l1_and_nolan_s1_calibration() -> None:
    assert wilson_hmp([0.037]) == pytest.approx(0.037)
    assert wilson_hmp([1e-5]) == pytest.approx(1e-5)

    # Monte Carlo Gil-Pelaez / Nolan S1 calibration parity across L in {2, 10, 200}
    rng = np.random.default_rng(2026)
    for l_dim in (2, 10, 200):
        draws = rng.random((2000, l_dim))
        p_vals = np.array([wilson_hmp(row) for row in draws], dtype=np.float64)
        emp_size = float(np.mean(p_vals <= 0.05))
        assert 0.03 <= emp_size <= 0.075, f"wilson_hmp L={l_dim} miscalibrated at alpha=0.05: {emp_size:.4f}"


def test_non_overlapping_combination_modes_and_dq_zero_hit_fallback() -> None:
    rng = np.random.default_rng(7)
    hits_ok = rng.random(250) < 0.05
    r_h1 = non_overlapping_hmp_test(hits_ok, horizon=1, test_type="uc", beta=0.05)
    assert r_h1["combination_mode"] == "hommel"
    assert r_h1["p_value"] == pytest.approx(r_h1["offset_p_values"][0])

    r_hmp = non_overlapping_hmp_test(hits_ok, horizon=10, test_type="uc", beta=0.05, combination_mode="hmp")
    r_simes = non_overlapping_hmp_test(hits_ok, horizon=10, test_type="uc", beta=0.05, combination_mode="simes")
    r_hommel = non_overlapping_hmp_test(hits_ok, horizon=10, test_type="uc", beta=0.05, combination_mode="hommel")
    assert 0.0 <= r_hmp["p_value"] <= 1.0
    assert r_simes["p_value"] <= r_hommel["p_value"] + 1e-12 <= 1.0 + 1e-12

    # 0 hits out of 240 at beta = 0.05 -> exact two-sided Kupiec p-value (~4.67e-6); must NOT auto-pass!
    from src.evaluation.econometric_tests import _exact_uc_pvalue

    zero_hits = np.zeros(240, dtype=bool)
    fvar = rng.uniform(-0.05, -0.02, size=240)
    dq_z = dynamic_quantile_oos_test(zero_hits, forecast_var=fvar, beta=0.05, n_lags=4)
    assert dq_z["fallback"] == 1.0
    assert dq_z["p_value"] == pytest.approx(_exact_uc_pvalue(dq_z["statistic"], 240, 0.05), rel=1e-9)
    assert dq_z["p_value"] < 1e-4

    noh_dq = non_overlapping_hmp_test(zero_hits, horizon=1, test_type="dq", beta=0.05, forecast_var=fvar, n_lags=4, n_mc=200)
    assert noh_dq["n_dq_fallbacks"] == 1
    assert noh_dq["p_value"] < 1e-4

    # 1 hit out of 240 also triggers fallback and rejects
    one_hit = zero_hits.copy()
    one_hit[100] = True
    dq_1 = dynamic_quantile_oos_test(one_hit, forecast_var=fvar, beta=0.05, n_lags=4)
    assert dq_1["fallback"] == 1.0 and dq_1["p_value"] < 1e-3


def test_fold_seam_aware_hac_mcs_and_defaults() -> None:
    sig = inspect.signature(model_confidence_set)
    assert sig.parameters["n_boot"].default == 5000

    # Two constant-per-fold segments with opposite signs across the seam:
    # cross-seam lag products are negative (-25) if unmasked; masking removes them so lrv_masked > lrv_unmasked.
    x_a = np.concatenate([np.full(20, 5.0), np.full(20, -5.0)])
    lrv_unmasked = newey_west_hac_var(x_a, lags=4)
    lrv_masked = newey_west_hac_var(x_a, lags=4, fold_boundaries=[0, 20, 40])
    lrv_interior = newey_west_hac_var(x_a, lags=4, fold_boundaries=[20])
    assert lrv_masked == pytest.approx(lrv_interior)
    assert lrv_masked > lrv_unmasked  # negative cross-seam products are removed

    mat = np.column_stack([x_a, -x_a])
    cov_masked = _newey_west_hac_cov(mat, lags=4, fold_boundaries=[0, 20, 40])
    cov_unmasked = _newey_west_hac_cov(mat, lags=4)
    assert cov_masked.shape == (2, 2)
    assert float(cov_masked[0, 0]) > float(cov_unmasked[0, 0])

    # Panel DM / GW accept fold_boundaries cleanly
    rng = np.random.default_rng(11)
    l1 = rng.uniform(0.01, 0.03, size=(90, 3))
    l2 = l1 + 0.02 + rng.uniform(0.0, 0.005, size=(90, 3))
    dm = panel_diebold_mariano(l1, l2, horizon=5, fold_boundaries=[0, 30, 60, 90])
    gw = panel_giacomini_white(l1, l2, instruments=rng.standard_normal(90), horizon=5, fold_boundaries=[0, 30, 60, 90])
    assert dm["p_value"] < 0.01 and gw["p_value"] < 0.01

    # Automatic PPW block length is floored at max(2 * horizon, 15)
    mcs_h1 = model_confidence_set({"a": l1, "b": l2}, horizon=1, n_boot=300, fold_boundaries=[0, 30, 60, 90], seed=42)
    mcs_h10 = model_confidence_set({"a": l1, "b": l2}, horizon=10, n_boot=300, fold_boundaries=[0, 30, 60, 90], seed=42)
    assert mcs_h1["block_len"] >= 15
    assert mcs_h10["block_len"] >= 20
    assert "a" in mcs_h10["mcs_names"] and "b" not in mcs_h10["mcs_names"]


def test_acerbi_szekely_z2_bootstrap_and_bregman_clark_west() -> None:
    rng = np.random.default_rng(55)
    sigma, beta = 0.02, 0.05
    y = rng.normal(0.0, sigma, size=400)
    true_var = np.full(400, sigma * float(stats.norm.ppf(beta)))
    true_es = np.full(400, sigma * float(stats.norm.pdf(stats.norm.ppf(beta)) / beta))
    z2_ok = acerbi_szekely_z2(y, true_var, true_es, beta=beta, horizon=1, fold_boundaries=[0, 200, 400], n_boot=1000, seed=7)
    assert "p_value" in z2_ok and "z2_boot_pvalue" in z2_ok
    assert 0.0 <= z2_ok["z2_boot_pvalue"] <= 1.0 and z2_ok["z2_boot_pvalue"] > 0.05

    # Severely underestimated ES must be rejected by BOTH asymptotic and bootstrap p-values
    z2_bad = acerbi_szekely_z2(y, true_var, 0.3 * true_es, beta=beta, horizon=1, fold_boundaries=[0, 200, 400], n_boot=1000, seed=7)
    assert z2_bad["statistic"] < 0.0 and z2_bad["p_value"] < 0.01 and z2_bad["z2_boot_pvalue"] < 0.01

    # Bregman Clark-West: true nested signal beats zero benchmark
    x_sig = rng.normal(0.0, 0.5, size=(300, 4))
    eps = rng.normal(0.0, 1.0, size=(300, 4))
    y_sig = x_sig + eps
    pred_b = np.zeros_like(y_sig)
    pred_a = x_sig
    cw_sig = panel_bregman_clark_west(
        (y_sig - pred_a) ** 2, (y_sig - pred_b) ** 2, pred_a=pred_a, pred_b=pred_b,
        horizon=1, fold_boundaries=[0, 100, 200, 300],
    )
    assert cw_sig["statistic"] > 3.0 and cw_sig["p_value"] < 0.01 and cw_sig["mean_adjustment"] > 0.0

    # Under nested pure-noise null, adjustment cancels finite-sample noise penalty: E[d_cw] = 0
    y_null = rng.normal(0.0, 1.0, size=(2000, 1))
    noise = rng.normal(0.0, 0.8, size=(2000, 1))
    cw_null = panel_bregman_clark_west(
        (y_null - noise) ** 2, y_null**2, pred_a=noise, pred_b=np.zeros_like(noise), horizon=1,
    )
    assert cw_null["raw_mean_diff"] < -0.4  # unadjusted favors smaller model!
    assert abs(cw_null["mean_diff"]) < 0.15  # CW adjustment restores unbiased zero mean!


# --- S1-C2: Proper scoring rules ---


def test_patton_fz0_full_cone_patton_fzg_real_line_and_pareto_es() -> None:
    # Full negative cone projection prevents NaN/inf/ratio blowup for positive var_q or crossed neg_es > var_q
    y_edge = np.array([-0.05, 0.02, -0.10], dtype=np.float64)
    v_bad = np.array([0.05, 0.00, -0.02], dtype=np.float64)
    e_bad = np.array([0.10, -0.001, -0.005], dtype=np.float64)  # includes positive and e > v!
    fz0_edge = patton_fz0_loss(y_edge, v_bad, e_bad, beta=0.05, eps=1e-6)
    assert np.all(np.isfinite(fz0_edge))
    # Verify exact match with manually projected cone
    v_safe = np.minimum(v_bad, -1e-6)
    e_safe = np.minimum(e_bad, v_safe)
    np.testing.assert_allclose(fz0_edge, patton_fz0_loss(y_edge, v_safe, e_safe, beta=0.05, eps=1e-6))

    # Dimitriadis & Bayer (2019) real-line FZG strictly minimized at true (VaR, -ES) even for positive-shifted Y
    rng = np.random.default_rng(2026)
    beta = 0.05
    for shift in (0.0, 0.50):
        y_mc = shift + rng.normal(0.0, 0.05, size=50_000)
        z_b = float(stats.norm.ppf(beta))
        true_v = shift + 0.05 * z_b
        true_e = shift - 0.05 * float(stats.norm.pdf(z_b) / beta)
        l_true = float(np.mean(patton_fzg_loss(y_mc, np.full_like(y_mc, true_v), np.full_like(y_mc, true_e), beta=beta)))
        assert math.isfinite(l_true)
        for dv, de in ((-0.03, 0.0), (0.03, 0.0), (0.0, -0.04), (0.0, 0.04)):
            l_bad = float(np.mean(patton_fzg_loss(y_mc, np.full_like(y_mc, true_v + dv), np.full_like(y_mc, true_e + de), beta=beta)))
            assert l_true < l_bad, f"FZG not strictly minimized for shift={shift}, dv={dv}, de={de}"

    # Pareto left-tail extrapolation below tau_1 = 0.005 improves ES accuracy for Student-t(df=5)
    df = 5.0
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    q_t = stats.t.ppf(taus, df=df)[None, :]
    es_flat = float(trapezoidal_es(q_t, STAGE1_QUANTILES, beta=0.05, pareto_tail=False)[0])
    es_par = float(trapezoidal_es(q_t, STAGE1_QUANTILES, beta=0.05, pareto_tail=True)[0])
    t_b = float(stats.t.ppf(0.05, df=df))
    es_true = float((stats.t.pdf(t_b, df=df) / 0.05) * ((df + t_b**2) / (df - 1.0)))
    assert es_par > es_flat
    assert abs(es_par - es_true) < abs(es_flat - es_true)
    # Non-negative leftmost quantile gracefully falls back to flat integral
    q_pos = np.linspace(0.01, 0.15, len(STAGE1_QUANTILES))[None, :]
    np.testing.assert_allclose(
        trapezoidal_es(q_pos, STAGE1_QUANTILES, beta=0.05, pareto_tail=True),
        trapezoidal_es(q_pos, STAGE1_QUANTILES, beta=0.05, pareto_tail=False),
    )
