"""Smoke and unit tests for Stage 1 scoring rules and econometric backtesting suite."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.evaluation.econometric_tests import (
    acerbi_szekely_z2,
    christoffersen_lr_cc,
    dynamic_quantile_oos_test,
    holm_bonferroni,
    kupiec_lr_uc,
    model_confidence_set,
    newey_west_hac_var,
    non_overlapping_hmp_test,
    panel_diebold_mariano,
    panel_giacomini_white,
    wilson_hmp,
)
from src.evaluation.stage1_scoring import (
    evaluate_stage1_scores,
    mean_pinball,
    patton_fz0_loss,
    trapezoidal_crps,
    trapezoidal_es,
    weighted_quantile_loss,
    winkler_interval_score,
)
from src.models.quantile_losses import STAGE1_QUANTILES


@pytest.mark.smoke
def test_patton_fz0_zero_degree_homogeneity_and_consistency() -> None:
    rng = np.random.default_rng(123)
    y = rng.normal(loc=0.0, scale=0.02, size=500)
    beta = 0.05
    v_true = np.full_like(y, stats.norm.ppf(beta, loc=0.0, scale=0.02))
    e_true = np.full_like(y, -0.02 * stats.norm.pdf(stats.norm.ppf(beta)) / beta)

    v_bad = v_true * 0.5
    e_bad = e_true * 0.5

    diff_base = patton_fz0_loss(y, v_true, e_true, beta=beta) - patton_fz0_loss(
        y, v_bad, e_bad, beta=beta
    )
    for scale in (0.25, 3.7, 50.0):
        diff_scaled = patton_fz0_loss(
            scale * y, scale * v_true, scale * e_true, beta=beta
        ) - patton_fz0_loss(scale * y, scale * v_bad, scale * e_bad, beta=beta)
        np.testing.assert_allclose(diff_scaled, diff_base, rtol=1e-10, atol=1e-12)

    assert np.mean(diff_base) < 0.0


@pytest.mark.smoke
def test_trapezoidal_es_crps_wql_winkler_exactness() -> None:
    # Constant quantile profile q_j = -0.04 => ES_0.05 == +0.04 exactly
    q_const = np.full((3, 15), -0.04, dtype=np.float64)
    es = trapezoidal_es(q_const, STAGE1_QUANTILES, beta=0.05)
    assert es.shape == (3,)
    np.testing.assert_allclose(es, 0.04, rtol=1e-12, atol=1e-12)

    # Known piecewise linear quantiles on [0, 1] -> CRPS >= 0 and exact at y == q
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    y = np.array([-0.05, 0.0, 0.03], dtype=np.float64)
    q_exact = np.broadcast_to(y[:, None], (3, len(taus))).copy()
    crps_zero = trapezoidal_crps(q_exact, y, STAGE1_QUANTILES)
    assert crps_zero.shape == (3,)
    np.testing.assert_allclose(crps_zero, 0.0, atol=1e-12)

    # Spread distribution -> strictly positive CRPS
    q_spread = y[:, None] + (taus[None, :] - 0.5) * 0.1
    crps_pos = trapezoidal_crps(q_spread, y, STAGE1_QUANTILES)
    assert np.all(crps_pos > 0.0)

    # Uniform(0, 1) exact analytical CRPS at y=0.5 is 1/12
    fine_taus = np.linspace(0.005, 0.995, 199)
    crps_unif = trapezoidal_crps(fine_taus[None, :], np.array([0.5]), fine_taus)
    np.testing.assert_allclose(crps_unif[0], 1.0 / 12.0, atol=1e-4)

    # Winkler exact hand calculation
    wkl = winkler_interval_score(
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([0.0, -2.0, 2.5]),
        alpha=0.10,
    )
    # widths = 2.0; penalty = 20.0 * overshoot
    np.testing.assert_allclose(wkl, [2.0, 2.0 + 20.0 * 1.0, 2.0 + 20.0 * 1.5])

    # WQL & mean_pinball with valid_mask ignoring corrupted masked entries
    q_panel = np.broadcast_to((taus - 0.5)[None, None, :] * 0.04, (4, 10, 15)).copy()
    y_panel = np.zeros((4, 10), dtype=np.float64)
    y_panel[3, :] = 1e6  # masked out
    mask = np.array([True, True, True, False])
    mask_2d = np.broadcast_to(mask[:, None], (4, 10))
    mp = mean_pinball(q_panel, y_panel, STAGE1_QUANTILES, valid_mask=mask_2d)
    wql = weighted_quantile_loss(q_panel, y_panel + 0.01, STAGE1_QUANTILES, valid_mask=mask_2d)
    assert np.isfinite(mp) and mp > 0.0
    assert np.isfinite(wql) and wql > 0.0

    summary = evaluate_stage1_scores(
        q_panel,
        y_panel + 0.01,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        valid_mask=mask,
    )
    for key in ("wql", "crps", "winkler", "fz0", "es", "coverage", "wql_h1", "fz0_h5", "crps_h10"):
        assert key in summary and np.isfinite(summary[key])
    assert summary["crps"] >= 0.0


@pytest.mark.smoke
def test_acerbi_szekely_z2_one_sided_left_tail() -> None:
    rng = np.random.default_rng(7)
    beta = 0.05
    t_len = 1500
    y = rng.normal(loc=0.0, scale=0.02, size=t_len)
    z_beta = stats.norm.ppf(beta)
    var_q = np.full(t_len, 0.02 * z_beta)
    es_true = np.full(t_len, 0.02 * stats.norm.pdf(z_beta) / beta)

    res_cal = acerbi_szekely_z2(y, var_q, es_true, beta=beta)
    assert abs(res_cal["statistic"]) < 0.25
    assert res_cal["p_value"] >= 0.05

    # Strongly underestimated ES -> Z2 < 0 and rejected (p < 0.05)
    res_under = acerbi_szekely_z2(y, var_q, es_true * 0.35, beta=beta)
    assert res_under["statistic"] < -0.5
    assert res_under["p_value"] < 0.05

    # Overestimated (conservative) ES -> Z2 > 0, one-sided test must NOT reject
    res_over = acerbi_szekely_z2(y, var_q, es_true * 2.5, beta=beta)
    assert res_over["statistic"] > 0.0
    assert res_over["p_value"] > 0.5


@pytest.mark.smoke
def test_non_overlapping_hmp_and_coverage_backtests() -> None:
    rng = np.random.default_rng(99)
    beta = 0.05
    t_len = 756

    # Well-calibrated i.i.d. Bernoulli(beta) hits across h = 1, 5, 10
    hits_good = rng.random(t_len) < beta
    uc_direct = kupiec_lr_uc(hits_good, beta=beta)
    cc_direct = christoffersen_lr_cc(hits_good, beta=beta)
    dq_direct = dynamic_quantile_oos_test(hits_good, beta=beta, n_lags=4)
    assert uc_direct["p_value"] > 0.05
    assert cc_direct["p_value"] > 0.05
    assert dq_direct["p_value"] > 0.05

    for h in (1, 5, 10):
        res_uc = non_overlapping_hmp_test(hits_good, horizon=h, test_type="uc", beta=beta)
        res_cc = non_overlapping_hmp_test(hits_good, horizon=h, test_type="cc", beta=beta, n_mc=500)
        res_dq = non_overlapping_hmp_test(hits_good, horizon=h, test_type="dq", beta=beta, n_mc=500)
        assert res_uc["n_subsamples"] == h
        assert res_uc["p_value"] > 0.01
        assert res_cc["p_value"] > 0.01
        assert res_dq["p_value"] > 0.01

    # Miscalibrated model (3x too many exceedances) -> rejected across h = 1, 5, 10
    hits_bad = rng.random(t_len) < 0.16
    for h in (1, 5, 10):
        res_bad = non_overlapping_hmp_test(hits_bad, horizon=h, test_type="uc", beta=beta)
        assert res_bad["p_value"] < 0.05

    # Wilson HMP sanity
    assert wilson_hmp([0.04]) == pytest.approx(0.04)
    assert wilson_hmp([0.02, 0.02, 0.02]) == pytest.approx(0.02)


@pytest.mark.smoke
def test_panel_dm_gw_holm_and_mcs() -> None:
    rng = np.random.default_rng(2026)
    t_len, n_stocks, horizon = 300, 12, 5

    # Common market shock + MA(h-1) autocorrelation
    eps_mkt = rng.normal(0.0, 1.0, size=t_len + horizon)
    ma_shock = np.convolve(eps_mkt, np.ones(horizon) / horizon, mode="valid")[:t_len]
    hac_var = newey_west_hac_var(ma_shock, lags=horizon - 1)
    assert hac_var > 0.0

    # Model A is clearly worse than Model B on cross-sectional panel
    base = 1.0 + 0.1 * ma_shock[:, None] + rng.normal(0.0, 0.05, size=(t_len, n_stocks))
    loss_a = base + 0.25
    loss_b = base

    dm_res = panel_diebold_mariano(loss_a, loss_b, horizon=horizon, alternative="greater")
    assert dm_res["mean_diff"] > 0.2
    assert dm_res["statistic"] > 3.0
    assert dm_res["p_value"] < 0.01

    # Equal models should not reject
    dm_eq = panel_diebold_mariano(
        base, base + rng.normal(0.0, 0.01, size=(t_len, n_stocks)), horizon=horizon
    )
    assert dm_eq["p_value"] > 0.05

    # Giacomini-White with conditioning instruments [1, msg_vol, vol_hat]
    msg_vol = rng.uniform(0.0, 3.0, size=t_len)
    sigma_hat = rng.uniform(0.01, 0.04, size=t_len)
    instruments = np.column_stack([np.ones(t_len), msg_vol, sigma_hat])
    loss_b_cond = base - 0.15 * msg_vol[:, None]
    gw_res = panel_giacomini_white(loss_a, loss_b_cond, instruments=instruments, horizon=horizon)
    assert gw_res["df"] == 3.0
    assert gw_res["p_value"] < 0.01

    # Holm-Bonferroni FWER control
    holm = holm_bonferroni([0.004, 0.02, 0.04, 0.40], alpha=0.05)
    # Sorted: 0.004*4=0.016 (rej), 0.02*3=0.06 > 0.05 (stop!)
    np.testing.assert_allclose(holm["adjusted_p_values"], [0.016, 0.06, 0.08, 0.40])
    assert holm["reject"].tolist() == [True, False, False, False]

    # Hansen Model Confidence Set with block_len = max(h, 10)
    losses_dict = {
        "best_1": base,
        "best_2": base + rng.normal(0.0, 0.005, size=(t_len, n_stocks)),
        "inferior": base + 0.35,
    }
    mcs = model_confidence_set(losses_dict, alpha=0.10, horizon=horizon, n_boot=400, seed=42)
    assert mcs["block_len"] == max(horizon, 10)
    assert "best_1" in mcs["mcs_names"]
    assert "best_2" in mcs["mcs_names"]
    assert "inferior" not in mcs["mcs_names"]
