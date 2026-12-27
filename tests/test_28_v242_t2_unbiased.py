"""Unit tests for v2.4.2 [P0] Unbiased Log-Symmetric T2 event-gated EWMA scale filter."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts import run_stage2_socp
from src.stage2.contracts import Stage2Config
from src.stage2.covariance import (
    apply_causal_ewma_scale,
    apply_event_gated_ewma_scale,
    extract_stage1_funnel_inputs,
)


def test_t2_defaults_and_cli_news_boost_zero(tmp_path: Path) -> None:
    cfg = Stage2Config()
    assert cfg.jump_gate_delta0 == pytest.approx(0.25)
    assert cfg.jump_gate_news_boost == pytest.approx(0.50)

    sig_fn = inspect.signature(apply_event_gated_ewma_scale)
    assert sig_fn.parameters["delta0"].default == pytest.approx(0.25)
    assert sig_fn.parameters["news_boost"].default == pytest.approx(0.50)

    sig_ex = inspect.signature(extract_stage1_funnel_inputs)
    assert sig_ex.parameters["jump_gate_delta0"].default == pytest.approx(0.25)
    assert sig_ex.parameters["jump_gate_news_boost"].default == pytest.approx(0.50)

    # CLI defaults inherit delta0=0.25, news_boost=0.50; explicit --jump-gate-news-boost 0.0 disables boost cleanly.
    rc = run_stage2_socp.main(
        [
            "--synthetic-smoke",
            "--scale-filter-mode",
            "event_gated_ewma",
            "--jump-gate-news-boost",
            "0.0",
            "--bootstrap-reps",
            "40",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "t2_unbiased_cli_zero_boost",
        ]
    )
    assert rc == 0
    rep = json.loads((tmp_path / "t2_unbiased_cli_zero_boost" / "stage2_report.json").read_text(encoding="utf-8"))
    assert rep["config"]["jump_gate_delta0"] == pytest.approx(0.25)
    assert rep["config"]["jump_gate_news_boost"] == pytest.approx(0.0)


def test_t2_stationary_lognormal_unbiased_under_active_news() -> None:
    """|mean_bias| < 0.2% on stationary i.i.d. log-normal scale noise (CV=10%, 30% active news days)."""
    rng = np.random.default_rng(2420)
    t_len = 2500
    n_assets = 64
    sigma0 = 0.02
    cv = 0.10
    sigma_z = math.sqrt(math.log(1.0 + cv * cv))
    # Mean-exact log-normal: E[raw] = sigma0
    z = rng.normal(0.0, 1.0, size=(t_len, n_assets))
    sigma_raw = sigma0 * np.exp(sigma_z * z - 0.5 * sigma_z * sigma_z)
    msg_count = (rng.random((t_len, n_assets)) < 0.30).astype(np.float64)

    burn = 200
    filt = apply_event_gated_ewma_scale(
        sigma_raw,
        lambda_max=0.90,
        lambda_min=0.15,
        kappa=3.0,
        delta0=0.25,
        news_boost=0.50,
        msg_count=msg_count,
    )
    static = apply_causal_ewma_scale(sigma_raw, ewma_lambda=0.90)

    mean_filt = float(np.mean(filt[burn:]))
    mean_static = float(np.mean(static[burn:]))
    rel_bias_vs_static = (mean_filt - mean_static) / mean_static
    rel_bias_vs_target = (mean_filt - sigma0) / sigma0

    assert abs(rel_bias_vs_static) < 0.002
    assert abs(rel_bias_vs_target) < 0.002


def test_t2_instant_upward_crash_response() -> None:
    """A 3x crash shock immediately drops effective memory to lambda_min and jumps rapidly on the shock bar."""
    sigma0 = 0.02
    shock_t = 10
    sigma_raw = np.full((25, 1), sigma0, dtype=np.float64)
    sigma_raw[shock_t, 0] = 3.0 * sigma0

    filt = apply_event_gated_ewma_scale(
        sigma_raw,
        lambda_max=0.90,
        lambda_min=0.15,
        kappa=3.0,
        delta0=0.25,
        news_boost=0.0,
    )
    static = apply_causal_ewma_scale(sigma_raw, ewma_lambda=0.90)

    # abs_log_jump = log(3) ~= 1.0986, z_jump = log(3) - 0.25 ~= 0.8486,
    # 0.90 * exp(-3 * 0.8486) ~= 0.0706 < lambda_min=0.15 -> effective lambda = lambda_min.
    expected_shock = 0.15 * sigma0 + 0.85 * (3.0 * sigma0)
    assert filt[shock_t, 0] == pytest.approx(expected_shock, abs=1e-12)
    assert filt[shock_t, 0] > static[shock_t, 0] + 0.025

    eff_lam = (3.0 * sigma0 - filt[shock_t, 0]) / (3.0 * sigma0 - sigma0)
    assert eff_lam == pytest.approx(0.15, abs=1e-12)


def test_t2_symmetric_post_crash_decay_and_news_boost_disable() -> None:
    """Post-crash recovery decays rapidly without upward sticking and matches downward shock recovery symmetrically."""
    sigma0 = 0.02
    factor = 3.0
    t_len = 30
    shock_t = 5

    # Column 0: upward 3x crash then return to baseline; Column 1: downward 1/3x drop then return to baseline.
    sig = np.full((t_len, 2), sigma0, dtype=np.float64)
    sig[shock_t, 0] = sigma0 * factor
    sig[shock_t, 1] = sigma0 / factor
    mc_all = np.full((t_len, 2), 4.0, dtype=np.float64)

    filt_no_boost = apply_event_gated_ewma_scale(
        sig,
        lambda_max=0.90,
        lambda_min=0.15,
        kappa=3.0,
        delta0=0.25,
        news_boost=0.0,
        msg_count=mc_all,
    )
    filt_no_news = apply_event_gated_ewma_scale(
        sig,
        lambda_max=0.90,
        lambda_min=0.15,
        kappa=3.0,
        delta0=0.25,
        news_boost=0.50,
        msg_count=None,
    )
    static = apply_causal_ewma_scale(sig, ewma_lambda=0.90)

    # news_boost=0.0 with active news matches pure-jump behavior bit-exact.
    np.testing.assert_array_equal(filt_no_boost, filt_no_news)

    # First step back to baseline (shock_t + 1) triggers rapid decay on BOTH upward and downward shocks.
    lam_up_shock = (sig[shock_t, 0] - filt_no_boost[shock_t, 0]) / (sig[shock_t, 0] - sigma0)
    lam_dn_shock = (filt_no_boost[shock_t, 1] - sig[shock_t, 1]) / (sigma0 - sig[shock_t, 1])
    assert lam_up_shock == pytest.approx(lam_dn_shock, abs=1e-12)
    assert lam_up_shock == pytest.approx(0.15, abs=1e-12)

    lam_up_rec1 = (filt_no_boost[shock_t + 1, 0] - sigma0) / (filt_no_boost[shock_t, 0] - sigma0)
    lam_dn_rec1 = (sigma0 - filt_no_boost[shock_t + 1, 1]) / (sigma0 - filt_no_boost[shock_t, 1])
    assert lam_up_rec1 < 0.25
    assert lam_dn_rec1 < 0.25
    assert abs(lam_up_rec1 - lam_dn_rec1) < 0.02

    # No upward sticking: normalized residual decays >85% within 2 bars (vs 19% for static EWMA(0.90)),
    # and matches downward-shock recovery symmetrically.
    up_frac_2 = abs(filt_no_boost[shock_t + 2, 0] - sigma0) / abs(filt_no_boost[shock_t, 0] - sigma0)
    dn_frac_2 = abs(filt_no_boost[shock_t + 2, 1] - sigma0) / abs(filt_no_boost[shock_t, 1] - sigma0)
    static_frac_2 = abs(static[shock_t + 2, 0] - sigma0) / abs(static[shock_t, 0] - sigma0)
    assert up_frac_2 < 0.20
    assert dn_frac_2 < 0.20
    assert abs(up_frac_2 - dn_frac_2) < 0.02
    assert up_frac_2 < 0.25 * static_frac_2

    # News boost symmetry outside deadband; suppressed inside deadband.
    sig_sym = np.array(
        [
            [sigma0, sigma0],
            [sigma0 * math.exp(0.15), sigma0 * math.exp(-0.15)],  # inside delta0=0.25
        ],
        dtype=np.float64,
    )
    mc_sym = np.array([[0.0, 0.0], [5.0, 5.0]], dtype=np.float64)
    in_news = apply_event_gated_ewma_scale(sig_sym, delta0=0.25, news_boost=0.50, msg_count=mc_sym)
    in_none = apply_event_gated_ewma_scale(sig_sym, delta0=0.25, news_boost=0.50, msg_count=None)
    np.testing.assert_allclose(in_news, in_none, rtol=0.0, atol=1e-15)

    sig_out = np.array(
        [
            [sigma0, sigma0],
            [sigma0 * math.exp(0.35), sigma0 * math.exp(-0.35)],  # outside delta0=0.25
        ],
        dtype=np.float64,
    )
    out_news = apply_event_gated_ewma_scale(sig_out, delta0=0.25, news_boost=0.50, msg_count=mc_sym)
    out_none = apply_event_gated_ewma_scale(sig_out, delta0=0.25, news_boost=0.50, msg_count=None)
    lam_news_up = (sig_out[1, 0] - out_news[1, 0]) / (sig_out[1, 0] - sigma0)
    lam_news_dn = (out_news[1, 1] - sig_out[1, 1]) / (sigma0 - sig_out[1, 1])
    lam_none_up = (sig_out[1, 0] - out_none[1, 0]) / (sig_out[1, 0] - sigma0)
    assert lam_news_up == pytest.approx(lam_news_dn, abs=1e-12)
    assert lam_news_up < lam_none_up


def test_t2_handles_zero_negative_and_nan_inputs_safely() -> None:
    sig = np.array(
        [
            [0.02, 0.0, -0.01],
            [0.0, float("nan"), 0.03],
            [-0.05, 0.02, float("inf")],
            [0.02, 0.02, 0.02],
        ],
        dtype=np.float64,
    )
    out = apply_event_gated_ewma_scale(sig, sigma_floor=1e-4)
    assert out.shape == sig.shape
    assert bool(np.all(np.isfinite(out)))
    assert bool(np.all(out >= 1e-4))
