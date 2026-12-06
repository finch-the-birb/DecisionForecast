"""Smoke tests for Sprint 4.12 rolling GJRGARCHSkewTBaseline parameter and forecast guards."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import arch
import numpy as np
import pandas as pd
import pytest
from arch.univariate import SkewStudent

from src.evaluation.stage1_scoring import (
    evaluate_stage1_scores,
    patton_fz0_loss,
    trapezoidal_es,
)
from src.models.baselines_econometric import (
    GJRGARCHSkewTBaseline,
    _clean_returns_1d,
    _empirical_sqrt_h_fallback,
)
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke

_LOGGER_NAME = "src.models.baselines_econometric"


def _simulate_stationary_gjr_skewt_series(
    n_steps: int = 360,
    *,
    seed: int = 41201,
    mu: float = 0.0002,
    alpha: float = 0.06,
    gamma: float = 0.10,
    beta: float = 0.83,
    eta: float = 5.5,
    lam: float = -0.25,
    uncond_sigma: float = 0.016,
) -> np.ndarray:
    """Simulate a stationary GJR-GARCH(1,1) series with Hansen Skew-t innovations."""
    dist = SkewStudent(seed=seed)
    sim_fn = dist.simulate([eta, lam])
    z_seq = np.asarray(sim_fn(n_steps), dtype=np.float64)

    persistence = alpha + 0.5 * gamma + beta
    assert 0.0 < persistence < 0.99
    var_bar = uncond_sigma * uncond_sigma
    omega = (1.0 - persistence) * var_bar

    rets = np.empty(n_steps, dtype=np.float64)
    v_t = var_bar
    for t in range(n_steps):
        eps_t = math.sqrt(v_t) * float(z_seq[t])
        rets[t] = mu + eps_t
        neg = 1.0 if eps_t < 0.0 else 0.0
        v_t = omega + (alpha + gamma * neg) * (eps_t * eps_t) + beta * v_t
    return rets


@dataclass
class _MockForecast:
    mean: pd.DataFrame
    variance: pd.DataFrame


class _MockFitResult:
    def __init__(
        self,
        params: dict[str, float],
        *,
        mean_scaled: np.ndarray,
        var_scaled: np.ndarray,
    ) -> None:
        self.params = pd.Series(params, dtype=np.float64)
        self._mean_scaled = np.asarray(mean_scaled, dtype=np.float64)
        self._var_scaled = np.asarray(var_scaled, dtype=np.float64)

    def forecast(self, horizon: int, reindex: bool = False) -> _MockForecast:
        assert not reindex
        assert self._mean_scaled.shape == (horizon,)
        assert self._var_scaled.shape == (horizon,)
        return _MockForecast(
            mean=pd.DataFrame([self._mean_scaled]),
            variance=pd.DataFrame([self._var_scaled]),
        )


class _MockArchModel:
    def __init__(
        self,
        fit_result: _MockFitResult,
        *,
        ppf_override: np.ndarray | None = None,
    ) -> None:
        self._fit_result = fit_result
        self._skewt = SkewStudent()
        self._ppf_override = ppf_override
        self.distribution = self

    def fit(self, disp: str = "off", show_warning: bool = False) -> _MockFitResult:
        assert disp == "off"
        assert not show_warning
        return self._fit_result

    def ppf(self, quantiles: list[float], parameters: list[float]) -> np.ndarray:
        if self._ppf_override is not None:
            return np.asarray(self._ppf_override, dtype=np.float64)
        return np.asarray(self._skewt.ppf(quantiles, parameters), dtype=np.float64)


def _install_mock_arch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    omega_ret_scale: float = 1.5e-5,
    alpha: float = 0.05,
    gamma: float = 0.08,
    beta: float = 0.85,
    eta: float = 6.0,
    lam: float = -0.15,
    horizon: int = 10,
    mean_ret_proj: np.ndarray | None = None,
    var_ret_proj: np.ndarray | None = None,
    ppf_override: np.ndarray | None = None,
) -> None:
    params = {
        "mu": 0.02,
        "omega": omega_ret_scale * 10000.0,
        "alpha[1]": alpha,
        "gamma[1]": gamma,
        "beta[1]": beta,
        "eta": eta,
        "lambda": lam,
    }
    mean_scaled = (
        np.full(horizon, 0.02, dtype=np.float64)
        if mean_ret_proj is None
        else np.asarray(mean_ret_proj, dtype=np.float64) * 100.0
    )
    var_scaled = (
        np.full(horizon, 0.015 * 0.015 * 10000.0, dtype=np.float64)
        if var_ret_proj is None
        else np.asarray(var_ret_proj, dtype=np.float64) * 10000.0
    )
    res = _MockFitResult(params, mean_scaled=mean_scaled, var_scaled=var_scaled)
    mock_am = _MockArchModel(res, ppf_override=ppf_override)
    monkeypatch.setattr(arch, "arch_model", lambda *args, **kwargs: mock_am)


def test_stationary_gjr_skewt_series_succeeds_without_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rets = _simulate_stationary_gjr_skewt_series(n_steps=380, seed=41201)
    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)
    fallback = _empirical_sqrt_h_fallback(
        _clean_returns_1d(rets), model.horizon, np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    )

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q_hat = model.fit_predict(rets)

    assert caplog.records == []
    assert q_hat.shape == (10, len(STAGE1_QUANTILES))
    assert np.isfinite(q_hat).all()
    assert np.all(q_hat[:, :-1] <= q_hat[:, 1:])
    assert not np.allclose(q_hat, fallback)


@pytest.mark.parametrize(
    ("alpha", "gamma", "beta"),
    [
        (0.08, 0.04, 0.899),  # persistence == 0.999 exact boundary
        (0.12, 0.16, 0.84),  # persistence == 1.04 explosive IGARCH
        (0.0, -1e-6, 0.0),  # persistence < 0.0
    ],
)
def test_explosive_or_invalid_persistence_triggers_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    alpha: float,
    gamma: float,
    beta: float,
) -> None:
    rets = _simulate_stationary_gjr_skewt_series(n_steps=200, seed=41202)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    expected_fb = _empirical_sqrt_h_fallback(_clean_returns_1d(rets), 10, taus)

    _install_mock_arch(monkeypatch, alpha=alpha, gamma=gamma, beta=beta)
    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q_hat = model.fit_predict(rets)

    np.testing.assert_allclose(q_hat, expected_fb, rtol=0.0, atol=0.0)
    assert any("persistence" in rec.message for rec in caplog.records)


def test_real_mle_regime_shift_persistence_boundary_triggers_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Abrupt calm-to-crisis regime shift pushing real arch MLE to pers~1.0 falls back cleanly."""
    rng = np.random.default_rng(101)
    rets = np.concatenate(
        [
            rng.normal(0.0002, 0.005, size=140),
            rng.normal(-0.001, 0.060, size=70),
        ]
    )
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    expected_fb = _empirical_sqrt_h_fallback(_clean_returns_1d(rets), 10, taus)
    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=100)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q_hat = model.fit_predict(rets)

    np.testing.assert_allclose(q_hat, expected_fb, rtol=0.0, atol=0.0)
    assert len(caplog.records) >= 1


@pytest.mark.parametrize(
    ("eta", "lam", "expected_token"),
    [
        (2.01, -0.10, "eta"),
        (2.1, 0.05, "eta"),
        (5.0, 0.99, "lambda"),
        (5.0, -0.995, "lambda"),
    ],
)
def test_degenerate_skewt_shape_params_trigger_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    eta: float,
    lam: float,
    expected_token: str,
) -> None:
    rets = _simulate_stationary_gjr_skewt_series(n_steps=200, seed=41203)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    expected_fb = _empirical_sqrt_h_fallback(_clean_returns_1d(rets), 10, taus)

    _install_mock_arch(monkeypatch, eta=eta, lam=lam)
    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q_hat = model.fit_predict(rets)

    np.testing.assert_allclose(q_hat, expected_fb, rtol=0.0, atol=0.0)
    assert any(expected_token in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    ("omega_ret", "alpha", "gamma", "beta", "expected_token"),
    [
        (-2e-8, 0.05, 0.04, 0.85, "omega"),
        (1e-5, -2e-6, 0.04, 0.85, "alpha"),
        (1e-5, 0.05, 0.04, -2e-6, "beta"),
        (1e-5, 0.02, -0.02002, 0.85, "alpha + min(gamma, 0)"),
    ],
)
def test_negative_variance_positivity_violations_trigger_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    omega_ret: float,
    alpha: float,
    gamma: float,
    beta: float,
    expected_token: str,
) -> None:
    rets = _simulate_stationary_gjr_skewt_series(n_steps=200, seed=41204)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    expected_fb = _empirical_sqrt_h_fallback(_clean_returns_1d(rets), 10, taus)

    _install_mock_arch(
        monkeypatch, omega_ret_scale=omega_ret, alpha=alpha, gamma=gamma, beta=beta
    )
    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q_hat = model.fit_predict(rets)

    np.testing.assert_allclose(q_hat, expected_fb, rtol=0.0, atol=0.0)
    assert any(expected_token in rec.message for rec in caplog.records)


def test_explosive_sigma_cum_forecast_triggers_fallback_with_negative_patton_fz0(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rets = _simulate_stationary_gjr_skewt_series(n_steps=260, seed=41205)
    clean_rets = _clean_returns_1d(rets)
    std_r = float(np.std(clean_rets))
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    horizon = 10
    expected_fb = _empirical_sqrt_h_fallback(clean_rets, horizon, taus)

    # Set per-step variance to (12 * std_r)^2 so sigma_cum = 12 * sqrt(h) * std_r > 10 * sqrt(h) * std_r.
    explosive_var = np.full(horizon, (12.0 * max(std_r, 1e-4)) ** 2, dtype=np.float64)
    _install_mock_arch(monkeypatch, var_ret_proj=explosive_var, horizon=horizon)
    model = GJRGARCHSkewTBaseline(horizon=horizon, quantiles=STAGE1_QUANTILES, min_history=120)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q_hat = model.fit_predict(rets)

    np.testing.assert_allclose(q_hat, expected_fb, rtol=0.0, atol=0.0)
    assert any("sigma_cum" in rec.message for rec in caplog.records)

    # Evaluate Patton FZ0 across a panel of realized cumulative log-returns to confirm < 0 and finite.
    rng = np.random.default_rng(41206)
    n_eval = 128
    step_rets = rng.normal(0.0, std_r, size=(n_eval, horizon))
    y_cum = np.cumsum(step_rets, axis=-1)  # [N, H]
    q_panel = np.broadcast_to(q_hat[None, :, :], (n_eval, horizon, len(STAGE1_QUANTILES)))

    beta = 0.05
    idx_05 = list(STAGE1_QUANTILES).index(beta)
    var_05 = q_panel[..., idx_05]
    neg_es_05 = -trapezoidal_es(q_panel, STAGE1_QUANTILES, beta=beta)
    fz0_vals = patton_fz0_loss(y_cum, var_05, neg_es_05, beta=beta)
    assert np.isfinite(fz0_vals).all()
    assert float(np.mean(fz0_vals)) < 0.0

    scores = evaluate_stage1_scores(q_panel, y_cum, quantiles=STAGE1_QUANTILES, alpha=0.10)
    assert math.isfinite(scores["fz0"])
    assert scores["fz0"] < 0.0


def test_non_finite_outputs_and_exceptions_log_warning_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rets = _simulate_stationary_gjr_skewt_series(n_steps=200, seed=41207)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    expected_fb = _empirical_sqrt_h_fallback(_clean_returns_1d(rets), 10, taus)
    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)

    # 1. Non-finite z_q
    bad_zq = np.zeros(len(STAGE1_QUANTILES), dtype=np.float64)
    bad_zq[0] = np.nan
    _install_mock_arch(monkeypatch, ppf_override=bad_zq)
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q1 = model.fit_predict(rets)
    np.testing.assert_allclose(q1, expected_fb, rtol=0.0, atol=0.0)
    assert any("z_q" in rec.message for rec in caplog.records)

    # 2. Exception raised during arch_model fit
    caplog.clear()

    def _raise_fit(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("optimizer failed to converge")

    monkeypatch.setattr(arch, "arch_model", _raise_fit)
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        q2 = model.fit_predict(rets)
    np.testing.assert_allclose(q2, expected_fb, rtol=0.0, atol=0.0)
    assert any("RuntimeError" in rec.message for rec in caplog.records)
