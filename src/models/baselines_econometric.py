"""Stage 1 econometric and linear quantile baselines on the unified H=10, Q=15 protocol.

Grounded in [Gasthaus_2019 | pp. 5, 8], [Chernozhukov_2010_Noncrossing_correct.pdf | pp. 4-6 | Eqs. (2.1)-(2.2)],
[Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)],
and [Engle_Manganelli_2004_CAViaR_correct.pdf | pp. 5-8 | Eq. (5)].
"""
from __future__ import annotations

import contextlib
import logging
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from joblib import Parallel, delayed  # type: ignore[import-untyped]
from scipy import optimize, stats  # type: ignore[import-untyped]

from src.features.orthogonal_basis import (
    EXO_IDX_DOWNSIDE_SEMIVAR_20D,
    EXO_IDX_NEG_RET_EWMA_VOL,
    EXO_IDX_VIX_LOG_DELTA,
    EXO_IDX_VIX_LOG_LEVEL,
    EXO_IDX_VIX_SMA20_RATIO,
)
from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles

ASYM_HAR_V2_FEATURE_DIM: int = 12


def _check_gjr_skewt_params(
    omega: float, alpha: float, gamma: float, beta: float, eta: float, lam: float,
) -> tuple[bool, bool]:
    """Validate GJR-GARCH Skew-t parameters; return ``(is_valid, persistence_clipped)``."""
    persistence = alpha + 0.5 * gamma + beta
    pers_bad = not (0.0 <= persistence < 0.999)
    valid = (
        bool(np.isfinite((omega, alpha, gamma, beta, eta, lam)).all())
        and omega >= -1e-8
        and alpha >= -1e-6
        and beta >= -1e-6
        and (alpha + min(gamma, 0.0)) >= -1e-5
        and not pers_bad
        and eta > 2.2
        and abs(lam) < 0.95
    )
    return valid, pers_bad


@dataclass
class GJRGARCHTelemetry:
    """Diagnostic counters for GJR-GARCH and GARCH-X estimation stability."""
    total_fits: int = 0
    convergence_failures: int = 0
    stationarity_clips: int = 0
    fallback_sqrt_h_count: int = 0

    @property
    def fallback_sqrt_h_rate(self) -> float:
        return float(self.fallback_sqrt_h_count) / float(max(self.total_fits, 1))

    def merge(self, other: GJRGARCHTelemetry) -> None:
        self.total_fits += int(other.total_fits)
        self.convergence_failures += int(other.convergence_failures)
        self.stationarity_clips += int(other.stationarity_clips)
        self.fallback_sqrt_h_count += int(other.fallback_sqrt_h_count)

    def to_dict(self, prefix: str = "gjr_") -> dict[str, float]:
        return {
            f"{prefix}total_fits": float(self.total_fits),
            f"{prefix}convergence_failures": float(self.convergence_failures),
            f"{prefix}stationarity_clips": float(self.stationarity_clips),
            f"{prefix}fallback_sqrt_h_count": float(self.fallback_sqrt_h_count),
            f"{prefix}fallback_sqrt_h_rate": self.fallback_sqrt_h_rate,
        }


def _clean_returns_1d(returns_1d: np.ndarray) -> np.ndarray:
    arr = np.asarray(returns_1d, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def _empirical_sqrt_h_fallback(clean_rets: np.ndarray, horizon: int, taus: np.ndarray) -> np.ndarray:
    """Safe empirical/normal fallback producing sorted ``[H, Q]`` cumulative log-return quantiles."""
    n_obs = clean_rets.size
    if n_obs == 0:
        mu, sigma, z_q = 0.0, 0.01, stats.norm.ppf(taus)
    elif n_obs == 1:
        mu, sigma, z_q = float(clean_rets[0]), 0.01, stats.norm.ppf(taus)
    else:
        mu, sigma = float(np.mean(clean_rets)), float(np.std(clean_rets))
        if not np.isfinite(sigma) or sigma < 1e-8:
            sigma, z_q = 0.01, stats.norm.ppf(taus)
        else:
            z_q = np.quantile((clean_rets - mu) / sigma, taus) if n_obs >= 20 else stats.norm.ppf(taus)
    mu = mu if np.isfinite(mu) else 0.0
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    return np.sort(steps[:, None] * mu + np.sqrt(steps)[:, None] * sigma * z_q[None, :], axis=-1)


class QRRidgeBaseline:
    """Flattened-window linear quantile regression with L2 penalty via L-BFGS-B."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, l2_alpha: float = 1e-2, delta: float = 1e-3, max_iter: int = 100) -> None:
        if horizon < 1 or max_iter < 1 or l2_alpha < 0.0 or delta <= 0.0:
            raise ValueError("Expected horizon >= 1, max_iter >= 1, l2_alpha >= 0, delta > 0")
        self.horizon, self.quantiles = int(horizon), _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.l2_alpha, self.delta, self.max_iter = float(l2_alpha), float(delta), int(max_iter)
        self._taus = np.asarray(self.quantiles, dtype=np.float64)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    @staticmethod
    def _flatten_x(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim < 2:
            raise ValueError(f"Expected X with ndim >= 2 [N, ...], got shape {arr.shape}")
        return arr.reshape(arr.shape[0], -1)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> QRRidgeBaseline:
        x_flat, y_arr = self._flatten_x(X), np.asarray(Y, dtype=np.float64)
        y_arr = y_arr[:, None] if (y_arr.ndim == 1 and self.horizon == 1) else y_arr
        if y_arr.shape != (x_flat.shape[0], self.horizon) or not (np.isfinite(x_flat).all() and np.isfinite(y_arr).all()):
            raise ValueError(f"Expected finite X and Y shape {(x_flat.shape[0], self.horizon)}, got {y_arr.shape}")
        n_samples, n_features = x_flat.shape
        n_outputs = self.horizon * self.n_quantiles
        taus_row, y_rep = np.tile(self._taus, self.horizon)[None, :], np.repeat(y_arr, self.n_quantiles, axis=1)
        inv_elems, inv_delta = 1.0 / float(n_samples * n_outputs), 1.0 / self.delta

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[: n_features * n_outputs].reshape(n_features, n_outputs), params[n_features * n_outputs :]
            u = y_rep - (x_flat @ w + b[None, :])
            abs_u, asym = np.abs(u), np.abs(taus_row - (u < 0.0))
            huber = np.where(abs_u <= self.delta, 0.5 * (u * u) * inv_delta, abs_u - 0.5 * self.delta)
            eff_l2 = self.l2_alpha / float(n_outputs)
            total_loss = float(np.sum(asym * huber) * inv_elems) + 0.5 * eff_l2 * float(np.sum(w * w))
            grad_preds = -(asym * np.clip(u * inv_delta, -1.0, 1.0)) * inv_elems
            return total_loss, np.concatenate([(x_flat.T @ grad_preds + eff_l2 * w).ravel(), np.sum(grad_preds, axis=0)])

        init_params = np.zeros((n_features + 1) * n_outputs, dtype=np.float64)
        init_params[n_features * n_outputs :] = np.quantile(y_arr, self._taus, axis=0).T.ravel()
        opt_params = np.asarray(optimize.minimize(_loss_and_grad, init_params, method="L-BFGS-B", jac=True, options={"maxiter": self.max_iter}).x, dtype=np.float64)
        self.coef_ = opt_params[: n_features * n_outputs].reshape(n_features, n_outputs)
        self.intercept_, self.n_features_in_ = opt_params[n_features * n_outputs :], n_features
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None or self.n_features_in_ is None:
            raise RuntimeError("QRRidgeBaseline must be fitted before calling predict()")
        x_flat = self._flatten_x(X)
        if x_flat.shape[1] != self.n_features_in_ or not np.isfinite(x_flat).all():
            raise ValueError(f"Invalid X shape {x_flat.shape} or non-finite values (expected {self.n_features_in_} features)")
        sorted_q = np.sort((x_flat @ self.coef_ + self.intercept_[None, :]).reshape(x_flat.shape[0], self.horizon, self.n_quantiles), axis=-1)  # [N, H, Q]
        assert sorted_q.shape == (x_flat.shape[0], self.horizon, self.n_quantiles) and np.isfinite(sorted_q).all()
        return sorted_q


class GJRGARCHSkewTBaseline:
    """GJR-GARCH(1,1) with Hansen Skew-t innovations and multi-horizon quantile projection."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, min_history: int = 120) -> None:
        if horizon < 1 or min_history < 1:
            raise ValueError("horizon and min_history must be >= 1")
        self.horizon, self.min_history = int(horizon), int(min_history)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles, self._taus = len(self.quantiles), np.asarray(self.quantiles, dtype=np.float64)
        self.telemetry = GJRGARCHTelemetry()

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        self.telemetry.total_fits += 1
        clean_rets = _clean_returns_1d(returns_1d)
        std_r = float(np.std(clean_rets)) if clean_rets.size > 1 else 0.0
        if clean_rets.size < self.min_history or np.allclose(clean_rets, clean_rets[0]) or not np.isfinite(std_r) or std_r < 1e-8:
            self.telemetry.fallback_sqrt_h_count += 1
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        logger = logging.getLogger(__name__)
        try:
            from arch import arch_model  # type: ignore[import-untyped]

            am = arch_model(clean_rets * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)
            if int(getattr(res, "convergence_flag", 0)) != 0:
                self.telemetry.convergence_failures += 1

            omega = float(res.params["omega"]) / 10000.0
            alpha, gamma, beta = float(res.params["alpha[1]"]), float(res.params["gamma[1]"]), float(res.params["beta[1]"])
            eta, lam = float(res.params["eta"]), float(res.params["lambda"])
            params_ok, pers_bad = _check_gjr_skewt_params(omega, alpha, gamma, beta, eta, lam)
            if pers_bad:
                self.telemetry.stationarity_clips += 1
            if not params_ok:
                logger.warning("GJRGARCHSkewTBaseline parameter guard tripped; using empirical fallback.")
                self.telemetry.fallback_sqrt_h_count += 1
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            fc = res.forecast(horizon=self.horizon, reindex=False)
            mean_proj = np.asarray(fc.mean.values[-1], dtype=np.float64) / 100.0
            raw_var_proj = np.asarray(fc.variance.values[-1], dtype=np.float64) / 10000.0
            if not (np.isfinite(mean_proj).all() and np.isfinite(raw_var_proj).all()):
                self.telemetry.fallback_sqrt_h_count += 1
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            z_q = np.asarray(am.distribution.ppf(list(self.quantiles), [eta, lam]), dtype=np.float64)
            std_ref = max(std_r, 1e-4)
            var_cap = (10.0 * std_ref) ** 2
            var_safe = np.clip(raw_var_proj, 1e-12, var_cap)
            mu_cum, sigma_cum = np.cumsum(mean_proj), np.sqrt(np.cumsum(var_safe))
            sigma_cap = 10.0 * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64)) * std_ref
            if not (np.isfinite(z_q).all() and float(np.max(np.abs(z_q))) <= 50.0):
                self.telemetry.fallback_sqrt_h_count += 1
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
            q_hat = mu_cum[:, None] + sigma_cum[:, None] * z_q[None, :]
            if not (np.isfinite(q_hat).all() and (sigma_cum > 0.0).all() and (sigma_cum <= sigma_cap).all()):
                self.telemetry.fallback_sqrt_h_count += 1
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
            sorted_q = np.sort(q_hat, axis=-1)  # [H, Q]
            assert sorted_q.shape == (self.horizon, self.n_quantiles)
            return sorted_q
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, FloatingPointError, KeyError, IndexError) as exc:
            logger.warning("GJRGARCHSkewTBaseline exception (%s: %s); using fallback.", type(exc).__name__, exc)
            self.telemetry.convergence_failures += 1
            self.telemetry.fallback_sqrt_h_count += 1
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)


def _filter_garch_x_var(
    r: np.ndarray, x: np.ndarray, mu: float, om: float, al: float, ga: float, be: float, d1: float, d2: float, h0: float,
    *, h_max: float | None = None,
) -> np.ndarray:
    """Fast vectorized-forcing, variance-clipped GJR-GARCH-X variance filter."""
    n = int(r.shape[0])
    v_floor = 1e-12
    if n == 0:
        return np.empty(0, dtype=np.float64)
    h0_clean = float(h0) if np.isfinite(h0) else v_floor
    h_cap = float(h_max) if (h_max is not None and np.isfinite(h_max) and h_max > v_floor) else max(1e4 * max(h0_clean, 1e-4), 1e2)
    h_cur = float(min(max(h0_clean, v_floor), h_cap))
    if n == 1:
        return np.array([h_cur], dtype=np.float64)
    r_prev = r[:-1]
    ep = r_prev - mu
    arch_coeff = np.where(r_prev < 0.0, al + ga, al)
    forcing = om + arch_coeff * (ep * ep) + d1 * x[:-1, 0] + d2 * x[:-1, 1]
    np.nan_to_num(forcing, copy=False, nan=v_floor, posinf=h_cap, neginf=0.0)
    be_f = float(be)
    h_list = [h_cur]
    append = h_list.append
    for ut in forcing.tolist():
        nxt = be_f * h_cur + ut
        if nxt < v_floor:
            h_cur = v_floor
        elif nxt > h_cap:
            h_cur = h_cap
        else:
            h_cur = nxt
        append(h_cur)
    return np.asarray(h_list, dtype=np.float64)


class GJRGARCHXSkewTBaseline:
    """Equal-information GJR-GARCH-X with lagged intraday range + VIX variance and Skew-t quantiles."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, min_history: int = 60) -> None:
        if horizon < 1 or min_history < 1:
            raise ValueError("horizon and min_history must be >= 1")
        self.horizon, self.min_history = int(horizon), int(min_history)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles, self._taus = len(self.quantiles), np.asarray(self.quantiles, dtype=np.float64)
        self.telemetry = GJRGARCHTelemetry()
        self._params_: tuple[float, ...] | None = None
        self._z_q_: np.ndarray | None = None
        self._fallback_: np.ndarray | None = None
        self._fitted = False

    @staticmethod
    def _prepare_inputs(returns_1d: np.ndarray, exo_var_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, x = np.asarray(returns_1d, dtype=np.float64).reshape(-1), np.asarray(exo_var_2d, dtype=np.float64)
        x = x[:, None] if x.ndim == 1 else x
        if x.ndim != 2 or x.shape[0] != r.shape[0] or x.shape[1] < 1:
            raise ValueError(f"Expected exo_var_2d [T={r.shape[0]}, D>=1], got {x.shape}")
        x2 = x[:, :2] if x.shape[1] >= 2 else np.column_stack([x[:, 0], np.zeros(r.shape[0], dtype=np.float64)])
        valid = np.isfinite(r)
        return r[valid], np.maximum(np.nan_to_num(x2[valid], nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    @staticmethod
    def _fit_ar1_train(s: np.ndarray) -> tuple[float, float]:
        if s.size < 4 or (vx := float(np.var(s[:-1]))) <= 1e-20:
            return max(float(np.mean(s)) if s.size > 0 else 0.0, 0.0), 0.0
        phi = float(np.clip(np.cov(s[:-1], s[1:], ddof=0)[0, 1] / vx, 0.0, 0.995))
        return max(float(np.mean(s)) * (1.0 - phi), 0.0), phi

    def fit(self, returns_1d: np.ndarray, exo_var_2d: np.ndarray) -> Self:
        self.telemetry.total_fits += 1
        r, x = self._prepare_inputs(returns_1d, exo_var_2d)
        self._fallback_, self._params_, self._z_q_, self._fitted = _empirical_sqrt_h_fallback(r, self.horizon, self._taus), None, None, True
        std_r = float(np.std(r)) if r.size > 1 else 0.0
        if r.size < self.min_history or np.allclose(r, r[0]) or not np.isfinite(std_r) or std_r < 1e-8:
            self.telemetry.fallback_sqrt_h_count += 1
            return self

        s_r, v0 = max(std_r, 1e-5), max(std_r * std_r, 1e-10)
        r_s, x_scale = r / s_r, np.maximum(np.mean(x, axis=0), 1e-12)
        x_s = np.clip(x / x_scale[None, :], 0.0, 50.0)
        bounds = [(-2.0, 2.0), (1e-4, 2.0), (0.0, 0.45), (0.0, 0.60), (0.0, 0.98), (0.0, 1.0), (0.0, 1.0)]
        init = np.array([float(np.mean(r_s)), 0.05, 0.04, 0.08, 0.80, 0.03, 0.03], dtype=np.float64)

        def _qml(th: np.ndarray) -> float:
            hs = _filter_garch_x_var(r_s, x_s, float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4]), float(th[5]), float(th[6]), 1.0, h_max=1e4)
            if not np.isfinite(hs).all():
                return 1e6
            return 0.5 * float(np.mean(np.log(hs) + ((r_s - float(th[0])) ** 2) / hs)) + 100.0 * max(0.0, float(th[2]) + 0.5 * float(th[3]) + float(th[4]) - 0.995) ** 2

        try:
            res = optimize.minimize(_qml, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
            if not np.isfinite(res.fun):
                self.telemetry.convergence_failures += 1
                self.telemetry.fallback_sqrt_h_count += 1
                return self
            if not bool(res.success):
                self.telemetry.convergence_failures += 1
            mu_s, om_s, al, ga, be, td1, td2 = (float(v) for v in res.x)
            if (pers := al + 0.5 * ga + be) > 0.995:
                al, ga, be = al * (0.995 / pers), ga * (0.995 / pers), be * (0.995 / pers)
                self.telemetry.stationarity_clips += 1
            mu, omega = mu_s * s_r, max(om_s * v0, 1e-12)
            d1, d2 = max(td1 * (v0 / float(x_scale[0])), 0.0), max(td2 * (v0 / float(x_scale[1])), 0.0)
            h_tr = _filter_garch_x_var(r, x, mu, omega, al, ga, be, d1, d2, v0, h_max=max(1e4 * v0, 1.0))
            z_tr = np.clip((r - mu) / np.sqrt(np.maximum(h_tr, 1e-12)), -15.0, 15.0)
            z_tr = (z_tr - float(np.mean(z_tr))) / max(float(np.std(z_tr)), 1e-6)
            z_q = np.quantile(z_tr, self._taus)
            with contextlib.suppress(ImportError, ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                from arch.univariate import SkewStudent  # type: ignore[import-untyped]

                dist, ones = SkewStudent(), np.ones_like(z_tr)
                sk = optimize.minimize(
                    lambda p: -float(dist.loglikelihood([float(p[0]), float(p[1])], z_tr, ones, individual=False)),
                    np.array([8.0, -0.05], dtype=np.float64), method="L-BFGS-B", bounds=[(2.2, 100.0), (-0.95, 0.95)], options={"maxiter": 35},
                )
                if np.isfinite(cand_zq := np.asarray(dist.ppf(list(self.quantiles), [float(sk.x[0]), float(sk.x[1])]), dtype=np.float64)).all():
                    z_q = cand_zq
            c0, phi0 = self._fit_ar1_train(x[:, 0])
            c1, phi1 = self._fit_ar1_train(x[:, 1])
            self._params_, self._z_q_ = (mu, omega, al, ga, be, d1, d2, v0, std_r, c0, phi0, c1, phi1), np.sort(z_q)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, FloatingPointError):
            self.telemetry.convergence_failures += 1
            self.telemetry.fallback_sqrt_h_count += 1
        return self

    def predict(self, returns_1d: np.ndarray, exo_var_2d: np.ndarray) -> np.ndarray:
        if not self._fitted or self._fallback_ is None:
            raise RuntimeError("GJRGARCHXSkewTBaseline must be fitted before predict()")
        if self._params_ is None or self._z_q_ is None:
            return self._fallback_.copy()
        r, x = self._prepare_inputs(returns_1d, exo_var_2d)
        if r.size == 0:
            return self._fallback_.copy()
        mu, omega, al, ga, be, d1, d2, v0, std_tr, c0, phi0, c1, phi1 = self._params_
        h_cap = max(1e4 * max(v0, 1e-8), 1.0)
        h_hist = _filter_garch_x_var(r, x, mu, omega, al, ga, be, d1, d2, v0, h_max=h_cap)
        rl, hl, x0, x1 = float(r[-1]), float(h_hist[-1]), float(x[-1, 0]), float(x[-1, 1])
        pers, var_proj = min(al + 0.5 * ga + be, 0.995), np.empty(self.horizon, dtype=np.float64)
        var_proj[0] = float(np.clip(omega + (al + ga * (1.0 if rl < 0.0 else 0.0)) * ((rl - mu) ** 2) + be * hl + d1 * x0 + d2 * x1, 1e-12, h_cap))
        for s in range(1, self.horizon):
            x0, x1 = max(c0 + phi0 * x0, 0.0), max(c1 + phi1 * x1, 0.0)
            var_proj[s] = float(np.clip(omega + pers * var_proj[s - 1] + d1 * x0 + d2 * x1, 1e-12, h_cap))

        steps, sig_cum = np.arange(1, self.horizon + 1, dtype=np.float64), np.sqrt(np.cumsum(var_proj))
        std_ref = max(std_tr, float(np.std(r)) if r.size > 1 else std_tr, 1e-4)
        if not (np.isfinite(sig_cum).all() and (sig_cum > 0.0).all() and (sig_cum <= 10.0 * np.sqrt(steps) * std_ref).all()):
            self.telemetry.fallback_sqrt_h_count += 1
            return _empirical_sqrt_h_fallback(r, self.horizon, self._taus)
        sorted_q = np.sort((steps * mu)[:, None] + sig_cum[:, None] * self._z_q_[None, :], axis=-1)  # [H, Q]
        assert sorted_q.shape == (self.horizon, self.n_quantiles) and np.isfinite(sorted_q).all()
        return sorted_q

    def fit_predict(self, returns_1d: np.ndarray, exo_var_2d: np.ndarray) -> np.ndarray:
        return self.fit(returns_1d, exo_var_2d).predict(returns_1d, exo_var_2d)


def build_asym_har_v2_features(endo_panel: np.ndarray, exo_scaled: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    """Build causal 12D HAR/PK/GK/VIX feature tensor ``[T_idx, N, 12]`` matching ``AsymHARScaleHead``."""
    t_len, n_tickers = int(indices.shape[0]), int(endo_panel.shape[1])
    d_endo, d_exo = int(endo_panel.shape[2]), int(exo_scaled.shape[2])
    out = np.empty((t_len, n_tickers, ASYM_HAR_V2_FEATURE_DIM), dtype=np.float64)
    w5, w22 = min(int(lookback), 5), min(int(lookback), 22)
    for i, raw_end in enumerate(indices):
        end_idx = int(raw_end)
        we = np.nan_to_num(endo_panel[end_idx - lookback : end_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        xt = np.nan_to_num(exo_scaled[end_idx - 1], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        ret = we[:, :, 0]
        sigma_t = np.maximum(np.std(ret, axis=0, ddof=0), 1e-6)
        r_mean = np.mean(ret, axis=0, keepdims=True)
        r_norm = np.clip((ret - r_mean) / sigma_t[None, :], -10.0, 10.0)
        ln_sigma = np.clip(np.log(sigma_t), -12.0, 2.0)
        if lookback >= 4:
            std_short = np.maximum(np.std(r_norm[-min(5, max(2, lookback // 4)) :], axis=0, ddof=0), 1e-6)
            std_long = np.maximum(np.std(r_norm, axis=0, ddof=0), 1e-6)
            log_vol_ratio = np.clip(np.log(std_short / std_long), -6.0, 6.0)
        else:
            log_vol_ratio = np.zeros(n_tickers, dtype=np.float64)
        r_last = r_norm[-1]
        pos_shock = np.clip(np.maximum(r_last, 0.0), 0.0, 10.0)
        neg_shock = np.clip(np.maximum(-r_last, 0.0), 0.0, 10.0)
        if d_endo >= 2:
            pk_last = np.clip(np.maximum(we[-1, :, 1], 0.0) / sigma_t, 0.0, 10.0)
            log_pk = np.clip(np.log((pk_last + 1e-4) / (1.0 + 1e-4)), -10.0, 10.0)
        else:
            log_pk = np.zeros(n_tickers, dtype=np.float64)
        if d_endo >= 3:
            gk_last = np.clip(np.maximum(we[-1, :, 2], 0.0) / sigma_t, 0.0, 10.0)
            log_gk = np.clip(np.log((gk_last + 1e-4) / (1.0 + 1e-4)), -10.0, 10.0)
        else:
            log_gk = np.zeros(n_tickers, dtype=np.float64)
        har_short = np.clip(0.5 * np.log(np.mean(r_norm[-w5:] ** 2, axis=0) + 1e-6), -10.0, 10.0)
        har_med = np.clip(0.5 * np.log(np.mean(r_norm[-w22:] ** 2, axis=0) + 1e-6), -10.0, 10.0)
        downside_exo = (
            np.clip(0.5 * (xt[:, EXO_IDX_DOWNSIDE_SEMIVAR_20D] + xt[:, EXO_IDX_NEG_RET_EWMA_VOL]), -10.0, 10.0)
            if d_exo > EXO_IDX_NEG_RET_EWMA_VOL else np.zeros(n_tickers, dtype=np.float64)
        )
        vix_level = np.clip(xt[:, EXO_IDX_VIX_LOG_LEVEL], -10.0, 10.0) if d_exo > EXO_IDX_VIX_LOG_LEVEL else np.zeros(n_tickers, dtype=np.float64)
        vix_delta = np.clip(xt[:, EXO_IDX_VIX_LOG_DELTA], -10.0, 10.0) if d_exo > EXO_IDX_VIX_LOG_DELTA else np.zeros(n_tickers, dtype=np.float64)
        vix_term = np.clip(xt[:, EXO_IDX_VIX_SMA20_RATIO], -10.0, 10.0) if d_exo > EXO_IDX_VIX_SMA20_RATIO else np.zeros(n_tickers, dtype=np.float64)
        out[i] = np.clip(np.column_stack([ln_sigma, log_vol_ratio, pos_shock, neg_shock, log_pk, log_gk, har_short, har_med, downside_exo, vix_level, vix_delta, vix_term]), -12.0, 12.0)
    return out


class AsymHARSkewTBaseline:
    """Corsi (2009) asymmetric Log-HAR-RV volatility forecaster with Skew-t innovations over 12D features."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, l2_alpha: float = 1.0, min_samples: int = 30) -> None:
        if horizon < 1 or l2_alpha < 0.0 or min_samples < 2:
            raise ValueError("Invalid AsymHARSkewTBaseline hyperparameters")
        self.horizon, self.quantiles = int(horizon), _validate_quantiles(quantiles)
        self.n_quantiles, self._taus = len(self.quantiles), np.asarray(self.quantiles, dtype=np.float64)
        self.l2_alpha, self.min_samples = float(l2_alpha), int(min_samples)
        self._n_features_: int | None = None
        self._mu_h_: np.ndarray | None = None
        self._coef_h_: np.ndarray | None = None
        self._intercept_h_: np.ndarray | None = None
        self._z_q_h_: np.ndarray | None = None

    def _fit_skewt_quantiles(self, z_tr: np.ndarray) -> np.ndarray:
        z_clean = np.clip(np.nan_to_num(z_tr, nan=0.0, posinf=15.0, neginf=-15.0), -15.0, 15.0)
        z_std = float(np.std(z_clean))
        if z_clean.size < 20 or not np.isfinite(z_std) or z_std < 1e-6:
            return np.asarray(stats.norm.ppf(self._taus), dtype=np.float64)
        z_n = (z_clean - float(np.mean(z_clean))) / z_std
        z_q = np.quantile(z_n, self._taus)
        if z_n.size > 20_000:
            idx = np.linspace(0, z_n.size - 1, 20_000, dtype=np.int64)
            z_mle = z_n[idx]
        else:
            z_mle = z_n
        with contextlib.suppress(ImportError, ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            from arch.univariate import SkewStudent  # type: ignore[import-untyped]

            dist, ones = SkewStudent(), np.ones_like(z_mle)
            sk = optimize.minimize(
                lambda p: -float(dist.loglikelihood([float(p[0]), float(p[1])], z_mle, ones, individual=False)),
                np.array([8.0, -0.05], dtype=np.float64), method="L-BFGS-B", bounds=[(2.2, 100.0), (-0.95, 0.95)], options={"maxiter": 35},
            )
            cand_zq = np.asarray(dist.ppf(list(self.quantiles), [float(sk.x[0]), float(sk.x[1])]), dtype=np.float64)
            if np.isfinite(cand_zq).all() and float(np.max(np.abs(cand_zq))) <= 50.0:
                z_q = cand_zq
        return np.sort(z_q)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, sigma_ewma_train: np.ndarray) -> Self:
        x_num = np.nan_to_num(np.asarray(x_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if x_num.ndim != 2 or x_num.shape[0] < 1:
            raise ValueError(f"Expected 2D non-empty x_train [M, D], got {x_num.shape}")
        m_rows, n_feat = int(x_num.shape[0]), int(x_num.shape[1])
        y_arr = np.asarray(y_train, dtype=np.float64)
        y_arr = y_arr[:, None] if (y_arr.ndim == 1 and self.horizon == 1) else y_arr
        sig = np.asarray(sigma_ewma_train, dtype=np.float64).reshape(-1)
        if y_arr.shape != (m_rows, self.horizon) or not np.isfinite(y_arr).all():
            raise ValueError(f"Expected finite y_train shape {(m_rows, self.horizon)}, got {y_arr.shape}")
        if sig.shape != (m_rows,) or not np.isfinite(sig).all():
            raise ValueError(f"Expected finite 1D sigma_ewma_train of length {m_rows}, got {sig.shape}")

        base_scale = np.maximum(sig, 1e-6)[:, None] * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))[None, :]
        z_raw = np.clip(y_arr / base_scale, -25.0, 25.0)
        mu_h = np.zeros(self.horizon, dtype=np.float64)
        coef_h = np.zeros((self.horizon, n_feat), dtype=np.float64)
        intercept_h = np.zeros(self.horizon, dtype=np.float64)
        z_q_h = np.empty((self.horizon, self.n_quantiles), dtype=np.float64)

        x_aug = np.column_stack([x_num, np.ones(m_rows, dtype=np.float64)])
        xtx = x_aug.T @ x_aug
        reg = np.eye(n_feat + 1, dtype=np.float64) * self.l2_alpha
        reg[-1, -1] = 0.0
        a_mat = xtx + reg

        for h in range(self.horizon):
            zh = z_raw[:, h]
            if m_rows < self.min_samples or float(np.std(zh)) < 1e-8:
                z_q_h[h] = np.sort(np.asarray(stats.norm.ppf(self._taus), dtype=np.float64))
                continue
            mu_val = float(np.clip(np.mean(zh), -0.25, 0.25))
            eh = zh - mu_val
            target_log = np.log(np.clip(np.abs(eh), 1e-3, 15.0))
            try:
                beta = np.linalg.solve(a_mat, x_aug.T @ target_log)
            except np.linalg.LinAlgError:
                beta = np.zeros(n_feat + 1, dtype=np.float64)
            if not np.isfinite(beta).all():
                beta = np.zeros(n_feat + 1, dtype=np.float64)
            log_m = np.clip(x_aug @ beta, -2.0, 2.0)
            mult = np.exp(log_m)
            z_resid = eh / np.maximum(mult, 1e-6)
            cal_c = float(np.clip(np.std(z_resid), 0.25, 4.0))
            log_c = float(np.log(cal_c))
            mu_h[h] = mu_val
            coef_h[h] = beta[:n_feat]
            intercept_h[h] = float(beta[-1]) + log_c
            log_m_cal = np.clip(x_num @ coef_h[h] + intercept_h[h], -2.0, 2.0)
            z_q_h[h] = self._fit_skewt_quantiles(eh / np.exp(log_m_cal))

        self._n_features_ = n_feat
        self._mu_h_, self._coef_h_, self._intercept_h_, self._z_q_h_ = mu_h, coef_h, intercept_h, z_q_h
        return self

    def predict(self, x_eval: np.ndarray, sigma_ewma_eval: np.ndarray) -> np.ndarray:
        if self._n_features_ is None or self._mu_h_ is None or self._coef_h_ is None or self._intercept_h_ is None or self._z_q_h_ is None:
            raise RuntimeError("AsymHARSkewTBaseline must be fitted before predict()")
        x_num = np.nan_to_num(np.asarray(x_eval, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if x_num.ndim != 2 or x_num.shape[0] < 1 or x_num.shape[1] != self._n_features_:
            raise ValueError(f"Expected 2D non-empty x_eval [M, {self._n_features_}], got {x_num.shape}")
        m_rows, sig = int(x_num.shape[0]), np.asarray(sigma_ewma_eval, dtype=np.float64).reshape(-1)
        if sig.shape != (m_rows,) or not np.isfinite(sig).all():
            raise ValueError(f"Expected finite 1D sigma_ewma_eval of length {m_rows}, got {sig.shape}")
        base_scale = np.maximum(sig, 1e-6)[:, None] * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))[None, :]
        log_m = np.clip(x_num @ self._coef_h_.T + self._intercept_h_[None, :], -2.0, 2.0)
        sig_hat = base_scale * np.exp(log_m)
        mu_hat = base_scale * self._mu_h_[None, :]
        q_hat = np.sort(np.nan_to_num(mu_hat[:, :, None] + sig_hat[:, :, None] * self._z_q_h_[None, :, :], nan=0.0, posinf=0.0, neginf=0.0), axis=-1)  # [M, H, Q]
        assert q_hat.shape == (m_rows, self.horizon, self.n_quantiles) and np.isfinite(q_hat).all()
        return q_hat


def _resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is None or int(n_jobs) == -1:
        return min(os.cpu_count() or 1, 8)
    val = int(n_jobs)
    if val == 0 or val < -1:
        raise ValueError(f"n_jobs must be None, -1, or >= 1, got {n_jobs}")
    return val


def _fit_caviar_horizon_task(
    ticker_idx: int,
    h: int,
    r_tr: np.ndarray,
    taus_arr: np.ndarray,
) -> tuple[int, int, tuple[tuple[float, float, float, float, float], ...] | None]:
    rp, rn, yt = CAViaRASBaseline._direct_h_targets(r_tr, h)
    std_h = float(np.std(yt)) if yt.size >= 30 else 0.0
    if yt.size < 30 or np.allclose(yt, yt[0]) or not np.isfinite(std_h) or std_h < 1e-8:
        return ticker_idx, h - 1, None
    wq = np.quantile(yt[: min(50, max(10, yt.size // 4))], taus_arr)
    qp = tuple(
        (*CAViaRASBaseline.fit_single_params(float(tau), rp, rn, yt, float(wq[qi]), std_h), float(wq[qi]))
        for qi, tau in enumerate(taus_arr)
    )
    return ticker_idx, h - 1, qp


def _fit_predict_caviar_horizon_task(
    h: int,
    clean_rets: np.ndarray,
    r_pos_all: np.ndarray,
    r_neg_all: np.ndarray,
    taus_arr: np.ndarray,
    fallback_h: np.ndarray,
) -> tuple[int, np.ndarray]:
    rp_h, rn_h, y_h = CAViaRASBaseline._direct_h_targets(clean_rets, h)
    std_h = float(np.std(y_h)) if y_h.size > 1 else 0.0
    if y_h.size < 30 or np.allclose(y_h, y_h[0]) or not np.isfinite(std_h) or std_h < 1e-8:
        return h - 1, fallback_h.copy()
    warmup_q = np.quantile(y_h[: min(50, max(10, y_h.size // 4))], taus_arr)
    out_h = np.empty(taus_arr.size, dtype=np.float64)
    start_j = int(r_pos_all.size) - h
    for qi, tau in enumerate(taus_arr):
        q_init = float(warmup_q[qi])
        b0, b1, b2, b3 = CAViaRASBaseline.fit_single_params(float(tau), rp_h, rn_h, y_h, q_init, std_h)
        q_hist = CAViaRASBaseline._caviar_as_recursion(b0, b1, b2, b3, q_init, rp_h, rn_h)
        q_cur = float(q_hist[-1])
        for j in range(start_j, int(r_pos_all.size)):
            q_cur = b0 + b1 * q_cur + b2 * float(r_pos_all[j]) + b3 * float(r_neg_all[j])
        out_h[qi] = float(q_cur) if np.isfinite(q_cur) else q_init
    return h - 1, out_h


def _predict_caviar_ticker_task(
    ticker_idx: int,
    clean_rets: np.ndarray,
    horizon_params: tuple[tuple[tuple[float, float, float, float, float], ...] | None, ...] | None,
    fallback: np.ndarray,
    horizon: int,
    n_quantiles: int,
) -> tuple[int, np.ndarray]:
    if horizon_params is None or clean_rets.size == 0:
        return ticker_idx, fallback.copy()
    rp, rn = np.maximum(clean_rets, 0.0), np.maximum(-clean_rets, 0.0)
    q_mat = np.empty((horizon, n_quantiles), dtype=np.float64)
    for h_idx in range(horizon):
        qp = horizon_params[h_idx]
        if qp is None:
            q_mat[h_idx] = fallback[h_idx]
            continue
        qh = np.array(
            [
                float(seq[-1]) if (seq := CAViaRASBaseline._caviar_as_recursion(b0, b1, b2, b3, qi, rp, rn)).size > 0 and np.isfinite(seq[-1]) else qi
                for b0, b1, b2, b3, qi in qp
            ],
            dtype=np.float64,
        )
        q_mat[h_idx] = np.sort(qh) if np.isfinite(qh).all() else fallback[h_idx]
    out_q = np.sort(np.nan_to_num(q_mat, nan=0.0, posinf=0.0, neginf=0.0), axis=-1)
    return ticker_idx, out_q if np.isfinite(out_q).all() else fallback.copy()


class CAViaRASBaseline:
    """Engle & Manganelli (2004) Asymmetric Slope CAViaR baseline with direct-h quantile estimation."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, *, n_jobs: int | None = None) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon, self.quantiles = int(horizon), _validate_quantiles(quantiles)
        self.n_quantiles, self._taus = len(self.quantiles), np.asarray(self.quantiles, dtype=np.float64)
        self.n_jobs = _resolve_n_jobs(n_jobs)
        self._fitted_states_: list[tuple[tuple[tuple[tuple[float, float, float, float, float], ...] | None, ...] | None, np.ndarray]] | None = None
        self._fitted_is_1d_: bool = False

    def fit(self, returns: np.ndarray, is_tradable: np.ndarray | None = None) -> Self:
        """Fit direct-h CAViaR-AS parameters for a 1D series ``[T]`` or 2D panel ``[T, N]``."""
        arr = np.asarray(returns, dtype=np.float64)
        if arr.ndim == 1:
            self._fitted_is_1d_ = True
            panel = arr[:, None]
            trad = None if is_tradable is None else np.asarray(is_tradable, dtype=bool).reshape(-1, 1)
        elif arr.ndim == 2:
            self._fitted_is_1d_ = False
            panel = arr
            trad = None if is_tradable is None else np.asarray(is_tradable, dtype=bool)
        else:
            raise ValueError(f"Expected 1D [T] or 2D [T, N] returns, got shape {arr.shape}")
        if trad is not None and trad.shape != panel.shape:
            raise ValueError(f"is_tradable shape {trad.shape} != returns shape {panel.shape}")

        n_tickers = int(panel.shape[1])
        fallbacks: list[np.ndarray] = []
        h_params_by_ticker: list[list[tuple[tuple[float, float, float, float, float], ...] | None] | None] = [None] * n_tickers
        tasks: list[tuple[int, int, np.ndarray]] = []
        for k in range(n_tickers):
            raw_k = panel[:, k][trad[:, k]] if trad is not None else panel[:, k]
            r_tr = _clean_returns_1d(raw_k)
            fallbacks.append(_empirical_sqrt_h_fallback(r_tr, self.horizon, self._taus))
            std_r = float(np.std(r_tr)) if r_tr.size >= 30 else 0.0
            if r_tr.size < 30 or np.allclose(r_tr, r_tr[0]) or not np.isfinite(std_r) or std_r < 1e-8:
                continue
            h_params_by_ticker[k] = [None] * self.horizon
            for h in range(1, self.horizon + 1):
                tasks.append((k, h, r_tr))

        if tasks:
            if self.n_jobs == 1 or len(tasks) <= 1:
                results = [_fit_caviar_horizon_task(k, h, r_tr, self._taus) for k, h, r_tr in tasks]
            else:
                results = list(
                    Parallel(n_jobs=self.n_jobs)(
                        delayed(_fit_caviar_horizon_task)(k, h, r_tr, self._taus) for k, h, r_tr in tasks
                    )
                )
            for k, h_idx, qp in results:
                bucket = h_params_by_ticker[k]
                assert bucket is not None
                bucket[h_idx] = qp

        self._fitted_states_ = [
            (tuple(hp) if hp is not None else None, fallbacks[k])
            for k, hp in enumerate(h_params_by_ticker)
        ]
        return self

    def predict(self, returns: np.ndarray, is_tradable: np.ndarray | None = None) -> np.ndarray:
        """Predict sorted ``[H, Q]`` (1D input) or ``[N, H, Q]`` (2D panel input) causal quantiles."""
        if self._fitted_states_ is None:
            raise RuntimeError("CAViaRASBaseline must be fitted before calling predict()")
        arr = np.asarray(returns, dtype=np.float64)
        is_1d = arr.ndim == 1
        if is_1d:
            panel = arr[:, None]
            trad = None if is_tradable is None else np.asarray(is_tradable, dtype=bool).reshape(-1, 1)
        elif arr.ndim == 2:
            panel = arr
            trad = None if is_tradable is None else np.asarray(is_tradable, dtype=bool)
        else:
            raise ValueError(f"Expected 1D [T] or 2D [T, N] returns, got shape {arr.shape}")
        n_tickers = int(panel.shape[1])
        if n_tickers != len(self._fitted_states_):
            raise ValueError(f"Expected {len(self._fitted_states_)} tickers at predict time, got {n_tickers}")
        if trad is not None and trad.shape != panel.shape:
            raise ValueError(f"is_tradable shape {trad.shape} != returns shape {panel.shape}")

        cleaned = [
            _clean_returns_1d(panel[:, k][trad[:, k]] if trad is not None else panel[:, k])
            for k in range(n_tickers)
        ]
        if self.n_jobs == 1 or n_tickers <= 1:
            res = [
                _predict_caviar_ticker_task(k, cleaned[k], self._fitted_states_[k][0], self._fitted_states_[k][1], self.horizon, self.n_quantiles)
                for k in range(n_tickers)
            ]
        else:
            res = list(
                Parallel(n_jobs=self.n_jobs)(
                    delayed(_predict_caviar_ticker_task)(k, cleaned[k], self._fitted_states_[k][0], self._fitted_states_[k][1], self.horizon, self.n_quantiles)
                    for k in range(n_tickers)
                )
            )
        preds = np.empty((n_tickers, self.horizon, self.n_quantiles), dtype=np.float64)
        for k, q_k in res:
            preds[k] = q_k
        assert np.isfinite(preds).all()
        return preds[0] if is_1d else preds

    @staticmethod
    def _caviar_as_recursion(b0: float, b1: float, b2: float, b3: float, q_init: float, r_pos: np.ndarray, r_neg: np.ndarray) -> np.ndarray:
        n = int(r_pos.size)
        q_prev = float(q_init)
        b0_f, b1_f, b2_f, b3_f = float(b0), float(b1), float(b2), float(b3)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        forcing = b0_f + b2_f * r_pos + b3_f * r_neg
        out = [0.0] * n
        for idx, ft in enumerate(forcing.tolist()):
            q_prev = b1_f * q_prev + ft
            out[idx] = q_prev
        return np.asarray(out, dtype=np.float64)

    @staticmethod
    def fit_single_params(tau: float, r_pos: np.ndarray, r_neg: np.ndarray, y_target: np.ndarray, q_init: float, std_r: float) -> tuple[float, float, float, float]:
        b0_bound, delta = max(10.0 * std_r, 0.2), max(1e-4 * std_r, 1e-6)
        bounds, inv_delta = [(-b0_bound, b0_bound), (0.0, 0.995), (-5.0, 5.0), (-5.0, 5.0)], 1.0 / delta

        def _pinball(th: np.ndarray) -> float:
            u = y_target - CAViaRASBaseline._caviar_as_recursion(float(th[0]), float(th[1]), float(th[2]), float(th[3]), q_init, r_pos, r_neg)
            return float(np.mean(np.where(u >= 0.0, tau * u, (tau - 1.0) * u)))

        def _smooth(th: np.ndarray) -> float:
            u = y_target - CAViaRASBaseline._caviar_as_recursion(float(th[0]), float(th[1]), float(th[2]), float(th[3]), q_init, r_pos, r_neg)
            au = np.abs(u)
            return float(np.mean(np.abs(tau - (u < 0.0)) * np.where(au <= delta, 0.5 * (u * u) * inv_delta, au - 0.5 * delta)))

        sgn = -1.0 if tau < 0.5 else 1.0
        cands = [np.array([0.15 * q_init, 0.85, 0.0, 0.0]), np.array([0.15 * q_init, 0.85, 0.05 * sgn, 0.15 * sgn]), np.array([q_init, 0.0, 0.0, 0.0])]
        best_th, best_val = cands[0], _pinball(cands[0])
        for init_th in cands:
            cand_th = np.asarray(optimize.minimize(_smooth, init_th, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60}).x, dtype=np.float64)
            if np.isfinite(cv := _pinball(cand_th)) and cv < best_val:
                best_val, best_th = cv, cand_th
        nm_th = np.asarray(optimize.minimize(_pinball, best_th, method="Nelder-Mead", bounds=bounds, options={"maxiter": 120}).x, dtype=np.float64)
        if np.isfinite(nv := _pinball(nm_th)) and nv < best_val:
            best_th = nm_th
        return float(best_th[0]), float(best_th[1]), float(best_th[2]), float(best_th[3])

    @staticmethod
    def _direct_h_targets(clean_rets: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build aligned ``(r_pos, r_neg, y_cum_h)`` for direct-h CAViaR regression."""
        n = int(clean_rets.size)
        if n <= h:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        csum = np.empty(n + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(clean_rets, out=csum[1:])
        y_h = csum[h + 1 :] - csum[1 : n - h + 1]
        r_lag = clean_rets[: n - h]
        return np.maximum(r_lag, 0.0), np.maximum(-r_lag, 0.0), y_h

    def _fit_single_quantile_direct_h(
        self, r_pos_all: np.ndarray, r_neg_all: np.ndarray, h: int, tau: float,
        r_pos: np.ndarray, r_neg: np.ndarray, y_target: np.ndarray, q_init: float, std_h: float,
    ) -> float:
        b0, b1, b2, b3 = self.fit_single_params(tau, r_pos, r_neg, y_target, q_init, std_h)
        q_hist = self._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
        q_cur = float(q_hist[-1])
        # Propagate causally across the latest h observations up to forecast origin T-1.
        start_j = int(r_pos_all.size) - h
        for j in range(start_j, int(r_pos_all.size)):
            q_cur = b0 + b1 * q_cur + b2 * float(r_pos_all[j]) + b3 * float(r_neg_all[j])
        return float(q_cur) if np.isfinite(q_cur) else q_init

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        clean_rets = _clean_returns_1d(returns_1d)
        std_r = float(np.std(clean_rets)) if clean_rets.size > 1 else 0.0
        fallback = _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
        if clean_rets.size < 30 or np.allclose(clean_rets, clean_rets[0]) or not np.isfinite(std_r) or std_r < 1e-8:
            return fallback
        r_pos_all, r_neg_all = np.maximum(clean_rets, 0.0), np.maximum(-clean_rets, 0.0)
        q_mat = np.empty((self.horizon, self.n_quantiles), dtype=np.float64)
        if self.n_jobs == 1 or self.horizon <= 1:
            results = [
                _fit_predict_caviar_horizon_task(h, clean_rets, r_pos_all, r_neg_all, self._taus, fallback[h - 1])
                for h in range(1, self.horizon + 1)
            ]
        else:
            results = list(
                Parallel(n_jobs=self.n_jobs)(
                    delayed(_fit_predict_caviar_horizon_task)(h, clean_rets, r_pos_all, r_neg_all, self._taus, fallback[h - 1])
                    for h in range(1, self.horizon + 1)
                )
            )
        for h_idx, out_h in results:
            q_mat[h_idx] = out_h
        sorted_q = np.sort(np.nan_to_num(q_mat, nan=0.0, posinf=0.0, neginf=0.0), axis=-1)  # [H, Q]
        assert sorted_q.shape == (self.horizon, self.n_quantiles) and np.isfinite(sorted_q).all()
        return sorted_q


__all__ = [
    "ASYM_HAR_V2_FEATURE_DIM", "AsymHARSkewTBaseline", "CAViaRASBaseline", "GJRGARCHSkewTBaseline",
    "GJRGARCHTelemetry", "GJRGARCHXSkewTBaseline", "QRRidgeBaseline", "_check_gjr_skewt_params",
    "_clean_returns_1d", "_empirical_sqrt_h_fallback", "build_asym_har_v2_features",
]
