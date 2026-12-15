"""Stage 1 econometric and linear quantile baselines on the unified H=10, Q=15 protocol.

Grounded in [Gasthaus_2019 | pp. 5, 8], [Chernozhukov_2010_Noncrossing_correct.pdf | pp. 4-6 | Eqs. (2.1)-(2.2)],
[Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)],
and [Engle_Manganelli_2004_CAViaR_correct.pdf | pp. 5-8 | Eq. (5)].
"""
from __future__ import annotations

import contextlib
import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy import optimize, stats  # type: ignore[import-untyped]

from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles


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
            total_loss = float(np.sum(asym * huber) * inv_elems) + 0.5 * self.l2_alpha * float(np.sum(w * w))
            grad_preds = -(asym * np.clip(u * inv_delta, -1.0, 1.0)) * inv_elems
            return total_loss, np.concatenate([(x_flat.T @ grad_preds + self.l2_alpha * w).ravel(), np.sum(grad_preds, axis=0)])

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
            persistence = alpha + 0.5 * gamma + beta
            if not (0.0 <= persistence < 0.999):
                self.telemetry.stationarity_clips += 1
            if (
                not np.isfinite((omega, alpha, gamma, beta, eta, lam)).all()
                or omega < -1e-8 or alpha < -1e-6 or beta < -1e-6
                or (alpha + min(gamma, 0.0)) < -1e-5 or not (0.0 <= persistence < 0.999)
                or eta <= 2.1 or abs(lam) >= 0.99
            ):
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
            mu_cum, sigma_cum = np.cumsum(mean_proj), np.sqrt(np.cumsum(np.maximum(raw_var_proj, 1e-12)))
            sigma_cap = 10.0 * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64)) * max(std_r, 1e-4)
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


def _filter_garch_x_var(r: np.ndarray, x: np.ndarray, mu: float, om: float, al: float, ga: float, be: float, d1: float, d2: float, h0: float) -> np.ndarray:
    n, h_cur = int(r.shape[0]), max(float(h0), 1e-12)
    h = np.empty(n, dtype=np.float64)
    h[0] = h_cur
    for t in range(1, n):
        rp = float(r[t - 1])
        ep = rp - mu
        h_cur = max(om + (al + ga * (1.0 if rp < 0.0 else 0.0)) * (ep * ep) + be * h_cur + d1 * float(x[t - 1, 0]) + d2 * float(x[t - 1, 1]), 1e-12)
        h[t] = h_cur
    return h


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
            hs = _filter_garch_x_var(r_s, x_s, float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4]), float(th[5]), float(th[6]), 1.0)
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
            h_tr = _filter_garch_x_var(r, x, mu, omega, al, ga, be, d1, d2, v0)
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
        h_hist = _filter_garch_x_var(r, x, mu, omega, al, ga, be, d1, d2, v0)
        rl, hl, x0, x1 = float(r[-1]), float(h_hist[-1]), float(x[-1, 0]), float(x[-1, 1])
        pers, var_proj = min(al + 0.5 * ga + be, 0.995), np.empty(self.horizon, dtype=np.float64)
        var_proj[0] = max(omega + (al + ga * (1.0 if rl < 0.0 else 0.0)) * ((rl - mu) ** 2) + be * hl + d1 * x0 + d2 * x1, 1e-12)
        for s in range(1, self.horizon):
            x0, x1 = max(c0 + phi0 * x0, 0.0), max(c1 + phi1 * x1, 0.0)
            var_proj[s] = max(omega + pers * var_proj[s - 1] + d1 * x0 + d2 * x1, 1e-12)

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


class CAViaRASBaseline:
    """Engle & Manganelli (2004) Asymmetric Slope CAViaR baseline [Eq. 5]."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon, self.quantiles = int(horizon), _validate_quantiles(quantiles)
        self.n_quantiles, self._taus = len(self.quantiles), np.asarray(self.quantiles, dtype=np.float64)

    @staticmethod
    def _caviar_as_recursion(b0: float, b1: float, b2: float, b3: float, q_init: float, r_pos: np.ndarray, r_neg: np.ndarray) -> np.ndarray:
        q_seq, q_prev = np.empty(r_pos.size, dtype=np.float64), q_init
        for idx in range(r_pos.size):
            q_prev = b0 + b1 * q_prev + b2 * r_pos[idx] + b3 * r_neg[idx]
            q_seq[idx] = q_prev
        return q_seq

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

    def _fit_single_quantile(self, clean_rets: np.ndarray, tau: float, r_pos: np.ndarray, r_neg: np.ndarray, y_target: np.ndarray, q_init: float, std_r: float) -> float:
        b0, b1, b2, b3 = self.fit_single_params(tau, r_pos, r_neg, y_target, q_init, std_r)
        q_hist = self._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
        lr = float(clean_rets[-1])
        q_next = b0 + b1 * float(q_hist[-1]) + b2 * max(lr, 0.0) + b3 * max(-lr, 0.0)
        return float(q_next) if np.isfinite(q_next) else q_init

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        clean_rets = _clean_returns_1d(returns_1d)
        std_r = float(np.std(clean_rets)) if clean_rets.size > 1 else 0.0
        if clean_rets.size < 30 or np.allclose(clean_rets, clean_rets[0]) or not np.isfinite(std_r) or std_r < 1e-8:
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
        r_pos, r_neg, y_target = np.maximum(clean_rets[:-1], 0.0), np.maximum(-clean_rets[:-1], 0.0), clean_rets[1:]
        warmup_q = np.quantile(clean_rets[: min(50, max(10, clean_rets.size // 4))], self._taus)
        q1 = np.array([self._fit_single_quantile(clean_rets, tau, r_pos, r_neg, y_target, float(warmup_q[i]), std_r) for i, tau in enumerate(self.quantiles)], dtype=np.float64)
        sorted_q = np.sort(np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))[:, None] * q1[None, :], axis=-1)  # [H, Q]
        assert sorted_q.shape == (self.horizon, self.n_quantiles) and np.isfinite(sorted_q).all()
        return sorted_q


__all__ = ["CAViaRASBaseline", "GJRGARCHSkewTBaseline", "GJRGARCHTelemetry", "GJRGARCHXSkewTBaseline", "QRRidgeBaseline", "_clean_returns_1d", "_empirical_sqrt_h_fallback"]
