"""Stage 1 econometric and linear quantile baselines on the unified H=10, Q=15 protocol.

Grounded in [Gasthaus_2019 | pp. 5, 8], [Chernozhukov_2010 | p. 5 | Eqs. (2.1)-(2.2)],
and [Engle_Manganelli_2004_CAViaR_correct.pdf | pp. 9, 33 | Eq. (5)].
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

import numpy as np
from scipy import optimize, stats  # type: ignore[import-untyped]

from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles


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
        elif n_obs >= 20:
            z_q = np.quantile((clean_rets - mu) / sigma, taus)
        else:
            z_q = stats.norm.ppf(taus)
    if not np.isfinite(mu):
        mu = 0.0
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    return np.sort(steps[:, None] * mu + np.sqrt(steps)[:, None] * sigma * z_q[None, :], axis=-1)


class QRRidgeBaseline:
    """Flattened-window linear quantile regression with L2 penalty via L-BFGS-B."""

    def __init__(
        self,
        horizon: int = 10,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        l2_alpha: float = 1e-2,
        delta: float = 1e-3,
        max_iter: int = 100,
    ) -> None:
        if horizon < 1 or max_iter < 1:
            raise ValueError("horizon and max_iter must be >= 1")
        if l2_alpha < 0.0 or delta <= 0.0:
            raise ValueError("Expected l2_alpha >= 0 and delta > 0")
        self.horizon = int(horizon)
        self.quantiles = _validate_quantiles(quantiles)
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
        """Fit linear quantile weights with Quantile Huber Loss + L2 regularization."""
        x_flat = self._flatten_x(X)
        y_arr = np.asarray(Y, dtype=np.float64)
        if y_arr.ndim == 1 and self.horizon == 1:
            y_arr = y_arr[:, None]
        if y_arr.shape != (x_flat.shape[0], self.horizon):
            raise ValueError(f"Expected Y shape {(x_flat.shape[0], self.horizon)}, got {y_arr.shape}")
        if not (np.isfinite(x_flat).all() and np.isfinite(y_arr).all()):
            raise ValueError("X and Y must be finite")

        n_samples, n_features = x_flat.shape
        n_outputs = self.horizon * self.n_quantiles
        taus_row = np.tile(self._taus, self.horizon)[None, :]
        y_rep = np.repeat(y_arr, self.n_quantiles, axis=1)
        inv_elems, inv_delta = 1.0 / float(n_samples * n_outputs), 1.0 / self.delta

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[: n_features * n_outputs].reshape(n_features, n_outputs)
            b = params[n_features * n_outputs :]
            u = y_rep - (x_flat @ w + b[None, :])
            abs_u = np.abs(u)
            huber = np.where(abs_u <= self.delta, 0.5 * (u * u) * inv_delta, abs_u - 0.5 * self.delta)
            asym = np.abs(taus_row - (u < 0.0))
            total_loss = float(np.sum(asym * huber) * inv_elems) + 0.5 * self.l2_alpha * float(np.sum(w * w))
            grad_preds = -(asym * np.clip(u * inv_delta, -1.0, 1.0)) * inv_elems
            grad_w = x_flat.T @ grad_preds + self.l2_alpha * w
            return total_loss, np.concatenate([grad_w.ravel(), np.sum(grad_preds, axis=0)])

        init_params = np.zeros((n_features + 1) * n_outputs, dtype=np.float64)
        init_params[n_features * n_outputs :] = np.quantile(y_arr, self._taus, axis=0).T.ravel()
        res = optimize.minimize(_loss_and_grad, init_params, method="L-BFGS-B", jac=True, options={"maxiter": self.max_iter})
        opt_params = np.asarray(res.x, dtype=np.float64)
        self.coef_ = opt_params[: n_features * n_outputs].reshape(n_features, n_outputs)
        self.intercept_ = opt_params[n_features * n_outputs :]
        self.n_features_in_ = n_features
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sorted quantiles of shape ``[N, H, Q]``."""
        if self.coef_ is None or self.intercept_ is None or self.n_features_in_ is None:
            raise RuntimeError("QRRidgeBaseline must be fitted before calling predict()")
        x_flat = self._flatten_x(X)
        if x_flat.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} flattened features, got {x_flat.shape[1]}")
        if not np.isfinite(x_flat).all():
            raise ValueError("X must be finite")
        raw = (x_flat @ self.coef_ + self.intercept_[None, :]).reshape(x_flat.shape[0], self.horizon, self.n_quantiles)
        sorted_q = np.sort(raw, axis=-1)
        assert sorted_q.shape == (x_flat.shape[0], self.horizon, self.n_quantiles) and np.isfinite(sorted_q).all()
        return sorted_q


class GJRGARCHSkewTBaseline:
    """GJR-GARCH(1,1) with Hansen Skew-t innovations and multi-horizon quantile projection."""

    def __init__(
        self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES, min_history: int = 120
    ) -> None:
        if horizon < 1 or min_history < 1:
            raise ValueError("horizon and min_history must be >= 1")
        self.horizon, self.min_history = int(horizon), int(min_history)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self._taus = np.asarray(self.quantiles, dtype=np.float64)

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        """Fit GJR-GARCH(1,1) Skew-t on 1D return history and return ``[H, Q]`` quantiles."""
        clean_rets = _clean_returns_1d(returns_1d)
        if clean_rets.size < self.min_history or np.allclose(clean_rets, clean_rets[0]):
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
        std_r = float(np.std(clean_rets))
        if not np.isfinite(std_r) or std_r < 1e-8:
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        logger = logging.getLogger(__name__)
        try:
            from arch import arch_model  # type: ignore[import-untyped]

            am = arch_model(clean_rets * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)

            omega = float(res.params["omega"]) / 10000.0
            alpha, gamma, beta = float(res.params["alpha[1]"]), float(res.params["gamma[1]"]), float(res.params["beta[1]"])
            eta, lam = float(res.params["eta"]), float(res.params["lambda"])
            persistence = alpha + 0.5 * gamma + beta

            if (
                not np.isfinite((omega, alpha, gamma, beta, eta, lam)).all()
                or omega < -1e-8
                or alpha < -1e-6
                or beta < -1e-6
                or (alpha + min(gamma, 0.0)) < -1e-5
                or not (0.0 <= persistence < 0.999)
                or eta <= 2.1
                or abs(lam) >= 0.99
            ):
                logger.warning("GJRGARCHSkewTBaseline parameter guard tripped; using empirical fallback.")
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            fc = res.forecast(horizon=self.horizon, reindex=False)
            mean_proj = np.asarray(fc.mean.values[-1], dtype=np.float64) / 100.0
            raw_var_proj = np.asarray(fc.variance.values[-1], dtype=np.float64) / 10000.0
            if not np.isfinite(mean_proj).all() or not np.isfinite(raw_var_proj).all():
                logger.warning("GJRGARCHSkewTBaseline forecast guard tripped; using empirical fallback.")
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            var_proj = np.maximum(raw_var_proj, 1e-12)
            z_q = np.asarray(am.distribution.ppf(list(self.quantiles), [eta, lam]), dtype=np.float64)
            mu_cum, sigma_cum = np.cumsum(mean_proj), np.sqrt(np.cumsum(var_proj))
            sigma_cap = 10.0 * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64)) * max(std_r, 1e-4)
            if (
                not np.isfinite(z_q).all()
                or not np.isfinite(sigma_cum).all()
                or not (sigma_cum > 0.0).all()
                or not (sigma_cum <= sigma_cap).all()
            ):
                logger.warning("GJRGARCHSkewTBaseline projection guard tripped; using empirical fallback.")
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            q_hat = mu_cum[:, None] + sigma_cum[:, None] * z_q[None, :]
            if not np.isfinite(q_hat).all():
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
            sorted_q = np.sort(q_hat, axis=-1)
            assert sorted_q.shape == (self.horizon, self.n_quantiles)
            return sorted_q
        except Exception as exc:
            if isinstance(exc, MemoryError):
                raise
            logger.warning("GJRGARCHSkewTBaseline exception (%s: %s); using fallback.", type(exc).__name__, exc)
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)


class CAViaRASBaseline:
    """Engle & Manganelli (2004) Asymmetric Slope CAViaR baseline [Eq. 5]."""

    def __init__(self, horizon: int = 10, quantiles: Sequence[float] = STAGE1_QUANTILES) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = int(horizon)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self._taus = np.asarray(self.quantiles, dtype=np.float64)

    @staticmethod
    def _caviar_as_recursion(
        b0: float, b1: float, b2: float, b3: float, q_init: float, r_pos: np.ndarray, r_neg: np.ndarray
    ) -> np.ndarray:
        n_steps = r_pos.size
        q_seq = np.empty(n_steps, dtype=np.float64)
        q_prev = q_init
        for idx in range(n_steps):
            q_prev = b0 + b1 * q_prev + b2 * r_pos[idx] + b3 * r_neg[idx]
            q_seq[idx] = q_prev
        return q_seq

    def _fit_single_quantile(
        self,
        clean_rets: np.ndarray,
        tau: float,
        r_pos: np.ndarray,
        r_neg: np.ndarray,
        y_target: np.ndarray,
        q_init: float,
        std_r: float,
    ) -> float:
        b0_bound = max(10.0 * std_r, 0.2)
        bounds = [(-b0_bound, b0_bound), (0.0, 0.995), (-5.0, 5.0), (-5.0, 5.0)]
        delta = max(1e-4 * std_r, 1e-6)
        inv_delta = 1.0 / delta

        def _pinball_obj(theta: np.ndarray) -> float:
            q_seq = self._caviar_as_recursion(float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), q_init, r_pos, r_neg)
            u = y_target - q_seq
            return float(np.mean(np.where(u >= 0.0, tau * u, (tau - 1.0) * u)))

        def _smooth_obj(theta: np.ndarray) -> float:
            q_seq = self._caviar_as_recursion(float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), q_init, r_pos, r_neg)
            u = y_target - q_seq
            abs_u = np.abs(u)
            huber = np.where(abs_u <= delta, 0.5 * (u * u) * inv_delta, abs_u - 0.5 * delta)
            return float(np.mean(np.abs(tau - (u < 0.0)) * huber))

        sgn = -1.0 if tau < 0.5 else 1.0
        candidates = [
            np.array([0.15 * q_init, 0.85, 0.0, 0.0], dtype=np.float64),
            np.array([0.15 * q_init, 0.85, 0.05 * sgn, 0.15 * sgn], dtype=np.float64),
            np.array([q_init, 0.0, 0.0, 0.0], dtype=np.float64),
        ]
        best_theta, best_val = candidates[0], _pinball_obj(candidates[0])
        for init_theta in candidates:
            res_lbfgs = optimize.minimize(_smooth_objective := _smooth_obj, init_theta, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
            del _smooth_objective
            cand_theta = np.asarray(res_lbfgs.x, dtype=np.float64)
            cand_val = _pinball_obj(cand_theta)
            if np.isfinite(cand_val) and cand_val < best_val:
                best_val, best_theta = cand_val, cand_theta

        res_nm = optimize.minimize(_pinball_obj, best_theta, method="Nelder-Mead", bounds=bounds, options={"maxiter": 120})
        nm_theta = np.asarray(res_nm.x, dtype=np.float64)
        nm_val = _pinball_obj(nm_theta)
        if np.isfinite(nm_val) and nm_val < best_val:
            best_theta = nm_theta

        b0, b1, b2, b3 = float(best_theta[0]), float(best_theta[1]), float(best_theta[2]), float(best_theta[3])
        q_hist = self._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
        last_r = float(clean_rets[-1])
        q_next = b0 + b1 * float(q_hist[-1]) + b2 * max(last_r, 0.0) + b3 * max(-last_r, 0.0)
        return float(q_next) if np.isfinite(q_next) else q_init

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        """Fit CAViaR-AS per quantile and project ``h=1..H`` with ``sqrt(h)`` scaling + eval sorting."""
        clean_rets = _clean_returns_1d(returns_1d)
        if clean_rets.size < 30 or np.allclose(clean_rets, clean_rets[0]):
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)
        std_r = float(np.std(clean_rets))
        if not np.isfinite(std_r) or std_r < 1e-8:
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        r_pos, r_neg, y_target = np.maximum(clean_rets[:-1], 0.0), np.maximum(-clean_rets[:-1], 0.0), clean_rets[1:]
        warmup_q = np.quantile(clean_rets[: min(50, max(10, clean_rets.size // 4))], self._taus)
        q1 = np.array([
            self._fit_single_quantile(clean_rets, tau, r_pos, r_neg, y_target, float(warmup_q[i]), std_r)
            for i, tau in enumerate(self.quantiles)
        ], dtype=np.float64)
        sqrt_h = np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))
        sorted_q = np.sort(sqrt_h[:, None] * q1[None, :], axis=-1)
        assert sorted_q.shape == (self.horizon, self.n_quantiles) and np.isfinite(sorted_q).all()
        return sorted_q


__all__ = [
    "CAViaRASBaseline",
    "GJRGARCHSkewTBaseline",
    "QRRidgeBaseline",
    "_clean_returns_1d",
    "_empirical_sqrt_h_fallback",
]
