"""Stage 1 econometric and linear quantile baselines on the unified H=10, Q=15 protocol.

Grounded in:
- [Articles/text/Драфт_отчета_v6.md | Section 2, 3.1-3.2, 5.1] (Q=15 grid, H=10 direct horizon)
- [models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | p. 5 & 8] (Quantile Huber Loss)
- [models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | p. 5 | Eq. (2.1)-(2.2)] (Eval sorting)
- [models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf | p. 9, 33 | Eq. 5] (CAViaR-AS)
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

import numpy as np
from scipy import optimize, stats

from src.models.quantile_losses import STAGE1_QUANTILES, _validate_quantiles


def _clean_returns_1d(returns_1d: np.ndarray) -> np.ndarray:
    arr = np.asarray(returns_1d, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def _empirical_sqrt_h_fallback(
    clean_rets: np.ndarray,
    horizon: int,
    taus: np.ndarray,
) -> np.ndarray:
    """Safe empirical/normal fallback producing sorted [H, Q] cumulative log-return quantiles."""
    n_obs = clean_rets.size
    if n_obs == 0:
        mu = 0.0
        sigma = 0.01
        z_q = stats.norm.ppf(taus)
    elif n_obs == 1:
        mu = float(clean_rets[0])
        sigma = 0.01
        z_q = stats.norm.ppf(taus)
    else:
        mu = float(np.mean(clean_rets))
        sigma = float(np.std(clean_rets))
        if not np.isfinite(sigma) or sigma < 1e-8:
            sigma = 0.01
            z_q = stats.norm.ppf(taus)
        elif n_obs >= 20:
            z_q = np.quantile((clean_rets - mu) / sigma, taus)
        else:
            z_q = stats.norm.ppf(taus)

    if not np.isfinite(mu):
        mu = 0.0

    steps = np.arange(1, horizon + 1, dtype=np.float64)
    q_hat = steps[:, None] * mu + np.sqrt(steps)[:, None] * sigma * z_q[None, :]
    return np.sort(q_hat, axis=-1)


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
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if l2_alpha < 0.0:
            raise ValueError(f"l2_alpha must be >= 0, got {l2_alpha}")
        if delta <= 0.0:
            raise ValueError(f"delta must be > 0, got {delta}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")

        self.horizon = int(horizon)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.l2_alpha = float(l2_alpha)
        self.delta = float(delta)
        self.max_iter = int(max_iter)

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
            raise ValueError(
                f"Expected Y shape {(x_flat.shape[0], self.horizon)}, got {y_arr.shape}"
            )
        if not (np.isfinite(x_flat).all() and np.isfinite(y_arr).all()):
            raise ValueError("X and Y must be finite")

        n_samples, n_features = x_flat.shape
        n_outputs = self.horizon * self.n_quantiles
        taus_row = np.tile(self._taus, self.horizon)[None, :]  # [1, H * Q]
        y_rep = np.repeat(y_arr, self.n_quantiles, axis=1)  # [N, H * Q]
        inv_elems = 1.0 / float(n_samples * n_outputs)
        inv_delta = 1.0 / self.delta

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[: n_features * n_outputs].reshape(n_features, n_outputs)
            b = params[n_features * n_outputs :]
            preds = x_flat @ w + b[None, :]  # [N, H * Q]
            u = y_rep - preds
            abs_u = np.abs(u)
            huber = np.where(
                abs_u <= self.delta,
                0.5 * (u * u) * inv_delta,
                abs_u - 0.5 * self.delta,
            )
            asym = np.abs(taus_row - (u < 0.0))
            data_loss = float(np.sum(asym * huber) * inv_elems)
            reg_loss = 0.5 * self.l2_alpha * float(np.sum(w * w))
            total_loss = data_loss + reg_loss

            # dL/d_pred = -dL/du; at u=0, clip(u/delta, -1, 1)=0 so C^1-smooth everywhere
            dhuber_du = np.clip(u * inv_delta, -1.0, 1.0)
            grad_preds = -(asym * dhuber_du) * inv_elems  # [N, H * Q]
            grad_w = x_flat.T @ grad_preds + self.l2_alpha * w
            grad_b = np.sum(grad_preds, axis=0)
            grad = np.concatenate([grad_w.ravel(), grad_b])
            return total_loss, grad

        init_params = np.zeros((n_features + 1) * n_outputs, dtype=np.float64)
        init_q = np.quantile(y_arr, self._taus, axis=0).T.ravel()  # [H * Q]
        init_params[n_features * n_outputs :] = init_q

        result = optimize.minimize(
            _loss_and_grad,
            init_params,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        opt_params = np.asarray(result.x, dtype=np.float64)
        self.coef_ = opt_params[: n_features * n_outputs].reshape(n_features, n_outputs)
        self.intercept_ = opt_params[n_features * n_outputs :]
        self.n_features_in_ = n_features
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sorted quantiles of shape [N, H, Q]."""
        if self.coef_ is None or self.intercept_ is None or self.n_features_in_ is None:
            raise RuntimeError("QRRidgeBaseline must be fitted before calling predict()")
        x_flat = self._flatten_x(X)
        if x_flat.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} flattened features, got {x_flat.shape[1]}"
            )
        if not np.isfinite(x_flat).all():
            raise ValueError("X must be finite")

        raw = (x_flat @ self.coef_ + self.intercept_[None, :]).reshape(
            x_flat.shape[0], self.horizon, self.n_quantiles
        )
        # [Chernozhukov_2010 | p. 5] Monotone rearrangement at inference
        sorted_q = np.sort(raw, axis=-1)
        assert sorted_q.shape == (x_flat.shape[0], self.horizon, self.n_quantiles)
        assert np.isfinite(sorted_q).all()
        return sorted_q


class GJRGARCHSkewTBaseline:
    """GJR-GARCH(1,1) with Hansen Skew-t innovations and multi-horizon quantile projection."""

    def __init__(
        self,
        horizon: int = 10,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
        min_history: int = 120,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if min_history < 1:
            raise ValueError(f"min_history must be >= 1, got {min_history}")

        self.horizon = int(horizon)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self.min_history = int(min_history)
        self._taus = np.asarray(self.quantiles, dtype=np.float64)

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        """Fit GJR-GARCH(1,1) Skew-t on 1D return history and return [H, Q] quantiles."""
        clean_rets = _clean_returns_1d(returns_1d)
        if clean_rets.size < self.min_history or np.allclose(clean_rets, clean_rets[0]):
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        std_r = float(np.std(clean_rets))
        if not np.isfinite(std_r) or std_r < 1e-8:
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        logger = logging.getLogger(__name__)
        try:
            from arch import arch_model

            scaled_rets = clean_rets * 100.0
            am = arch_model(
                scaled_rets, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt"
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)

            omega = float(res.params["omega"]) / 10000.0
            alpha = float(res.params["alpha[1]"])
            gamma = float(res.params["gamma[1]"])
            beta = float(res.params["beta[1]"])
            eta = float(res.params["eta"])
            lam = float(res.params["lambda"])
            persistence = alpha + 0.5 * gamma + beta

            scalars = (omega, alpha, gamma, beta, eta, lam)
            if not np.isfinite(scalars).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: non-finite fitted parameters "
                    "(omega=%s, alpha=%s, gamma=%s, beta=%s, eta=%s, lambda=%s); using fallback.",
                    omega,
                    alpha,
                    gamma,
                    beta,
                    eta,
                    lam,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            if not (omega >= -1e-8):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: omega=%.3e < -1e-8; using fallback.",
                    omega,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            if not (alpha >= -1e-6):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: alpha=%.3e < -1e-6; using fallback.",
                    alpha,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            if not (beta >= -1e-6):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: beta=%.3e < -1e-6; using fallback.",
                    beta,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            asym_shock = alpha + min(gamma, 0.0)
            if not (asym_shock >= -1e-5):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: alpha + min(gamma, 0)=%.3e < -1e-5; "
                    "using fallback.",
                    asym_shock,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            if not (0.0 <= persistence < 0.999):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: persistence=%.6f outside [0.0, 0.999); "
                    "using fallback.",
                    persistence,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            if not (eta > 2.1):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: skew-t eta=%.4f <= 2.1; using fallback.",
                    eta,
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            if not (abs(lam) < 0.99):
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: skew-t |lambda|=%.4f >= 0.99; "
                    "using fallback.",
                    abs(lam),
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            fc = res.forecast(horizon=self.horizon, reindex=False)
            mean_proj = np.asarray(fc.mean.values[-1], dtype=np.float64) / 100.0  # [H]
            raw_var_proj = np.asarray(fc.variance.values[-1], dtype=np.float64) / 10000.0  # [H]
            if not np.isfinite(mean_proj).all() or not np.isfinite(raw_var_proj).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: non-finite forecast mean_proj/var_proj; "
                    "using fallback."
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            var_proj = np.maximum(raw_var_proj, 1e-12)
            if not np.isfinite(var_proj).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: non-finite var_proj; using fallback."
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            z_q = np.asarray(
                am.distribution.ppf(list(self.quantiles), [eta, lam]), dtype=np.float64
            )  # [Q]
            if not np.isfinite(z_q).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: non-finite skew-t quantiles z_q; "
                    "using fallback."
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            mu_cum = np.cumsum(mean_proj)  # [H]
            sigma_cum = np.sqrt(np.cumsum(var_proj))  # [H]
            if not np.isfinite(sigma_cum).all() or not (sigma_cum > 0.0).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: non-finite or non-positive sigma_cum; "
                    "using fallback."
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            sigma_cap = (
                10.0
                * np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))
                * max(std_r, 1e-4)
            )
            if not (sigma_cum <= sigma_cap).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: sigma_cum exceeds 10x sqrt(h) cap "
                    "(max sigma_cum=%.4e, cap=%.4e); using fallback.",
                    float(np.max(sigma_cum)),
                    float(np.max(sigma_cap)),
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            q_hat = mu_cum[:, None] + sigma_cum[:, None] * z_q[None, :]  # [H, Q]
            if not np.isfinite(q_hat).all():
                logger.warning(
                    "GJRGARCHSkewTBaseline guard tripped: non-finite q_hat; using fallback."
                )
                return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

            sorted_q = np.sort(q_hat, axis=-1)
            assert sorted_q.shape == (self.horizon, self.n_quantiles)
            return sorted_q
        except Exception as exc:
            if isinstance(exc, MemoryError):
                raise
            logger.warning(
                "GJRGARCHSkewTBaseline guard tripped on exception (%s: %s); using fallback.",
                type(exc).__name__,
                exc,
            )
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)


class CAViaRASBaseline:
    """Engle & Manganelli (2004) Asymmetric Slope CAViaR baseline [Eq. 5]."""

    def __init__(
        self,
        horizon: int = 10,
        quantiles: Sequence[float] = STAGE1_QUANTILES,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        self.horizon = int(horizon)
        self.quantiles = _validate_quantiles(quantiles)
        self.n_quantiles = len(self.quantiles)
        self._taus = np.asarray(self.quantiles, dtype=np.float64)

    @staticmethod
    def _caviar_as_recursion(
        b0: float,
        b1: float,
        b2: float,
        b3: float,
        q_init: float,
        r_pos: np.ndarray,
        r_neg: np.ndarray,
    ) -> np.ndarray:
        """q_t = b0 + b1 * q_{t-1} + b2 * max(r_{t-1}, 0) + b3 * max(-r_{t-1}, 0)."""
        n_steps = r_pos.size
        q_seq = np.empty(n_steps, dtype=np.float64)
        q_prev = q_init
        for idx in range(n_steps):
            q_curr = b0 + b1 * q_prev + b2 * r_pos[idx] + b3 * r_neg[idx]
            q_seq[idx] = q_curr
            q_prev = q_curr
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
        """Fit CAViaR-AS for one quantile level tau and return 1-step-ahead forecast q_{T|T-1}."""
        b0_bound = max(10.0 * std_r, 0.2)
        bounds = [(-b0_bound, b0_bound), (0.0, 0.995), (-5.0, 5.0), (-5.0, 5.0)]
        delta = max(1e-4 * std_r, 1e-6)
        inv_delta = 1.0 / delta

        def _pinball_objective(theta: np.ndarray) -> float:
            b0, b1, b2, b3 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
            q_seq = self._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
            u = y_target - q_seq
            loss = np.where(u >= 0.0, tau * u, (tau - 1.0) * u)
            return float(np.mean(loss))

        def _smooth_objective(theta: np.ndarray) -> float:
            b0, b1, b2, b3 = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
            q_seq = self._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
            u = y_target - q_seq
            abs_u = np.abs(u)
            huber = np.where(abs_u <= delta, 0.5 * (u * u) * inv_delta, abs_u - 0.5 * delta)
            asym = np.abs(tau - (u < 0.0))
            return float(np.mean(asym * huber))

        slope_sign = -1.0 if tau < 0.5 else 1.0
        candidates = [
            np.array([0.15 * q_init, 0.85, 0.0, 0.0], dtype=np.float64),
            np.array([0.15 * q_init, 0.85, 0.05 * slope_sign, 0.15 * slope_sign], dtype=np.float64),
            np.array([q_init, 0.0, 0.0, 0.0], dtype=np.float64),
        ]

        best_theta = candidates[0]
        best_val = _pinball_objective(best_theta)
        for init_theta in candidates:
            res_lbfgs = optimize.minimize(
                _smooth_objective,
                init_theta,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 60},
            )
            cand_theta = np.asarray(res_lbfgs.x, dtype=np.float64)
            cand_val = _pinball_objective(cand_theta)
            if np.isfinite(cand_val) and cand_val < best_val:
                best_val = cand_val
                best_theta = cand_theta

        # Local direct pinball refinement via bounded Nelder-Mead
        res_nm = optimize.minimize(
            _pinball_objective,
            best_theta,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxiter": 120},
        )
        nm_theta = np.asarray(res_nm.x, dtype=np.float64)
        nm_val = _pinball_objective(nm_theta)
        if np.isfinite(nm_val) and nm_val < best_val:
            best_theta = nm_theta

        b0, b1, b2, b3 = (
            float(best_theta[0]),
            float(best_theta[1]),
            float(best_theta[2]),
            float(best_theta[3]),
        )
        q_hist = self._caviar_as_recursion(b0, b1, b2, b3, q_init, r_pos, r_neg)
        last_r = float(clean_rets[-1])
        q_next = b0 + b1 * float(q_hist[-1]) + b2 * max(last_r, 0.0) + b3 * max(-last_r, 0.0)
        if not np.isfinite(q_next):
            return q_init
        return float(q_next)

    def fit_predict(self, returns_1d: np.ndarray) -> np.ndarray:
        """Fit CAViaR-AS per quantile and project h=1..H with sqrt(h) scaling + eval sorting."""
        clean_rets = _clean_returns_1d(returns_1d)
        if clean_rets.size < 30 or np.allclose(clean_rets, clean_rets[0]):
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        std_r = float(np.std(clean_rets))
        if not np.isfinite(std_r) or std_r < 1e-8:
            return _empirical_sqrt_h_fallback(clean_rets, self.horizon, self._taus)

        r_pos = np.maximum(clean_rets[:-1], 0.0)
        r_neg = np.maximum(-clean_rets[:-1], 0.0)
        y_target = clean_rets[1:]

        warmup_len = min(50, max(10, clean_rets.size // 4))
        warmup_q = np.quantile(clean_rets[:warmup_len], self._taus)

        q1 = np.empty(self.n_quantiles, dtype=np.float64)
        for q_idx, tau in enumerate(self.quantiles):
            q1[q_idx] = self._fit_single_quantile(
                clean_rets=clean_rets,
                tau=tau,
                r_pos=r_pos,
                r_neg=r_neg,
                y_target=y_target,
                q_init=float(warmup_q[q_idx]),
                std_r=std_r,
            )

        sqrt_h = np.sqrt(np.arange(1, self.horizon + 1, dtype=np.float64))  # [H]
        q_hat = sqrt_h[:, None] * q1[None, :]  # [H, Q]
        sorted_q = np.sort(q_hat, axis=-1)
        assert sorted_q.shape == (self.horizon, self.n_quantiles)
        assert np.isfinite(sorted_q).all()
        return sorted_q
