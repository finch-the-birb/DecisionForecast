"""Selective RevIN, train-only RobustExoScaler, GJR-GARCH anchor panel, and causal HAR features."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import stats  # type: ignore[import-untyped]
from scipy.optimize import minimize  # type: ignore[import-untyped]

STD_FLOOR = 1e-8
IQR_FLOOR = 1e-8
HTQF_DEFAULT_A: float = 4.0
HAR_WINDOWS: tuple[int, ...] = (1, 2, 5, 22)
HAR_FEATURE_DIM: int = 16
_DEFAULT_STAGE1_QUANTILES: tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.025, 0.035, 0.05, 0.075, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99,
)
_CALENDAR_PREFIXES = ("day_sin", "day_cos", "month_sin", "month_cos")
_BOUNDED_PREFIXES = ("mrd_", "cgo_", "cfi_")


def _exo_role(name: str) -> str:
    c = str(name)
    if c == "rsi" or c.startswith("rsi_"):
        return "rsi"
    if c == "bb_pctb" or c.startswith("bb_pctb_"):
        return "pctb"
    return "calendar" if c.startswith(_CALENDAR_PREFIXES) else ("bounded" if c.startswith(_BOUNDED_PREFIXES) else "stationary")


def _normalize_column(val: np.ndarray, role: str) -> np.ndarray:
    return (val - 50.0) / 50.0 if role == "rsi" else ((val - 0.5) * 2.0 if role == "pctb" else (np.clip(val, -1.0, 1.0) if role == "bounded" else val))


class RobustExoScaler:
    """Train-only robust median/IQR scaler for numerical exogenous channels."""

    def __init__(self, *, iqr_floor: float = IQR_FLOOR, clip_value: float | None = 10.0, sqrt_semivar: bool = True) -> None:
        if iqr_floor <= 0.0 or (clip_value is not None and not (clip_value > 0.0)):
            raise ValueError("iqr_floor and clip_value must be positive.")
        self.iqr_floor, self.sqrt_semivar = float(iqr_floor), bool(sqrt_semivar)
        self.clip_value: float | None = float(clip_value) if clip_value is not None else None
        self.names_: tuple[str, ...] = ()
        self.roles_: tuple[str, ...] = ()
        self.stat_idx_: list[int] = []
        self.semivar_idx_: list[int] = []
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self._fitted = False

    def fit(self, values: np.ndarray, names: Sequence[str], train_mask: np.ndarray, *, is_tradable: np.ndarray | None = None) -> RobustExoScaler:
        arr = np.asarray(values, dtype=np.float64)
        n_cols, name_tuple = (arr.shape[-1] if arr.ndim in (2, 3) else -1), tuple(str(n) for n in names)
        if arr.ndim not in (2, 3) or len(name_tuple) != n_cols:
            raise ValueError(f"Expected values [T, (N,) {len(name_tuple)}], got {arr.shape}")
        mask = np.asarray(train_mask, dtype=bool)
        if arr.ndim == 2:
            if mask.shape != (arr.shape[0],) or (is_tradable is not None and np.asarray(is_tradable, dtype=bool).shape != (arr.shape[0],)):
                raise ValueError("2D train_mask / is_tradable shape mismatch")
            train_rows = arr[mask & np.asarray(is_tradable, dtype=bool)] if is_tradable is not None else arr[mask]
        else:
            if mask.shape not in ((arr.shape[0],), arr.shape[:2]):
                raise ValueError(f"Expected train_mask {arr.shape[:1]} or {arr.shape[:2]}, got {mask.shape}")
            mask_2d = np.broadcast_to(mask[:, None], arr.shape[:2]) if mask.shape == (arr.shape[0],) else mask
            if is_tradable is not None:
                trad = np.asarray(is_tradable, dtype=bool)
                if trad.shape != arr.shape[:2]:
                    raise ValueError(f"Expected is_tradable {arr.shape[:2]}, got {trad.shape}")
                train_rows = arr[mask_2d & trad]
            else:
                train_rows = arr[mask].reshape(-1, n_cols) if mask.shape == (arr.shape[0],) else arr[mask_2d]
        if train_rows.shape[0] < 1:
            raise ValueError("RobustExoScaler.fit requires at least one train sample")
        semivar_idx = [i for i, n in enumerate(name_tuple) if n.startswith("downside_semivar")] if self.sqrt_semivar else []
        if semivar_idx:
            train_rows = train_rows.copy()
            with np.errstate(invalid="ignore"):
                sv = train_rows[:, semivar_idx]
                train_rows[:, semivar_idx] = np.sign(sv) * np.sqrt(np.abs(sv))
        roles = tuple(_exo_role(n) for n in name_tuple)
        stat_idx = [i for i, r in enumerate(roles) if r not in ("rsi", "pctb", "bounded", "calendar")]
        self.names_, self.roles_, self.stat_idx_, self.semivar_idx_ = name_tuple, roles, stat_idx, semivar_idx
        if stat_idx:
            ref = train_rows[:, stat_idx]
            med, raw_iqr = np.nanmedian(ref, axis=0), np.nanpercentile(ref, 75, axis=0) - np.nanpercentile(ref, 25, axis=0)
            self.median_ = np.where(np.isfinite(med), med, 0.0).astype(np.float64)
            self.iqr_ = np.where(np.isfinite(raw_iqr) & (raw_iqr >= self.iqr_floor), raw_iqr, 1.0).astype(np.float64)
        else:
            self.median_, self.iqr_ = np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64)
        self._fitted = True
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RobustExoScaler must be fitted before transform()")
        raw = np.asarray(values)
        out_dtype = raw.dtype if np.issubdtype(raw.dtype, np.floating) else np.float32
        arr = np.asarray(raw, dtype=np.float64).copy()
        if arr.ndim not in (2, 3) or arr.shape[-1] != len(self.roles_):
            raise ValueError(f"Expected [T, (N,) {len(self.roles_)}], got {arr.shape}")
        if self.sqrt_semivar and self.semivar_idx_:
            with np.errstate(invalid="ignore"):
                sv = arr[..., self.semivar_idx_]
                arr[..., self.semivar_idx_] = np.sign(sv) * np.sqrt(np.abs(sv))
        if self.stat_idx_:
            assert self.median_ is not None and self.iqr_ is not None
            arr[..., self.stat_idx_] = (arr[..., self.stat_idx_] - self.median_) / self.iqr_
            if self.clip_value is not None:
                arr[..., self.stat_idx_] = np.clip(arr[..., self.stat_idx_], -self.clip_value, self.clip_value)
        for idx, role in enumerate(self.roles_):
            if role in ("rsi", "pctb", "bounded"):
                arr[..., idx] = _normalize_column(arr[..., idx], role)
        return arr.astype(out_dtype)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted RobustExoScaler parameters for frozen zero-shot OOD transfer."""
        if not self._fitted:
            raise RuntimeError("RobustExoScaler must be fitted before to_dict()")
        assert self.median_ is not None and self.iqr_ is not None
        return {
            "iqr_floor": float(self.iqr_floor),
            "clip_value": None if self.clip_value is None else float(self.clip_value),
            "sqrt_semivar": bool(self.sqrt_semivar),
            "names": list(self.names_),
            "roles": list(self.roles_),
            "stat_idx": [int(i) for i in self.stat_idx_],
            "semivar_idx": [int(i) for i in self.semivar_idx_],
            "median": [float(v) for v in self.median_.tolist()],
            "iqr": [float(v) for v in self.iqr_.tolist()],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RobustExoScaler:
        """Restore a frozen RobustExoScaler from a serialized dict."""
        scaler = cls(
            iqr_floor=float(payload["iqr_floor"]),
            clip_value=None if payload.get("clip_value") is None else float(payload["clip_value"]),
            sqrt_semivar=bool(payload.get("sqrt_semivar", True)),
        )
        names = tuple(str(n) for n in payload["names"])
        roles = tuple(str(r) for r in payload.get("roles", (_exo_role(n) for n in names)))
        stat_idx = [int(i) for i in payload["stat_idx"]]
        semivar_idx = [int(i) for i in payload.get("semivar_idx", ())]
        med = np.asarray(payload["median"], dtype=np.float64)
        iqr = np.asarray(payload["iqr"], dtype=np.float64)
        if len(roles) != len(names) or med.shape != (len(stat_idx),) or iqr.shape != (len(stat_idx),):
            raise ValueError("Invalid RobustExoScaler serialized payload dimensions")
        if not (np.isfinite(med).all() and np.isfinite(iqr).all() and (iqr > 0.0).all()):
            raise ValueError("RobustExoScaler median/iqr must be finite and iqr > 0")
        scaler.names_, scaler.roles_, scaler.stat_idx_, scaler.semivar_idx_ = names, roles, stat_idx, semivar_idx
        scaler.median_, scaler.iqr_ = med, iqr
        scaler._fitted = True
        return scaler


@dataclass(frozen=True)
class GJRParams:
    alpha_arch: float = 0.05
    gamma_lev: float = 0.08
    beta_garch: float = 0.90

    def __post_init__(self) -> None:
        if any(not np.isfinite(v) or float(v) < 0.0 for v in (self.alpha_arch, self.gamma_lev, self.beta_garch)):
            raise ValueError("GJR parameters must be finite and >= 0.0")
        if not np.isfinite(self.persistence) or not (0.0 < self.persistence < 1.0):
            raise ValueError(f"persistence must be in (0, 1), got {self.persistence}")

    @property
    def persistence(self) -> float:
        return float(self.alpha_arch + 0.5 * self.gamma_lev + self.beta_garch)


def build_regime_stats(sigma_t: float, sigma_prev: float, sigma_train: float, last_ret: float) -> np.ndarray:
    return np.array(
        [float(np.clip(np.log(sigma_t), -12.0, 2.0)), float(np.clip(np.log(sigma_t / sigma_train), -6.0, 6.0)), float(np.clip(last_ret / sigma_prev, -10.0, 10.0)), float(np.clip(last_ret / sigma_t, -10.0, 10.0))],
        dtype=np.float32,
    )


def compute_gjr_ewma_window_stats(ret: np.ndarray, *, horizon: int = 10, sigma_train: float | None = None, gjr_params: GJRParams = GJRParams(), std_floor: float = 1e-6) -> tuple[float, float, np.ndarray, np.ndarray]:
    if int(horizon) < 1 or not np.isfinite(std_floor) or float(std_floor) <= 0.0:
        raise ValueError("Invalid horizon or std_floor.")
    ret_arr = np.asarray(ret, dtype=np.float64)
    if ret_arr.ndim != 1 or ret_arr.shape[0] < 1:
        raise ValueError(f"ret must be 1D with length >= 1, got {ret_arr.shape}")
    if not np.isfinite(ret_arr).all():
        ret_arr = np.nan_to_num(ret_arr, nan=0.0, posinf=0.0, neginf=0.0)
    floor_var = float(std_floor) ** 2
    var_bar = max(float(sigma_train) ** 2 if (sigma_train is not None and np.isfinite(sigma_train) and float(sigma_train) > 0.0) else float(np.var(ret_arr)), floor_var)
    phi = min(gjr_params.persistence, 0.999)
    omega = max((1.0 - phi) * var_bar, 0.0)
    v_curr = v_prev = max(var_bar, floor_var)
    for s in range(ret_arr.shape[0]):
        v_prev, r_s = v_curr, float(ret_arr[s])
        v_curr = max(omega + (gjr_params.alpha_arch + gjr_params.gamma_lev * (1.0 if r_s < 0.0 else 0.0)) * (r_s * r_s) + gjr_params.beta_garch * v_prev, floor_var)
    sigma_prev, sigma_t = float(np.sqrt(v_prev)), float(np.sqrt(v_curr))
    v_steps = np.maximum(var_bar + (phi ** np.arange(int(horizon), dtype=np.float64)) * (v_curr - var_bar), floor_var)
    return sigma_t, sigma_prev, np.sqrt(np.cumsum(v_steps)).astype(np.float32), build_regime_stats(sigma_t, sigma_prev, float(np.sqrt(var_bar)), float(ret_arr[-1]))


def normalize_endo_with_sigma(endo: np.ndarray, *, endo_ret_idx: int, sigma: float, zero_drift_denorm: bool = False) -> tuple[np.ndarray, float]:
    endo_f64 = np.asarray(endo, dtype=np.float64)
    mu = float(np.mean(endo_f64[:, int(endo_ret_idx)]))
    endo_norm = endo_f64 / sigma
    endo_norm[:, int(endo_ret_idx)] = (endo_f64[:, int(endo_ret_idx)] - mu) / sigma
    return endo_norm.astype(np.float32), (0.0 if zero_drift_denorm else mu)


def selective_revin_stage1(x_endo: np.ndarray, x_exo: np.ndarray, *, endo_ret_idx: int = 0, std_floor: float = 1e-6, vol_mode: Literal["window_std", "ewma", "gjr_ewma"] = "window_std", ewma_span: int = 20, zero_drift_denorm: bool = False, sigma_train: float | None = None, gjr_params: GJRParams | None = None) -> tuple[np.ndarray, np.ndarray, float, float]:
    if std_floor <= 0.0 or vol_mode not in ("window_std", "ewma", "gjr_ewma") or int(ewma_span) < 1:
        raise ValueError("Invalid selective_revin_stage1 hyperparameters.")
    endo, exo = np.asarray(x_endo, dtype=np.float64), np.asarray(x_exo, dtype=np.float32)
    if endo.ndim != 2 or exo.ndim != 2 or endo.shape[0] != exo.shape[0] or endo.shape[0] < 1 or not (0 <= int(endo_ret_idx) < endo.shape[1]):
        raise ValueError(f"Invalid x_endo {endo.shape} / x_exo {exo.shape} shapes or endo_ret_idx={endo_ret_idx}")
    ret = endo[:, int(endo_ret_idx)]
    if vol_mode == "window_std":
        sigma_raw = float(np.std(ret, ddof=0))
    elif vol_mode == "ewma":
        alpha, v = 2.0 / (int(ewma_span) + 1.0), float(ret[0] * ret[0])
        for s in range(1, ret.shape[0]):
            v = (1.0 - alpha) * v + alpha * float(ret[s] * ret[s])
        sigma_raw = float(np.sqrt(max(v, 0.0)))
    else:
        sigma_raw, _, _, _ = compute_gjr_ewma_window_stats(ret, horizon=1, sigma_train=sigma_train, gjr_params=gjr_params or GJRParams(), std_floor=std_floor)
    sigma = float(max(sigma_raw, std_floor))
    endo_norm, denorm_mu = normalize_endo_with_sigma(endo, endo_ret_idx=int(endo_ret_idx), sigma=sigma, zero_drift_denorm=zero_drift_denorm)
    return endo_norm, np.array(exo, dtype=np.float32, copy=True), denorm_mu, sigma


def _validate_quantiles_array(quantiles: Sequence[float] | np.ndarray) -> np.ndarray:
    taus = np.asarray(quantiles, dtype=np.float64)
    if taus.ndim != 1 or taus.shape[0] < 1 or not np.isfinite(taus).all() or not ((taus > 0.0) & (taus < 1.0)).all():
        raise ValueError("quantiles must be a finite 1D sequence strictly in (0, 1)")
    return taus


def _fit_htqf(z_target: np.ndarray, taus_arr: np.ndarray, a: float = HTQF_DEFAULT_A) -> tuple[float, float, float, float]:
    q_len = taus_arr.shape[0]
    w = np.ones(1, dtype=np.float64) if q_len == 1 else np.empty(q_len, dtype=np.float64)
    if q_len > 1:
        w[0], w[-1] = taus_arr[0] + 0.5 * (taus_arr[1] - taus_arr[0]), (1.0 - taus_arr[-1]) + 0.5 * (taus_arr[-1] - taus_arr[-2])
        if q_len > 2:
            w[1:-1] = 0.5 * (taus_arr[2:] - taus_arr[:-2])
        w = np.maximum(w, 0.0)
    if not np.isfinite(z_target).all():
        return (0.0, 1.0, 0.0, 0.0)
    z_norm = np.asarray(stats.norm.ppf(taus_arr), dtype=np.float64)
    loss_fn = lambda th: float(np.sum(w * ((th[0] + th[1] * 0.25 * z_norm * (np.exp(np.clip(th[2] * z_norm / a, -50.0, 50.0)) + 1.0) * (np.exp(np.clip(-th[3] * z_norm / a, -50.0, 50.0)) + 1.0)) - z_target) ** 2))
    base = loss_fn(np.array([0.0, 1.0, 0.0, 0.0]))
    res = minimize(loss_fn, x0=np.array([0.0, 1.0, 0.1, 0.1]), method="L-BFGS-B", bounds=[(-1.5, 1.5), (0.15, 2.0), (0.0, 2.5), (0.0, 2.5)])
    cand = (float(np.clip(res.x[0], -1.5, 1.5)), float(np.clip(res.x[1], 0.15, 2.0)), float(np.clip(res.x[2], 0.0, 2.5)), float(np.clip(res.x[3], 0.0, 2.5)))
    return cand if (np.isfinite(cand).all() and loss_fn(np.array(cand)) <= base) else (0.0, 1.0, 0.0, 0.0)


@dataclass(frozen=True)
class FrozenGJRAnchorPanel:
    anchor_mu: np.ndarray
    anchor_sigma: np.ndarray
    anchor_gjr_sigma: np.ndarray
    anchor_u_init: np.ndarray
    anchor_v_init: np.ndarray
    sigma_train_per_ticker: np.ndarray
    anchor_gjr_mu: np.ndarray | None = None
    anchor_z_q: np.ndarray | None = None


def _validate_endo_panel(endo_panel: np.ndarray, is_tradable_panel: np.ndarray | None, endo_ret_idx: int) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
    endo = np.asarray(endo_panel)
    if endo.ndim != 3 or min(endo.shape) < 1:
        raise ValueError(f"endo_panel must be 3D [T, N, d_endo] with positive dims, got {endo.shape}")
    t_len, n_tickers, d_endo = endo.shape
    ret_idx = int(endo_ret_idx)
    if not (0 <= ret_idx < d_endo):
        raise ValueError(f"endo_ret_idx {ret_idx} out of bounds for d_endo={d_endo}")
    trad = np.ones((t_len, n_tickers), dtype=bool) if is_tradable_panel is None else np.asarray(is_tradable_panel, dtype=bool)
    if trad.shape != (t_len, n_tickers):
        raise ValueError(f"is_tradable_panel shape {trad.shape} != ({t_len}, {n_tickers})")
    return endo, trad, t_len, n_tickers, d_endo, ret_idx


def precompute_frozen_gjr_anchor_panel(endo_panel: np.ndarray, is_tradable_panel: np.ndarray, train_mask: np.ndarray, *, horizon: int = 10, quantiles: Sequence[float] = _DEFAULT_STAGE1_QUANTILES, min_history: int = 60, htqf_a: float = HTQF_DEFAULT_A, std_floor: float = 1e-6, endo_ret_idx: int = 0) -> FrozenGJRAnchorPanel:
    from arch import arch_model  # type: ignore[import-untyped]

    endo, trad, t_len, n_tickers, _, ret_idx = _validate_endo_panel(endo_panel, is_tradable_panel, endo_ret_idx)
    mask_raw = np.asarray(train_mask, dtype=bool)
    mask_2d = np.broadcast_to(mask_raw[:, None], (t_len, n_tickers)) if mask_raw.shape == (t_len,) else mask_raw
    if mask_2d.shape != (t_len, n_tickers) or int(mask_2d.sum()) < 1 or int(horizon) < 1 or int(min_history) < 1 or not np.isfinite(htqf_a) or htqf_a <= 0.0 or not np.isfinite(std_floor) or std_floor <= 0.0:
        raise ValueError("Invalid precompute_frozen_gjr_anchor_panel arguments")
    taus_arr = _validate_quantiles_array(quantiles)
    if taus_arr.shape[0] > 1 and not bool(np.all(np.diff(taus_arr) > 0.0)):
        raise ValueError("quantiles must be strictly increasing")
    z_norm_f32 = np.asarray(stats.norm.ppf(taus_arr), dtype=np.float64).astype(np.float32)
    floor, floor_var, h_int = float(std_floor), float(std_floor) ** 2, int(horizon)
    returns_panel = np.asarray(endo[:, :, ret_idx], dtype=np.float64)

    raw_stds, valid_stds, train_rets = np.full(n_tickers, np.nan, dtype=np.float64), [], []
    for k in range(n_tickers):
        rk = returns_panel[:, k][mask_2d[:, k] & trad[:, k]]
        rk = rk[np.isfinite(rk)]
        train_rets.append(rk)
        if rk.size >= 2 and np.isfinite(s_k := float(np.std(rk, ddof=0))):
            raw_stds[k] = s_k
            if s_k > 0.0:
                valid_stds.append(s_k)
    sigma_train = np.maximum(np.where(np.isfinite(raw_stds), raw_stds, float(np.median(valid_stds)) if valid_stds else 0.015), floor).astype(np.float64)

    anchor_mu, anchor_sigma = np.empty((t_len, n_tickers, h_int), dtype=np.float32), np.empty((t_len, n_tickers, h_int), dtype=np.float32)
    anchor_gjr_sigma, anchor_gjr_mu = np.empty((t_len, n_tickers, h_int), dtype=np.float32), np.empty((t_len, n_tickers, h_int), dtype=np.float32)
    anchor_u_init, anchor_v_init = np.zeros(n_tickers, dtype=np.float32), np.zeros(n_tickers, dtype=np.float32)
    anchor_z_q = np.empty((n_tickers, int(taus_arr.shape[0])), dtype=np.float32)
    def_gjr, h_steps = GJRParams(), np.arange(1, h_int + 1, dtype=np.float64)

    for k in range(n_tickers):
        r_tr = train_rets[k]
        mu_fb = float(np.mean(r_tr)) if (r_tr.size > 0 and np.isfinite(np.mean(r_tr))) else 0.0
        var_fb = max(float(np.var(r_tr, ddof=0)) if r_tr.size > 0 else float(sigma_train[k] ** 2), floor_var)
        mu_k, omega_k, alpha_k, gamma_k, beta_k, v_init = mu_fb, max((1.0 - def_gjr.persistence) * var_fb, 0.0), def_gjr.alpha_arch, def_gjr.gamma_lev, def_gjr.beta_garch, var_fb
        m_k, s_k, u_k, v_k, z_q_k = 0.0, 1.0, 0.0, 0.0, z_norm_f32
        if r_tr.size >= int(min_history) and not np.allclose(r_tr, r_tr[0]) and float(np.std(r_tr, ddof=0)) >= 1e-8:
            try:
                am = arch_model(r_tr * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = am.fit(disp="off", show_warning=False)
                c_mu, c_om, c_al, c_ga, c_be = float(res.params["mu"]) / 100.0, float(res.params["omega"]) / 10000.0, float(res.params["alpha[1]"]), float(res.params["gamma[1]"]), float(res.params["beta[1]"])
                eta, lam = float(res.params["eta"]), float(res.params["lambda"])
                z_q = np.asarray(am.distribution.ppf(taus_arr.tolist(), [eta, lam]), dtype=np.float64)
                resids = r_tr - c_mu
                tau_bc = min(75, int(resids.shape[0]))
                w_bc = 0.94 ** np.arange(tau_bc, dtype=np.float64)
                c_vi = max(c_om + (c_al + 0.5 * c_ga + c_be) * float(np.sum((resids[:tau_bc] ** 2) * (w_bc / np.sum(w_bc)))), floor_var) if tau_bc > 0 else var_fb
                if np.isfinite((c_mu, c_om, c_al, c_ga, c_be, eta, lam, c_vi)).all() and np.isfinite(z_q).all() and c_om >= -1e-8 and c_al >= -1e-6 and c_be >= -1e-6 and (c_al + min(c_ga, 0.0)) >= -1e-5:
                    m_k, s_k, u_k, v_k = _fit_htqf(z_q, taus_arr, a=float(htqf_a))
                    mu_k, omega_k, alpha_k, gamma_k, beta_k, v_init, z_q_k = c_mu, c_om, c_al, c_ga, c_be, c_vi, np.sort(z_q).astype(np.float32)
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                pass
        pers_k, mu_cum = alpha_k + 0.5 * gamma_k + beta_k, h_steps * mu_k
        anchor_gjr_mu[:, k, :] = mu_cum.astype(np.float32)[None, :]
        v_curr, v_steps = max(float(v_init), floor_var), np.empty(h_int, dtype=np.float64)
        ret_k, trad_k = returns_panel[:, k], trad[:, k]
        for t in range(t_len):
            if trad_k[t] and np.isfinite(ret_k[t]):
                eps = float(ret_k[t]) - mu_k
                v_curr = max(omega_k + (alpha_k + gamma_k * (1.0 if eps < 0.0 else 0.0)) * (eps * eps) + beta_k * v_curr, floor_var)
            v_steps[0] = v_curr
            for j in range(1, h_int):
                v_steps[j] = max(omega_k + pers_k * v_steps[j - 1], floor_var)
            sig_cum = np.sqrt(np.cumsum(v_steps))
            anchor_mu[t, k], anchor_sigma[t, k], anchor_gjr_sigma[t, k] = (mu_cum + m_k * sig_cum).astype(np.float32), (s_k * sig_cum).astype(np.float32), sig_cum.astype(np.float32)
        anchor_u_init[k], anchor_v_init[k], anchor_z_q[k] = np.float32(u_k), np.float32(v_k), z_q_k
    return FrozenGJRAnchorPanel(anchor_mu, anchor_sigma, anchor_gjr_sigma, anchor_u_init, anchor_v_init, sigma_train, anchor_gjr_mu, anchor_z_q)


def _causal_roll_mean(clean: np.ndarray, denom: np.ndarray, w: int) -> np.ndarray:
    if w == 1:
        return clean
    wn = np.lib.stride_tricks.sliding_window_view(np.pad(clean, ((w - 1, 0), (0, 0), (0, 0))), w, axis=0).sum(axis=-1)
    wd = np.lib.stride_tricks.sliding_window_view(np.pad(denom, ((w - 1, 0), (0, 0), (0, 0))), w, axis=0).sum(axis=-1)
    return np.where(wd > 0.0, wn / np.maximum(wd, 1.0), 0.0)


def compute_har_range_vol_panel(endo_panel: np.ndarray, is_tradable_panel: np.ndarray, sigma_train_per_ticker: np.ndarray, *, windows: tuple[int, ...] = HAR_WINDOWS, clip_max: float = 10.0, std_floor: float = 1e-6, endo_ret_idx: int = 0) -> np.ndarray:
    endo, trad, _, n_tickers, d_endo, ret_idx = _validate_endo_panel(endo_panel, is_tradable_panel, endo_ret_idx)
    sig = np.asarray(sigma_train_per_ticker, dtype=np.float64)
    if sig.shape != (n_tickers,) or not np.isfinite(sig).all() or not (sig > 0.0).all() or not windows or any(int(w) < 1 for w in windows) or not np.isfinite(clip_max) or clip_max <= 0.0 or not np.isfinite(std_floor) or std_floor <= 0.0:
        raise ValueError("Invalid compute_har_range_vol_panel arguments")
    endo_f64 = np.asarray(endo, dtype=np.float64)
    lr = endo_f64[:, :, ret_idx]
    pk = endo_f64[:, :, 1] if d_endo > 1 else np.abs(lr)
    gk = endo_f64[:, :, 2] if d_endo > 2 else pk
    ch = np.stack([gk, pk, np.abs(lr), np.maximum(-lr, 0.0)], axis=-1)
    valid = trad[:, :, None] & np.isfinite(ch)
    clean, denom, sig_norm = np.where(valid, ch, 0.0), valid.astype(np.float64), np.maximum(sig, float(std_floor))[None, :, None]
    return np.ascontiguousarray(np.concatenate([np.clip(_causal_roll_mean(clean, denom, int(w)) / sig_norm, 0.0, float(clip_max)) for w in windows], axis=-1), dtype=np.float32)


def compute_stationary_har_features_panel(endo_panel: np.ndarray, is_tradable_panel: np.ndarray, *, clip_val: float = 6.0, std_floor: float = 1e-6, endo_ret_idx: int = 0) -> np.ndarray:
    endo, trad, t_len, n_tickers, d_endo, ret_idx = _validate_endo_panel(endo_panel, is_tradable_panel, endo_ret_idx)
    if not np.isfinite(clip_val) or clip_val <= 0.0 or not np.isfinite(std_floor) or std_floor <= 0.0:
        raise ValueError("Invalid clip_val or std_floor")
    floor, endo_f64 = float(std_floor), np.asarray(endo, dtype=np.float64)
    lr = endo_f64[:, :, ret_idx]
    pk = endo_f64[:, :, 1] if d_endo > 1 else np.abs(lr)
    gk = endo_f64[:, :, 2] if d_endo > 2 else pk
    vb = trad & np.isfinite(lr) & np.isfinite(pk) & np.isfinite(gk)
    sr, sp, sg = np.where(vb, lr, 0.0), np.where(vb, pk, 0.0), np.where(vb, gk, 0.0)
    clean = np.stack([np.maximum(sg, 0.0), np.maximum(sp, 0.0), np.abs(sr), np.maximum(-sr, 0.0), np.maximum(sr, 0.0)], axis=-1)
    denom = vb.astype(np.float64)[:, :, None]
    gw, pw, aw, nw, posw = {}, {}, {}, {}, {}
    for w in HAR_WINDOWS:
        rm = _causal_roll_mean(clean, denom, w)
        gw[w], pw[w], aw[w], nw[w], posw[w] = np.maximum(rm[:, :, 0], floor), np.maximum(rm[:, :, 1], floor), np.maximum(rm[:, :, 2], 0.0), np.maximum(rm[:, :, 3], 0.0), np.maximum(rm[:, :, 4], 0.0)
    feats = np.stack([np.log(gw[1] / gw[22]), np.log(gw[2] / gw[22]), np.log(gw[5] / gw[22]), np.log(gw[1] / gw[5]), np.log(pw[1] / pw[22]), np.log(pw[2] / pw[22]), np.log(pw[5] / pw[22]), np.log(pw[1] / pw[5]), np.log((aw[1] + floor) / gw[22]), np.log((aw[5] + floor) / gw[22]), np.log((aw[22] + floor) / gw[22]), np.log(gw[1] / pw[1]), np.log(gw[5] / pw[5]), (nw[1] - posw[1]) / gw[22], (nw[5] - posw[5]) / gw[22], (nw[22] - posw[22]) / gw[22]], axis=-1)
    assert feats.shape == (t_len, n_tickers, HAR_FEATURE_DIM)
    return np.ascontiguousarray(np.clip(feats, -float(clip_val), float(clip_val)), dtype=np.float32)


def compute_causal_prefix_vol_panel(endo_panel: np.ndarray, is_tradable_panel: np.ndarray | None = None, *, mode: Literal["ewma_full", "pdv_asym"] = "ewma_full", ewma_span: int = 20, std_floor: float = 1e-6, endo_ret_idx: int = 0, asym_w0: float = 0.70, asym_w_neg: float = 0.60) -> np.ndarray:
    endo, trad, t_len, n_tickers, _, ret_idx = _validate_endo_panel(endo_panel, is_tradable_panel, endo_ret_idx)
    if mode not in ("ewma_full", "pdv_asym") or int(ewma_span) < 1 or not np.isfinite(std_floor) or std_floor <= 0.0 or not np.isfinite(asym_w0) or asym_w0 <= 0.0 or not np.isfinite(asym_w_neg) or asym_w_neg < 0.0:
        raise ValueError("Invalid compute_causal_prefix_vol_panel parameters")
    floor, alpha = float(std_floor), 2.0 / (float(int(ewma_span)) + 1.0)
    returns = np.asarray(endo[:, :, ret_idx], dtype=np.float64)
    valid, init, v_curr = trad & np.isfinite(returns), np.zeros(n_tickers, dtype=bool), np.zeros(n_tickers, dtype=np.float64)
    out = np.full((t_len, n_tickers), floor, dtype=np.float64)
    for t in range(t_len):
        vm = valid[t]
        if vm.any():
            rt = np.where(vm, returns[t], 0.0)
            rsq = (float(asym_w0) + float(asym_w_neg) * (rt < 0.0)) * (rt * rt) if mode == "pdv_asym" else (rt * rt)
            v_curr = np.where(vm & (~init), rsq, np.where(vm & init, (1.0 - alpha) * v_curr + alpha * rsq, v_curr))
            init = init | vm
        out[t] = np.where(init, np.maximum(np.sqrt(np.maximum(v_curr, 0.0)), floor), floor)
    return np.ascontiguousarray(out, dtype=np.float64)
