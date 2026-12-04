"""Selective scaling: window RevIN for prices, fixed bounds, train-set robust scale.

Level columns keep a per-window mean and std. Oscillators and calendar cycles
are not divided by a local std. Stationary columns use the train-period median
and interquartile range, so a quiet stretch cannot explode.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

STD_FLOOR = 1e-8
IQR_FLOOR = 1e-8

LEVEL_COLUMNS = frozenset({"close", "open", "high", "low", "vwap"})
CALENDAR_PREFIXES = ("day_sin", "day_cos", "month_sin", "month_cos")
BOUNDED_PREFIXES = ("mrd_", "cgo_", "cfi_")
BOUNDED_COLUMNS = BOUNDED_PREFIXES
STATIONARY_PREFIXES = (
    "log_ret_",
    "parkinson_",
    "gk_",
    "natr_",
    "bb_width_",
    "volume_z_",
    "obv_z_",
    "eii_",
    "queue_acc_",
    "fft_harm_",
)


def _normalize_column(val: np.ndarray, role: str) -> np.ndarray:
    """Normalize a column based on its role."""
    if role == "rsi":
        return (val - 50.0) / 50.0
    if role == "pctb":
        return (val - 0.5) * 2.0
    if role == "bounded":
        return np.clip(val, -1.0, 1.0)
    return val


def feature_role(name: str) -> str:
    """Return ``level``, ``rsi``, ``pctb``, ``calendar``, ``bounded``, or ``stationary``."""
    column = str(name)
    if column in LEVEL_COLUMNS:
        return "level"
    if column == "rsi" or column.startswith("rsi_"):
        return "rsi"
    if column == "bb_pctb" or column.startswith("bb_pctb_"):
        return "pctb"
    if column.startswith(CALENDAR_PREFIXES):
        return "calendar"
    if column.startswith(BOUNDED_PREFIXES) or column in BOUNDED_COLUMNS:
        return "bounded"
    if column.startswith(STATIONARY_PREFIXES):
        return "stationary"
    return "stationary"


def feature_roles(names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(feature_role(name) for name in names)


def apply_static_and_robust(
    values: np.ndarray,
    names: list[str] | tuple[str, ...],
    train_mask: np.ndarray,
) -> np.ndarray:
    """Scale non-level columns. Price levels stay raw for window RevIN.

    RSI maps ``[0, 100]`` to ``[-1, 1]``. Bollinger %B maps ``[0, 1]`` to
    ``[-1, 1]``. Bounded columns (mrd, cgo, cfi) are clamped to ``[-1, 1]``.
    Calendar sines and cosines are copied. Every other column uses the
    train-row median and IQR. A zero IQR becomes 1, so a flat train
    stretch stays finite.
    """
    out = np.asarray(values, dtype=np.float64).copy()
    roles = feature_roles(names)
    if out.ndim != 2 or out.shape[1] != len(roles):
        raise ValueError(f"values shape {out.shape} does not match {len(roles)} columns")
    mask = np.asarray(train_mask, dtype=bool)
    if mask.shape != (out.shape[0],):
        raise ValueError("train_mask must have one flag per row")
    if int(mask.sum()) < 1:
        raise ValueError("selective robust scale needs at least one train row")
    stat_idx = [i for i, role in enumerate(roles) if role == "stationary"]
    if stat_idx:
        reference = out[mask][:, stat_idx]
        median = np.median(reference, axis=0)
        q75 = np.percentile(reference, 75, axis=0)
        q25 = np.percentile(reference, 25, axis=0)
        iqr = np.where((q75 - q25) < IQR_FLOOR, 1.0, q75 - q25)
        out[:, stat_idx] = (out[:, stat_idx] - median) / iqr
    for index, role in enumerate(roles):
        if role in ("rsi", "pctb", "bounded"):
            out[:, index] = _normalize_column(out[:, index], role)
    return out


def selective_window(
    raw_x: np.ndarray,
    roles: tuple[str, ...] | list[str],
    close_idx: int,
) -> tuple[np.ndarray, float, float]:
    """RevIN price columns inside one lookback. Return ``x``, close mean, close std.

    A flat price window uses std 1, so the scaled column is 0 rather than NaN.
    Non-level columns are already scaled and are copied through.
    """
    window = np.asarray(raw_x, dtype=np.float64)
    if window.ndim != 2 or window.shape[1] != len(roles):
        raise ValueError(f"window shape {window.shape} does not match {len(roles)} roles")
    if not 0 <= int(close_idx) < window.shape[1]:
        raise ValueError(f"close_idx {close_idx} is outside {window.shape[1]} columns")
    scaled = window.copy()
    for index, role in enumerate(roles):
        if role != "level":
            continue
        column = window[:, index]
        mean = float(column.mean())
        std = float(column.std())
        if std < STD_FLOOR:
            std = 1.0
        scaled[:, index] = (column - mean) / std
    close = window[:, int(close_idx)]
    target_mean = float(close.mean())
    target_std = float(close.std())
    if target_std < STD_FLOOR:
        target_std = 1.0
    return scaled.astype(np.float32), target_mean, target_std


class RobustExoScaler:
    """Train-only robust median/IQR scaler for numerical exogenous channels.

    Bounded oscillators (``rsi_*``, ``bb_pctb_*``) use fixed affine bounds;
    stationary channels and ``vix_log_level`` use train-split ``median`` and
    ``IQR = Q75 - Q25`` (clamped to ``1.0`` when ``IQR < IQR_FLOOR``).
    """

    def __init__(
        self,
        *,
        iqr_floor: float = IQR_FLOOR,
        clip_value: float | None = 10.0,
    ) -> None:
        if iqr_floor <= 0.0:
            raise ValueError("iqr_floor must be positive")
        if clip_value is not None and not (clip_value > 0.0):
            raise ValueError("clip_value must be positive or None")
        self.iqr_floor = float(iqr_floor)
        self.clip_value: float | None = float(clip_value) if clip_value is not None else None
        self.names_: tuple[str, ...] = ()
        self.roles_: tuple[str, ...] = ()
        self.stat_idx_: list[int] = []
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self._fitted = False

    def fit(
        self,
        values: np.ndarray,
        names: Sequence[str],
        train_mask: np.ndarray,
    ) -> RobustExoScaler:
        """Fit robust median/IQR statistics strictly on ``train_mask`` rows."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected values [T, C] or [T, N, C], got {arr.shape}")
        n_cols = arr.shape[-1]
        name_tuple = tuple(str(n) for n in names)
        if len(name_tuple) != n_cols:
            raise ValueError(f"Expected {n_cols} feature names, got {len(name_tuple)}")

        mask = np.asarray(train_mask, dtype=bool)
        if arr.ndim == 2:
            if mask.shape != (arr.shape[0],):
                raise ValueError(f"Expected train_mask ({arr.shape[0]},), got {mask.shape}")
            train_rows = arr[mask]
        else:
            if mask.shape == (arr.shape[0],):
                train_rows = arr[mask].reshape(-1, n_cols)
            elif mask.shape == arr.shape[:2]:
                train_rows = arr[mask]
            else:
                raise ValueError(
                    f"Expected train_mask {arr.shape[:1]} or {arr.shape[:2]}, got {mask.shape}"
                )

        if train_rows.shape[0] < 1:
            raise ValueError("RobustExoScaler.fit requires at least one train sample")

        roles = tuple(feature_role(name) for name in name_tuple)
        stat_idx = [i for i, r in enumerate(roles) if r not in ("rsi", "pctb", "bounded", "calendar")]

        self.names_ = name_tuple
        self.roles_ = roles
        self.stat_idx_ = stat_idx
        if stat_idx:
            ref = train_rows[:, stat_idx]
            median = np.nanmedian(ref, axis=0)
            q75 = np.nanpercentile(ref, 75, axis=0)
            q25 = np.nanpercentile(ref, 25, axis=0)
            median = np.where(np.isfinite(median), median, 0.0)
            raw_iqr = q75 - q25
            iqr = np.where(np.isfinite(raw_iqr) & (raw_iqr >= self.iqr_floor), raw_iqr, 1.0)
            self.median_ = median.astype(np.float64)
            self.iqr_ = iqr.astype(np.float64)
        else:
            self.median_ = np.zeros(0, dtype=np.float64)
            self.iqr_ = np.ones(0, dtype=np.float64)
        self._fitted = True
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Transform ``[T, C]`` or ``[T, N, C]`` exogenous features using fitted train stats."""
        if not self._fitted:
            raise RuntimeError("RobustExoScaler must be fitted before transform()")
        raw = np.asarray(values)
        out_dtype = raw.dtype if np.issubdtype(raw.dtype, np.floating) else np.float32
        arr = np.asarray(raw, dtype=np.float64).copy()
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected values [T, C] or [T, N, C], got {arr.shape}")
        if arr.shape[-1] != len(self.roles_):
            raise ValueError(
                f"Feature count mismatch: expected {len(self.roles_)}, got {arr.shape[-1]}"
            )

        if self.stat_idx_:
            assert self.median_ is not None and self.iqr_ is not None
            arr[..., self.stat_idx_] = (arr[..., self.stat_idx_] - self.median_) / self.iqr_
            if self.clip_value is not None:
                arr[..., self.stat_idx_] = np.clip(
                    arr[..., self.stat_idx_], -self.clip_value, self.clip_value
                )

        for idx, role in enumerate(self.roles_):
            if role in ("rsi", "pctb", "bounded"):
                arr[..., idx] = _normalize_column(arr[..., idx], role)

        return arr.astype(out_dtype)


@dataclass(frozen=True)
class GJRParams:
    """Stationary GJR(1,1) conditional variance parameters."""

    alpha_arch: float = 0.05
    gamma_lev: float = 0.08
    beta_garch: float = 0.90

    def __post_init__(self) -> None:
        for name, val in (
            ("alpha_arch", self.alpha_arch),
            ("gamma_lev", self.gamma_lev),
            ("beta_garch", self.beta_garch),
        ):
            if not np.isfinite(val) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
        pers = self.persistence
        if not np.isfinite(pers) or not (0.0 < pers < 1.0):
            raise ValueError(
                f"persistence (alpha_arch + 0.5 * gamma_lev + beta_garch) must be in (0, 1), got {pers}"
            )

    @property
    def persistence(self) -> float:
        """Return stationary persistence ``alpha + 0.5 * gamma + beta``."""
        return float(self.alpha_arch + 0.5 * self.gamma_lev + self.beta_garch)


def _pooled_gjr_nll(
    z_series: Sequence[tuple[np.ndarray, np.ndarray]],
    total_obs: int,
    alpha_arch: float,
    gamma_lev: float,
    beta_garch: float,
) -> float:
    """Evaluate average pooled Gaussian GJR(1,1) QML negative log-likelihood."""
    phi = alpha_arch + 0.5 * gamma_lev + beta_garch
    omega = max(1.0 - phi, 1e-8)
    nll = 0.0
    for z_sq_k, neg_z_sq_k in z_series:
        u_k = omega + alpha_arch * z_sq_k + gamma_lev * neg_z_sq_k
        m_len = z_sq_k.shape[0]
        v = np.empty(m_len, dtype=np.float64)
        v[0] = 1.0
        if m_len > 1:
            out, _ = lfilter([1.0], [1.0, -beta_garch], u_k[:-1], zi=[beta_garch])
            v[1:] = np.maximum(out, 1e-8)
        nll += 0.5 * float(np.sum(np.log(v) + z_sq_k / v))
    return nll / float(total_obs)


def fit_train_gjr_ewma_baselines(
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    train_mask: np.ndarray,
    *,
    endo_ret_idx: int = 0,
    std_floor: float = 1e-4,
    fit_gjr_params: bool = True,
    default_params: GJRParams = GJRParams(),
) -> tuple[np.ndarray, GJRParams]:
    """Fit train-frozen per-ticker baselines and pooled GJR(1,1) parameters.

    Touches strictly ONLY rows where ``train_mask`` is True.
    """
    endo_arr = np.asarray(endo_panel)
    if endo_arr.ndim != 3:
        raise ValueError(f"endo_panel must be 3D [T, N, d_endo], got {endo_arr.shape}")
    t_len, n_tickers, d_endo = endo_arr.shape
    if t_len < 1 or n_tickers < 1 or d_endo < 1:
        raise ValueError(f"endo_panel dimensions must be positive, got {endo_arr.shape}")
    ret_idx = int(endo_ret_idx)
    if not 0 <= ret_idx < d_endo:
        raise ValueError(f"endo_ret_idx {ret_idx} out of bounds for d_endo={d_endo}")

    tradable_arr = np.asarray(is_tradable_panel, dtype=bool)
    if tradable_arr.shape != (t_len, n_tickers):
        raise ValueError(
            f"is_tradable_panel must have shape ({t_len}, {n_tickers}), got {tradable_arr.shape}"
        )
    mask = np.asarray(train_mask, dtype=bool)
    if mask.shape != (t_len,):
        raise ValueError(f"train_mask must have shape ({t_len},), got {mask.shape}")
    if int(mask.sum()) < 1:
        raise ValueError("train_mask must contain at least one True row")
    if not np.isfinite(std_floor) or float(std_floor) <= 0.0:
        raise ValueError(f"std_floor must be finite and positive, got {std_floor}")

    # Slice strictly only training rows before reading any return values.
    train_ret = np.asarray(endo_arr[mask, :, ret_idx], dtype=np.float64)
    train_tradable = np.asarray(tradable_arr[mask], dtype=bool)

    floor = max(float(std_floor), 1e-4)
    valid_mask = train_tradable & np.isfinite(train_ret)
    raw_stds = np.full(n_tickers, np.nan, dtype=np.float64)
    valid_stds: list[float] = []
    for k in range(n_tickers):
        vk = valid_mask[:, k]
        if int(vk.sum()) >= 2:
            s_k = float(np.std(train_ret[vk, k], ddof=0))
            if np.isfinite(s_k):
                raw_stds[k] = s_k
                valid_stds.append(s_k)

    fallback = float(np.median(valid_stds)) if valid_stds else 0.015
    sigma_train = np.where(np.isfinite(raw_stds), raw_stds, fallback)
    sigma_train = np.maximum(sigma_train, floor).astype(np.float64)

    total_valid_obs = int(valid_mask.sum())
    if not fit_gjr_params or total_valid_obs < 100:
        return sigma_train, default_params

    z_series: list[tuple[np.ndarray, np.ndarray]] = []
    total_z_obs = 0
    for k in range(n_tickers):
        vk = valid_mask[:, k]
        if int(vk.sum()) < 2:
            continue
        z_k = train_ret[vk, k] / sigma_train[k]
        z_sq_k = z_k * z_k
        neg_z_sq_k = np.where(z_k < 0.0, z_sq_k, 0.0)
        z_series.append((z_sq_k, neg_z_sq_k))
        total_z_obs += z_k.shape[0]

    if total_z_obs < 100 or not z_series:
        return sigma_train, default_params

    default_nll = _pooled_gjr_nll(
        z_series,
        total_z_obs,
        default_params.alpha_arch,
        default_params.gamma_lev,
        default_params.beta_garch,
    )

    def _objective(theta: np.ndarray) -> float:
        alpha_val = float(np.clip(theta[0], 0.01, 0.15))
        gamma_val = float(np.clip(theta[1], 0.0, 0.25))
        phi_val = float(np.clip(theta[2], 0.80, 0.995))
        beta_val = phi_val - alpha_val - 0.5 * gamma_val
        if beta_val < 0.0:
            return 1e6 + 1e4 * (-beta_val)
        return _pooled_gjr_nll(z_series, total_z_obs, alpha_val, gamma_val, beta_val)

    x0 = np.array(
        [
            float(np.clip(default_params.alpha_arch, 0.01, 0.15)),
            float(np.clip(default_params.gamma_lev, 0.0, 0.25)),
            float(np.clip(default_params.persistence, 0.80, 0.995)),
        ],
        dtype=np.float64,
    )
    res = minimize(
        _objective,
        x0=x0,
        method="L-BFGS-B",
        bounds=[(0.01, 0.15), (0.0, 0.25), (0.80, 0.995)],
        options={"maxiter": 35},
    )
    alpha_hat = float(np.clip(res.x[0], 0.01, 0.15))
    gamma_hat = float(np.clip(res.x[1], 0.0, 0.25))
    phi_hat = float(np.clip(res.x[2], 0.80, 0.995))
    beta_hat = float(phi_hat - alpha_hat - 0.5 * gamma_hat)
    pers_hat = alpha_hat + 0.5 * gamma_hat + beta_hat
    if (
        bool(np.isfinite([alpha_hat, gamma_hat, beta_hat, pers_hat]).all())
        and alpha_hat >= 0.0
        and gamma_hat >= 0.0
        and beta_hat >= 0.0
        and 0.0 < pers_hat < 1.0
    ):
        cand_nll = _pooled_gjr_nll(z_series, total_z_obs, alpha_hat, gamma_hat, beta_hat)
        if np.isfinite(cand_nll) and cand_nll < default_nll:
            return sigma_train, GJRParams(
                alpha_arch=alpha_hat,
                gamma_lev=gamma_hat,
                beta_garch=beta_hat,
            )

    return sigma_train, default_params


def build_regime_stats(
    sigma_t: float,
    sigma_prev: float,
    sigma_train: float,
    last_ret: float,
) -> np.ndarray:
    """Build stationary 4D regime state vector ``[4]`` float32."""
    return np.array(
        [
            float(np.clip(np.log(sigma_t), -12.0, 2.0)),
            float(np.clip(np.log(sigma_t / sigma_train), -6.0, 6.0)),
            float(np.clip(last_ret / sigma_prev, -10.0, 10.0)),
            float(np.clip(last_ret / sigma_t, -10.0, 10.0)),
        ],
        dtype=np.float32,
    )


def compute_gjr_ewma_window_stats(
    ret: np.ndarray,
    *,
    horizon: int = 10,
    sigma_train: float | None = None,
    gjr_params: GJRParams = GJRParams(),
    std_floor: float = 1e-6,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Causal GJR-EWMA recursion, mean-reverting H-step cum sigma, and 4D regime stats."""
    if int(horizon) < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if not np.isfinite(std_floor) or float(std_floor) <= 0.0:
        raise ValueError(f"std_floor must be finite and positive, got {std_floor}")
    ret_arr = np.asarray(ret, dtype=np.float64)
    if ret_arr.ndim != 1 or ret_arr.shape[0] < 1:
        raise ValueError(f"ret must be 1D with length >= 1, got shape {ret_arr.shape}")
    if not np.isfinite(ret_arr).all():
        ret_arr = np.nan_to_num(ret_arr, nan=0.0, posinf=0.0, neginf=0.0)

    floor_var = float(std_floor) ** 2
    if sigma_train is not None and np.isfinite(sigma_train) and float(sigma_train) > 0.0:
        var_bar = max(float(sigma_train) ** 2, floor_var)
    else:
        var_bar = max(float(np.var(ret_arr)), floor_var)

    phi = min(gjr_params.persistence, 0.999)
    omega = max((1.0 - phi) * var_bar, 0.0)
    v_curr = max(var_bar, floor_var)
    v_prev = v_curr

    alpha_arch = gjr_params.alpha_arch
    gamma_lev = gjr_params.gamma_lev
    beta_garch = gjr_params.beta_garch
    for s in range(ret_arr.shape[0]):
        v_prev = v_curr
        r_s = float(ret_arr[s])
        neg = 1.0 if r_s < 0.0 else 0.0
        v_curr = max(
            omega + (alpha_arch + gamma_lev * neg) * (r_s * r_s) + beta_garch * v_prev,
            floor_var,
        )

    sigma_prev = float(np.sqrt(v_prev))
    sigma_t = float(np.sqrt(v_curr))

    exponents = np.arange(int(horizon), dtype=np.float64)
    v_steps = np.maximum(var_bar + (phi**exponents) * (v_curr - var_bar), floor_var)
    gjr_cum_sigma = np.sqrt(np.cumsum(v_steps)).astype(np.float32)

    regime_stats = build_regime_stats(
        sigma_t=sigma_t,
        sigma_prev=sigma_prev,
        sigma_train=float(np.sqrt(var_bar)),
        last_ret=float(ret_arr[-1]),
    )
    return sigma_t, sigma_prev, gjr_cum_sigma, regime_stats


def normalize_endo_with_sigma(
    endo: np.ndarray,
    *,
    endo_ret_idx: int,
    sigma: float,
    zero_drift_denorm: bool = False,
) -> tuple[np.ndarray, float]:
    """Normalize endogenous channels with precomputed ``sigma`` without centering volatility channels."""
    endo_f64 = np.asarray(endo, dtype=np.float64)
    input_mu = float(np.mean(endo_f64[:, int(endo_ret_idx)]))
    endo_norm = np.empty_like(endo_f64, dtype=np.float64)
    for col in range(endo_f64.shape[1]):
        if col == int(endo_ret_idx):
            endo_norm[:, col] = (endo_f64[:, col] - input_mu) / sigma
        else:
            # Volatility channels are strictly scaled without centering to preserve non-negativity
            endo_norm[:, col] = endo_f64[:, col] / sigma
    denorm_mu = 0.0 if zero_drift_denorm else input_mu
    return endo_norm.astype(np.float32), denorm_mu


def selective_revin_stage1(
    x_endo: np.ndarray,
    x_exo: np.ndarray,
    *,
    endo_ret_idx: int = 0,
    std_floor: float = 1e-6,
    vol_mode: Literal["window_std", "ewma", "gjr_ewma"] = "window_std",
    ewma_span: int = 20,
    zero_drift_denorm: bool = False,
    sigma_train: float | None = None,
    gjr_params: GJRParams | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Stage 1 Selective RevIN [Драфт_отчета_v6.md | Section 3.3; 2308.04791v2.pdf | p. 5].

    Computes ``(mu, sigma)`` exclusively from ``x_endo[:, endo_ret_idx]``,
    standardizes the return channel as ``(r - mu) / sigma``, divides remaining
    endogenous volatility channels by ``sigma`` WITHOUT centering, and passes
    ``x_exo`` through completely untouched by per-window normalization.
    """
    if std_floor <= 0.0:
        raise ValueError("std_floor must be positive")
    if vol_mode not in ("window_std", "ewma", "gjr_ewma"):
        raise ValueError(
            f"Unsupported vol_mode {vol_mode!r}; expected 'window_std', 'ewma', or 'gjr_ewma'"
        )
    if int(ewma_span) < 1:
        raise ValueError("ewma_span must be >= 1")
    endo = np.asarray(x_endo, dtype=np.float64)
    exo = np.asarray(x_exo, dtype=np.float32)
    if endo.ndim != 2:
        raise ValueError(f"x_endo must be 2D [L, d_endo], got {endo.shape}")
    if exo.ndim != 2:
        raise ValueError(f"x_exo must be 2D [L, C_exo_num], got {exo.shape}")
    if endo.shape[0] != exo.shape[0]:
        raise ValueError(f"Lookback length mismatch: endo={endo.shape[0]} vs exo={exo.shape[0]}")
    if endo.shape[0] < 1:
        raise ValueError("Lookback length L must be >= 1")
    if not 0 <= int(endo_ret_idx) < endo.shape[1]:
        raise ValueError(f"endo_ret_idx {endo_ret_idx} out of bounds for d_endo={endo.shape[1]}")

    ret = endo[:, int(endo_ret_idx)]
    if vol_mode == "window_std":
        sigma_raw = float(np.std(ret, ddof=0))
    elif vol_mode == "ewma":
        alpha = 2.0 / (int(ewma_span) + 1.0)
        ewma_var = float(ret[0] * ret[0])
        for s in range(1, ret.shape[0]):
            ewma_var = (1.0 - alpha) * ewma_var + alpha * float(ret[s] * ret[s])
        sigma_raw = float(np.sqrt(max(ewma_var, 0.0)))
    else:
        sigma_raw, _, _, _ = compute_gjr_ewma_window_stats(
            ret,
            horizon=1,
            sigma_train=sigma_train,
            gjr_params=gjr_params if gjr_params is not None else GJRParams(),
            std_floor=std_floor,
        )
    sigma = float(max(sigma_raw, std_floor))

    endo_norm, denorm_mu = normalize_endo_with_sigma(
        endo,
        endo_ret_idx=int(endo_ret_idx),
        sigma=sigma,
        zero_drift_denorm=zero_drift_denorm,
    )
    exo_pass = np.array(exo, dtype=np.float32, copy=True)
    return endo_norm, exo_pass, denorm_mu, sigma
