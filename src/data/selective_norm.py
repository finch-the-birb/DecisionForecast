"""Selective scaling: window RevIN for prices, fixed bounds, train-set robust scale.

Level columns keep a per-window mean and std. Oscillators and calendar cycles
are not divided by a local std. Stationary columns use the train-period median
and interquartile range, so a quiet stretch cannot explode.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

STD_FLOOR = 1e-8
IQR_FLOOR = 1e-8
HTQF_DEFAULT_A: float = 4.0
HAR_WINDOWS: tuple[int, ...] = (1, 2, 5, 22)
HAR_FEATURE_DIM: int = 16
_DEFAULT_STAGE1_QUANTILES: tuple[float, ...] = (
    0.005,
    0.01,
    0.015,
    0.025,
    0.035,
    0.05,
    0.075,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
    0.99,
)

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
    When ``sqrt_semivar=True``, ``downside_semivar*`` channels are mapped from
    variance units to volatility units via ``sign(x) * sqrt(|x|)`` before scaling.
    """

    def __init__(
        self,
        *,
        iqr_floor: float = IQR_FLOOR,
        clip_value: float | None = 10.0,
        sqrt_semivar: bool = True,
    ) -> None:
        if iqr_floor <= 0.0:
            raise ValueError("iqr_floor must be positive")
        if clip_value is not None and not (clip_value > 0.0):
            raise ValueError("clip_value must be positive or None")
        self.iqr_floor = float(iqr_floor)
        self.clip_value: float | None = float(clip_value) if clip_value is not None else None
        self.sqrt_semivar: bool = bool(sqrt_semivar)
        self.names_: tuple[str, ...] = ()
        self.roles_: tuple[str, ...] = ()
        self.stat_idx_: list[int] = []
        self.semivar_idx_: list[int] = []
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self._fitted = False

    def fit(
        self,
        values: np.ndarray,
        names: Sequence[str],
        train_mask: np.ndarray,
        *,
        is_tradable: np.ndarray | None = None,
    ) -> RobustExoScaler:
        """Fit robust median/IQR statistics strictly on ``train_mask`` (and ``is_tradable``) rows."""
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
            if is_tradable is not None:
                trad_mask = np.asarray(is_tradable, dtype=bool)
                if trad_mask.shape != (arr.shape[0],):
                    raise ValueError(
                        f"Expected is_tradable ({arr.shape[0]},), got {trad_mask.shape}"
                    )
                train_rows = arr[mask & trad_mask]
            else:
                train_rows = arr[mask]
        else:
            if mask.shape == (arr.shape[0],):
                mask_2d = np.broadcast_to(mask[:, None], arr.shape[:2])
            elif mask.shape == arr.shape[:2]:
                mask_2d = mask
            else:
                raise ValueError(
                    f"Expected train_mask {arr.shape[:1]} or {arr.shape[:2]}, got {mask.shape}"
                )
            if is_tradable is not None:
                trad_mask = np.asarray(is_tradable, dtype=bool)
                if trad_mask.shape != arr.shape[:2]:
                    raise ValueError(
                        f"Expected is_tradable {arr.shape[:2]}, got {trad_mask.shape}"
                    )
                eff_mask = mask_2d & trad_mask
                train_rows = arr[eff_mask]
            elif mask.shape == (arr.shape[0],):
                train_rows = arr[mask].reshape(-1, n_cols)
            else:
                train_rows = arr[mask_2d]

        if train_rows.shape[0] < 1:
            raise ValueError("RobustExoScaler.fit requires at least one train sample")

        semivar_idx = (
            [i for i, name in enumerate(name_tuple) if name.startswith("downside_semivar")]
            if self.sqrt_semivar
            else []
        )
        if semivar_idx:
            train_rows = train_rows.copy()
            with np.errstate(invalid="ignore"):
                sem_vals = train_rows[:, semivar_idx]
                train_rows[:, semivar_idx] = np.sign(sem_vals) * np.sqrt(np.abs(sem_vals))

        roles = tuple(feature_role(name) for name in name_tuple)
        stat_idx = [i for i, r in enumerate(roles) if r not in ("rsi", "pctb", "bounded", "calendar")]

        self.names_ = name_tuple
        self.roles_ = roles
        self.stat_idx_ = stat_idx
        self.semivar_idx_ = semivar_idx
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

        if self.sqrt_semivar and self.semivar_idx_:
            with np.errstate(invalid="ignore"):
                sem_vals = arr[..., self.semivar_idx_]
                arr[..., self.semivar_idx_] = np.sign(sem_vals) * np.sqrt(np.abs(sem_vals))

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


def _clean_returns_1d(returns_1d: np.ndarray) -> np.ndarray:
    """Return finite 1D float64 returns."""
    arr = np.asarray(returns_1d, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def _validate_quantiles_array(quantiles: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate 1D quantile grid strictly inside (0, 1)."""
    taus = np.asarray(quantiles, dtype=np.float64)
    if taus.ndim != 1 or taus.shape[0] < 1:
        raise ValueError(f"quantiles must be a non-empty 1D sequence, got shape {taus.shape}")
    if not np.isfinite(taus).all() or not ((taus > 0.0) & (taus < 1.0)).all():
        raise ValueError("All quantiles must be finite and strictly in (0, 1)")
    return taus


def _htqf_basis_from_z(z: np.ndarray, u: float, v: float, a: float) -> np.ndarray:
    """Evaluate normalized Yan (2018) HTQF basis from standard normal quantiles ``z``."""
    pos_term = np.exp(np.clip(float(u) * z / float(a), -50.0, 50.0)) + 1.0
    neg_term = np.exp(np.clip(-float(v) * z / float(a), -50.0, 50.0)) + 1.0
    return 0.25 * z * pos_term * neg_term


def htqf_basis_numpy(
    taus: np.ndarray | Sequence[float],
    u: float,
    v: float,
    *,
    a: float = HTQF_DEFAULT_A,
) -> np.ndarray:
    """Compute Yan (2018) Eqs. (6)-(9) HTQF basis normalized so (u=0, v=0) equals norm.ppf(taus)."""
    if not np.isfinite(a) or float(a) <= 0.0:
        raise ValueError(f"a must be finite and positive, got {a}")
    taus_arr = np.asarray(taus, dtype=np.float64)
    if not np.isfinite(taus_arr).all() or not ((taus_arr > 0.0) & (taus_arr < 1.0)).all():
        raise ValueError("All taus must be finite and strictly in (0, 1)")
    z = np.asarray(stats.norm.ppf(taus_arr), dtype=np.float64)
    return _htqf_basis_from_z(z, float(u), float(v), float(a))


def _trapezoidal_quantile_weights(taus: np.ndarray) -> np.ndarray:
    """Compute trapezoidal cell weights on [0, 1] summing to 1.0 for sorted ``taus``."""
    q_len = taus.shape[0]
    if q_len == 1:
        return np.ones(1, dtype=np.float64)
    if not np.all(np.diff(taus) > 0.0):
        raise ValueError("taus must be strictly increasing for trapezoidal weighting")
    w = np.empty(q_len, dtype=np.float64)
    w[0] = taus[0] + 0.5 * (taus[1] - taus[0])
    if q_len > 2:
        w[1:-1] = 0.5 * (taus[2:] - taus[:-2])
    w[-1] = (1.0 - taus[-1]) + 0.5 * (taus[-1] - taus[-2])
    return np.maximum(w, 0.0)


def fit_htqf_params_to_quantiles(
    z_target: np.ndarray,
    taus: Sequence[float] | np.ndarray = _DEFAULT_STAGE1_QUANTILES,
    *,
    a: float = HTQF_DEFAULT_A,
) -> tuple[float, float, float, float]:
    """Fit ``(m, s, u, v)`` via L-BFGS-B minimizing trapezoidal-weighted squared quantile error."""
    if not np.isfinite(a) or float(a) <= 0.0:
        raise ValueError(f"a must be finite and positive, got {a}")
    taus_arr = _validate_quantiles_array(taus)
    z_arr = np.asarray(z_target, dtype=np.float64)
    if z_arr.shape != taus_arr.shape:
        raise ValueError(
            f"z_target shape {z_arr.shape} must match taus shape {taus_arr.shape}"
        )
    w_trapz = _trapezoidal_quantile_weights(taus_arr)
    fallback = (0.0, 1.0, 0.0, 0.0)
    if not np.isfinite(z_arr).all():
        return fallback

    z_norm = np.asarray(stats.norm.ppf(taus_arr), dtype=np.float64)
    a_val = float(a)

    def _loss(theta: np.ndarray) -> float:
        m_val, s_val, u_val, v_val = (
            float(theta[0]),
            float(theta[1]),
            float(theta[2]),
            float(theta[3]),
        )
        pred = m_val + s_val * _htqf_basis_from_z(z_norm, u_val, v_val, a_val)
        diff = pred - z_arr
        return float(np.sum(w_trapz * diff * diff))

    bounds = [(-1.5, 1.5), (0.15, 2.0), (0.0, 2.5), (0.0, 2.5)]
    base_loss = _loss(np.array(fallback, dtype=np.float64))
    res = minimize(
        _loss,
        x0=np.array([0.0, 1.0, 0.1, 0.1], dtype=np.float64),
        method="L-BFGS-B",
        bounds=bounds,
    )
    cand = (
        float(np.clip(res.x[0], -1.5, 1.5)),
        float(np.clip(res.x[1], 0.15, 2.0)),
        float(np.clip(res.x[2], 0.0, 2.5)),
        float(np.clip(res.x[3], 0.0, 2.5)),
    )
    if not np.isfinite(cand).all():
        return fallback
    cand_loss = _loss(np.array(cand, dtype=np.float64))
    if not np.isfinite(cand_loss) or cand_loss > base_loss:
        return fallback
    return cand


@dataclass(frozen=True)
class FrozenGJRAnchorPanel:
    """Precomputed causal GJR(1,1) anchor forecasts, exact Skew-t quantiles, and HTQF tail params."""

    anchor_mu: np.ndarray  # [T_dates, N, H], float32
    anchor_sigma: np.ndarray  # [T_dates, N, H], float32
    anchor_gjr_sigma: np.ndarray  # [T_dates, N, H], float32
    anchor_u_init: np.ndarray  # [N], float32
    anchor_v_init: np.ndarray  # [N], float32
    sigma_train_per_ticker: np.ndarray  # [N], float64
    anchor_gjr_mu: np.ndarray | None = None  # [T_dates, N, H], float32
    anchor_z_q: np.ndarray | None = None  # [N, Q], float32


def _filter_and_forecast_gjr_ticker(
    returns_k: np.ndarray,
    tradable_k: np.ndarray,
    *,
    mu_k: float,
    omega_k: float,
    alpha_k: float,
    gamma_k: float,
    beta_k: float,
    v_init: float,
    m_k: float,
    s_k: float,
    horizon: int,
    floor_var: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run causal GJR(1,1) recursion and exact analytic H-step anchor forecasts for one ticker."""
    t_len = returns_k.shape[0]
    anchor_mu_k = np.empty((t_len, horizon), dtype=np.float32)
    anchor_sigma_k = np.empty((t_len, horizon), dtype=np.float32)
    anchor_gjr_k = np.empty((t_len, horizon), dtype=np.float32)
    anchor_gjr_mu_k = np.empty((t_len, horizon), dtype=np.float32)

    pers_k = alpha_k + 0.5 * gamma_k + beta_k
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)
    mu_cum = h_steps * mu_k
    anchor_gjr_mu_k[:] = mu_cum.astype(np.float32)[None, :]
    v_curr = max(float(v_init), floor_var)
    v_steps = np.empty(horizon, dtype=np.float64)

    for t in range(t_len):
        if tradable_k[t] and np.isfinite(returns_k[t]):
            eps_t = float(returns_k[t]) - mu_k
            neg_t = 1.0 if eps_t < 0.0 else 0.0
            v_curr = max(
                omega_k + (alpha_k + gamma_k * neg_t) * (eps_t * eps_t) + beta_k * v_curr,
                floor_var,
            )
        v_steps[0] = v_curr
        for j in range(1, horizon):
            v_steps[j] = max(omega_k + pers_k * v_steps[j - 1], floor_var)

        sigma_cum = np.sqrt(np.cumsum(v_steps))
        anchor_mu_k[t] = (mu_cum + m_k * sigma_cum).astype(np.float32)
        anchor_sigma_k[t] = (s_k * sigma_cum).astype(np.float32)
        anchor_gjr_k[t] = sigma_cum.astype(np.float32)

    return anchor_mu_k, anchor_sigma_k, anchor_gjr_k, anchor_gjr_mu_k


def precompute_frozen_gjr_anchor_panel(
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    train_mask: np.ndarray,
    *,
    horizon: int = 10,
    quantiles: Sequence[float] = _DEFAULT_STAGE1_QUANTILES,
    min_history: int = 60,
    htqf_a: float = HTQF_DEFAULT_A,
    std_floor: float = 1e-6,
    endo_ret_idx: int = 0,
) -> FrozenGJRAnchorPanel:
    """Fit train-frozen GJR(1,1)-Skew-t + HTQF per ticker and filter causally over [0, T_dates)."""
    from arch import arch_model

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
    mask_raw = np.asarray(train_mask, dtype=bool)
    if mask_raw.shape == (t_len,):
        mask_2d = np.broadcast_to(mask_raw[:, None], (t_len, n_tickers))
    elif mask_raw.shape == (t_len, n_tickers):
        mask_2d = mask_raw
    else:
        raise ValueError(
            f"train_mask must have shape ({t_len},) or ({t_len}, {n_tickers}), got {mask_raw.shape}"
        )
    if int(mask_2d.sum()) < 1:
        raise ValueError("train_mask must contain at least one True entry")
    if int(horizon) < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if int(min_history) < 1:
        raise ValueError(f"min_history must be >= 1, got {min_history}")
    if not np.isfinite(htqf_a) or float(htqf_a) <= 0.0:
        raise ValueError(f"htqf_a must be finite and positive, got {htqf_a}")
    if not np.isfinite(std_floor) or float(std_floor) <= 0.0:
        raise ValueError(f"std_floor must be finite and positive, got {std_floor}")

    taus_arr = _validate_quantiles_array(quantiles)
    if taus_arr.shape[0] > 1 and not bool(np.all(np.diff(taus_arr) > 0.0)):
        raise ValueError("quantiles must be strictly increasing")
    z_norm_f32 = np.asarray(stats.norm.ppf(taus_arr), dtype=np.float64).astype(np.float32)
    q_len = int(taus_arr.shape[0])
    floor = float(std_floor)
    floor_var = floor * floor
    h_int = int(horizon)
    returns_panel = np.asarray(endo_arr[:, :, ret_idx], dtype=np.float64)

    # First pass: train-only per-ticker unconditional volatility (strictly within train_mask).
    raw_stds = np.full(n_tickers, np.nan, dtype=np.float64)
    valid_stds: list[float] = []
    train_returns_list: list[np.ndarray] = []
    for k in range(n_tickers):
        r_tr = _clean_returns_1d(returns_panel[:, k][mask_2d[:, k] & tradable_arr[:, k]])
        train_returns_list.append(r_tr)
        if r_tr.size >= 2:
            s_k = float(np.std(r_tr, ddof=0))
            if np.isfinite(s_k):
                raw_stds[k] = s_k
                if s_k > 0.0:
                    valid_stds.append(s_k)

    fallback_std = float(np.median(valid_stds)) if valid_stds else 0.015
    sigma_train = np.where(np.isfinite(raw_stds), raw_stds, fallback_std)
    sigma_train = np.maximum(sigma_train, floor).astype(np.float64)

    anchor_mu = np.empty((t_len, n_tickers, h_int), dtype=np.float32)
    anchor_sigma = np.empty((t_len, n_tickers, h_int), dtype=np.float32)
    anchor_gjr_sigma = np.empty((t_len, n_tickers, h_int), dtype=np.float32)
    anchor_gjr_mu = np.empty((t_len, n_tickers, h_int), dtype=np.float32)
    anchor_u_init = np.zeros(n_tickers, dtype=np.float32)
    anchor_v_init = np.zeros(n_tickers, dtype=np.float32)
    anchor_z_q = np.empty((n_tickers, q_len), dtype=np.float32)

    default_gjr = GJRParams()
    default_pers = default_gjr.persistence

    for k in range(n_tickers):
        r_train = train_returns_list[k]
        mu_fb = float(np.mean(r_train)) if r_train.size > 0 else 0.0
        if not np.isfinite(mu_fb):
            mu_fb = 0.0
        var_fb = (
            max(float(np.var(r_train, ddof=0)), floor_var)
            if r_train.size > 0
            else max(float(sigma_train[k] ** 2), floor_var)
        )
        omega_fb = max((1.0 - default_pers) * var_fb, 0.0)

        fit_params: tuple[float, float, float, float, float, float, float, float, float, float] | None = None
        z_q_k: np.ndarray = z_norm_f32
        if r_train.size >= int(min_history) and not np.allclose(r_train, r_train[0]):
            std_r = float(np.std(r_train, ddof=0))
            if np.isfinite(std_r) and std_r >= 1e-8:
                try:
                    am = arch_model(
                        r_train * 100.0,
                        mean="Constant",
                        vol="GARCH",
                        p=1,
                        o=1,
                        q=1,
                        dist="skewt",
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res_tr = am.fit(disp="off", show_warning=False)

                    mu_k = float(res_tr.params["mu"]) / 100.0
                    omega_k = float(res_tr.params["omega"]) / 10000.0
                    alpha_k = float(res_tr.params["alpha[1]"])
                    gamma_k = float(res_tr.params["gamma[1]"])
                    beta_k = float(res_tr.params["beta[1]"])
                    eta = float(res_tr.params["eta"])
                    lam = float(res_tr.params["lambda"])
                    z_q = np.asarray(
                        am.distribution.ppf(taus_arr.tolist(), [eta, lam]), dtype=np.float64
                    )
                    resids_tr = r_train - mu_k
                    tau_bc = min(75, int(resids_tr.shape[0]))
                    if tau_bc > 0:
                        w_bc = 0.94 ** np.arange(tau_bc, dtype=np.float64)
                        w_bc /= float(np.sum(w_bc))
                        backcast_k = float(np.sum((resids_tr[:tau_bc] ** 2) * w_bc))
                        pers_init = alpha_k + 0.5 * gamma_k + beta_k
                        v_init = max(omega_k + pers_init * backcast_k, floor_var)
                    else:
                        v_init = var_fb
                    scalars = (mu_k, omega_k, alpha_k, gamma_k, beta_k, eta, lam, v_init)
                    if (
                        np.isfinite(scalars).all()
                        and np.isfinite(z_q).all()
                        and omega_k >= -1e-8
                        and alpha_k >= -1e-6
                        and beta_k >= -1e-6
                        and (alpha_k + min(gamma_k, 0.0)) >= -1e-5
                    ):
                        m_k, s_k, u_k, v_k = fit_htqf_params_to_quantiles(
                            z_q, taus_arr, a=float(htqf_a)
                        )
                        z_q_k = np.sort(z_q).astype(np.float32)
                        fit_params = (
                            mu_k,
                            omega_k,
                            alpha_k,
                            gamma_k,
                            beta_k,
                            v_init,
                            m_k,
                            s_k,
                            u_k,
                            v_k,
                        )
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
                    fit_params = None

        if fit_params is None:
            mu_k = mu_fb
            omega_k = omega_fb
            alpha_k = default_gjr.alpha_arch
            gamma_k = default_gjr.gamma_lev
            beta_k = default_gjr.beta_garch
            v_init = var_fb
            m_k, s_k, u_k, v_k = 0.0, 1.0, 0.0, 0.0
            z_q_k = z_norm_f32
        else:
            (
                mu_k,
                omega_k,
                alpha_k,
                gamma_k,
                beta_k,
                v_init,
                m_k,
                s_k,
                u_k,
                v_k,
            ) = fit_params

        mu_arr_k, sig_arr_k, gjr_arr_k, gjr_mu_arr_k = _filter_and_forecast_gjr_ticker(
            returns_panel[:, k],
            tradable_arr[:, k],
            mu_k=mu_k,
            omega_k=omega_k,
            alpha_k=alpha_k,
            gamma_k=gamma_k,
            beta_k=beta_k,
            v_init=v_init,
            m_k=m_k,
            s_k=s_k,
            horizon=h_int,
            floor_var=floor_var,
        )
        anchor_mu[:, k, :] = mu_arr_k
        anchor_sigma[:, k, :] = sig_arr_k
        anchor_gjr_sigma[:, k, :] = gjr_arr_k
        anchor_gjr_mu[:, k, :] = gjr_mu_arr_k
        anchor_u_init[k] = np.float32(u_k)
        anchor_v_init[k] = np.float32(v_k)
        anchor_z_q[k] = z_q_k

    return FrozenGJRAnchorPanel(
        anchor_mu=anchor_mu,
        anchor_sigma=anchor_sigma,
        anchor_gjr_sigma=anchor_gjr_sigma,
        anchor_u_init=anchor_u_init,
        anchor_v_init=anchor_v_init,
        sigma_train_per_ticker=sigma_train,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_z_q=anchor_z_q,
    )


def compute_har_range_vol_panel(
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    sigma_train_per_ticker: np.ndarray,
    *,
    windows: tuple[int, ...] = HAR_WINDOWS,
    clip_max: float = 10.0,
    std_floor: float = 1e-6,
    endo_ret_idx: int = 0,
) -> np.ndarray:
    """Compute causal HAR multi-scale range-volatility features ``[T_dates, N, 4 * len(windows)]``."""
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
    sigma_arr = np.asarray(sigma_train_per_ticker, dtype=np.float64)
    if sigma_arr.shape != (n_tickers,):
        raise ValueError(
            f"sigma_train_per_ticker must have shape ({n_tickers},), got {sigma_arr.shape}"
        )
    if not np.isfinite(sigma_arr).all() or not (sigma_arr > 0.0).all():
        raise ValueError("sigma_train_per_ticker must contain strictly finite positive values")
    if not windows or any(int(w) < 1 for w in windows):
        raise ValueError(f"windows must be a non-empty tuple of ints >= 1, got {windows}")
    if not np.isfinite(clip_max) or float(clip_max) <= 0.0:
        raise ValueError(f"clip_max must be finite and positive, got {clip_max}")
    if not np.isfinite(std_floor) or float(std_floor) <= 0.0:
        raise ValueError(f"std_floor must be finite and positive, got {std_floor}")

    endo_f64 = np.asarray(endo_arr, dtype=np.float64)
    log_ret = endo_f64[:, :, ret_idx]
    parkinson = endo_f64[:, :, 1] if d_endo > 1 else np.abs(log_ret)
    gk = endo_f64[:, :, 2] if d_endo > 2 else parkinson

    channels = np.stack(
        [gk, parkinson, np.abs(log_ret), np.maximum(-log_ret, 0.0)],
        axis=-1,
    )  # [T, N, 4]
    valid = tradable_arr[:, :, None] & np.isfinite(channels)
    clean = np.where(valid, channels, 0.0)
    denom = valid.astype(np.float64)
    sigma_norm = np.maximum(sigma_arr, float(std_floor))[None, :, None]
    clip_hi = float(clip_max)

    blocks: list[np.ndarray] = []
    for w_raw in windows:
        w = int(w_raw)
        if w == 1:
            roll_mean = clean
        else:
            pad_num = np.pad(clean, ((w - 1, 0), (0, 0), (0, 0)), mode="constant")
            pad_den = np.pad(denom, ((w - 1, 0), (0, 0), (0, 0)), mode="constant")
            win_num = np.lib.stride_tricks.sliding_window_view(pad_num, w, axis=0).sum(axis=-1)
            win_den = np.lib.stride_tricks.sliding_window_view(pad_den, w, axis=0).sum(axis=-1)
            roll_mean = np.where(win_den > 0.0, win_num / np.maximum(win_den, 1.0), 0.0)
        normed = np.clip(roll_mean / sigma_norm, 0.0, clip_hi)
        blocks.append(normed)

    out = np.concatenate(blocks, axis=-1)
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_stationary_har_features_panel(
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray,
    *,
    clip_val: float = 6.0,
    std_floor: float = 1e-6,
    endo_ret_idx: int = 0,
) -> np.ndarray:
    """Compute strictly causal, scale-invariant 16D multi-scale HAR log-ratio features.

    Grounded in Reisenhofer et al. (2022) HARNet Eqs. (15)-(20) and Ye et al. (2026)
    RG-ResMoE cross-sectional volatility regime ratios. Returns ``[T_dates, N, 16]``
    ``float32`` clipped to ``[-clip_val, clip_val]``.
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
    if not np.isfinite(clip_val) or float(clip_val) <= 0.0:
        raise ValueError(f"clip_val must be finite and positive, got {clip_val}")
    if not np.isfinite(std_floor) or float(std_floor) <= 0.0:
        raise ValueError(f"std_floor must be finite and positive, got {std_floor}")

    floor = float(std_floor)
    clip_hi = float(clip_val)

    endo_f64 = np.asarray(endo_arr, dtype=np.float64)
    log_ret = endo_f64[:, :, ret_idx]
    park_raw = endo_f64[:, :, 1] if d_endo > 1 else np.abs(log_ret)
    gk_raw = endo_f64[:, :, 2] if d_endo > 2 else park_raw

    valid_bar = (
        tradable_arr
        & np.isfinite(log_ret)
        & np.isfinite(park_raw)
        & np.isfinite(gk_raw)
    )
    safe_ret = np.where(valid_bar, log_ret, 0.0)
    safe_park = np.where(valid_bar, park_raw, 0.0)
    safe_gk = np.where(valid_bar, gk_raw, 0.0)

    clean = np.stack(
        [
            np.maximum(safe_gk, 0.0),
            np.maximum(safe_park, 0.0),
            np.abs(safe_ret),
            np.maximum(-safe_ret, 0.0),
            np.maximum(safe_ret, 0.0),
        ],
        axis=-1,
    )  # [T, N, 5]
    denom = valid_bar.astype(np.float64)[:, :, None]  # [T, N, 1]

    gk_win: dict[int, np.ndarray] = {}
    park_win: dict[int, np.ndarray] = {}
    abs_win: dict[int, np.ndarray] = {}
    neg_win: dict[int, np.ndarray] = {}
    pos_win: dict[int, np.ndarray] = {}

    for w in HAR_WINDOWS:
        if w == 1:
            roll_mean = clean
        else:
            pad_num = np.pad(clean, ((w - 1, 0), (0, 0), (0, 0)), mode="constant")
            pad_den = np.pad(denom, ((w - 1, 0), (0, 0), (0, 0)), mode="constant")
            win_num = np.lib.stride_tricks.sliding_window_view(pad_num, w, axis=0).sum(axis=-1)
            win_den = np.lib.stride_tricks.sliding_window_view(pad_den, w, axis=0).sum(axis=-1)
            roll_mean = np.where(win_den > 0.0, win_num / np.maximum(win_den, 1.0), 0.0)

        gk_win[w] = np.maximum(roll_mean[:, :, 0], floor)
        park_win[w] = np.maximum(roll_mean[:, :, 1], floor)
        abs_win[w] = np.maximum(roll_mean[:, :, 2], 0.0)
        neg_win[w] = np.maximum(roll_mean[:, :, 3], 0.0)
        pos_win[w] = np.maximum(roll_mean[:, :, 4], 0.0)

    feats = np.stack(
        [
            np.log(gk_win[1] / gk_win[22]),
            np.log(gk_win[2] / gk_win[22]),
            np.log(gk_win[5] / gk_win[22]),
            np.log(gk_win[1] / gk_win[5]),
            np.log(park_win[1] / park_win[22]),
            np.log(park_win[2] / park_win[22]),
            np.log(park_win[5] / park_win[22]),
            np.log(park_win[1] / park_win[5]),
            np.log((abs_win[1] + floor) / gk_win[22]),
            np.log((abs_win[5] + floor) / gk_win[22]),
            np.log((abs_win[22] + floor) / gk_win[22]),
            np.log(gk_win[1] / park_win[1]),
            np.log(gk_win[5] / park_win[5]),
            (neg_win[1] - pos_win[1]) / gk_win[22],
            (neg_win[5] - pos_win[5]) / gk_win[22],
            (neg_win[22] - pos_win[22]) / gk_win[22],
        ],
        axis=-1,
    )
    assert feats.shape == (t_len, n_tickers, HAR_FEATURE_DIM)
    out = np.clip(feats, -clip_hi, clip_hi)
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_causal_prefix_vol_panel(
    endo_panel: np.ndarray,
    is_tradable_panel: np.ndarray | None = None,
    *,
    mode: Literal["ewma_full", "pdv_asym"] = "ewma_full",
    ewma_span: int = 20,
    std_floor: float = 1e-6,
    endo_ret_idx: int = 0,
    asym_w0: float = 0.70,
    asym_w_neg: float = 0.60,
) -> np.ndarray:
    """Compute strictly causal full-history prefix volatility ``[T, N]`` (``float64``).

    Grounded in:
    - [models/probabilistic_finance/Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)]
    - [models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | pp. 9-10 | Eqs. (12)-(13)]

    Computes ``sigma_{t, k} = max(sqrt(v_hat_{t, k}), std_floor)`` over ``t = 0 .. T - 1``
    with ``alpha = 2 / (ewma_span + 1)``. Before a ticker's first valid (tradable and finite)
    bar, outputs ``std_floor``. Non-tradable or non-finite bars carry forward ``v_hat_{t-1, k}``
    without updating on synthetic zeros.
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

    if is_tradable_panel is None:
        tradable_arr = np.ones((t_len, n_tickers), dtype=bool)
    else:
        tradable_arr = np.asarray(is_tradable_panel, dtype=bool)
        if tradable_arr.shape != (t_len, n_tickers):
            raise ValueError(
                f"is_tradable_panel must have shape ({t_len}, {n_tickers}), got {tradable_arr.shape}"
            )

    if mode not in ("ewma_full", "pdv_asym"):
        raise ValueError(f"mode must be 'ewma_full' or 'pdv_asym', got {mode!r}")
    span = int(ewma_span)
    if span < 1:
        raise ValueError(f"ewma_span must be >= 1, got {ewma_span}")
    floor = float(std_floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"std_floor must be finite and positive, got {std_floor}")
    w0 = float(asym_w0)
    if not np.isfinite(w0) or w0 <= 0.0:
        raise ValueError(f"asym_w0 must be finite and positive, got {asym_w0}")
    w_neg = float(asym_w_neg)
    if not np.isfinite(w_neg) or w_neg < 0.0:
        raise ValueError(f"asym_w_neg must be finite and >= 0.0, got {asym_w_neg}")

    alpha = 2.0 / (float(span) + 1.0)
    one_minus_alpha = 1.0 - alpha

    returns = np.asarray(endo_arr[:, :, ret_idx], dtype=np.float64)
    valid = tradable_arr & np.isfinite(returns)

    initialized = np.zeros(n_tickers, dtype=bool)
    v_curr = np.zeros(n_tickers, dtype=np.float64)
    out = np.full((t_len, n_tickers), floor, dtype=np.float64)

    for t in range(t_len):
        v_mask = valid[t]
        if v_mask.any():
            r_t = np.where(v_mask, returns[t], 0.0)
            r_sq = r_t * r_t
            if mode == "pdv_asym":
                r_sq = (w0 + w_neg * (r_t < 0.0)) * r_sq
            first_mask = v_mask & (~initialized)
            update_mask = v_mask & initialized
            v_curr = np.where(
                first_mask,
                r_sq,
                np.where(update_mask, one_minus_alpha * v_curr + alpha * r_sq, v_curr),
            )
            initialized = initialized | first_mask
        out[t] = np.where(
            initialized,
            np.maximum(np.sqrt(np.maximum(v_curr, 0.0)), floor),
            floor,
        )

    assert out.shape == (t_len, n_tickers)
    return np.ascontiguousarray(out, dtype=np.float64)
