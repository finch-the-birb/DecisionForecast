"""Selective scaling: window RevIN for prices, fixed bounds, train-set robust scale.

Level columns keep a per-window mean and std. Oscillators and calendar cycles
are not divided by a local std. Stationary columns use the train-period median
and interquartile range, so a quiet stretch cannot explode.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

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


def selective_revin_stage1(
    x_endo: np.ndarray,
    x_exo: np.ndarray,
    *,
    endo_ret_idx: int = 0,
    std_floor: float = 1e-6,
    vol_mode: Literal["window_std", "ewma"] = "window_std",
    ewma_span: int = 20,
    zero_drift_denorm: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Stage 1 Selective RevIN [Драфт_отчета_v6.md | Section 3.3; 2308.04791v2.pdf | p. 5].

    Computes ``(mu, sigma)`` exclusively from ``x_endo[:, endo_ret_idx]``,
    standardizes the return channel as ``(r - mu) / sigma``, divides remaining
    endogenous volatility channels by ``sigma`` WITHOUT centering, and passes
    ``x_exo`` through completely untouched by per-window normalization.
    """
    if std_floor <= 0.0:
        raise ValueError("std_floor must be positive")
    if vol_mode not in ("window_std", "ewma"):
        raise ValueError(f"Unsupported vol_mode {vol_mode!r}; expected 'window_std' or 'ewma'")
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
    input_mu = float(np.mean(ret))
    if vol_mode == "window_std":
        sigma_raw = float(np.std(ret, ddof=0))
    else:
        alpha = 2.0 / (int(ewma_span) + 1.0)
        ewma_var = float(ret[0] * ret[0])
        for s in range(1, ret.shape[0]):
            ewma_var = (1.0 - alpha) * ewma_var + alpha * float(ret[s] * ret[s])
        sigma_raw = float(np.sqrt(max(ewma_var, 0.0)))
    sigma = float(max(sigma_raw, std_floor))

    endo_norm = np.empty_like(endo, dtype=np.float64)
    for col in range(endo.shape[1]):
        if col == int(endo_ret_idx):
            endo_norm[:, col] = (endo[:, col] - input_mu) / sigma
        else:
            # Volatility channels are strictly scaled without centering to preserve non-negativity
            endo_norm[:, col] = endo[:, col] / sigma

    denorm_mu = 0.0 if zero_drift_denorm else input_mu
    exo_pass = np.array(exo, dtype=np.float32, copy=True)
    return endo_norm.astype(np.float32), exo_pass, denorm_mu, sigma
