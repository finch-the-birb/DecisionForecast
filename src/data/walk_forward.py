"""Expanding walk-forward folds with purge and embargo."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

EMBARGO_BARS = 14


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True)
class FoldWindows:
    fold: WalkForwardFold
    train_end_idx: np.ndarray
    val_end_idx: np.ndarray
    test_end_idx: np.ndarray


@dataclass(frozen=True)
class FourStageFoldWindows:
    """4-stage chronological split per fold: Train -> Val-1 -> Val-2 -> Test."""

    fold: WalkForwardFold
    train_end_idx: np.ndarray
    val1_end_idx: np.ndarray
    val2_end_idx: np.ndarray
    test_end_idx: np.ndarray


def _bounds(*stamps: str) -> tuple[pd.Timestamp, ...]:
    return tuple(pd.Timestamp(s).normalize() for s in stamps)


DEFAULT_FOLDS: tuple[WalkForwardFold, ...] = (
    WalkForwardFold(1, *_bounds("2015-01-01", "2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01", "2021-12-31")),
    WalkForwardFold(2, *_bounds("2015-01-01", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31")),
    WalkForwardFold(3, *_bounds("2015-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31")),
)


def purge_bars(horizon: int) -> int:
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return horizon - 1


def _calendar(dates: pd.Series | pd.DatetimeIndex | np.ndarray) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    idx = idx.normalize()
    if idx.hasnans or not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError("dates must be unique and strictly increasing")
    return idx


def _first_on_or_after(dates: pd.DatetimeIndex, stamp: pd.Timestamp) -> int:
    pos = int(dates.searchsorted(pd.Timestamp(stamp).normalize(), side="left"))
    if pos >= len(dates):
        raise ValueError(f"{pd.Timestamp(stamp).date()} is after the calendar")
    return pos


def _last_on_or_before(dates: pd.DatetimeIndex, stamp: pd.Timestamp) -> int:
    pos = int(dates.searchsorted(pd.Timestamp(stamp).normalize(), side="right")) - 1
    if pos < 0:
        raise ValueError(f"{pd.Timestamp(stamp).date()} is before the calendar")
    return pos


def _window_indices(*, first: int, last: int, horizon: int, n_dates: int) -> np.ndarray:
    last = min(last, n_dates - horizon)
    return np.zeros(0, dtype=np.int64) if last < first else np.arange(first, last + 1, dtype=np.int64)


def walk_forward_splits(
    dates: pd.Series | pd.DatetimeIndex | np.ndarray, *, horizon: int, embargo: int = EMBARGO_BARS,
    lookback: int = 0, folds: Sequence[WalkForwardFold] = DEFAULT_FOLDS,
) -> list[FoldWindows]:
    if horizon < 1 or embargo < 0 or int(lookback) < 0:
        raise ValueError("Invalid horizon, embargo, or lookback")
    cal, lb = _calendar(dates), int(lookback)
    out: list[FoldWindows] = []
    for f in folds:
        tr_o, va_o, te_o = _first_on_or_after(cal, f.train_start), _first_on_or_after(cal, f.val_start), _first_on_or_after(cal, f.test_start)
        va_l, te_l = _last_on_or_before(cal, f.val_end), _last_on_or_before(cal, f.test_end)
        if not (tr_o < va_o < te_o <= te_l):
            raise ValueError(f"fold {f.fold_id} boundaries are not increasing")
        tr_i = _window_indices(first=max(lb, tr_o), last=va_o - horizon - embargo, horizon=horizon, n_dates=len(cal))
        va_i = _window_indices(first=max(lb, va_o), last=min(te_o - horizon - embargo, va_l - horizon + 1), horizon=horizon, n_dates=len(cal))
        te_i = _window_indices(first=max(lb, te_o), last=te_l - horizon + 1, horizon=horizon, n_dates=len(cal))
        if tr_i.size == 0 or va_i.size == 0 or te_i.size == 0:
            raise ValueError(f"fold {f.fold_id} has an empty split")
        out.append(FoldWindows(fold=f, train_end_idx=tr_i, val_end_idx=va_i, test_end_idx=te_i))
    return out


def stage1_walk_forward_splits(
    dates: pd.Series | pd.DatetimeIndex | np.ndarray, *, horizon: int = 10, embargo: int = EMBARGO_BARS,
    lookback: int = 96, val1_fraction: float = 0.5, folds: Sequence[WalkForwardFold] = DEFAULT_FOLDS,
) -> list[FourStageFoldWindows]:
    """Return 4-stage (Train / Val-1 / Val-2 / Test) ``end_idx`` arrays per fold."""
    if horizon < 1 or embargo < 0 or int(lookback) < 0 or not (0.0 < float(val1_fraction) < 1.0):
        raise ValueError("Invalid horizon, embargo, lookback, or val1_fraction")
    cal, lb, frac = _calendar(dates), int(lookback), float(val1_fraction)
    out: list[FourStageFoldWindows] = []
    for f in folds:
        tr_o, va_o, te_o = _first_on_or_after(cal, f.train_start), _first_on_or_after(cal, f.val_start), _first_on_or_after(cal, f.test_start)
        va_l, te_l = _last_on_or_before(cal, f.val_end), _last_on_or_before(cal, f.test_end)
        if not (tr_o < va_o < te_o <= te_l):
            raise ValueError(f"fold {f.fold_id} boundaries are not increasing")
        v1_first = max(lb, va_o)
        v2_o = v1_first + int((min(va_l, te_o - 1) - v1_first + 1) * frac)
        tr_i = _window_indices(first=max(lb, tr_o), last=va_o - horizon - embargo, horizon=horizon, n_dates=len(cal))
        v1_i = _window_indices(first=v1_first, last=v2_o - horizon - embargo, horizon=horizon, n_dates=len(cal))
        v2_i = _window_indices(first=max(lb, v2_o), last=min(te_o - horizon - embargo, va_l - horizon + 1), horizon=horizon, n_dates=len(cal))
        te_i = _window_indices(first=max(lb, te_o), last=te_l - horizon + 1, horizon=horizon, n_dates=len(cal))
        if tr_i.size == 0 or v1_i.size == 0 or v2_i.size == 0 or te_i.size == 0:
            raise ValueError(f"fold {f.fold_id} has an empty split")
        out.append(FourStageFoldWindows(fold=f, train_end_idx=tr_i, val1_end_idx=v1_i, val2_end_idx=v2_i, test_end_idx=te_i))
    return out
