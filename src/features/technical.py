"""Causal OHLCV technical indicators and window-level RevIN helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.lib.stride_tricks import sliding_window_view

WINDOWS: tuple[int, ...] = (3, 5, 10, 20, 40, 60)
RETURN_LAGS: tuple[int, ...] = (1, 2, 3, 5, 10, 20, 60)
EPS: float = 1e-8
REVIN_STD_FLOOR: float = 1e-8
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9


def revin_window(values: np.ndarray, *, std_floor: float = REVIN_STD_FLOOR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if std_floor <= 0.0:
        raise ValueError("std_floor must be positive")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or not np.isfinite(arr).all():
        raise ValueError(f"revin_window requires a finite 2D [T>=1, F] array, got {arr.shape}")
    mean, std = arr.mean(axis=0), np.where((s := arr.std(axis=0)) < std_floor, 1.0, s)
    return (arr - mean) / std, mean, std


def revin_causal_rows(values: np.ndarray, lookback: int, *, std_floor: float = REVIN_STD_FLOOR) -> np.ndarray:
    if std_floor <= 0.0 or lookback < 1:
        raise ValueError("std_floor must be > 0 and lookback >= 1")
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"revin_causal_rows expected 2D [T, F], got {arr.shape}")
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if arr.shape[0] < lookback:
        return out
    view = sliding_window_view(arr, lookback, axis=0)
    finite = np.isfinite(view).all(axis=(1, 2))
    mean, std = view.mean(axis=2), np.where((s := view.std(axis=2)) < std_floor, 1.0, s)
    out[lookback - 1 :][finite] = ((view[:, :, -1] - mean) / std)[finite]
    return out


def base_feature_names(windows: Sequence[int] = WINDOWS, return_lags: Sequence[int] = RETURN_LAGS) -> list[str]:
    wt, rt = tuple(int(w) for w in windows), tuple(int(k) for k in return_lags)
    return [*(f"log_ret_k{k}" for k in rt), "intraday_ret", "body_range", *(f"parkinson_n{n}" for n in wt), *(f"gk_n{n}" for n in wt), *(f"natr_n{n}" for n in wt), *(f"rsi_n{n}" for n in wt), "macd_hist_norm", *(f"bb_pctb_n{n}" for n in wt), *(f"bb_width_n{n}" for n in wt), *(f"vwap_spread_n{n}" for n in wt), *(f"volume_z_n{n}" for n in wt), *(f"obv_z_n{n}" for n in wt)]


technical_feature_names = base_feature_names


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span, ignore_na=False).mean()


def compute_technical_features(frame: pd.DataFrame, *, windows: Sequence[int] = WINDOWS, return_lags: Sequence[int] = RETURN_LAGS, eps: float = EPS) -> pd.DataFrame:
    if eps <= 0.0 or any(int(w) < 2 for w in windows) or any(int(k) < 1 for k in return_lags):
        raise ValueError("Invalid eps, windows, or return_lags")
    col_map = {str(c).strip().lower(): c for c in frame.columns}
    req = ("open", "high", "low", "close", "volume")
    if any(c not in col_map for c in req):
        raise KeyError(f"missing OHLCV columns: {[c for c in req if c not in col_map]}")
    ohlcv = frame.loc[:, [col_map[c] for c in req]].astype(np.float64)
    ohlcv.columns = list(req)
    if not np.isfinite(ohlcv.to_numpy()).all() or (ohlcv.iloc[:, :4] <= 0.0).any().any() or (ohlcv["volume"] < 0.0).any():
        raise ValueError("OHLCV must be finite with positive prices and non-negative volume")

    o, h, lo, c, v, idx = ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv["volume"], ohlcv.index
    lc = pd.Series(np.log(c.to_numpy(dtype=np.float64)), index=idx)
    hl, co = np.log(h.to_numpy() / lo.to_numpy()), np.log(c.to_numpy() / o.to_numpy())
    pk_b, gk_b = pd.Series(hl**2 / (4.0 * np.log(2.0)), index=idx), pd.Series(0.5 * hl**2 - (2.0 * np.log(2.0) - 1.0) * co**2, index=idx)
    tr = pd.concat([h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1, skipna=True)
    d = c.diff()
    up, dn, macd, typ_v = d.clip(lower=0.0), (-d).clip(lower=0.0), _ema(c, MACD_FAST) - _ema(c, MACD_SLOW), ((h + lo + c) / 3.0) * v
    obv_dir = np.sign(c.diff().to_numpy(dtype=np.float64))
    obv_dir[0] = 0.0
    obv = pd.Series(np.cumsum(v.to_numpy(dtype=np.float64) * obv_dir), index=idx, dtype=np.float64)

    cols: dict[str, pd.Series] = {f"log_ret_k{int(k)}": lc - lc.shift(int(k)) for k in return_lags}
    cols["intraday_ret"], cols["body_range"], cols["macd_hist_norm"] = (c - o) / o, (c - o).abs() / (h - lo + eps), (macd - _ema(macd, MACD_SIGNAL)) / c
    for raw_w in windows:
        w = int(raw_w)
        r = {"window": w, "min_periods": w, "center": False}
        cols[f"parkinson_n{w}"], cols[f"gk_n{w}"], cols[f"natr_n{w}"] = pk_b.rolling(**r).mean().clip(lower=0.0).pow(0.5), gk_b.rolling(**r).mean().clip(lower=0.0).pow(0.5), tr.rolling(**r).mean() / c * 100.0
        cols[f"rsi_n{w}"] = 100.0 - 100.0 / (1.0 + _ema(up, w) / (_ema(dn, w) + eps))
        cm, cs, v_sum = c.rolling(**r).mean(), c.rolling(**r).std(ddof=0), v.rolling(**r).sum()
        cols[f"bb_pctb_n{w}"], cols[f"bb_width_n{w}"] = (c - (cm - 2.0 * cs)) / (4.0 * cs + eps), (4.0 * cs) / cm
        vwap = typ_v.rolling(**r).sum() / v_sum.where(v_sum > 0.0)
        cols[f"vwap_spread_n{w}"], cols[f"volume_z_n{w}"], cols[f"obv_z_n{w}"] = (c - vwap) / vwap, (v - v.rolling(**r).mean()) / (v.rolling(**r).std(ddof=0) + eps), (obv - obv.rolling(**r).mean()) / (obv.rolling(**r).std(ddof=0) + eps)
    return pd.DataFrame({n: cols[n] for n in base_feature_names(windows, return_lags)}, index=idx, dtype=np.float64)
