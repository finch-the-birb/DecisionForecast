"""4-group causal orthogonal feature basis and global macro exogenous channels.

Stage 1 numerical feature pipeline per Articles/text/Драфт_отчета_v6.md Section 3.1
and Articles/text/Диплом_v2.md Section 3.1. Explicitly excludes TreeSHAP feature
selection and rFFT spectral harmonics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ENDO_COLUMNS: tuple[str, ...] = ("log_ret_1d", "parkinson_vol", "gk_vol")

EXO_GROUP1_MOMENTUM: tuple[str, ...] = ("log_ret_5d", "log_ret_21d", "macd_hist_norm")
EXO_GROUP2_VOLATILITY: tuple[str, ...] = (
    "parkinson_20d",
    "gk_20d",
    "downside_semivar_20d",
    "neg_ret_ewma_vol",
)
EXO_GROUP3_LIQUIDITY: tuple[str, ...] = ("rel_volume_20d", "obv_z_20d")
EXO_GROUP4_OSCILLATORS: tuple[str, ...] = ("rsi_14", "bb_width_20d", "bb_pctb_20d")

EXO_TECH_COLUMNS: tuple[str, ...] = (
    *EXO_GROUP1_MOMENTUM,
    *EXO_GROUP2_VOLATILITY,
    *EXO_GROUP3_LIQUIDITY,
    *EXO_GROUP4_OSCILLATORS,
)

EXO_MACRO_COLUMNS: tuple[str, ...] = (
    "spy_log_ret_1d",
    "spy_log_ret_5d",
    "spy_log_ret_21d",
    "spy_rv_20d",
    "vix_log_level",
    "vix_log_delta",
    "vix_sma20_ratio",
)

EXO_COLUMNS: tuple[str, ...] = (*EXO_TECH_COLUMNS, *EXO_MACRO_COLUMNS)

EXO_IDX_PARKINSON_20D: int = 3
EXO_IDX_GK_20D: int = 4
EXO_IDX_DOWNSIDE_SEMIVAR_20D: int = 5
EXO_IDX_NEG_RET_EWMA_VOL: int = 6
EXO_IDX_SPY_RV_20D: int = 15
EXO_IDX_VIX_LOG_LEVEL: int = 16
EXO_IDX_VIX_LOG_DELTA: int = 17
EXO_IDX_VIX_SMA20_RATIO: int = 18

EXO_VOL_MACRO_INDICES: tuple[int, ...] = (3, 4, 5, 6, 12, 13, 14, 15, 16, 17, 18)

_OHLCV_REQUIRED = ("open", "high", "low", "close", "volume")
_PRICE_REQUIRED = ("open", "high", "low", "close")
_MACD_FAST = 12
_MACD_SLOW = 26
_MACD_SIGNAL = 9
_VOL_WINDOW = 20
_RSI_WINDOW = 14


def compute_orthogonal_basis(
    ohlcv: pd.DataFrame,
    *,
    eps: float = 1e-8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal Stage 1 endogenous [T, 3] and exogenous [T, 12] features.

    Parameters
    ----------
    ohlcv:
        Single-ticker daily OHLCV DataFrame with columns (case-insensitive)
        ``open``, ``high``, ``low``, ``close``, ``volume``.
    eps:
        Positive numerical stability floor for divisions.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(endo_df [T, 3], exo_tech_df [T, 12])`` aligned to ``ohlcv.index``.
    """
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    clean = _prepare_ohlcv(ohlcv)
    idx = clean.index

    open_ = clean["open"]
    high = clean["high"]
    low = clean["low"]
    close = clean["close"]
    volume = clean["volume"]

    log_close = pd.Series(np.log(close.to_numpy(dtype=np.float64)), index=idx)
    log_ret_1d = log_close.diff().fillna(0.0)

    hl = np.log(high.to_numpy(dtype=np.float64) / low.to_numpy(dtype=np.float64))
    co = np.log(close.to_numpy(dtype=np.float64) / open_.to_numpy(dtype=np.float64))
    parkinson_var = pd.Series((hl**2) / (4.0 * np.log(2.0)), index=idx)
    gk_var = pd.Series(0.5 * (hl**2) - (2.0 * np.log(2.0) - 1.0) * (co**2), index=idx)

    # Instantaneous daily range volatility channels [T, 3]
    parkinson_vol = np.sqrt(parkinson_var.clip(lower=0.0))
    gk_vol = np.sqrt(gk_var.clip(lower=0.0))

    endo_df = pd.DataFrame(
        {
            "log_ret_1d": log_ret_1d,
            "parkinson_vol": parkinson_vol,
            "gk_vol": gk_vol,
        },
        index=idx,
        dtype=np.float64,
    )

    # Group 1: Momentum & multi-horizon log-returns
    log_ret_5d = (log_close - log_close.shift(5)).fillna(0.0)
    log_ret_21d = (log_close - log_close.shift(21)).fillna(0.0)
    ema_fast = _causal_ema(close, _MACD_FAST)
    ema_slow = _causal_ema(close, _MACD_SLOW)
    macd = ema_fast - ema_slow
    macd_signal = _causal_ema(macd, _MACD_SIGNAL)
    macd_hist_norm = (macd - macd_signal) / (close + eps)

    # Group 2: Intraday range & asymmetric downside volatility (Patton & Sheppard, 2015)
    roll20 = {"window": _VOL_WINDOW, "min_periods": 1, "center": False}
    parkinson_20d = np.sqrt(parkinson_var.rolling(**roll20).mean().clip(lower=0.0))
    gk_20d = np.sqrt(gk_var.rolling(**roll20).mean().clip(lower=0.0))
    neg_ret_sq = log_ret_1d.clip(upper=0.0) ** 2
    downside_semivar_20d = neg_ret_sq.rolling(**roll20).mean()
    neg_ret_ewma_vol = np.sqrt(_causal_ema(neg_ret_sq, _VOL_WINDOW).clip(lower=0.0))

    # Group 3: Relative volume & liquidity
    vol_sma20 = volume.rolling(**roll20).mean()
    rel_volume_20d = volume / (vol_sma20 + eps)
    obv = _causal_obv(close, volume)
    obv_mean20 = obv.rolling(**roll20).mean()
    obv_std20 = obv.rolling(**roll20).std(ddof=0).fillna(0.0)
    obv_z_20d = (obv - obv_mean20) / (obv_std20 + eps)

    # Group 4: Mean-reversion bounded oscillators
    delta = close.diff().fillna(0.0)
    avg_up = _causal_ema(delta.clip(lower=0.0), _RSI_WINDOW)
    avg_down = _causal_ema((-delta).clip(lower=0.0), _RSI_WINDOW)
    flat_mask = (avg_up == 0.0) & (avg_down == 0.0)
    rs = np.where(flat_mask, 1.0, avg_up / (avg_down + eps))
    rsi_14 = pd.Series(100.0 - 100.0 / (1.0 + rs), index=idx, dtype=np.float64)

    bb_mean = close.rolling(**roll20).mean()
    bb_std = close.rolling(**roll20).std(ddof=0).fillna(0.0)
    bb_upper = bb_mean + 2.0 * bb_std
    bb_lower = bb_mean - 2.0 * bb_std
    bb_span = bb_upper - bb_lower
    bb_width_20d = bb_span / (bb_mean + eps)
    bb_pctb_20d = pd.Series(
        np.where(bb_span > eps, (close - bb_lower) / (bb_span + eps), 0.5),
        index=idx,
        dtype=np.float64,
    )

    exo_tech_df = pd.DataFrame(
        {
            "log_ret_5d": log_ret_5d,
            "log_ret_21d": log_ret_21d,
            "macd_hist_norm": macd_hist_norm,
            "parkinson_20d": parkinson_20d,
            "gk_20d": gk_20d,
            "downside_semivar_20d": downside_semivar_20d,
            "neg_ret_ewma_vol": neg_ret_ewma_vol,
            "rel_volume_20d": rel_volume_20d,
            "obv_z_20d": obv_z_20d,
            "rsi_14": rsi_14,
            "bb_width_20d": bb_width_20d,
            "bb_pctb_20d": bb_pctb_20d,
        },
        index=idx,
        dtype=np.float64,
    )

    assert list(endo_df.columns) == list(ENDO_COLUMNS)
    assert list(exo_tech_df.columns) == list(EXO_TECH_COLUMNS)
    assert endo_df.shape == (len(clean), 3)
    assert exo_tech_df.shape == (len(clean), 12)
    return endo_df, exo_tech_df


def compute_macro_exogenous(
    spy_ohlcv: pd.DataFrame,
    vix_series: pd.Series | pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    eps: float = 1e-8,
) -> pd.DataFrame:
    """Compute global SPY/VIX macro exogenous channels [T, 7] aligned causally to ``calendar``.

    All alignment uses forward-fill only (never backfill), guaranteeing that
    perturbing SPY or VIX at any date ``t' > t`` causes zero change at ``<= t``.
    """
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    cal = _normalize_calendar(calendar)
    if len(cal) == 0:
        raise ValueError("calendar must be non-empty")

    spy_close = _extract_price_series(spy_ohlcv, preferred=("close", "adj close", "adj_close"))
    vix_close = _extract_price_series(vix_series, preferred=("vix", "close", "adj close", "adj_close"))

    # Causal point-in-time alignment: reindex with ffill onto calendar
    spy_aligned = spy_close.reindex(cal, method="ffill")
    vix_aligned = vix_close.reindex(cal, method="ffill")

    if spy_aligned.isna().any():
        raise ValueError("spy_ohlcv has no observations on or before calendar[0]")
    if vix_aligned.isna().any():
        raise ValueError("vix_series has no observations on or before calendar[0]")
    if (spy_aligned <= 0.0).any():
        raise ValueError("spy_ohlcv close prices must be positive")
    if (vix_aligned <= 0.0).any():
        raise ValueError("vix_series values must be positive")

    log_spy = pd.Series(np.log(spy_aligned.to_numpy(dtype=np.float64)), index=cal)
    spy_log_ret_1d = log_spy.diff().fillna(0.0)
    spy_log_ret_5d = (log_spy - log_spy.shift(5)).fillna(0.0)
    spy_log_ret_21d = (log_spy - log_spy.shift(21)).fillna(0.0)
    spy_rv_20d = np.sqrt(
        (spy_log_ret_1d**2).rolling(window=_VOL_WINDOW, min_periods=1, center=False).mean()
    )

    vix_log_level = pd.Series(np.log(vix_aligned.to_numpy(dtype=np.float64)), index=cal)
    vix_log_delta = vix_log_level.diff().fillna(0.0)
    vix_sma20 = vix_aligned.rolling(window=_VOL_WINDOW, min_periods=1, center=False).mean()
    vix_sma20_ratio = vix_aligned / (vix_sma20 + eps) - 1.0

    macro_df = pd.DataFrame(
        {
            "spy_log_ret_1d": spy_log_ret_1d,
            "spy_log_ret_5d": spy_log_ret_5d,
            "spy_log_ret_21d": spy_log_ret_21d,
            "spy_rv_20d": spy_rv_20d,
            "vix_log_level": vix_log_level,
            "vix_log_delta": vix_log_delta,
            "vix_sma20_ratio": vix_sma20_ratio,
        },
        index=cal,
        dtype=np.float64,
    )
    assert list(macro_df.columns) == list(EXO_MACRO_COLUMNS)
    assert macro_df.shape == (len(cal), 7)
    return macro_df


def _prepare_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        raise ValueError("ohlcv must be a non-empty DataFrame")
    col_map = _column_map(frame)
    missing = [c for c in _OHLCV_REQUIRED if c not in col_map]
    if missing:
        raise KeyError(f"ohlcv missing required columns: {missing}")
    clean = frame.loc[:, [col_map[c] for c in _OHLCV_REQUIRED]].copy()
    clean.columns = list(_OHLCV_REQUIRED)
    clean = clean.astype(np.float64)
    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("ohlcv contains non-finite values")
    if (clean.loc[:, list(_PRICE_REQUIRED)] <= 0.0).any().any():
        raise ValueError("ohlcv prices must be positive")
    if (clean["volume"] < 0.0).any():
        raise ValueError("ohlcv volume must be non-negative")
    return clean


def _extract_price_series(
    data: pd.Series | pd.DataFrame,
    *,
    preferred: tuple[str, ...],
) -> pd.Series:
    if isinstance(data, pd.Series):
        dates = _extract_index_dates(data.index)
        vals = pd.Series(data.to_numpy(dtype=np.float64), index=dates)
    elif isinstance(data, pd.DataFrame):
        col_map = _column_map(data)
        if "date" in col_map:
            dates = _extract_index_dates(pd.Index(data[col_map["date"]]))
        else:
            dates = _extract_index_dates(data.index)
        target_col = next((col_map[c] for c in preferred if c in col_map), None)
        if target_col is None:
            numeric_cols = [c for c in data.columns if c != col_map.get("date")]
            if not numeric_cols:
                raise KeyError("DataFrame has no value column")
            target_col = numeric_cols[0]
        vals = pd.Series(data[target_col].to_numpy(dtype=np.float64), index=dates)
    else:
        raise TypeError(f"Expected Series or DataFrame, got {type(data)!r}")

    vals = vals.dropna()
    vals = vals.groupby(level=0).last().sort_index()
    if len(vals) == 0:
        raise ValueError("Series contains no valid observations")
    return vals


def _extract_index_dates(index: pd.Index) -> pd.DatetimeIndex:
    dt = pd.DatetimeIndex(pd.to_datetime(index, errors="raise"))
    if dt.tz is not None:
        dt = dt.tz_convert("UTC").tz_localize(None)
    return dt.normalize()


def _normalize_calendar(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    cal = _extract_index_dates(pd.DatetimeIndex(calendar))
    if cal.hasnans or cal.has_duplicates or not cal.is_monotonic_increasing:
        raise ValueError("calendar must be unique, non-null, and strictly increasing")
    return cal


def _column_map(frame: pd.DataFrame) -> dict[str, str]:
    lowered = [str(c).strip().lower() for c in frame.columns]
    if len(lowered) != len(set(lowered)):
        raise ValueError("duplicate columns after case normalization")
    return dict(zip(lowered, frame.columns, strict=True))


def _causal_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=1, ignore_na=False).mean()


def _causal_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0.0).to_numpy(dtype=np.float64))
    signed_vol = volume.to_numpy(dtype=np.float64) * direction
    return pd.Series(np.cumsum(signed_vol), index=close.index, dtype=np.float64)
