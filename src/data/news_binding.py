"""NYSE 16:00 ET Next-Session Binding, fold-isolated text cache paths, and bag packing."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _parse_timestamps_to_tz(
    article_timestamps: Sequence[Any] | np.ndarray | pd.Series | pd.DatetimeIndex,
    market_tz: str,
) -> pd.DatetimeIndex:
    """Parse timestamps as UTC if tz-naive, then convert to ``market_tz``."""
    try:
        parsed = pd.to_datetime(article_timestamps, utc=True, format="mixed", errors="coerce")
    except TypeError:
        parsed = pd.to_datetime(article_timestamps, utc=True, errors="coerce")
    idx = pd.DatetimeIndex(parsed)
    return idx.tz_convert(market_tz)


def _trading_session_closes(
    trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    *,
    market_tz: str,
    close_hour: int,
    close_minute: int,
) -> tuple[pd.DatetimeIndex, pd.Timestamp]:
    """Return DST-aware session close timestamps ``Close(0..T-1)`` and ``Close(0) - 1 day``."""
    raw_dates = pd.DatetimeIndex(pd.to_datetime(trading_dates, utc=False))
    if raw_dates.tz is not None:
        session_dates = raw_dates.tz_convert(market_tz).tz_localize(None).normalize()
    else:
        session_dates = raw_dates.tz_localize(None).normalize()
    if len(session_dates) == 0:
        return pd.DatetimeIndex([], tz=market_tz), pd.Timestamp(0, tz=market_tz)
    if not session_dates.is_monotonic_increasing or not session_dates.is_unique:
        raise ValueError("trading_dates must be strictly increasing and unique")

    close_offset = timedelta(hours=int(close_hour), minutes=int(close_minute))
    close_naive = session_dates + close_offset
    closes = close_naive.tz_localize(market_tz)
    first_lo = ((session_dates[0] - timedelta(days=1)) + close_offset).tz_localize(market_tz)
    return closes, first_lo


def bind_news_to_sessions(
    article_timestamps: Sequence[Any] | np.ndarray | pd.Series,
    trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    *,
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    close_minute: int = 0,
) -> np.ndarray:
    """Bind article timestamps to NYSE trading sessions using half-open intervals.

    Each session ``t`` owns ``NewsBag(t) = (Close(t-1), Close(t)]`` where ``Close(t)``
    is ``close_hour:close_minute`` in ``market_tz`` (DST-aware ``America/New_York``).
    For ``t = 0``, the lower bound is ``Close(0) - 1 calendar day`` at close time.
    Articles at or before that lower bound, after ``Close(T-1)``, or ``NaT`` receive ``-1``.
    """
    n_articles = len(article_timestamps)
    if n_articles == 0:
        return np.zeros((0,), dtype=np.int64)

    closes, first_lo = _trading_session_closes(
        trading_dates,
        market_tz=market_tz,
        close_hour=close_hour,
        close_minute=close_minute,
    )
    n_sessions = len(closes)
    if n_sessions == 0:
        return np.full((n_articles,), -1, dtype=np.int64)

    art_et = _parse_timestamps_to_tz(article_timestamps, market_tz)
    valid_ts = ~art_et.isna()
    art_utc_ns = np.where(valid_ts, art_et.tz_convert("UTC").asi8, np.int64(0))
    close_utc_ns = closes.tz_convert("UTC").asi8
    first_lo_ns = np.int64(first_lo.tz_convert("UTC").value)

    # side="left" finds smallest t such that close_utc_ns[t] >= art_utc_ns,
    # enforcing close_utc_ns[t-1] < art_utc_ns <= close_utc_ns[t].
    bound_idx = np.searchsorted(close_utc_ns, art_utc_ns, side="left").astype(np.int64)
    out_of_bounds = (~valid_ts) | (art_utc_ns <= first_lo_ns) | (bound_idx >= n_sessions)
    bound_idx[out_of_bounds] = -1
    assert bound_idx.shape == (n_articles,) and bound_idx.dtype == np.int64
    return bound_idx


def fold_text_cache_path(
    cache_root: Path,
    ticker: str,
    fold_id: int,
    *,
    prefix: str = "finbert_hidden",
    suffix: str = ".npz",
) -> Path:
    """Return fold-isolated cache path ``cache_root / prefix / f'{ticker}_fold{fold_id}{suffix}'``."""
    if isinstance(fold_id, bool) or int(fold_id) < 1:
        raise ValueError(f"fold_id must be >= 1, got {fold_id!r}")
    ticker_clean = str(ticker).strip()
    if not ticker_clean:
        raise ValueError("ticker must be a non-empty string")
    return Path(cache_root) / prefix / f"{ticker_clean}_fold{int(fold_id)}{suffix}"


def pack_daily_news_bags(
    article_embeddings: np.ndarray,
    bound_session_idx: np.ndarray,
    n_sessions: int,
    max_articles_per_day: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack article embeddings into fixed-capacity per-session bags.

    Returns:
        bag_embs: ``[T, M_max, ...]`` float32
        bag_mask: ``[T, M_max]`` bool
        msg_count: ``[T]`` int64 (full bound count per day, even if > ``M_max``)
    """
    if n_sessions < 0:
        raise ValueError(f"n_sessions must be >= 0, got {n_sessions}")
    if max_articles_per_day < 1:
        raise ValueError(f"max_articles_per_day must be >= 1, got {max_articles_per_day}")

    embs = np.asarray(article_embeddings, dtype=np.float32)
    if embs.ndim < 2:
        raise ValueError(f"article_embeddings must have ndim >= 2, got {embs.shape}")
    idx = np.asarray(bound_session_idx, dtype=np.int64)
    if idx.shape != (embs.shape[0],):
        raise ValueError(f"bound_session_idx shape {idx.shape} != ({embs.shape[0]},)")
    if np.any((idx < -1) | (idx >= n_sessions)):
        raise ValueError(f"bound_session_idx values must be in [-1, {n_sessions - 1}]")

    feat_shape = embs.shape[1:]
    bag_embs = np.zeros((n_sessions, max_articles_per_day, *feat_shape), dtype=np.float32)
    bag_mask = np.zeros((n_sessions, max_articles_per_day), dtype=bool)
    msg_count = np.zeros((n_sessions,), dtype=np.int64)

    for art_i in range(embs.shape[0]):
        sess = int(idx[art_i])
        if sess < 0:
            continue
        slot = int(msg_count[sess])
        msg_count[sess] = slot + 1
        if slot < max_articles_per_day:
            bag_embs[sess, slot] = embs[art_i]
            bag_mask[sess, slot] = True

    assert bag_embs.shape == (n_sessions, max_articles_per_day, *feat_shape)
    assert bag_mask.shape == (n_sessions, max_articles_per_day)
    assert msg_count.shape == (n_sessions,)
    return bag_embs, bag_mask, msg_count
