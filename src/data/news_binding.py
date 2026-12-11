"""NYSE 16:00 ET Next-Session Binding, fold-isolated text cache paths, and bag packing."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import pandas as pd

_NS_PER_HOUR = 3_600_000_000_000.0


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


def _normalize_session_dates(
    trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    *,
    market_tz: str,
) -> pd.DatetimeIndex:
    """Validate and normalize trading session calendar dates in ``market_tz``."""
    raw_dates = pd.DatetimeIndex(pd.to_datetime(trading_dates, utc=False))
    if raw_dates.tz is not None:
        session_dates = raw_dates.tz_convert(market_tz).tz_localize(None).normalize()
    else:
        session_dates = raw_dates.tz_localize(None).normalize()
    if len(session_dates) > 0 and (
        not session_dates.is_monotonic_increasing or not session_dates.is_unique
    ):
        raise ValueError("trading_dates must be strictly increasing and unique")
    return session_dates


def _trading_session_closes(
    trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    *,
    market_tz: str,
    close_hour: int,
    close_minute: int,
) -> tuple[pd.DatetimeIndex, pd.Timestamp]:
    """Return DST-aware session close timestamps ``Close(0..T-1)`` and ``Close(0) - 1 day``."""
    session_dates = _normalize_session_dates(trading_dates, market_tz=market_tz)
    if len(session_dates) == 0:
        return pd.DatetimeIndex([], tz=market_tz), pd.Timestamp(0, tz=market_tz)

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


def bind_news_to_sessions_with_timing(
    article_timestamps: Sequence[Any] | np.ndarray | pd.Series,
    trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    *,
    market_tz: str = "America/New_York",
    open_hour: int = 9,
    open_minute: int = 30,
    close_hour: int = 16,
    close_minute: int = 0,
    max_age_hours: float = 168.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bind article timestamps to sessions and compute causal age and off-hours indicators.

    Grounded in [models/multimodal/Sawhney_2022_HYPHEN_Hawkes.pdf | pp. 3-4 | Eq. (9)],
    each bound article ``i`` in ``NewsBag(t) = (Close(t-1), Close(t)]`` receives:
      - ``age_hours[i] = clip((Close(t) - ts_i) / 3600.0, 0.0, max_age_hours)`` (float32),
      - ``is_offhours[i] = 1.0`` iff ``ts_i < Open(t)`` (after-hours, overnight, weekend,
        or market holiday) and ``0.0`` iff ``Open(t) <= ts_i <= Close(t)`` (intraday).
    Out-of-bounds articles (``bound_idx[i] == -1``) receive ``0.0`` for both arrays.
    """
    if not np.isfinite(max_age_hours) or float(max_age_hours) < 0.0:
        raise ValueError(f"max_age_hours must be finite and >= 0.0, got {max_age_hours!r}")

    n_articles = len(article_timestamps)
    if n_articles == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    session_dates = _normalize_session_dates(trading_dates, market_tz=market_tz)
    n_sessions = len(session_dates)
    if n_sessions == 0:
        return (
            np.full((n_articles,), -1, dtype=np.int64),
            np.zeros((n_articles,), dtype=np.float32),
            np.zeros((n_articles,), dtype=np.float32),
        )

    open_offset = timedelta(hours=int(open_hour), minutes=int(open_minute))
    close_offset = timedelta(hours=int(close_hour), minutes=int(close_minute))
    opens = (session_dates + open_offset).tz_localize(market_tz)
    closes = (session_dates + close_offset).tz_localize(market_tz)
    first_lo = ((session_dates[0] - timedelta(days=1)) + close_offset).tz_localize(market_tz)

    art_et = _parse_timestamps_to_tz(article_timestamps, market_tz)
    valid_ts = ~art_et.isna()
    art_utc_ns = np.where(valid_ts, art_et.tz_convert("UTC").asi8, np.int64(0))
    open_utc_ns = opens.tz_convert("UTC").asi8
    close_utc_ns = closes.tz_convert("UTC").asi8
    first_lo_ns = np.int64(first_lo.tz_convert("UTC").value)

    bound_idx = np.searchsorted(close_utc_ns, art_utc_ns, side="left").astype(np.int64)
    out_of_bounds = (~valid_ts) | (art_utc_ns <= first_lo_ns) | (bound_idx >= n_sessions)
    bound_idx[out_of_bounds] = -1

    age_hours = np.zeros((n_articles,), dtype=np.float32)
    is_offhours = np.zeros((n_articles,), dtype=np.float32)

    in_bounds = bound_idx >= 0
    if np.any(in_bounds):
        t_valid = bound_idx[in_bounds]
        art_valid_ns = art_utc_ns[in_bounds]
        delta_hours = (close_utc_ns[t_valid] - art_valid_ns).astype(np.float64) / _NS_PER_HOUR
        age_hours[in_bounds] = np.clip(delta_hours, 0.0, float(max_age_hours)).astype(np.float32)
        is_offhours[in_bounds] = np.where(
            art_valid_ns < open_utc_ns[t_valid],
            np.float32(1.0),
            np.float32(0.0),
        )

    assert bound_idx.shape == (n_articles,) and bound_idx.dtype == np.int64
    assert age_hours.shape == (n_articles,) and age_hours.dtype == np.float32
    assert is_offhours.shape == (n_articles,) and is_offhours.dtype == np.float32
    return bound_idx, age_hours, is_offhours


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


@overload
def pack_daily_news_bags(
    article_embeddings: np.ndarray,
    bound_session_idx: np.ndarray,
    n_sessions: int,
    max_articles_per_day: int,
    *,
    article_age_hours: np.ndarray | None = None,
    article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = False,
    carryover_threshold_hours: float = 24.0,
    return_metadata: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def pack_daily_news_bags(
    article_embeddings: np.ndarray,
    bound_session_idx: np.ndarray,
    n_sessions: int,
    max_articles_per_day: int,
    *,
    article_age_hours: np.ndarray | None = None,
    article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = False,
    carryover_threshold_hours: float = 24.0,
    return_metadata: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def pack_daily_news_bags(
    article_embeddings: np.ndarray,
    bound_session_idx: np.ndarray,
    n_sessions: int,
    max_articles_per_day: int,
    *,
    article_age_hours: np.ndarray | None = None,
    article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = False,
    carryover_threshold_hours: float = 24.0,
    return_metadata: bool,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
): ...


def pack_daily_news_bags(
    article_embeddings: np.ndarray,
    bound_session_idx: np.ndarray,
    n_sessions: int,
    max_articles_per_day: int,
    *,
    article_age_hours: np.ndarray | None = None,
    article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = False,
    carryover_threshold_hours: float = 24.0,
    return_metadata: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Pack article embeddings into fixed-capacity per-session bags.

    When ``stratified_recency=False``, uses legacy FIFO packing.
    When ``stratified_recency=True``, protects intraday arrivals against weekend/overnight
    floods by allocating ``q_intra = M_max - (M_max // 2)`` and ``q_off = M_max // 2``
    most-recent quotas (with cross-pool backfill when either pool is under quota). When
    ``intra_pool`` is empty (all bound articles have ``is_offhours >= 0.5``, e.g. daily
    ``00:00 UTC`` timestamps), stratifies into ``fresh_pool``
    (``age_hours <= carryover_threshold_hours``) vs ``carryover_pool``
    (``age_hours > carryover_threshold_hours``) with ``q_fresh = M_max - (M_max // 2)``
    and ``q_carry = M_max // 2``. Selected items are ordered chronologically within each bag.

    Returns:
        ``(bag_embs, bag_mask, msg_count)`` when ``return_metadata=False``, or
        ``(bag_embs, bag_mask, msg_count, bag_age_hours, bag_is_offhours)`` when True.
    """
    if n_sessions < 0:
        raise ValueError(f"n_sessions must be >= 0, got {n_sessions}")
    if max_articles_per_day < 1:
        raise ValueError(f"max_articles_per_day must be >= 1, got {max_articles_per_day}")
    if not np.isfinite(carryover_threshold_hours) or float(carryover_threshold_hours) <= 0.0:
        raise ValueError(
            f"carryover_threshold_hours must be finite and > 0.0, got {carryover_threshold_hours!r}"
        )

    embs = np.asarray(article_embeddings, dtype=np.float32)
    if embs.ndim < 2:
        raise ValueError(f"article_embeddings must have ndim >= 2, got {embs.shape}")
    n_articles = int(embs.shape[0])
    idx = np.asarray(bound_session_idx, dtype=np.int64)
    if idx.shape != (n_articles,):
        raise ValueError(f"bound_session_idx shape {idx.shape} != ({n_articles},)")
    if np.any((idx < -1) | (idx >= n_sessions)):
        raise ValueError(f"bound_session_idx values must be in [-1, {n_sessions - 1}]")

    if stratified_recency and n_articles > 0 and (
        article_age_hours is None or article_is_offhours is None
    ):
        raise ValueError(
            "stratified_recency=True requires both article_age_hours and article_is_offhours"
        )

    if article_age_hours is not None:
        ages = np.asarray(article_age_hours, dtype=np.float32)
        if ages.shape != (n_articles,):
            raise ValueError(f"article_age_hours shape {ages.shape} != ({n_articles},)")
    else:
        ages = np.zeros((n_articles,), dtype=np.float32)

    if article_is_offhours is not None:
        offhours = np.asarray(article_is_offhours, dtype=np.float32)
        if offhours.shape != (n_articles,):
            raise ValueError(f"article_is_offhours shape {offhours.shape} != ({n_articles},)")
    else:
        offhours = np.zeros((n_articles,), dtype=np.float32)

    feat_shape = embs.shape[1:]
    bag_embs = np.zeros((n_sessions, max_articles_per_day, *feat_shape), dtype=np.float32)
    bag_mask = np.zeros((n_sessions, max_articles_per_day), dtype=bool)
    msg_count = np.zeros((n_sessions,), dtype=np.int64)
    bag_age_hours = np.zeros((n_sessions, max_articles_per_day), dtype=np.float32)
    bag_is_offhours = np.zeros((n_sessions, max_articles_per_day), dtype=np.float32)

    if not stratified_recency:
        for art_i in range(n_articles):
            sess = int(idx[art_i])
            if sess < 0:
                continue
            slot = int(msg_count[sess])
            msg_count[sess] = slot + 1
            if slot < max_articles_per_day:
                bag_embs[sess, slot] = embs[art_i]
                bag_mask[sess, slot] = True
                if return_metadata:
                    bag_age_hours[sess, slot] = ages[art_i]
                    bag_is_offhours[sess, slot] = offhours[art_i]
    elif n_articles > 0 and n_sessions > 0:
        valid_art = np.flatnonzero(idx >= 0)
        if valid_art.size > 0:
            valid_sess = idx[valid_art]
            sess_order = np.argsort(valid_sess, kind="stable")
            sorted_art = valid_art[sess_order]
            sorted_sess = valid_sess[sess_order]
            unique_sess, start_pos, counts = np.unique(
                sorted_sess, return_index=True, return_counts=True
            )
            msg_count[unique_sess] = counts

            q_off = max_articles_per_day // 2
            q_intra = max_articles_per_day - q_off

            for u_i in range(unique_sess.size):
                sess = int(unique_sess[u_i])
                pos = int(start_pos[u_i])
                cnt = int(counts[u_i])
                sess_art = sorted_art[pos : pos + cnt]  # ascending original arrival index

                if cnt <= max_articles_per_day:
                    chosen = sess_art
                else:
                    is_off_pool = offhours[sess_art] >= 0.5
                    intra_pool = sess_art[~is_off_pool]
                    off_pool = sess_art[is_off_pool]

                    if intra_pool.size > 0:
                        primary_pool = intra_pool
                        secondary_pool = off_pool
                    else:
                        is_carryover = ages[sess_art] > float(carryover_threshold_hours)
                        primary_pool = sess_art[~is_carryover]
                        secondary_pool = sess_art[is_carryover]

                    if primary_pool.size > 1:
                        primary_pool = primary_pool[
                            np.lexsort((-primary_pool, ages[primary_pool]))
                        ]
                    if secondary_pool.size > 1:
                        secondary_pool = secondary_pool[
                            np.lexsort((-secondary_pool, ages[secondary_pool]))
                        ]

                    take_primary = min(int(primary_pool.size), q_intra)
                    take_secondary = min(int(secondary_pool.size), q_off)
                    rem = max_articles_per_day - (take_primary + take_secondary)
                    if rem > 0:
                        if take_primary < int(primary_pool.size):
                            extra = min(rem, int(primary_pool.size) - take_primary)
                            take_primary += extra
                            rem -= extra
                        if rem > 0 and take_secondary < int(secondary_pool.size):
                            extra = min(rem, int(secondary_pool.size) - take_secondary)
                            take_secondary += extra

                    chosen = np.concatenate(
                        [primary_pool[:take_primary], secondary_pool[:take_secondary]]
                    )

                if chosen.size > 1:
                    chosen = chosen[np.lexsort((chosen, -ages[chosen]))]

                m_sel = int(chosen.size)
                bag_embs[sess, :m_sel] = embs[chosen]
                bag_mask[sess, :m_sel] = True
                bag_age_hours[sess, :m_sel] = ages[chosen]
                bag_is_offhours[sess, :m_sel] = offhours[chosen]

    assert bag_embs.shape == (n_sessions, max_articles_per_day, *feat_shape)
    assert bag_mask.shape == (n_sessions, max_articles_per_day)
    assert msg_count.shape == (n_sessions,)
    if return_metadata:
        assert bag_age_hours.shape == (n_sessions, max_articles_per_day)
        assert bag_is_offhours.shape == (n_sessions, max_articles_per_day)
        return bag_embs, bag_mask, msg_count, bag_age_hours, bag_is_offhours
    return bag_embs, bag_mask, msg_count
