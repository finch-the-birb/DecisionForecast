"""Daily news embedding series with next-session binding and missing-day policy."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.embeddings import (
    TextEmbeddingCache,
    encoder_slug,
    extract_article_payloads,
)
from src.data.news_binding import bind_news_to_sessions

log = logging.getLogger(__name__)

_POLICIES = ("zero", "carry", "decay")
_WINDOW_AGGS = ("last", "mean", "recency_weighted")


def build_daily_series(
    trading_dates: pd.Series | np.ndarray,
    article_dates: np.ndarray,
    article_vecs: np.ndarray,
    mu: np.ndarray,
    lam: float,
    missing_policy: str = "decay",
    *,
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    close_minute: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map articles in ``(Close(t-1), Close(t)]`` onto trading session ``t``.

    Days before the first news are zeros. A day with news is mean(raw) - mu.
    A day without news follows missing_policy: zero | carry | decay (× exp(-lam)).
    """
    if missing_policy not in _POLICIES:
        raise ValueError(f"missing_policy={missing_policy!r}; expected {_POLICIES}")
    dates = pd.DatetimeIndex(pd.to_datetime(trading_dates, utc=False)).tz_localize(None).normalize()
    n_days = len(dates)
    dim = int(np.asarray(mu).reshape(-1).shape[0])
    mu = np.asarray(mu, dtype=np.float32).reshape(dim)
    e = np.zeros((n_days, dim), dtype=np.float32)
    has_news = np.zeros(n_days, dtype=bool)
    if n_days == 0:
        return e, has_news

    if article_vecs.size == 0 or len(article_dates) == 0:
        return e, has_news

    session_idx = bind_news_to_sessions(
        article_dates,
        trading_dates,
        market_tz=market_tz,
        close_hour=close_hour,
        close_minute=close_minute,
    )
    vecs = np.asarray(article_vecs, dtype=np.float32)
    valid = session_idx >= 0
    valid_sessions = session_idx[valid]
    valid_vecs = vecs[valid]
    order = np.argsort(valid_sessions, kind="mergesort")
    valid_sessions = valid_sessions[order]
    valid_vecs = valid_vecs[order]

    seen_news = False
    left = 0
    n_valid = len(valid_sessions)
    for i in range(n_days):
        while left < n_valid and valid_sessions[left] < i:
            left += 1
        right = left
        while right < n_valid and valid_sessions[right] == i:
            right += 1
        if right > left:
            raw_mean = valid_vecs[left:right].mean(axis=0)
            e[i] = raw_mean - mu
            has_news[i] = True
            seen_news = True
        elif not seen_news or missing_policy == "zero":
            e[i] = 0.0
        elif missing_policy == "carry":
            e[i] = e[i - 1]
        else:
            e[i] = e[i - 1] * np.float32(np.exp(-float(lam)))
        left = right
    return e, has_news


def pool_window(
    series: np.ndarray,
    start_idx: int,
    end_idx: int,
    window_agg: str,
    lam: float,
    renormalize: bool = False,
) -> np.ndarray:
    if window_agg not in _WINDOW_AGGS:
        raise ValueError(f"window_agg={window_agg!r}; expected {_WINDOW_AGGS}")
    sl = series[start_idx:end_idx]
    if sl.shape[0] == 0:
        raise ValueError("empty window")
    if window_agg == "last":
        pooled = sl[-1].astype(np.float32, copy=True)
    elif window_agg == "mean":
        pooled = sl.mean(axis=0).astype(np.float32)
    else:
        n = sl.shape[0]
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)
        weights = np.exp(-float(lam) * ages)
        pooled = (weights[:, None] * sl.astype(np.float64)).sum(axis=0) / weights.sum()
        pooled = pooled.astype(np.float32)
    if renormalize:
        norm = float(np.linalg.norm(pooled))
        if norm > 1e-8:
            pooled = pooled / np.float32(norm)
    return pooled


def series_cache_dir(cache_root: Path, model_name: str) -> Path:
    path = Path(cache_root) / encoder_slug(model_name)
    path.mkdir(parents=True, exist_ok=True)
    return path


def mu_path(
    cache_root: Path,
    model_name: str,
    ticker_set: str,
    train_start: pd.Timestamp | str | None = None,
    train_end: pd.Timestamp | str | None = None,
) -> Path:
    if train_start is not None and train_end is not None:
        ts = pd.Timestamp(train_start).strftime("%Y-%m-%d")
        te = pd.Timestamp(train_end).strftime("%Y-%m-%d")
        name = f"mu_{ticker_set}_{ts}_{te}.npy"
    else:
        name = f"mu_{ticker_set}.npy"
    return series_cache_dir(cache_root, model_name) / name


def ticker_series_path(
    cache_root: Path,
    model_name: str,
    ticker: str,
    lam: float = 0.03,
    missing_policy: str = "decay",
    fold_id: int | None = None,
) -> Path:
    lam_str = f"{float(lam):.4f}".rstrip("0").rstrip(".")
    fold_suffix = ""
    if fold_id is not None:
        if isinstance(fold_id, bool) or int(fold_id) < 1:
            raise ValueError(f"fold_id must be >= 1 when provided, got {fold_id!r}")
        fold_suffix = f"_fold{int(fold_id)}"
    return (
        series_cache_dir(cache_root, model_name)
        / f"{ticker}_{missing_policy}_lam{lam_str}{fold_suffix}.npz"
    )


def compute_train_mu(
    tickers: list[str],
    news_by_ticker: dict[str, pd.DataFrame],
    cache: TextEmbeddingCache,
    train_end: pd.Timestamp,
    article_field: str,
    article_fallback: str,
    train_start: pd.Timestamp | None = None,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for ticker in tickers:
        news = news_by_ticker.get(ticker)
        if news is None or news.empty:
            continue
        keys, texts, mask = extract_article_payloads(news, article_field, article_fallback)
        if not keys:
            continue
        cache.ensure_encoded(ticker, keys, texts)
        vecs = cache.lookup(ticker, keys)
        dates = pd.to_datetime(news.iloc[np.flatnonzero(mask)]["Date"], utc=True, errors="coerce")
        dates = dates.dt.tz_convert(None).dt.normalize()
        keep = (dates <= train_end).to_numpy()
        if train_start is not None:
            keep = keep & (dates >= train_start).to_numpy()
        if keep.any():
            chunks.append(vecs[keep])
    if not chunks:
        log.warning("No train articles for mu; using zeros dim=%d", cache.dim)
        return np.zeros(cache.dim, dtype=np.float32)
    mu = np.concatenate(chunks, axis=0).mean(axis=0).astype(np.float32)
    return mu


def load_or_build_daily_series(
    ticker: str,
    trading_dates: pd.Series,
    news: pd.DataFrame,
    cache: TextEmbeddingCache,
    mu: np.ndarray,
    cache_root: Path,
    model_name: str,
    article_field: str,
    article_fallback: str,
    lam: float,
    missing_policy: str,
    fold_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    path = ticker_series_path(
        cache_root=cache_root,
        model_name=model_name,
        ticker=ticker,
        lam=lam,
        missing_policy=missing_policy,
        fold_id=fold_id,
    )
    date_iso = pd.DatetimeIndex(pd.to_datetime(trading_dates)).tz_localize(None).strftime("%Y-%m-%d").to_numpy()
    if path.exists():
        with np.load(path, allow_pickle=True) as data:
            cached_dates = np.asarray(data["dates"]).astype(str)
            cached_lam = float(data["lam"]) if "lam" in data else None
            cached_policy = str(data["missing_policy"]) if "missing_policy" in data else None
            lam_match = cached_lam is not None and np.isclose(cached_lam, float(lam), atol=1e-6)
            policy_match = cached_policy == str(missing_policy)
            if (
                cached_dates.shape == date_iso.shape
                and np.array_equal(cached_dates, date_iso)
                and data["E"].shape[-1] == mu.shape[-1]
                and lam_match
                and policy_match
            ):
                return np.asarray(data["E"], dtype=np.float32), np.asarray(data["has_news"], dtype=bool)
    keys, texts, mask = extract_article_payloads(news, article_field, article_fallback)
    if keys:
        cache.ensure_encoded(ticker, keys, texts)
        vecs = cache.lookup(ticker, keys)
        art_dates = news.iloc[np.flatnonzero(mask)]["Date"].to_numpy()
    else:
        vecs = np.zeros((0, cache.dim), dtype=np.float32)
        art_dates = np.array([], dtype="datetime64[ns]")
    e, has_news = build_daily_series(
        trading_dates, art_dates, vecs, mu, lam, missing_policy=missing_policy
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        E=e,
        has_news=has_news,
        dates=date_iso,
        lam=float(lam),
        missing_policy=str(missing_policy),
    )
    return e, has_news
