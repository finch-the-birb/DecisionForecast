"""NYSE 16:00 ET Next-Session Binding, news hygiene/dedup, and daily bag packing."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

_NS_PER_HOUR = 3_600_000_000_000.0
_NULL_TEXT_TOKENS = frozenset({"", "nan", "none", "null", "nat"})
_URL_RE = re.compile(r"(?:https?|ftp)://\S+|www\.\S+", re.IGNORECASE)
_MULTI_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_BOILERPLATE_PHRASES: tuple[str, ...] = ("click here", "read more", "subscribe now")
_BOILERPLATE_EXACT = frozenset({
    "click here", "read more", "subscribe now", "continue reading",
    "sign up now", "all rights reserved", "advertisement", "loading",
})
_PAREN_EXCHANGE_TICKER_RE = re.compile(r"\(\s*(?:NASDAQ|NYSE|AMEX)\s*:\s*([A-Z]{1,5})\s*\)")
_INLINE_EXCHANGE_TICKER_RE = re.compile(r"(?<![A-Za-z0-9])(?:NASDAQ|NYSE|AMEX):([A-Z]{1,5})(?![A-Za-z0-9])")
_CASHTAG_TICKER_RE = re.compile(r"(?<![A-Za-z0-9$])\$([A-Z]{1,5})(?![A-Za-z0-9])")
_DEDUP_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

TICKER_SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "FB": ("FB", "META"), "META": ("META", "FB"), "GOOGL": ("GOOGL", "GOOG"), "GOOG": ("GOOG", "GOOGL"),
    "BKNG": ("BKNG", "PCLN"), "PCLN": ("PCLN", "BKNG"), "FOXA": ("FOXA", "FOX"), "FOX": ("FOX", "FOXA"),
}


def resolve_ticker_aliases(ticker: str) -> tuple[str, ...]:
    clean = str(ticker).strip().upper()
    return TICKER_SYMBOL_ALIASES.get(clean, (clean,)) if clean else ()


def resolve_article_text(row: pd.Series, article_field: str, article_fallback: str) -> str:
    primary = str(row.get(article_field, "") or "").strip()
    if primary.lower() not in _NULL_TEXT_TOKENS:
        return primary
    if str(article_fallback).lower() == "title":
        title = str(row.get("Article_title", "") or row.get("article_title", "") or "").strip()
        if title.lower() not in _NULL_TEXT_TOKENS:
            return title
    return ""


def is_valid_english_financial_text(
    text: str, *, min_chars: int = 20, max_cyrillic_ratio: float = 0.0, min_ascii_alpha_ratio: float = 0.5
) -> bool:
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if stripped.lower() in _NULL_TEXT_TOKENS or len(stripped) < int(min_chars):
        return False
    alpha_raw = sum(1 for ch in stripped if ch.isalpha())
    if sum(1 for ch in stripped if "\u0400" <= ch <= "\u04ff") > float(max_cyrillic_ratio) * max(alpha_raw, 1):
        return False
    content = _URL_RE.sub(" ", stripped).strip()
    if not content or content.lower() in _NULL_TEXT_TOKENS:
        return False
    norm_boiler = " ".join(re.sub(r"[^a-z0-9\s]+", " ", content.lower()).split())
    if not norm_boiler or norm_boiler in _BOILERPLATE_EXACT or any(norm_boiler.startswith(p) for p in _BOILERPLATE_PHRASES):
        return False
    if len(content) < 160 and any(p in norm_boiler for p in _BOILERPLATE_PHRASES):
        return False
    alpha_count = sum(1 for ch in content if ch.isalpha())
    if alpha_count == 0 or sum(1 for ch in content if "\u0400" <= ch <= "\u04ff") > float(max_cyrillic_ratio) * max(alpha_count, 1):
        return False
    if sum(1 for ch in content if ("a" <= ch <= "z") or ("A" <= ch <= "Z")) / alpha_count < float(min_ascii_alpha_ratio):
        return False
    return sum(1 for tok in content.split() if any(ch.isalpha() for ch in tok)) >= 3 and len(_MULTI_ALPHA_WORD_RE.findall(content)) >= 2


def recover_explicit_ticker_symbols(text: str, active_tickers: Collection[str]) -> list[str]:
    if not isinstance(text, str) or not text or not active_tickers:
        return []
    canon: dict[str, list[str]] = {}
    for raw_t in active_tickers:
        if cleaned := str(raw_t).strip():
            bucket = canon.setdefault(cleaned.upper(), [])
            if cleaned not in bucket:
                bucket.append(cleaned)
    if not canon:
        return []
    raw_syms = set(_PAREN_EXCHANGE_TICKER_RE.findall(text)) | set(_INLINE_EXCHANGE_TICKER_RE.findall(text)) | set(_CASHTAG_TICKER_RE.findall(text))
    matched: set[str] = set()
    for sym in raw_syms:
        for alias in resolve_ticker_aliases(sym):
            if alias in canon:
                matched.update(canon[alias])
    return sorted(matched)


def normalize_news_dedup_tokens(text: str) -> frozenset[str]:
    return frozenset(_DEDUP_TOKEN_RE.findall(text.lower())) if isinstance(text, str) and text else frozenset()


@dataclass
class _DedupCluster:
    kept_idx: int
    char_len: int
    norm_text: str
    tokens: frozenset[str]


def deduplicate_session_texts(
    texts: Sequence[str], *, jaccard_threshold: float = 0.85, prefer: Literal["earliest", "longest"] = "earliest"
) -> tuple[list[int], int, int]:
    thresh = float(jaccard_threshold)
    if not (0.0 < thresh <= 1.0) or prefer not in ("earliest", "longest"):
        raise ValueError("Invalid jaccard_threshold or prefer")
    if not texts:
        return [], 0, 0
    clusters: list[_DedupCluster] = []
    for idx, raw_item in enumerate(texts):
        s = str(raw_item)
        norm_text, tokens = " ".join(s.lower().split()), normalize_news_dedup_tokens(s)
        matched = next(
            (cl for cl in clusters if norm_text == cl.norm_text or ((tokens or cl.tokens) and len(tokens & cl.tokens) / max(len(tokens | cl.tokens), 1) >= thresh)),
            None,
        )
        if matched is None:
            clusters.append(_DedupCluster(idx, len(s), norm_text, tokens))
        elif prefer == "longest" and len(s) > matched.char_len:
            matched.kept_idx, matched.char_len, matched.norm_text, matched.tokens = idx, len(s), norm_text, tokens
    kept = sorted(c.kept_idx for c in clusters)
    return kept, len(texts), len(kept)


def _has_naive_timestamp(ts_input: Any) -> bool:
    if isinstance(ts_input, pd.DatetimeIndex):
        return ts_input.tz is None and bool((~ts_input.isna()).any())
    if isinstance(ts_input, pd.Series) and pd.api.types.is_datetime64_any_dtype(ts_input.dtype):
        return getattr(ts_input.dt, "tz", None) is None and bool(ts_input.notna().any())
    if isinstance(ts_input, np.ndarray) and np.issubdtype(ts_input.dtype, np.datetime64):
        return bool((~pd.isna(ts_input)).any())
    for item in ts_input:
        if item is None or (isinstance(item, float) and np.isnan(item)):
            continue
        try:
            if pd.isna(item):
                continue
        except (TypeError, ValueError):
            pass
        if isinstance(item, pd.Timestamp) or hasattr(item, "tzinfo"):
            if getattr(item, "tzinfo", None) is None:
                return True
            continue
        if isinstance(item, np.datetime64):
            return True
        if isinstance(item, str):
            s = item.strip()
            if not s:
                continue
            try:
                t = pd.Timestamp(s)
            except (ValueError, TypeError):
                continue
            if not pd.isna(t) and t.tzinfo is None:
                return True
    return False


def bind_news_to_sessions(
    article_timestamps: Sequence[Any] | np.ndarray | pd.Series, trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray, *,
    market_tz: str = "America/New_York", close_hour: int = 16, close_minute: int = 0, assume_utc_for_naive: bool = False,
) -> np.ndarray:
    return bind_news_to_sessions_with_timing(
        article_timestamps, trading_dates, market_tz=market_tz, close_hour=close_hour, close_minute=close_minute, assume_utc_for_naive=assume_utc_for_naive
    )[0]


def bind_news_to_sessions_with_timing(
    article_timestamps: Sequence[Any] | np.ndarray | pd.Series, trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray, *,
    market_tz: str = "America/New_York", open_hour: int = 9, open_minute: int = 30,
    close_hour: int = 16, close_minute: int = 0, max_age_hours: float = 168.0, assume_utc_for_naive: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(max_age_hours) or float(max_age_hours) < 0.0:
        raise ValueError(f"max_age_hours must be finite and >= 0.0, got {max_age_hours!r}")
    n_art = len(article_timestamps)
    if n_art == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if not assume_utc_for_naive and _has_naive_timestamp(article_timestamps):
        raise ValueError("Timezone-naive article timestamps encountered; pass tz-aware timestamps or set assume_utc_for_naive=True.")
    raw = pd.DatetimeIndex(pd.to_datetime(trading_dates, utc=False))
    sess = (raw.tz_convert(market_tz) if raw.tz is not None else raw).tz_localize(None).normalize()
    if len(sess) > 0 and (not sess.is_monotonic_increasing or not sess.is_unique):
        raise ValueError("trading_dates must be strictly increasing and unique")
    n_sess = len(sess)
    if n_sess == 0:
        return np.full((n_art,), -1, dtype=np.int64), np.zeros((n_art,), dtype=np.float32), np.zeros((n_art,), dtype=np.float32)

    open_off, close_off = timedelta(hours=int(open_hour), minutes=int(open_minute)), timedelta(hours=int(close_hour), minutes=int(close_minute))
    open_ns = (sess + open_off).tz_localize(market_tz).tz_convert("UTC").asi8
    close_ns = (sess + close_off).tz_localize(market_tz).tz_convert("UTC").asi8
    first_lo_ns = np.int64(((sess[0] - timedelta(days=1)) + close_off).tz_localize(market_tz).tz_convert("UTC").value)

    try:
        parsed = pd.to_datetime(article_timestamps, utc=True, format="mixed", errors="coerce")
    except TypeError:
        parsed = pd.to_datetime(article_timestamps, utc=True, errors="coerce")
    art_et = pd.DatetimeIndex(parsed).tz_convert(market_tz)
    valid_ts = ~art_et.isna()
    art_ns = np.where(valid_ts, art_et.tz_convert("UTC").asi8, np.int64(0))
    bound = np.searchsorted(close_ns, art_ns, side="left").astype(np.int64)
    bound[(~valid_ts) | (art_ns <= first_lo_ns) | (bound >= n_sess)] = -1

    age_h, is_off = np.zeros((n_art,), dtype=np.float32), np.zeros((n_art,), dtype=np.float32)
    in_b = bound >= 0
    if np.any(in_b):
        t_v, a_ns = bound[in_b], art_ns[in_b]
        age_h[in_b] = np.clip((close_ns[t_v] - a_ns).astype(np.float64) / _NS_PER_HOUR, 0.0, float(max_age_hours)).astype(np.float32)
        is_off[in_b] = np.where(a_ns < open_ns[t_v], np.float32(1.0), np.float32(0.0))
    return bound, age_h, is_off


def fold_text_cache_path(cache_root: Path, ticker: str, fold_id: int, *, prefix: str = "finbert_hidden", suffix: str = ".npz") -> Path:
    if isinstance(fold_id, bool) or int(fold_id) < 1 or not (clean := str(ticker).strip()):
        raise ValueError("Invalid ticker or fold_id")
    return Path(cache_root) / prefix / f"{clean}_fold{int(fold_id)}{suffix}"


@overload
def pack_daily_news_bags(
    article_embeddings: np.ndarray, bound_session_idx: np.ndarray, n_sessions: int, max_articles_per_day: int, *,
    article_age_hours: np.ndarray | None = None, article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = True, carryover_threshold_hours: float = 24.0, return_metadata: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def pack_daily_news_bags(
    article_embeddings: np.ndarray, bound_session_idx: np.ndarray, n_sessions: int, max_articles_per_day: int, *,
    article_age_hours: np.ndarray | None = None, article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = True, carryover_threshold_hours: float = 24.0, return_metadata: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


def pack_daily_news_bags(
    article_embeddings: np.ndarray, bound_session_idx: np.ndarray, n_sessions: int, max_articles_per_day: int, *,
    article_age_hours: np.ndarray | None = None, article_is_offhours: np.ndarray | None = None,
    stratified_recency: bool = True, carryover_threshold_hours: float = 24.0, return_metadata: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_sessions < 0 or max_articles_per_day < 1 or not np.isfinite(carryover_threshold_hours) or float(carryover_threshold_hours) <= 0.0:
        raise ValueError("Invalid packing dimensions or carryover_threshold_hours")
    embs = np.asarray(article_embeddings, dtype=np.float32)
    if embs.ndim < 2:
        raise ValueError(f"article_embeddings must have ndim >= 2, got {embs.shape}")
    n_art, idx = int(embs.shape[0]), np.asarray(bound_session_idx, dtype=np.int64)
    if idx.shape != (n_art,) or np.any((idx < -1) | (idx >= n_sessions)):
        raise ValueError("bound_session_idx shape or range invalid")
    if stratified_recency and n_art > 0 and (article_age_hours is None or article_is_offhours is None):
        raise ValueError("stratified_recency=True requires article_age_hours and article_is_offhours")
    ages = np.zeros((n_art,), dtype=np.float32) if article_age_hours is None else np.asarray(article_age_hours, dtype=np.float32)
    offh = np.zeros((n_art,), dtype=np.float32) if article_is_offhours is None else np.asarray(article_is_offhours, dtype=np.float32)
    if ages.shape != (n_art,) or offh.shape != (n_art,):
        raise ValueError("article_age_hours / article_is_offhours shape mismatch")

    bag_embs = np.zeros((n_sessions, max_articles_per_day, *embs.shape[1:]), dtype=np.float32)
    bag_mask = np.zeros((n_sessions, max_articles_per_day), dtype=bool)
    msg_count = np.zeros((n_sessions,), dtype=np.int64)
    bag_ages = np.zeros((n_sessions, max_articles_per_day), dtype=np.float32)
    bag_offh = np.zeros((n_sessions, max_articles_per_day), dtype=np.float32)

    if not stratified_recency:
        for i in range(n_art):
            if (s := int(idx[i])) >= 0:
                slot = int(msg_count[s])
                msg_count[s] = slot + 1
                if slot < max_articles_per_day:
                    bag_embs[s, slot], bag_mask[s, slot] = embs[i], True
                    if return_metadata:
                        bag_ages[s, slot], bag_offh[s, slot] = ages[i], offh[i]
    elif n_art > 0 and n_sessions > 0 and (v_art := np.flatnonzero(idx >= 0)).size > 0:
        order = np.argsort(idx[v_art], kind="stable")
        s_art, s_sess = v_art[order], idx[v_art][order]
        u_sess, starts, cnts = np.unique(s_sess, return_index=True, return_counts=True)
        msg_count[u_sess] = cnts
        q_off = max_articles_per_day // 2
        q_pri = max_articles_per_day - q_off
        for u_i in range(u_sess.size):
            s = int(u_sess[u_i])
            pool = s_art[int(starts[u_i]) : int(starts[u_i]) + int(cnts[u_i])]
            if pool.size <= max_articles_per_day:
                chosen = pool
            else:
                off_m = offh[pool] >= 0.5
                pri, sec = (pool[~off_m], pool[off_m]) if np.any(~off_m) else (pool[~(c := ages[pool] > float(carryover_threshold_hours))], pool[c])
                if pri.size > 1:
                    pri = pri[np.lexsort((-pri, ages[pri]))]
                if sec.size > 1:
                    sec = sec[np.lexsort((-sec, ages[sec]))]
                t_p, t_s = min(int(pri.size), q_pri), min(int(sec.size), q_off)
                rem = max_articles_per_day - (t_p + t_s)
                if rem > 0 and t_p < int(pri.size):
                    ex = min(rem, int(pri.size) - t_p)
                    t_p, rem = t_p + ex, rem - ex
                if rem > 0 and t_s < int(sec.size):
                    t_s += min(rem, int(sec.size) - t_s)
                chosen = np.concatenate([pri[:t_p], sec[:t_s]])
            if chosen.size > 1:
                chosen = chosen[np.lexsort((chosen, -ages[chosen]))]
            m = int(chosen.size)
            bag_embs[s, :m], bag_mask[s, :m], bag_ages[s, :m], bag_offh[s, :m] = embs[chosen], True, ages[chosen], offh[chosen]

    return (bag_embs, bag_mask, msg_count, bag_ages, bag_offh) if return_metadata else (bag_embs, bag_mask, msg_count)
