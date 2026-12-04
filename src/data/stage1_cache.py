"""Stage 1 synchronized panel cache and fold-isolated FinBERT text-bag builder."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch

from src.data.embeddings import resolve_article_text
from src.data.news_binding import bind_news_to_sessions, pack_daily_news_bags
from src.features.orthogonal_basis import (
    ENDO_COLUMNS,
    EXO_MACRO_COLUMNS,
    EXO_TECH_COLUMNS,
    compute_macro_exogenous,
    compute_orthogonal_basis,
)

log = logging.getLogger(__name__)

FINBERT_HIDDEN_DIM = 768
FINBERT_SCALAR_MIX_LAYERS = 4
VALID_LAYER_MODES: tuple[str, ...] = ("layer11", "scalar_mix")
_OHLCV_CANONICAL = ("Open", "High", "Low", "Close", "Volume")


def _validate_fold_id(fold_id: int) -> int:
    if isinstance(fold_id, bool) or int(fold_id) < 1:
        raise ValueError(f"fold_id must be >= 1, got {fold_id!r}")
    return int(fold_id)


def _validate_ticker_set(ticker_set: str) -> str:
    clean = str(ticker_set).strip()
    if not clean:
        raise ValueError("ticker_set must be a non-empty string")
    return clean


def _validate_layer_mode(layer_mode: str) -> Literal["layer11", "scalar_mix"]:
    if layer_mode not in VALID_LAYER_MODES:
        raise ValueError(
            f"layer_mode must be one of {VALID_LAYER_MODES}, got {layer_mode!r}"
        )
    return layer_mode  # type: ignore[return-value]


def stage1_panel_cache_path(root: Path, ticker_set: str, fold_id: int) -> Path:
    """Return fold-isolated Stage 1 numerical panel cache path matching ``train.py``."""
    fid = _validate_fold_id(fold_id)
    tset = _validate_ticker_set(ticker_set)
    return Path(root) / "cache" / f"stage1_panel_{tset}_fold{fid}.npz"


def stage1_text_bag_cache_path(
    root: Path,
    ticker_set: str,
    fold_id: int,
    *,
    layer_mode: str = "layer11",
) -> Path:
    """Return fold-isolated Stage 1 FinBERT text-bag cache path."""
    fid = _validate_fold_id(fold_id)
    tset = _validate_ticker_set(ticker_set)
    mode = _validate_layer_mode(layer_mode)
    return Path(root) / "cache" / f"stage1_text_bags_{tset}_{mode}_fold{fid}.npz"


def _resolve_ticker_csv_path(prices_dir: Path, ticker: str) -> Path:
    prices_root = Path(prices_dir)
    exact = prices_root / f"{ticker}.csv"
    if exact.is_file():
        return exact
    target = ticker.casefold()
    if prices_root.is_dir():
        for path in sorted(prices_root.glob("*.csv")):
            if path.stem.casefold() == target:
                return path
    raise FileNotFoundError(f"No price CSV for ticker {ticker!r} in {prices_root}")


def _extract_normalized_dates(values: Any) -> pd.DatetimeIndex:
    try:
        parsed = pd.to_datetime(values, utc=True, format="mixed", errors="coerce")
    except TypeError:
        parsed = pd.to_datetime(values, utc=True, errors="coerce")
    idx = pd.DatetimeIndex(parsed)
    return idx.tz_convert(None).normalize()


def load_ticker_ohlcv(prices_dir: Path, ticker: str) -> pd.DataFrame:
    """Read FNSPID per-ticker CSV, normalize dates, sort ascending, drop duplicates."""
    csv_path = _resolve_ticker_csv_path(prices_dir, ticker)
    raw = pd.read_csv(csv_path)
    col_map = {str(c).strip().lower(): str(c) for c in raw.columns}
    if "date" not in col_map:
        raise KeyError(f"{csv_path} missing 'Date' column; columns={list(raw.columns)}")
    required_ohlcv = ("open", "high", "low", "close", "volume")
    missing = [col for col in required_ohlcv if col not in col_map]
    if missing:
        raise KeyError(f"{csv_path} missing required OHLCV columns {missing}")

    dates = _extract_normalized_dates(raw[col_map["date"]])
    clean = pd.DataFrame(
        {
            canon: pd.to_numeric(raw[col_map[canon.lower()]], errors="coerce").astype(np.float64)
            for canon in _OHLCV_CANONICAL
        }
    )
    clean["__date__"] = dates
    clean = clean.dropna(subset=["__date__", *_OHLCV_CANONICAL])
    clean = clean.loc[
        (clean["Open"] > 0.0)
        & (clean["High"] > 0.0)
        & (clean["Low"] > 0.0)
        & (clean["Close"] > 0.0)
        & (clean["Volume"] >= 0.0)
    ]
    clean = clean.sort_values("__date__").drop_duplicates(subset=["__date__"], keep="last")
    clean = clean.set_index("__date__")
    clean.index.name = "Date"
    return clean.loc[:, list(_OHLCV_CANONICAL)]


def _normalize_ohlcv_index(frame: pd.DataFrame) -> pd.DataFrame:
    col_map = {str(c).strip().lower(): str(c) for c in frame.columns}
    if "date" in col_map:
        dates = _extract_normalized_dates(frame[col_map["date"]])
        out = frame.drop(columns=[col_map["date"]]).copy()
    else:
        dates = _extract_normalized_dates(frame.index)
        out = frame.copy()
    out.index = dates
    out = out.loc[~out.index.isna()]
    out = out.sort_index()
    out = out.loc[~out.index.duplicated(keep="last")]
    return out


def _extract_spy_calendar(
    spy_df: pd.DataFrame,
    start_date: str | None,
    end_date: str | None,
) -> pd.DatetimeIndex:
    spy_norm = _normalize_ohlcv_index(spy_df)
    if len(spy_norm) == 0:
        raise ValueError("spy_df must contain at least one valid date")
    cal = pd.DatetimeIndex(spy_norm.index)
    if start_date is not None:
        start_ts = pd.Timestamp(start_date).tz_localize(None).normalize()
        cal = cal[cal >= start_ts]
    if end_date is not None:
        end_ts = pd.Timestamp(end_date).tz_localize(None).normalize()
        cal = cal[cal <= end_ts]
    if len(cal) == 0:
        raise ValueError(
            f"SPY calendar is empty after filtering [{start_date}, {end_date}]"
        )
    return cal


def build_stage1_panel_arrays(
    ticker_frames: Mapping[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    vix_series: pd.Series | pd.DataFrame,
    tickers: Sequence[str],
    *,
    start_date: str | None = "2015-01-01",
    end_date: str | None = "2023-12-31",
) -> dict[str, np.ndarray]:
    """Align N tickers and SPY/VIX macro channels onto SPY's NYSE calendar without lookahead."""
    ticker_list = [str(t) for t in tickers]
    if len(ticker_list) == 0:
        raise ValueError("tickers must be non-empty")

    calendar = _extract_spy_calendar(spy_df, start_date, end_date)
    n_dates = len(calendar)
    n_tickers = len(ticker_list)
    cal_end = calendar[-1]

    macro_df = compute_macro_exogenous(spy_df, vix_series, calendar)
    assert list(macro_df.columns) == list(EXO_MACRO_COLUMNS)
    macro_arr = macro_df.to_numpy(dtype=np.float32)  # [T, 7]

    n_endo = len(ENDO_COLUMNS)
    n_tech = len(EXO_TECH_COLUMNS)
    n_macro = len(EXO_MACRO_COLUMNS)
    endo_panel = np.zeros((n_dates, n_tickers, n_endo), dtype=np.float32)
    exo_panel = np.zeros((n_dates, n_tickers, n_tech + n_macro), dtype=np.float32)
    close_panel = np.zeros((n_dates, n_tickers), dtype=np.float64)
    is_tradable_panel = np.zeros((n_dates, n_tickers), dtype=bool)

    for k, ticker in enumerate(ticker_list):
        if ticker not in ticker_frames:
            raise KeyError(f"Missing OHLCV DataFrame for ticker {ticker!r}")
        raw_df = ticker_frames[ticker]
        if len(raw_df) == 0:
            continue

        norm_df = _normalize_ohlcv_index(raw_df)
        # Restrict strictly to <= calendar[-1] so future bars beyond end_date are never touched.
        norm_df = norm_df.loc[norm_df.index <= cal_end]
        if len(norm_df) == 0:
            continue

        endo_df, tech_df = compute_orthogonal_basis(norm_df)
        close_col = next(c for c in norm_df.columns if str(c).strip().lower() == "close")
        close_s = pd.Series(
            norm_df[close_col].to_numpy(dtype=np.float64), index=norm_df.index
        )

        # Reindex onto SPY calendar without fill so missing ticker-days remain marked non-tradable.
        endo_aligned = endo_df.reindex(calendar)
        tech_aligned = tech_df.reindex(calendar)
        close_aligned = close_s.reindex(calendar).to_numpy(dtype=np.float64)

        tradable_k = (
            np.isfinite(close_aligned)
            & (close_aligned > 0.0)
            & np.isfinite(endo_aligned.to_numpy(dtype=np.float64)).all(axis=1)
            & np.isfinite(tech_aligned.to_numpy(dtype=np.float64)).all(axis=1)
        )
        is_tradable_panel[:, k] = tradable_k

        if tradable_k.any():
            endo_panel[tradable_k, k, :] = endo_aligned.to_numpy(dtype=np.float32)[tradable_k]
            exo_panel[tradable_k, k, :n_tech] = tech_aligned.to_numpy(dtype=np.float32)[tradable_k]
            exo_panel[tradable_k, k, n_tech:] = macro_arr[tradable_k]
            close_panel[tradable_k, k] = close_aligned[tradable_k]

    assert endo_panel.shape == (n_dates, n_tickers, 3)
    assert exo_panel.shape == (n_dates, n_tickers, 19)
    assert close_panel.shape == (n_dates, n_tickers)
    assert is_tradable_panel.shape == (n_dates, n_tickers)

    return {
        "calendar": calendar.to_numpy(dtype="datetime64[ns]"),
        "tickers": np.asarray(ticker_list, dtype=str),
        "endo_panel": endo_panel,
        "exo_panel": exo_panel,
        "close_panel": close_panel,
        "is_tradable_panel": is_tradable_panel,
    }


def _atomic_savez(cache_path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    target = Path(cache_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.stem}.tmp.{os.getpid()}.npz")
    try:
        with open(tmp_path, "wb") as fh:
            cast(Any, np.savez_compressed)(fh, **arrays)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def _calendar_to_iso_array(calendar: Any) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    return np.asarray(idx.strftime("%Y-%m-%d"), dtype=str)


def save_stage1_panel_cache(cache_path: Path, panel: Mapping[str, Any]) -> Path:
    """Persist Stage 1 panel arrays into an uncompressed/compressed pickle-free ``.npz``."""
    required = (
        "calendar",
        "tickers",
        "endo_panel",
        "exo_panel",
        "close_panel",
        "is_tradable_panel",
    )
    missing = [k for k in required if k not in panel]
    if missing:
        raise KeyError(f"panel missing required keys: {missing}")

    payload = {
        "calendar": _calendar_to_iso_array(panel["calendar"]),
        "tickers": np.asarray([str(t) for t in panel["tickers"]], dtype=str),
        "endo_panel": np.asarray(panel["endo_panel"], dtype=np.float32),
        "exo_panel": np.asarray(panel["exo_panel"], dtype=np.float32),
        "close_panel": np.asarray(panel["close_panel"], dtype=np.float64),
        "is_tradable_panel": np.asarray(panel["is_tradable_panel"], dtype=bool),
    }
    return _atomic_savez(cache_path, payload)


def load_stage1_panel_cache(cache_path: Path) -> dict[str, Any]:
    """Load Stage 1 panel cache written by :func:`save_stage1_panel_cache`."""
    path = Path(cache_path)
    with np.load(path, allow_pickle=False) as npz:
        calendar = pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(
            dtype="datetime64[ns]"
        )
        return {
            "calendar": calendar,
            "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str),
            "endo_panel": np.asarray(npz["endo_panel"], dtype=np.float32),
            "exo_panel": np.asarray(npz["exo_panel"], dtype=np.float32),
            "close_panel": np.asarray(npz["close_panel"], dtype=np.float64),
            "is_tradable_panel": np.asarray(npz["is_tradable_panel"], dtype=bool),
        }


def _resolve_torch_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested for FinBERT but torch.cuda.is_available() is False")
    return resolved


def extract_finbert_hidden_states(
    texts: Sequence[str],
    *,
    model_name: str = "ProsusAI/finbert",
    layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
    batch_size: int = 32,
    max_length: int = 256,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Extract attention-masked token mean-pooled FinBERT hidden states.

    - ``layer11``: ``[N_articles, 768]`` float32 from encoder layer 11.
    - ``scalar_mix``: ``[N_articles, 4, 768]`` float32 from encoder layers 9..12.
    """
    mode = _validate_layer_mode(layer_mode)
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(max_length) < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")

    n_articles = len(texts)
    if n_articles == 0:
        if mode == "layer11":
            return np.zeros((0, FINBERT_HIDDEN_DIM), dtype=np.float32)
        return np.zeros((0, FINBERT_SCALAR_MIX_LAYERS, FINBERT_HIDDEN_DIM), dtype=np.float32)

    from transformers import AutoModel, AutoTokenizer

    resolved_device = _resolve_torch_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.to(resolved_device)
    model.eval()

    chunks: list[np.ndarray] = []
    bs = int(batch_size)
    ml = int(max_length)

    with torch.no_grad():
        for start in range(0, n_articles, bs):
            batch_texts = [str(t) for t in texts[start : start + bs]]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=ml,
                return_tensors="pt",
            )
            encoded_dev = {k: v.to(resolved_device) for k, v in encoded.items()}
            outputs = model(**encoded_dev, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) < 12:
                raise RuntimeError(
                    f"Expected >= 12 hidden states from {model_name!r}, "
                    f"got {0 if hidden_states is None else len(hidden_states)}"
                )

            attn_mask = encoded_dev["attention_mask"].unsqueeze(-1).to(dtype=torch.float32)  # [B, S, 1]
            denom = attn_mask.sum(dim=1).clamp_min(1.0)  # [B, 1]

            if mode == "layer11":
                layer_h = hidden_states[11].to(dtype=torch.float32)  # [B, S, D]
                pooled = (layer_h * attn_mask).sum(dim=1) / denom  # [B, D]
            else:
                top4 = torch.stack(hidden_states[-4:], dim=1).to(dtype=torch.float32)  # [B, 4, S, D]
                pooled = (top4 * attn_mask.unsqueeze(1)).sum(dim=2) / denom.unsqueeze(1)  # [B, 4, D]

            chunks.append(pooled.detach().cpu().numpy().astype(np.float32))

    result = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    if mode == "layer11":
        assert result.shape == (n_articles, FINBERT_HIDDEN_DIM), (
            f"Expected shape ({n_articles}, {FINBERT_HIDDEN_DIM}), got {result.shape}"
        )
    else:
        assert result.shape == (n_articles, FINBERT_SCALAR_MIX_LAYERS, FINBERT_HIDDEN_DIM), (
            f"Expected shape ({n_articles}, {FINBERT_SCALAR_MIX_LAYERS}, {FINBERT_HIDDEN_DIM}), "
            f"got {result.shape}"
        )
    return result


def _extract_row_text(
    row: pd.Series,
    article_field: str,
    article_fallback: str,
    col_map: Mapping[str, str],
) -> str:
    resolved_field = col_map.get(article_field.lower(), article_field)
    text = resolve_article_text(row, resolved_field, article_fallback)
    if text:
        return text
    if str(article_fallback).lower() == "title":
        for candidate in ("headline", "title", "article_title"):
            col = col_map.get(candidate)
            if col is not None:
                val = str(row.get(col, "") or "").strip()
                if val and val.lower() not in {"nan", "none", "nat"}:
                    return val
    return ""


def _probe_empty_feat_shape(
    encoder_fn: Callable[[Sequence[str]], np.ndarray],
) -> tuple[int, ...]:
    try:
        probe = np.asarray(encoder_fn([]), dtype=np.float32)
        if probe.ndim >= 2:
            return tuple(int(d) for d in probe.shape[1:])
    except (ValueError, RuntimeError, IndexError, TypeError) as exc:
        log.debug("Empty-input encoder probe fell back to %dD: %s", FINBERT_HIDDEN_DIM, exc)
    return (FINBERT_HIDDEN_DIM,)


def build_fold_text_bag_cache(
    news_by_ticker: Mapping[str, pd.DataFrame],
    calendar: pd.DatetimeIndex,
    tickers: Sequence[str],
    fold_id: int,
    *,
    encoder_fn: Callable[[Sequence[str]], np.ndarray],
    max_articles_per_day: int = 8,
    article_field: str = "Lsa_summary",
    article_fallback: str = "title",
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    close_minute: int = 0,
) -> dict[str, Any]:
    """Bind news per ticker via 16:00 ET Next-Session Binding and pack fold-isolated bags."""
    fid = _validate_fold_id(fold_id)
    if int(max_articles_per_day) < 1:
        raise ValueError(f"max_articles_per_day must be >= 1, got {max_articles_per_day}")

    ticker_list = [str(t) for t in tickers]
    if len(ticker_list) == 0:
        raise ValueError("tickers must be non-empty")

    cal = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    n_sessions = len(cal)
    if n_sessions == 0:
        raise ValueError("calendar must be non-empty")

    m_max = int(max_articles_per_day)
    n_tickers = len(ticker_list)

    per_ticker_bound: list[np.ndarray] = []
    all_texts: list[str] = []
    per_ticker_slices: list[tuple[int, int]] = []

    for ticker in ticker_list:
        news_df = news_by_ticker.get(ticker)
        if news_df is None or news_df.empty:
            per_ticker_bound.append(np.zeros((0,), dtype=np.int64))
            per_ticker_slices.append((len(all_texts), len(all_texts)))
            continue

        col_map = {str(c).strip().lower(): str(c) for c in news_df.columns}
        if "date" not in col_map:
            raise KeyError(f"News DataFrame for {ticker!r} missing 'Date' column")

        bound_raw = bind_news_to_sessions(
            news_df[col_map["date"]],
            cal,
            market_tz=market_tz,
            close_hour=close_hour,
            close_minute=close_minute,
        )

        start_pos = len(all_texts)
        kept_bound: list[int] = []
        for row_idx, (_, row) in enumerate(news_df.iterrows()):
            sess = int(bound_raw[row_idx])
            if sess < 0:
                continue
            text = _extract_row_text(row, article_field, article_fallback, col_map)
            if not text:
                continue
            all_texts.append(text)
            kept_bound.append(sess)
        end_pos = len(all_texts)
        per_ticker_bound.append(np.asarray(kept_bound, dtype=np.int64))
        per_ticker_slices.append((start_pos, end_pos))

    if len(all_texts) > 0:
        encoded_all = np.asarray(encoder_fn(all_texts), dtype=np.float32)
        if encoded_all.ndim < 2 or encoded_all.shape[0] != len(all_texts):
            raise ValueError(
                f"encoder_fn returned shape {encoded_all.shape}, expected ({len(all_texts)}, ...)"
            )
        feat_shape = tuple(int(d) for d in encoded_all.shape[1:])
    else:
        feat_shape = _probe_empty_feat_shape(encoder_fn)
        encoded_all = np.zeros((0, *feat_shape), dtype=np.float32)

    bag_embs = np.zeros((n_sessions, n_tickers, m_max, *feat_shape), dtype=np.float32)
    bag_mask = np.zeros((n_sessions, n_tickers, m_max), dtype=bool)
    msg_count = np.zeros((n_sessions, n_tickers), dtype=np.int64)

    for k in range(n_tickers):
        s_lo, s_hi = per_ticker_slices[k]
        embs_k = encoded_all[s_lo:s_hi]
        bound_k = per_ticker_bound[k]
        bags_k, mask_k, count_k = pack_daily_news_bags(
            embs_k,
            bound_k,
            n_sessions=n_sessions,
            max_articles_per_day=m_max,
        )
        bag_embs[:, k] = bags_k
        bag_mask[:, k] = mask_k
        msg_count[:, k] = count_k

    layer_mode = "scalar_mix" if len(feat_shape) == 2 else "layer11"
    assert bag_embs.shape == (n_sessions, n_tickers, m_max, *feat_shape)
    assert bag_mask.shape == (n_sessions, n_tickers, m_max)
    assert msg_count.shape == (n_sessions, n_tickers)

    return {
        "calendar": cal.to_numpy(dtype="datetime64[ns]"),
        "tickers": np.asarray(ticker_list, dtype=str),
        "fold_id": fid,
        "layer_mode": layer_mode,
        "bag_embs": bag_embs,
        "bag_mask": bag_mask,
        "msg_count": msg_count,
    }


def save_stage1_text_bag_cache(cache_path: Path, text_cache: Mapping[str, Any]) -> Path:
    """Persist fold-isolated Stage 1 FinBERT text-bag cache without pickle."""
    required = ("calendar", "tickers", "fold_id", "bag_embs", "bag_mask", "msg_count")
    missing = [k for k in required if k not in text_cache]
    if missing:
        raise KeyError(f"text_cache missing required keys: {missing}")

    bag_embs = np.asarray(text_cache["bag_embs"], dtype=np.float32)
    layer_mode = str(
        text_cache.get("layer_mode", "scalar_mix" if bag_embs.ndim == 5 else "layer11")
    )
    payload = {
        "calendar": _calendar_to_iso_array(text_cache["calendar"]),
        "tickers": np.asarray([str(t) for t in text_cache["tickers"]], dtype=str),
        "fold_id": np.asarray(_validate_fold_id(int(text_cache["fold_id"])), dtype=np.int64),
        "layer_mode": np.asarray(_validate_layer_mode(layer_mode), dtype=str),
        "bag_embs": bag_embs,
        "bag_mask": np.asarray(text_cache["bag_mask"], dtype=bool),
        "msg_count": np.asarray(text_cache["msg_count"], dtype=np.int64),
    }
    return _atomic_savez(cache_path, payload)


def load_stage1_text_bag_cache(cache_path: Path) -> dict[str, Any]:
    """Load fold-isolated Stage 1 FinBERT text-bag cache."""
    path = Path(cache_path)
    with np.load(path, allow_pickle=False) as npz:
        calendar = pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(
            dtype="datetime64[ns]"
        )
        bag_embs = np.asarray(npz["bag_embs"], dtype=np.float32)
        layer_mode = (
            str(npz["layer_mode"].item())
            if "layer_mode" in npz.files
            else ("scalar_mix" if bag_embs.ndim == 5 else "layer11")
        )
        return {
            "calendar": calendar,
            "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str),
            "fold_id": int(npz["fold_id"].item()),
            "layer_mode": layer_mode,
            "bag_embs": bag_embs,
            "bag_mask": np.asarray(npz["bag_mask"], dtype=bool),
            "msg_count": np.asarray(npz["msg_count"], dtype=np.int64),
        }
