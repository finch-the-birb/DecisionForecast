"""CLI to build Stage 1 synchronized panel and fold-isolated FinBERT text-bag caches."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import _load_news_for_ticker, precache_news_for_tickers
from src.data.paths import local_news_path, local_prices_dir, resolve_data_root
from src.data.stage1_cache import (
    NON_EQUITY_ETF_ETN_TICKERS,
    _extract_normalized_dates,
    _resolve_ticker_csv_path,
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    extract_finbert_hidden_states,
    load_clean_universe_manifest,
    load_stage1_panel_cache,
    load_ticker_ohlcv,
    save_clean_universe_manifest,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    select_clean_liquid_universe,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits

log = logging.getLogger(__name__)


def _resolve_macro_csv(
    explicit: Path | None,
    candidates: Sequence[Path],
    label: str,
) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"{label} CSV not found at {explicit}")
        return explicit
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate {label} CSV; searched: {searched}")


def _load_macro_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    col_map = {str(c).strip().lower(): str(c) for c in df.columns}
    if "date" not in col_map:
        raise KeyError(f"{path} missing 'Date' column; columns={list(df.columns)}")
    date_col = col_map["date"]
    parsed = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df = df.loc[~parsed.isna()].copy()
    df[date_col] = pd.DatetimeIndex(parsed[~parsed.isna()]).tz_convert(None).normalize()
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
    return df.set_index(date_col)


def _parse_hhmm_time(raw_time: str, label: str = "time") -> tuple[int, int]:
    parts = str(raw_time).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"{label} must be HH:MM, got {raw_time!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{label} hour/minute out of range, got {raw_time!r}")
    return hour, minute


def _parse_close_time(close_time: str) -> tuple[int, int]:
    return _parse_hhmm_time(close_time, label="close_time")


def _resolve_clean_universe_manifest_path(
    cfg: DictConfig,
    root: Path,
    cli_manifest: Path | None = None,
    *,
    ticker_set: str = "paper_clean",
) -> Path:
    if cli_manifest is not None:
        return Path(cli_manifest)
    default_name = (
        f"{ticker_set}_universe.json"
        if ticker_set.startswith("paper_clean")
        else "paper_clean_universe.json"
    )
    default_path = Path(root) / "cache" / default_name
    raw_container = OmegaConf.to_container(cfg, resolve=False)
    if isinstance(raw_container, Mapping):
        raw_val = raw_container.get("clean_universe_manifest")
        if isinstance(raw_val, str) and raw_val.strip():
            expanded = (
                raw_val.strip()
                .replace("${data.root}", str(root))
                .replace("${root}", str(root))
            )
            candidate = Path(expanded)
            if (
                ticker_set == "paper_clean_300"
                and candidate.name == "paper_clean_universe.json"
            ):
                return default_path
            return candidate
    return default_path


def _load_spy_df_for_root(root: Path, spy_path: Path | None = None) -> pd.DataFrame:
    prices_dir = local_prices_dir(root)
    spy_csv = _resolve_macro_csv(
        spy_path,
        (
            prices_dir / "SPY.csv",
            prices_dir / "spy.csv",
            root / "SPY.csv",
            root / "macro" / "SPY.csv",
            root / "Stock_price" / "SPY.csv",
        ),
        "SPY",
    )
    return _load_macro_df(spy_csv)


def _resolve_clean_exclude_non_equity(
    cfg: DictConfig,
    cli_value: bool | None = None,
) -> bool:
    if cli_value is not None:
        return bool(cli_value)
    data_sub = cfg.get("data")
    if (
        isinstance(data_sub, (DictConfig, Mapping))
        and data_sub.get("clean_exclude_non_equity") is not None
    ):
        return bool(data_sub.get("clean_exclude_non_equity"))
    if cfg.get("clean_exclude_non_equity") is not None:
        return bool(cfg.get("clean_exclude_non_equity"))
    return True


def resolve_ticker_universe(
    cfg: DictConfig,
    *,
    root: Path,
    ticker_set: str,
    folds: Sequence[int],
    start_date: str = "2015-01-01",
    end_date: str = "2023-12-31",
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 120,
    spy_path: Path | None = None,
    scan_clean_universe: bool = False,
    clean_universe_size: int | None = None,
    min_valid_ratio: float | None = None,
    clean_universe_manifest: Path | None = None,
    exclude_non_equity: bool | None = None,
    overwrite: bool = False,
) -> tuple[list[str], Path | None]:
    """Resolve ticker list for ``dev``, ``paper``, ``paper_clean``, or ``paper_clean_300``."""
    cfg_clean_size = int(cfg.get("clean_universe_size", 100))
    if clean_universe_size is not None:
        target_size = int(clean_universe_size)
    elif ticker_set == "paper_clean_300" and cfg_clean_size == 100:
        target_size = 300
    else:
        target_size = cfg_clean_size
    valid_ratio = float(
        min_valid_ratio
        if min_valid_ratio is not None
        else cfg.get("clean_min_valid_ratio", 0.98)
    )
    resolved_exclude_non_equity = _resolve_clean_exclude_non_equity(
        cfg, exclude_non_equity
    )
    manifest_path = _resolve_clean_universe_manifest_path(
        cfg, root, clean_universe_manifest, ticker_set=ticker_set
    )
    written_manifest: Path | None = None

    if scan_clean_universe:
        spy_df = _load_spy_df_for_root(root, spy_path=spy_path)
        manifest = select_clean_liquid_universe(
            local_prices_dir(root),
            spy_df,
            start_date=start_date,
            end_date=end_date,
            target_size=target_size,
            min_valid_ratio=valid_ratio,
            folds=folds,
            horizon=horizon,
            embargo_bars=embargo_bars,
            lookback=max(int(lookback), 120),
            exclude_non_equity=resolved_exclude_non_equity,
        )
        written_manifest = save_clean_universe_manifest(manifest_path, manifest)
        log.info(
            "Saved clean universe manifest (%d/%d passed -> %d selected, exclude_non_equity=%s): %s",
            int(manifest["n_passed_filters"]),
            int(manifest["n_candidates_scanned"]),
            int(manifest["n_selected"]),
            resolved_exclude_non_equity,
            written_manifest,
        )

    if ticker_set in ("dev", "paper"):
        return [str(t) for t in cfg.tickers[ticker_set]], written_manifest

    if not (
        ticker_set.startswith("paper_clean")
        and ticker_set in ("paper_clean", "paper_clean_300")
    ):
        raise ValueError(f"Unsupported ticker_set {ticker_set!r}")

    cfg_tickers_map = cfg.get("tickers", {})
    cfg_clean = [str(t) for t in cfg_tickers_map.get(ticker_set, [])]
    if cfg_clean:
        return cfg_clean, written_manifest

    if manifest_path.is_file():
        loaded_manifest = load_clean_universe_manifest(manifest_path)
        tickers = [str(t) for t in loaded_manifest.get("tickers", [])]
        if scan_clean_universe:
            if not tickers:
                raise ValueError(f"Clean universe manifest at {manifest_path} contains 0 tickers")
            return tickers, written_manifest

        manifest_flag = loaded_manifest.get("exclude_non_equity")
        contaminated = [
            t for t in tickers if t.strip().upper() in NON_EQUITY_ETF_ETN_TICKERS
        ]
        needs_equity_rebuild = resolved_exclude_non_equity and (
            manifest_flag is False or bool(contaminated)
        )
        prices_dir = local_prices_dir(root)
        if needs_equity_rebuild:
            if prices_dir.is_dir():
                log.warning(
                    "Clean universe manifest at %s has exclude_non_equity=%r "
                    "(contaminated=%s) while exclude_non_equity=True is requested; "
                    "rescanning %s to rebuild pure-equity manifest.",
                    manifest_path,
                    manifest_flag,
                    contaminated,
                    prices_dir,
                )
            else:
                raise ValueError(
                    f"Clean universe manifest at {manifest_path} has "
                    f"exclude_non_equity={manifest_flag!r} (contaminated={contaminated}) "
                    f"while exclude_non_equity=True was requested, and prices_dir "
                    f"{prices_dir} is unavailable to rebuild"
                )
        elif overwrite and prices_dir.is_dir():
            log.info(
                "Rebuilding clean universe manifest at %s (--overwrite, exclude_non_equity=%s)",
                manifest_path,
                resolved_exclude_non_equity,
            )
        else:
            if not tickers:
                raise ValueError(f"Clean universe manifest at {manifest_path} contains 0 tickers")
            return tickers, written_manifest

    spy_df = _load_spy_df_for_root(root, spy_path=spy_path)
    manifest = select_clean_liquid_universe(
        local_prices_dir(root),
        spy_df,
        start_date=start_date,
        end_date=end_date,
        target_size=target_size,
        min_valid_ratio=valid_ratio,
        folds=folds,
        horizon=horizon,
        embargo_bars=embargo_bars,
        lookback=max(int(lookback), 120),
        exclude_non_equity=resolved_exclude_non_equity,
    )
    written_manifest = save_clean_universe_manifest(manifest_path, manifest)
    tickers = [str(t) for t in manifest["tickers"]]
    if not tickers:
        raise ValueError(
            f"select_clean_liquid_universe selected 0 tickers from {local_prices_dir(root)}"
        )
    log.info(
        "Auto-generated clean universe manifest (%d tickers, exclude_non_equity=%s): %s",
        len(tickers),
        resolved_exclude_non_equity,
        written_manifest,
    )
    return tickers, written_manifest


def diagnose_panel_tradable_coverage(
    panel: Mapping[str, Any],
    *,
    folds: Sequence[int] = (1, 2, 3),
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
) -> dict[str, Any]:
    """Report per-fold active-ticker count (>=2 valid Test bars) and inactive tickers."""
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    tickers = [str(t) for t in np.asarray(panel["tickers"]).tolist()]
    is_tradable = np.asarray(panel["is_tradable_panel"], dtype=bool)
    n_tickers = len(tickers)
    if is_tradable.shape != (len(calendar), n_tickers):
        raise ValueError(
            f"is_tradable_panel shape {is_tradable.shape} does not match ({len(calendar)}, {n_tickers})"
        )

    fold_reports: dict[int, dict[str, Any]] = {}
    for raw_fid in folds:
        fid = int(raw_fid)
        if fid < 1 or fid > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported fold_id {fid}; expected 1..{len(DEFAULT_FOLDS)}")
        fw = stage1_walk_forward_splits(
            calendar,
            horizon=int(horizon),
            embargo=int(embargo_bars),
            lookback=int(lookback),
            folds=(DEFAULT_FOLDS[fid - 1],),
        )[0]
        val2_origins = fw.val2_end_idx - 1
        test_origins = fw.test_end_idx - 1
        val2_counts = np.sum(is_tradable[val2_origins], axis=0)
        test_counts = np.sum(is_tradable[test_origins], axis=0)

        n_active_tickers = int(np.sum(test_counts >= 2))
        inactive_tickers = [
            tickers[k]
            for k in range(n_tickers)
            if int(val2_counts[k]) == 0 or int(test_counts[k]) == 0
        ]
        fold_reports[fid] = {
            "n_tickers": n_tickers,
            "n_active_tickers": n_active_tickers,
            "inactive_tickers": inactive_tickers,
            "val2_bars": int(val2_origins.size),
            "test_bars": int(test_origins.size),
            "val2_start_date": str(calendar[int(val2_origins[0])].date()),
            "test_start_date": str(calendar[int(test_origins[0])].date()),
        }

    return {
        "n_tickers": n_tickers,
        "folds": fold_reports,
    }


def diagnose_inactive_ticker_causes(
    panel: Mapping[str, Any],
    inactive_tickers: Sequence[str],
    *,
    prices_dir: Path | None = None,
    eval_start_date: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Classify root causes for inactive tickers using panel flags and optional raw price CSVs."""
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    panel_tickers = [str(t) for t in np.asarray(panel["tickers"]).tolist()]
    is_tradable = np.asarray(panel["is_tradable_panel"], dtype=bool)
    ticker_to_idx = {t: idx for idx, t in enumerate(panel_tickers)}

    cutoff_ts = (
        pd.Timestamp(eval_start_date).tz_localize(None).normalize()
        if eval_start_date is not None
        else calendar[-1]
    )
    resolved_prices_dir = Path(prices_dir) if prices_dir is not None else None
    has_prices_dir = resolved_prices_dir is not None and resolved_prices_dir.is_dir()

    causes: dict[str, dict[str, Any]] = {}
    for raw_ticker in inactive_tickers:
        ticker = str(raw_ticker)
        col_idx = ticker_to_idx.get(ticker)
        if col_idx is not None:
            tradable_k = is_tradable[:, col_idx]
            panel_tradable_bars = int(np.sum(tradable_k))
            last_tradable_ts = calendar[tradable_k][-1] if panel_tradable_bars > 0 else None
            last_tradable_date = (
                str(last_tradable_ts.date()) if last_tradable_ts is not None else None
            )
        else:
            panel_tradable_bars = 0
            last_tradable_ts = None
            last_tradable_date = None

        entry: dict[str, Any] = {
            "panel_tradable_bars": panel_tradable_bars,
            "last_tradable_date": last_tradable_date,
        }

        if has_prices_dir:
            assert resolved_prices_dir is not None
            try:
                csv_path = _resolve_ticker_csv_path(resolved_prices_dir, ticker)
            except FileNotFoundError:
                entry.update(
                    {
                        "reason": "missing_csv",
                        "csv_path": None,
                        "raw_min_date": None,
                        "raw_max_date": None,
                        "raw_rows": 0,
                        "valid_ohlcv_rows": 0,
                    }
                )
                causes[ticker] = entry
                continue

            raw_df = pd.read_csv(csv_path)
            raw_rows = len(raw_df)
            col_map = {str(c).strip().lower(): str(c) for c in raw_df.columns}
            raw_min_date: str | None = None
            raw_max_date: str | None = None
            raw_max_ts: pd.Timestamp | None = None
            if "date" in col_map and raw_rows > 0:
                parsed_dates = _extract_normalized_dates(raw_df[col_map["date"]])
                valid_dates = parsed_dates[~parsed_dates.isna()]
                if len(valid_dates) > 0:
                    raw_min_date = str(valid_dates.min().date())
                    raw_max_ts = pd.Timestamp(valid_dates.max()).normalize()
                    raw_max_date = str(raw_max_ts.date())

            try:
                valid_df = load_ticker_ohlcv(resolved_prices_dir, ticker)
                valid_ohlcv_rows = len(valid_df)
            except (KeyError, ValueError):
                valid_ohlcv_rows = 0

            if valid_ohlcv_rows == 0:
                reason = "nan_or_invalid_ohlcv"
            elif raw_max_ts is None or raw_max_ts < cutoff_ts:
                reason = "date_coverage_ended_before_eval"
            else:
                reason = "non_tradable_in_eval_window"

            entry.update(
                {
                    "reason": reason,
                    "csv_path": str(csv_path),
                    "raw_min_date": raw_min_date,
                    "raw_max_date": raw_max_date,
                    "raw_rows": raw_rows,
                    "valid_ohlcv_rows": valid_ohlcv_rows,
                }
            )
            causes[ticker] = entry
        else:
            if panel_tradable_bars == 0:
                reason = "zero_tradable_in_panel"
            elif last_tradable_ts is None or last_tradable_ts < cutoff_ts:
                reason = "date_coverage_ended_before_eval"
            else:
                reason = "non_tradable_in_eval_window"
            entry["reason"] = reason
            causes[ticker] = entry

    return causes


def _summarize_news_slice(
    non_empty_slice: np.ndarray,
    counts_slice: np.ndarray,
    n_sessions: int,
    *,
    raw_counts_slice: np.ndarray | None = None,
    bag_mask_slice: np.ndarray | None = None,
    offhours_slice: np.ndarray | None = None,
) -> dict[str, Any]:
    n_tickers = int(non_empty_slice.shape[1]) if non_empty_slice.ndim == 2 else 0
    if n_sessions == 0 or n_tickers == 0:
        out: dict[str, Any] = {
            "n_sessions": n_sessions,
            "n_tickers": n_tickers,
            "non_empty_rate_overall": 0.0,
            "non_empty_rate_ticker_median": 0.0,
            "non_empty_rate_ticker_min": 0.0,
            "non_empty_rate_ticker_max": 0.0,
            "mean_articles_per_day": 0.0,
        }
        if raw_counts_slice is not None:
            out["mean_raw_articles_per_day"] = 0.0
            out["dedup_reduction_ratio"] = 0.0
        if offhours_slice is not None:
            out["offhours_slot_share"] = 0.0
        return out

    per_ticker = np.mean(non_empty_slice, axis=0)
    out = {
        "n_sessions": n_sessions,
        "n_tickers": n_tickers,
        "non_empty_rate_overall": float(np.mean(non_empty_slice)),
        "non_empty_rate_ticker_median": float(np.median(per_ticker)),
        "non_empty_rate_ticker_min": float(np.min(per_ticker)),
        "non_empty_rate_ticker_max": float(np.max(per_ticker)),
        "mean_articles_per_day": float(np.mean(counts_slice)),
    }
    if raw_counts_slice is not None:
        raw_total = float(np.sum(raw_counts_slice))
        dedup_total = float(np.sum(counts_slice))
        out["mean_raw_articles_per_day"] = float(np.mean(raw_counts_slice))
        out["dedup_reduction_ratio"] = (
            float(np.clip((raw_total - dedup_total) / raw_total, 0.0, 1.0))
            if raw_total > 0.0
            else 0.0
        )
    if offhours_slice is not None:
        if bag_mask_slice is not None:
            active_slots = int(np.sum(bag_mask_slice))
            out["offhours_slot_share"] = (
                float(np.sum((offhours_slice >= 0.5) & bag_mask_slice) / active_slots)
                if active_slots > 0
                else 0.0
            )
        else:
            out["offhours_slot_share"] = float(np.mean(offhours_slice >= 0.5))
    return out


def diagnose_text_bag_coverage(
    text_cache: Mapping[str, Any],
    panel: Mapping[str, Any] | None = None,
    *,
    folds: Sequence[int] = (1, 2, 3),
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
) -> dict[str, Any]:
    """Summarize daily news-bag density per fold/split across all and active tickers."""
    calendar = pd.DatetimeIndex(pd.to_datetime(text_cache["calendar"])).normalize()
    tickers = [str(t) for t in np.asarray(text_cache["tickers"]).tolist()]
    n_dates = len(calendar)
    n_tickers = len(tickers)

    has_bag_mask = "bag_mask" in text_cache and text_cache["bag_mask"] is not None
    has_msg_count = "msg_count" in text_cache and text_cache["msg_count"] is not None
    if not has_bag_mask and not has_msg_count:
        raise KeyError("text_cache must contain 'bag_mask' and/or 'msg_count'")

    bag_mask: np.ndarray | None = None
    if has_msg_count:
        msg_count = np.asarray(text_cache["msg_count"], dtype=np.int64)
        if msg_count.shape != (n_dates, n_tickers):
            raise ValueError(
                f"msg_count shape {msg_count.shape} does not match ({n_dates}, {n_tickers})"
            )
    if has_bag_mask:
        bag_mask = np.asarray(text_cache["bag_mask"], dtype=bool)
        if bag_mask.ndim != 3 or bag_mask.shape[:2] != (n_dates, n_tickers):
            raise ValueError(
                f"bag_mask shape {bag_mask.shape} does not match ({n_dates}, {n_tickers}, M)"
            )
        bag_non_empty = bag_mask.any(axis=-1)
    else:
        bag_non_empty = msg_count > 0

    if not has_msg_count:
        msg_count = bag_non_empty.astype(np.int64)

    raw_msg_count: np.ndarray | None = None
    if "raw_msg_count" in text_cache and text_cache["raw_msg_count"] is not None:
        raw_msg_count = np.asarray(text_cache["raw_msg_count"], dtype=np.int64)
        if raw_msg_count.shape != (n_dates, n_tickers):
            raise ValueError(
                f"raw_msg_count shape {raw_msg_count.shape} does not match ({n_dates}, {n_tickers})"
            )

    bag_is_offhours: np.ndarray | None = None
    if "bag_is_offhours" in text_cache and text_cache["bag_is_offhours"] is not None:
        bag_is_offhours = np.asarray(text_cache["bag_is_offhours"], dtype=np.float32)
        if bag_is_offhours.ndim != 3 or bag_is_offhours.shape[:2] != (n_dates, n_tickers):
            raise ValueError(
                f"bag_is_offhours shape {bag_is_offhours.shape} does not match ({n_dates}, {n_tickers}, M)"
            )

    non_empty = (msg_count > 0) | bag_non_empty

    panel_is_tradable: np.ndarray | None = None
    panel_ticker_map: dict[str, int] | None = None
    if panel is not None:
        panel_cal = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
        if not panel_cal.equals(calendar):
            raise ValueError("panel calendar does not match text_cache calendar")
        panel_tickers = [str(t) for t in np.asarray(panel["tickers"]).tolist()]
        panel_ticker_map = {t: idx for idx, t in enumerate(panel_tickers)}
        panel_is_tradable = np.asarray(panel["is_tradable_panel"], dtype=bool)

    fold_reports: dict[int, dict[str, Any]] = {}
    for raw_fid in folds:
        fid = int(raw_fid)
        if fid < 1 or fid > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported fold_id {fid}; expected 1..{len(DEFAULT_FOLDS)}")
        fw = stage1_walk_forward_splits(
            calendar,
            horizon=int(horizon),
            embargo=int(embargo_bars),
            lookback=int(lookback),
            folds=(DEFAULT_FOLDS[fid - 1],),
        )[0]

        active_col_indices: list[int] | None = None
        if panel_is_tradable is not None and panel_ticker_map is not None:
            val2_origins = fw.val2_end_idx - 1
            test_origins = fw.test_end_idx - 1
            active_col_indices = []
            for col_idx, ticker in enumerate(tickers):
                p_idx = panel_ticker_map.get(ticker)
                if p_idx is None:
                    continue
                val2_ok = int(np.sum(panel_is_tradable[val2_origins, p_idx])) > 0
                test_ok = int(np.sum(panel_is_tradable[test_origins, p_idx])) >= 2
                if val2_ok and test_ok:
                    active_col_indices.append(col_idx)

        splits_map = {
            "train": fw.train_end_idx - 1,
            "val1": fw.val1_end_idx - 1,
            "val2": fw.val2_end_idx - 1,
            "test": fw.test_end_idx - 1,
        }
        split_reports: dict[str, dict[str, Any]] = {}
        for split_name, origins in splits_map.items():
            n_sessions = int(origins.size)
            summary = _summarize_news_slice(
                non_empty[origins],
                msg_count[origins],
                n_sessions,
                raw_counts_slice=raw_msg_count[origins] if raw_msg_count is not None else None,
                bag_mask_slice=bag_mask[origins] if bag_mask is not None else None,
                offhours_slice=bag_is_offhours[origins] if bag_is_offhours is not None else None,
            )
            if active_col_indices is not None:
                if active_col_indices:
                    summary["active_tickers"] = _summarize_news_slice(
                        non_empty[origins][:, active_col_indices],
                        msg_count[origins][:, active_col_indices],
                        n_sessions,
                        raw_counts_slice=(
                            raw_msg_count[origins][:, active_col_indices]
                            if raw_msg_count is not None
                            else None
                        ),
                        bag_mask_slice=(
                            bag_mask[origins][:, active_col_indices]
                            if bag_mask is not None
                            else None
                        ),
                        offhours_slice=(
                            bag_is_offhours[origins][:, active_col_indices]
                            if bag_is_offhours is not None
                            else None
                        ),
                    )
                else:
                    m_cap = int(bag_mask.shape[2]) if bag_mask is not None else 0
                    summary["active_tickers"] = _summarize_news_slice(
                        np.empty((n_sessions, 0), dtype=bool),
                        np.empty((n_sessions, 0), dtype=np.int64),
                        n_sessions,
                        raw_counts_slice=(
                            np.empty((n_sessions, 0), dtype=np.int64)
                            if raw_msg_count is not None
                            else None
                        ),
                        bag_mask_slice=(
                            np.empty((n_sessions, 0, m_cap), dtype=bool)
                            if bag_mask is not None
                            else None
                        ),
                        offhours_slice=(
                            np.empty((n_sessions, 0, m_cap), dtype=np.float32)
                            if bag_is_offhours is not None
                            else None
                        ),
                    )
            split_reports[split_name] = summary

        fold_reports[fid] = split_reports

    return {
        "n_tickers": n_tickers,
        "folds": fold_reports,
    }


def _load_text_bag_diag_fields(cache_path: Path) -> dict[str, Any]:
    """Read lightweight metadata + bag_mask/msg_count without decompressing bag_embs."""
    with np.load(cache_path, allow_pickle=False) as npz:
        calendar = pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(
            dtype="datetime64[ns]"
        )
        out: dict[str, Any] = {
            "calendar": calendar,
            "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str),
            "fold_id": int(npz["fold_id"].item()),
            "bag_mask": np.asarray(npz["bag_mask"], dtype=bool),
            "msg_count": np.asarray(npz["msg_count"], dtype=np.int64),
        }
        if "layer_mode" in npz.files:
            out["layer_mode"] = str(npz["layer_mode"].item())
        if "raw_msg_count" in npz.files:
            out["raw_msg_count"] = np.asarray(npz["raw_msg_count"], dtype=np.int64)
        if "bag_is_offhours" in npz.files:
            out["bag_is_offhours"] = np.asarray(npz["bag_is_offhours"], dtype=np.float32)
        return out


def _log_text_bag_coverage_report(report: Mapping[str, Any], *, context: str) -> None:
    folds_map = report.get("folds", {})
    for fid, split_map in sorted(folds_map.items()):
        for split_name in ("train", "val1", "val2", "test"):
            stats = split_map.get(split_name)
            if not stats:
                continue
            active = stats.get("active_tickers")
            active_suffix = ""
            if isinstance(active, Mapping):
                active_suffix = (
                    f" | active({active['n_tickers']}): non_empty={active['non_empty_rate_overall']:.3f}"
                    f" mean_art={active['mean_articles_per_day']:.3f}"
                )
            log.info(
                "%s fold=%d split=%s (sessions=%d, tickers=%d): non_empty=%.3f "
                "ticker_med=%.3f min=%.3f max=%.3f mean_art=%.3f%s",
                context,
                int(fid),
                split_name,
                int(stats["n_sessions"]),
                int(stats["n_tickers"]),
                float(stats["non_empty_rate_overall"]),
                float(stats["non_empty_rate_ticker_median"]),
                float(stats["non_empty_rate_ticker_min"]),
                float(stats["non_empty_rate_ticker_max"]),
                float(stats["mean_articles_per_day"]),
                active_suffix,
            )


def _log_panel_coverage_report(report: Mapping[str, Any], *, context: str) -> None:
    folds_map = report.get("folds", {})
    for fid, info in sorted(folds_map.items()):
        log.info(
            "%s fold=%d: n_active_tickers=%d/%d (val2_bars=%d, test_bars=%d)",
            context,
            int(fid),
            int(info["n_active_tickers"]),
            int(info["n_tickers"]),
            int(info["val2_bars"]),
            int(info["test_bars"]),
        )
        inactive = info.get("inactive_tickers") or []
        if inactive:
            log.warning(
                "%s fold=%d inactive_tickers (zero is_tradable on Val-2 or Test): %s",
                context,
                int(fid),
                ", ".join(str(t) for t in inactive),
            )
            causes = info.get("inactive_causes") or {}
            for ticker in inactive:
                cause = causes.get(str(ticker))
                if not cause:
                    continue
                log.warning(
                    "%s fold=%d inactive_cause[%s]: reason=%s panel_tradable_bars=%s "
                    "last_tradable_date=%s raw_max_date=%s raw_rows=%s valid_ohlcv_rows=%s",
                    context,
                    int(fid),
                    ticker,
                    cause.get("reason"),
                    cause.get("panel_tradable_bars"),
                    cause.get("last_tradable_date"),
                    cause.get("raw_max_date"),
                    cause.get("raw_rows"),
                    cause.get("valid_ohlcv_rows"),
                )


def diagnose_existing_panel_caches(
    *,
    root: Path,
    ticker_set: str,
    folds: Sequence[int],
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
    layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
    prices_dir: Path | None = None,
) -> tuple[list[Path], dict[int, dict[str, Any]]]:
    """Load existing Stage 1 panel/text caches and log per-fold coverage & root-cause diagnostics."""
    checked_paths: list[Path] = []
    reports: dict[int, dict[str, Any]] = {}
    resolved_prices = prices_dir if prices_dir is not None else local_prices_dir(root)
    active_prices_dir = resolved_prices if resolved_prices.is_dir() else None

    for raw_fid in folds:
        fid = int(raw_fid)
        cache_path = stage1_panel_cache_path(root, ticker_set, fid)
        if not cache_path.is_file():
            raise FileNotFoundError(f"Stage 1 panel cache not found at {cache_path}")
        panel = load_stage1_panel_cache(cache_path)
        diag = diagnose_panel_tradable_coverage(
            panel,
            folds=(fid,),
            horizon=horizon,
            embargo_bars=embargo_bars,
            lookback=lookback,
        )
        fold_info = diag["folds"][fid]
        inactive = fold_info.get("inactive_tickers") or []
        if inactive:
            fold_info["inactive_causes"] = diagnose_inactive_ticker_causes(
                panel,
                inactive,
                prices_dir=active_prices_dir,
                eval_start_date=fold_info.get("test_start_date"),
            )
        _log_panel_coverage_report(diag, context=f"cache[{cache_path.name}]")

        text_cache_path = stage1_text_bag_cache_path(
            root, ticker_set, fid, layer_mode=layer_mode
        )
        if text_cache_path.is_file():
            text_meta = _load_text_bag_diag_fields(text_cache_path)
            text_diag = diagnose_text_bag_coverage(
                text_meta,
                panel=panel,
                folds=(fid,),
                horizon=horizon,
                embargo_bars=embargo_bars,
                lookback=lookback,
            )
            _log_text_bag_coverage_report(
                text_diag, context=f"cache[{text_cache_path.name}]"
            )
            fold_info["text_coverage"] = text_diag["folds"][fid]
        else:
            log.info(
                "Text-bag cache not found at %s; skipping text coverage diagnostics for fold=%d",
                text_cache_path,
                fid,
            )

        reports[fid] = fold_info
        checked_paths.append(cache_path)
    return checked_paths, reports


def prepare_stage1_caches(
    *,
    root: Path,
    tickers: Sequence[str],
    ticker_set: str,
    folds: Sequence[int],
    spy_path: Path | None = None,
    vix_path: Path | None = None,
    start_date: str | None = "2015-01-01",
    end_date: str | None = "2023-12-31",
    build_panel: bool = True,
    build_text: bool = True,
    news_source: str = "nasdaq_exteral_data",
    model_name: str = "ProsusAI/finbert",
    layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
    max_articles_per_day: int = 8,
    article_field: str = "Lsa_summary",
    article_fallback: str = "title",
    market_tz: str = "America/New_York",
    open_hour: int = 9,
    open_minute: int = 30,
    close_hour: int = 16,
    close_minute: int = 0,
    max_age_hours: float = 168.0,
    clean_english_only: bool = False,
    min_chars: int = 20,
    dedup_jaccard_threshold: float = 0.85,
    recover_missing_symbols: bool = False,
    use_ticker_aliases: bool = False,
    stratified_recency_pack: bool = True,
    batch_size: int = 32,
    max_length: int = 256,
    device: str | None = None,
    overwrite: bool = False,
    encoder_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
    exclude_non_equity: bool = True,
) -> list[Path]:
    """Build fold-isolated Stage 1 panel and/or FinBERT text-bag caches."""
    written_paths: list[Path] = []
    if not build_panel and not build_text:
        return written_paths

    prices_dir = local_prices_dir(root)
    spy_csv = _resolve_macro_csv(
        spy_path,
        (
            prices_dir / "SPY.csv",
            prices_dir / "spy.csv",
            root / "SPY.csv",
            root / "macro" / "SPY.csv",
            root / "Stock_price" / "SPY.csv",
        ),
        "SPY",
    )
    spy_df = _load_macro_df(spy_csv)

    ticker_list = [str(t) for t in tickers]
    if ticker_set.startswith("paper_clean") and exclude_non_equity:
        contaminated = [
            t for t in ticker_list if t.strip().upper() in NON_EQUITY_ETF_ETN_TICKERS
        ]
        if contaminated:
            log.warning(
                "%s tickers include non-equity symbols while exclude_non_equity=True: %s",
                ticker_set,
                contaminated,
            )
    panel: dict[str, Any] | None = None
    calendar: pd.DatetimeIndex | None = None

    if build_panel:
        vix_csv = _resolve_macro_csv(
            vix_path,
            (
                prices_dir / "VIX.csv",
                prices_dir / "^VIX.csv",
                prices_dir / "vix.csv",
                root / "VIX.csv",
                root / "macro" / "VIX.csv",
                root / "Stock_price" / "VIX.csv",
            ),
            "VIX",
        )
        vix_df = _load_macro_df(vix_csv)
        ticker_frames = {t: load_ticker_ohlcv(prices_dir, t) for t in ticker_list}
        panel = build_stage1_panel_arrays(
            ticker_frames,
            spy_df,
            vix_df,
            ticker_list,
            start_date=start_date,
            end_date=end_date,
        )
        try:
            diag = diagnose_panel_tradable_coverage(
                panel,
                folds=folds,
                horizon=horizon,
                embargo_bars=embargo_bars,
                lookback=lookback,
            )
            _log_panel_coverage_report(diag, context=f"panel[{ticker_set}]")
        except ValueError as exc:
            log.info("Skipping panel tradable coverage diagnostics: %s", exc)
        calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
        for fold_id in folds:
            out_path = stage1_panel_cache_path(root, ticker_set, int(fold_id))
            if out_path.is_file() and not overwrite:
                log.info("Panel cache exists, skipping: %s", out_path)
            else:
                save_stage1_panel_cache(out_path, panel)
                log.info("Saved Stage 1 panel cache: %s", out_path)
            written_paths.append(out_path)
    elif build_text:
        cal_idx = pd.DatetimeIndex(spy_df.index).normalize()
        if start_date is not None:
            cal_idx = cal_idx[cal_idx >= pd.Timestamp(start_date).normalize()]
        if end_date is not None:
            cal_idx = cal_idx[cal_idx <= pd.Timestamp(end_date).normalize()]
        calendar = cal_idx

    if build_text:
        assert calendar is not None
        if local_news_path(root, news_source).is_file():
            precache_news_for_tickers(
                root,
                news_source,
                ticker_list,
                recover_missing_symbols=recover_missing_symbols,
                clean_english_only=clean_english_only,
                min_chars=min_chars,
                use_ticker_aliases=use_ticker_aliases,
            )
        news_by_ticker = {
            t: _load_news_for_ticker(
                root,
                t,
                news_source,
                recover_missing_symbols=recover_missing_symbols,
                clean_english_only=clean_english_only,
                min_chars=min_chars,
                use_ticker_aliases=use_ticker_aliases,
            )
            for t in ticker_list
        }
        resolved_encoder: Callable[[Sequence[str]], np.ndarray]
        if encoder_fn is not None:
            resolved_encoder = encoder_fn
        else:
            def _finbert_encode(texts: Sequence[str]) -> np.ndarray:
                return extract_finbert_hidden_states(
                    texts,
                    model_name=model_name,
                    layer_mode=layer_mode,
                    batch_size=batch_size,
                    max_length=max_length,
                    device=device,
                )

            resolved_encoder = _finbert_encode

        for fold_id in folds:
            out_path = stage1_text_bag_cache_path(
                root, ticker_set, int(fold_id), layer_mode=layer_mode
            )
            if out_path.is_file() and not overwrite:
                log.info("Text-bag cache exists, skipping: %s", out_path)
            else:
                text_cache = build_fold_text_bag_cache(
                    news_by_ticker,
                    calendar,
                    ticker_list,
                    int(fold_id),
                    encoder_fn=resolved_encoder,
                    max_articles_per_day=max_articles_per_day,
                    article_field=article_field,
                    article_fallback=article_fallback,
                    market_tz=market_tz,
                    open_hour=open_hour,
                    open_minute=open_minute,
                    close_hour=close_hour,
                    close_minute=close_minute,
                    max_age_hours=max_age_hours,
                    clean_english_only=clean_english_only,
                    min_chars=min_chars,
                    dedup_jaccard_threshold=dedup_jaccard_threshold,
                    stratified_recency_pack=stratified_recency_pack,
                )
                save_stage1_text_bag_cache(out_path, text_cache)
                log.info("Saved Stage 1 text-bag cache: %s", out_path)
            written_paths.append(out_path)

    return written_paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Stage 1 synchronized panel and fold-isolated FinBERT text-bag caches."
    )
    parser.add_argument("--config", default="configs/data/fnspid_stage1.yaml")
    parser.add_argument("--root", default=None, help="Override FNSPID data root directory.")
    parser.add_argument(
        "--ticker-set",
        default="paper",
        choices=["dev", "paper", "paper_clean", "paper_clean_300"],
    )
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--spy-path", type=Path, default=None)
    parser.add_argument("--vix-path", type=Path, default=None)
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--skip-panel", action="store_true")
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument(
        "--scan-clean-universe",
        action="store_true",
        help="Scan prices_dir to build and save the causal paper_clean universe manifest.",
    )
    parser.add_argument("--clean-universe-size", type=int, default=None)
    parser.add_argument("--min-valid-ratio", type=float, default=None)
    parser.add_argument("--clean-universe-manifest", type=Path, default=None)
    parser.add_argument(
        "--exclude-non-equity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Exclude non-equity ETFs/ETNs/trusts when scanning paper_clean universe.",
    )
    parser.add_argument(
        "--layer-mode",
        default=None,
        choices=["layer11", "scalar_mix"],
    )
    parser.add_argument("--max-articles-per-day", type=int, default=None)
    parser.add_argument("--open-time", default=None)
    parser.add_argument("--close-time", default=None)
    parser.add_argument("--max-age-hours", type=float, default=None)
    parser.add_argument(
        "--clean-english-only",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--min-chars", type=int, default=None)
    parser.add_argument("--dedup-jaccard-threshold", type=float, default=None)
    parser.add_argument(
        "--recover-missing-symbols",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--use-ticker-aliases",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--stratified-recency-pack",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--article-field", default="Lsa_summary")
    parser.add_argument("--article-fallback", default="title")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--diagnose-only",
        action="store_true",
        help="Inspect existing panel caches and report per-fold active/inactive tickers without rebuilding.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    cfg = OmegaConf.load(args.config)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected DictConfig from {args.config}, got {type(cfg)!r}")

    root = Path(args.root).resolve() if args.root else resolve_data_root(str(cfg.root))
    folds = [int(f) for f in (args.folds if args.folds is not None else cfg.folds)]
    horizon = int(cfg.get("horizon", 10))
    embargo_bars = int(cfg.get("embargo_bars", 14))
    lookback = int(cfg.get("lookback_T", 96))

    text_cfg = cfg.get("text", {})
    text_enabled = bool(text_cfg.get("enabled", True))
    layer_mode: Literal["layer11", "scalar_mix"] = str(
        args.layer_mode or text_cfg.get("layer_mode", "layer11")
    )  # type: ignore[assignment]

    if args.diagnose_only:
        checked_paths, _ = diagnose_existing_panel_caches(
            root=root,
            ticker_set=args.ticker_set,
            folds=folds,
            horizon=horizon,
            embargo_bars=embargo_bars,
            lookback=lookback,
            layer_mode=layer_mode,
        )
        return checked_paths

    exclude_non_equity = _resolve_clean_exclude_non_equity(
        cfg, args.exclude_non_equity
    )

    tickers, written_manifest = resolve_ticker_universe(
        cfg,
        root=root,
        ticker_set=args.ticker_set,
        folds=folds,
        start_date=args.start_date,
        end_date=args.end_date,
        horizon=horizon,
        embargo_bars=embargo_bars,
        lookback=lookback,
        spy_path=args.spy_path,
        scan_clean_universe=bool(args.scan_clean_universe),
        clean_universe_size=args.clean_universe_size,
        min_valid_ratio=args.min_valid_ratio,
        clean_universe_manifest=args.clean_universe_manifest,
        exclude_non_equity=exclude_non_equity,
        overwrite=bool(args.overwrite),
    )

    build_panel = not args.skip_panel
    build_text = (not args.skip_text) and text_enabled
    if not build_panel and not build_text:
        return [written_manifest] if written_manifest is not None else []

    model_name = str(args.model_name or text_cfg.get("encoder", "ProsusAI/finbert"))
    market_tz = str(text_cfg.get("market_tz", "America/New_York"))
    open_hour, open_minute = _parse_hhmm_time(
        str(args.open_time or text_cfg.get("open_time", "09:30")),
        label="open_time",
    )
    close_hour, close_minute = _parse_hhmm_time(
        str(args.close_time or text_cfg.get("close_time", "16:00")),
        label="close_time",
    )
    max_articles_per_day = int(
        args.max_articles_per_day
        if args.max_articles_per_day is not None
        else text_cfg.get("max_articles_per_day", 8)
    )
    max_age_hours = float(
        args.max_age_hours
        if args.max_age_hours is not None
        else text_cfg.get("max_age_hours", 168.0)
    )
    clean_english_only = bool(
        args.clean_english_only
        if args.clean_english_only is not None
        else text_cfg.get("clean_english_only", True)
    )
    min_chars = int(
        args.min_chars
        if args.min_chars is not None
        else text_cfg.get("min_chars", 20)
    )
    dedup_jaccard_threshold = float(
        args.dedup_jaccard_threshold
        if args.dedup_jaccard_threshold is not None
        else text_cfg.get("dedup_jaccard_threshold", 0.85)
    )
    recover_missing_symbols = bool(
        args.recover_missing_symbols
        if args.recover_missing_symbols is not None
        else text_cfg.get("recover_missing_symbols", False)
    )
    use_ticker_aliases = bool(
        args.use_ticker_aliases
        if args.use_ticker_aliases is not None
        else text_cfg.get("use_ticker_aliases", True)
    )
    stratified_recency_pack = bool(
        args.stratified_recency_pack
        if args.stratified_recency_pack is not None
        else text_cfg.get("stratified_recency_pack", True)
    )
    news_source = str(cfg.get("news_source", "nasdaq_exteral_data"))

    return prepare_stage1_caches(
        root=root,
        tickers=tickers,
        ticker_set=args.ticker_set,
        folds=folds,
        spy_path=args.spy_path,
        vix_path=args.vix_path,
        start_date=args.start_date,
        end_date=args.end_date,
        build_panel=build_panel,
        build_text=build_text,
        news_source=news_source,
        model_name=model_name,
        layer_mode=layer_mode,
        max_articles_per_day=max_articles_per_day,
        article_field=args.article_field,
        article_fallback=args.article_fallback,
        market_tz=market_tz,
        open_hour=open_hour,
        open_minute=open_minute,
        close_hour=close_hour,
        close_minute=close_minute,
        max_age_hours=max_age_hours,
        clean_english_only=clean_english_only,
        min_chars=min_chars,
        dedup_jaccard_threshold=dedup_jaccard_threshold,
        recover_missing_symbols=recover_missing_symbols,
        use_ticker_aliases=use_ticker_aliases,
        stratified_recency_pack=stratified_recency_pack,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        overwrite=args.overwrite,
        horizon=horizon,
        embargo_bars=embargo_bars,
        lookback=lookback,
        exclude_non_equity=exclude_non_equity,
    )


if __name__ == "__main__":
    main()
