"""CLI to build Stage 1 synchronized panel and fold-isolated text-bag caches."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from omegaconf import DictConfig, OmegaConf

from src.data.paths import local_news_path, local_prices_dir, resolve_data_root
from src.data.stage1_cache import (
    NON_EQUITY_ETF_ETN_TICKERS,
    _extract_normalized_dates,
    _resolve_ticker_csv_path,
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    extract_finbert_hidden_states,
    load_clean_universe_manifest,
    load_news_for_ticker,
    load_stage1_panel_cache,
    load_ticker_ohlcv,
    precache_news_for_tickers,
    save_clean_universe_manifest,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    select_clean_liquid_universe,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.stage1.registry import get_embedding_provider_cls

log = logging.getLogger(__name__)


def _resolve_macro_csv(explicit: Path | None, candidates: Sequence[Path], label: str) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"{label} CSV not found at {explicit}")
        return explicit
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not locate {label} CSV; searched: {', '.join(str(p) for p in candidates)}")


def _load_macro_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    col_map = {str(c).strip().lower(): str(c) for c in df.columns}
    if "date" not in col_map:
        raise KeyError(f"{path} missing 'Date' column; columns={list(df.columns)}")
    date_col = col_map["date"]
    parsed = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df = df.loc[~parsed.isna()].copy()
    df[date_col] = pd.DatetimeIndex(parsed[~parsed.isna()]).tz_convert(None).normalize()
    return df.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last").set_index(date_col)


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


def _resolve_clean_universe_manifest_path(cfg: DictConfig, root: Path, cli_manifest: Path | None = None, *, ticker_set: str = "paper_clean") -> Path:
    if cli_manifest is not None:
        return Path(cli_manifest)
    default_name = f"{ticker_set}_universe.json" if ticker_set.startswith("paper_clean") else "paper_clean_universe.json"
    default_path = Path(root) / "cache" / default_name
    raw_c = OmegaConf.to_container(cfg, resolve=False)
    if isinstance(raw_c, Mapping) and isinstance(rv := (raw_c.get("universe_manifest") or raw_c.get("clean_universe_manifest")), str) and rv.strip():
        cand = Path(rv.strip().replace("${data.root}", str(root)).replace("${root}", str(root)))
        return default_path if (ticker_set == "paper_clean_300" and cand.name == "paper_clean_universe.json") else cand
    return default_path


def _load_spy_df_for_root(root: Path, spy_path: Path | None = None) -> pd.DataFrame:
    pdir = local_prices_dir(root)
    return _load_macro_df(_resolve_macro_csv(spy_path, (pdir / "SPY.csv", pdir / "spy.csv", root / "SPY.csv", root / "macro" / "SPY.csv", root / "Stock_price" / "SPY.csv"), "SPY"))


def _resolve_clean_exclude_non_equity(cfg: DictConfig, cli_value: bool | None = None) -> bool:
    if cli_value is not None:
        return bool(cli_value)
    d_sub = cfg.get("data")
    if isinstance(d_sub, (DictConfig, Mapping)) and d_sub.get("clean_exclude_non_equity") is not None:
        return bool(d_sub.get("clean_exclude_non_equity"))
    return bool(cfg.get("clean_exclude_non_equity")) if cfg.get("clean_exclude_non_equity") is not None else True


def resolve_ticker_universe(
    cfg: DictConfig, *, root: Path, ticker_set: str, folds: Sequence[int], start_date: str = "2015-01-01",
    end_date: str = "2023-12-31", horizon: int = 10, embargo_bars: int = 14, lookback: int = 60,
    spy_path: Path | None = None, scan_clean_universe: bool = False, clean_universe_size: int | None = None,
    min_valid_ratio: float | None = None, clean_universe_manifest: Path | None = None,
    exclude_non_equity: bool | None = None, overwrite: bool = False,
    custom_tickers: Sequence[str] | None = None, manifest_json: Path | None = None,
    no_survivor_filter: bool = False,
) -> tuple[list[str], Path | None]:
    """Resolve ticker list for ``dev``, ``paper``, ``paper_clean``, ``paper_clean_300``, or custom/OOD manifests."""
    if custom_tickers:
        deduped = list(dict.fromkeys(str(t).strip().upper() for t in custom_tickers if str(t).strip()))
        if not deduped:
            raise ValueError("--custom-tickers provided but empty after normalization")
        return deduped, None
    if manifest_json is not None:
        loaded_m = load_clean_universe_manifest(manifest_json)
        deduped_m = list(dict.fromkeys(str(t).strip().upper() for t in loaded_m.get("tickers", []) if str(t).strip()))
        if not deduped_m:
            raise ValueError(f"Manifest JSON at {manifest_json} contains 0 tickers")
        return deduped_m, Path(manifest_json)
    cfg_sz = int(cfg.get("clean_universe_size", 100))
    target_size = int(clean_universe_size) if clean_universe_size is not None else (300 if (ticker_set == "paper_clean_300" and cfg_sz == 100) else cfg_sz)
    valid_ratio = float(min_valid_ratio if min_valid_ratio is not None else cfg.get("clean_min_valid_ratio", 0.98))
    res_excl = _resolve_clean_exclude_non_equity(cfg, exclude_non_equity)
    manifest_path = _resolve_clean_universe_manifest_path(cfg, root, clean_universe_manifest, ticker_set=ticker_set)
    written: Path | None = None

    if scan_clean_universe:
        manifest = select_clean_liquid_universe(
            local_prices_dir(root), _load_spy_df_for_root(root, spy_path=spy_path),
            start_date=start_date, end_date=end_date, target_size=target_size, min_valid_ratio=valid_ratio,
            folds=folds, horizon=horizon, embargo_bars=embargo_bars, lookback=max(int(lookback), 120),
            exclude_non_equity=res_excl, skip_survivor_filter=bool(no_survivor_filter),
        )
        written = save_clean_universe_manifest(manifest_path, manifest)

    if ticker_set == "dev" and (dev_t := cfg.get("dev_tickers")):
        return [str(t) for t in dev_t], written
    if ticker_set in ("dev", "paper"):
        return [str(t) for t in cfg.tickers[ticker_set]], written
    if ticker_set not in ("paper_clean", "paper_clean_300"):
        raise ValueError(f"Unsupported ticker_set {ticker_set!r}")
    if cfg_clean := [str(t) for t in cfg.get("tickers", {}).get(ticker_set, [])]:
        return cfg_clean, written

    if manifest_path.is_file():
        loaded = load_clean_universe_manifest(manifest_path)
        tickers = [str(t) for t in loaded.get("tickers", [])]
        if scan_clean_universe:
            if not tickers:
                raise ValueError(f"Clean universe manifest at {manifest_path} contains 0 tickers")
            return tickers, written
        contam = [t for t in tickers if t.strip().upper() in NON_EQUITY_ETF_ETN_TICKERS]
        needs_rebuild = res_excl and (loaded.get("exclude_non_equity") is False or bool(contam))
        pdir = local_prices_dir(root)
        if needs_rebuild and not pdir.is_dir():
            raise ValueError(f"Contaminated manifest at {manifest_path} ({contam}) and prices_dir {pdir} unavailable")
        if not needs_rebuild and not (overwrite and pdir.is_dir()):
            if not tickers:
                raise ValueError(f"Clean universe manifest at {manifest_path} contains 0 tickers")
            return tickers, written

    manifest = select_clean_liquid_universe(
        local_prices_dir(root), _load_spy_df_for_root(root, spy_path=spy_path),
        start_date=start_date, end_date=end_date, target_size=target_size, min_valid_ratio=valid_ratio,
        folds=folds, horizon=horizon, embargo_bars=embargo_bars, lookback=max(int(lookback), 120),
        exclude_non_equity=res_excl, skip_survivor_filter=bool(no_survivor_filter),
    )
    written = save_clean_universe_manifest(manifest_path, manifest)
    tickers = [str(t) for t in manifest["tickers"]]
    if not tickers:
        raise ValueError(f"select_clean_liquid_universe selected 0 tickers from {local_prices_dir(root)}")
    return tickers, written


def diagnose_panel_tradable_coverage(panel: Mapping[str, Any], *, folds: Sequence[int] = (1, 2, 3), horizon: int = 10, embargo_bars: int = 14, lookback: int = 60) -> dict[str, Any]:
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    tickers = [str(t) for t in np.asarray(panel["tickers"]).tolist()]
    is_trad = np.asarray(panel["is_tradable_panel"], dtype=bool)
    n_tickers = len(tickers)
    if is_trad.shape != (len(calendar), n_tickers):
        raise ValueError(f"is_tradable_panel shape {is_trad.shape} != ({len(calendar)}, {n_tickers})")
    fold_reports: dict[int, dict[str, Any]] = {}
    for raw_fid in folds:
        fid = int(raw_fid)
        if fid < 1 or fid > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported fold_id {fid}")
        fw = stage1_walk_forward_splits(calendar, horizon=int(horizon), embargo=int(embargo_bars), lookback=int(lookback), folds=(DEFAULT_FOLDS[fid - 1],))[0]
        v2_o, te_o = fw.val2_end_idx - 1, fw.test_end_idx - 1
        v2_c, te_c = np.sum(is_trad[v2_o], axis=0), np.sum(is_trad[te_o], axis=0)
        fold_reports[fid] = {
            "n_tickers": n_tickers, "n_active_tickers": int(np.sum(te_c >= 2)),
            "inactive_tickers": [tickers[k] for k in range(n_tickers) if int(v2_c[k]) == 0 or int(te_c[k]) == 0],
            "val2_bars": int(v2_o.size), "test_bars": int(te_o.size),
            "val2_start_date": str(calendar[int(v2_o[0])].date()), "test_start_date": str(calendar[int(te_o[0])].date()),
        }
    return {"n_tickers": n_tickers, "folds": fold_reports}


def diagnose_inactive_ticker_causes(panel: Mapping[str, Any], inactive_tickers: Sequence[str], *, prices_dir: Path | None = None, eval_start_date: str | None = None) -> dict[str, dict[str, Any]]:
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    p_tickers = [str(t) for t in np.asarray(panel["tickers"]).tolist()]
    is_trad = np.asarray(panel["is_tradable_panel"], dtype=bool)
    t_map = {t: idx for idx, t in enumerate(p_tickers)}
    cutoff = pd.Timestamp(eval_start_date).tz_localize(None).normalize() if eval_start_date is not None else calendar[-1]
    res_pdir = Path(prices_dir) if prices_dir is not None else None
    has_pdir = res_pdir is not None and res_pdir.is_dir()

    causes: dict[str, dict[str, Any]] = {}
    for raw_t in inactive_tickers:
        t = str(raw_t)
        c_idx = t_map.get(t)
        p_bars = int(np.sum(is_trad[:, c_idx])) if c_idx is not None else 0
        last_ts = calendar[is_trad[:, c_idx]][-1] if (c_idx is not None and p_bars > 0) else None
        entry: dict[str, Any] = {"panel_tradable_bars": p_bars, "last_tradable_date": str(last_ts.date()) if last_ts is not None else None}
        if has_pdir:
            assert res_pdir is not None
            try:
                csv_p = _resolve_ticker_csv_path(res_pdir, t)
            except FileNotFoundError:
                entry.update({"reason": "missing_csv", "csv_path": None, "raw_min_date": None, "raw_max_date": None, "raw_rows": 0, "valid_ohlcv_rows": 0})
                causes[t] = entry
                continue
            raw_df = pd.read_csv(csv_p)
            col_map = {str(c).strip().lower(): str(c) for c in raw_df.columns}
            r_min, r_max, r_max_ts = None, None, None
            if "date" in col_map and len(raw_df) > 0:
                vd = _extract_normalized_dates(raw_df[col_map["date"]])
                vd = vd[~vd.isna()]
                if len(vd) > 0:
                    r_min, r_max_ts = str(vd.min().date()), pd.Timestamp(vd.max()).normalize()
                    r_max = str(r_max_ts.date())
            try:
                v_rows = len(load_ticker_ohlcv(res_pdir, t))
            except (KeyError, ValueError):
                v_rows = 0
            reason = "nan_or_invalid_ohlcv" if v_rows == 0 else ("date_coverage_ended_before_eval" if (r_max_ts is None or r_max_ts < cutoff) else "non_tradable_in_eval_window")
            entry.update({"reason": reason, "csv_path": str(csv_p), "raw_min_date": r_min, "raw_max_date": r_max, "raw_rows": len(raw_df), "valid_ohlcv_rows": v_rows})
        else:
            entry["reason"] = "zero_tradable_in_panel" if p_bars == 0 else ("date_coverage_ended_before_eval" if (last_ts is None or last_ts < cutoff) else "non_tradable_in_eval_window")
        causes[t] = entry
    return causes


def _summarize_news_slice(non_empty: np.ndarray, counts: np.ndarray, n_sessions: int, *, raw_counts: np.ndarray | None = None, bag_mask: np.ndarray | None = None, offhours: np.ndarray | None = None) -> dict[str, Any]:
    n_t = int(non_empty.shape[1]) if non_empty.ndim == 2 else 0
    if n_sessions == 0 or n_t == 0:
        out: dict[str, Any] = {"n_sessions": n_sessions, "n_tickers": n_t, "non_empty_rate_overall": 0.0, "non_empty_rate_ticker_median": 0.0, "non_empty_rate_ticker_min": 0.0, "non_empty_rate_ticker_max": 0.0, "mean_articles_per_day": 0.0}
        if raw_counts is not None:
            out["mean_raw_articles_per_day"], out["dedup_reduction_ratio"] = 0.0, 0.0
        if offhours is not None:
            out["offhours_slot_share"] = 0.0
        return out
    pt = np.mean(non_empty, axis=0)
    out = {"n_sessions": n_sessions, "n_tickers": n_t, "non_empty_rate_overall": float(np.mean(non_empty)), "non_empty_rate_ticker_median": float(np.median(pt)), "non_empty_rate_ticker_min": float(np.min(pt)), "non_empty_rate_ticker_max": float(np.max(pt)), "mean_articles_per_day": float(np.mean(counts))}
    if raw_counts is not None:
        rt, dt = float(np.sum(raw_counts)), float(np.sum(counts))
        out["mean_raw_articles_per_day"] = float(np.mean(raw_counts))
        out["dedup_reduction_ratio"] = float(np.clip((rt - dt) / rt, 0.0, 1.0)) if rt > 0.0 else 0.0
    if offhours is not None:
        if bag_mask is not None:
            act = int(np.sum(bag_mask))
            out["offhours_slot_share"] = float(np.sum((offhours >= 0.5) & bag_mask) / act) if act > 0 else 0.0
        else:
            out["offhours_slot_share"] = float(np.mean(offhours >= 0.5))
    return out


def diagnose_text_bag_coverage(text_cache: Mapping[str, Any], panel: Mapping[str, Any] | None = None, *, folds: Sequence[int] = (1, 2, 3), horizon: int = 10, embargo_bars: int = 14, lookback: int = 60) -> dict[str, Any]:
    cal = pd.DatetimeIndex(pd.to_datetime(text_cache["calendar"])).normalize()
    tickers = [str(t) for t in np.asarray(text_cache["tickers"]).tolist()]
    n_d, n_t = len(cal), len(tickers)
    has_bm = text_cache.get("bag_mask") is not None
    has_mc = text_cache.get("msg_count") is not None
    if not has_bm and not has_mc:
        raise KeyError("text_cache must contain 'bag_mask' and/or 'msg_count'")
    bag_mask = np.asarray(text_cache["bag_mask"], dtype=bool) if has_bm else None
    if bag_mask is not None and (bag_mask.ndim != 3 or bag_mask.shape[:2] != (n_d, n_t)):
        raise ValueError("bag_mask shape mismatch")
    msg_count = np.asarray(text_cache["msg_count"], dtype=np.int64) if has_mc else bag_mask.any(axis=-1).astype(np.int64)  # type: ignore[union-attr]
    if msg_count.shape != (n_d, n_t):
        raise ValueError("msg_count shape mismatch")
    raw_mc = np.asarray(text_cache["raw_msg_count"], dtype=np.int64) if text_cache.get("raw_msg_count") is not None else None
    offh = np.asarray(text_cache["bag_is_offhours"], dtype=np.float32) if text_cache.get("bag_is_offhours") is not None else None
    if (raw_mc is not None and raw_mc.shape != (n_d, n_t)) or (offh is not None and (offh.ndim != 3 or offh.shape[:2] != (n_d, n_t))):
        raise ValueError("raw_msg_count or bag_is_offhours shape mismatch")
    non_empty = (msg_count > 0) | (bag_mask.any(axis=-1) if bag_mask is not None else (msg_count > 0))

    p_trad: np.ndarray | None = None
    p_map: dict[str, int] | None = None
    if panel is not None:
        if not pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize().equals(cal):
            raise ValueError("panel calendar does not match text_cache calendar")
        p_map = {str(t): idx for idx, t in enumerate(np.asarray(panel["tickers"]).tolist())}
        p_trad = np.asarray(panel["is_tradable_panel"], dtype=bool)

    fold_reports: dict[int, dict[str, Any]] = {}
    for raw_fid in folds:
        fid = int(raw_fid)
        if fid < 1 or fid > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported fold_id {fid}")
        fw = stage1_walk_forward_splits(cal, horizon=int(horizon), embargo=int(embargo_bars), lookback=int(lookback), folds=(DEFAULT_FOLDS[fid - 1],))[0]
        act_cols: list[int] | None = None
        if p_trad is not None and p_map is not None:
            v2_o, te_o = fw.val2_end_idx - 1, fw.test_end_idx - 1
            act_cols = [c for c, t in enumerate(tickers) if (pi := p_map.get(t)) is not None and int(np.sum(p_trad[v2_o, pi])) > 0 and int(np.sum(p_trad[te_o, pi])) >= 2]
        split_rep: dict[str, dict[str, Any]] = {}
        for s_name, orig in (("train", fw.train_end_idx - 1), ("val1", fw.val1_end_idx - 1), ("val2", fw.val2_end_idx - 1), ("test", fw.test_end_idx - 1)):
            ns = int(orig.size)
            summ = _summarize_news_slice(
                non_empty[orig], msg_count[orig], ns,
                raw_counts=raw_mc[orig] if raw_mc is not None else None,
                bag_mask=bag_mask[orig] if bag_mask is not None else None,
                offhours=offh[orig] if offh is not None else None,
            )
            if act_cols is not None:
                cols = act_cols
                m_cap = int(bag_mask.shape[2]) if bag_mask is not None else 0
                summ["active_tickers"] = _summarize_news_slice(
                    non_empty[orig][:, cols] if cols else np.empty((ns, 0), dtype=bool),
                    msg_count[orig][:, cols] if cols else np.empty((ns, 0), dtype=np.int64),
                    ns,
                    raw_counts=(raw_mc[orig][:, cols] if cols else np.empty((ns, 0), dtype=np.int64)) if raw_mc is not None else None,
                    bag_mask=(bag_mask[orig][:, cols] if cols else np.empty((ns, 0, m_cap), dtype=bool)) if bag_mask is not None else None,
                    offhours=(offh[orig][:, cols] if cols else np.empty((ns, 0, m_cap), dtype=np.float32)) if offh is not None else None,
                )
            split_rep[s_name] = summ
        fold_reports[fid] = split_rep
    return {"n_tickers": n_t, "folds": fold_reports}


def diagnose_existing_panel_caches(*, root: Path, ticker_set: str, folds: Sequence[int], horizon: int = 10, embargo_bars: int = 14, lookback: int = 60, layer_mode: Literal["layer11", "scalar_mix"] = "layer11", prices_dir: Path | None = None) -> tuple[list[Path], dict[int, dict[str, Any]]]:
    checked: list[Path] = []
    reports: dict[int, dict[str, Any]] = {}
    res_p = prices_dir if prices_dir is not None else local_prices_dir(root)
    act_pdir = res_p if res_p.is_dir() else None
    for raw_fid in folds:
        fid = int(raw_fid)
        c_path = stage1_panel_cache_path(root, ticker_set, fid)
        if not c_path.is_file():
            raise FileNotFoundError(f"Stage 1 panel cache not found at {c_path}")
        panel = load_stage1_panel_cache(c_path)
        f_info = diagnose_panel_tradable_coverage(panel, folds=(fid,), horizon=horizon, embargo_bars=embargo_bars, lookback=lookback)["folds"][fid]
        if inact := (f_info.get("inactive_tickers") or []):
            f_info["inactive_causes"] = diagnose_inactive_ticker_causes(panel, inact, prices_dir=act_pdir, eval_start_date=f_info.get("test_start_date"))
        t_path = stage1_text_bag_cache_path(root, ticker_set, fid, layer_mode=layer_mode)
        if t_path.is_file():
            with np.load(t_path, allow_pickle=False) as npz:
                t_meta: dict[str, Any] = {
                    "calendar": pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(dtype="datetime64[ns]"),
                    "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str),
                    "fold_id": int(npz["fold_id"].item()),
                    "bag_mask": np.asarray(npz["bag_mask"], dtype=bool),
                    "msg_count": np.asarray(npz["msg_count"], dtype=np.int64),
                }
                if "raw_msg_count" in npz.files:
                    t_meta["raw_msg_count"] = np.asarray(npz["raw_msg_count"], dtype=np.int64)
                if "bag_is_offhours" in npz.files:
                    t_meta["bag_is_offhours"] = np.asarray(npz["bag_is_offhours"], dtype=np.float32)
            f_info["text_coverage"] = diagnose_text_bag_coverage(t_meta, panel=panel, folds=(fid,), horizon=horizon, embargo_bars=embargo_bars, lookback=lookback)["folds"][fid]
        reports[fid] = f_info
        checked.append(c_path)
    return checked, reports


def prepare_stage1_caches(
    *, root: Path, tickers: Sequence[str], ticker_set: str, folds: Sequence[int],
    spy_path: Path | None = None, vix_path: Path | None = None,
    start_date: str | None = "2015-01-01", end_date: str | None = "2023-12-31",
    build_panel: bool = True, build_text: bool = True, news_source: str = "nasdaq_exteral_data",
    embedding_provider: str = "finbert", raw_dim: int | None = None,
    model_name: str = "ProsusAI/finbert", layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
    max_articles_per_day: int = 8, article_field: str = "Lsa_summary", article_fallback: str = "title",
    market_tz: str = "America/New_York", open_hour: int = 9, open_minute: int = 30,
    close_hour: int = 16, close_minute: int = 0, max_age_hours: float = 168.0,
    clean_english_only: bool = False, min_chars: int = 20, dedup_jaccard_threshold: float = 0.85,
    recover_missing_symbols: bool = False, use_ticker_aliases: bool = False, stratified_recency_pack: bool = True,
    batch_size: int = 32, max_length: int = 256, device: str | None = None, overwrite: bool = False,
    encoder_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    horizon: int = 10, embargo_bars: int = 14, lookback: int = 60, exclude_non_equity: bool = True,
) -> list[Path]:
    """Build fold-isolated Stage 1 panel and/or text-bag caches."""
    written: list[Path] = []
    if not build_panel and not build_text:
        return written
    prices_dir = local_prices_dir(root)
    spy_df = _load_spy_df_for_root(root, spy_path=spy_path)
    ticker_list = [str(t) for t in tickers]
    calendar: pd.DatetimeIndex | None = None

    if build_panel:
        vix_csv = _resolve_macro_csv(vix_path, (prices_dir / "VIX.csv", prices_dir / "^VIX.csv", prices_dir / "vix.csv", root / "VIX.csv", root / "macro" / "VIX.csv", root / "Stock_price" / "VIX.csv"), "VIX")
        panel = build_stage1_panel_arrays({t: load_ticker_ohlcv(prices_dir, t) for t in ticker_list}, spy_df, _load_macro_df(vix_csv), ticker_list, start_date=start_date, end_date=end_date)
        calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
        for fold_id in folds:
            out_path = stage1_panel_cache_path(root, ticker_set, int(fold_id))
            if not out_path.is_file() or overwrite:
                save_stage1_panel_cache(out_path, panel)
            written.append(out_path)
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
            precache_news_for_tickers(root, news_source, ticker_list, recover_missing_symbols=recover_missing_symbols, clean_english_only=clean_english_only, min_chars=min_chars, use_ticker_aliases=use_ticker_aliases)
        news_by_ticker = {
            t: load_news_for_ticker(root, t, news_source, recover_missing_symbols=recover_missing_symbols, clean_english_only=clean_english_only, min_chars=min_chars, use_ticker_aliases=use_ticker_aliases)
            for t in ticker_list
        }
        prov_name = str(embedding_provider).strip() or "finbert"
        resolved_dim = raw_dim
        if encoder_fn is not None:
            resolved_encoder = encoder_fn
        elif prov_name == "finbert":
            resolved_dim = 768 if resolved_dim is None else int(resolved_dim)
            resolved_encoder = lambda texts: extract_finbert_hidden_states(texts, model_name=model_name, layer_mode=layer_mode, batch_size=batch_size, max_length=max_length, device=device)
        else:
            prov_cls = get_embedding_provider_cls(prov_name)
            kw: dict[str, Any] = {"model_name": model_name, "batch_size": batch_size, "max_length": max_length, "device": device}
            if resolved_dim is not None:
                kw["raw_dim"] = int(resolved_dim)
            prov_inst = prov_cls(**kw)
            resolved_dim = int(prov_inst.raw_dim)
            resolved_encoder = prov_inst.encode_texts

        for fold_id in folds:
            out_path = stage1_text_bag_cache_path(root, ticker_set, int(fold_id), layer_mode=layer_mode)
            if not out_path.is_file() or overwrite:
                text_cache = build_fold_text_bag_cache(
                    news_by_ticker, calendar, ticker_list, int(fold_id),
                    encoder_fn=resolved_encoder, embedding_provider=prov_name, raw_dim=resolved_dim,
                    max_articles_per_day=max_articles_per_day, article_field=article_field, article_fallback=article_fallback,
                    market_tz=market_tz, open_hour=open_hour, open_minute=open_minute, close_hour=close_hour, close_minute=close_minute,
                    max_age_hours=max_age_hours, clean_english_only=clean_english_only, min_chars=min_chars,
                    dedup_jaccard_threshold=dedup_jaccard_threshold, stratified_recency_pack=stratified_recency_pack,
                )
                save_stage1_text_bag_cache(out_path, text_cache)
            written.append(out_path)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Stage 1 synchronized panel and fold-isolated text-bag caches.")
    p.add_argument("--config", default="configs/data/c100.yaml")
    p.add_argument("--root", default=None)
    p.add_argument("--ticker-set", default="paper_clean", help="Cache universe slug (e.g. paper_clean, paper_clean_300, ood_stress).")
    p.add_argument("--custom-tickers", nargs="+", default=None, help="Explicit ticker list overriding universe selection.")
    p.add_argument("--manifest-json", type=Path, default=None, help="JSON manifest file containing 'tickers' list for custom/OOD caches.")
    p.add_argument("--no-survivor-filter", action="store_true", help="Bypass min_valid_ratio/end-date survivor filters so bankrupt/halted/M&A tickers keep full trajectories.")
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--spy-path", type=Path, default=None)
    p.add_argument("--vix-path", type=Path, default=None)
    p.add_argument("--start-date", default="2015-01-01")
    p.add_argument("--end-date", default="2023-12-31")
    p.add_argument("--skip-panel", action="store_true")
    p.add_argument("--skip-text", action="store_true")
    p.add_argument("--scan-clean-universe", action="store_true")
    p.add_argument("--clean-universe-size", type=int, default=None)
    p.add_argument("--min-valid-ratio", type=float, default=None)
    p.add_argument("--clean-universe-manifest", type=Path, default=None)
    p.add_argument("--exclude-non-equity", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--embedding-provider", default=None, help="Registered embedding provider key (default: finbert).")
    p.add_argument("--raw-dim", type=int, default=None, help="Override raw embedding width stored in fold cache metadata.")
    p.add_argument("--layer-mode", default=None, choices=["layer11", "scalar_mix"])
    p.add_argument("--max-articles-per-day", type=int, default=None)
    p.add_argument("--open-time", default=None)
    p.add_argument("--close-time", default=None)
    p.add_argument("--max-age-hours", type=float, default=None)
    p.add_argument("--clean-english-only", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--min-chars", type=int, default=None)
    p.add_argument("--dedup-jaccard-threshold", type=float, default=None)
    p.add_argument("--recover-missing-symbols", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-ticker-aliases", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--stratified-recency-pack", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--article-field", default="Lsa_summary")
    p.add_argument("--article-fallback", default="title")
    p.add_argument("--model-name", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--diagnose-only", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_file() and Path("configs/data/fnspid_stage1.yaml").is_file():
        cfg_path = Path("configs/data/fnspid_stage1.yaml")
    cfg = OmegaConf.load(cfg_path) if cfg_path.is_file() else OmegaConf.create({})
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected DictConfig from {cfg_path}, got {type(cfg)!r}")

    root = Path(args.root).resolve() if args.root else resolve_data_root(str(cfg.get("root", "Data/FNSPID")))
    folds = [int(f) for f in (args.folds if args.folds is not None else cfg.get("folds", [1, 2, 3]))]
    horizon, embargo_bars, lookback = int(cfg.get("horizon", 10)), int(cfg.get("embargo_bars", 14)), int(cfg.get("lookback_T", 60))
    text_cfg = cfg.get("text", {})
    layer_mode: Literal["layer11", "scalar_mix"] = str(args.layer_mode or text_cfg.get("layer_mode", "layer11"))  # type: ignore[assignment]

    if args.diagnose_only:
        return diagnose_existing_panel_caches(root=root, ticker_set=args.ticker_set, folds=folds, horizon=horizon, embargo_bars=embargo_bars, lookback=lookback, layer_mode=layer_mode)[0]

    excl_neq = _resolve_clean_exclude_non_equity(cfg, args.exclude_non_equity)
    tickers, written_manifest = resolve_ticker_universe(
        cfg, root=root, ticker_set=args.ticker_set, folds=folds, start_date=args.start_date, end_date=args.end_date,
        horizon=horizon, embargo_bars=embargo_bars, lookback=lookback, spy_path=args.spy_path,
        scan_clean_universe=bool(args.scan_clean_universe), clean_universe_size=args.clean_universe_size,
        min_valid_ratio=args.min_valid_ratio, clean_universe_manifest=args.clean_universe_manifest,
        exclude_non_equity=excl_neq, overwrite=bool(args.overwrite),
        custom_tickers=args.custom_tickers, manifest_json=args.manifest_json,
        no_survivor_filter=bool(args.no_survivor_filter),
    )
    build_panel = not args.skip_panel
    build_text = (not args.skip_text) and bool(text_cfg.get("enabled", True))
    if not build_panel and not build_text:
        return [written_manifest] if written_manifest is not None else []

    oh, om = _parse_hhmm_time(str(args.open_time or text_cfg.get("open_time", "09:30")), label="open_time")
    ch, cm = _parse_hhmm_time(str(args.close_time or text_cfg.get("close_time", "16:00")), label="close_time")
    emb_prov = str(args.embedding_provider or text_cfg.get("embedding_provider", "finbert"))
    raw_dim = int(args.raw_dim) if args.raw_dim is not None else (int(text_cfg["raw_dim"]) if text_cfg.get("raw_dim") is not None else None)

    return prepare_stage1_caches(
        root=root, tickers=tickers, ticker_set=args.ticker_set, folds=folds, spy_path=args.spy_path, vix_path=args.vix_path,
        start_date=args.start_date, end_date=args.end_date, build_panel=build_panel, build_text=build_text,
        news_source=str(cfg.get("news_source", "nasdaq_exteral_data")),
        embedding_provider=emb_prov, raw_dim=raw_dim,
        model_name=str(args.model_name or text_cfg.get("encoder", "ProsusAI/finbert")),
        layer_mode=layer_mode,
        max_articles_per_day=int(args.max_articles_per_day if args.max_articles_per_day is not None else text_cfg.get("max_articles_per_day", 8)),
        article_field=args.article_field, article_fallback=args.article_fallback,
        market_tz=str(text_cfg.get("market_tz", "America/New_York")),
        open_hour=oh, open_minute=om, close_hour=ch, close_minute=cm,
        max_age_hours=float(args.max_age_hours if args.max_age_hours is not None else text_cfg.get("max_age_hours", 168.0)),
        clean_english_only=bool(args.clean_english_only if args.clean_english_only is not None else text_cfg.get("clean_english_only", True)),
        min_chars=int(args.min_chars if args.min_chars is not None else text_cfg.get("min_chars", 20)),
        dedup_jaccard_threshold=float(args.dedup_jaccard_threshold if args.dedup_jaccard_threshold is not None else text_cfg.get("dedup_jaccard_threshold", 0.85)),
        recover_missing_symbols=bool(args.recover_missing_symbols if args.recover_missing_symbols is not None else text_cfg.get("recover_missing_symbols", False)),
        use_ticker_aliases=bool(args.use_ticker_aliases if args.use_ticker_aliases is not None else text_cfg.get("use_ticker_aliases", True)),
        stratified_recency_pack=bool(args.stratified_recency_pack if args.stratified_recency_pack is not None else text_cfg.get("stratified_recency_pack", True)),
        batch_size=args.batch_size, max_length=args.max_length, device=args.device, overwrite=args.overwrite,
        horizon=horizon, embargo_bars=embargo_bars, lookback=lookback, exclude_non_equity=excl_neq,
    )


if __name__ == "__main__":
    main()
