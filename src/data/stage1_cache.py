"""Stage 1 synchronized panel cache, per-ticker news cache, and fold-isolated text-bag builder."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from src.data.news_binding import (
    bind_news_to_sessions_with_timing,
    deduplicate_session_texts,
    is_valid_english_financial_text,
    pack_daily_news_bags,
    recover_explicit_ticker_symbols,
    resolve_article_text,
    resolve_ticker_aliases,
)
from src.data.paths import local_news_path
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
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
_NEWS_CHUNKSIZE = 200_000
_NULL_TOKENS = frozenset({"", "nan", "none", "null", "nat"})
_FAST_EXPLICIT_TAG_RE = re.compile(r"(?:NASDAQ|NYSE|AMEX)\s*:|\$[A-Z]")
_TITLE_COLS = ("article_title", "title", "headline")
_TEXT_COLS = ("lsa_summary", "text", "article", "summary", "lexrank_summary", "luhn_summary", "textrank_summary")
CLEAN_UNIVERSE_SELECTION_PROTOCOL = "survivor_conditioned_panel_causal_liquidity_rank"

NON_EQUITY_ETF_ETN_TICKERS: frozenset[str] = frozenset(
    ["SPY", "IVV", "VOO", "VTI", "QQQ", "QQQM", "QQEW", "ONEQ", "DIA", "IWM", "IWB", "IWF", "IWD", "IWR", "IWS", "IWP", "IWN", "IWO", "IWV", "IJR", "IJH", "IJK", "IJJ", "IJS", "IJT", "IVW", "IVE", "OEF", "XLG", "MDY", "MDYG", "MDYV", "SLY", "SLYG", "SLYV", "RSP", "SPLG", "SPTM", "SPMD", "SPSM", "SPYG", "SPYV", "SPYD", "SPHD", "SPHB", "SPLV", "ITOT", "SCHB", "SCHX", "SCHG", "SCHV", "SCHM", "SCHA", "SCHD", "VTV", "VUG", "VV", "MGC", "MGK", "MGV", "VO", "VOE", "VOT", "VB", "VBK", "VBR", "VTHR", "VONE", "VONV", "VONG", "VTWO", "VTWG", "VTWV", "VYM", "VIG", "DVY", "SDY", "NOBL", "HDV", "DGRO", "DGRW", "FDL", "FVD", "PEY", "DTD", "DLN", "DHS", "DON", "DES", "PKW", "PRF", "FNDX", "FNDA", "RPG", "RPV", "RZG", "RZV", "MTUM", "QUAL", "USMV", "VLUE", "SIZE", "LRGF", "SMLF", "MOAT", "COWZ", "CALF", "OMFL", "RDVY", "FDVV", "JEPI", "JEPQ", "DIVO", "QYLD", "XYLD", "RYLD", "ESGU", "DSI", "SUSA", "XLF", "XLE", "XLK", "XLV", "XLI", "XLP", "XLU", "XLY", "XLC", "XLB", "XLRE", "XOP", "XBI", "XRT", "XHB", "XME", "XES", "XPH", "XSD", "XAR", "XTL", "XTN", "XSW", "XHE", "XHS", "XITK", "KRE", "KBE", "KIE", "IBB", "SMH", "SOXX", "IGV", "IGM", "IGN", "VGT", "VHT", "VFH", "VCR", "VDC", "VIS", "VAW", "VPU", "VOX", "VEGI", "IYW", "IYH", "IYF", "IYC", "IYK", "IYJ", "IYM", "IYE", "IDU", "IYZ", "IYT", "IYG", "IAI", "IAK", "IAT", "IHI", "IHE", "IHF", "IEO", "IEZ", "IGE", "ITA", "ITB", "IXN", "IXJ", "IXG", "IXC", "IXP", "FTEC", "FHLC", "FNCL", "FDIS", "FSTA", "FIDU", "FMAT", "FUTY", "FENY", "FCOM", "ARKK", "ARKW", "ARKG", "ARKF", "ARKQ", "ARKX", "GDX", "GDXJ", "SIL", "SILJ", "COPX", "REMX", "SLX", "PICK", "URA", "URNM", "LIT", "TAN", "ICLN", "PBW", "QCLN", "FAN", "GRID", "PAVE", "OIH", "AMJ", "AMLP", "AMZA", "EMLP", "MLPX", "MLPN", "JETS", "FDN", "FBT", "BBH", "PPH", "PJP", "RTH", "MOO", "GUNR", "WOOD", "PHO", "PIO", "SKYY", "CIBR", "HACK", "BUG", "BOTZ", "ROBO", "CLOU", "WCLD", "FINX", "IPAY", "SOCL", "KARS", "DRIV", "IDRV", "KOMP", "XT", "KBWB", "KBWP", "KBWR", "VNQ", "VNQI", "IYR", "SCHH", "RWR", "RWX", "FREL", "USRT", "REET", "ICF", "REM", "MORT", "KBWY", "SRVR", "IFGL", "VT", "ACWI", "ACWX", "ACWV", "URTH", "CWI", "VEA", "VEU", "VXUS", "IXUS", "EFA", "IEFA", "EFAV", "EFV", "EFG", "EEM", "IEMG", "VWO", "EEMV", "EEMS", "SCHF", "SCHE", "SCHC", "FNDF", "FNDE", "FNDC", "VGK", "VPL", "VSS", "IEUR", "IEV", "EZU", "FEZ", "HEDJ", "DBEF", "SCZ", "FXI", "KWEB", "MCHI", "ASHR", "CQQQ", "GXC", "PGJ", "CXSE", "KBA", "CHIQ", "CNXT", "EWZ", "EWJ", "EWJV", "DXJ", "HEWJ", "INDA", "INDY", "EPI", "PIN", "SMIN", "EWY", "EWT", "EWG", "EWU", "EWC", "EWA", "EWQ", "EWI", "EWP", "EWL", "EWD", "EWN", "EWK", "EWO", "EWS", "EWH", "EWM", "EWW", "ECH", "EPU", "EZA", "EIDO", "EPHE", "EIS", "ENZL", "EDEN", "EFNL", "ENOR", "EIRL", "TUR", "THD", "VNM", "FM", "FRDM", "ILF", "AAXJ", "EPP", "AIA", "RSX", "RSXJ", "ERUS", "ARGT", "GREK", "KSA", "QAT", "UAE", "DEM", "DGS", "DFE", "DWM", "VIGI", "VYMI", "IDV", "DWX", "TLT", "TLH", "IEF", "IEI", "SHY", "SHV", "BIL", "SGOV", "GOVT", "GOVI", "SPTL", "SPTI", "SPTS", "VGSH", "VGIT", "VGLT", "SCHO", "SCHR", "SCHQ", "SCHZ", "SCHP", "SCHI", "AGG", "BND", "BNDX", "BNDW", "BSV", "BIV", "BLV", "TIP", "TIPX", "STIP", "VTIP", "LTPZ", "SPIP", "EDV", "ZROZ", "TFLO", "USFR", "CLTL", "MINT", "JPST", "ICSH", "NEAR", "GSY", "ULST", "FTSM", "FLOT", "FLRN", "LQD", "VCIT", "VCSH", "VCLT", "IGIB", "IGSB", "IGLB", "USIG", "SLQD", "SPIB", "SPLB", "SPSB", "CORP", "QLTA", "HYG", "JNK", "SJNK", "SHYG", "USHY", "HYLB", "ANGL", "FALN", "PHB", "HYLD", "BKLN", "SRLN", "FTSL", "MUB", "VTEB", "TFI", "SHM", "ITM", "HYD", "SUB", "PFF", "PGF", "PGX", "FPE", "VRP", "SPFF", "EMB", "VWOB", "PCY", "EMLC", "LEMB", "BWX", "IGOV", "IAGG", "TOTL", "BOND", "FBND", "IUSB", "ISTB", "FIXD", "CWB", "ICVT", "GLD", "GLDM", "IAU", "IAUM", "SGOL", "BAR", "OUNZ", "AAAU", "PHYS", "SLV", "SIVR", "PSLV", "CEF", "PPLT", "PALL", "GLTR", "DGP", "USO", "USL", "BNO", "DBO", "OIL", "OILK", "UNG", "UNL", "UGA", "DBC", "PDBC", "DBA", "DBB", "GSG", "COMT", "FTGC", "USCI", "BCI", "CORN", "WEAT", "SOYB", "CANE", "JO", "NIB", "CPER", "JJC", "UUP", "UDN", "USDU", "FXE", "FXY", "FXB", "FXA", "FXC", "FXF", "FXS", "CEW", "CYB", "BZF", "TQQQ", "SQQQ", "QLD", "QID", "PSQ", "UPRO", "SPXU", "SPXL", "SPXS", "SSO", "SDS", "SH", "SPDN", "SDOW", "UDOW", "DDM", "DXD", "DOG", "TNA", "TZA", "UWM", "TWM", "RWM", "MIDU", "MVV", "MZZ", "MYY", "SAA", "SBB", "SMDD", "UMDD", "SOXL", "SOXS", "USD", "SSG", "LABU", "LABD", "BIB", "BIS", "CURE", "FAS", "FAZ", "UYG", "SKF", "DPST", "ERX", "ERY", "DIG", "DUG", "GUSH", "DRIP", "NRGU", "NRGD", "OILU", "OILD", "TECL", "TECS", "ROM", "REW", "URE", "SRS", "DRN", "DRV", "NAIL", "RETL", "DFEN", "DUSL", "TPOR", "HIBL", "HIBS", "WEBL", "WEBS", "FNGU", "FNGD", "BULZ", "BERZ", "NUGT", "DUST", "JNUG", "JDST", "GDXU", "GDXD", "YINN", "YANG", "CWEB", "CHAU", "CHAD", "BRZU", "BZQ", "RUSL", "INDL", "KORU", "EDC", "EDZ", "EET", "EEV", "AGQ", "ZSL", "UGL", "GLL", "UCO", "SCO", "BOIL", "KOLD", "TBT", "TBF", "TMF", "TMV", "UBT", "UST", "PST", "TYD", "TYO", "TTT", "^VIX", "VIX", "^GSPC", "^IXIC", "^DJI", "^RUT", "^VXN", "UVXY", "VXX", "VXXB", "VIXY", "VIXM", "VXZ", "SVXY", "UVIX", "SVIX", "SVOL", "TVIX", "XIV", "ZIV", "VIIX", "BITO", "BITI", "BTF", "XBTF", "GBTC", "ETHE", "GDLC", "IBIT", "FBTC", "ARKB", "BITB", "HODL", "BRRR", "EZBC", "BTCW", "ETHA", "FETH", "ETHW", "BLOK", "BITQ", "BKCH"]
)


def _validate_fold_id(fold_id: int) -> int:
    if isinstance(fold_id, bool) or int(fold_id) < 1:
        raise ValueError(f"fold_id must be >= 1, got {fold_id!r}")
    return int(fold_id)


def _validate_ticker_set(ticker_set: str) -> str:
    if not (clean := str(ticker_set).strip()):
        raise ValueError("ticker_set must be a non-empty string")
    return clean


def _validate_layer_mode(layer_mode: str) -> Literal["layer11", "scalar_mix"]:
    if layer_mode not in VALID_LAYER_MODES:
        raise ValueError(f"layer_mode must be one of {VALID_LAYER_MODES}, got {layer_mode!r}")
    return layer_mode  # type: ignore[return-value]


def stage1_panel_cache_path(root: Path, ticker_set: str, fold_id: int) -> Path:
    return Path(root) / "cache" / f"stage1_panel_{_validate_ticker_set(ticker_set)}_fold{_validate_fold_id(fold_id)}.npz"


def stage1_text_bag_cache_path(root: Path, ticker_set: str, fold_id: int, *, layer_mode: str = "layer11") -> Path:
    return Path(root) / "cache" / f"stage1_text_bags_{_validate_ticker_set(ticker_set)}_{_validate_layer_mode(layer_mode)}_fold{_validate_fold_id(fold_id)}.npz"


def _news_parquet_path(root: Path, source: str, ticker: str) -> Path:
    return Path(root) / "cache" / source / f"{ticker}.parquet"


def _clean_col_series(series: pd.Series) -> pd.Series:
    cs = series.fillna("").astype(str).str.strip()
    return cs.mask(cs.str.lower().isin(_NULL_TOKENS), "")


def _extract_title_and_text_series(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    col_map = {str(c).strip().lower(): str(c) for c in df.columns}
    title_s = pd.Series("", index=df.index, dtype=object)
    for cand in _TITLE_COLS:
        if cand in col_map:
            title_s = title_s.where(title_s != "", _clean_col_series(df[col_map[cand]]))
    text_s = pd.Series("", index=df.index, dtype=object)
    for cand in _TEXT_COLS:
        if cand in col_map:
            text_s = text_s.where(text_s != "", _clean_col_series(df[col_map[cand]]))
    return title_s, text_s


def _filter_clean_english_df(df: pd.DataFrame, *, min_chars: int = 20) -> pd.DataFrame:
    if df.empty:
        return df
    ti, tx = _extract_title_and_text_series(df)
    cand = tx.where(tx != "", ti)
    return df.loc[np.fromiter((is_valid_english_financial_text(str(v), min_chars=min_chars) for v in cand), dtype=bool, count=len(df))]


def precache_news_for_tickers(
    root: Path, source: str, tickers: Sequence[str], chunksize: int = _NEWS_CHUNKSIZE,
    recover_missing_symbols: bool = False, clean_english_only: bool = False, min_chars: int = 20, use_ticker_aliases: bool = False,
) -> dict[str, int]:
    (Path(root) / "cache" / source).mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    remaining = [t for t in tickers if not _news_parquet_path(root, source, t).exists()]
    for t in tickers:
        if t not in remaining:
            cached = pd.read_parquet(_news_parquet_path(root, source, t))
            counts[t] = len(_filter_clean_english_df(cached, min_chars=min_chars) if clean_english_only else cached)
    if not remaining:
        return counts
    news_path = local_news_path(root, source)
    if not news_path.exists():
        return {**counts, **{t: 0 for t in remaining}}

    parts: dict[str, list[pd.DataFrame]] = {t: [] for t in remaining}
    sym_to_targets: dict[str, list[str]] = {}
    for target in remaining:
        for alias in ((resolve_ticker_aliases(target) or (str(target).strip().upper(),)) if use_ticker_aliases else (target,)):
            if target not in (bucket := sym_to_targets.setdefault(alias, [])):
                bucket.append(target)
    wanted = set(sym_to_targets.keys())

    for chunk in pd.read_csv(news_path, chunksize=chunksize, low_memory=False):
        if "Stock_symbol" not in chunk.columns:
            raise KeyError(f"{news_path} has no Stock_symbol column")
        if clean_english_only and (chunk := _filter_clean_english_df(chunk, min_chars=min_chars)).empty:
            continue
        sym_col = chunk["Stock_symbol"]
        miss_mask = sym_col.isna() | sym_col.fillna("").astype(str).str.strip().str.lower().isin(_NULL_TOKENS)
        if not (present := chunk.loc[~miss_mask]).empty:
            key_s = present["Stock_symbol"].astype(str).str.strip().str.upper() if use_ticker_aliases else present["Stock_symbol"]
            if not (hits := present.loc[key_s.isin(wanted)]).empty:
                for raw_sym, grp in hits.groupby(key_s.loc[hits.index] if use_ticker_aliases else "Stock_symbol", sort=False):
                    for target in sym_to_targets[str(raw_sym)]:
                        tagged = grp.assign(Stock_symbol=target) if use_ticker_aliases else grp
                        parts[target].append(tagged)
        if recover_missing_symbols and not (miss_chunk := chunk.loc[miss_mask]).empty:
            ti, tx = _extract_title_and_text_series(miss_chunk)
            comb = (ti + " " + tx).str.strip()
            if bool((cm := comb.str.contains(_FAST_EXPLICIT_TAG_RE, regex=True, na=False)).any()):
                cdf = miss_chunk.loc[cm]
                rec_idx: dict[str, list[int]] = {}
                for pos, txt in enumerate(comb.loc[cm].tolist()):
                    for target in recover_explicit_ticker_symbols(str(txt), remaining):
                        rec_idx.setdefault(target, []).append(pos)
                for target, pos_list in rec_idx.items():
                    parts[target].append(cdf.iloc[pos_list].assign(Stock_symbol=target))

    for t in remaining:
        df = pd.concat(parts[t]).sort_index().reset_index(drop=True) if parts[t] else pd.DataFrame()
        if not df.empty:
            p = _news_parquet_path(root, source, t)
            p.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(p, index=False)
        counts[t] = len(df)
    return counts


def load_news_for_ticker(
    root: Path, ticker: str, source: str, recover_missing_symbols: bool = False,
    clean_english_only: bool = False, min_chars: int = 20, use_ticker_aliases: bool = False,
) -> pd.DataFrame:
    cache_path = _news_parquet_path(root, source, ticker)
    if not cache_path.exists():
        if not local_news_path(root, source).exists():
            return pd.DataFrame()
        precache_news_for_tickers(root, source, (ticker,), recover_missing_symbols=recover_missing_symbols, clean_english_only=clean_english_only, min_chars=min_chars, use_ticker_aliases=use_ticker_aliases)
    if not cache_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(cache_path)
    if clean_english_only:
        df = _filter_clean_english_df(df, min_chars=min_chars)
    if df.empty:
        return df
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
    return df.dropna(subset=["Date"]).sort_values("Date")


_load_news_for_ticker = load_news_for_ticker


def _resolve_ticker_csv_path(prices_dir: Path, ticker: str) -> Path:
    prices_root = Path(prices_dir)
    if (exact := prices_root / f"{ticker}.csv").is_file():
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
    return pd.DatetimeIndex(parsed).tz_convert(None).normalize()


def load_ticker_ohlcv(prices_dir: Path, ticker: str) -> pd.DataFrame:
    csv_path = _resolve_ticker_csv_path(prices_dir, ticker)
    raw = pd.read_csv(csv_path)
    col_map = {str(c).strip().lower(): str(c) for c in raw.columns}
    if "date" not in col_map or any(c not in col_map for c in ("open", "high", "low", "close", "volume")):
        raise KeyError(f"{csv_path} missing Date or OHLCV columns; columns={list(raw.columns)}")
    clean = pd.DataFrame({canon: pd.to_numeric(raw[col_map[canon.lower()]], errors="coerce").astype(np.float64) for canon in _OHLCV_CANONICAL})
    clean["__date__"] = _extract_normalized_dates(raw[col_map["date"]])
    clean = clean.dropna(subset=["__date__", *_OHLCV_CANONICAL])
    clean = clean.loc[(clean["Open"] > 0.0) & (clean["High"] > 0.0) & (clean["Low"] > 0.0) & (clean["Close"] > 0.0) & (clean["Volume"] >= 0.0)]
    clean = clean.sort_values("__date__").drop_duplicates(subset=["__date__"], keep="last").set_index("__date__")
    clean.index.name = "Date"
    return clean.loc[:, list(_OHLCV_CANONICAL)]


def _normalize_ohlcv_index(frame: pd.DataFrame) -> pd.DataFrame:
    col_map = {str(c).strip().lower(): str(c) for c in frame.columns}
    dates = _extract_normalized_dates(frame[col_map["date"]]) if "date" in col_map else _extract_normalized_dates(frame.index)
    out = frame.drop(columns=[col_map["date"]]).copy() if "date" in col_map else frame.copy()
    out.index = dates
    out = out.loc[~out.index.isna()].sort_index()
    return out.loc[~out.index.duplicated(keep="last")]


def _extract_spy_calendar(spy_df: pd.DataFrame, start_date: str | None, end_date: str | None) -> pd.DatetimeIndex:
    spy_norm = _normalize_ohlcv_index(spy_df)
    if len(spy_norm) == 0:
        raise ValueError("spy_df must contain at least one valid date")
    cal = pd.DatetimeIndex(spy_norm.index)
    if start_date is not None:
        cal = cal[cal >= pd.Timestamp(start_date).tz_localize(None).normalize()]
    if end_date is not None:
        cal = cal[cal <= pd.Timestamp(end_date).tz_localize(None).normalize()]
    if len(cal) == 0:
        raise ValueError(f"SPY calendar is empty after filtering [{start_date}, {end_date}]")
    return cal


def save_clean_universe_manifest(manifest_path: Path, manifest: Mapping[str, Any]) -> Path:
    if "tickers" not in manifest:
        raise KeyError("manifest missing required key 'tickers'")
    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.json")
    try:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def load_clean_universe_manifest(manifest_path: Path) -> dict[str, Any]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "tickers" not in raw:
        raise ValueError(f"Invalid clean universe manifest at {manifest_path}")
    return raw


def _rejected_ticker_stat(reason: str) -> dict[str, Any]:
    return {"passed": False, "selected": False, "reject_reason": reason, "valid_ratio": 0.0, "tradable_bars": 0, "tradable_at_end": False, "median_train_dollar_volume": 0.0, "fold_val2_counts": {}, "fold_test_counts": {}}


def select_clean_liquid_universe(
    prices_dir: Path, spy_df: pd.DataFrame, *, start_date: str = "2015-01-01", end_date: str = "2023-12-31",
    target_size: int = 100, min_valid_ratio: float = 0.98, folds: Sequence[int] = (1, 2, 3),
    horizon: int = 10, embargo_bars: int = 14, lookback: int = 120,
    exclude_tickers: Sequence[str] = ("SPY", "^VIX", "VIX"), train_liquidity_cutoff: str = "2019-12-31",
    exclude_non_equity: bool = True, allowed_tickers: Sequence[str] | None = None, skip_survivor_filter: bool = False,
) -> dict[str, Any]:
    if int(target_size) < 1 or not np.isfinite(min_valid_ratio) or not (0.0 < float(min_valid_ratio) <= 1.0):
        raise ValueError("Invalid target_size or min_valid_ratio")
    fold_ids = [int(f) for f in folds]
    if not fold_ids or any(fid < 1 or fid > len(DEFAULT_FOLDS) for fid in fold_ids):
        raise ValueError(f"Invalid folds={folds!r}")
    prices_root = Path(prices_dir)
    if not prices_root.is_dir():
        raise FileNotFoundError(f"prices_dir directory not found: {prices_root}")

    calendar = _extract_spy_calendar(spy_df, start_date, end_date)
    train_cal_mask = np.asarray(calendar <= pd.Timestamp(train_liquidity_cutoff).tz_localize(None).normalize(), dtype=bool)
    if not np.any(train_cal_mask):
        raise ValueError(f"No SPY calendar dates <= {train_liquidity_cutoff!r}")
    fold_origins = [(fid, (fw := stage1_walk_forward_splits(calendar, horizon=int(horizon), embargo=int(embargo_bars), lookback=int(lookback), folds=(DEFAULT_FOLDS[fid - 1],))[0]).val2_end_idx - 1, fw.test_end_idx - 1) for fid in fold_ids]
    excluded_upper = {str(s).strip().upper() for s in exclude_tickers if str(s).strip()}
    allowed_upper = {str(t).strip().upper() for t in allowed_tickers if str(t).strip()} if allowed_tickers is not None else None
    use_neq, excluded_neq, seen_upper = bool(exclude_non_equity), [], set()
    per_ticker_stats: dict[str, dict[str, Any]] = {}
    passed_candidates: list[tuple[str, float]] = []
    n_scanned = 0

    for csv_path in sorted(prices_root.glob("*.csv")):
        if not (raw_stem := csv_path.stem.strip()) or (ticker := raw_stem.upper()) in seen_upper:
            continue
        seen_upper.add(ticker)
        if ticker in excluded_upper or (allowed_upper is not None and ticker not in allowed_upper):
            continue
        if use_neq and ticker in NON_EQUITY_ETF_ETN_TICKERS:
            excluded_neq.append(ticker)
            continue
        n_scanned += 1
        try:
            raw_df = load_ticker_ohlcv(prices_root, raw_stem)
        except (FileNotFoundError, KeyError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError):
            per_ticker_stats[ticker] = _rejected_ticker_stat("invalid_or_unreadable_csv")
            continue
        if len(raw_df) == 0 or len(norm_df := _normalize_ohlcv_index(raw_df).loc[lambda d: d.index <= calendar[-1]]) == 0:
            per_ticker_stats[ticker] = _rejected_ticker_stat("empty_valid_ohlcv" if len(raw_df) == 0 else "no_bars_on_or_before_end_date")
            continue

        ohlcv_arr = norm_df.reindex(calendar).loc[:, list(_OHLCV_CANONICAL)].to_numpy(dtype=np.float64)
        valid_bar = np.isfinite(ohlcv_arr).all(axis=1) & (ohlcv_arr > 0.0).all(axis=1)
        valid_ratio = float(np.mean(valid_bar))
        endo_df, tech_df = compute_orthogonal_basis(norm_df)
        close_al, vol_al = ohlcv_arr[:, 3], ohlcv_arr[:, 4]
        tradable_k = np.isfinite(close_al) & (close_al > 0.0) & np.isfinite(endo_df.reindex(calendar).to_numpy(dtype=np.float64)).all(axis=1) & np.isfinite(tech_df.reindex(calendar).to_numpy(dtype=np.float64)).all(axis=1)
        f_v2 = {str(fid): int(np.sum(tradable_k[v2_o])) for fid, v2_o, _ in fold_origins}
        f_te = {str(fid): int(np.sum(tradable_k[te_o])) for fid, _, te_o in fold_origins}
        folds_ok = all(f_v2[str(fid)] >= 2 and f_te[str(fid)] >= 2 for fid, _, _ in fold_origins)
        liq_mask = train_cal_mask & valid_bar
        med_dvol = float(np.median(close_al[liq_mask] * vol_al[liq_mask])) if np.any(liq_mask) else 0.0
        if skip_survivor_filter:
            reason: str | None = "no_tradable_bars" if int(np.sum(tradable_k)) == 0 else None
        else:
            reason = "not_tradable_at_end_date" if not bool(tradable_k[-1]) else ("insufficient_fold_eval_origins" if not folds_ok else ("below_min_valid_ratio" if valid_ratio < float(min_valid_ratio) else ("non_positive_train_dollar_volume" if (not np.isfinite(med_dvol) or med_dvol <= 0.0) else None)))
        per_ticker_stats[ticker] = {"passed": reason is None, "selected": False, "reject_reason": reason, "valid_ratio": valid_ratio, "tradable_bars": int(np.sum(tradable_k)), "tradable_at_end": bool(tradable_k[-1]), "median_train_dollar_volume": med_dvol, "fold_val2_counts": f_v2, "fold_test_counts": f_te}
        if reason is None:
            passed_candidates.append((ticker, med_dvol))

    passed_candidates.sort(key=lambda it: (-it[1], it[0]))
    selected = [t for t, _ in passed_candidates[: int(target_size)]]
    for rank_i, t in enumerate(selected, start=1):
        per_ticker_stats[t]["selected"], per_ticker_stats[t]["liquidity_rank"] = True, rank_i
    neq_sorted = sorted(excluded_neq)
    return {
        "tickers": selected, "n_selected": len(selected), "n_candidates_scanned": n_scanned, "n_passed_filters": len(passed_candidates),
        "selection_protocol": CLEAN_UNIVERSE_SELECTION_PROTOCOL, "exclude_non_equity": use_neq, "n_excluded_non_equity": len(neq_sorted),
        "excluded_non_equity_tickers": neq_sorted, "target_size": int(target_size), "min_valid_ratio": float(min_valid_ratio),
        "start_date": str(start_date), "end_date": str(end_date), "train_liquidity_cutoff": str(train_liquidity_cutoff),
        "folds": fold_ids, "horizon": int(horizon), "embargo_bars": int(embargo_bars), "lookback": int(lookback), "per_ticker_stats": per_ticker_stats,
    }


def build_stage1_panel_arrays(
    ticker_frames: Mapping[str, pd.DataFrame], spy_df: pd.DataFrame, vix_series: pd.Series | pd.DataFrame,
    tickers: Sequence[str], *, start_date: str | None = "2015-01-01", end_date: str | None = "2023-12-31",
) -> dict[str, np.ndarray]:
    ticker_list = [str(t) for t in tickers]
    if not ticker_list:
        raise ValueError("tickers must be non-empty")
    calendar = _extract_spy_calendar(spy_df, start_date, end_date)
    n_dates, n_tickers, cal_end = len(calendar), len(ticker_list), calendar[-1]
    macro_arr = compute_macro_exogenous(spy_df, vix_series, calendar).to_numpy(dtype=np.float32)
    n_endo, n_tech, n_macro = len(ENDO_COLUMNS), len(EXO_TECH_COLUMNS), len(EXO_MACRO_COLUMNS)
    endo_panel, exo_panel = np.zeros((n_dates, n_tickers, n_endo), dtype=np.float32), np.zeros((n_dates, n_tickers, n_tech + n_macro), dtype=np.float32)
    close_panel, is_tradable = np.zeros((n_dates, n_tickers), dtype=np.float64), np.zeros((n_dates, n_tickers), dtype=bool)

    for k, ticker in enumerate(ticker_list):
        if ticker not in ticker_frames:
            raise KeyError(f"Missing OHLCV DataFrame for ticker {ticker!r}")
        if len(raw_df := ticker_frames[ticker]) == 0 or len(norm_df := _normalize_ohlcv_index(raw_df).loc[lambda d: d.index <= cal_end]) == 0:
            continue
        endo_df, tech_df = compute_orthogonal_basis(norm_df)
        close_col = next(c for c in norm_df.columns if str(c).strip().lower() == "close")
        close_al = pd.Series(norm_df[close_col].to_numpy(dtype=np.float64), index=norm_df.index).reindex(calendar).to_numpy(dtype=np.float64)
        endo_al, tech_al = endo_df.reindex(calendar), tech_df.reindex(calendar)
        tk = np.isfinite(close_al) & (close_al > 0.0) & np.isfinite(endo_al.to_numpy(dtype=np.float64)).all(axis=1) & np.isfinite(tech_al.to_numpy(dtype=np.float64)).all(axis=1)
        is_tradable[:, k] = tk
        if tk.any():
            endo_panel[tk, k, :], exo_panel[tk, k, :n_tech], exo_panel[tk, k, n_tech:], close_panel[tk, k] = endo_al.to_numpy(dtype=np.float32)[tk], tech_al.to_numpy(dtype=np.float32)[tk], macro_arr[tk], close_al[tk]
    return {"calendar": calendar.to_numpy(dtype="datetime64[ns]"), "tickers": np.asarray(ticker_list, dtype=str), "endo_panel": endo_panel, "exo_panel": exo_panel, "close_panel": close_panel, "is_tradable_panel": is_tradable}


def _atomic_savez(cache_path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    target = Path(cache_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.npz")
    try:
        with open(tmp, "wb") as fh:
            cast(Any, np.savez_compressed)(fh, **arrays)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _calendar_to_iso_array(calendar: Any) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().strftime("%Y-%m-%d"), dtype=str)


def save_stage1_panel_cache(cache_path: Path, panel: Mapping[str, Any]) -> Path:
    if missing := [k for k in ("calendar", "tickers", "endo_panel", "exo_panel", "close_panel", "is_tradable_panel") if k not in panel]:
        raise KeyError(f"panel missing required keys: {missing}")
    return _atomic_savez(cache_path, {"calendar": _calendar_to_iso_array(panel["calendar"]), "tickers": np.asarray([str(t) for t in panel["tickers"]], dtype=str), "endo_panel": np.asarray(panel["endo_panel"], dtype=np.float32), "exo_panel": np.asarray(panel["exo_panel"], dtype=np.float32), "close_panel": np.asarray(panel["close_panel"], dtype=np.float64), "is_tradable_panel": np.asarray(panel["is_tradable_panel"], dtype=bool)})


def build_stage1_panel_cache(cache_path: Path, ticker_frames: Mapping[str, pd.DataFrame], spy_df: pd.DataFrame, vix_series: pd.Series | pd.DataFrame, tickers: Sequence[str], *, start_date: str | None = "2015-01-01", end_date: str | None = "2023-12-31") -> dict[str, np.ndarray]:
    panel = build_stage1_panel_arrays(ticker_frames, spy_df, vix_series, tickers, start_date=start_date, end_date=end_date)
    save_stage1_panel_cache(cache_path, panel)
    return panel


def load_stage1_panel_cache(cache_path: Path) -> dict[str, Any]:
    with np.load(Path(cache_path), allow_pickle=False) as npz:
        return {"calendar": pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(dtype="datetime64[ns]"), "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str), "endo_panel": np.asarray(npz["endo_panel"], dtype=np.float32), "exo_panel": np.asarray(npz["exo_panel"], dtype=np.float32), "close_panel": np.asarray(npz["close_panel"], dtype=np.float64), "is_tradable_panel": np.asarray(npz["is_tradable_panel"], dtype=bool)}


def extract_finbert_hidden_states(texts: Sequence[str], *, model_name: str = "ProsusAI/finbert", layer_mode: Literal["layer11", "scalar_mix"] = "layer11", batch_size: int = 32, max_length: int = 256, device: str | torch.device | None = None) -> np.ndarray:
    mode = _validate_layer_mode(layer_mode)
    if int(batch_size) < 1 or int(max_length) < 1:
        raise ValueError("batch_size and max_length must be >= 1")
    if len(texts) == 0:
        return np.zeros((0, FINBERT_HIDDEN_DIM) if mode == "layer11" else (0, FINBERT_SCALAR_MIX_LAYERS, FINBERT_HIDDEN_DIM), dtype=np.float32)
    from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for FinBERT but unavailable")
    tokenizer, model = AutoTokenizer.from_pretrained(model_name), AutoModel.from_pretrained(model_name, output_hidden_states=True).to(dev).eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), int(batch_size)):
            enc = {k: v.to(dev) for k, v in tokenizer([str(t) for t in texts[start : start + int(batch_size)]], padding=True, truncation=True, max_length=int(max_length), return_tensors="pt").items()}
            hs = model(**enc, output_hidden_states=True).hidden_states
            if hs is None or len(hs) < 12:
                raise RuntimeError(f"Expected >= 12 hidden states from {model_name!r}")
            mask = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = (hs[11].to(torch.float32) * mask).sum(dim=1) / denom if mode == "layer11" else (torch.stack(hs[-4:], dim=1).to(torch.float32) * mask.unsqueeze(1)).sum(dim=2) / denom.unsqueeze(1)
            chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _extract_row_text(row: pd.Series, article_field: str, article_fallback: str, col_map: Mapping[str, str]) -> str:
    if text := resolve_article_text(row, col_map.get(article_field.lower(), article_field), article_fallback):
        return text
    if str(article_fallback).lower() == "title":
        for cand in _TITLE_COLS:
            if (col := col_map.get(cand)) is not None and (val := str(row.get(col, "") or "").strip()) and val.lower() not in _NULL_TOKENS:
                return val
    return ""


def build_fold_text_bag_cache(news_by_ticker: Mapping[str, pd.DataFrame], calendar: pd.DatetimeIndex, tickers: Sequence[str], fold_id: int, *, encoder_fn: Callable[[Sequence[str]], np.ndarray] | None = None, provider: Any | None = None, embedding_provider: str = "finbert", raw_dim: int | None = None, max_articles_per_day: int = 8, article_field: str = "Lsa_summary", article_fallback: str = "title", market_tz: str = "America/New_York", open_hour: int = 9, open_minute: int = 30, close_hour: int = 16, close_minute: int = 0, max_age_hours: float = 168.0, clean_english_only: bool = False, min_chars: int = 20, dedup_jaccard_threshold: float = 0.85, stratified_recency_pack: bool = True, assume_utc_for_naive: bool = False) -> dict[str, Any]:
    fid = _validate_fold_id(fold_id)
    if provider is not None:
        encoder_fn = provider.encode_texts if encoder_fn is None else encoder_fn
        embedding_provider = str(getattr(provider, "provider_name", embedding_provider))
        raw_dim = int(provider.raw_dim) if (raw_dim is None and hasattr(provider, "raw_dim")) else raw_dim
    if encoder_fn is None or int(max_articles_per_day) < 1 or not np.isfinite(dedup_jaccard_threshold) or float(dedup_jaccard_threshold) <= 0.0 or (raw_dim is not None and int(raw_dim) < 1):
        raise ValueError("Invalid build_fold_text_bag_cache arguments")
    prov_name = str(embedding_provider).strip() or "finbert"
    ticker_list, cal = [str(t) for t in tickers], pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if not ticker_list or len(cal) == 0:
        raise ValueError("tickers and calendar must be non-empty")
    n_sessions, n_tickers, m_max, dedup_thresh = len(cal), len(ticker_list), int(max_articles_per_day), float(dedup_jaccard_threshold)

    raw_msg_count = np.zeros((n_sessions, n_tickers), dtype=np.int64)
    p_bound: list[np.ndarray] = []
    p_age: list[np.ndarray] = []
    p_off: list[np.ndarray] = []
    p_slices: list[tuple[int, int]] = []
    all_texts: list[str] = []
    for k, ticker in enumerate(ticker_list):
        news_df = news_by_ticker.get(ticker)
        if news_df is None or news_df.empty:
            p_bound.append(np.zeros((0,), dtype=np.int64))
            p_age.append(np.zeros((0,), dtype=np.float32))
            p_off.append(np.zeros((0,), dtype=np.float32))
            p_slices.append((len(all_texts), len(all_texts)))
            continue
        col_map = {str(c).strip().lower(): str(c) for c in news_df.columns}
        if "date" not in col_map:
            raise KeyError(f"News DataFrame for {ticker!r} missing 'Date' column")
        b_raw, a_raw, o_raw = bind_news_to_sessions_with_timing(news_df[col_map["date"]], cal, market_tz=market_tz, open_hour=open_hour, open_minute=open_minute, close_hour=close_hour, close_minute=close_minute, max_age_hours=max_age_hours, assume_utc_for_naive=bool(assume_utc_for_naive))
        by_sess: dict[int, list[tuple[str, float, float]]] = {}
        for r_idx, (_, row) in enumerate(news_df.iterrows()):
            if (sess := int(b_raw[r_idx])) >= 0 and (txt := _extract_row_text(row, article_field, article_fallback, col_map)) and (not clean_english_only or is_valid_english_financial_text(txt, min_chars=min_chars)):
                by_sess.setdefault(sess, []).append((txt, float(a_raw[r_idx]), float(o_raw[r_idx])))
        s_pos, kb, ka, ko = len(all_texts), [], [], []
        for sess in sorted(by_sess.keys()):
            items = sorted(by_sess[sess], key=lambda it: -it[1]) if len(by_sess[sess]) > 1 else by_sess[sess]
            raw_msg_count[sess, k] = len(items)
            sel = [items[i] for i in deduplicate_session_texts([it[0] for it in items], jaccard_threshold=dedup_thresh)[0]] if (dedup_thresh < 1.0 and len(items) > 1) else items
            for txt, av, ov in sel:
                all_texts.append(txt)
                kb.append(sess)
                ka.append(av)
                ko.append(ov)
        p_bound.append(np.asarray(kb, dtype=np.int64))
        p_age.append(np.asarray(ka, dtype=np.float32))
        p_off.append(np.asarray(ko, dtype=np.float32))
        p_slices.append((s_pos, len(all_texts)))

    if all_texts:
        encoded_all = np.asarray(encoder_fn(all_texts), dtype=np.float32)
        if encoded_all.ndim < 2 or encoded_all.shape[0] != len(all_texts):
            raise ValueError(f"encoder_fn returned shape {encoded_all.shape}, expected ({len(all_texts)}, ...)")
        feat_shape = tuple(int(d) for d in encoded_all.shape[1:])
    else:
        feat_shape = (int(raw_dim),) if raw_dim is not None else (FINBERT_HIDDEN_DIM,)
        try:
            if (probe := np.asarray(encoder_fn([]), dtype=np.float32)).ndim >= 2:
                feat_shape = tuple(int(d) for d in probe.shape[1:])
        except (ValueError, RuntimeError, IndexError, TypeError):
            pass
        encoded_all = np.zeros((0, *feat_shape), dtype=np.float32)
    if raw_dim is not None and int(feat_shape[-1]) != int(raw_dim):
        raise ValueError(f"Encoded feature width {feat_shape[-1]} != requested raw_dim={raw_dim}")

    bag_embs, bag_mask = np.zeros((n_sessions, n_tickers, m_max, *feat_shape), dtype=np.float32), np.zeros((n_sessions, n_tickers, m_max), dtype=bool)
    msg_count = np.zeros((n_sessions, n_tickers), dtype=np.int64)
    bag_age_hours, bag_is_offhours = np.zeros((n_sessions, n_tickers, m_max), dtype=np.float32), np.zeros((n_sessions, n_tickers, m_max), dtype=np.float32)
    for k in range(n_tickers):
        lo, hi = p_slices[k]
        bag_embs[:, k], bag_mask[:, k], msg_count[:, k], bag_age_hours[:, k], bag_is_offhours[:, k] = pack_daily_news_bags(encoded_all[lo:hi], p_bound[k], n_sessions=n_sessions, max_articles_per_day=m_max, article_age_hours=p_age[k], article_is_offhours=p_off[k], stratified_recency=bool(stratified_recency_pack), return_metadata=True)
    return {"calendar": cal.to_numpy(dtype="datetime64[ns]"), "tickers": np.asarray(ticker_list, dtype=str), "fold_id": fid, "layer_mode": "scalar_mix" if len(feat_shape) == 2 else "layer11", "embedding_provider": prov_name, "raw_dim": int(feat_shape[-1]), "bag_embs": bag_embs, "bag_mask": bag_mask, "msg_count": msg_count, "raw_msg_count": raw_msg_count, "bag_age_hours": bag_age_hours, "bag_is_offhours": bag_is_offhours}


def save_stage1_text_bag_cache(cache_path: Path, text_cache: Mapping[str, Any]) -> Path:
    if missing := [k for k in ("calendar", "tickers", "fold_id", "bag_embs", "bag_mask", "msg_count") if k not in text_cache]:
        raise KeyError(f"text_cache missing required keys: {missing}")
    bag_embs, bag_mask, msg_count = np.asarray(text_cache["bag_embs"], dtype=np.float32), np.asarray(text_cache["bag_mask"], dtype=bool), np.asarray(text_cache["msg_count"], dtype=np.int64)
    raw_mc = np.asarray(text_cache["raw_msg_count"], dtype=np.int64) if text_cache.get("raw_msg_count") is not None else msg_count.copy()
    ages = np.asarray(text_cache["bag_age_hours"], dtype=np.float32) if text_cache.get("bag_age_hours") is not None else np.zeros(bag_mask.shape, dtype=np.float32)
    offh = np.asarray(text_cache["bag_is_offhours"], dtype=np.float32) if text_cache.get("bag_is_offhours") is not None else np.zeros(bag_mask.shape, dtype=np.float32)
    if raw_mc.shape != msg_count.shape or ages.shape != bag_mask.shape or offh.shape != bag_mask.shape:
        raise ValueError("Metadata shape mismatch in save_stage1_text_bag_cache")
    raw_dim = int(text_cache.get("raw_dim", int(bag_embs.shape[-1]) if bag_embs.ndim >= 4 else FINBERT_HIDDEN_DIM))
    if raw_dim < 1:
        raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")
    emb_prov, layer_mode = str(text_cache.get("embedding_provider", "finbert")).strip() or "finbert", str(text_cache.get("layer_mode", "scalar_mix" if bag_embs.ndim == 5 else "layer11"))
    return _atomic_savez(cache_path, {"calendar": _calendar_to_iso_array(text_cache["calendar"]), "tickers": np.asarray([str(t) for t in text_cache["tickers"]], dtype=str), "fold_id": np.asarray(_validate_fold_id(int(text_cache["fold_id"])), dtype=np.int64), "layer_mode": np.asarray(_validate_layer_mode(layer_mode), dtype=str), "embedding_provider": np.asarray(emb_prov, dtype=str), "raw_dim": np.asarray(raw_dim, dtype=np.int64), "bag_embs": bag_embs, "bag_mask": bag_mask, "msg_count": msg_count, "raw_msg_count": raw_mc, "bag_age_hours": ages, "bag_is_offhours": offh})


def build_stage1_text_bag_cache(cache_path: Path, news_by_ticker: Mapping[str, pd.DataFrame], calendar: pd.DatetimeIndex, tickers: Sequence[str], fold_id: int, **kwargs: Any) -> dict[str, Any]:
    cache = build_fold_text_bag_cache(news_by_ticker, calendar, tickers, fold_id, **kwargs)
    save_stage1_text_bag_cache(cache_path, cache)
    return cache


def load_stage1_text_bag_cache(cache_path: Path) -> dict[str, Any]:
    with np.load(Path(cache_path), allow_pickle=False) as npz:
        bag_embs, bag_mask, msg_count = np.asarray(npz["bag_embs"], dtype=np.float32), np.asarray(npz["bag_mask"], dtype=bool), np.asarray(npz["msg_count"], dtype=np.int64)
        inferred_dim = int(bag_embs.shape[-1]) if bag_embs.ndim >= 4 else FINBERT_HIDDEN_DIM
        return {"calendar": pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(dtype="datetime64[ns]"), "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str), "fold_id": int(npz["fold_id"].item()), "layer_mode": str(npz["layer_mode"].item()) if "layer_mode" in npz.files else ("scalar_mix" if bag_embs.ndim == 5 else "layer11"), "embedding_provider": str(npz["embedding_provider"].item()) if "embedding_provider" in npz.files else "finbert", "raw_dim": int(npz["raw_dim"].item()) if "raw_dim" in npz.files else inferred_dim, "bag_embs": bag_embs, "bag_mask": bag_mask, "msg_count": msg_count, "raw_msg_count": np.asarray(npz["raw_msg_count"], dtype=np.int64) if "raw_msg_count" in npz.files else msg_count.copy(), "bag_age_hours": np.asarray(npz["bag_age_hours"], dtype=np.float32) if "bag_age_hours" in npz.files else np.zeros(bag_mask.shape, dtype=np.float32), "bag_is_offhours": np.asarray(npz["bag_is_offhours"], dtype=np.float32) if "bag_is_offhours" in npz.files else np.zeros(bag_mask.shape, dtype=np.float32)}
