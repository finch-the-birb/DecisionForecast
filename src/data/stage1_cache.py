"""Stage 1 synchronized panel cache and fold-isolated FinBERT text-bag builder."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import torch

from src.data.dataset import deduplicate_session_texts, is_valid_english_financial_text
from src.data.embeddings import resolve_article_text
from src.data.news_binding import (
    bind_news_to_sessions_with_timing,
    pack_daily_news_bags,
)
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
CLEAN_UNIVERSE_SELECTION_PROTOCOL = "survivor_conditioned_panel_causal_liquidity_rank"

# Comprehensive offline zero-network denylist of non-equity ETFs, ETNs, trusts, and index symbols.
# Covers US broad-index/style/factor, sector/industry/thematic, international/country,
# Treasury/corporate/muni/high-yield/loan/preferred bond, commodity/precious-metal/energy/ag,
# currency, REIT-index, leveraged/inverse (2x/3x/-1x), volatility/VIX, and crypto ETPs/trusts.
NON_EQUITY_ETF_ETN_TICKERS: frozenset[str] = frozenset(
    {
        # US broad-index, size, style, dividend & factor ETFs
        "SPY",
        "IVV",
        "VOO",
        "VTI",
        "QQQ",
        "QQQM",
        "QQEW",
        "ONEQ",
        "DIA",
        "IWM",
        "IWB",
        "IWF",
        "IWD",
        "IWR",
        "IWS",
        "IWP",
        "IWN",
        "IWO",
        "IWV",
        "IJR",
        "IJH",
        "IJK",
        "IJJ",
        "IJS",
        "IJT",
        "IVW",
        "IVE",
        "OEF",
        "XLG",
        "MDY",
        "MDYG",
        "MDYV",
        "SLY",
        "SLYG",
        "SLYV",
        "RSP",
        "SPLG",
        "SPTM",
        "SPMD",
        "SPSM",
        "SPYG",
        "SPYV",
        "SPYD",
        "SPHD",
        "SPHB",
        "SPLV",
        "ITOT",
        "SCHB",
        "SCHX",
        "SCHG",
        "SCHV",
        "SCHM",
        "SCHA",
        "SCHD",
        "VTV",
        "VUG",
        "VV",
        "MGC",
        "MGK",
        "MGV",
        "VO",
        "VOE",
        "VOT",
        "VB",
        "VBK",
        "VBR",
        "VTHR",
        "VONE",
        "VONV",
        "VONG",
        "VTWO",
        "VTWG",
        "VTWV",
        "VYM",
        "VIG",
        "DVY",
        "SDY",
        "NOBL",
        "HDV",
        "DGRO",
        "DGRW",
        "FDL",
        "FVD",
        "PEY",
        "DTD",
        "DLN",
        "DHS",
        "DON",
        "DES",
        "PKW",
        "PRF",
        "FNDX",
        "FNDA",
        "RPG",
        "RPV",
        "RZG",
        "RZV",
        "MTUM",
        "QUAL",
        "USMV",
        "VLUE",
        "SIZE",
        "LRGF",
        "SMLF",
        "MOAT",
        "COWZ",
        "CALF",
        "OMFL",
        "RDVY",
        "FDVV",
        "JEPI",
        "JEPQ",
        "DIVO",
        "QYLD",
        "XYLD",
        "RYLD",
        "ESGU",
        "DSI",
        "SUSA",
        # US sector, industry & thematic ETFs
        "XLF",
        "XLE",
        "XLK",
        "XLV",
        "XLI",
        "XLP",
        "XLU",
        "XLY",
        "XLC",
        "XLB",
        "XLRE",
        "XOP",
        "XBI",
        "XRT",
        "XHB",
        "XME",
        "XES",
        "XPH",
        "XSD",
        "XAR",
        "XTL",
        "XTN",
        "XSW",
        "XHE",
        "XHS",
        "XITK",
        "KRE",
        "KBE",
        "KIE",
        "IBB",
        "SMH",
        "SOXX",
        "IGV",
        "IGM",
        "IGN",
        "VGT",
        "VHT",
        "VFH",
        "VCR",
        "VDC",
        "VIS",
        "VAW",
        "VPU",
        "VOX",
        "VEGI",
        "IYW",
        "IYH",
        "IYF",
        "IYC",
        "IYK",
        "IYJ",
        "IYM",
        "IYE",
        "IDU",
        "IYZ",
        "IYT",
        "IYG",
        "IAI",
        "IAK",
        "IAT",
        "IHI",
        "IHE",
        "IHF",
        "IEO",
        "IEZ",
        "IGE",
        "ITA",
        "ITB",
        "IXN",
        "IXJ",
        "IXG",
        "IXC",
        "IXP",
        "FTEC",
        "FHLC",
        "FNCL",
        "FDIS",
        "FSTA",
        "FIDU",
        "FMAT",
        "FUTY",
        "FENY",
        "FCOM",
        "ARKK",
        "ARKW",
        "ARKG",
        "ARKF",
        "ARKQ",
        "ARKX",
        "GDX",
        "GDXJ",
        "SIL",
        "SILJ",
        "COPX",
        "REMX",
        "SLX",
        "PICK",
        "URA",
        "URNM",
        "LIT",
        "TAN",
        "ICLN",
        "PBW",
        "QCLN",
        "FAN",
        "GRID",
        "PAVE",
        "OIH",
        "AMJ",
        "AMLP",
        "AMZA",
        "EMLP",
        "MLPX",
        "MLPN",
        "JETS",
        "FDN",
        "FBT",
        "BBH",
        "PPH",
        "PJP",
        "RTH",
        "MOO",
        "GUNR",
        "WOOD",
        "PHO",
        "PIO",
        "SKYY",
        "CIBR",
        "HACK",
        "BUG",
        "BOTZ",
        "ROBO",
        "CLOU",
        "WCLD",
        "FINX",
        "IPAY",
        "SOCL",
        "KARS",
        "DRIV",
        "IDRV",
        "KOMP",
        "XT",
        "KBWB",
        "KBWP",
        "KBWR",
        # REIT-index & real-estate basket ETFs
        "VNQ",
        "VNQI",
        "IYR",
        "SCHH",
        "RWR",
        "RWX",
        "FREL",
        "USRT",
        "REET",
        "ICF",
        "REM",
        "MORT",
        "KBWY",
        "SRVR",
        "IFGL",
        # International, global, regional & country ETFs
        "VT",
        "ACWI",
        "ACWX",
        "ACWV",
        "URTH",
        "CWI",
        "VEA",
        "VEU",
        "VXUS",
        "IXUS",
        "EFA",
        "IEFA",
        "EFAV",
        "EFV",
        "EFG",
        "EEM",
        "IEMG",
        "VWO",
        "EEMV",
        "EEMS",
        "SCHF",
        "SCHE",
        "SCHC",
        "FNDF",
        "FNDE",
        "FNDC",
        "VGK",
        "VPL",
        "VSS",
        "IEUR",
        "IEV",
        "EZU",
        "FEZ",
        "HEDJ",
        "DBEF",
        "SCZ",
        "FXI",
        "KWEB",
        "MCHI",
        "ASHR",
        "CQQQ",
        "GXC",
        "PGJ",
        "CXSE",
        "KBA",
        "CHIQ",
        "CNXT",
        "EWZ",
        "EWJ",
        "EWJV",
        "DXJ",
        "HEWJ",
        "INDA",
        "INDY",
        "EPI",
        "PIN",
        "SMIN",
        "EWY",
        "EWT",
        "EWG",
        "EWU",
        "EWC",
        "EWA",
        "EWQ",
        "EWI",
        "EWP",
        "EWL",
        "EWD",
        "EWN",
        "EWK",
        "EWO",
        "EWS",
        "EWH",
        "EWM",
        "EWW",
        "ECH",
        "EPU",
        "EZA",
        "EIDO",
        "EPHE",
        "EIS",
        "ENZL",
        "EDEN",
        "EFNL",
        "ENOR",
        "EIRL",
        "TUR",
        "THD",
        "VNM",
        "FM",
        "FRDM",
        "ILF",
        "AAXJ",
        "EPP",
        "AIA",
        "RSX",
        "RSXJ",
        "ERUS",
        "ARGT",
        "GREK",
        "KSA",
        "QAT",
        "UAE",
        "DEM",
        "DGS",
        "DFE",
        "DWM",
        "VIGI",
        "VYMI",
        "IDV",
        "DWX",
        # Treasury, corporate, muni, high-yield, loan & preferred bond ETFs
        "TLT",
        "TLH",
        "IEF",
        "IEI",
        "SHY",
        "SHV",
        "BIL",
        "SGOV",
        "GOVT",
        "GOVI",
        "SPTL",
        "SPTI",
        "SPTS",
        "VGSH",
        "VGIT",
        "VGLT",
        "SCHO",
        "SCHR",
        "SCHQ",
        "SCHZ",
        "SCHP",
        "SCHI",
        "AGG",
        "BND",
        "BNDX",
        "BNDW",
        "TIP",
        "TIPX",
        "STIP",
        "VTIP",
        "LTPZ",
        "SPIP",
        "EDV",
        "ZROZ",
        "TFLO",
        "USFR",
        "CLTL",
        "MINT",
        "JPST",
        "ICSH",
        "NEAR",
        "GSY",
        "ULST",
        "FTSM",
        "FLOT",
        "FLRN",
        "LQD",
        "VCIT",
        "VCSH",
        "VCLT",
        "IGIB",
        "IGSB",
        "IGLB",
        "USIG",
        "SLQD",
        "SPIB",
        "SPLB",
        "SPSB",
        "CORP",
        "QLTA",
        "HYG",
        "JNK",
        "SJNK",
        "SHYG",
        "USHY",
        "HYLB",
        "ANGL",
        "FALN",
        "PHB",
        "HYLD",
        "BKLN",
        "SRLN",
        "FTSL",
        "MUB",
        "VTEB",
        "TFI",
        "SHM",
        "ITM",
        "HYD",
        "SUB",
        "PFF",
        "PGF",
        "PGX",
        "FPE",
        "VRP",
        "SPFF",
        "EMB",
        "VWOB",
        "PCY",
        "EMLC",
        "LEMB",
        "BWX",
        "IGOV",
        "IAGG",
        "TOTL",
        "BOND",
        "FBND",
        "IUSB",
        "ISTB",
        "FIXD",
        "CWB",
        "ICVT",
        # Commodity, precious-metal, energy & agriculture ETFs/ETNs/trusts
        "GLD",
        "GLDM",
        "IAU",
        "IAUM",
        "SGOL",
        "BAR",
        "OUNZ",
        "AAAU",
        "PHYS",
        "SLV",
        "SIVR",
        "PSLV",
        "CEF",
        "PPLT",
        "PALL",
        "GLTR",
        "DGP",
        "USO",
        "USL",
        "BNO",
        "DBO",
        "OIL",
        "OILK",
        "UNG",
        "UNL",
        "UGA",
        "DBC",
        "PDBC",
        "DBA",
        "DBB",
        "GSG",
        "COMT",
        "FTGC",
        "USCI",
        "BCI",
        "CORN",
        "WEAT",
        "SOYB",
        "CANE",
        "JO",
        "NIB",
        "CPER",
        "JJC",
        # Currency ETFs
        "UUP",
        "UDN",
        "USDU",
        "FXE",
        "FXY",
        "FXB",
        "FXA",
        "FXC",
        "FXF",
        "FXS",
        "CEW",
        "CYB",
        "BZF",
        # Leveraged & inverse (2x / 3x / -1x) ETFs & ETNs
        "TQQQ",
        "SQQQ",
        "QLD",
        "QID",
        "PSQ",
        "UPRO",
        "SPXU",
        "SPXL",
        "SPXS",
        "SSO",
        "SDS",
        "SH",
        "SPDN",
        "SDOW",
        "UDOW",
        "DDM",
        "DXD",
        "DOG",
        "TNA",
        "TZA",
        "UWM",
        "TWM",
        "RWM",
        "MIDU",
        "MVV",
        "MZZ",
        "MYY",
        "SAA",
        "SBB",
        "SMDD",
        "UMDD",
        "SOXL",
        "SOXS",
        "USD",
        "SSG",
        "LABU",
        "LABD",
        "BIB",
        "BIS",
        "CURE",
        "FAS",
        "FAZ",
        "UYG",
        "SKF",
        "DPST",
        "ERX",
        "ERY",
        "DIG",
        "DUG",
        "GUSH",
        "DRIP",
        "NRGU",
        "NRGD",
        "OILU",
        "OILD",
        "TECL",
        "TECS",
        "ROM",
        "REW",
        "URE",
        "SRS",
        "DRN",
        "DRV",
        "NAIL",
        "RETL",
        "DFEN",
        "DUSL",
        "TPOR",
        "HIBL",
        "HIBS",
        "WEBL",
        "WEBS",
        "FNGU",
        "FNGD",
        "BULZ",
        "BERZ",
        "NUGT",
        "DUST",
        "JNUG",
        "JDST",
        "GDXU",
        "GDXD",
        "YINN",
        "YANG",
        "CWEB",
        "CHAU",
        "CHAD",
        "BRZU",
        "BZQ",
        "RUSL",
        "INDL",
        "KORU",
        "EDC",
        "EDZ",
        "EET",
        "EEV",
        "AGQ",
        "ZSL",
        "UGL",
        "GLL",
        "UCO",
        "SCO",
        "BOIL",
        "KOLD",
        "TBT",
        "TBF",
        "TMF",
        "TMV",
        "UBT",
        "UST",
        "PST",
        "TYD",
        "TYO",
        "TTT",
        # Volatility / VIX indices & ETPs
        "^VIX",
        "VIX",
        "^GSPC",
        "^IXIC",
        "^DJI",
        "^RUT",
        "^VXN",
        "UVXY",
        "VXX",
        "VXXB",
        "VIXY",
        "VIXM",
        "VXZ",
        "SVXY",
        "UVIX",
        "SVIX",
        "SVOL",
        "TVIX",
        "XIV",
        "ZIV",
        "VIIX",
        # Crypto ETFs, ETNs & grantor trusts
        "BITO",
        "BITI",
        "BTF",
        "XBTF",
        "GBTC",
        "ETHE",
        "GDLC",
        "IBIT",
        "FBTC",
        "ARKB",
        "BITB",
        "HODL",
        "BRRR",
        "EZBC",
        "BTCW",
        "ETHA",
        "FETH",
        "ETHW",
        "BLOK",
        "BITQ",
        "BKCH",
    }
)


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


def _atomic_write_json(target_path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.stem}.tmp.{os.getpid()}.json")
    try:
        serialized = json.dumps(payload, indent=2, sort_keys=False)
        tmp_path.write_text(serialized + "\n", encoding="utf-8")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def save_clean_universe_manifest(manifest_path: Path, manifest: Mapping[str, Any]) -> Path:
    """Persist ``select_clean_liquid_universe`` manifest JSON atomically."""
    if "tickers" not in manifest:
        raise KeyError("manifest missing required key 'tickers'")
    return _atomic_write_json(manifest_path, manifest)


def load_clean_universe_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load clean universe manifest JSON from ``manifest_path``."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "tickers" not in raw:
        raise ValueError(f"Invalid clean universe manifest at {manifest_path}")
    return raw


def select_clean_liquid_universe(
    prices_dir: Path,
    spy_df: pd.DataFrame,
    *,
    start_date: str = "2015-01-01",
    end_date: str = "2023-12-31",
    target_size: int = 100,
    min_valid_ratio: float = 0.98,
    folds: Sequence[int] = (1, 2, 3),
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 120,
    exclude_tickers: Sequence[str] = ("SPY", "^VIX", "VIX"),
    train_liquidity_cutoff: str = "2019-12-31",
    exclude_non_equity: bool = True,
    allowed_tickers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select a survivor-conditioned, pure-equity liquid panel with causal liquidity ranking.

    Protocol & statistical conditioning notes:
      - Full-panel ``[start_date, end_date]`` (``2015–2023``) continuity conditions on
        surviving tickers that remain continuously listed and tradable across Folds ``1..3``
        and at ``calendar[-1]``, intentionally eliminating dead/delisted Test padding slots
        from the fixed-``N`` panel tensor (this is a survivor-conditioned balanced panel,
        not a historical point-in-time constituent list).
      - Liquidity ranking strictly uses Fold-1 Train (``<= train_liquidity_cutoff``,
        default ``2019-12-31``) median daily dollar volume ``median(Close * Volume)``
        descending with alphabetical tie-breaking, preventing post-split future liquidity
        lookahead (e.g., post-2020 meme-stock volume spikes).
      - When ``exclude_non_equity=True``, non-equity ETFs, ETNs, leveraged/inverse products,
        bond/commodity/currency/crypto trusts, and volatility products in
        ``NON_EQUITY_ETF_ETN_TICKERS`` are deterministically rejected offline.

    Filters every candidate CSV in ``prices_dir`` by:
      0. Optional ``allowed_tickers`` whitelist and ``exclude_non_equity`` pure-equity gate.
      1. Raw valid positive finite OHLCV bar ratio on ``[start_date, end_date]`` SPY
         calendar ``>= min_valid_ratio``.
      2. ``>= 2`` tradable ``Val-2`` origins and ``>= 2`` tradable ``Test`` origins on
         every fold in ``folds``, plus tradable at the final bar ``calendar[-1]``.
      3. Deterministic ranking strictly by causal Fold-1 Train (``<= train_liquidity_cutoff``)
         median daily dollar volume ``median(Close * Volume)`` descending, breaking ties
         alphabetically by uppercase ticker symbol.
    """
    if int(target_size) < 1:
        raise ValueError(f"target_size must be >= 1, got {target_size!r}")
    if not np.isfinite(min_valid_ratio) or not (0.0 < float(min_valid_ratio) <= 1.0):
        raise ValueError(f"min_valid_ratio must be in (0.0, 1.0], got {min_valid_ratio!r}")
    fold_ids = [int(f) for f in folds]
    if not fold_ids:
        raise ValueError("folds must be non-empty")
    for fid in fold_ids:
        if fid < 1 or fid > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported fold_id {fid}; expected 1..{len(DEFAULT_FOLDS)}")

    prices_root = Path(prices_dir)
    if not prices_root.is_dir():
        raise FileNotFoundError(f"prices_dir directory not found: {prices_root}")

    calendar = _extract_spy_calendar(spy_df, start_date, end_date)
    cal_end = calendar[-1]
    cutoff_ts = pd.Timestamp(train_liquidity_cutoff).tz_localize(None).normalize()
    train_cal_mask = np.asarray(calendar <= cutoff_ts, dtype=bool)
    if not np.any(train_cal_mask):
        raise ValueError(
            f"No SPY calendar dates <= train_liquidity_cutoff={train_liquidity_cutoff!r} "
            f"in [{start_date}, {end_date}]"
        )

    fold_origins: list[tuple[int, np.ndarray, np.ndarray]] = []
    for fid in fold_ids:
        fw = stage1_walk_forward_splits(
            calendar,
            horizon=int(horizon),
            embargo=int(embargo_bars),
            lookback=int(lookback),
            folds=(DEFAULT_FOLDS[fid - 1],),
        )[0]
        fold_origins.append((fid, fw.val2_end_idx - 1, fw.test_end_idx - 1))

    excluded_upper = {
        str(sym).strip().upper() for sym in exclude_tickers if str(sym).strip()
    }
    allowed_upper: set[str] | None = (
        {str(t).strip().upper() for t in allowed_tickers if str(t).strip()}
        if allowed_tickers is not None
        else None
    )
    use_non_equity_filter = bool(exclude_non_equity)
    excluded_non_equity: list[str] = []
    seen_upper: set[str] = set()
    per_ticker_stats: dict[str, dict[str, Any]] = {}
    passed_candidates: list[tuple[str, float]] = []
    n_candidates_scanned = 0

    for csv_path in sorted(prices_root.glob("*.csv")):
        raw_stem = csv_path.stem.strip()
        if not raw_stem:
            continue
        ticker = raw_stem.upper()
        if ticker in seen_upper:
            continue
        seen_upper.add(ticker)
        if ticker in excluded_upper:
            continue
        if allowed_upper is not None and ticker not in allowed_upper:
            continue
        if use_non_equity_filter and ticker in NON_EQUITY_ETF_ETN_TICKERS:
            excluded_non_equity.append(ticker)
            continue
        n_candidates_scanned += 1

        try:
            raw_df = load_ticker_ohlcv(prices_root, raw_stem)
        except (
            FileNotFoundError,
            KeyError,
            ValueError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ):
            per_ticker_stats[ticker] = {
                "passed": False,
                "selected": False,
                "reject_reason": "invalid_or_unreadable_csv",
                "valid_ratio": 0.0,
                "tradable_bars": 0,
                "tradable_at_end": False,
                "median_train_dollar_volume": 0.0,
                "fold_val2_counts": {},
                "fold_test_counts": {},
            }
            continue

        if len(raw_df) == 0:
            per_ticker_stats[ticker] = {
                "passed": False,
                "selected": False,
                "reject_reason": "empty_valid_ohlcv",
                "valid_ratio": 0.0,
                "tradable_bars": 0,
                "tradable_at_end": False,
                "median_train_dollar_volume": 0.0,
                "fold_val2_counts": {},
                "fold_test_counts": {},
            }
            continue

        norm_df = _normalize_ohlcv_index(raw_df)
        norm_df = norm_df.loc[norm_df.index <= cal_end]
        if len(norm_df) == 0:
            per_ticker_stats[ticker] = {
                "passed": False,
                "selected": False,
                "reject_reason": "no_bars_on_or_before_end_date",
                "valid_ratio": 0.0,
                "tradable_bars": 0,
                "tradable_at_end": False,
                "median_train_dollar_volume": 0.0,
                "fold_val2_counts": {},
                "fold_test_counts": {},
            }
            continue

        aligned_ohlcv = norm_df.reindex(calendar)
        ohlcv_arr = aligned_ohlcv.loc[:, list(_OHLCV_CANONICAL)].to_numpy(dtype=np.float64)
        valid_ohlcv_bar = (
            np.isfinite(ohlcv_arr).all(axis=1)
            & (ohlcv_arr[:, 0] > 0.0)
            & (ohlcv_arr[:, 1] > 0.0)
            & (ohlcv_arr[:, 2] > 0.0)
            & (ohlcv_arr[:, 3] > 0.0)
            & (ohlcv_arr[:, 4] > 0.0)
        )
        valid_ratio = float(np.mean(valid_ohlcv_bar))

        endo_df, tech_df = compute_orthogonal_basis(norm_df)
        endo_aligned = endo_df.reindex(calendar)
        tech_aligned = tech_df.reindex(calendar)
        close_aligned = ohlcv_arr[:, 3]
        vol_aligned = ohlcv_arr[:, 4]

        tradable_k = (
            np.isfinite(close_aligned)
            & (close_aligned > 0.0)
            & np.isfinite(endo_aligned.to_numpy(dtype=np.float64)).all(axis=1)
            & np.isfinite(tech_aligned.to_numpy(dtype=np.float64)).all(axis=1)
        )
        tradable_bars = int(np.sum(tradable_k))
        tradable_at_end = bool(tradable_k[-1])

        fold_val2_counts: dict[str, int] = {}
        fold_test_counts: dict[str, int] = {}
        folds_ok = True
        for fid, val2_origins, test_origins in fold_origins:
            v2_cnt = int(np.sum(tradable_k[val2_origins]))
            te_cnt = int(np.sum(tradable_k[test_origins]))
            fold_val2_counts[str(fid)] = v2_cnt
            fold_test_counts[str(fid)] = te_cnt
            if v2_cnt < 2 or te_cnt < 2:
                folds_ok = False

        train_liq_mask = train_cal_mask & valid_ohlcv_bar
        if np.any(train_liq_mask):
            train_dollar_vol = close_aligned[train_liq_mask] * vol_aligned[train_liq_mask]
            median_train_dvol = float(np.median(train_dollar_vol))
        else:
            median_train_dvol = 0.0

        reject_reason: str | None = None
        if not tradable_at_end:
            reject_reason = "not_tradable_at_end_date"
        elif not folds_ok:
            reject_reason = "insufficient_fold_eval_origins"
        elif valid_ratio < float(min_valid_ratio):
            reject_reason = "below_min_valid_ratio"
        elif not np.isfinite(median_train_dvol) or median_train_dvol <= 0.0:
            reject_reason = "non_positive_train_dollar_volume"

        passed = reject_reason is None
        per_ticker_stats[ticker] = {
            "passed": passed,
            "selected": False,
            "reject_reason": reject_reason,
            "valid_ratio": valid_ratio,
            "tradable_bars": tradable_bars,
            "tradable_at_end": tradable_at_end,
            "median_train_dollar_volume": median_train_dvol,
            "fold_val2_counts": fold_val2_counts,
            "fold_test_counts": fold_test_counts,
        }
        if passed:
            passed_candidates.append((ticker, median_train_dvol))

    passed_candidates.sort(key=lambda item: (-item[1], item[0]))
    selected_tickers = [t for t, _ in passed_candidates[: int(target_size)]]
    for rank_idx, ticker in enumerate(selected_tickers, start=1):
        per_ticker_stats[ticker]["selected"] = True
        per_ticker_stats[ticker]["liquidity_rank"] = rank_idx
    excluded_non_equity_sorted = sorted(excluded_non_equity)

    return {
        "tickers": selected_tickers,
        "n_selected": len(selected_tickers),
        "n_candidates_scanned": n_candidates_scanned,
        "n_passed_filters": len(passed_candidates),
        "selection_protocol": CLEAN_UNIVERSE_SELECTION_PROTOCOL,
        "exclude_non_equity": use_non_equity_filter,
        "n_excluded_non_equity": len(excluded_non_equity_sorted),
        "excluded_non_equity_tickers": excluded_non_equity_sorted,
        "target_size": int(target_size),
        "min_valid_ratio": float(min_valid_ratio),
        "start_date": str(start_date),
        "end_date": str(end_date),
        "train_liquidity_cutoff": str(train_liquidity_cutoff),
        "folds": fold_ids,
        "horizon": int(horizon),
        "embargo_bars": int(embargo_bars),
        "lookback": int(lookback),
        "per_ticker_stats": per_ticker_stats,
    }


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
    open_hour: int = 9,
    open_minute: int = 30,
    close_hour: int = 16,
    close_minute: int = 0,
    max_age_hours: float = 168.0,
    clean_english_only: bool = False,
    min_chars: int = 20,
    dedup_jaccard_threshold: float = 0.85,
    stratified_recency_pack: bool = True,
) -> dict[str, Any]:
    """Bind news per ticker via 16:00 ET Next-Session Binding and pack Hawkes/hygiene bags."""
    fid = _validate_fold_id(fold_id)
    if int(max_articles_per_day) < 1:
        raise ValueError(f"max_articles_per_day must be >= 1, got {max_articles_per_day}")
    if not np.isfinite(dedup_jaccard_threshold) or float(dedup_jaccard_threshold) <= 0.0:
        raise ValueError(
            f"dedup_jaccard_threshold must be finite and > 0.0, got {dedup_jaccard_threshold!r}"
        )

    ticker_list = [str(t) for t in tickers]
    if len(ticker_list) == 0:
        raise ValueError("tickers must be non-empty")

    cal = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    n_sessions = len(cal)
    if n_sessions == 0:
        raise ValueError("calendar must be non-empty")

    m_max = int(max_articles_per_day)
    n_tickers = len(ticker_list)
    dedup_thresh = float(dedup_jaccard_threshold)

    raw_msg_count = np.zeros((n_sessions, n_tickers), dtype=np.int64)
    per_ticker_bound: list[np.ndarray] = []
    per_ticker_age: list[np.ndarray] = []
    per_ticker_offhours: list[np.ndarray] = []
    all_texts: list[str] = []
    per_ticker_slices: list[tuple[int, int]] = []

    for k, ticker in enumerate(ticker_list):
        news_df = news_by_ticker.get(ticker)
        if news_df is None or news_df.empty:
            per_ticker_bound.append(np.zeros((0,), dtype=np.int64))
            per_ticker_age.append(np.zeros((0,), dtype=np.float32))
            per_ticker_offhours.append(np.zeros((0,), dtype=np.float32))
            per_ticker_slices.append((len(all_texts), len(all_texts)))
            continue

        col_map = {str(c).strip().lower(): str(c) for c in news_df.columns}
        if "date" not in col_map:
            raise KeyError(f"News DataFrame for {ticker!r} missing 'Date' column")

        bound_raw, age_raw, offhours_raw = bind_news_to_sessions_with_timing(
            news_df[col_map["date"]],
            cal,
            market_tz=market_tz,
            open_hour=open_hour,
            open_minute=open_minute,
            close_hour=close_hour,
            close_minute=close_minute,
            max_age_hours=max_age_hours,
        )

        by_sess: dict[int, list[tuple[str, float, float]]] = {}
        for row_idx, (_, row) in enumerate(news_df.iterrows()):
            sess = int(bound_raw[row_idx])
            if sess < 0:
                continue
            text = _extract_row_text(row, article_field, article_fallback, col_map)
            if not text:
                continue
            if clean_english_only and not is_valid_english_financial_text(
                text, min_chars=min_chars
            ):
                continue
            by_sess.setdefault(sess, []).append(
                (text, float(age_raw[row_idx]), float(offhours_raw[row_idx]))
            )

        start_pos = len(all_texts)
        kept_bound: list[int] = []
        kept_age: list[float] = []
        kept_offhours: list[float] = []

        for sess in sorted(by_sess.keys()):
            items = by_sess[sess]
            if len(items) > 1:
                items.sort(key=lambda item: -item[1])
            raw_msg_count[sess, k] = len(items)
            if dedup_thresh < 1.0 and len(items) > 1:
                kept_rel, _, _ = deduplicate_session_texts(
                    [it[0] for it in items],
                    jaccard_threshold=dedup_thresh,
                )
                selected_items = [items[idx] for idx in kept_rel]
            else:
                selected_items = items

            for text, age_val, off_val in selected_items:
                all_texts.append(text)
                kept_bound.append(sess)
                kept_age.append(age_val)
                kept_offhours.append(off_val)

        end_pos = len(all_texts)
        per_ticker_bound.append(np.asarray(kept_bound, dtype=np.int64))
        per_ticker_age.append(np.asarray(kept_age, dtype=np.float32))
        per_ticker_offhours.append(np.asarray(kept_offhours, dtype=np.float32))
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
    bag_age_hours = np.zeros((n_sessions, n_tickers, m_max), dtype=np.float32)
    bag_is_offhours = np.zeros((n_sessions, n_tickers, m_max), dtype=np.float32)

    for k in range(n_tickers):
        s_lo, s_hi = per_ticker_slices[k]
        embs_k = encoded_all[s_lo:s_hi]
        bound_k = per_ticker_bound[k]
        age_k_in = per_ticker_age[k]
        off_k_in = per_ticker_offhours[k]
        bags_k, mask_k, count_k, age_k, off_k = pack_daily_news_bags(
            embs_k,
            bound_k,
            n_sessions=n_sessions,
            max_articles_per_day=m_max,
            article_age_hours=age_k_in,
            article_is_offhours=off_k_in,
            stratified_recency=bool(stratified_recency_pack),
            return_metadata=True,
        )
        bag_embs[:, k] = bags_k
        bag_mask[:, k] = mask_k
        msg_count[:, k] = count_k
        bag_age_hours[:, k] = age_k
        bag_is_offhours[:, k] = off_k

    layer_mode = "scalar_mix" if len(feat_shape) == 2 else "layer11"
    assert bag_embs.shape == (n_sessions, n_tickers, m_max, *feat_shape)
    assert bag_mask.shape == (n_sessions, n_tickers, m_max)
    assert msg_count.shape == (n_sessions, n_tickers)
    assert raw_msg_count.shape == (n_sessions, n_tickers)
    assert bag_age_hours.shape == (n_sessions, n_tickers, m_max)
    assert bag_is_offhours.shape == (n_sessions, n_tickers, m_max)

    return {
        "calendar": cal.to_numpy(dtype="datetime64[ns]"),
        "tickers": np.asarray(ticker_list, dtype=str),
        "fold_id": fid,
        "layer_mode": layer_mode,
        "bag_embs": bag_embs,
        "bag_mask": bag_mask,
        "msg_count": msg_count,
        "raw_msg_count": raw_msg_count,
        "bag_age_hours": bag_age_hours,
        "bag_is_offhours": bag_is_offhours,
    }


def save_stage1_text_bag_cache(cache_path: Path, text_cache: Mapping[str, Any]) -> Path:
    """Persist fold-isolated Stage 1 FinBERT text-bag cache without pickle."""
    required = ("calendar", "tickers", "fold_id", "bag_embs", "bag_mask", "msg_count")
    missing = [k for k in required if k not in text_cache]
    if missing:
        raise KeyError(f"text_cache missing required keys: {missing}")

    bag_embs = np.asarray(text_cache["bag_embs"], dtype=np.float32)
    bag_mask = np.asarray(text_cache["bag_mask"], dtype=bool)
    msg_count = np.asarray(text_cache["msg_count"], dtype=np.int64)
    if (
        "raw_msg_count" in text_cache
        and text_cache["raw_msg_count"] is not None
    ):
        raw_msg_count = np.asarray(text_cache["raw_msg_count"], dtype=np.int64)
        if raw_msg_count.shape != msg_count.shape:
            raise ValueError(
                f"raw_msg_count shape {raw_msg_count.shape} != msg_count shape {msg_count.shape}"
            )
    else:
        raw_msg_count = msg_count.copy()

    if (
        "bag_age_hours" in text_cache
        and text_cache["bag_age_hours"] is not None
    ):
        bag_age_hours = np.asarray(text_cache["bag_age_hours"], dtype=np.float32)
        if bag_age_hours.shape != bag_mask.shape:
            raise ValueError(
                f"bag_age_hours shape {bag_age_hours.shape} != bag_mask shape {bag_mask.shape}"
            )
    else:
        bag_age_hours = np.zeros(bag_mask.shape, dtype=np.float32)

    if (
        "bag_is_offhours" in text_cache
        and text_cache["bag_is_offhours"] is not None
    ):
        bag_is_offhours = np.asarray(text_cache["bag_is_offhours"], dtype=np.float32)
        if bag_is_offhours.shape != bag_mask.shape:
            raise ValueError(
                f"bag_is_offhours shape {bag_is_offhours.shape} != bag_mask shape {bag_mask.shape}"
            )
    else:
        bag_is_offhours = np.zeros(bag_mask.shape, dtype=np.float32)

    layer_mode = str(
        text_cache.get("layer_mode", "scalar_mix" if bag_embs.ndim == 5 else "layer11")
    )
    payload = {
        "calendar": _calendar_to_iso_array(text_cache["calendar"]),
        "tickers": np.asarray([str(t) for t in text_cache["tickers"]], dtype=str),
        "fold_id": np.asarray(_validate_fold_id(int(text_cache["fold_id"])), dtype=np.int64),
        "layer_mode": np.asarray(_validate_layer_mode(layer_mode), dtype=str),
        "bag_embs": bag_embs,
        "bag_mask": bag_mask,
        "msg_count": msg_count,
        "raw_msg_count": raw_msg_count,
        "bag_age_hours": bag_age_hours,
        "bag_is_offhours": bag_is_offhours,
    }
    return _atomic_savez(cache_path, payload)


def load_stage1_text_bag_cache(cache_path: Path) -> dict[str, Any]:
    """Load fold-isolated Stage 1 FinBERT text-bag cache (backward-compatible with legacy .npz)."""
    path = Path(cache_path)
    with np.load(path, allow_pickle=False) as npz:
        calendar = pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize().to_numpy(
            dtype="datetime64[ns]"
        )
        bag_embs = np.asarray(npz["bag_embs"], dtype=np.float32)
        bag_mask = np.asarray(npz["bag_mask"], dtype=bool)
        msg_count = np.asarray(npz["msg_count"], dtype=np.int64)
        layer_mode = (
            str(npz["layer_mode"].item())
            if "layer_mode" in npz.files
            else ("scalar_mix" if bag_embs.ndim == 5 else "layer11")
        )
        raw_msg_count = (
            np.asarray(npz["raw_msg_count"], dtype=np.int64)
            if "raw_msg_count" in npz.files
            else msg_count.copy()
        )
        bag_age_hours = (
            np.asarray(npz["bag_age_hours"], dtype=np.float32)
            if "bag_age_hours" in npz.files
            else np.zeros(bag_mask.shape, dtype=np.float32)
        )
        bag_is_offhours = (
            np.asarray(npz["bag_is_offhours"], dtype=np.float32)
            if "bag_is_offhours" in npz.files
            else np.zeros(bag_mask.shape, dtype=np.float32)
        )
        return {
            "calendar": calendar,
            "tickers": np.asarray([str(t) for t in npz["tickers"].tolist()], dtype=str),
            "fold_id": int(npz["fold_id"].item()),
            "layer_mode": layer_mode,
            "bag_embs": bag_embs,
            "bag_mask": bag_mask,
            "msg_count": msg_count,
            "raw_msg_count": raw_msg_count,
            "bag_age_hours": bag_age_hours,
            "bag_is_offhours": bag_is_offhours,
        }
