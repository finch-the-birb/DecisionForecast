"""Sprint 4.13 smoke tests for pure-equity paper_clean universe filter, CLI, and Hydra config."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import scripts.prepare_stage1_cache as prep_cli
from src.data.stage1_cache import (
    CLEAN_UNIVERSE_SELECTION_PROTOCOL,
    NON_EQUITY_ETF_ETN_TICKERS,
    load_clean_universe_manifest,
    load_stage1_panel_cache,
    save_clean_universe_manifest,
    select_clean_liquid_universe,
    stage1_panel_cache_path,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

SPRINT_412_CONTAMINATED_31: tuple[str, ...] = (
    "QQQ",
    "VOO",
    "VTI",
    "EEM",
    "EFA",
    "FXI",
    "EWZ",
    "EWJ",
    "VWO",
    "XLF",
    "XLE",
    "XLK",
    "XLV",
    "XLI",
    "XLP",
    "XLU",
    "XLY",
    "XOP",
    "XBI",
    "IBB",
    "GDX",
    "VNQ",
    "TLT",
    "AGG",
    "LQD",
    "JNK",
    "GLD",
    "USO",
    "TQQQ",
    "UVXY",
    "VXX",
)

REQUIRED_STANDARD_NON_EQUITY_PEERS: tuple[str, ...] = (
    "SPY",
    "IVV",
    "DIA",
    "IWM",
    "IWF",
    "IWD",
    "IJR",
    "IJH",
    "MDY",
    "RSP",
    "VTV",
    "VUG",
    "VB",
    "VO",
    "VEGI",
    "VEA",
    "VEU",
    "VXUS",
    "IEMG",
    "IEFA",
    "KWEB",
    "MCHI",
    "INDA",
    "EWY",
    "EWT",
    "EWG",
    "EWU",
    "EWC",
    "EWA",
    "XLC",
    "XLB",
    "XLRE",
    "KRE",
    "KBE",
    "SMH",
    "SOXX",
    "IGV",
    "ARKK",
    "ARKW",
    "ARKG",
    "ARKF",
    "ARKQ",
    "ITA",
    "XRT",
    "XHB",
    "XME",
    "XES",
    "XPH",
    "XSD",
    "XBI",
    "GDXJ",
    "OIH",
    "AMJ",
    "AMLP",
    "IYR",
    "SCHH",
    "RWR",
    "VNQI",
    "HYG",
    "BND",
    "IEF",
    "SHY",
    "TIP",
    "MUB",
    "EMB",
    "BNDX",
    "VCIT",
    "VCSH",
    "BIL",
    "SGOV",
    "GOVT",
    "TBT",
    "TMF",
    "EDV",
    "ZROZ",
    "VGSH",
    "VGIT",
    "VGLT",
    "IEI",
    "TLH",
    "LQD",
    "SJNK",
    "SHYG",
    "BKLN",
    "PFF",
    "SLV",
    "IAU",
    "SGOL",
    "PPLT",
    "PALL",
    "UNG",
    "UCO",
    "SCO",
    "BOIL",
    "KOLD",
    "DBC",
    "PDBC",
    "DBA",
    "DBB",
    "DBO",
    "GSG",
    "URA",
    "LIT",
    "TAN",
    "ICLN",
    "JETS",
    "UUP",
    "FXE",
    "FXY",
    "FXB",
    "FXA",
    "FXC",
    "SQQQ",
    "QLD",
    "QID",
    "UPRO",
    "SPXL",
    "SPXS",
    "SSO",
    "SDS",
    "SDOW",
    "UDOW",
    "DDM",
    "DXD",
    "TNA",
    "TZA",
    "UWM",
    "TWM",
    "SOXL",
    "SOXS",
    "LABU",
    "LABD",
    "FAS",
    "FAZ",
    "ERX",
    "ERY",
    "TECL",
    "TECS",
    "NUGT",
    "DUST",
    "JNUG",
    "JDST",
    "YINN",
    "YANG",
    "BRZU",
    "AGQ",
    "ZSL",
    "UGL",
    "GLL",
    "VIXY",
    "VIXM",
    "VXZ",
    "SVXY",
    "UVIX",
    "SVOL",
    "TVIX",
    "ZIV",
    "BITO",
    "GBTC",
    "ETHE",
    "IWB",
    "IWR",
    "IWS",
    "IWP",
    "IWN",
    "IWO",
    "IWV",
    "VYM",
    "VIG",
    "SCHD",
    "SCHX",
    "SCHB",
    "SCHF",
    "SCHE",
    "SCHZ",
    "SCHP",
    "DVY",
    "SDY",
    "NOBL",
    "MTUM",
    "QUAL",
    "USMV",
    "VLUE",
    "SPLV",
    "QQEW",
    "ONEQ",
    "VT",
    "ACWI",
    "ACWX",
    "IXUS",
    "MINT",
    "JPST",
    "SHV",
    "^VIX",
    "VIX",
)


def _make_ohlcv_df(
    dates: pd.DatetimeIndex,
    *,
    seed: int,
    base_price: float = 100.0,
    volume_pre2020: float = 1_000_000.0,
    volume_post2020: float = 1_000_000.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(loc=0.0002, scale=0.011, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.003, size=n))
    spread = np.abs(rng.normal(0.006, 0.002, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    is_train_era = np.asarray(dates <= pd.Timestamp("2019-12-31"), dtype=bool)
    volume = np.where(is_train_era, float(volume_pre2020), float(volume_post2020))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _write_ohlcv_csv(path: Path, df: pd.DataFrame) -> None:
    out = df.copy()
    out.insert(0, "Date", pd.DatetimeIndex(out.index).strftime("%Y-%m-%d"))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def _make_vix_df(dates: pd.DatetimeIndex, *, seed: int = 77) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    levels = 18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(dates))))
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Close": np.clip(levels, 9.0, 80.0),
        }
    )


def test_non_equity_denylist_completeness_and_pure_equity_disjointness() -> None:
    """Verify offline denylist covers all 31 Sprint 4.12 ETFs + peers and 0 Stage 1 equities."""
    assert isinstance(NON_EQUITY_ETF_ETN_TICKERS, frozenset)
    assert len(SPRINT_412_CONTAMINATED_31) == 31
    assert all(
        isinstance(sym, str) and sym == sym.strip().upper() and len(sym) > 0
        for sym in NON_EQUITY_ETF_ETN_TICKERS
    )

    missing_31 = set(SPRINT_412_CONTAMINATED_31) - NON_EQUITY_ETF_ETN_TICKERS
    assert not missing_31, f"Missing Sprint 4.12 contaminated symbols: {sorted(missing_31)}"

    missing_peers = set(REQUIRED_STANDARD_NON_EQUITY_PEERS) - NON_EQUITY_ETF_ETN_TICKERS
    assert not missing_peers, f"Missing standard non-equity peers: {sorted(missing_peers)}"

    raw_stage1 = OmegaConf.load(CONFIG_DIR / "data" / "fnspid_stage1.yaml")
    paper_61 = {str(t).strip().upper() for t in raw_stage1.tickers.paper}
    dev_15 = {str(t).strip().upper() for t in raw_stage1.tickers.dev}
    assert len(paper_61) == 61
    assert len(dev_15) == 15
    assert paper_61.isdisjoint(NON_EQUITY_ETF_ETN_TICKERS)
    assert dev_15.isdisjoint(NON_EQUITY_ETF_ETN_TICKERS)

    doc = (select_clean_liquid_universe.__doc__ or "").lower()
    assert "survivor" in doc
    assert "2019-12-31" in doc or "train_liquidity_cutoff" in doc
    assert "zero survivorship bias" not in doc


def test_select_clean_liquid_universe_rejects_all_31_etfs_and_supports_whitelist(
    tmp_path: Path,
) -> None:
    """Verify all 31 ETFs/ETNs are rejected when exclude_non_equity=True despite higher Fold-1 volume."""
    prices_dir = tmp_path / "Stock_price" / "full_history"
    prices_dir.mkdir(parents=True)
    dates = pd.bdate_range("2014-09-01", "2023-12-29")

    spy_df = _make_ohlcv_df(dates, seed=1, base_price=300.0, volume_pre2020=60_000_000.0)
    _write_ohlcv_csv(prices_dir / "SPY.csv", spy_df)
    _make_vix_df(dates, seed=2).to_csv(prices_dir / "VIX.csv", index=False)

    # Write all 31 contaminated ETFs/ETNs with massive Fold-1 Train dollar volume (~$6B-$9B/day)
    for idx, etf_sym in enumerate(SPRINT_412_CONTAMINATED_31):
        etf_df = _make_ohlcv_df(
            dates,
            seed=100 + idx,
            base_price=200.0,
            volume_pre2020=30_000_000.0 + idx * 500_000.0,
            volume_post2020=30_000_000.0,
        )
        # Mix case on a couple of CSV filenames to confirm case-insensitive stem normalization
        csv_name = f"{etf_sym.lower()}.csv" if idx % 7 == 0 else f"{etf_sym}.csv"
        _write_ohlcv_csv(prices_dir / csv_name, etf_df)

    # Write 5 single-name equities with smaller Fold-1 Train dollar volume (~$100M-$500M/day)
    equities_ranked = [
        ("AAPL", 5_000_000.0),
        ("MSFT", 4_000_000.0),
        ("NVDA", 3_000_000.0),
        ("AMZN", 2_000_000.0),
        ("GOOGL", 1_000_000.0),
    ]
    for idx, (eq_sym, pre_vol) in enumerate(equities_ranked):
        eq_df = _make_ohlcv_df(
            dates,
            seed=300 + idx,
            base_price=100.0,
            volume_pre2020=pre_vol,
            volume_post2020=pre_vol,
        )
        _write_ohlcv_csv(prices_dir / f"{eq_sym}.csv", eq_df)

    # 1) Default exclude_non_equity=True rejects all 31 ETFs/ETNs and selects only pure equities
    manifest_pure = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=10,
        min_valid_ratio=0.98,
    )
    roundtrip = json.loads(json.dumps(manifest_pure))
    assert roundtrip["tickers"] == ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
    assert roundtrip["n_selected"] == 5
    assert roundtrip["n_candidates_scanned"] == 5
    assert roundtrip["n_passed_filters"] == 5
    assert roundtrip["selection_protocol"] == CLEAN_UNIVERSE_SELECTION_PROTOCOL
    assert roundtrip["selection_protocol"] == "survivor_conditioned_panel_causal_liquidity_rank"
    assert roundtrip["exclude_non_equity"] is True
    assert roundtrip["n_excluded_non_equity"] == 31
    assert roundtrip["excluded_non_equity_tickers"] == sorted(SPRINT_412_CONTAMINATED_31)
    assert set(roundtrip["tickers"]).isdisjoint(NON_EQUITY_ETF_ETN_TICKERS)

    # 2) Backward compatibility: exclude_non_equity=False restores high-volume ETFs/ETNs
    manifest_unfiltered = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=10,
        min_valid_ratio=0.98,
        exclude_non_equity=False,
    )
    assert manifest_unfiltered["exclude_non_equity"] is False
    assert manifest_unfiltered["n_excluded_non_equity"] == 0
    assert manifest_unfiltered["excluded_non_equity_tickers"] == []
    assert manifest_unfiltered["n_candidates_scanned"] == 36
    assert manifest_unfiltered["n_selected"] == 10
    assert set(manifest_unfiltered["tickers"]).issubset(set(SPRINT_412_CONTAMINATED_31))

    # 3) Deterministic allowed_tickers whitelist (with and without exclude_non_equity)
    manifest_whitelist_eq = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=10,
        allowed_tickers=[" nvda ", "googl", "TQQQ", "uvxy"],
        exclude_non_equity=True,
    )
    assert manifest_whitelist_eq["tickers"] == ["NVDA", "GOOGL"]
    assert manifest_whitelist_eq["n_excluded_non_equity"] == 2
    assert manifest_whitelist_eq["excluded_non_equity_tickers"] == ["TQQQ", "UVXY"]

    manifest_whitelist_all = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=10,
        allowed_tickers=["nvda", "TQQQ"],
        exclude_non_equity=False,
    )
    assert manifest_whitelist_all["tickers"] == ["TQQQ", "NVDA"]

    manifest_empty_whitelist = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=10,
        allowed_tickers=[],
    )
    assert manifest_empty_whitelist["tickers"] == []
    assert manifest_empty_whitelist["n_selected"] == 0


def test_prepare_stage1_cache_cli_exclude_non_equity_and_manifest_upgrade(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify --exclude-non-equity CLI flags and auto-rescan when cached manifest is contaminated."""
    parser = prep_cli.build_arg_parser()
    assert parser.parse_args([]).exclude_non_equity is None
    assert parser.parse_args(["--exclude-non-equity"]).exclude_non_equity is True
    assert parser.parse_args(["--no-exclude-non-equity"]).exclude_non_equity is False

    prices_dir = tmp_path / "Stock_price" / "full_history"
    prices_dir.mkdir(parents=True)
    dates = pd.bdate_range("2014-09-01", "2023-12-29")

    spy_df = _make_ohlcv_df(dates, seed=10, base_price=300.0, volume_pre2020=50_000_000.0)
    _write_ohlcv_csv(prices_dir / "SPY.csv", spy_df)
    _make_vix_df(dates, seed=11).to_csv(prices_dir / "VIX.csv", index=False)

    # ETFs have 10x the Fold-1 Train dollar volume of single-name equities
    _write_ohlcv_csv(
        prices_dir / "TQQQ.csv",
        _make_ohlcv_df(dates, seed=12, base_price=150.0, volume_pre2020=25_000_000.0),
    )
    _write_ohlcv_csv(
        prices_dir / "QQQ.csv",
        _make_ohlcv_df(dates, seed=13, base_price=200.0, volume_pre2020=20_000_000.0),
    )
    _write_ohlcv_csv(
        prices_dir / "AAPL.csv",
        _make_ohlcv_df(dates, seed=14, base_price=120.0, volume_pre2020=2_500_000.0),
    )
    _write_ohlcv_csv(
        prices_dir / "MSFT.csv",
        _make_ohlcv_df(dates, seed=15, base_price=110.0, volume_pre2020=2_000_000.0),
    )

    # First run with --no-exclude-non-equity writes an unfiltered manifest selecting TQQQ & QQQ
    prep_cli.main(
        [
            "--root",
            str(tmp_path),
            "--ticker-set",
            "paper_clean",
            "--clean-universe-size",
            "2",
            "--no-exclude-non-equity",
            "--folds",
            "1",
            "--skip-text",
        ]
    )
    manifest_path = tmp_path / "cache" / "paper_clean_universe.json"
    unfiltered_manifest = load_clean_universe_manifest(manifest_path)
    assert unfiltered_manifest["exclude_non_equity"] is False
    assert set(unfiltered_manifest["tickers"]) == {"TQQQ", "QQQ"}

    # Next run with default exclude_non_equity=True (and WITHOUT --scan-clean-universe)
    # detects exclude_non_equity=False on the existing manifest, warns, rescans, and rebuilds!
    with caplog.at_level(logging.WARNING):
        prep_cli.main(
            [
                "--root",
                str(tmp_path),
                "--ticker-set",
                "paper_clean",
                "--clean-universe-size",
                "2",
                "--folds",
                "1",
                "--skip-text",
                "--overwrite",
            ]
        )
    assert any("exclude_non_equity" in rec.message for rec in caplog.records)
    rebuilt_manifest = load_clean_universe_manifest(manifest_path)
    assert rebuilt_manifest["exclude_non_equity"] is True
    assert rebuilt_manifest["selection_protocol"] == CLEAN_UNIVERSE_SELECTION_PROTOCOL
    assert rebuilt_manifest["n_excluded_non_equity"] == 2
    assert rebuilt_manifest["tickers"] == ["AAPL", "MSFT"]

    rebuilt_panel = load_stage1_panel_cache(
        stage1_panel_cache_path(tmp_path, "paper_clean", 1)
    )
    assert rebuilt_panel["tickers"].tolist() == ["AAPL", "MSFT"]

    # If manifest has exclude_non_equity=False and prices_dir is missing, raises clean ValueError
    no_prices_root = tmp_path / "no_prices_root"
    stale_manifest_path = no_prices_root / "cache" / "paper_clean_universe.json"
    save_clean_universe_manifest(
        stale_manifest_path,
        {"tickers": ["TQQQ", "AAPL"], "exclude_non_equity": False},
    )
    assert not (no_prices_root / "Stock_price").exists()
    cfg = OmegaConf.load(CONFIG_DIR / "data" / "fnspid_stage1.yaml")
    with pytest.raises(ValueError, match="exclude_non_equity"):
        prep_cli.resolve_ticker_universe(
            cfg,  # type: ignore[arg-type]
            root=no_prices_root,
            ticker_set="paper_clean",
            folds=[1],
            exclude_non_equity=True,
        )
    shutil.rmtree(no_prices_root)


def test_fnspid_stage1_yaml_and_hydra_compose_sprint413_contract() -> None:
    """Verify fnspid_stage1.yaml preserves 61/15 tickers and adds pure-equity + Hawkes keys."""
    raw_cfg = OmegaConf.load(CONFIG_DIR / "data" / "fnspid_stage1.yaml")
    assert len(raw_cfg.tickers.paper) == 61
    assert len(raw_cfg.tickers.dev) == 15
    assert list(raw_cfg.tickers.paper_clean) == []
    assert raw_cfg.clean_universe_size == 100
    assert raw_cfg.clean_min_valid_ratio == pytest.approx(0.98)
    assert raw_cfg.clean_exclude_non_equity is True
    assert raw_cfg.text.alpha_age_init == pytest.approx(-1.5)
    assert raw_cfg.text.carryover_threshold_hours == pytest.approx(24.0)

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["data=fnspid_stage1"])

    assert len(cfg.data.tickers.paper) == 61
    assert len(cfg.data.tickers.dev) == 15
    assert list(cfg.data.tickers.paper_clean) == []
    assert cfg.data.clean_exclude_non_equity is True
    assert cfg.data.text.alpha_age_init == pytest.approx(-1.5)
    assert cfg.data.text.carryover_threshold_hours == pytest.approx(24.0)
