"""Sprint 4.12 smoke tests for paper_clean universe scanner and Hawkes/hygiene text cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import scripts.prepare_stage1_cache as prep_cli
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    load_clean_universe_manifest,
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    select_clean_liquid_universe,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)

pytestmark = pytest.mark.smoke


def _make_ohlcv_df(
    dates: pd.DatetimeIndex,
    *,
    seed: int,
    base_price: float = 100.0,
    volume_Pre2020: float = 1_000_000.0,
    volume_Post2020: float = 1_000_000.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(loc=0.0002, scale=0.012, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.003, size=n))
    spread = np.abs(rng.normal(0.006, 0.002, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    is_train_era = np.asarray(dates <= pd.Timestamp("2019-12-31"), dtype=bool)
    volume = np.where(is_train_era, float(volume_Pre2020), float(volume_Post2020))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _write_ohlcv_csv(path: Path, df: pd.DataFrame) -> None:
    out = df.copy()
    out.insert(0, "Date", pd.DatetimeIndex(out.index).strftime("%Y-%m-%d"))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def _make_vix_df(dates: pd.DatetimeIndex, *, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    levels = 18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, size=len(dates))))
    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Close": np.clip(levels, 9.0, 80.0),
        }
    )


def test_select_clean_liquid_universe_zero_lookahead_and_paper_clean_cli(
    tmp_path: Path,
) -> None:
    """Verify delisted/gappy rejection, zero post-2019 volume lookahead, and paper_clean CLI."""
    prices_dir = tmp_path / "Stock_price" / "full_history"
    prices_dir.mkdir(parents=True)
    dates = pd.bdate_range("2014-09-01", "2023-12-29")

    spy_df = _make_ohlcv_df(dates, seed=1, base_price=300.0, volume_Pre2020=50_000_000.0)
    _write_ohlcv_csv(prices_dir / "SPY.csv", spy_df)
    _make_vix_df(dates, seed=2).to_csv(prices_dir / "VIX.csv", index=False)

    # 1. STEADY: high causal Fold-1 Train dollar volume (~$200M/day), steady post-2020
    steady_df = _make_ohlcv_df(
        dates,
        seed=11,
        base_price=100.0,
        volume_Pre2020=2_500_000.0,
        volume_Post2020=2_500_000.0,
    )
    _write_ohlcv_csv(prices_dir / "STEADY.csv", steady_df)

    # 2. SECOND: medium causal Fold-1 Train dollar volume (~$90M/day)
    second_df = _make_ohlcv_df(
        dates,
        seed=12,
        base_price=100.0,
        volume_Pre2020=900_000.0,
        volume_Post2020=900_000.0,
    )
    _write_ohlcv_csv(prices_dir / "SECOND.csv", second_df)

    # 3. PUMP2021: tiny Fold-1 Train dollar volume (~$4M/day), 5000x post-2020 meme volume pump!
    # Zero-lookahead rule: MUST NOT outrank STEADY or SECOND!
    pump_df = _make_ohlcv_df(
        dates,
        seed=13,
        base_price=100.0,
        volume_Pre2020=40_000.0,
        volume_Post2020=200_000_000.0,
    )
    _write_ohlcv_csv(prices_dir / "PUMP2021.csv", pump_df)

    # 4. DELIST22: huge Train liquidity, but delisted in June 2022 -> MUST BE REJECTED!
    delist_dates = dates[dates <= pd.Timestamp("2022-06-15")]
    delist_df = _make_ohlcv_df(
        delist_dates,
        seed=14,
        base_price=150.0,
        volume_Pre2020=10_000_000.0,
        volume_Post2020=10_000_000.0,
    )
    _write_ohlcv_csv(prices_dir / "DELIST22.csv", delist_df)

    # 5. GAPPY90: tradable through 2023-12-29, huge Train liquidity, but missing 10% of bars (< 0.98)
    gappy_full = _make_ohlcv_df(
        dates,
        seed=15,
        base_price=120.0,
        volume_Pre2020=8_000_000.0,
        volume_Post2020=8_000_000.0,
    )
    keep_mask = np.ones(len(gappy_full), dtype=bool)
    # Drop every 10th bar except the final 30 bars so it is still tradable at calendar[-1]
    drop_positions = np.arange(100, len(gappy_full) - 30, 10)
    keep_mask[drop_positions] = False
    _write_ohlcv_csv(prices_dir / "GAPPY90.csv", gappy_full.iloc[keep_mask])

    # 6. Tie-break pair: identical OHLCV series -> alphabetical tie-break ("TIE_A" before "TIE_B")
    tie_df = _make_ohlcv_df(
        dates,
        seed=16,
        base_price=50.0,
        volume_Pre2020=20_000.0,
        volume_Post2020=20_000.0,
    )
    _write_ohlcv_csv(prices_dir / "TIE_B.csv", tie_df)
    _write_ohlcv_csv(prices_dir / "TIE_A.csv", tie_df)

    # Top-2 target_size test: proves PUMP2021 does NOT displace STEADY or SECOND
    manifest_top2 = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=2,
        min_valid_ratio=0.98,
    )
    # JSON round-trip check
    roundtrip = json.loads(json.dumps(manifest_top2))
    assert roundtrip["tickers"] == ["STEADY", "SECOND"]
    assert roundtrip["n_selected"] == 2
    assert roundtrip["n_candidates_scanned"] == 7
    assert roundtrip["n_passed_filters"] == 5

    stats = manifest_top2["per_ticker_stats"]
    assert stats["DELIST22"]["passed"] is False
    assert stats["DELIST22"]["tradable_at_end"] is False
    assert stats["DELIST22"]["reject_reason"] == "not_tradable_at_end_date"

    assert stats["GAPPY90"]["passed"] is False
    assert stats["GAPPY90"]["valid_ratio"] < 0.98
    assert stats["GAPPY90"]["reject_reason"] == "below_min_valid_ratio"

    assert (
        stats["STEADY"]["median_train_dollar_volume"]
        > stats["SECOND"]["median_train_dollar_volume"]
        > stats["PUMP2021"]["median_train_dollar_volume"]
    )

    # Full ranking check including alphabetical tie-breaking
    manifest_all = select_clean_liquid_universe(
        prices_dir,
        spy_df,
        start_date="2015-01-01",
        end_date="2023-12-31",
        target_size=10,
        min_valid_ratio=0.98,
    )
    assert manifest_all["tickers"] == ["STEADY", "SECOND", "PUMP2021", "TIE_A", "TIE_B"]

    # CLI end-to-end: --ticker-set paper_clean auto-scans, writes manifest, and builds panel cache
    written = prep_cli.main(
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
        ]
    )
    expected_manifest = tmp_path / "cache" / "paper_clean_universe.json"
    expected_panel = stage1_panel_cache_path(tmp_path, "paper_clean", 1)
    assert expected_manifest.is_file()
    assert written == [expected_panel]

    loaded_manifest = load_clean_universe_manifest(expected_manifest)
    assert loaded_manifest["tickers"] == ["STEADY", "SECOND"]
    loaded_panel = load_stage1_panel_cache(expected_panel)
    assert loaded_panel["tickers"].tolist() == ["STEADY", "SECOND"]
    assert loaded_panel["is_tradable_panel"][-1].all()

    # Subsequent paper_clean resolution loads existing manifest without rescanning
    cfg = OmegaConf.load("configs/data/fnspid_stage1.yaml")
    assert len(cfg.tickers.dev) == 15
    assert len(cfg.tickers.paper) == 61
    resolved_from_manifest, wrote_again = prep_cli.resolve_ticker_universe(
        cfg,
        root=tmp_path,
        ticker_set="paper_clean",
        folds=[1],
    )
    assert resolved_from_manifest == ["STEADY", "SECOND"]
    assert wrote_again is None

    # Explicit cfg.tickers.paper_clean takes priority over manifest file
    cfg_override = OmegaConf.merge(cfg, {"tickers": {"paper_clean": ["SECOND"]}})
    resolved_override, _ = prep_cli.resolve_ticker_universe(
        cfg_override,  # type: ignore[arg-type]
        root=tmp_path,
        ticker_set="paper_clean",
        folds=[1],
    )
    assert resolved_override == ["SECOND"]


def test_build_fold_text_bag_cache_hygiene_dedup_and_hawkes_timing(
    tmp_path: Path,
) -> None:
    """Verify Cyrillic rejection, pre-FinBERT dedup, raw_msg_count, and Hawkes timing round-trip."""
    # Fri 2021-01-15 -> Mon 2021-01-18 is MLK holiday -> Tue 2021-01-19 is session 1
    calendar = pd.DatetimeIndex(["2021-01-15", "2021-01-19", "2021-01-20"])
    tickers = ["AAPL", "MSFT"]

    news_aapl = pd.DataFrame(
        {
            "Date": [
                # Bound to session 1 (2021-01-19):
                "2021-01-16T12:00:00-05:00",  # 1. Weekend Russian Lenta.ru -> DROPPED
                "2021-01-17T10:00:00-05:00",  # 2. Short junk (<20 chars) -> DROPPED
                "2021-01-17T16:00:00-05:00",  # 3. Valid off-hours wire original (48h before Tue 16:00 ET)
                "2021-01-17T18:00:00-05:00",  # 4. Near-duplicate wire reprint #1 -> COLLAPSED
                "2021-01-18T09:00:00-05:00",  # 5. Exact wire reprint #2 -> COLLAPSED
                "2021-01-19T10:00:00-05:00",  # 6. Valid intraday earnings article (6h before Tue 16:00 ET)
                # Bound to session 0 (2021-01-15):
                "2021-01-15T14:00:00-05:00",  # 7. Valid Fri intraday article (2h before Fri 16:00 ET)
            ],
            "Lsa_summary": [
                "Акции Apple выросли на фоне публикации квартального отчета Lenta.ru в Москве",
                "Too short",
                "Apple announces record quarterly iPhone revenue growth across North America and Europe markets",
                "Apple announces record quarterly iPhone revenue growth across North America and Europe markets!",
                "Apple announces record quarterly iPhone revenue growth across North America and Europe markets",
                "Analysts raise Apple price target following strong semiconductor supply chain commentary Tuesday",
                "Institutional investors increase Apple holdings ahead of upcoming product launch event Friday",
            ],
            "Article_title": [f"Headline {i}" for i in range(7)],
        }
    )
    news_msft = pd.DataFrame(columns=["Date", "Lsa_summary", "Article_title"])

    encoded_calls: list[list[str]] = []

    def counting_encoder(texts: list[str] | tuple[str, ...]) -> np.ndarray:
        batch = [str(t) for t in texts]
        encoded_calls.append(batch)
        arr = np.zeros((len(batch), 768), dtype=np.float32)
        for idx in range(len(batch)):
            arr[idx] = float(idx + 1)
        return arr

    text_cache = build_fold_text_bag_cache(
        {"AAPL": news_aapl, "MSFT": news_msft},
        calendar,
        tickers,
        fold_id=1,
        encoder_fn=counting_encoder,  # type: ignore[arg-type]
        max_articles_per_day=4,
        clean_english_only=True,
        min_chars=20,
        dedup_jaccard_threshold=0.85,
        stratified_recency_pack=True,
    )

    # Exactly 1 call to encoder_fn with ONLY the 3 unique clean English texts:
    # Session 0 (1 unique) + Session 1 (4 valid English -> 2 unique after collapsing 2 reprints)
    assert len(encoded_calls) == 1
    assert len(encoded_calls[0]) == 3
    assert all(
        not any("\u0400" <= ch <= "\u04ff" for ch in txt) for txt in encoded_calls[0]
    )

    # raw_msg_count tracks pre-dedup valid English items (4 on session 1), msg_count tracks post-dedup (2)
    assert text_cache["raw_msg_count"].shape == (3, 2)
    assert text_cache["raw_msg_count"].dtype == np.int64
    assert text_cache["raw_msg_count"][:, 0].tolist() == [1, 4, 0]
    assert text_cache["msg_count"][:, 0].tolist() == [1, 2, 0]
    assert int(text_cache["raw_msg_count"][1, 0]) > int(text_cache["msg_count"][1, 0])

    # Check Hawkes timing arrays on Session 0 (1 intraday article, 2h old) and Session 1 (1 offhours 48h, 1 intraday 6h)
    age = text_cache["bag_age_hours"]
    off = text_cache["bag_is_offhours"]
    mask = text_cache["bag_mask"]
    assert age.shape == (3, 2, 4) and age.dtype == np.float32
    assert off.shape == (3, 2, 4) and off.dtype == np.float32
    assert mask[0, 0].tolist() == [True, False, False, False]
    assert pytest.approx(float(age[0, 0, 0]), abs=1e-4) == 2.0
    assert pytest.approx(float(off[0, 0, 0]), abs=1e-6) == 0.0

    assert mask[1, 0].tolist() == [True, True, False, False]
    np.testing.assert_allclose(age[1, 0, :2], np.array([48.0, 6.0], dtype=np.float32), atol=1e-4)
    np.testing.assert_allclose(off[1, 0, :2], np.array([1.0, 0.0], dtype=np.float32), atol=1e-6)

    # Save & load round-trip
    cache_path = stage1_text_bag_cache_path(tmp_path, "dev", 1, layer_mode="layer11")
    save_stage1_text_bag_cache(cache_path, text_cache)
    loaded = load_stage1_text_bag_cache(cache_path)
    np.testing.assert_array_equal(loaded["raw_msg_count"], text_cache["raw_msg_count"])
    np.testing.assert_allclose(loaded["bag_age_hours"], text_cache["bag_age_hours"])
    np.testing.assert_allclose(loaded["bag_is_offhours"], text_cache["bag_is_offhours"])


def test_legacy_text_bag_npz_loads_with_zero_filled_temporal_arrays_and_diagnostics(
    tmp_path: Path,
) -> None:
    """Verify legacy .npz without Hawkes/hygiene keys loads cleanly and enriched diagnostics work."""
    legacy_path = tmp_path / "cache" / "stage1_text_bags_dev_layer11_fold1.npz"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)

    cal = pd.bdate_range("2015-01-02", "2023-12-29")
    n_dates = len(cal)
    tickers = ["AAPL", "FB"]
    bag_embs = np.zeros((n_dates, 2, 4, 768), dtype=np.float32)
    bag_mask = np.zeros((n_dates, 2, 4), dtype=bool)
    msg_count = np.zeros((n_dates, 2), dtype=np.int64)
    bag_mask[200, 0, :2] = True
    msg_count[200, 0] = 2

    # Write a legacy pre-Sprint-4.12 .npz lacking raw_msg_count, bag_age_hours, bag_is_offhours
    np.savez_compressed(
        legacy_path,
        calendar=np.asarray(cal.strftime("%Y-%m-%d"), dtype=str),
        tickers=np.asarray(tickers, dtype=str),
        fold_id=np.asarray(1, dtype=np.int64),
        layer_mode=np.asarray("layer11", dtype=str),
        bag_embs=bag_embs,
        bag_mask=bag_mask,
        msg_count=msg_count,
    )

    loaded_legacy = load_stage1_text_bag_cache(legacy_path)
    assert loaded_legacy["bag_age_hours"].shape == (n_dates, 2, 4)
    assert loaded_legacy["bag_age_hours"].dtype == np.float32
    assert float(np.max(np.abs(loaded_legacy["bag_age_hours"]))) == 0.0
    assert loaded_legacy["bag_is_offhours"].shape == (n_dates, 2, 4)
    assert loaded_legacy["bag_is_offhours"].dtype == np.float32
    assert float(np.max(np.abs(loaded_legacy["bag_is_offhours"]))) == 0.0
    np.testing.assert_array_equal(loaded_legacy["raw_msg_count"], msg_count)

    # Also verify enriched diagnose_text_bag_coverage on a cache with dedup + offhours
    spy_df = _make_ohlcv_df(cal, seed=21, base_price=300.0)
    vix_df = _make_vix_df(cal, seed=22).set_index(cal)
    panel = build_stage1_panel_arrays(
        {
            "AAPL": _make_ohlcv_df(cal, seed=23, base_price=120.0),
            "FB": _make_ohlcv_df(cal, seed=24, base_price=180.0),
        },
        spy_df,
        vix_df["Close"],
        tickers,
        start_date=str(cal[0].date()),
        end_date=str(cal[-1].date()),
    )
    panel_path = stage1_panel_cache_path(tmp_path, "dev", 1)
    save_stage1_panel_cache(panel_path, panel)

    raw_msg_count = msg_count.copy()
    raw_msg_count[200, 0] = 4  # 4 raw articles -> 2 post-dedup (50% reduction)
    bag_is_offhours = np.zeros((n_dates, 2, 4), dtype=np.float32)
    bag_is_offhours[200, 0, 0] = 1.0  # 1 of 2 active slots is off-hours (50% share)

    enriched_cache: dict[str, Any] = {
        "calendar": panel["calendar"],
        "tickers": np.asarray(tickers, dtype=str),
        "fold_id": 1,
        "layer_mode": "layer11",
        "bag_embs": bag_embs,
        "bag_mask": bag_mask,
        "msg_count": msg_count,
        "raw_msg_count": raw_msg_count,
        "bag_age_hours": np.zeros((n_dates, 2, 4), dtype=np.float32),
        "bag_is_offhours": bag_is_offhours,
    }
    save_stage1_text_bag_cache(legacy_path, enriched_cache)

    diag = prep_cli.diagnose_text_bag_coverage(enriched_cache, panel=panel, folds=(1,))
    train_stats = diag["folds"][1]["train"]
    assert train_stats["mean_raw_articles_per_day"] > train_stats["mean_articles_per_day"]
    assert pytest.approx(train_stats["dedup_reduction_ratio"], abs=1e-6) == 0.5
    assert pytest.approx(train_stats["offhours_slot_share"], abs=1e-6) == 0.5

    # Verify prepare_stage1_caches forwards alias resolution (META -> FB) and missing symbol recovery ($AAPL)
    prices_dir = tmp_path / "Stock_price" / "full_history"
    _write_ohlcv_csv(prices_dir / "SPY.csv", spy_df.iloc[:60])
    _make_vix_df(cal[:60], seed=25).to_csv(prices_dir / "VIX.csv", index=False)
    _write_ohlcv_csv(prices_dir / "AAPL.csv", _make_ohlcv_df(cal[:60], seed=26))
    _write_ohlcv_csv(prices_dir / "FB.csv", _make_ohlcv_df(cal[:60], seed=27))

    news_dir = tmp_path / "Stock_news"
    news_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "Date": [
                f"{cal[10].strftime('%Y-%m-%d')} 11:00:00",
                f"{cal[12].strftime('%Y-%m-%d')} 14:30:00",
                f"{cal[14].strftime('%Y-%m-%d')} 13:00:00",
            ],
            "Stock_symbol": ["META", "", "AAPL"],
            "Lsa_summary": [
                "Meta Platforms reports strong advertising revenue growth across social media apps",
                "Strong institutional buying pushes $AAPL higher following flagship smartphone demand",
                "Лидеры рынка обсудили новости технологий на конференции Lenta.ru в России",
            ],
            "Article_title": ["Meta Q4", "Apple rally", "Lenta tech"],
        }
    ).to_csv(news_dir / "nasdaq_exteral_data.csv", index=False)

    prep_cli.prepare_stage1_caches(
        root=tmp_path,
        tickers=["AAPL", "FB"],
        ticker_set="dev",
        folds=[2],
        start_date=str(cal[0].date()),
        end_date=str(cal[59].date()),
        clean_english_only=True,
        recover_missing_symbols=True,
        use_ticker_aliases=True,
        overwrite=True,
        encoder_fn=lambda txts: np.ones((len(txts), 768), dtype=np.float32),
    )
    loaded_f2 = load_stage1_text_bag_cache(
        stage1_text_bag_cache_path(tmp_path, "dev", 2, layer_mode="layer11")
    )
    # AAPL gets recovered $AAPL row (Cyrillic dropped), FB gets aliased META row
    assert int(loaded_f2["msg_count"][:, 0].sum()) == 1
    assert int(loaded_f2["msg_count"][:, 1].sum()) == 1
