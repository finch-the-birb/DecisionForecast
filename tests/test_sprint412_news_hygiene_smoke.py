"""Smoke tests for Sprint 4.12 FNSPID deterministic news hygiene and paper_clean config."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.data.dataset import (
    TICKER_SYMBOL_ALIASES,
    _load_news_for_ticker,
    deduplicate_session_texts,
    is_valid_english_financial_text,
    normalize_news_dedup_tokens,
    precache_news_for_tickers,
    recover_explicit_ticker_symbols,
    resolve_ticker_aliases,
)
from src.data.paths import local_news_path

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def test_ticker_symbol_aliases_and_resolver() -> None:
    assert TICKER_SYMBOL_ALIASES["FB"] == ("FB", "META")
    assert TICKER_SYMBOL_ALIASES["META"] == ("META", "FB")
    assert TICKER_SYMBOL_ALIASES["GOOGL"] == ("GOOGL", "GOOG")
    assert TICKER_SYMBOL_ALIASES["GOOG"] == ("GOOG", "GOOGL")

    assert resolve_ticker_aliases("fb") == ("FB", "META")
    assert resolve_ticker_aliases(" META ") == ("META", "FB")
    assert resolve_ticker_aliases("aapl") == ("AAPL",)
    assert resolve_ticker_aliases("   ") == ()


def test_is_valid_english_financial_text_hygiene() -> None:
    # Russian Lenta.ru Cyrillic contamination must be strictly rejected at max_cyrillic_ratio=0.0
    lenta_ru = "Акции Сбербанка и Газпрома выросли на торгах Московской биржи в пятницу"
    assert is_valid_english_financial_text(lenta_ru) is False

    mixed_cyrillic = "Apple reports strong Q4 iPhone sales; рынок отреагировал ростом"
    assert is_valid_english_financial_text(mixed_cyrillic, max_cyrillic_ratio=0.0) is False
    assert is_valid_english_financial_text(mixed_cyrillic, max_cyrillic_ratio=0.5) is True

    # Short (< min_chars), null-like strings, URL-only strings, and boilerplate must fail
    assert is_valid_english_financial_text("   short headline   ", min_chars=20) is False
    for null_tok in ("nan", "NaN", "none", "None", "null", "NULL", ""):
        assert is_valid_english_financial_text(null_tok, min_chars=1) is False

    assert (
        is_valid_english_financial_text(
            "https://www.nasdaq.com/articles/apple-q4-earnings-beat-consensus-2023"
        )
        is False
    )
    assert (
        is_valid_english_financial_text(
            "www.benzinga.com/news/23/11/apple-revenue-guidance-update"
        )
        is False
    )

    for boiler in (
        "Click here",
        "Read more",
        "Subscribe now",
        "Click here to read more about this stock.",
        "Read more about our premium market newsletter.",
        "Subscribe now to unlock full financial alerts!",
    ):
        assert is_valid_english_financial_text(boiler, min_chars=5) is False

    # Fewer than 3 alphabetic words or low ASCII alphabetic ratio must fail
    assert is_valid_english_financial_text("AAPL +5.25% 2023-11-02 1000000") is False
    assert is_valid_english_financial_text("東京証券取引所の株価指数が大幅に上昇しました today news") is False

    # Clean English financial headlines and LSA summaries must pass
    valid_headline = "Apple reports record fourth-quarter Services revenue beating consensus"
    valid_summary = (
        "Microsoft Corp. posted fiscal Q1 cloud revenue of $31.8 billion, up 24% year over year, "
        "driven by enterprise Azure adoption and margin expansion."
    )
    assert is_valid_english_financial_text(valid_headline) is True
    assert is_valid_english_financial_text(valid_summary) is True


def test_recover_explicit_ticker_symbols_deterministic() -> None:
    active = ["AAPL", "JPM", "MSFT", "META", "NVDA", "SPY"]

    text_multi = (
        "Tech and banks led gains as Apple (NASDAQ: AAPL), JPMorgan (NYSE:JPM), "
        "NVIDIA NASDAQ:NVDA, and $MSFT rose alongside (AMEX: SPY)."
    )
    assert recover_explicit_ticker_symbols(text_multi, active) == [
        "AAPL",
        "JPM",
        "MSFT",
        "NVDA",
        "SPY",
    ]

    # Corporate rename alias: $FB or (NASDAQ: FB) maps to META when META is in active_tickers
    assert recover_explicit_ticker_symbols("Shares of $FB jumped 8% after hours.", active) == [
        "META"
    ]
    assert recover_explicit_ticker_symbols(
        "Meta Platforms (NASDAQ: META) raised buybacks.", ["FB", "AAPL"]
    ) == ["FB"]

    # Zero false positives on dollar amounts, malformed cashtags, or untagged company prose
    false_positive_cases = [
        "Apple launched a new M3 MacBook Pro while Microsoft expanded Azure capacity.",
        "Analysts raised the price target from $100 to $150B after strong guidance.",
        "Malformed tags like $$AAPL, US$MSFT, $aapl, or $ABCDEFG must not match.",
        "NYSE: A broad rally lifted industrial and energy shares on Friday.",
    ]
    for prose in false_positive_cases:
        assert recover_explicit_ticker_symbols(prose, active + ["A", "C", "T", "V"]) == []


def test_normalize_and_deduplicate_session_texts() -> None:
    tokens = normalize_news_dedup_tokens("Apple (NASDAQ: AAPL) Q4 EPS $1.46, Up 13%!")
    assert tokens == frozenset({"apple", "nasdaq", "aapl", "q4", "eps", "46", "up", "13"})

    assert deduplicate_session_texts([]) == ([], 0, 0)

    session_texts = [
        # Cluster 0: wire-flood reprints with high token overlap (Jaccard >= 0.85)
        "Apple reports fiscal fourth quarter revenue of 89.5 billion dollars beating Wall Street estimates",
        "Apple reports fiscal fourth-quarter revenue of 89.5 billion dollars, beating Wall Street estimates!",
        "BRIEF: Apple reports fiscal fourth quarter revenue of 89.5 billion dollars beating Wall Street estimates",
        # Cluster 1: distinct breaking news in the same (ticker, bound_session) bag
        "Federal Reserve holds benchmark interest rate steady at 5.25% to 5.50% after November FOMC meeting",
        # Cluster 2: another distinct company story in the same session
        "Apple announces $110 billion share repurchase authorization and raises quarterly dividend by 4%",
    ]

    kept_earliest, raw_cnt, dedup_cnt = deduplicate_session_texts(
        session_texts, jaccard_threshold=0.85, prefer="earliest"
    )
    assert raw_cnt == 5
    assert dedup_cnt == 3
    assert kept_earliest == [0, 3, 4]

    kept_longest, raw_cnt_l, dedup_cnt_l = deduplicate_session_texts(
        session_texts, jaccard_threshold=0.85, prefer="longest"
    )
    assert raw_cnt_l == 5
    assert dedup_cnt_l == 3
    assert kept_longest == [2, 3, 4]


def test_precache_and_load_news_missing_symbol_recovery_and_hygiene(tmp_path: Path) -> None:
    source = "nasdaq_exteral_data"
    csv_path = local_news_path(tmp_path, source)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows = pd.DataFrame(
        {
            "Date": [
                "2023-05-01 12:00:00 UTC",
                "2023-05-01 13:00:00 UTC",
                "2023-05-01 14:00:00 UTC",
                "2023-05-02 10:00:00 UTC",
                "2023-05-02 11:00:00 UTC",
                "2023-05-02 12:00:00 UTC",
                "2023-05-02 15:00:00 UTC",
            ],
            "Stock_symbol": [
                "AAPL",  # 0: clean English direct AAPL
                "AAPL",  # 1: Russian Lenta.ru contamination under AAPL
                "AAPL",  # 2: short boilerplate under AAPL
                None,  # 3: missing symbol, explicit (NASDAQ: AAPL) -> recoverable for AAPL
                "",  # 4: missing symbol, explicit $FB -> recoverable for META via alias
                None,  # 5: missing symbol, "$100 Apple launched..." prose -> NOT recoverable
                "FB",  # 6: direct FB symbol -> maps to META when use_ticker_aliases=True
            ],
            "Article_title": [
                "Apple Q2 earnings beat Wall Street expectations",
                "Российский рынок акций закрылся снижением индекса",
                "Click here",
                "Breaking: Apple Inc. (NASDAQ: AAPL) unveils new silicon lineup",
                "Social ad rebound lifts $FB operating margins in Q2",
                "Apple launched a $100 accessory for flagship laptops today",
                "Facebook parent posts strong daily active user growth globally",
            ],
            "Lsa_summary": [
                "Apple reported resilient iPhone demand across emerging markets in Q2.",
                "Торги на Московской бирже завершились падением котировок голубых фишек.",
                "Click here to read more.",
                "Shares of Apple (NASDAQ: AAPL) rose 3% following the keynote announcement.",
                "Analysts highlighted stronger reel monetization for $FB across North America.",
                "Apple launched a new power adapter priced at $100 in retail stores.",
                "Quarterly ad impressions rose 18% on strong advertiser demand.",
            ],
        }
    )
    rows.to_csv(csv_path, index=False)

    # 1. Default legacy behavior: no recovery, no hygiene filter, no alias mapping
    root_default = tmp_path / "run_default"
    default_csv = local_news_path(root_default, source)
    default_csv.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(default_csv, index=False)
    counts_default = precache_news_for_tickers(root_default, source, ["AAPL", "META"])
    assert counts_default == {"AAPL": 3, "META": 0}

    # 2. Hygiene + symbol recovery + alias mapping enabled
    root_clean = tmp_path / "run_clean"
    clean_csv = local_news_path(root_clean, source)
    clean_csv.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(clean_csv, index=False)
    counts_clean = precache_news_for_tickers(
        root_clean,
        source,
        ["AAPL", "META"],
        recover_missing_symbols=True,
        clean_english_only=True,
        min_chars=20,
        use_ticker_aliases=True,
    )
    # AAPL keeps row 0 + recovered row 3 (rows 1 & 2 dropped as Cyrillic/boilerplate; row 5 ignored)
    # META gets recovered row 4 ($FB) + aliased row 6 (Stock_symbol == "FB")
    assert counts_clean == {"AAPL": 2, "META": 2}

    df_aapl = _load_news_for_ticker(
        root_clean,
        "AAPL",
        source,
        recover_missing_symbols=True,
        clean_english_only=True,
        use_ticker_aliases=True,
    )
    df_meta = _load_news_for_ticker(
        root_clean,
        "META",
        source,
        recover_missing_symbols=True,
        clean_english_only=True,
        use_ticker_aliases=True,
    )
    assert len(df_aapl) == 2
    assert len(df_meta) == 2
    assert all("Московской" not in s for s in df_aapl["Lsa_summary"].tolist())
    assert any("(NASDAQ: AAPL)" in s for s in df_aapl["Lsa_summary"].tolist())


def test_fnspid_stage1_yaml_hydra_and_omegaconf_contract() -> None:
    raw_cfg = OmegaConf.load(CONFIG_DIR / "data" / "fnspid_stage1.yaml")
    assert len(raw_cfg.tickers.dev) == 15
    assert len(raw_cfg.tickers.paper) == 61
    assert list(raw_cfg.tickers.paper_clean) == []
    assert raw_cfg.clean_universe_size == 100
    assert raw_cfg.clean_min_valid_ratio == pytest.approx(0.98)

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["data=fnspid_stage1"])

    assert len(cfg.data.tickers.paper) == 61
    assert len(cfg.data.tickers.dev) == 15
    assert list(cfg.data.tickers.paper_clean) == []
    assert cfg.data.clean_universe_size == 100
    assert cfg.data.clean_min_valid_ratio == pytest.approx(0.98)
    assert str(cfg.data.clean_universe_manifest).endswith("/cache/paper_clean_universe.json")

    text_cfg = cfg.data.text
    assert text_cfg.max_articles_per_day == 8
    assert text_cfg.open_time == "09:30"
    assert text_cfg.close_time == "16:00"
    assert text_cfg.max_age_hours == pytest.approx(168.0)
    assert text_cfg.clean_english_only is True
    assert text_cfg.min_chars == 20
    assert text_cfg.dedup_jaccard_threshold == pytest.approx(0.85)
    assert text_cfg.recover_missing_symbols is False
    assert text_cfg.use_ticker_aliases is True
    assert text_cfg.stratified_recency_pack is True
    assert text_cfg.use_temporal_decay is True
