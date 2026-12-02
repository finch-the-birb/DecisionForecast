"""Offline synthetic smoke tests for Stage 1 panel cache, FinBERT bags, and dataset wiring."""

from __future__ import annotations

import ast
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

import scripts.prepare_stage1_cache as prep_cli
import src.data.stage1_cache as cache_mod
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import RobustExoScaler
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    extract_finbert_hidden_states,
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    load_ticker_ohlcv,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.features.orthogonal_basis import EXO_MACRO_COLUMNS, EXO_TECH_COLUMNS
from src.models.quantile_losses import STAGE1_QUANTILES, Stage1QuantileHuberLoss
from src.models.text_mil import GatedAttentionMILTextEncoder
from src.models.timexer_qr import TimeXerQR

pytestmark = pytest.mark.smoke


def _make_ohlcv_df(
    dates: pd.DatetimeIndex,
    *,
    seed: int,
    base_price: float = 100.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(loc=0.0003, scale=0.015, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    spread = np.abs(rng.normal(0.007, 0.003, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    volume = rng.integers(100_000, 1_500_000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _make_vix_series(dates: pd.DatetimeIndex, *, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    levels = 19.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(dates))))
    return pd.Series(np.clip(levels, 9.0, 80.0), index=dates, name="VIX")


def test_stage1_cache_paths_and_ast_no_treeshap_rfft(tmp_path: Path) -> None:
    p_panel = stage1_panel_cache_path(tmp_path, "paper", 2)
    assert p_panel == tmp_path / "cache" / "stage1_panel_paper_fold2.npz"

    p_l11 = stage1_text_bag_cache_path(tmp_path, "paper", 1, layer_mode="layer11")
    p_mix = stage1_text_bag_cache_path(tmp_path, "paper", 3, layer_mode="scalar_mix")
    assert p_l11 == tmp_path / "cache" / "stage1_text_bags_paper_layer11_fold1.npz"
    assert p_mix == tmp_path / "cache" / "stage1_text_bags_paper_scalar_mix_fold3.npz"

    for bad_fold in (0, -1, True):
        with pytest.raises(ValueError):
            stage1_panel_cache_path(tmp_path, "dev", bad_fold)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            stage1_text_bag_cache_path(tmp_path, "dev", bad_fold)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        stage1_text_bag_cache_path(tmp_path, "dev", 1, layer_mode="bad_mode")

    tree = ast.parse(inspect.getsource(cache_mod))
    imported = {
        alias.name.lower()
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").lower()
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    attrs = {
        node.attr.lower() for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert not any("shap" in name for name in imported)
    assert "rfft" not in attrs and "fft" not in attrs


def test_load_ticker_ohlcv_normalizes_sorts_and_deduplicates(tmp_path: Path) -> None:
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir(parents=True)
    # Mixed-case filename, unsorted + duplicate dates, mixed column casing
    raw = pd.DataFrame(
        {
            "date": ["2021-01-06", "2021-01-04", "2021-01-05 16:00:00", "2021-01-05"],
            "OPEN": [103.0, 100.0, 101.0, 102.0],
            "high": [105.0, 102.0, 103.0, 104.0],
            "Low": [102.0, 99.0, 100.0, 101.0],
            "close": [104.0, 101.0, 101.5, 103.0],
            "Volume": [300.0, 100.0, 200.0, 250.0],
        }
    )
    raw.to_csv(prices_dir / "aapl.csv", index=False)

    df = load_ticker_ohlcv(prices_dir, "AAPL")
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert df.index.tolist() == list(pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"]))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert float(df.loc[pd.Timestamp("2021-01-05"), "Close"]) == pytest.approx(103.0)


def test_build_stage1_panel_arrays_alignment_causality_and_roundtrip(tmp_path: Path) -> None:
    full_dates = pd.bdate_range("2020-12-01", "2021-06-30")
    spy_df = _make_ohlcv_df(full_dates, seed=10, base_price=380.0)
    vix_s = _make_vix_series(full_dates, seed=11)

    tickers = ["AAPL", "MSFT", "LATE"]
    aapl = _make_ohlcv_df(full_dates, seed=20, base_price=120.0)
    msft = _make_ohlcv_df(full_dates, seed=21, base_price=220.0)
    # LATE starts later and also misses a middle trading day
    late_dates = full_dates[25:].delete(15)
    late = _make_ohlcv_df(late_dates, seed=22, base_price=50.0)

    panel = build_stage1_panel_arrays(
        {"AAPL": aapl, "MSFT": msft, "LATE": late},
        spy_df,
        vix_s,
        tickers,
        start_date="2021-01-04",
        end_date="2021-05-28",
    )

    cal = pd.DatetimeIndex(panel["calendar"])
    n_t, n_k = len(cal), len(tickers)
    assert panel["tickers"].tolist() == tickers
    assert panel["endo_panel"].shape == (n_t, n_k, 3) and panel["endo_panel"].dtype == np.float32
    assert panel["exo_panel"].shape == (n_t, n_k, 19) and panel["exo_panel"].dtype == np.float32
    assert panel["close_panel"].shape == (n_t, n_k) and panel["close_panel"].dtype == np.float64
    assert (
        panel["is_tradable_panel"].shape == (n_t, n_k)
        and panel["is_tradable_panel"].dtype == bool
    )
    assert np.isfinite(panel["endo_panel"]).all()
    assert np.isfinite(panel["exo_panel"]).all()
    assert np.isfinite(panel["close_panel"]).all()

    # Missing ticker-days must be marked non-tradable and zero-filled
    non_tradable_late = ~panel["is_tradable_panel"][:, 2]
    assert non_tradable_late.any()
    assert np.all(panel["endo_panel"][non_tradable_late, 2, :] == 0.0)
    assert np.all(panel["exo_panel"][non_tradable_late, 2, :] == 0.0)
    assert np.all(panel["close_panel"][non_tradable_late, 2] == 0.0)

    # Strict causality: perturbing any ticker, SPY, or VIX after t_cut cannot alter <= t_cut
    t_cut = 50
    cut_date = cal[t_cut]
    aapl_fut = aapl.copy()
    aapl_fut.loc[aapl_fut.index > cut_date] *= 2.5
    spy_fut = spy_df.copy()
    spy_fut.loc[spy_fut.index > cut_date] *= 1.8
    vix_fut = vix_s.copy()
    vix_fut.loc[vix_fut.index > cut_date] *= 2.2

    panel_fut = build_stage1_panel_arrays(
        {"AAPL": aapl_fut, "MSFT": msft, "LATE": late},
        spy_fut,
        vix_fut,
        tickers,
        start_date="2021-01-04",
        end_date="2021-05-28",
    )
    np.testing.assert_array_equal(
        panel["endo_panel"][: t_cut + 1], panel_fut["endo_panel"][: t_cut + 1]
    )
    np.testing.assert_array_equal(
        panel["exo_panel"][: t_cut + 1], panel_fut["exo_panel"][: t_cut + 1]
    )
    np.testing.assert_array_equal(
        panel["close_panel"][: t_cut + 1], panel_fut["close_panel"][: t_cut + 1]
    )
    np.testing.assert_array_equal(
        panel["is_tradable_panel"][: t_cut + 1], panel_fut["is_tradable_panel"][: t_cut + 1]
    )

    # Save & load round-trip without pickle
    out_path = stage1_panel_cache_path(tmp_path, "dev", 1)
    save_stage1_panel_cache(out_path, panel)
    assert out_path.is_file()
    loaded = load_stage1_panel_cache(out_path)
    np.testing.assert_array_equal(loaded["calendar"], panel["calendar"])
    np.testing.assert_array_equal(loaded["tickers"], panel["tickers"])
    np.testing.assert_array_equal(loaded["endo_panel"], panel["endo_panel"])
    np.testing.assert_array_equal(loaded["exo_panel"], panel["exo_panel"])
    np.testing.assert_array_equal(loaded["close_panel"], panel["close_panel"])
    np.testing.assert_array_equal(loaded["is_tradable_panel"], panel["is_tradable_panel"])


def test_extract_finbert_hidden_states_offline_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty input must not require transformers or network access
    empty_l11 = extract_finbert_hidden_states([], layer_mode="layer11")
    empty_mix = extract_finbert_hidden_states([], layer_mode="scalar_mix")
    assert empty_l11.shape == (0, 768) and empty_l11.dtype == np.float32
    assert empty_mix.shape == (0, 4, 768) and empty_mix.dtype == np.float32

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_name: str) -> _FakeTokenizer:
            return cls()

        def __call__(
            self,
            texts: list[str],
            *,
            padding: bool,
            truncation: bool,
            max_length: int,
            return_tensors: str,
        ) -> dict[str, torch.Tensor]:
            bs = len(texts)
            seq = 4
            input_ids = torch.ones((bs, seq), dtype=torch.int64)
            # First article has 2 real tokens, second has 3 real tokens, etc.
            attn_mask = torch.zeros((bs, seq), dtype=torch.int64)
            for i, text in enumerate(texts):
                n_tok = min(seq, max(1, len(text.split())))
                attn_mask[i, :n_tok] = 1
            return {"input_ids": input_ids, "attention_mask": attn_mask}

    class _FakeOutput:
        def __init__(self, hidden_states: tuple[torch.Tensor, ...]) -> None:
            self.hidden_states = hidden_states

    class _FakeModel(torch.nn.Module):
        @classmethod
        def from_pretrained(
            cls, model_name: str, *, output_hidden_states: bool = True
        ) -> _FakeModel:
            return cls()

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            output_hidden_states: bool = True,
        ) -> _FakeOutput:
            bs, seq = input_ids.shape
            # 13 hidden states: emb + 12 encoder layers; layer idx carries exact constant value
            states = []
            for layer_idx in range(13):
                val = torch.full((bs, seq, 768), float(layer_idx), dtype=torch.float32)
                # Put distinct values in padded positions to verify attention-mask pooling ignores them
                val[attention_mask == 0] = 999.0
                states.append(val)
            return _FakeOutput(tuple(states))

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=_FakeTokenizer,
        AutoModel=_FakeModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    texts = ["alpha beta", "one two three", "single"]
    out_l11 = extract_finbert_hidden_states(
        texts, layer_mode="layer11", batch_size=2, max_length=16, device="cpu"
    )
    assert out_l11.shape == (3, 768) and out_l11.dtype == np.float32
    np.testing.assert_allclose(out_l11, 11.0, atol=1e-6)

    out_mix = extract_finbert_hidden_states(
        texts, layer_mode="scalar_mix", batch_size=2, max_length=16, device="cpu"
    )
    assert out_mix.shape == (3, 4, 768) and out_mix.dtype == np.float32
    for idx, layer_val in enumerate((9.0, 10.0, 11.0, 12.0)):
        np.testing.assert_allclose(out_mix[:, idx, :], layer_val, atol=1e-6)


@pytest.mark.parametrize("layer_mode", ["layer11", "scalar_mix"])
def test_build_save_load_fold_text_bag_cache(tmp_path: Path, layer_mode: str) -> None:
    calendar = pd.DatetimeIndex(["2021-01-15", "2021-01-19", "2021-01-20"])
    tickers = ["AAPL", "MSFT"]

    def fake_encoder(texts: list[str] | tuple[str, ...]) -> np.ndarray:
        n = len(texts)
        if layer_mode == "layer11":
            arr = np.zeros((n, 768), dtype=np.float32)
            for i in range(n):
                arr[i] = float(i + 1)
            return arr
        arr = np.zeros((n, 4, 768), dtype=np.float32)
        for i in range(n):
            arr[i] = float(i + 1)
        return arr

    # Test 16:00 ET Next-Session Binding, Lsa_summary -> Article_title fallback, truncation M_max=2
    news_aapl = pd.DataFrame(
        {
            "Date": [
                "2021-01-15T15:30:00-05:00",  # session 0 (Fri)
                "2021-01-15T16:30:00-05:00",  # after 16:00 ET Fri -> session 1 (Tue after MLK)
                "2021-01-18T10:00:00-05:00",  # MLK holiday -> session 1
                "2021-01-19T12:00:00-05:00",  # session 1 (3rd article for session 1)
                "2021-01-20T12:00:00-05:00",  # empty text -> skipped
                "2021-01-25T12:00:00-05:00",  # outside calendar -> skipped
            ],
            "Lsa_summary": [
                "Fri summary",
                "",  # fallback to Article_title
                "MLK summary",
                "Tue noon summary",
                "",
                "Out of range",
            ],
            "Article_title": [
                "Fri title",
                "Post close title",
                "MLK title",
                "Tue title",
                "",
                "Out title",
            ],
        }
    )
    news_msft = pd.DataFrame(columns=["Date", "Lsa_summary", "Article_title"])

    text_cache = build_fold_text_bag_cache(
        {"AAPL": news_aapl, "MSFT": news_msft},
        calendar,
        tickers,
        fold_id=2,
        encoder_fn=fake_encoder,  # type: ignore[arg-type]
        max_articles_per_day=2,
    )

    expected_shape = (3, 2, 2, 768) if layer_mode == "layer11" else (3, 2, 2, 4, 768)
    assert text_cache["bag_embs"].shape == expected_shape
    assert text_cache["bag_embs"].dtype == np.float32
    assert text_cache["bag_mask"].shape == (3, 2, 2) and text_cache["bag_mask"].dtype == bool
    assert text_cache["msg_count"].shape == (3, 2) and text_cache["msg_count"].dtype == np.int64
    assert text_cache["msg_count"][:, 0].tolist() == [1, 3, 0]
    assert text_cache["msg_count"][:, 1].tolist() == [0, 0, 0]
    assert text_cache["bag_mask"][0, 0].tolist() == [True, False]
    assert text_cache["bag_mask"][1, 0].tolist() == [True, True]
    assert text_cache["bag_mask"][2, 0].tolist() == [False, False]

    out_path = stage1_text_bag_cache_path(tmp_path, "dev", 2, layer_mode=layer_mode)
    save_stage1_text_bag_cache(out_path, text_cache)
    loaded = load_stage1_text_bag_cache(out_path)
    assert loaded["fold_id"] == 2
    assert loaded["layer_mode"] == layer_mode
    np.testing.assert_array_equal(loaded["bag_embs"], text_cache["bag_embs"])
    np.testing.assert_array_equal(loaded["bag_mask"], text_cache["bag_mask"])
    np.testing.assert_array_equal(loaded["msg_count"], text_cache["msg_count"])


def test_synchronized_panel_dataset_with_text_bags_one_batch_backward_smoke() -> None:
    torch.manual_seed(0)
    dates = pd.bdate_range("2021-01-04", periods=130)
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    spy_df = _make_ohlcv_df(dates, seed=30, base_price=400.0)
    vix_s = _make_vix_series(dates, seed=31)
    frames = {t: _make_ohlcv_df(dates, seed=40 + i, base_price=100.0 + 10 * i) for i, t in enumerate(tickers)}
    panel = build_stage1_panel_arrays(
        frames,
        spy_df,
        vix_s,
        tickers,
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
    )

    exo_names = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    train_mask = np.zeros(len(dates), dtype=bool)
    train_mask[:110] = True
    exo_scaled = RobustExoScaler().fit(panel["exo_panel"], exo_names, train_mask).transform(
        panel["exo_panel"]
    )

    # Backward compatibility check without text bags
    sample_indices = np.array([96, 97, 98, 99], dtype=np.int64)
    ds_num_only = SynchronizedPanelDataset(
        calendar=panel["calendar"],
        tickers=tickers,
        endo_panel=panel["endo_panel"],
        exo_panel=exo_scaled,
        close_panel=panel["close_panel"],
        is_tradable_panel=panel["is_tradable_panel"],
        sample_indices=sample_indices,
        lookback=96,
        horizon=10,
    )
    item_num = ds_num_only[0]
    assert "bag_embs" not in item_num and "bag_mask" not in item_num and "msg_count" not in item_num

    # With FinBERT text bags
    rng = np.random.default_rng(7)
    m_max = 3
    bag_embs_panel = rng.normal(0.0, 0.2, size=(len(dates), len(tickers), m_max, 768)).astype(
        np.float32
    )
    bag_mask_panel = np.zeros((len(dates), len(tickers), m_max), dtype=bool)
    msg_count_panel = np.zeros((len(dates), len(tickers)), dtype=np.int64)
    bag_mask_panel[::2, :, :2] = True
    msg_count_panel[::2, :] = 2

    ds_with_text = SynchronizedPanelDataset(
        calendar=panel["calendar"],
        tickers=tickers,
        endo_panel=panel["endo_panel"],
        exo_panel=exo_scaled,
        close_panel=panel["close_panel"],
        is_tradable_panel=panel["is_tradable_panel"],
        sample_indices=sample_indices,
        lookback=96,
        horizon=10,
        bag_embs_panel=bag_embs_panel,
        bag_mask_panel=bag_mask_panel,
        msg_count_panel=msg_count_panel,
    )
    loader = DataLoader(ds_with_text, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert batch["bag_embs"].shape == (2, 4, 96, m_max, 768)
    assert batch["bag_embs"].dtype == torch.float32
    assert batch["bag_mask"].shape == (2, 4, 96, m_max)
    assert batch["bag_mask"].dtype == torch.bool
    assert batch["msg_count"].shape == (2, 4, 96)
    assert batch["msg_count"].dtype == torch.int64

    # 1-batch forward + backward through GatedAttentionMILTextEncoder + TimeXerQR(M3)
    text_enc = GatedAttentionMILTextEncoder(
        raw_dim=768, d_bot=64, d_mil=32, d_out=16, dropout=0.4, layer_mode="layer11"
    )
    model = TimeXerQR(
        seq_len=96,
        horizon=10,
        d_endo=3,
        d_exo=19,
        d_text=17,
        mode="M3",
        patch_len=16,
        patch_stride=8,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        dropout=0.1,
        quantiles=STAGE1_QUANTILES,
    )
    criterion = Stage1QuantileHuberLoss(quantiles=STAGE1_QUANTILES)

    b_dates, n_assets, seq_len, max_items, raw_dim = batch["bag_embs"].shape
    x_text = text_enc(
        batch["bag_embs"].reshape(b_dates * n_assets, seq_len, max_items, raw_dim),
        batch["bag_mask"].reshape(b_dates * n_assets, seq_len, max_items),
        batch["msg_count"].reshape(b_dates * n_assets, seq_len),
    ).reshape(b_dates, n_assets, seq_len, 17)

    preds = model.forward_panel(
        batch["x_endo"],
        x_exo=batch["x_exo"],
        x_text=x_text,
        revin_mu=batch["revin_mu"],
        revin_sigma=batch["revin_sigma"],
    )
    assert preds.shape == (2, 4, 10, len(STAGE1_QUANTILES))

    loss, _ = criterion(preds, batch["y"], valid_mask=batch["is_tradable"])
    assert torch.isfinite(loss)
    text_enc.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    loss.backward()

    grads = [
        p.grad.detach().norm().item()
        for m in (text_enc, model)
        for p in m.parameters()
        if p.grad is not None
    ]
    assert len(grads) > 0 and all(np.isfinite(g) for g in grads) and sum(grads) > 0.0


def test_prepare_stage1_cache_cli_end_to_end_smoke(tmp_path: Path) -> None:
    prices_dir = tmp_path / "Stock_price" / "full_history"
    prices_dir.mkdir(parents=True)
    dates = pd.bdate_range("2021-01-04", periods=40)

    def _write_csv(path: Path, df: pd.DataFrame) -> None:
        out = df.copy()
        out.insert(0, "Date", out.index.strftime("%Y-%m-%d"))
        out.to_csv(path, index=False)

    _write_csv(prices_dir / "SPY.csv", _make_ohlcv_df(dates, seed=1, base_price=400.0))
    vix_s = _make_vix_series(dates, seed=2)
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": vix_s.to_numpy()}).to_csv(
        prices_dir / "VIX.csv", index=False
    )

    tickers = ["AAPL", "MSFT"]
    for i, t in enumerate(tickers):
        _write_csv(prices_dir / f"{t}.csv", _make_ohlcv_df(dates, seed=10 + i, base_price=100.0))

    news_dir = tmp_path / "Stock_news"
    news_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "Date": ["2021-01-05 14:00:00", "2021-01-06 17:00:00"],
            "Stock_symbol": ["AAPL", "MSFT"],
            "Lsa_summary": ["Apple news", "Microsoft post-close news"],
            "Article_title": ["T1", "T2"],
        }
    ).to_csv(news_dir / "nasdaq_exteral_data.csv", index=False)

    def fake_enc(texts: list[str] | tuple[str, ...]) -> np.ndarray:
        return np.ones((len(texts), 768), dtype=np.float32)

    written = prep_cli.prepare_stage1_caches(
        root=tmp_path,
        tickers=tickers,
        ticker_set="dev",
        folds=[1, 2],
        start_date="2021-01-04",
        end_date="2021-02-26",
        encoder_fn=fake_enc,  # type: ignore[arg-type]
    )
    assert len(written) == 4
    for p in written:
        assert p.is_file()

    panel_f1 = load_stage1_panel_cache(stage1_panel_cache_path(tmp_path, "dev", 1))
    text_f2 = load_stage1_text_bag_cache(
        stage1_text_bag_cache_path(tmp_path, "dev", 2, layer_mode="layer11")
    )
    assert panel_f1["endo_panel"].shape == (len(dates), 2, 3)
    assert text_f2["bag_embs"].shape == (len(dates), 2, 8, 768)
    assert text_f2["msg_count"].sum() == 2
