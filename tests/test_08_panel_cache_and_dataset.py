"""Contract suite 08: Stage 1 panel/text-bag caches (384D provider metadata) and SynchronizedPanelDataset."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.embedding_providers import HFTransformerEmbeddingProvider
from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import compute_stationary_har_features_panel
from src.data.stage1_cache import (
    build_stage1_panel_cache,
    build_stage1_text_bag_cache,
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)

pytestmark = pytest.mark.smoke


class _Dummy384Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(128, 384)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        del attention_mask
        return self.emb(input_ids % 128)


def _make_ohlcv(dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.014, size=n)))
    open_ = close * np.exp(rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_, close) * 1.008
    low = np.minimum(open_, close) * 0.992
    vol = rng.uniform(1e6, 3e6, size=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_panel_and_384d_text_bag_cache_roundtrip_and_synchronized_dataset(tmp_path: Path) -> None:
    torch.manual_seed(42)
    dates = pd.bdate_range("2022-01-03", periods=85)
    tickers = ["AAPL", "MSFT"]
    frames = {"AAPL": _make_ohlcv(dates, 1), "MSFT": _make_ohlcv(dates, 2)}
    spy_df = _make_ohlcv(dates, 3)
    vix_s = pd.Series(18.0 + np.sin(np.linspace(0.0, 4.0, len(dates))) * 3.0, index=dates, name="Close")

    panel_path = stage1_panel_cache_path(tmp_path, "dev", 1)
    built_panel = build_stage1_panel_cache(
        panel_path, frames, spy_df, vix_s, tickers,
        start_date=str(dates[0].date()), end_date=str(dates[-1].date()),
    )
    loaded_panel = load_stage1_panel_cache(panel_path)
    assert built_panel["endo_panel"].shape == (85, 2, 3)
    assert loaded_panel["exo_panel"].shape == (85, 2, 19)
    assert loaded_panel["tickers"].tolist() == tickers
    np.testing.assert_allclose(loaded_panel["close_panel"], built_panel["close_panel"])

    def _tok(batch: Sequence[str], **_kw: object) -> dict[str, torch.Tensor]:
        ids = [[(ord(c) % 100) + 1 for c in (t[:8] or "x").ljust(8)] for t in batch]
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.ones((len(batch), 8), dtype=torch.long)}

    hf_prov = HFTransformerEmbeddingProvider(
        model_name="offline/bge-384", raw_dim=384, pooling_mode="mean",
        normalize_l2=True, device="cpu", tokenizer=_tok, encoder=_Dummy384Encoder(),
    )
    news_by_ticker = {
        "AAPL": pd.DataFrame({
            "Date": ["2022-02-15T14:30:00Z", "2022-02-15T21:15:00Z", "2022-03-01T13:00:00Z"],
            "Lsa_summary": [
                "Apple reports strong quarterly services revenue growth",
                "After-hours supply chain update boosts margin outlook",
                "New silicon product line announced ahead of spring event",
            ],
        }),
        "MSFT": pd.DataFrame({
            "Date": ["2022-02-18T15:00:00Z"],
            "Lsa_summary": ["Cloud enterprise demand accelerates in fiscal third quarter"],
        }),
    }

    txt_path = stage1_text_bag_cache_path(tmp_path, "dev", 1, layer_mode="layer11")
    build_stage1_text_bag_cache(
        txt_path, news_by_ticker, dates, tickers, fold_id=1,
        provider=hf_prov, max_articles_per_day=4,
    )
    loaded_txt = load_stage1_text_bag_cache(txt_path)
    assert loaded_txt["embedding_provider"] == "hf_transformer"
    assert loaded_txt["raw_dim"] == 384
    assert loaded_txt["fold_id"] == 1
    assert loaded_txt["bag_embs"].shape == (85, 2, 4, 384)
    assert int(loaded_txt["msg_count"].sum()) == 4
    assert float(loaded_txt["bag_is_offhours"].sum()) >= 1.0  # 21:15Z (16:15 ET) bound to next session as off-hours

    endo_p = loaded_panel["endo_panel"]
    exo_p = loaded_panel["exo_panel"]
    close_p = loaded_panel["close_panel"]
    trad_p = loaded_panel["is_tradable_panel"]
    har_p = compute_stationary_har_features_panel(endo_p, trad_p)
    sample_idx = np.array([60, 61, 62, 63], dtype=np.int64)

    ds_dense = SynchronizedPanelDataset(
        calendar=loaded_panel["calendar"], tickers=tickers, endo_panel=endo_p, exo_panel=exo_p,
        close_panel=close_p, is_tradable_panel=trad_p, sample_indices=sample_idx,
        lookback=60, horizon=10, revin_vol_mode="ewma_full", zero_drift_denorm=True,
        har_features_panel=har_p, har_mode="stationary_log_ratio",
        bag_embs_panel=loaded_txt["bag_embs"], bag_mask_panel=loaded_txt["bag_mask"],
        msg_count_panel=loaded_txt["msg_count"], text_bag_mode="dense",
    )
    loader_dense = DataLoader(ds_dense, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader_dense))
    assert batch["x_endo"].shape == (2, 2, 60, 3)  # [B=2, N=2, L=60, d_endo=3]
    assert batch["x_exo"].shape == (2, 2, 60, 19)  # [B=2, N=2, L=60, d_exo=19]
    assert batch["y"].shape == (2, 2, 10)  # [B=2, N=2, H=10]
    assert batch["bag_embs"].shape == (2, 2, 60, 4, 384)
    assert batch["is_tradable"].shape == (2, 2) and bool(batch["is_tradable"].all())
    assert torch.isfinite(batch["x_endo"]).all() and torch.isfinite(batch["y"]).all()

    store = IndexedTextBagStore.from_dense_arrays(
        loaded_txt["bag_embs"], loaded_txt["bag_mask"], loaded_txt["msg_count"],
        bag_age_hours=loaded_txt["bag_age_hours"], bag_is_offhours=loaded_txt["bag_is_offhours"],
    )
    ds_idx = SynchronizedPanelDataset(
        calendar=loaded_panel["calendar"], tickers=tickers, endo_panel=endo_p, exo_panel=exo_p,
        close_panel=close_p, is_tradable_panel=trad_p, sample_indices=sample_idx,
        lookback=60, horizon=10, revin_vol_mode="ewma_full", zero_drift_denorm=True,
        har_features_panel=har_p, har_mode="stationary_log_ratio",
        text_bag_mode="indexed", text_bag_store=store,
    )
    batch_idx = next(iter(DataLoader(ds_idx, batch_size=2, shuffle=False, num_workers=0)))
    assert "bag_embs" not in batch_idx and batch_idx["date_idx"].tolist() == [60, 61]
    torch.testing.assert_close(batch_idx["x_endo"], batch["x_endo"])
