"""Deterministic unit tests for Wave 5.1 S1-C3b/S1-C3c & Wave 5.5 D-1 shift hook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from omegaconf import OmegaConf

from scripts import export_dataset_stats, prepare_stage1_cache, run_stage1_ood_inference
from src.data.embedding_providers import (
    FINBERT_PINNED_REVISION,
    FinBERTEmbeddingProvider,
)
from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.news_binding import (
    bind_news_to_sessions_with_timing,
    pack_daily_news_bags,
)
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import RobustExoScaler
from src.data.stage1_cache import (
    NON_EQUITY_ETF_ETN_TICKERS,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    select_clean_liquid_universe,
)
from src.features.orthogonal_basis import EXO_COLUMNS
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
)
from src.stage1 import (
    TimeMMDFusion,
    apply_excess_loss_ogm_ge,
    build_clean_golden_forecaster,
    build_synthetic_golden_batch,
)
from src.training.builder import build_stage1_forecaster
from src.training.engine import fit_reference_exo_scaler

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _make_panel(dates: pd.DatetimeIndex, tickers: list[str], seed: int = 42, scale: float = 1.0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_d, n_k = len(dates), len(tickers)
    endo = rng.normal(0.0, 0.015 * scale, size=(n_d, n_k, 3)).astype(np.float32)
    exo = rng.normal(0.0, 1.0 * scale, size=(n_d, n_k, len(EXO_COLUMNS))).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(endo[:, :, 0].astype(np.float64), axis=0))
    trad = np.ones((n_d, n_k), dtype=bool)
    return {
        "calendar": dates.to_numpy(dtype="datetime64[ns]"),
        "tickers": np.asarray(tickers, dtype=str),
        "endo_panel": endo,
        "exo_panel": exo,
        "close_panel": close,
        "is_tradable_panel": trad,
    }


def _make_ohlcv_csv(path: Path, dates: pd.DatetimeIndex, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=len(dates))))
    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": rng.uniform(1e6, 2e6, size=len(dates)),
    })
    df.to_csv(path, index=False)


def test_non_equity_bond_etfs_excluded() -> None:
    for sym in ("BSV", "BIV", "BLV"):
        assert sym in NON_EQUITY_ETF_ETN_TICKERS


def test_panel_dataset_2d_target_valid_mask_causal_no_delisting_lookahead() -> None:
    dates = pd.bdate_range("2022-01-03", periods=90)
    panel = _make_panel(dates, ["SURV", "HALT"], seed=7)
    end_idx = 65
    t_origin = end_idx - 1
    # Halt ticker strictly after h=3 (so future bars h=4..9 are NaN), while tradable at t_origin.
    panel["close_panel"][end_idx + 4 :, 1] = np.nan
    panel["is_tradable_panel"][end_idx + 4 :, 1] = False

    ds = SynchronizedPanelDataset(
        calendar=panel["calendar"],
        tickers=["SURV", "HALT"],
        endo_panel=panel["endo_panel"],
        exo_panel=panel["exo_panel"],
        close_panel=panel["close_panel"],
        is_tradable_panel=panel["is_tradable_panel"],
        sample_indices=[end_idx],
        lookback=60,
        horizon=10,
        revin_vol_mode="ewma_full",
        zero_drift_denorm=True,
    )
    item = ds[0]
    assert item["is_tradable"].tolist() == [True, True]
    assert item["target_valid_mask"].shape == (2, 10)
    assert item["target_valid_mask"][0].all().item() is True
    assert item["target_valid_mask"][1, :4].all().item() is True
    assert (~item["target_valid_mask"][1, 4:]).all().item() is True
    assert torch.isfinite(item["y"][1]).all().item() is True
    assert torch.equal(item["y"][1, 4:], torch.zeros(6))
    # Dead allocations dropped when anchor_panel is None.
    assert "har_features" not in item
    assert "anchor_mu" not in item and "anchor_sigma" not in item
    # If t_origin close itself is invalid, is_tradable MUST be False causally.
    panel_bad_p0 = dict(panel)
    panel_bad_p0["close_panel"] = panel["close_panel"].copy()
    panel_bad_p0["close_panel"][t_origin, 1] = np.nan
    ds_bad = SynchronizedPanelDataset(
        calendar=panel_bad_p0["calendar"],
        tickers=["SURV", "HALT"],
        endo_panel=panel_bad_p0["endo_panel"],
        exo_panel=panel_bad_p0["exo_panel"],
        close_panel=panel_bad_p0["close_panel"],
        is_tradable_panel=panel_bad_p0["is_tradable_panel"],
        sample_indices=[end_idx],
        lookback=60,
        horizon=10,
        revin_vol_mode="ewma_full",
        zero_drift_denorm=True,
    )
    item_bad = ds_bad[0]
    assert item_bad["is_tradable"].tolist() == [True, False]
    assert (~item_bad["target_valid_mask"][1]).all().item() is True


def test_shift_news_days_dense_and_indexed_d_minus_1() -> None:
    dates = pd.bdate_range("2022-01-03", periods=80)
    panel = _make_panel(dates, ["AAPL"], seed=13)
    n_d = len(dates)
    bag_embs = np.zeros((n_d, 1, 2, 4), dtype=np.float32)
    bag_mask = np.zeros((n_d, 1, 2), dtype=bool)
    msg_cnt = np.zeros((n_d, 1), dtype=np.int64)
    for t in range(n_d):
        bag_embs[t, 0, 0] = float(t + 1)
        bag_mask[t, 0, 0] = True
        msg_cnt[t, 0] = 1

    ds0 = SynchronizedPanelDataset(
        calendar=panel["calendar"], tickers=["AAPL"], endo_panel=panel["endo_panel"],
        exo_panel=panel["exo_panel"], close_panel=panel["close_panel"], is_tradable_panel=panel["is_tradable_panel"],
        sample_indices=[65], lookback=60, horizon=10,
        bag_embs_panel=bag_embs, bag_mask_panel=bag_mask, msg_count_panel=msg_cnt, text_bag_mode="dense",
        shift_news_days=0,
    )
    ds1 = SynchronizedPanelDataset(
        calendar=panel["calendar"], tickers=["AAPL"], endo_panel=panel["endo_panel"],
        exo_panel=panel["exo_panel"], close_panel=panel["close_panel"], is_tradable_panel=panel["is_tradable_panel"],
        sample_indices=[65], lookback=60, horizon=10,
        bag_embs_panel=bag_embs, bag_mask_panel=bag_mask, msg_count_panel=msg_cnt, text_bag_mode="dense",
        shift_news_days=1,
    )
    it0, it1 = ds0[0], ds1[0]
    # Last session of window [5..64] under shift=1 must equal session 63 (D-1) under shift=0.
    torch.testing.assert_close(it1["bag_embs"][0, -1], it0["bag_embs"][0, -2])
    torch.testing.assert_close(it1["bag_embs"][0, 1:], it0["bag_embs"][0, :-1])

    store = IndexedTextBagStore.from_dense_arrays(bag_embs, bag_mask, msg_cnt, storage_dtype="float32")
    ds_idx = SynchronizedPanelDataset(
        calendar=panel["calendar"], tickers=["AAPL"], endo_panel=panel["endo_panel"],
        exo_panel=panel["exo_panel"], close_panel=panel["close_panel"], is_tradable_panel=panel["is_tradable_panel"],
        sample_indices=[65], lookback=60, horizon=10,
        text_bag_mode="indexed", text_bag_store=store, shift_news_days=1,
    )
    assert ds_idx.text_bag_store is not None
    assert int(ds_idx.text_bag_store.cell_to_slot[0, 0].item()) == -1
    assert int(ds_idx.text_bag_store.cell_to_slot[64, 0].item()) == int(store.cell_to_slot[63, 0].item())


def test_news_binding_tz_naive_guard_and_stratified_recency_default() -> None:
    sessions = pd.DatetimeIndex(["2025-01-06", "2025-01-07", "2025-01-08"])
    with pytest.raises(ValueError, match="Timezone-naive"):
        bind_news_to_sessions_with_timing(["2025-01-06 15:00:00"], sessions)
    with pytest.raises(ValueError, match="Timezone-naive"):
        bind_news_to_sessions_with_timing(pd.date_range("2025-01-06", periods=2), sessions)

    b, _, _ = bind_news_to_sessions_with_timing(["2025-01-06 15:00:00"], sessions, assume_utc_for_naive=True)
    assert b.tolist() == [0]

    # Default stratified_recency=True requires age/offhours metadata when articles are present.
    embs = np.ones((2, 4), dtype=np.float32)
    sess_idx = np.array([0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="stratified_recency=True"):
        pack_daily_news_bags(embs, sess_idx, n_sessions=2, max_articles_per_day=2)

    out_e, out_m, out_c = pack_daily_news_bags(
        embs, sess_idx, n_sessions=2, max_articles_per_day=2,
        article_age_hours=np.array([1.0, 26.0], dtype=np.float32),
        article_is_offhours=np.array([0.0, 1.0], dtype=np.float32),
    )
    assert out_e.shape == (2, 2, 4) and int(out_c[0]) == 2 and bool(out_m[0].all())


def test_finbert_pinned_revision_and_offline_fallback() -> None:
    prov = FinBERTEmbeddingProvider(encode_fn=lambda batch: np.ones((len(batch), 768), dtype=np.float32), device="cpu")
    assert prov.revision == FINBERT_PINNED_REVISION == "4556d13015211d73dccd3fdd39d39f32513d4572"
    vecs = prov.encode_texts(["Earnings beat"])
    assert vecs.shape == (1, 768) and float(vecs.sum()) == pytest.approx(768.0)

    custom = FinBERTEmbeddingProvider(revision="deadbeef", encode_fn=lambda batch: np.zeros((len(batch), 768), dtype=np.float32), device="cpu")
    assert custom.revision == "deadbeef"


def test_robust_exo_scaler_serialization_and_zero_target_peeking_ood(tmp_path: Path) -> None:
    dates = pd.bdate_range("2015-01-02", "2023-12-29")
    ref_panel = _make_panel(dates, ["REF1", "REF2"], seed=10, scale=1.0)
    ood_panel = _make_panel(dates, ["OOD_BANKRUPT", "OOD_MA"], seed=99, scale=5.0)
    # Inject massive future shock in OOD panel to verify frozen scaler ignores it completely.
    ood_panel["exo_panel"][:] *= 25.0

    tr_mask = np.zeros(len(dates), dtype=bool)
    tr_mask[:500] = True
    sc = RobustExoScaler(clip_value=10.0).fit(ref_panel["exo_panel"], EXO_COLUMNS, tr_mask, is_tradable=ref_panel["is_tradable_panel"])
    restored = RobustExoScaler.from_dict(json.loads(json.dumps(sc.to_dict())))
    assert restored.median_ is not None and sc.median_ is not None
    assert restored.iqr_ is not None and sc.iqr_ is not None
    np.testing.assert_allclose(restored.transform(ood_panel["exo_panel"]), sc.transform(ood_panel["exo_panel"]), atol=0.0)

    # Full zero-shot OOD inference CLI roundtrip with --export-val1 --export-embargo --shift-news-days 1.
    ref_p = tmp_path / "ref_panel.npz"
    ood_p = tmp_path / "ood_panel.npz"
    txt_p = tmp_path / "ood_text.npz"
    save_stage1_panel_cache(ref_p, ref_panel)
    save_stage1_panel_cache(ood_p, ood_panel)
    rng = np.random.default_rng(5)
    bag_embs = rng.normal(size=(len(dates), 2, 2, 16)).astype(np.float32)
    bag_mask = rng.random(size=(len(dates), 2, 2)) > 0.85
    save_stage1_text_bag_cache(
        txt_p,
        {
            "calendar": dates.to_numpy(dtype="datetime64[ns]"),
            "tickers": np.asarray(["OOD_BANKRUPT", "OOD_MA"], dtype=str),
            "fold_id": 1,
            "layer_mode": "layer11",
            "embedding_provider": "dummy",
            "raw_dim": 16,
            "bag_embs": bag_embs * bag_mask[..., None],
            "bag_mask": bag_mask,
            "msg_count": bag_mask.sum(axis=-1).astype(np.int64),
        },
    )

    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = hydra.compose(
            config_name="config",
            overrides=["backbone=dlinear", "fusion=msgca", "aggregator=naive_mean", "data.fold=1"],
        )
    cfg_p = tmp_path / "config_resolved.yaml"
    OmegaConf.save(cfg, cfg_p)
    model = build_stage1_forecaster(cfg, cache_meta={"raw_dim": 16, "embedding_provider": "dummy"})
    ckpt_p = tmp_path / "checkpoints" / "best.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"forecaster": model.state_dict()}, ckpt_p)

    out_dir_s0 = tmp_path / "ood_out_s0"
    out_dir_s1 = tmp_path / "ood_out_s1"
    scaler_json = tmp_path / "frozen_scaler.json"
    written0 = run_stage1_ood_inference.run_stage1_ood_inference(
        checkpoint=ckpt_p,
        config_path=cfg_p,
        ref_panel_cache=ref_p,
        save_scaler_json=scaler_json,
        target_panel_cache=ood_p,
        target_text_cache=txt_p,
        fold_id=1,
        output_dir=out_dir_s0,
        export_val1=True,
        export_embargo=True,
        shift_news_days=0,
        batch_size=32,
        device="cpu",
    )
    run_stage1_ood_inference.run_stage1_ood_inference(
        checkpoint=ckpt_p,
        config_path=cfg_p,
        scaler_json=scaler_json,
        target_panel_cache=ood_p,
        target_text_cache=txt_p,
        fold_id=1,
        output_dir=out_dir_s1,
        export_val1=False,
        export_embargo=False,
        shift_news_days=1,
        batch_size=32,
        device="cpu",
    )
    for k in ("val1", "val2", "embargo", "test"):
        assert written0[k].is_file()
        b = torch.load(written0[k], map_location="cpu", weights_only=True)
        assert b["preds"].ndim == 4 and b["target_valid_mask"].ndim == 3 and b["valid_mask"].ndim == 2
        assert b["target_valid_mask"].shape[:2] == b["valid_mask"].shape
    emb_b = torch.load(written0["embargo"], map_location="cpu", weights_only=True)
    assert emb_b["preds"].shape[0] == 23

    # Verify frozen scaler matches ref_panel Fold-1 Train strictly (never refits on OOD target panel).
    ref_fold1_sc, _ = fit_reference_exo_scaler(ref_panel, fold_id=1, lookback=60, horizon=10, embargo_bars=14, exo_clip=10.0)
    saved_sc = json.loads(scaler_json.read_text(encoding="utf-8"))
    np.testing.assert_allclose(saved_sc["median"], ref_fold1_sc.to_dict()["median"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(saved_sc["iqr"], ref_fold1_sc.to_dict()["iqr"], atol=0.0, rtol=0.0)


def test_ogm_ge_uses_scale_normalized_trapezoidal_crps() -> None:
    batch = build_synthetic_golden_batch(seed=42, batch_size=2)
    forecaster = build_clean_golden_forecaster("dlinear", "timemmd", "naive_mean", seed=42, init_weights_path=None)
    n_q = len(STAGE1_QUANTILES)
    med_idx = [h * n_q + 7 for h in range(10)]
    with torch.no_grad():
        assert isinstance(forecaster.fusion, TimeMMDFusion)
        forecaster.fusion.weight_text.fill_(0.25)
        forecaster.quantile_head.out_proj.bias[med_idx] = 30.0  # type: ignore[union-attr]
    forecaster.train()
    groups = forecaster.parameter_groups()
    out = forecaster(
        batch["x_endo"], batch["x_exo"], bag_embs=batch["bag_embs"], bag_mask=batch["bag_mask"],
        msg_count=batch["msg_count"], revin_mu=batch["revin_mu"], revin_sigma=batch["revin_sigma"],
    )
    bp = out.diagnostics["branch_preds"]
    y_ts = bp["q_hat_ts_det"][:, :, 7].detach().clone()
    sig = out.sigma_h.detach().clone()
    forecaster.zero_grad(set_to_none=True)
    ScaleNormalizedTrapezoidalCRPSLoss(quantiles=STAGE1_QUANTILES, use_huber=False)(out.q_hat, y_ts, scale_sigma=sig)[0].backward()
    stats = apply_excess_loss_ogm_ge(out, y_ts, groups, ogm_alpha=0.8, k_min=0.5, scale_sigma=sig)
    crps_fn = ScaleNormalizedTrapezoidalCRPSLoss(quantiles=STAGE1_QUANTILES, use_huber=False, sigma_floor=1e-4)
    active = bp["win_has_news"].bool()
    expected_ts = float(crps_fn(bp["q_hat_ts_det"].detach()[active], y_ts[active], scale_sigma=sig[active])[0].item())
    assert stats["active"] == 1.0
    assert stats["loss_ts"] == pytest.approx(expected_ts, rel=1e-5, abs=1e-6)


def test_prepare_stage1_cache_custom_manifest_and_no_survivor_filter(tmp_path: Path) -> None:
    dates = pd.bdate_range("2015-01-02", "2023-12-29")
    prices_dir = tmp_path / "Stock_price" / "full_history"
    prices_dir.mkdir(parents=True)
    _make_ohlcv_csv(prices_dir / "SPY.csv", dates, seed=1)
    _make_ohlcv_csv(prices_dir / "SURV.csv", dates, seed=2)
    # Bankrupt ticker halts halfway through history (valid_ratio ~ 0.50 << 0.98).
    _make_ohlcv_csv(prices_dir / "BNKT.csv", dates[: len(dates) // 2], seed=3)

    spy_df = pd.read_csv(prices_dir / "SPY.csv")
    man_surv = select_clean_liquid_universe(prices_dir, spy_df, target_size=5, min_valid_ratio=0.98, skip_survivor_filter=False)
    man_all = select_clean_liquid_universe(prices_dir, spy_df, target_size=5, min_valid_ratio=0.98, skip_survivor_filter=True)
    assert "SURV" in man_surv["tickers"] and "BNKT" not in man_surv["tickers"]
    assert "SURV" in man_all["tickers"] and "BNKT" in man_all["tickers"]

    manifest_p = tmp_path / "ood.json"
    manifest_p.write_text(json.dumps({"tickers": ["SURV", "BNKT"]}), encoding="utf-8")
    args = prepare_stage1_cache.build_arg_parser().parse_args([
        "--ticker-set", "ood_test",
        "--manifest-json", str(manifest_p),
        "--no-survivor-filter",
    ])
    assert args.ticker_set == "ood_test" and args.no_survivor_filter is True
    cfg = OmegaConf.create({})
    resolved, _ = prepare_stage1_cache.resolve_ticker_universe(
        cfg, root=tmp_path, ticker_set="ood_test", folds=(1,), manifest_json=manifest_p, no_survivor_filter=True
    )
    assert resolved == ["SURV", "BNKT"]
    custom_r, _ = prepare_stage1_cache.resolve_ticker_universe(
        cfg, root=tmp_path, ticker_set="ood_test", folds=(1,), custom_tickers=["bnkt", "surv", "BNKT"], no_survivor_filter=True
    )
    assert custom_r == ["BNKT", "SURV"]


def test_export_dataset_stats_oos_losses_npz(tmp_path: Path) -> None:
    dates = pd.bdate_range("2015-01-02", "2023-12-29")
    pdir = tmp_path / "prices"
    pdir.mkdir()
    _make_ohlcv_csv(pdir / "SPY.csv", dates, seed=1)
    _make_ohlcv_csv(pdir / "AAA.csv", dates, seed=2)
    _make_ohlcv_csv(pdir / "BBB.csv", dates[: int(len(dates) * 0.78)], seed=3)

    oos_losses = np.full((10, 2), 0.02, dtype=np.float64)
    oos_losses[:5, 1] = 0.08  # Delisted ticker incurs elevated pre-halt loss.
    npz_p = tmp_path / "oos_losses.npz"
    np.savez(
        npz_p,
        oos_losses=oos_losses,
        ticker_order=np.asarray(["AAA", "BBB"], dtype=str),
        delist_tickers=np.asarray(["BBB"], dtype=str),
        delist_idx=np.asarray([5], dtype=np.int64),
    )
    out_json = tmp_path / "stats.json"
    rc = export_dataset_stats.main([
        "--data-root", str(tmp_path),
        "--top-k", "2",
        "--oos-losses-npz", str(npz_p),
        "--output-json", str(out_json),
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    sv = payload["survivorship"]
    assert sv["survivor_mean_loss"] == pytest.approx(0.02, abs=1e-9)
    assert sv["point_in_time_masked_mean_loss"] == pytest.approx((10 * 0.02 + 5 * 0.08) / 15.0, abs=1e-9)
    assert sv["abs_delta"] == pytest.approx(0.02, abs=1e-9)
