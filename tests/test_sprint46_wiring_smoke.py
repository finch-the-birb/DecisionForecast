"""Smoke tests for Sprint 4.6 wiring, universe/news diagnostics, and frozen econometric matrix specs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import scripts.prepare_stage1_cache as prep_cli
from scripts.run_stage1_matrix import build_stage1_matrix_jobs
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import selective_revin_stage1
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    iTransformerQR,
)
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    _build_stage1_optimizer,
    build_model,
    build_stage1_panel_loaders,
    build_text_encoder,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _make_ohlcv_df(dates: pd.DatetimeIndex, *, seed: int, base_price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(0.0003, 0.015, size=n)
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


def test_hydra_model_flags_and_text_optimizer_probe_overrides() -> None:
    # 1) DLinearQR individual flag (standalone + Time-MMD wrapper)
    cfg_dl_true = _compose_cfg(["data=fnspid_stage1", "model=dlinear_qr", "model.individual=true"])
    m_dl_true = build_model(cfg_dl_true)
    assert isinstance(m_dl_true, DLinearQR)
    assert m_dl_true.individual is True

    cfg_dl_mmd = _compose_cfg(
        ["data=fnspid_stage1", "model=dlinear_qr_timemmd", "+model.individual=true"]
    )
    m_dl_mmd = build_model(cfg_dl_mmd)
    assert isinstance(m_dl_mmd, TimeMMDLateFusionWrapper)
    assert isinstance(m_dl_mmd.backbone, DLinearQR)
    assert m_dl_mmd.backbone.individual is True

    # 2) PatchTSTQR & iTransformerQR use_instance_norm flag
    cfg_pt_false = _compose_cfg(
        ["data=fnspid_stage1", "model=patchtst_qr", "model.use_instance_norm=false"]
    )
    m_pt_false = build_model(cfg_pt_false)
    assert isinstance(m_pt_false, PatchTSTQR)
    assert m_pt_false.use_instance_norm is False

    cfg_pt_mmd = _compose_cfg(
        ["data=fnspid_stage1", "model=patchtst_qr_timemmd", "+model.use_instance_norm=false"]
    )
    m_pt_mmd = build_model(cfg_pt_mmd)
    assert isinstance(m_pt_mmd, TimeMMDLateFusionWrapper)
    assert isinstance(m_pt_mmd.backbone, PatchTSTQR)
    assert m_pt_mmd.backbone.use_instance_norm is False

    cfg_it_false = _compose_cfg(
        ["data=fnspid_stage1", "model=itransformer_qr", "model.use_instance_norm=false"]
    )
    m_it_false = build_model(cfg_it_false)
    assert isinstance(m_it_false, iTransformerQR)
    assert m_it_false.use_instance_norm is False

    # 3) TimeXerQR use_exo_instance_norm flag (M3 + timexer_late)
    cfg_tx_default = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr"])
    m_tx_default = build_model(cfg_tx_default)
    assert isinstance(m_tx_default, TimeXerQR)
    assert m_tx_default.use_exo_instance_norm is False

    cfg_tx_true = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_qr", "model.use_exo_instance_norm=true"]
    )
    m_tx_true = build_model(cfg_tx_true)
    assert isinstance(m_tx_true, TimeXerQR)
    assert m_tx_true.use_exo_instance_norm is True

    cfg_tx_late = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_late", "+model.use_exo_instance_norm=true"]
    )
    m_tx_late = build_model(cfg_tx_late)
    assert isinstance(m_tx_late, TimeMMDLateFusionWrapper)
    assert isinstance(m_tx_late.backbone, TimeXerQR)
    assert m_tx_late.backbone.use_exo_instance_norm is True

    # 4) Default vs M3 probe text optimizer hyperparameters
    text_enc = build_text_encoder(cfg_tx_default)
    assert text_enc is not None
    opt_default, _ = _build_stage1_optimizer(cfg_tx_default, m_tx_default, text_enc)
    assert len(opt_default.param_groups) == 2
    assert opt_default.param_groups[1]["lr"] == pytest.approx(float(cfg_tx_default.train.lr) * 0.5)
    assert opt_default.param_groups[1]["weight_decay"] == pytest.approx(0.01)

    cfg_m3_probe = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr",
            "train.text_lr_mult=1.0",
            "train.text_weight_decay=0.001",
        ]
    )
    opt_probe, _ = _build_stage1_optimizer(cfg_m3_probe, m_tx_default, text_enc)
    assert len(opt_probe.param_groups) == 2
    assert opt_probe.param_groups[1]["lr"] == pytest.approx(float(cfg_m3_probe.train.lr) * 1.0)
    assert opt_probe.param_groups[1]["weight_decay"] == pytest.approx(0.001)


def test_stage1_panel_loaders_wire_exo_clip_ewma_revin_and_zero_drift(tmp_path: Path) -> None:
    dates = pd.bdate_range("2018-01-02", "2022-06-30")
    tickers = ["AAPL", "MSFT"]
    spy_df = _make_ohlcv_df(dates, seed=1, base_price=300.0)
    vix_s = pd.Series(np.full(len(dates), 20.0), index=dates, name="VIX")
    ticker_frames = {
        "AAPL": _make_ohlcv_df(dates, seed=2, base_price=120.0),
        "MSFT": _make_ohlcv_df(dates, seed=3, base_price=200.0),
    }
    panel = build_stage1_panel_arrays(
        ticker_frames,
        spy_df,
        vix_s,
        tickers,
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
    )
    # Inject +/-500 extreme outliers into a stationary exogenous channel (index 0 = parkinson_vol_10)
    panel["exo_panel"][150, 0, 0] = 500.0
    panel["exo_panel"][151, 1, 0] = -500.0
    cache_path = stage1_panel_cache_path(tmp_path, "dev", 1)
    save_stage1_panel_cache(cache_path, panel)

    cfg = _compose_cfg(
        ["data=fnspid_stage1", "data.revin_vol_mode=ewma", "model=timexer_qr", "model.mode=M1"]
    )
    assert float(cfg.data.exo_clip) == pytest.approx(10.0)
    assert str(cfg.data.revin_vol_mode) == "ewma"
    assert int(cfg.data.revin_ewma_span) == 20
    assert bool(cfg.data.zero_drift_denorm) is True

    with open_dict(cfg):
        cfg.data.root = str(tmp_path)
        cfg.data.fold = 1
        cfg.data.tickers.dev = tickers
        cfg.data.text.enabled = False
        cfg.train.ticker_set = "dev"
        cfg.train.device = "cpu"
        cfg.train.num_workers = 0
        cfg.train.batch_size = 2
        cfg.train.max_train_windows = 4
        cfg.train.max_val_windows = 2
        cfg.train.max_test_windows = 2

    train_loader, val1_loader, val2_loader, test_loader = build_stage1_panel_loaders(cfg)
    for loader in (train_loader, val1_loader, val2_loader, test_loader):
        ds = loader.dataset
        assert isinstance(ds, SynchronizedPanelDataset)
        assert ds.revin_vol_mode == "ewma"
        assert ds.revin_ewma_span == 20
        assert ds.zero_drift_denorm is True
        # Stationary exo channel outliers +/-500 must be clipped to [-10, 10]
        assert float(np.max(np.abs(ds.exo_panel[:, :, 0]))) <= 10.0 + 1e-6

    train_ds = train_loader.dataset
    assert isinstance(train_ds, SynchronizedPanelDataset)
    item0 = train_ds[0]
    assert torch.all(item0["revin_mu"] == 0.0)

    # Verify revin_sigma matches selective_revin_stage1(..., vol_mode="ewma", ewma_span=20)
    end_idx = int(item0["date_idx"].item())
    start_idx = end_idx - train_ds.lookback
    _, _, ref_mu, ref_sigma = selective_revin_stage1(
        train_ds.endo_panel[start_idx:end_idx, 0, :],
        train_ds.exo_panel[start_idx:end_idx, 0, :],
        vol_mode="ewma",
        ewma_span=20,
        zero_drift_denorm=True,
    )
    assert ref_mu == 0.0
    assert float(item0["revin_sigma"][0].item()) == pytest.approx(ref_sigma, rel=1e-5, abs=1e-6)


def test_prepare_stage1_cache_diagnose_only_inactive_causes_and_text_density(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dates = pd.bdate_range("2015-01-02", "2023-12-29")
    prices_dir = tmp_path / "Stock_price" / "full_history"
    prices_dir.mkdir(parents=True, exist_ok=True)

    # Active tickers: AAPL, MSFT
    aapl_df = _make_ohlcv_df(dates, seed=10, base_price=120.0)
    msft_df = _make_ohlcv_df(dates, seed=11, base_price=220.0)
    aapl_df.to_csv(prices_dir / "AAPL.csv", index_label="Date")
    msft_df.to_csv(prices_dir / "MSFT.csv", index_label="Date")

    # ENDED: CSV ends before 2020-06-01 -> inactive in Fold 1/2/3 Test
    ended_dates = dates[dates < pd.Timestamp("2020-06-01")]
    ended_df = _make_ohlcv_df(ended_dates, seed=12, base_price=50.0)
    ended_df.to_csv(prices_dir / "ENDED.csv", index_label="Date")

    # BADCSV: CSV exists with rows, but Close is NaN -> nan_or_invalid_ohlcv
    bad_df = _make_ohlcv_df(dates[:30], seed=13, base_price=40.0)
    bad_df["Close"] = np.nan
    bad_df.to_csv(prices_dir / "BADCSV.csv", index_label="Date")

    # MISS: intentionally no CSV written

    tickers = ["AAPL", "MSFT", "ENDED", "BADCSV", "MISS"]
    spy_df = _make_ohlcv_df(dates, seed=20, base_price=300.0)
    vix_s = pd.Series(np.full(len(dates), 18.0), index=dates, name="VIX")
    empty_ohlcv = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    panel = build_stage1_panel_arrays(
        {
            "AAPL": aapl_df,
            "MSFT": msft_df,
            "ENDED": ended_df,
            "BADCSV": empty_ohlcv,
            "MISS": empty_ohlcv,
        },
        spy_df,
        vix_s,
        tickers,
        start_date="2015-01-02",
        end_date="2023-12-29",
    )
    panel_path = stage1_panel_cache_path(tmp_path, "dev", 1)
    save_stage1_panel_cache(panel_path, panel)

    # Synthetic text-bag cache (layer11) with non-empty news in train/val1/val2/test for AAPL & MSFT
    cal = pd.DatetimeIndex(panel["calendar"])
    news_by_ticker = {
        "AAPL": pd.DataFrame(
            {
                "Date": [
                    f"{cal[idx].strftime('%Y-%m-%d')}T14:00:00-05:00"
                    for idx in (200, 1400, 1550, 1750)
                ],
                "Lsa_summary": [f"AAPL news {i}" for i in range(4)],
                "Article_title": [f"AAPL title {i}" for i in range(4)],
            }
        ),
        "MSFT": pd.DataFrame(
            {
                "Date": [
                    f"{cal[idx].strftime('%Y-%m-%d')}T14:00:00-05:00"
                    for idx in (210, 1760)
                ],
                "Lsa_summary": ["MSFT news 0", "MSFT news 1"],
                "Article_title": ["MSFT title 0", "MSFT title 1"],
            }
        ),
    }

    def fake_encoder(texts: list[str] | tuple[str, ...]) -> np.ndarray:
        return np.ones((len(texts), 768), dtype=np.float32) * 0.25

    text_cache = build_fold_text_bag_cache(
        news_by_ticker,
        cal,
        tickers,
        fold_id=1,
        encoder_fn=fake_encoder,  # type: ignore[arg-type]
        max_articles_per_day=2,
    )
    text_path = stage1_text_bag_cache_path(tmp_path, "dev", 1, layer_mode="layer11")
    save_stage1_text_bag_cache(text_path, text_cache)

    # Direct cause diagnosis with prices_dir
    causes = prep_cli.diagnose_inactive_ticker_causes(
        panel,
        ["ENDED", "BADCSV", "MISS"],
        prices_dir=prices_dir,
        eval_start_date="2021-01-04",
    )
    assert causes["ENDED"]["reason"] == "date_coverage_ended_before_eval"
    assert causes["ENDED"]["raw_rows"] == len(ended_dates)
    assert causes["ENDED"]["valid_ohlcv_rows"] == len(ended_dates)
    assert causes["BADCSV"]["reason"] == "nan_or_invalid_ohlcv"
    assert causes["BADCSV"]["raw_rows"] == 30
    assert causes["BADCSV"]["valid_ohlcv_rows"] == 0
    assert causes["MISS"]["reason"] == "missing_csv"

    # Fallback cause diagnosis without prices_dir
    fallback_causes = prep_cli.diagnose_inactive_ticker_causes(
        panel,
        ["ENDED", "MISS"],
        prices_dir=None,
        eval_start_date="2021-01-04",
    )
    assert fallback_causes["ENDED"]["reason"] == "date_coverage_ended_before_eval"
    assert fallback_causes["ENDED"]["panel_tradable_bars"] > 0
    assert fallback_causes["MISS"]["reason"] == "zero_tradable_in_panel"
    assert fallback_causes["MISS"]["panel_tradable_bars"] == 0

    # Text-bag news density diagnostics
    text_diag = prep_cli.diagnose_text_bag_coverage(text_cache, panel=panel, folds=(1,))
    fold1_text = text_diag["folds"][1]
    assert set(fold1_text.keys()) == {"train", "val1", "val2", "test"}
    for split_name in ("train", "val1", "val2", "test"):
        st = fold1_text[split_name]
        assert st["n_sessions"] > 0
        assert 0.0 <= st["non_empty_rate_overall"] <= 1.0
        assert st["non_empty_rate_ticker_min"] <= st["non_empty_rate_ticker_median"] <= st["non_empty_rate_ticker_max"]
        assert st["active_tickers"]["n_tickers"] == 2
        assert st["active_tickers"]["non_empty_rate_overall"] >= st["non_empty_rate_overall"]

    # End-to-end --diagnose-only CLI with --layer-mode layer11
    with caplog.at_level(logging.INFO):
        checked = prep_cli.main(
            [
                "--root",
                str(tmp_path),
                "--ticker-set",
                "dev",
                "--folds",
                "1",
                "--layer-mode",
                "layer11",
                "--diagnose-only",
            ]
        )
    assert checked == [panel_path]
    assert "date_coverage_ended_before_eval" in caplog.text
    assert "nan_or_invalid_ohlcv" in caplog.text
    assert "missing_csv" in caplog.text
    assert "stage1_text_bags_dev_layer11_fold1.npz" in caplog.text


def test_run_stage1_matrix_frozen_econometric_specs() -> None:
    jobs = build_stage1_matrix_jobs(
        suite="econometric",
        models=["gjr_garch_frozen", "caviar_as_frozen"],
        folds=[1, 2],
        ticker_set="paper",
    )
    assert len(jobs) == 4
    by_id = {job.run_id: job for job in jobs}
    assert set(by_id.keys()) == {
        "gjr_garch_frozen_paper_fold1",
        "gjr_garch_frozen_paper_fold2",
        "caviar_as_frozen_paper_fold1",
        "caviar_as_frozen_paper_fold2",
    }

    gjr_cmd = list(by_id["gjr_garch_frozen_paper_fold1"].command)
    gjr_idx = gjr_cmd.index("--model")
    assert gjr_cmd[gjr_idx : gjr_idx + 4] == ["--model", "gjr_garch", "--fit-mode", "frozen"]
    assert gjr_cmd[gjr_cmd.index("--run-id") + 1] == "gjr_garch_frozen_paper_fold1"

    cav_cmd = list(by_id["caviar_as_frozen_paper_fold2"].command)
    cav_idx = cav_cmd.index("--model")
    assert cav_cmd[cav_idx : cav_idx + 4] == ["--model", "caviar_as", "--fit-mode", "frozen"]
    assert cav_cmd[cav_cmd.index("--run-id") + 1] == "caviar_as_frozen_paper_fold2"
