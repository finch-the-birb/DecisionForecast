"""Smoke tests for Stage 1 text-cache loader wiring, val2_predictions, and summary.json emission."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from torch.utils.data import DataLoader

import src.training.train as train_mod
from scripts.compare_runs import build_markdown_table, load_run_summary
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.training.train import (
    build_stage1_panel_loaders,
    make_panel_loader,
    run_stage1_training,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _reject_json_non_finite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")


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


def _build_synthetic_caches(
    data_root: Path,
    *,
    tickers: list[str],
    fold_id: int = 1,
    ticker_set: str = "dev",
    with_text: bool = True,
) -> pd.DatetimeIndex:
    dates = pd.bdate_range("2019-01-02", "2021-12-31")
    spy_df = _make_ohlcv_df(dates, seed=10, base_price=350.0)
    rng = np.random.default_rng(11)
    vix_s = pd.Series(
        np.clip(18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(dates)))), 9.0, 80.0),
        index=dates,
        name="VIX",
    )
    ticker_frames = {
        t: _make_ohlcv_df(dates, seed=20 + i, base_price=100.0 + 15.0 * i)
        for i, t in enumerate(tickers)
    }
    panel = build_stage1_panel_arrays(
        ticker_frames,
        spy_df,
        vix_s,
        tickers,
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
    )
    save_stage1_panel_cache(stage1_panel_cache_path(data_root, ticker_set, fold_id), panel)

    if with_text:
        cal = pd.DatetimeIndex(panel["calendar"])
        news_by_ticker = {
            t: pd.DataFrame(
                {
                    "Date": [
                        f"{cal[idx].strftime('%Y-%m-%d')}T14:30:00-05:00"
                        for idx in (120, 300, 560)
                    ],
                    "Lsa_summary": [f"{t} item {j}" for j in range(3)],
                    "Article_title": [f"{t} title {j}" for j in range(3)],
                }
            )
            for t in tickers
        }

        def fake_encoder(texts: list[str] | tuple[str, ...]) -> np.ndarray:
            arr = np.zeros((len(texts), 768), dtype=np.float32)
            for i in range(len(texts)):
                arr[i] = np.float32(0.1 * ((i % 5) + 1))
            return arr

        text_cache = build_fold_text_bag_cache(
            news_by_ticker,
            cal,
            tickers,
            fold_id=fold_id,
            encoder_fn=fake_encoder,  # type: ignore[arg-type]
            max_articles_per_day=2,
        )
        save_stage1_text_bag_cache(
            stage1_text_bag_cache_path(data_root, ticker_set, fold_id, layer_mode="layer11"),
            text_cache,
        )
    return pd.DatetimeIndex(panel["calendar"])


def _make_tiny_loaders(
    *,
    n_tickers: int = 4,
    lookback: int = 96,
    horizon: int = 10,
) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    n_dates = 120
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0003, 0.015, size=(n_dates, n_tickers))
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))
    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = 0.01
    endo_panel[..., 2] = 0.01
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)
    sample_idx = np.array([96, 97], dtype=np.int64)

    loaders = []
    for shuffle in (True, False, False, False):
        ds = SynchronizedPanelDataset(
            calendar=dates,
            tickers=tickers,
            endo_panel=endo_panel,
            exo_panel=exo_panel,
            close_panel=close_panel,
            is_tradable_panel=is_tradable,
            sample_indices=sample_idx,
            lookback=lookback,
            horizon=horizon,
        )
        loaders.append(make_panel_loader(ds, batch_size=2, shuffle=shuffle, num_workers=0))
    return loaders[0], loaders[1], loaders[2], loaders[3]


def test_stage1_cache_loaders_to_summary_end_to_end_smoke(tmp_path: Path) -> None:
    torch.manual_seed(42)
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    data_root = tmp_path / "fnspid"
    _build_synthetic_caches(data_root, tickers=tickers, fold_id=1, ticker_set="dev", with_text=True)

    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr"])
    with open_dict(cfg):
        cfg.data.root = str(data_root)
        cfg.data.fold = 1
        cfg.data.tickers.dev = tickers
        cfg.data.text.enabled = True
        cfg.data.text.layer_mode = "layer11"
        cfg.train.ticker_set = "dev"
        cfg.train.epochs = 1
        cfg.train.batch_size = 2
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.train.max_train_windows = 2
        cfg.train.max_val_windows = 2
        cfg.train.max_test_windows = 2
        cfg.paths.output_dir = str(tmp_path / "out")
        cfg.paths.checkpoint_dir = str(tmp_path / "out" / "checkpoints")
        cfg.paths.runs_dir = str(tmp_path / "runs")
        cfg.experiment.run_id = "smoke_timexer_m3_fold1"

    train_loader, val1_loader, val2_loader, test_loader = build_stage1_panel_loaders(cfg)
    assert len(train_loader) == 1
    first_batch = next(iter(train_loader))
    assert first_batch["x_endo"].shape == (2, 4, 96, 3)
    assert first_batch["x_exo"].shape == (2, 4, 96, 19)
    assert first_batch["y"].shape == (2, 4, 10)
    assert "bag_embs" not in first_batch
    assert "bag_mask" not in first_batch
    assert "msg_count" not in first_batch
    assert first_batch["date_idx"].shape == (2,)
    assert getattr(train_loader.dataset, "text_bag_store", None) is not None

    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in combined.values())

    out_dir = tmp_path / "out"
    val2_ckpt = out_dir / "val2_predictions.pt"
    assert val2_ckpt.is_file()
    assert (out_dir / "test_predictions.pt").is_file()
    assert (out_dir / "calibrated_predictions.pt").is_file()

    val2_saved = torch.load(val2_ckpt, weights_only=True)
    assert set(val2_saved.keys()) == {
        "preds",
        "targets",
        "valid_mask",
        "sigma",
        "sigma_panel",
        "msg_vol",
    }
    assert val2_saved["preds"].shape == (2, 4, 10, 15)
    assert val2_saved["targets"].shape == (2, 4, 10)
    assert val2_saved["valid_mask"].shape == (2, 4)
    assert val2_saved["sigma"].shape == (2,)
    assert val2_saved["sigma_panel"].shape == (2, 4, 10)
    assert val2_saved["msg_vol"].shape == (2,)
    assert torch.isfinite(val2_saved["preds"]).all()
    assert torch.isfinite(val2_saved["sigma"]).all()
    assert torch.isfinite(val2_saved["sigma_panel"]).all()
    assert torch.isfinite(val2_saved["msg_vol"]).all()

    summary_path = tmp_path / "runs" / "smoke_timexer_m3_fold1" / "summary.json"
    assert summary_path.is_file()
    raw_summary = json.loads(
        summary_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_non_finite,
    )
    assert raw_summary["run_id"] == "smoke_timexer_m3_fold1"
    assert raw_summary["status"] == "ok"
    assert raw_summary["nan_detected"] is False

    loaded = load_run_summary(summary_path)
    assert loaded.status_label == "OK"
    md = build_markdown_table([loaded], metric_keys=["val1_wql", "cal_winkler", "cal_fz0"])
    assert "| smoke_timexer_m3_fold1 |" in md
    assert "| OK |" in md


def test_build_stage1_panel_loaders_missing_text_cache_behavior(tmp_path: Path) -> None:
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    data_root = tmp_path / "fnspid"
    _build_synthetic_caches(data_root, tickers=tickers, fold_id=1, ticker_set="dev", with_text=False)

    # Multimodal model requiring text must fail loudly if text-bag cache is absent
    cfg_m3 = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr"])
    with open_dict(cfg_m3):
        cfg_m3.data.root = str(data_root)
        cfg_m3.data.fold = 1
        cfg_m3.data.tickers.dev = tickers
        cfg_m3.data.text.enabled = True
        cfg_m3.train.ticker_set = "dev"
        cfg_m3.train.batch_size = 2
        cfg_m3.train.num_workers = 0
        cfg_m3.train.device = "cpu"
        cfg_m3.train.max_train_windows = 2
        cfg_m3.train.max_val_windows = 2
        cfg_m3.train.max_test_windows = 2

    with pytest.raises(FileNotFoundError, match="text-bag cache"):
        build_stage1_panel_loaders(cfg_m3)

    # Disabling text allows loading numerical panel without text-bag cache
    with open_dict(cfg_m3):
        cfg_m3.data.text.enabled = False
    train_no_text, _, _, _ = build_stage1_panel_loaders(cfg_m3)
    batch_no_text = next(iter(train_no_text))
    assert "bag_embs" not in batch_no_text

    # Numerical-only baseline works even with data.text.enabled=True when no text cache exists
    cfg_num = _compose_cfg(["data=fnspid_stage1", "model=dlinear_qr"])
    with open_dict(cfg_num):
        cfg_num.data.root = str(data_root)
        cfg_num.data.fold = 1
        cfg_num.data.tickers.dev = tickers
        cfg_num.data.text.enabled = True
        cfg_num.train.ticker_set = "dev"
        cfg_num.train.batch_size = 2
        cfg_num.train.num_workers = 0
        cfg_num.train.device = "cpu"
        cfg_num.train.max_train_windows = 2
        cfg_num.train.max_val_windows = 2
        cfg_num.train.max_test_windows = 2

    train_num, _, _, _ = build_stage1_panel_loaders(cfg_num)
    batch_num = next(iter(train_num))
    assert "bag_embs" not in batch_num


def test_run_stage1_training_nan_failed_and_oom_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    loaders = _make_tiny_loaders()

    def _base_cfg(tag: str) -> Any:
        cfg = _compose_cfg(["data=fnspid_stage1", "model=dlinear_qr"])
        with open_dict(cfg):
            cfg.train.epochs = 1
            cfg.train.batch_size = 2
            cfg.train.num_workers = 0
            cfg.train.device = "cpu"
            cfg.train.mlflow.enabled = False
            cfg.paths.output_dir = str(tmp_path / f"out_{tag}")
            cfg.paths.checkpoint_dir = str(tmp_path / f"out_{tag}" / "checkpoints")
        return cfg

    # 1) Non-finite training loss -> FloatingPointError + status='failed' & nan_detected=True
    def _raise_nan(*args: object, **kwargs: object) -> dict[str, float]:
        raise FloatingPointError("Non-finite training loss encountered: nan")

    monkeypatch.setattr(train_mod, "train_stage1_epoch", _raise_nan)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        run_stage1_training(
            _base_cfg("nan_loss"),
            *loaders,
            device=torch.device("cpu"),
            run_id="run_nan_loss",
            runs_dir=runs_dir,
        )

    # 2) Generic runtime failure -> status='failed' & nan_detected=False
    def _raise_runtime(*args: object, **kwargs: object) -> dict[str, float]:
        raise RuntimeError("synthetic training crash")

    monkeypatch.setattr(train_mod, "train_stage1_epoch", _raise_runtime)
    with pytest.raises(RuntimeError, match="synthetic training crash"):
        run_stage1_training(
            _base_cfg("failed"),
            *loaders,
            device=torch.device("cpu"),
            run_id="run_failed",
            runs_dir=runs_dir,
        )

    # 3) OOM failure -> status='oom' & nan_detected=False
    def _raise_oom(*args: object, **kwargs: object) -> dict[str, float]:
        raise RuntimeError("CUDA out of memory. Tried to allocate 16.00 GiB")

    monkeypatch.setattr(train_mod, "train_stage1_epoch", _raise_oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        run_stage1_training(
            _base_cfg("oom"),
            *loaders,
            device=torch.device("cpu"),
            run_id="run_oom",
            runs_dir=runs_dir,
        )

    # 4) Non-finite metric returned without exception -> status='ok', nan_detected=True, RFC-8259 JSON
    monkeypatch.undo()
    orig_eval = train_mod.evaluate_stage1_panel

    def _eval_with_nan(*args: Any, **kwargs: Any) -> Any:
        res = orig_eval(*args, **kwargs)
        if isinstance(res, tuple):
            metrics, tensors = res
            metrics["wql"] = float("nan")
            return metrics, tensors
        res["wql"] = float("nan")
        return res

    monkeypatch.setattr(train_mod, "evaluate_stage1_panel", _eval_with_nan)
    run_stage1_training(
        _base_cfg("nan_metric"),
        *loaders,
        device=torch.device("cpu"),
        run_id="run_nan_metric",
        runs_dir=runs_dir,
    )

    p_nan_loss = runs_dir / "run_nan_loss" / "summary.json"
    p_failed = runs_dir / "run_failed" / "summary.json"
    p_oom = runs_dir / "run_oom" / "summary.json"
    p_nan_metric = runs_dir / "run_nan_metric" / "summary.json"

    for p in (p_nan_loss, p_failed, p_oom, p_nan_metric):
        assert p.is_file()
        json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_non_finite)

    raw_nan_loss = json.loads(p_nan_loss.read_text(encoding="utf-8"))
    assert raw_nan_loss["status"] == "failed"
    assert raw_nan_loss["nan_detected"] is True

    raw_nan_metric = json.loads(p_nan_metric.read_text(encoding="utf-8"))
    assert raw_nan_metric["status"] == "ok"
    assert raw_nan_metric["nan_detected"] is True
    assert raw_nan_metric["metrics"]["val1_wql"] is None

    s_nan_loss = load_run_summary(p_nan_loss)
    s_failed = load_run_summary(p_failed)
    s_oom = load_run_summary(p_oom)
    s_nan_metric = load_run_summary(p_nan_metric)

    assert s_nan_loss.status_label == "INVALID (failed, nan)"
    assert s_failed.status_label == "FAILED"
    assert s_oom.status_label == "OOM"
    assert s_nan_metric.status_label == "INVALID (nan)"

    md = build_markdown_table([s_nan_loss, s_failed, s_oom, s_nan_metric])
    assert "| run_nan_loss |" in md and "INVALID (failed, nan)" in md
    assert "| run_failed |" in md and "| FAILED |" in md
    assert "| run_oom |" in md and "| OOM |" in md
    assert "| run_nan_metric |" in md and "| INVALID (nan) |" in md
