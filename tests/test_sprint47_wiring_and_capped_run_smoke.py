"""Sprint 4.7 wiring, config composition, matrix ablations, and capped end-to-end smoke tests."""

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

from scripts.compare_runs import load_run_summary
from scripts.run_stage1_matrix import build_stage1_matrix_jobs
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.models.baselines_neural import TimeMMDLateFusionWrapper
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    _calibrate_and_score_test,
    build_model,
    build_stage1_loss,
    build_stage1_panel_loaders,
    build_text_encoder,
    run_stage1_training,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

STAGE1_ALL_MODEL_CONFIGS = (
    "timexer_qr",
    "patchtst_qr",
    "dlinear_qr",
    "itransformer_qr",
    "timexer_late",
    "patchtst_qr_timemmd",
    "dlinear_qr_timemmd",
    "timexer_qr_d1",
    "timexer_qr_m2",
)
TIMEXER_MODEL_CONFIGS = ("timexer_qr", "timexer_qr_d1", "timexer_qr_m2", "timexer_late")


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _make_ohlcv_df(dates: pd.DatetimeIndex, *, seed: int, base_price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(0.0002, 0.015, size=n)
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
) -> None:
    dates = pd.bdate_range("2018-07-02", "2021-12-31")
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

    if not with_text:
        return

    cal = pd.DatetimeIndex(panel["calendar"])
    news_by_ticker = {
        t: pd.DataFrame(
            {
                "Date": [
                    f"{cal[idx].strftime('%Y-%m-%d')}T14:30:00-05:00"
                    for idx in (160, 420, 700)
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


def test_sprint47_configs_and_builders_forwarding(tmp_path: Path) -> None:
    """Verify Sprint 4.7 YAML defaults and builder forwarding across all Stage 1 configs."""
    for model_name in STAGE1_ALL_MODEL_CONFIGS:
        cfg = _compose_cfg(["data=fnspid_stage1", f"model={model_name}"])
        assert cfg.data.revin_vol_mode == "gjr_garch_frozen"
        assert cfg.data.fit_gjr_params is True
        assert float(cfg.data.gjr_alpha) == pytest.approx(0.05)
        assert float(cfg.data.gjr_gamma) == pytest.approx(0.08)
        assert float(cfg.data.gjr_beta) == pytest.approx(0.90)
        assert str(cfg.train.calibration.score_scale_mode) == "none"
        assert "mode" not in cfg.train.calibration

        assert float(cfg.model.loss.lambda_cross) == pytest.approx(0.05)
        assert bool(cfg.model.loss.scale_cross_by_delta_tau) is True
        criterion = build_stage1_loss(cfg)
        assert criterion.lambda_cross == pytest.approx(0.05)
        assert criterion.scale_cross_by_delta_tau is True

        if model_name in TIMEXER_MODEL_CONFIGS:
            assert bool(cfg.model.use_horizon_scale_head) is True
            assert bool(cfg.model.use_destat_conditioning) is True
            assert float(cfg.model.rollout_step_clip) == pytest.approx(6.0)
            built = build_model(cfg)
            if isinstance(built, TimeMMDLateFusionWrapper):
                assert isinstance(built.backbone, TimeXerQR)
                tx = built.backbone
            else:
                assert isinstance(built, TimeXerQR)
                tx = built
            assert tx.use_horizon_scale_head is True
            assert tx.horizon_scale_head is not None
            assert tx.use_destat_conditioning is True
            assert tx.destat_proj is not None
            assert tx.rollout_step_clip == pytest.approx(6.0)

    # Also verify +train.calibration.mode=... and train.calibration.score_scale_mode=spread overrides
    cfg_plus = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_qr", "+train.calibration.mode=vol_scaled_cqr_aci"]
    )
    assert str(cfg_plus.train.calibration.mode) == "vol_scaled_cqr_aci"
    assert str(cfg_plus.train.calibration.score_scale_mode) == "none"

    cfg_spread = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_qr", "train.calibration.score_scale_mode=spread"]
    )
    assert str(cfg_spread.train.calibration.score_scale_mode) == "spread"

    # Verify build_stage1_panel_loaders forwards gjr_ewma, sigma_train_per_ticker, gjr_params
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid"
    _build_synthetic_caches(data_root, tickers=tickers, fold_id=1, ticker_set="dev", with_text=False)
    cfg_loader = _compose_cfg(
        ["data=fnspid_stage1", "data.revin_vol_mode=gjr_ewma", "model=timexer_qr", "model.mode=M1"]
    )
    with open_dict(cfg_loader):
        cfg_loader.data.root = str(data_root)
        cfg_loader.data.fold = 1
        cfg_loader.data.tickers.dev = tickers
        cfg_loader.data.text.enabled = False
        cfg_loader.train.ticker_set = "dev"
        cfg_loader.train.device = "cpu"
        cfg_loader.train.num_workers = 0
        cfg_loader.train.batch_size = 4
        cfg_loader.train.max_train_windows = 16
        cfg_loader.train.max_val_windows = 8
        cfg_loader.train.max_test_windows = 8

    loaders = build_stage1_panel_loaders(cfg_loader)
    for loader in loaders:
        ds = loader.dataset
        assert isinstance(ds, SynchronizedPanelDataset)
        assert ds.revin_vol_mode == "gjr_ewma"
        assert ds.sigma_train_per_ticker is not None
        assert ds.sigma_train_per_ticker.shape == (len(tickers),)
        assert np.isfinite(ds.sigma_train_per_ticker).all()
        assert (ds.sigma_train_per_ticker > 0.0).all()

    first_batch = next(iter(loaders[0]))
    assert first_batch["gjr_cum_sigma"].shape == (4, len(tickers), 10)
    assert first_batch["regime_stats"].shape == (4, len(tickers), 4)
    assert torch.isfinite(first_batch["gjr_cum_sigma"]).all()
    assert torch.isfinite(first_batch["regime_stats"]).all()


@pytest.mark.parametrize(
    ("spec_name", "model_overrides", "with_text", "expected_decoding"),
    [
        ("timexer_m1", ["model=timexer_qr", "model.mode=M1"], False, "direct"),
        ("timexer_d1", ["model=timexer_qr_d1"], True, "recursive"),
    ],
)
def test_sprint47_capped_end_to_end_training_smoke(
    spec_name: str,
    model_overrides: list[str],
    with_text: bool,
    expected_decoding: str,
    tmp_path: Path,
) -> None:
    """Verify capped end-to-end training runs for timexer_m1 and timexer_d1."""
    torch.manual_seed(42)
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / f"fnspid_{spec_name}"
    _build_synthetic_caches(
        data_root,
        tickers=tickers,
        fold_id=1,
        ticker_set="dev",
        with_text=with_text,
    )

    run_id = f"sprint47_{spec_name}_fold1_s42"
    out_dir = tmp_path / "out" / spec_name
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(["data=fnspid_stage1", *model_overrides])
    with open_dict(cfg):
        cfg.data.root = str(data_root)
        cfg.data.fold = 1
        cfg.data.tickers.dev = tickers
        cfg.data.text.enabled = with_text
        cfg.data.text.layer_mode = "layer11"
        cfg.train.ticker_set = "dev"
        cfg.train.epochs = 2
        cfg.train.batch_size = 8
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.train.max_train_windows = 64
        cfg.train.max_val_windows = 32
        cfg.train.max_test_windows = 32
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg.paths.runs_dir = str(runs_dir)
        cfg.experiment.run_id = run_id

    model = build_model(cfg)
    assert isinstance(model, TimeXerQR)
    assert model.decoding_mode == expected_decoding
    assert model.use_horizon_scale_head is True
    assert model.use_destat_conditioning is True

    train_loader, val1_loader, val2_loader, test_loader = build_stage1_panel_loaders(cfg)
    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )

    assert all(math.isfinite(v) for v in combined.values())
    assert combined["cal_fz0"] < 0.0
    assert combined["cal_fz0_clipped_rate"] == pytest.approx(0.0)

    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["calibration_mode"] == "asymmetric_cqr_aci"
    assert metrics_json["calibration_score_scale_mode"] == "none"

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False
    assert "calibration_score_scale_mode" not in summary.metrics
    assert all(math.isfinite(float(v)) for v in summary.metrics.values())


def test_sprint47_new_matrix_ablation_specs_compose(tmp_path: Path) -> None:
    """Verify all 4 new Sprint 4.7 M1 ablation specs compose cleanly with Hydra and build_model."""
    expected = {
        "timexer_m1_no_scalehead": (False, True, "gjr_garch_frozen", "none"),
        "timexer_m1_no_destat": (True, False, "gjr_garch_frozen", "none"),
        "timexer_m1_ewma20": (False, False, "ewma", "none"),
        "timexer_m1_unscaled_cqr": (True, True, "gjr_garch_frozen", "none"),
    }
    for spec_name, (want_scale, want_destat, want_vol, want_scale_mode) in expected.items():
        jobs = build_stage1_matrix_jobs(
            suite="ablations",
            models=[spec_name],
            folds=[1],
            seeds=[42],
            ticker_set="dev",
            data_root=tmp_path / "fnspid",
            runs_dir=tmp_path / "runs",
            outputs_root=tmp_path / "outputs",
        )
        assert len(jobs) == 1
        job = jobs[0]
        ov_idx = job.command.index("data=fnspid_stage1")
        cfg = _compose_cfg(list(job.command[ov_idx:]))
        model = build_model(cfg)
        assert isinstance(model, TimeXerQR)
        assert model.mode == "M1"
        assert model.use_horizon_scale_head is want_scale
        assert model.use_destat_conditioning is want_destat
        assert str(cfg.data.revin_vol_mode) == want_vol
        assert str(cfg.train.calibration.score_scale_mode) == want_scale_mode
        assert build_text_encoder(cfg) is None
        _ = build_stage1_loss(cfg)


def test_calibrate_and_score_test_score_scale_mode_variants() -> None:
    """Verify _calibrate_and_score_test handles vol_scaled_cqr_aci and sigma fallback cleanly."""
    rng = np.random.default_rng(7)
    t_cal, t_test, n_tickers, horizon, n_q = 20, 12, 2, 4, 15
    taus = np.array(
        [
            0.005,
            0.01,
            0.015,
            0.025,
            0.035,
            0.05,
            0.075,
            0.10,
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.975,
            0.99,
        ]
    )
    from scipy.stats import norm

    z_q = norm.ppf(taus)
    val2_preds = np.broadcast_to(
        0.01 * z_q[None, None, None, :], (t_cal, n_tickers, horizon, n_q)
    ).copy()
    test_preds = np.broadcast_to(
        0.02 * z_q[None, None, None, :], (t_test, n_tickers, horizon, n_q)
    ).copy()
    val2_targets = rng.normal(0.0, 0.01, size=(t_cal, n_tickers, horizon))
    test_targets = rng.normal(0.0, 0.02, size=(t_test, n_tickers, horizon))

    val2_tensors = {
        "preds": torch.from_numpy(val2_preds),
        "targets": torch.from_numpy(val2_targets),
        "valid_mask": torch.ones((t_cal, n_tickers), dtype=torch.bool),
        "sigma": torch.full((t_cal,), 0.01, dtype=torch.float32),
    }
    test_tensors = {
        "preds": torch.from_numpy(test_preds),
        "targets": torch.from_numpy(test_targets),
        "valid_mask": torch.ones((t_test, n_tickers), dtype=torch.bool),
        "sigma": torch.full((t_test,), 0.02, dtype=torch.float32),
    }

    res_vol, metrics_vol = _calibrate_and_score_test(
        val2_tensors,
        test_tensors,
        quantiles=taus.tolist(),
        alpha=0.10,
        gamma=0.005,
        window_size=250,
        calibration_mode="vol_scaled_cqr_aci",
        score_scale_mode="none",
    )
    res_spread, _ = _calibrate_and_score_test(
        val2_tensors,
        test_tensors,
        quantiles=taus.tolist(),
        alpha=0.10,
        gamma=0.005,
        window_size=250,
        calibration_mode="asymmetric_cqr_aci",
        score_scale_mode="spread",
    )
    assert res_vol.quantiles_cal is not None and res_spread.quantiles_cal is not None
    np.testing.assert_allclose(res_vol.quantiles_cal, res_spread.quantiles_cal)
    assert all(math.isfinite(v) for v in metrics_vol.values())

    # Sigma mode with sigma present and with sigma omitted (fallback to spread)
    res_sigma, _ = _calibrate_and_score_test(
        val2_tensors,
        test_tensors,
        quantiles=taus.tolist(),
        alpha=0.10,
        gamma=0.005,
        window_size=250,
        calibration_mode="asymmetric_cqr_aci",
        score_scale_mode="sigma",
    )
    assert res_sigma.quantiles_cal is not None
    res_sigma_fb, _ = _calibrate_and_score_test(
        {k: v for k, v in val2_tensors.items() if k != "sigma"},
        {k: v for k, v in test_tensors.items() if k != "sigma"},
        quantiles=taus.tolist(),
        alpha=0.10,
        gamma=0.005,
        window_size=250,
        calibration_mode="asymmetric_cqr_aci",
        score_scale_mode="sigma",
    )
    assert res_sigma_fb.quantiles_cal is not None
    np.testing.assert_allclose(res_sigma_fb.quantiles_cal, res_spread.quantiles_cal)
