"""Sprint 4.8 wiring, HTQF config composition, matrix ablations, and capped end-to-end smoke tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.stats
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from scripts.compare_runs import load_run_summary
from scripts.run_stage1_matrix import build_stage1_matrix_jobs
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    Stage1QuantileHuberLoss,
)
from src.models.timexer_qr import HTQFResidualHead, SparseCrossSectionalBlock, TimeXerQR
from src.training.train import (
    _panel_forward,
    _unpack_panel_batch,
    build_model,
    build_stage1_loss,
    build_stage1_panel_loaders,
    build_text_encoder,
    run_stage1_training,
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


def _build_synthetic_panel_cache(
    data_root: Path,
    *,
    tickers: list[str],
    fold_id: int = 1,
    ticker_set: str = "dev",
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


def _analytical_htqf_panel(
    anchor_mu: torch.Tensor,
    anchor_sigma: torch.Tensor,
    anchor_u: torch.Tensor,
    anchor_v: torch.Tensor,
    quantiles: tuple[float, ...],
    htqf_a: float = 4.0,
) -> torch.Tensor:
    z = torch.tensor(
        scipy.stats.norm.ppf(quantiles).tolist(),
        dtype=torch.float32,
        device=anchor_mu.device,
    ).view(1, 1, 1, -1)
    u = anchor_u.unsqueeze(-1).unsqueeze(-1)
    v = anchor_v.unsqueeze(-1).unsqueeze(-1)
    arg_u = (u * z / htqf_a).clamp(-12.0, 12.0)
    arg_v = (-v * z / htqf_a).clamp(-12.0, 12.0)
    psi = 0.25 * z * (torch.exp(arg_u) + 1.0) * (torch.exp(arg_v) + 1.0)
    return anchor_mu.unsqueeze(-1) + anchor_sigma.clamp_min(1e-6).unsqueeze(-1) * psi


def test_sprint48_configs_and_matrix_specs_compose(tmp_path: Path) -> None:
    """Verify timexer_qr_htqf config, default score_scale_mode='none', and 4 Sprint 4.8 matrix specs."""
    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_htqf"])
    assert str(cfg.train.calibration.score_scale_mode) == "none"
    assert bool(cfg.data.use_frozen_gjr_anchor) is True
    assert float(cfg.data.anchor_htqf_a) == pytest.approx(4.0)
    assert str(cfg.data.revin_vol_mode) == "gjr_garch_frozen"

    assert str(cfg.model.name) == "timexer_qr_htqf"
    assert str(cfg.model.variant) == "timexer_qr"
    assert str(cfg.model.mode) == "M1"
    assert list(cfg.model.quantiles) == pytest.approx(list(STAGE1_QUANTILES))
    assert str(cfg.model.head_type) == "htqf_residual"
    assert float(cfg.model.htqf_a) == pytest.approx(4.0)
    assert int(cfg.model.htqf_hidden) == 32
    assert bool(cfg.model.use_har_features) is True
    assert int(cfg.model.d_har) == 16
    assert bool(cfg.model.use_cross_sectional_attn) is True
    assert float(cfg.model.cs_max_attn_k) == pytest.approx(0.1)
    assert bool(cfg.model.use_horizon_scale_head) is False
    assert bool(cfg.model.use_destat_conditioning) is True
    assert str(cfg.model.monotonicity_mode) == "none"
    assert str(cfg.model.loss.kind) == "crps_norm"

    expected_specs = {
        "timexer_m1_htqf": (True, True, ScaleNormalizedTrapezoidalCRPSLoss),
        "timexer_m1_htqf_no_cs": (False, True, ScaleNormalizedTrapezoidalCRPSLoss),
        "timexer_m1_htqf_no_har": (True, False, ScaleNormalizedTrapezoidalCRPSLoss),
        "timexer_m1_htqf_pinball": (True, True, Stage1QuantileHuberLoss),
    }
    for spec_name, (want_cs, want_har, want_loss_cls) in expected_specs.items():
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
        ov_idx = jobs[0].command.index("data=fnspid_stage1")
        spec_cfg = _compose_cfg(list(jobs[0].command[ov_idx:]))

        model = build_model(spec_cfg)
        assert isinstance(model, TimeXerQR)
        assert model.mode == "M1"
        assert model.head_type == "htqf_residual"
        assert model.use_cross_sectional_attn is want_cs
        assert (model.cs_block is not None) is want_cs
        assert model.use_har_features is want_har
        assert model.use_horizon_scale_head is False
        assert model.horizon_scale_head is None
        assert model.use_destat_conditioning is True
        assert model.monotonicity_mode == "none"
        assert build_text_encoder(spec_cfg) is None

        criterion = build_stage1_loss(spec_cfg)
        assert isinstance(criterion, want_loss_cls)


def test_sprint48_param_count_epoch0_anchor_parity_and_gradients(tmp_path: Path) -> None:
    """Verify param reduction, step-0 exact HTQF anchor parity, and finite backward gradients."""
    torch.manual_seed(42)
    cfg_htqf = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_htqf"])
    cfg_linear = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr", "model.mode=M1"])

    m_htqf = build_model(cfg_htqf)
    m_linear = build_model(cfg_linear)
    assert isinstance(m_htqf, TimeXerQR)
    assert isinstance(m_linear, TimeXerQR)
    assert isinstance(m_htqf.htqf_head, HTQFResidualHead)
    assert isinstance(m_htqf.cs_block, SparseCrossSectionalBlock)

    htqf_head_params = sum(p.numel() for p in m_htqf.htqf_head.parameters())
    assert htqf_head_params < 10_000

    cfg_htqf_no_cs = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_qr_htqf", "model.use_cross_sectional_attn=false"]
    )
    m_htqf_no_cs = build_model(cfg_htqf_no_cs)

    n_params_htqf = sum(p.numel() for p in m_htqf.parameters())
    n_params_htqf_no_cs = sum(p.numel() for p in m_htqf_no_cs.parameters())
    n_params_linear = sum(p.numel() for p in m_linear.parameters())
    assert n_params_htqf < n_params_linear
    assert n_params_linear - n_params_htqf > 70_000
    assert n_params_linear - n_params_htqf_no_cs > 100_000

    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid"
    _build_synthetic_panel_cache(data_root, tickers=tickers, fold_id=1, ticker_set="dev")
    with open_dict(cfg_htqf):
        cfg_htqf.data.root = str(data_root)
        cfg_htqf.data.fold = 1
        cfg_htqf.data.tickers.dev = tickers
        cfg_htqf.data.text.enabled = False
        cfg_htqf.train.ticker_set = "dev"
        cfg_htqf.train.device = "cpu"
        cfg_htqf.train.num_workers = 0
        cfg_htqf.train.batch_size = 4
        cfg_htqf.train.max_train_windows = 16
        cfg_htqf.train.max_val_windows = 8
        cfg_htqf.train.max_test_windows = 8

    train_loader, _, _, _ = build_stage1_panel_loaders(cfg_htqf)
    ds = train_loader.dataset
    assert isinstance(ds, SynchronizedPanelDataset)
    assert ds.anchor_panel is not None

    batch = next(iter(train_loader))
    for key in (
        "anchor_mu",
        "anchor_sigma",
        "anchor_gjr_sigma",
        "anchor_u_init",
        "anchor_v_init",
        "har_features",
    ):
        assert key in batch
        assert torch.isfinite(batch[key]).all()

    unpacked = _unpack_panel_batch(batch, None, torch.device("cpu"))
    assert unpacked.anchor_mu is not None
    assert unpacked.anchor_sigma is not None
    assert unpacked.anchor_u_init is not None
    assert unpacked.anchor_v_init is not None
    assert unpacked.anchor_gjr_sigma is not None
    assert unpacked.har_features is not None

    expected_q0 = _analytical_htqf_panel(
        unpacked.anchor_mu,
        unpacked.anchor_sigma,
        unpacked.anchor_u_init,
        unpacked.anchor_v_init,
        STAGE1_QUANTILES,
        htqf_a=float(cfg_htqf.model.htqf_a),
    )

    for is_train in (False, True):
        m_htqf.train(is_train)
        with torch.no_grad():
            preds_0 = _panel_forward(m_htqf, unpacked)
        assert torch.equal(preds_0, expected_q0), (
            f"Step-0 HTQF anchor mismatch (train={is_train}): "
            f"max_diff={(preds_0 - expected_q0).abs().max().item()}"
        )
        assert torch.all(preds_0[..., :-1] < preds_0[..., 1:])

    criterion = build_stage1_loss(cfg_htqf)
    assert isinstance(criterion, ScaleNormalizedTrapezoidalCRPSLoss)
    optimizer = torch.optim.AdamW(m_htqf.parameters(), lr=1e-2)

    m_htqf.train()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        preds = _panel_forward(m_htqf, unpacked)
        loss, metrics = criterion(
            preds,
            unpacked.y,
            valid_mask=unpacked.is_tradable,
            scale_sigma=unpacked.anchor_gjr_sigma,
        )
        assert torch.isfinite(loss)
        assert metrics["crossing_rate"] == pytest.approx(0.0)
        loss.backward()

        if step == 0:
            assert m_htqf.cs_block.cs_gate.grad is not None
            assert torch.isfinite(m_htqf.cs_block.cs_gate.grad).all()
        optimizer.step()

    head_grads = [
        p.grad.detach().abs().sum().item()
        for p in m_htqf.htqf_head.parameters()
        if p.grad is not None
    ]
    cs_grads = [
        p.grad.detach().abs().sum().item()
        for p in m_htqf.cs_block.parameters()
        if p.grad is not None
    ]
    assert len(head_grads) == sum(1 for p in m_htqf.htqf_head.parameters() if p.requires_grad)
    assert len(cs_grads) == sum(1 for p in m_htqf.cs_block.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in head_grads + cs_grads)
    assert sum(head_grads) > 0.0
    assert sum(cs_grads) > 0.0


def test_sprint48_capped_end_to_end_run_stage1_training_smoke(tmp_path: Path) -> None:
    """Verify end-to-end capped run_stage1_training for timexer_qr_htqf on synthetic cache."""
    torch.manual_seed(42)
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid_htqf"
    _build_synthetic_panel_cache(data_root, tickers=tickers, fold_id=1, ticker_set="dev")

    run_id = "sprint48_timexer_m1_htqf_fold1_s42"
    out_dir = tmp_path / "out"
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_htqf"])
    with open_dict(cfg):
        cfg.data.root = str(data_root)
        cfg.data.fold = 1
        cfg.data.tickers.dev = tickers
        cfg.data.text.enabled = False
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
    assert combined["val1_crossing_rate"] == pytest.approx(0.0)
    assert combined["test_raw_crossing_rate"] == pytest.approx(0.0)
    assert combined["cal_fz0"] < 0.0
    assert combined["cal_fz0_clipped_rate"] == pytest.approx(0.0)

    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["model"] == "timexer_qr_htqf"
    assert metrics_json["calibration_mode"] == "asymmetric_cqr_aci"
    assert metrics_json["calibration_score_scale_mode"] == "none"

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False
    assert all(math.isfinite(float(v)) for v in summary.metrics.values())
