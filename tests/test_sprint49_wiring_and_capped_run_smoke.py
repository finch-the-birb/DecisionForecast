"""Sprint 4.9 wiring, IQF-ResMoE config composition, optimizer param groups, exact Skew-t anchor parity, and capped run smoke tests."""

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
from scripts.run_stage1_matrix import MODEL_ALIASES, build_stage1_matrix_jobs
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
)
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import (
    IQFResidualMoEHead,
    SparseCrossSectionalBlock,
    TimeXerQR,
    _IQFExpert,
    _TiDEMarketExogenousEncoder,
)
from src.training.train import (
    _build_stage1_optimizer,
    _panel_forward,
    _unpack_panel_batch,
    build_model,
    build_stage1_loss,
    build_stage1_panel_loaders,
    build_text_encoder,
    run_stage1_training,
    train_stage1_epoch,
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


def test_sprint49_configs_matrix_specs_and_timemmd_defaults_compose(tmp_path: Path) -> None:
    """Verify timexer_qr_iqf config, all 3 Sprint 4.9 matrix specs, and *_timemmd baseline defaults."""
    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_iqf"])
    assert str(cfg.data.revin_vol_mode) == "gjr_garch_frozen"
    assert int(cfg.data.lookback_T) == 96
    assert int(cfg.data.patch_len) == 16
    assert int(cfg.data.patch_stride) == 8
    assert float(cfg.train.head_lr_mult) == pytest.approx(0.15)

    assert str(cfg.model.name) == "timexer_qr_iqf"
    assert str(cfg.model.variant) == "timexer_qr"
    assert str(cfg.model.mode) == "M1"
    assert list(cfg.model.quantiles) == pytest.approx(list(STAGE1_QUANTILES))
    assert str(cfg.model.head_type) == "iqf_resmoe"
    assert str(cfg.model.exo_embed_mode) == "tide_gate"
    assert bool(cfg.model.use_market_gate) is True
    assert int(cfg.model.tide_rank) == 8
    assert int(cfg.model.macro_exo_dim) == 7
    assert float(cfg.model.market_gate_temp) == pytest.approx(1.0)
    assert int(cfg.model.n_experts) == 4
    assert int(cfg.model.iqf_hidden) == 32
    assert int(cfg.model.router_hidden) == 32
    assert float(cfg.model.max_delta_med) == pytest.approx(0.5)
    assert float(cfg.model.max_log_inc) == pytest.approx(0.6)
    assert float(cfg.model.alpha_res) == pytest.approx(0.01)
    assert float(cfg.model.lambda_lb) == pytest.approx(0.05)
    assert bool(cfg.model.use_har_features) is True
    assert int(cfg.model.d_har) == 16
    assert bool(cfg.model.use_cross_sectional_attn) is False
    assert float(cfg.model.cs_max_attn_k) == pytest.approx(0.0)
    assert bool(cfg.model.cs_use_asset_embeddings) is True
    assert int(cfg.model.cs_max_assets) == 128
    assert bool(cfg.model.use_horizon_scale_head) is False
    assert bool(cfg.model.use_destat_conditioning) is True
    assert str(cfg.model.monotonicity_mode) == "none"
    assert bool(cfg.model.chernozhukov_sort_eval_only) is False
    assert str(cfg.model.loss.kind) == "crps_norm"

    # Verify CS asset embedding wiring when use_cross_sectional_attn=true
    cfg_cs = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_qr_iqf", "model.use_cross_sectional_attn=true"]
    )
    m_cs = build_model(cfg_cs)
    assert isinstance(m_cs, TimeXerQR)
    assert isinstance(m_cs.cs_block, SparseCrossSectionalBlock)
    assert m_cs.cs_block.use_asset_embeddings is True
    assert m_cs.cs_block.max_assets == 128

    # Verify alias + all 3 Sprint 4.9 matrix specs compose cleanly
    assert MODEL_ALIASES["timexer_qr_iqf"] == "timexer_m1_iqf_L60"
    alias_jobs = build_stage1_matrix_jobs(
        suite="ablations",
        models=["timexer_qr_iqf"],
        folds=[1],
        seeds=[42],
        ticker_set="dev",
    )
    assert len(alias_jobs) == 1
    assert alias_jobs[0].spec_name == "timexer_m1_iqf_L60"

    expected_specs = {
        "timexer_m1_iqf_L60": (60, 10, 5, True),
        "timexer_m1_iqf_L96": (96, 16, 8, True),
        "timexer_m1_iqf_L60_no_har": (60, 10, 5, False),
    }
    for spec_name, (want_seq, want_p, want_s, want_har) in expected_specs.items():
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
        assert model.seq_len == want_seq
        assert model.patch_len == want_p
        assert model.patch_stride == want_s
        assert model.n_patches == 11
        assert model.head_type == "iqf_resmoe"
        assert isinstance(model.iqf_head, IQFResidualMoEHead)
        assert model.enc_pool_proj is not None
        assert model.exo_embed_mode == "tide_gate"
        assert isinstance(model.exo_embed, _TiDEMarketExogenousEncoder)
        assert model.use_market_gate is True
        assert model.use_har_features is want_har
        assert model.iqf_head.use_har_features is want_har
        assert model.use_cross_sectional_attn is False
        assert model.cs_block is None
        assert build_text_encoder(spec_cfg) is None
        criterion = build_stage1_loss(spec_cfg)
        assert isinstance(criterion, ScaleNormalizedTrapezoidalCRPSLoss)

    # Verify omitted defaults in dlinear_qr_timemmd and patchtst_qr_timemmd
    cfg_dl_mmd = _compose_cfg(["data=fnspid_stage1", "model=dlinear_qr_timemmd"])
    m_dl_mmd = build_model(cfg_dl_mmd)
    assert isinstance(m_dl_mmd, TimeMMDLateFusionWrapper)
    assert isinstance(m_dl_mmd.backbone, DLinearQR)
    assert m_dl_mmd.backbone.individual is True

    cfg_pt_mmd = _compose_cfg(["data=fnspid_stage1", "model=patchtst_qr_timemmd"])
    m_pt_mmd = build_model(cfg_pt_mmd)
    assert isinstance(m_pt_mmd, TimeMMDLateFusionWrapper)
    assert isinstance(m_pt_mmd.backbone, PatchTSTQR)
    assert m_pt_mmd.backbone.use_instance_norm is False


def test_sprint49_decoupled_optimizer_param_groups() -> None:
    """Verify _build_stage1_optimizer splits backbone (1e-3) vs iqf_head + enc_pool_proj (1.5e-4)."""
    cfg_m1 = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_iqf"])
    model_m1 = build_model(cfg_m1)
    assert isinstance(model_m1, TimeXerQR)
    assert model_m1.iqf_head is not None
    assert model_m1.enc_pool_proj is not None

    opt_m1, n_params_m1 = _build_stage1_optimizer(cfg_m1, model_m1, None)
    assert len(opt_m1.param_groups) == 2
    assert opt_m1.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert opt_m1.param_groups[1]["lr"] == pytest.approx(1.5e-4)
    assert opt_m1.param_groups[0]["weight_decay"] == pytest.approx(1e-4)
    assert opt_m1.param_groups[1]["weight_decay"] == pytest.approx(1e-4)

    expected_head_ids = {
        id(p)
        for mod in (model_m1.iqf_head, model_m1.enc_pool_proj)
        for p in mod.parameters()
        if p.requires_grad
    }
    group0_ids = {id(p) for p in opt_m1.param_groups[0]["params"]}
    group1_ids = {id(p) for p in opt_m1.param_groups[1]["params"]}
    assert group1_ids == expected_head_ids
    assert group0_ids.isdisjoint(group1_ids)
    assert n_params_m1 == sum(p.numel() for p in model_m1.parameters() if p.requires_grad)

    # M3 multimodal variant adds text_encoder as group 2 at 5e-4 with zero duplicates
    cfg_m3 = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_iqf", "model.mode=M3"])
    model_m3 = build_model(cfg_m3)
    text_enc = build_text_encoder(cfg_m3)
    assert text_enc is not None
    opt_m3, n_params_m3 = _build_stage1_optimizer(cfg_m3, model_m3, text_enc)
    assert len(opt_m3.param_groups) == 3
    assert opt_m3.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert opt_m3.param_groups[1]["lr"] == pytest.approx(1.5e-4)
    assert opt_m3.param_groups[2]["lr"] == pytest.approx(5e-4)
    total_m3 = sum(p.numel() for p in model_m3.parameters() if p.requires_grad) + sum(
        p.numel() for p in text_enc.parameters() if p.requires_grad
    )
    assert n_params_m3 == total_m3


def test_sprint49_epoch0_skewt_anchor_parity_and_aux_loss_training(tmp_path: Path) -> None:
    """Verify exact epoch-0 Skew-t anchor parity (< 1e-6), 0% crossings, and aux loss training."""
    torch.manual_seed(42)
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid"
    _build_synthetic_panel_cache(data_root, tickers=tickers, fold_id=1, ticker_set="dev")

    cfg = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_iqf",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
        ]
    )
    with open_dict(cfg):
        cfg.data.root = str(data_root)
        cfg.data.fold = 1
        cfg.data.tickers.dev = tickers
        cfg.data.text.enabled = False
        cfg.train.ticker_set = "dev"
        cfg.train.device = "cpu"
        cfg.train.num_workers = 0
        cfg.train.batch_size = 4
        cfg.train.max_train_windows = 16
        cfg.train.max_val_windows = 8
        cfg.train.max_test_windows = 8

    train_loader, _, _, _ = build_stage1_panel_loaders(cfg)
    ds = train_loader.dataset
    assert isinstance(ds, SynchronizedPanelDataset)
    assert ds.revin_vol_mode == "gjr_garch_frozen"
    assert ds.quantiles == STAGE1_QUANTILES
    assert ds.anchor_panel is not None
    assert ds.anchor_panel.anchor_gjr_mu is not None
    assert ds.anchor_panel.anchor_z_q is not None

    model = build_model(cfg)
    assert isinstance(model, TimeXerQR)
    assert model.iqf_head is not None

    batch = next(iter(train_loader))
    for key in ("anchor_gjr_mu", "anchor_gjr_sigma", "anchor_z_q", "gjr_cum_sigma", "revin_sigma"):
        assert key in batch
        assert torch.isfinite(batch[key]).all()

    # Verify causal GJR(1,1) filter synchronization across revin_sigma, gjr_cum_sigma, anchor_gjr_sigma
    torch.testing.assert_close(
        batch["gjr_cum_sigma"],
        batch["anchor_gjr_sigma"].clamp_min(ds.std_floor),
        atol=1e-7,
        rtol=0.0,
    )
    torch.testing.assert_close(
        batch["revin_sigma"],
        batch["anchor_gjr_sigma"][..., 0].clamp_min(ds.std_floor),
        atol=1e-7,
        rtol=0.0,
    )

    unpacked = _unpack_panel_batch(batch, None, torch.device("cpu"))
    assert unpacked.anchor_gjr_mu is not None
    assert unpacked.anchor_gjr_sigma is not None
    assert unpacked.anchor_z_q is not None

    expected_q0 = (
        unpacked.anchor_gjr_mu.unsqueeze(-1)
        + unpacked.anchor_gjr_sigma.clamp_min(1e-6).unsqueeze(-1)
        * unpacked.anchor_z_q.unsqueeze(-2)
    )
    if bool((expected_q0[..., 1:] < expected_q0[..., :-1]).any()):
        expected_q0 = torch.sort(expected_q0, dim=-1).values

    for is_train in (False, True):
        model.train(is_train)
        with torch.no_grad():
            preds_0 = _panel_forward(model, unpacked)
        max_diff = float((preds_0 - expected_q0).abs().max().item())
        assert max_diff < 1e-6, f"Epoch-0 Skew-t anchor mismatch (train={is_train}): {max_diff}"
        assert torch.all(preds_0[..., :-1] <= preds_0[..., 1:])
        assert float(non_crossing_penalty_general(preds_0)) == 0.0

    # Verify train_stage1_epoch includes l_aux_res / l_aux_lb and updates IQF experts
    criterion = build_stage1_loss(cfg)
    optimizer, _ = _build_stage1_optimizer(cfg, model, None)
    epoch1 = train_stage1_epoch(
        model, None, train_loader, optimizer, criterion, torch.device("cpu")
    )
    epoch2 = train_stage1_epoch(
        model, None, train_loader, optimizer, criterion, torch.device("cpu")
    )
    for stats in (epoch1, epoch2):
        assert all(math.isfinite(v) for v in stats.values())
        assert stats["crossing_rate"] == pytest.approx(0.0)
        assert "l_aux_res" in stats and "l_aux_lb" in stats
        assert stats["l_aux_lb"] >= 0.0
    assert epoch2["l_aux_res"] > 0.0

    expert_out_norms = [
        float(exp.fc_out.weight.detach().abs().max().item())
        for exp in model.iqf_head.experts
        if isinstance(exp, _IQFExpert)
    ]
    assert len(expert_out_norms) == model.n_experts
    assert max(expert_out_norms) > 0.0


def test_sprint49_capped_end_to_end_run_stage1_training_smoke(tmp_path: Path) -> None:
    """Verify end-to-end capped run_stage1_training for timexer_m1_iqf_L60 on synthetic cache."""
    torch.manual_seed(42)
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid_iqf"
    _build_synthetic_panel_cache(data_root, tickers=tickers, fold_id=1, ticker_set="dev")

    run_id = "sprint49_timexer_m1_iqf_L60_fold1_s42"
    out_dir = tmp_path / "out"
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_iqf",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
        ]
    )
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

    # Verify saved best checkpoint has non-zero expert updates after training
    best_ckpt = torch.load(
        out_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True
    )
    state_dict = best_ckpt["model"]
    expert_max = max(
        float(state_dict[f"iqf_head.experts.{k}.fc_out.weight"].abs().max().item())
        for k in range(int(cfg.model.n_experts))
    )
    assert expert_max > 0.0

    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["model"] == "timexer_qr_iqf"
    assert metrics_json["calibration_mode"] == "asymmetric_cqr_aci"
    assert metrics_json["calibration_score_scale_mode"] == "none"

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False
    assert all(math.isfinite(float(v)) for v in summary.metrics.values())
