"""Sprint 4.13 smoke tests for multiscale TimeXer-QR training wiring, optimizer groups, Hawkes carryover telemetry, and matrix specs."""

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
from scripts.run_stage1_matrix import SPECS_BY_NAME
from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.models.text_mil import GatedAttentionMILTextEncoder
from src.models.timexer_qr import (
    MultiScaleDirectLinearHead,
    MultiScaleLowRankMoEHead,
    TimeXerQR,
)
from src.training.train import (
    _build_stage1_optimizer,
    build_model,
    build_stage1_loss,
    build_text_encoder,
    make_panel_loader,
    run_stage1_training,
    train_stage1_epoch,
)
from src.utils.seed import set_seed

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _make_synthetic_panel_loaders(
    *,
    seed: int = 413,
    n_dates: int = 240,
    n_tickers: int = 3,
    lookback: int = 120,
    horizon: int = 10,
    batch_size: int = 4,
    with_monday_weekend_text: bool = False,
) -> tuple[Any, Any, Any, Any, IndexedTextBagStore | None]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-06-01", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    sigma_true = 0.015
    rets = rng.normal(0.0, sigma_true, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))

    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = sigma_true
    endo_panel[..., 2] = sigma_true
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)

    store: IndexedTextBagStore | None = None
    if with_monday_weekend_text:
        max_items = 2
        bag_embs = rng.normal(0.0, 0.25, size=(n_dates, n_tickers, max_items, 768)).astype(
            np.float32
        )
        bag_mask = np.zeros((n_dates, n_tickers, max_items), dtype=bool)
        msg_count = np.zeros((n_dates, n_tickers), dtype=np.int64)
        bag_age_hours = np.zeros((n_dates, n_tickers, max_items), dtype=np.float32)
        bag_is_offhours = np.zeros((n_dates, n_tickers, max_items), dtype=np.float32)

        # Populate Monday trading sessions with FNSPID 00:00 UTC ages {20h Monday, 68h Saturday} & offhours == 1.0
        monday_mask = dates.dayofweek == 0
        for d_idx in np.flatnonzero(monday_mask):
            bag_mask[d_idx, :, :] = True
            msg_count[d_idx, :] = 2
            bag_age_hours[d_idx, :, 0] = 68.0
            bag_age_hours[d_idx, :, 1] = 20.0
            bag_is_offhours[d_idx, :, :] = 1.0

        store = IndexedTextBagStore.from_dense_arrays(
            bag_embs,
            bag_mask,
            msg_count,
            bag_age_hours=bag_age_hours,
            bag_is_offhours=bag_is_offhours,
            storage_dtype="float32",
        )

    def _make_ds(indices: np.ndarray) -> SynchronizedPanelDataset:
        kwargs: dict[str, Any] = {
            "calendar": dates,
            "tickers": tickers,
            "endo_panel": endo_panel,
            "exo_panel": exo_panel,
            "close_panel": close_panel,
            "is_tradable_panel": is_tradable,
            "sample_indices": indices,
            "lookback": lookback,
            "horizon": horizon,
            "revin_vol_mode": "gjr_ewma",
            "zero_drift_denorm": True,
            "har_mode": "stationary_log_ratio",
        }
        if store is not None:
            kwargs["text_bag_mode"] = "indexed"
            kwargs["text_bag_store"] = store
        return SynchronizedPanelDataset(**kwargs)

    t0 = max(lookback, 120)
    train_loader = make_panel_loader(
        _make_ds(np.arange(t0, t0 + 12, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val1_loader = make_panel_loader(
        _make_ds(np.arange(t0 + 16, t0 + 32, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val2_loader = make_panel_loader(
        _make_ds(np.arange(t0 + 32, t0 + 48, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = make_panel_loader(
        _make_ds(np.arange(t0 + 48, t0 + 60, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val1_loader, val2_loader, test_loader, store


def test_sprint413_optimizer_head_lr_mult_grouping_and_aux_loss_wiring() -> None:
    """Verify decoupled head_lr_mult optimizer groups and aux-loss/cache clearing on multiscale heads."""
    # 1) timexer_qr_m1_1_ms with HAR enabled -> multiscale_linear_head, horizon_scale_head, linear_har_proj get lr * head_lr_mult
    cfg_lin_ms = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_1_scalehead_ms_har"].overrides]
    )
    m_lin_ms = build_model(cfg_lin_ms)
    assert isinstance(m_lin_ms, TimeXerQR)
    assert m_lin_ms.head_type == "multiscale_linear"
    assert m_lin_ms.scale_lengths == (20, 60, 120)
    assert m_lin_ms.lambda_lb == pytest.approx(0.01)
    assert isinstance(m_lin_ms.multiscale_linear_head, MultiScaleDirectLinearHead)
    assert m_lin_ms.horizon_scale_head is not None
    assert m_lin_ms.linear_har_proj is not None
    assert m_lin_ms.enc_pool_proj is not None
    assert isinstance(m_lin_ms.scale_emb, torch.nn.Parameter)

    opt_lin, _ = _build_stage1_optimizer(cfg_lin_ms, m_lin_ms, None)
    assert len(opt_lin.param_groups) == 2
    base_lr_lin = float(cfg_lin_ms.train.lr)
    mult_lin = float(cfg_lin_ms.train.head_lr_mult)
    assert opt_lin.param_groups[0]["lr"] == pytest.approx(base_lr_lin)
    assert opt_lin.param_groups[1]["lr"] == pytest.approx(base_lr_lin * mult_lin)

    backbone_ids_lin = {id(p) for p in opt_lin.param_groups[0]["params"]}
    head_ids_lin = {id(p) for p in opt_lin.param_groups[1]["params"]}
    for submod in (
        m_lin_ms.multiscale_linear_head,
        m_lin_ms.horizon_scale_head,
        m_lin_ms.linear_har_proj,
    ):
        assert submod is not None
        for p in submod.parameters():
            if p.requires_grad:
                assert id(p) in head_ids_lin
                assert id(p) not in backbone_ids_lin

    for bb_mod in (m_lin_ms.patch_proj, m_lin_ms.layers, m_lin_ms.exo_embed, m_lin_ms.enc_pool_proj):
        assert bb_mod is not None
        for p in bb_mod.parameters():
            if p.requires_grad:
                assert id(p) in backbone_ids_lin

    # 2) timexer_qr_lowrank_ms -> multiscale_lowrank_head & enc_pool_proj get lr * head_lr_mult
    cfg_lr_ms = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_lowrank_ms_no_har"].overrides]
    )
    m_lr_ms = build_model(cfg_lr_ms)
    assert isinstance(m_lr_ms, TimeXerQR)
    assert m_lr_ms.head_type == "multiscale_lowrank_resmoe"
    assert m_lr_ms.scale_lengths == (20, 60, 120)
    assert m_lr_ms.alpha_res == pytest.approx(0.25)
    assert m_lr_ms.lambda_lb == pytest.approx(0.01)
    assert isinstance(m_lr_ms.multiscale_lowrank_head, MultiScaleLowRankMoEHead)
    assert m_lr_ms.enc_pool_proj is not None

    opt_lr, _ = _build_stage1_optimizer(cfg_lr_ms, m_lr_ms, None)
    assert len(opt_lr.param_groups) == 2
    base_lr_res = float(cfg_lr_ms.train.lr)
    mult_res = float(cfg_lr_ms.train.head_lr_mult)
    assert opt_lr.param_groups[0]["lr"] == pytest.approx(base_lr_res)
    assert opt_lr.param_groups[1]["lr"] == pytest.approx(base_lr_res * mult_res)

    backbone_ids_res = {id(p) for p in opt_lr.param_groups[0]["params"]}
    head_ids_res = {id(p) for p in opt_lr.param_groups[1]["params"]}
    for submod in (m_lr_ms.multiscale_lowrank_head, m_lr_ms.enc_pool_proj):
        assert submod is not None
        for p in submod.parameters():
            if p.requires_grad:
                assert id(p) in head_ids_res
                assert id(p) not in backbone_ids_res

    for bb_mod in (m_lr_ms.patch_proj, m_lr_ms.layers, m_lr_ms.exo_embed):
        assert bb_mod is not None
        for p in bb_mod.parameters():
            if p.requires_grad:
                assert id(p) in backbone_ids_res

    # 3) Verify train_stage1_epoch computes aux loss (l_aux_lb > 0) and clears aux cache on both heads
    train_loader, _, _, _, _ = _make_synthetic_panel_loaders(
        seed=4130, lookback=120, batch_size=2
    )
    for cfg_cur, model_cur in ((cfg_lin_ms, m_lin_ms), (cfg_lr_ms, m_lr_ms)):
        set_seed(42)
        crit_cur = build_stage1_loss(cfg_cur)
        opt_cur, _ = _build_stage1_optimizer(cfg_cur, model_cur, None)
        ep_stats = train_stage1_epoch(
            model_cur, None, train_loader, opt_cur, crit_cur, torch.device("cpu")
        )
        assert all(math.isfinite(v) for v in ep_stats.values())
        assert ep_stats["l_aux_lb"] > 0.0
        assert ep_stats["grad_norm_backbone_step0"] > 0.0
        if model_cur.multiscale_linear_head is not None:
            assert model_cur.multiscale_linear_head._last_pi is None
        if model_cur.multiscale_lowrank_head is not None:
            assert model_cur.multiscale_lowrank_head._last_pi is None
            assert model_cur.multiscale_lowrank_head._last_r_eff is None


def test_sprint413_capped_run_timexer_qr_lowrank_ms_smoke(tmp_path: Path) -> None:
    """Verify 2-epoch synthetic run_stage1_training for timexer_qr_lowrank_ms (L=120, P=10, S=5, scales=[20,60,120])."""
    train_loader, val1_loader, val2_loader, test_loader, _ = _make_synthetic_panel_loaders(
        seed=4131, lookback=120, batch_size=4
    )
    run_id = "sprint413_lowrank_ms_smoke"
    out_dir = tmp_path / run_id
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_lowrank_ms_no_har"].overrides]
    )
    with open_dict(cfg):
        cfg.train.seed = 42
        cfg.train.epochs = 2
        cfg.train.batch_size = 4
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg.paths.runs_dir = str(runs_dir)
        cfg.experiment.run_id = run_id

    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in combined.values())
    assert combined["best_epoch"] >= 0.0
    assert combined["epochs_trained"] == pytest.approx(2.0)

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False

    s_metrics = raw_summary["metrics"]
    for req_key in (
        "pi_mean_scale_20",
        "pi_mean_scale_60",
        "pi_mean_scale_120",
        "pi_std_scale_20",
        "pi_std_scale_60",
        "pi_std_scale_120",
        "router_entropy",
        "r_eff_l2",
        "fc_out_bias_norm",
    ):
        assert req_key in s_metrics, f"Missing {req_key} in summary.json metrics"
        assert math.isfinite(float(s_metrics[req_key]))

    assert float(s_metrics["fc_out_bias_norm"]) == pytest.approx(0.0, abs=1e-12)
    pi_sum = (
        float(s_metrics["pi_mean_scale_20"])
        + float(s_metrics["pi_mean_scale_60"])
        + float(s_metrics["pi_mean_scale_120"])
    )
    assert pi_sum == pytest.approx(1.0, abs=1e-5)


def test_sprint413_capped_run_timexer_qr_m1_1_ms_and_epoch0_guard_smoke(tmp_path: Path) -> None:
    """Verify 2-epoch run_stage1_training & allow_epoch0_checkpoint=False guard on timexer_qr_m1_1_ms."""
    train_loader, val1_loader, val2_loader, test_loader, _ = _make_synthetic_panel_loaders(
        seed=412, lookback=120, batch_size=4
    )
    runs_dir = tmp_path / "runs"

    # (1) Normal 2-epoch run on timexer_m1_1_scalehead_ms
    run_id = "sprint413_m1_1_ms_smoke"
    out_dir = tmp_path / run_id
    cfg = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_1_scalehead_ms"].overrides]
    )
    with open_dict(cfg):
        cfg.train.seed = 42
        cfg.train.epochs = 2
        cfg.train.batch_size = 4
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg.paths.runs_dir = str(runs_dir)
        cfg.experiment.run_id = run_id

    assert cfg.train.get("allow_epoch0_checkpoint", None) is None
    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in combined.values())
    assert combined["best_epoch"] >= 1.0
    assert combined["cal_fz0"] < 0.0
    assert combined["cal_fz0_clipped_rate"] == pytest.approx(0.0)
    assert combined["val1_crossing_rate"] == pytest.approx(0.0)

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False

    s_metrics = raw_summary["metrics"]
    assert float(s_metrics["best_epoch"]) >= 1.0
    assert float(s_metrics["cal_fz0"]) < 0.0
    assert float(s_metrics["cal_fz0_clipped_rate"]) == pytest.approx(0.0)
    for req_key in ("pi_mean_scale_20", "pi_mean_scale_60", "pi_mean_scale_120", "router_entropy"):
        assert req_key in s_metrics
        assert math.isfinite(float(s_metrics[req_key]))
    pi_sum = (
        float(s_metrics["pi_mean_scale_20"])
        + float(s_metrics["pi_mean_scale_60"])
        + float(s_metrics["pi_mean_scale_120"])
    )
    assert pi_sum == pytest.approx(1.0, abs=1e-5)

    # (2) Destructive step size (lr=0.5) proves allow_epoch0_checkpoint=False is strictly enforced
    guard_id = "sprint413_m1_1_ms_ep0_guard"
    guard_out = tmp_path / guard_id
    cfg_guard = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_1_scalehead_ms"].overrides]
    )
    with open_dict(cfg_guard):
        cfg_guard.train.seed = 42
        cfg_guard.train.epochs = 1
        cfg_guard.train.lr = 0.5
        cfg_guard.train.head_lr_mult = 1.0
        cfg_guard.train.grad_clip = 100.0
        cfg_guard.train.scheduler.kind = "none"
        cfg_guard.train.batch_size = 4
        cfg_guard.train.num_workers = 0
        cfg_guard.train.device = "cpu"
        cfg_guard.train.mlflow.enabled = False
        cfg_guard.paths.output_dir = str(guard_out)
        cfg_guard.paths.checkpoint_dir = str(guard_out / "checkpoints")
        cfg_guard.paths.runs_dir = str(runs_dir)
        cfg_guard.experiment.run_id = guard_id

    guard_metrics = run_stage1_training(
        cfg_guard,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert guard_metrics["val1_crps_norm"] > guard_metrics["epoch_0_val1_crps_norm"]
    assert guard_metrics["best_epoch"] >= 1.0


def test_sprint413_capped_run_timexer_m3_lowrank_l20_hawkes_carryover_smoke(
    tmp_path: Path,
) -> None:
    """Verify 2-epoch run_stage1_training for timexer_m3_lowrank_L20_hawkes records carryover Hawkes diagnostics."""
    train_loader, val1_loader, val2_loader, test_loader, store = _make_synthetic_panel_loaders(
        seed=4133,
        lookback=20,
        batch_size=4,
        with_monday_weekend_text=True,
    )
    assert store is not None
    assert set(np.unique(store.slot_age_hours.numpy()).tolist()) == {20.0, 68.0}
    assert float(store.slot_is_offhours.min().item()) == pytest.approx(1.0)

    run_id = "sprint413_m3_lowrank_l20_hawkes_smoke"
    out_dir = tmp_path / run_id
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m3_lowrank_L20_hawkes"].overrides]
    )
    with open_dict(cfg):
        cfg.train.seed = 42
        cfg.train.epochs = 2
        cfg.train.batch_size = 4
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg.paths.runs_dir = str(runs_dir)
        cfg.experiment.run_id = run_id

    t_enc = build_text_encoder(cfg)
    assert isinstance(t_enc, GatedAttentionMILTextEncoder)
    assert t_enc.use_temporal_decay is True
    assert t_enc.alpha_age_init == pytest.approx(-1.5)
    assert t_enc.carryover_threshold_hours == pytest.approx(24.0)

    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
        text_bag_store=store,
    )
    assert all(math.isfinite(v) for v in combined.values())

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False

    s_metrics = raw_summary["metrics"]
    for req_key in (
        "text_hawkes_alpha",
        "text_hawkes_beta_carryover",
        "text_hawkes_beta_offhours",
        "text_carryover_share",
    ):
        assert req_key in s_metrics, f"Missing {req_key} in summary.json metrics"
        assert math.isfinite(float(s_metrics[req_key]))

    assert float(s_metrics["text_hawkes_alpha"]) > 0.0
    assert float(s_metrics["text_carryover_share"]) > 0.0
    assert float(s_metrics["text_carryover_share"]) == pytest.approx(0.5, abs=1e-5)
