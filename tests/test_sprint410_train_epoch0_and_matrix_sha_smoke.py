"""Sprint 4.10 smoke tests for Epoch-0 checkpointing, LowRank-ResMoE wiring, telemetry, and git_sha purity."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import scripts.run_stage1_matrix as matrix_mod
from scripts.compare_runs import (
    RunSummary,
    build_seed_aggregated_table,
    load_run_summary,
)
from scripts.run_stage1_matrix import (
    MODEL_ALIASES,
    build_stage1_matrix_jobs,
    is_run_completed,
    partition_resume_jobs,
)
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_stage1_panel_arrays,
    load_stage1_panel_cache,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
)
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    iTransformerQR,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
)
from src.models.timexer_qr import (
    LowRankResidualMoEHead,
    TimeXerQR,
    _TiDEMarketExogenousEncoder,
)
from src.training.train import (
    _build_stage1_optimizer,
    build_model,
    build_stage1_loss,
    build_stage1_panel_loaders,
    build_text_encoder,
    evaluate_stage1_panel,
    make_panel_loader,
    run_stage1_training,
)
from src.utils.seed import set_seed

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
    inject_nontradable_exo_outliers: bool = False,
) -> Path:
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
    if inject_nontradable_exo_outliers:
        is_tradable = panel["is_tradable_panel"].copy()
        exo_panel = panel["exo_panel"].copy()
        is_tradable[:40, -1] = False
        exo_panel[:40, -1, :] = 1.0e7
        panel["is_tradable_panel"] = is_tradable
        panel["exo_panel"] = exo_panel
    cache_path = stage1_panel_cache_path(data_root, ticker_set, fold_id)
    return save_stage1_panel_cache(cache_path, panel)


def test_sprint410_configs_builders_optimizer_and_matrix_specs(tmp_path: Path) -> None:
    """Verify timexer_qr_lowrank config, baseline variate/horizon flags, decoupled optimizer, and 3 specs."""
    cfg = _compose_cfg(["data=fnspid_stage1", "model=timexer_qr_lowrank"])
    assert str(cfg.data.har_mode) == "stationary_log_ratio"
    assert str(cfg.train.val_metric) == "crps"
    assert str(cfg.train.calibration.score_scale_mode) == "none"
    assert str(cfg.train.calibration.tail_mode) == "flat"

    assert str(cfg.model.name) == "timexer_qr_lowrank"
    assert str(cfg.model.variant) == "timexer_qr"
    assert str(cfg.model.mode) == "M1"
    assert list(cfg.model.quantiles) == pytest.approx(list(STAGE1_QUANTILES))
    assert str(cfg.model.head_type) == "lowrank_resmoe"
    assert str(cfg.model.exo_embed_mode) == "tide_gate"
    assert bool(cfg.model.use_market_gate) is True
    assert bool(cfg.model.exo_use_variate_emb) is True
    assert int(cfg.model.lowrank_modes) == 3
    assert float(cfg.model.lowrank_init_std) == pytest.approx(0.001)
    assert float(cfg.model.alpha_res) == pytest.approx(0.25)
    assert float(cfg.model.beta_smooth) == pytest.approx(0.05)
    assert float(cfg.model.lambda_lb) == pytest.approx(0.05)
    assert str(cfg.model.loss.kind) == "crps_norm"
    assert float(cfg.model.loss.tail_weight) == pytest.approx(0.0)

    model = build_model(cfg)
    assert isinstance(model, TimeXerQR)
    assert isinstance(model.lowrank_head, LowRankResidualMoEHead)
    assert isinstance(model.exo_embed, _TiDEMarketExogenousEncoder)
    assert model.exo_embed.use_variate_emb is True
    assert model.exo_embed.variate_id_emb is not None
    assert model.enc_pool_proj is not None

    # Decoupled optimizer includes lowrank_head + enc_pool_proj in head_lr_mult group
    opt, n_params = _build_stage1_optimizer(cfg, model, None)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert opt.param_groups[1]["lr"] == pytest.approx(1.5e-4)
    expected_head_ids = {
        id(p)
        for mod in (model.lowrank_head, model.enc_pool_proj)
        for p in mod.parameters()
        if p.requires_grad
    }
    assert {id(p) for p in opt.param_groups[1]["params"]} == expected_head_ids
    assert n_params == sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Verify iTransformer variate embedding and DLinear/PatchTST per_horizon_channel_agg forwarding
    cfg_it = _compose_cfg(["data=fnspid_stage1", "model=itransformer_qr"])
    assert bool(cfg_it.model.use_variate_emb) is True
    m_it = build_model(cfg_it)
    assert isinstance(m_it, iTransformerQR)
    assert m_it.use_variate_emb is True
    assert m_it.variate_id_emb is not None

    for model_cfg_name, backbone_cls in (
        ("dlinear_qr", DLinearQR),
        ("patchtst_qr", PatchTSTQR),
        ("dlinear_qr_timemmd", DLinearQR),
        ("patchtst_qr_timemmd", PatchTSTQR),
    ):
        cfg_agg = _compose_cfg(
            ["data=fnspid_stage1", f"model={model_cfg_name}", "+model.per_horizon_channel_agg=true"]
        )
        m_agg = build_model(cfg_agg)
        target_mod = m_agg.backbone if isinstance(m_agg, TimeMMDLateFusionWrapper) else m_agg
        assert isinstance(target_mod, backbone_cls)
        assert target_mod.per_horizon_channel_agg is True

    # Verify MODEL_ALIASES and all 3 Sprint 4.10 matrix specs
    assert MODEL_ALIASES["timexer_qr_lowrank"] == "timexer_m1_lowrank_L60"
    expected_specs = {
        "timexer_m1_lowrank_L60": (60, 10, 5, True),
        "timexer_m1_lowrank_L96": (96, 16, 8, True),
        "timexer_m1_lowrank_L60_no_har": (60, 10, 5, False),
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
        assert str(spec_cfg.train.val_metric) == "crps_norm"
        assert str(spec_cfg.train.calibration.score_scale_mode) == "sigma"
        assert str(spec_cfg.train.calibration.tail_mode) == "proportional"
        assert str(spec_cfg.data.har_mode) == "stationary_log_ratio"

        m_spec = build_model(spec_cfg)
        assert isinstance(m_spec, TimeXerQR)
        assert m_spec.seq_len == want_seq
        assert m_spec.patch_len == want_p
        assert m_spec.patch_stride == want_s
        assert m_spec.head_type == "lowrank_resmoe"
        assert m_spec.use_har_features is want_har
        assert build_text_encoder(spec_cfg) is None
        assert isinstance(build_stage1_loss(spec_cfg), ScaleNormalizedTrapezoidalCRPSLoss)


def test_epoch0_checkpointing_preserves_anchor_when_large_lr_degrades(tmp_path: Path) -> None:
    """Verify Epoch-0 checkpoint is saved and restored when Epoch 1+ degrades Val-1 under huge LR."""
    rng = np.random.default_rng(101)
    n_dates, n_tickers, lookback, horizon = 130, 3, 60, 10
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    sigma_true = 0.012
    rets = rng.normal(0.0, sigma_true, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))
    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = sigma_true
    endo_panel[..., 2] = sigma_true
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)

    def _make_ds(indices: np.ndarray) -> SynchronizedPanelDataset:
        return SynchronizedPanelDataset(
            calendar=dates,
            tickers=tickers,
            endo_panel=endo_panel,
            exo_panel=exo_panel,
            close_panel=close_panel,
            is_tradable_panel=is_tradable,
            sample_indices=indices,
            lookback=lookback,
            horizon=horizon,
            har_mode="stationary_log_ratio",
        )

    train_loader = make_panel_loader(
        _make_ds(np.arange(60, 72, dtype=np.int64)), batch_size=4, shuffle=False, num_workers=0
    )
    val1_loader = make_panel_loader(
        _make_ds(np.arange(76, 92, dtype=np.int64)), batch_size=4, shuffle=False, num_workers=0
    )
    val2_loader = make_panel_loader(
        _make_ds(np.arange(92, 108, dtype=np.int64)), batch_size=4, shuffle=False, num_workers=0
    )
    test_loader = make_panel_loader(
        _make_ds(np.arange(108, 118, dtype=np.int64)), batch_size=4, shuffle=False, num_workers=0
    )

    cfg = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_lowrank",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.lowrank_init_std=0.0",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ]
    )
    with open_dict(cfg):
        cfg.train.seed = 42
        cfg.train.epochs = 2
        cfg.train.lr = 0.5
        cfg.train.head_lr_mult = 1.0
        cfg.train.grad_clip = 100.0
        cfg.train.scheduler.kind = "none"
        cfg.train.batch_size = 4
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.paths.output_dir = str(tmp_path / "out_ep0")
        cfg.paths.checkpoint_dir = str(tmp_path / "out_ep0" / "checkpoints")
        cfg.paths.runs_dir = str(tmp_path / "runs")
        cfg.experiment.run_id = "epoch0_guard_on"

    # Compute exact Epoch-0 reference predictions and weights prior to any gradient step
    set_seed(42)
    ref_model = build_model(cfg)
    ref_criterion = build_stage1_loss(cfg)
    ref_state = {k: v.clone() for k, v in ref_model.state_dict().items()}
    _, ref_test_tensors = evaluate_stage1_panel(
        ref_model,
        None,
        test_loader,
        ref_criterion,
        torch.device("cpu"),
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        return_tensors=True,
    )

    metrics = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert metrics["best_epoch"] == pytest.approx(0.0)
    assert metrics["epochs_trained"] == pytest.approx(2.0)
    assert metrics["val1_crps_norm"] == pytest.approx(metrics["epoch_0_val1_crps_norm"])

    best_ckpt = torch.load(
        tmp_path / "out_ep0" / "checkpoints" / "best.pt",
        map_location="cpu",
        weights_only=True,
    )
    for k, v_ref in ref_state.items():
        torch.testing.assert_close(best_ckpt["model"][k], v_ref, atol=0.0, rtol=0.0)

    saved_test = torch.load(
        tmp_path / "out_ep0" / "test_predictions.pt",
        map_location="cpu",
        weights_only=True,
    )
    torch.testing.assert_close(saved_test["preds"], ref_test_tensors["preds"], atol=1e-7, rtol=0.0)

    # Confirm disabling allow_epoch0_checkpoint selects degraded Epoch >= 1 instead
    with open_dict(cfg):
        cfg.train.allow_epoch0_checkpoint = False
        cfg.paths.output_dir = str(tmp_path / "out_no_ep0")
        cfg.paths.checkpoint_dir = str(tmp_path / "out_no_ep0" / "checkpoints")
        cfg.experiment.run_id = "epoch0_guard_off"

    metrics_no_ep0 = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert metrics_no_ep0["best_epoch"] >= 1.0
    assert metrics_no_ep0["val1_crps_norm"] > metrics["val1_crps_norm"]


def test_sprint410_capped_end_to_end_timexer_m1_lowrank_l60(tmp_path: Path) -> None:
    """Verify end-to-end capped run of timexer_m1_lowrank_L60 with stationary HAR, 3D sigma CQR, and telemetry."""
    torch.manual_seed(42)
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid_lowrank"
    cache_path = _build_synthetic_panel_cache(
        data_root,
        tickers=tickers,
        fold_id=1,
        ticker_set="dev",
        inject_nontradable_exo_outliers=True,
    )
    assert cache_path.is_file()
    cached = load_stage1_panel_cache(cache_path)
    assert not bool(cached["is_tradable_panel"][:40, -1].any())

    run_id = "sprint410_timexer_m1_lowrank_L60_fold1_s42"
    out_dir = tmp_path / "out"
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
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
    ds_train = train_loader.dataset
    assert isinstance(ds_train, SynchronizedPanelDataset)
    assert ds_train.har_mode == "stationary_log_ratio"
    # Non-tradable 1e7 outliers in train rows were excluded from RobustExoScaler.fit
    tradable_exo = ds_train.exo_panel[40:120, 0, :]
    assert float(np.std(tradable_exo)) > 0.05

    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )

    assert all(math.isfinite(v) for v in combined.values())
    assert combined["grad_norm_backbone_step0"] > 0.0
    assert combined["fc_out_bias_norm"] == pytest.approx(0.0)
    assert combined["val1_crossing_rate"] == pytest.approx(0.0)
    assert combined["test_raw_crossing_rate"] == pytest.approx(0.0)
    assert combined["cal_fz0"] < 0.0
    assert combined["cal_fz0_clipped_rate"] == pytest.approx(0.0)
    assert combined["epochs_trained"] == pytest.approx(2.0)
    assert combined["best_epoch"] in (0.0, 1.0, 2.0)

    val2_bundle = torch.load(out_dir / "val2_predictions.pt", map_location="cpu", weights_only=True)
    test_bundle = torch.load(out_dir / "test_predictions.pt", map_location="cpu", weights_only=True)
    for bundle in (val2_bundle, test_bundle):
        assert "sigma_panel" in bundle
        assert "sigma" in bundle
        assert bundle["sigma_panel"].shape == (32, len(tickers), 10)
        assert bundle["sigma_panel"].dtype == torch.float32
        assert torch.isfinite(bundle["sigma_panel"]).all()
        assert bundle["sigma"].shape == (32,)

    summary_path = runs_dir / run_id / "summary.json"
    summary = load_run_summary(summary_path)
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary.status_label == "OK"
    assert raw_summary["nan_detected"] is False

    required_telemetry = (
        "best_epoch",
        "epochs_trained",
        "epoch_0_val1_crps",
        "epoch_0_val1_crps_norm",
        "val1_crps_norm",
        "test_raw_crps_norm",
        "grad_norm_backbone_step0",
        "r_eff_mean_abs",
        "r_eff_l2",
        "fc_out_bias_norm",
        "router_entropy",
        "pi_mean_expert_0",
        "pi_mean_expert_1",
        "pi_mean_expert_2",
        "pi_mean_expert_3",
    )
    for key in required_telemetry:
        assert key in summary.metrics, f"Missing telemetry key {key!r} in summary.json"
        assert math.isfinite(float(summary.metrics[key]))


def test_git_sha_purity_guard_and_compare_runs_mixed_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run_stage1_matrix rejects stale git_sha summaries unless --allow-mixed-sha and compare_runs flags MIXED."""
    runs_dir = tmp_path / "runs"
    outputs_root = tmp_path / "outputs"
    jobs = build_stage1_matrix_jobs(
        suite="ablations",
        models=["timexer_m1_lowrank_L60"],
        folds=[1],
        seeds=[42, 123],
        ticker_set="dev",
        data_root=tmp_path / "fnspid",
        runs_dir=runs_dir,
        outputs_root=outputs_root,
    )
    assert len(jobs) == 2
    job_s42, job_s123 = jobs

    def _write(job_summary: Path, run_id: str, sha: str) -> None:
        job_summary.parent.mkdir(parents=True, exist_ok=True)
        job_summary.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "git_sha": sha,
                    "status": "ok",
                    "nan_detected": False,
                    "metrics": {"val1_crps_norm": 0.55},
                }
            ),
            encoding="utf-8",
        )

    _write(job_s42.summary_path, job_s42.run_id, "2900c37")
    _write(job_s123.summary_path, job_s123.run_id, "5a5a058")

    # Unit checks on is_run_completed and partition_resume_jobs
    assert is_run_completed(job_s42.summary_path) is True
    assert is_run_completed(job_s42.summary_path, expected_git_sha="5a5a058") is False
    assert is_run_completed(job_s42.summary_path, expected_git_sha="5a5a058", allow_mixed_sha=True) is True
    assert is_run_completed(job_s123.summary_path, expected_git_sha="5a5a058") is True
    assert is_run_completed(job_s123.summary_path, expected_git_sha="5a5a0589abcd") is True

    unknown_path = tmp_path / "unknown_summary.json"
    _write(unknown_path, "unknown_run", "unknown")
    assert is_run_completed(unknown_path, expected_git_sha="5a5a058") is False

    pending_strict, skipped_strict = partition_resume_jobs(jobs, expected_git_sha="5a5a058")
    assert [j.run_id for j in pending_strict] == [job_s42.run_id]
    assert [j.run_id for j in skipped_strict] == [job_s123.run_id]

    pending_mixed, skipped_mixed = partition_resume_jobs(
        jobs, expected_git_sha="5a5a058", allow_mixed_sha=True
    )
    assert pending_mixed == []
    assert len(skipped_mixed) == 2

    # End-to-end CLI verification on run_stage1_matrix.main
    monkeypatch.setattr(matrix_mod, "get_git_sha", lambda: "5a5a058")
    executed_run_ids: list[str] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        rid = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("+experiment.run_id="))
        executed_run_ids.append(rid)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(matrix_mod.subprocess, "run", _fake_run)

    base_cli = [
        "--suite",
        "ablations",
        "--models",
        "timexer_m1_lowrank_L60",
        "--folds",
        "1",
        "--seeds",
        "42,123",
        "--ticker-set",
        "dev",
        "--data-root",
        str(tmp_path / "fnspid"),
        "--runs-dir",
        str(runs_dir),
        "--outputs-root",
        str(outputs_root),
        "--execute",
    ]
    # With --allow-mixed-sha, both s42 (2900c37) and s123 (5a5a058) are skipped
    rc_mixed = matrix_mod.main([*base_cli, "--allow-mixed-sha"])
    assert rc_mixed == 0
    assert executed_run_ids == []

    # Without --allow-mixed-sha (default), stale SHA s42 (2900c37) is re-executed while s123 (5a5a058) is skipped
    rc_strict = matrix_mod.main(base_cli)
    assert rc_strict == 0
    assert executed_run_ids == [job_s42.run_id]

    # Verify compare_runs.build_seed_aggregated_table surfaces MIXED vs pure git_shas
    mixed_runs = [load_run_summary(job_s42.summary_path), load_run_summary(job_s123.summary_path)]
    pure_runs = [
        RunSummary("timexer_m1_paper_fold1_s42", "5a5a058", "OK", {"val1_crps_norm": 0.51}),
        RunSummary("timexer_m1_paper_fold1_s123", "5a5a058", "OK", {"val1_crps_norm": 0.53}),
    ]
    agg_md = build_seed_aggregated_table([*mixed_runs, *pure_runs], metric_keys=["val1_crps_norm"])
    assert "| group_id | git_shas | n_ok | n_invalid | val1_crps_norm |" in agg_md
    assert "MIXED(2):2900c37,5a5a058" in agg_md
    assert "| timexer_m1_paper_fold1 | 5a5a058 | 2 | 0 |" in agg_md
