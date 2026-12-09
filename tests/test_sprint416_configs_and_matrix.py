"""Smoke tests for Sprint 4.16 model configs, batch_size=16 parity, and Stage 1 matrix groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir

from scripts.run_stage1_matrix import (
    S415_MATRIX_GROUPS,
    S416_ALL_MODELS,
    S416_FOCUSED_GATE_MODELS,
    S416_MATRIX_GROUPS,
    STAGE1_MATRIX_GROUPS,
    build_parser,
    build_stage1_matrix_jobs,
)
from src.models.timemixer_qr import TimeMixerQR

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

S416_BACKBONES = ("itransformer", "timexer", "patchtst", "timemixer")
S416_FUSIONS = ("direct", "timemmd", "msgca")
S416_MODEL_CONFIGS = tuple(
    f"{backbone}_s416_{fusion}" for backbone in S416_BACKBONES for fusion in S416_FUSIONS
)


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


@pytest.mark.parametrize("model_name", S416_MODEL_CONFIGS)
def test_s416_model_configs_compose_and_match_contract(model_name: str) -> None:
    cfg = _compose_cfg([f"model={model_name}", "train.ogm_k_min=0.5"])
    m = cfg.model

    assert str(m.name) == model_name
    assert str(m.variant) == model_name
    assert int(m.d_endo) == 3
    assert int(m.d_exo) == 19
    assert int(m.d_model) == 64
    assert int(m.e_layers) == 2
    assert float(m.dropout) == pytest.approx(0.1)
    assert str(m.head_type) == "direct_iqf"
    assert int(m.direct_head_hidden) == 64
    assert float(m.student_t_df) == pytest.approx(5.0)
    assert float(m.student_t_df_end) == pytest.approx(12.0)
    assert bool(m.use_horizon_scale_head) is True
    assert str(m.scale_source) == "revin_neural"
    assert str(m.scale_feature_mode) == "asym_har_v2"
    assert bool(m.scale_use_enc_repr) is True
    assert int(m.scale_head_hidden) == 32
    assert float(m.max_log_scale) == pytest.approx(1.25)
    assert float(m.htqf_a) == pytest.approx(4.0)
    assert str(m.loss.kind) == "crps_winkler"
    assert float(m.loss.lambda_winkler) == pytest.approx(0.05)
    assert float(m.loss.lambda_sym_tail) == pytest.approx(0.0)
    assert float(cfg.train.ogm_k_min) == pytest.approx(0.5)

    if model_name.startswith("itransformer_s416_"):
        assert bool(m.use_instance_norm) is False
        assert str(m.norm_scope) == "none"
        assert str(m.exo_subset) == "vol_macro"
        assert float(m.init_residual_scale) == pytest.approx(0.25)
    elif model_name.startswith("timexer_s416_"):
        assert bool(m.use_exo_instance_norm) is False
        assert bool(m.use_replication_pad) is True
        assert bool(m.endo_target_only_to_exo) is False
        assert str(m.pool_mode) == "mean_last"
        assert float(m.init_residual_scale) == pytest.approx(0.25)
    elif model_name.startswith("patchtst_s416_"):
        assert bool(m.use_instance_norm) is True
        assert str(m.norm_scope) == "all"
        assert str(m.pool_mode) == "mean_last"
        assert float(m.init_residual_scale) == pytest.approx(0.25)
    elif model_name.startswith("timemixer_s416_"):
        assert int(m.d_ff) == 128
        assert int(m.down_sampling_layers) == 2
        assert int(m.down_sampling_window) == 2
        assert str(m.down_sampling_method) == "avg"
        assert str(m.decomp_method) == "moving_avg"
        assert int(m.moving_avg) == 15
        assert bool(m.channel_independence) is True
        assert str(m.fmm_pool_mode) == "sum"
        assert float(m.init_residual_scale) == pytest.approx(0.1)

    if model_name.endswith("_direct"):
        assert str(m.fusion_mode) == "none"
        assert bool(m.use_news_scale) is False
    else:
        assert float(m.fusion_dropout) == pytest.approx(0.2)
        assert float(m.ogm_alpha) == pytest.approx(0.4)
        assert float(m.ogm_k_min) == pytest.approx(0.5)
        assert float(m.ogm_ge_std) == pytest.approx(0.0)
        assert float(m.lambda_text_aux) == pytest.approx(0.15)
        assert bool(m.use_news_scale) is True
        if model_name.endswith("_timemmd"):
            assert str(m.fusion_mode) == "timemmd"
            assert str(m.pooling_mode) == "masked_recency"
        else:
            assert str(m.fusion_mode) == "msgca"
            assert int(m.fusion_n_heads) == 4
            assert bool(m.enable_text_aux) is True


@pytest.mark.parametrize("group_name,expected_ticker_set", [
    ("s416_full_c100", "paper_clean"),
    ("s416_full_c300", "paper_clean_300"),
])
def test_s416_full_matrix_groups_compose_with_batch16_parity(
    group_name: str,
    expected_ticker_set: str,
) -> None:
    assert len(S416_ALL_MODELS) == 14
    assert all("symtail25" not in name for name in S416_ALL_MODELS)
    assert all("symtail25" not in name for name in S416_FOCUSED_GATE_MODELS)

    jobs = build_stage1_matrix_jobs(group=group_name, folds=(1,), seeds=(42,))
    assert len(jobs) == 14
    assert all(j.ticker_set == expected_ticker_set for j in jobs)

    data_ov = "data=fnspid_stage1_clean300" if expected_ticker_set == "paper_clean_300" else "data=fnspid_stage1"
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for job in jobs:
            ov_idx = job.command.index(data_ov)
            cfg = compose(config_name="config", overrides=list(job.command[ov_idx:]))
            assert int(cfg.train.batch_size) == 16
            assert int(cfg.data.lookback_T) == 60
            assert str(cfg.data.revin_vol_mode) == "ewma_full"
            assert bool(cfg.data.use_frozen_gjr_anchor) is False
            assert str(cfg.train.val_metric) == "loss_total"
            expected_lr = 0.0003 if job.spec_name.startswith("timemixer_") else 0.0005
            assert float(cfg.train.lr) == pytest.approx(expected_lr)


def test_s416_gate_groups_and_cli_parser() -> None:
    assert len(S416_FOCUSED_GATE_MODELS) == 6
    assert set(S416_MATRIX_GROUPS.keys()) == {
        "s416_gate_c300",
        "s416_gate_c100",
        "s416_full_c300",
        "s416_full_c100",
    }
    assert set(STAGE1_MATRIX_GROUPS.keys()) == (
        set(S415_MATRIX_GROUPS.keys()) | set(S416_MATRIX_GROUPS.keys())
    )

    for group_name, expected_ticker_set in (
        ("s416_gate_c300", "paper_clean_300"),
        ("s416_gate_c100", "paper_clean"),
    ):
        jobs = build_stage1_matrix_jobs(group=group_name, folds=(1, 2, 3), seeds=(42,))
        assert len(jobs) == 6 * 3
        assert all(j.ticker_set == expected_ticker_set for j in jobs)

    parser = build_parser()
    for group_name in S416_MATRIX_GROUPS:
        args = parser.parse_args(["--group", group_name, "--dry-run"])
        assert args.group == group_name


@pytest.mark.parametrize(
    "model_name",
    ("timemixer_s416_direct", "timemixer_s416_timemmd", "timemixer_s416_msgca"),
)
def test_timemixer_s416_yaml_instantiates_timemixer_qr_directly(model_name: str) -> None:
    cfg = _compose_cfg([f"model={model_name}", "data.lookback_T=60"])
    m = cfg.model
    model = TimeMixerQR(
        seq_len=int(cfg.data.lookback_T),
        horizon=int(m.horizon),
        d_endo=int(m.d_endo),
        d_exo=int(m.d_exo),
        d_model=int(m.d_model),
        d_ff=int(m.d_ff),
        e_layers=int(m.e_layers),
        dropout=float(m.dropout),
        down_sampling_layers=int(m.down_sampling_layers),
        down_sampling_window=int(m.down_sampling_window),
        down_sampling_method=str(m.down_sampling_method),
        decomp_method=str(m.decomp_method),
        moving_avg=int(m.moving_avg),
        top_k=int(m.top_k),
        channel_independence=bool(m.channel_independence),
        fmm_pool_mode=str(m.fmm_pool_mode),
        exo_subset=str(m.exo_subset),
        quantiles=[float(q) for q in m.quantiles],
        head_type=str(m.head_type),
        direct_head_hidden=int(m.direct_head_hidden),
        use_horizon_scale_head=bool(m.use_horizon_scale_head),
        scale_source=str(m.scale_source),
        scale_head_hidden=int(m.scale_head_hidden),
        max_log_scale=float(m.max_log_scale),
        htqf_a=float(m.htqf_a),
        student_t_df=float(m.student_t_df),
        student_t_df_end=float(m.student_t_df_end),
        init_residual_scale=float(m.init_residual_scale),
        scale_feature_mode=str(m.scale_feature_mode),
        scale_use_enc_repr=bool(m.scale_use_enc_repr),
        use_news_scale=bool(m.use_news_scale),
    )
    x_endo = torch.randn(2, 60, 3)
    x_exo = torch.randn(2, 60, 19)
    tokens = model.encode_tokens(x_endo, x_exo)
    assert tokens.shape == (2, 3, 64)
