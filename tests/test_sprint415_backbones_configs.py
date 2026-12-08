"""Smoke tests for Sprint 4.15 backbones, Hydra configs, and matrix groups.

Grounded in:
- [models/TSmodels/TFT_2021.pdf | pp. 7-8 | Eqs. (6)-(8)]
- [models/TSmodels/Bachlechner_2021_ReZero.pdf | p. 3 | Eq. (4)]
- [docs/specs/SPEC-SPRINT-4.15-SCALE-DYNAMICS-AND-MULTIMODAL-REMEDIATION.md | Sec. 3.5, 4, 5]
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from scripts.run_stage1_matrix import (
    S415_GATE_A_CORE_MODELS,
    S415_GATE_A_MODELS,
    S415_GATE_B_MODELS,
    S415_GATE_B_TOP2_MODELS,
    S415_MATRIX_GROUPS,
    build_stage1_matrix_jobs,
)
from src.features.orthogonal_basis import (
    EXO_IDX_VIX_LOG_DELTA,
    EXO_IDX_VIX_LOG_LEVEL,
    EXO_IDX_VIX_SMA20_RATIO,
    EXO_VOL_MACRO_INDICES,
)
from src.models.baselines_neural import DLinearQR, PatchTSTQR, iTransformerQR
from src.models.quantile_losses import ScaleNormalizedCRPSWinklerLoss
from src.models.timexer_qr import TimeXerQR

pytestmark = pytest.mark.smoke

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_DIR = str(_REPO_ROOT / "configs")


def _make_synthetic_batch(
    bsz: int = 4,
    seq_len: int = 20,
    horizon: int = 10,
    d_endo: int = 3,
    d_exo: int = 19,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x_endo = torch.randn((bsz, seq_len, d_endo), generator=g) * 0.5
    x_endo[:, :, 1:] = x_endo[:, :, 1:].abs() + 0.1
    x_exo = torch.randn((bsz, seq_len, d_exo), generator=g) * 0.5
    revin_mu = torch.zeros(bsz)
    revin_sigma = torch.full((bsz,), 0.02)
    y = torch.randn((bsz, horizon), generator=g) * 0.03
    news_scale_feats = torch.tensor(
        [
            [1.0, 1.0, 0.8, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 1.0, 1.2, 0.0],
            [0.5, 1.0, 0.4, 1.0],
        ][:bsz],
        dtype=torch.float32,
    )
    return {
        "x_endo": x_endo,
        "x_exo": x_exo,
        "revin_mu": revin_mu,
        "revin_sigma": revin_sigma,
        "y": y,
        "news_scale_feats": news_scale_feats,
    }


def test_itransformer_and_timexer_volmacro_dropout_and_vargate() -> None:
    """Verify vol_macro slicing, full 19-ch x_exo in scale head, variate_dropout, and var_gate."""
    batch = _make_synthetic_batch(bsz=4, seq_len=20, horizon=10, d_endo=3, d_exo=19, seed=7)

    itf = iTransformerQR(
        seq_len=20,
        horizon=10,
        d_endo=3,
        d_exo=19,
        d_model=16,
        n_heads=4,
        e_layers=1,
        d_ff=32,
        dropout=0.0,
        use_variate_emb=True,
        head_type="direct_iqf",
        direct_head_hidden=16,
        use_horizon_scale_head=True,
        scale_source="revin_neural",
        scale_head_hidden=16,
        max_log_scale=1.25,
        student_t_df=5.0,
        student_t_df_end=12.0,
        init_residual_scale=0.1,
        scale_feature_mode="asym_har_v2",
        scale_use_enc_repr=True,
        exo_subset="vol_macro",
        variate_dropout=0.15,
        use_var_gate=True,
    )
    assert itf.n_vars == 3 + len(EXO_VOL_MACRO_INDICES) == 14
    assert itf.eff_d_exo == 11

    tx = TimeXerQR(
        seq_len=20,
        horizon=10,
        d_endo=3,
        d_exo=19,
        mode="M1",
        patch_len=10,
        patch_stride=10,
        d_model=16,
        n_heads=4,
        e_layers=1,
        d_ff=32,
        dropout=0.0,
        endo_target_only_to_exo=True,
        head_type="direct_iqf",
        direct_head_hidden=16,
        use_horizon_scale_head=True,
        scale_source="revin_neural",
        scale_head_hidden=16,
        max_log_scale=1.25,
        student_t_df=5.0,
        student_t_df_end=12.0,
        init_residual_scale=0.1,
        scale_feature_mode="asym_har_v2",
        scale_use_enc_repr=True,
        exo_subset="vol_macro",
        variate_dropout=0.15,
        use_var_gate=True,
    )
    assert tx.eff_d_exo == 11 + 2 == 13

    loss_fn = ScaleNormalizedCRPSWinklerLoss(lambda_winkler=0.05)

    for model in (itf, tx):
        # 1. Eval determinism (variate_dropout inactive in eval)
        model.eval()
        with torch.no_grad():
            q_eval1 = model(
                batch["x_endo"],
                x_exo=batch["x_exo"],
                revin_mu=batch["revin_mu"],
                revin_sigma=batch["revin_sigma"],
            )
            q_eval2 = model(
                batch["x_endo"],
                x_exo=batch["x_exo"],
                revin_mu=batch["revin_mu"],
                revin_sigma=batch["revin_sigma"],
            )
        assert torch.allclose(q_eval1, q_eval2, atol=1e-7)

        # 2. Verify full 19-ch x_exo reaches NeuralHorizonScaleHead (VIX channels 16, 17, 18 active)
        scale_head = (
            model.neural_horizon_scale_head
            if isinstance(model, TimeXerQR)
            else model.horizon_scale_head
        )
        assert scale_head is not None and scale_head.scale_gate is not None
        with torch.no_grad():
            scale_head.scale_gate.fill_(1.0)
            x_exo_pert = batch["x_exo"].clone()
            x_exo_pert[:, -1, EXO_IDX_VIX_LOG_LEVEL] += 3.0
            x_exo_pert[:, -1, EXO_IDX_VIX_LOG_DELTA] += 2.0
            x_exo_pert[:, -1, EXO_IDX_VIX_SMA20_RATIO] += 1.5
            s_base = scale_head(
                x_endo=batch["x_endo"],
                x_exo=batch["x_exo"],
                revin_sigma=batch["revin_sigma"],
                h_enc=torch.zeros((4, model.d_repr)),
            )
            s_pert = scale_head(
                x_endo=batch["x_endo"],
                x_exo=x_exo_pert,
                revin_sigma=batch["revin_sigma"],
                h_enc=torch.zeros((4, model.d_repr)),
            )
            assert not torch.allclose(s_base, s_pert, atol=1e-6)
            scale_head.scale_gate.zero_()

        # 3. Train mode: variate_dropout active + finite non-zero gradients on var_gate_net
        model.train()
        torch.manual_seed(11)
        q_tr1 = model(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        torch.manual_seed(29)
        q_tr2 = model(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
        )
        assert not torch.allclose(q_tr1, q_tr2, atol=1e-6)

        scale_sigma_bh = batch["revin_sigma"].unsqueeze(-1).expand(-1, 10)
        loss, _ = loss_fn(q_tr1, batch["y"], scale_sigma=scale_sigma_bh)
        loss.backward()
        assert model.var_gate_net is not None
        gate_grads = [p.grad for p in model.var_gate_net.parameters() if p.grad is not None]
        assert gate_grads and all(torch.isfinite(g).all() for g in gate_grads)
        assert any(g.abs().sum().item() > 0.0 for g in gate_grads)
        model.zero_grad(set_to_none=True)


def test_all_four_backbones_s415_forward_backward_and_zero_crossings() -> None:
    """All 4 backbones with S4.15 knobs produce finite gradients & 0% crossings."""
    batch = _make_synthetic_batch(bsz=4, seq_len=20, horizon=10, d_endo=3, d_exo=19, seed=13)
    loss_fn = ScaleNormalizedCRPSWinklerLoss(lambda_winkler=0.05)

    models = [
        DLinearQR(
            seq_len=20,
            horizon=10,
            d_endo=3,
            d_exo=19,
            d_model=16,
            target_only_readout=True,
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=16,
            max_log_scale=1.25,
            student_t_df=5.0,
            student_t_df_end=12.0,
            init_residual_scale=0.1,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=True,
        ),
        PatchTSTQR(
            seq_len=20,
            horizon=10,
            d_endo=3,
            d_exo=19,
            patch_len=10,
            patch_stride=10,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            channel_readout="target_only",
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=16,
            max_log_scale=1.25,
            student_t_df=5.0,
            student_t_df_end=12.0,
            init_residual_scale=0.1,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=True,
        ),
        iTransformerQR(
            seq_len=20,
            horizon=10,
            d_endo=3,
            d_exo=19,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=16,
            max_log_scale=1.25,
            student_t_df=5.0,
            student_t_df_end=12.0,
            init_residual_scale=0.1,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=True,
            exo_subset="vol_macro",
            variate_dropout=0.15,
        ),
        TimeXerQR(
            seq_len=20,
            horizon=10,
            d_endo=3,
            d_exo=19,
            mode="M1",
            patch_len=10,
            patch_stride=10,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            endo_target_only_to_exo=True,
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=16,
            max_log_scale=1.25,
            student_t_df=5.0,
            student_t_df_end=12.0,
            init_residual_scale=0.1,
            scale_feature_mode="asym_har_v2",
            scale_use_enc_repr=True,
            use_news_scale=True,
            exo_subset="vol_macro",
            variate_dropout=0.15,
        ),
    ]

    for model in models:
        model.train()
        q_hat = model(
            batch["x_endo"],
            x_exo=batch["x_exo"],
            revin_mu=batch["revin_mu"],
            revin_sigma=batch["revin_sigma"],
            news_scale_feats=batch["news_scale_feats"],
        )
        assert q_hat.shape == (4, 10, 15)
        assert torch.isfinite(q_hat).all()
        # 0% quantile crossings
        assert (q_hat[..., 1:] >= q_hat[..., :-1]).all()

        scale_sigma_bh = batch["revin_sigma"].unsqueeze(-1).expand(-1, 10)
        loss, metrics = loss_fn(q_hat, batch["y"], scale_sigma=scale_sigma_bh)
        assert torch.isfinite(loss)
        assert "winkler_norm" in metrics
        loss.backward()

        assert model.direct_head is not None
        assert model.direct_head.residual_scale is not None
        assert model.direct_head.residual_scale.grad is not None
        assert torch.isfinite(model.direct_head.residual_scale.grad).all()
        assert model.direct_head.residual_scale.grad.abs().item() > 0.0

        scale_head = (
            model.neural_horizon_scale_head
            if isinstance(model, TimeXerQR)
            else model.horizon_scale_head
        )
        assert scale_head is not None
        assert scale_head.alpha_enc is not None and scale_head.alpha_enc.grad is not None
        assert scale_head.alpha_news is not None and scale_head.alpha_news.grad is not None
        assert torch.isfinite(scale_head.alpha_enc.grad).all()
        assert torch.isfinite(scale_head.alpha_news.grad).all()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_hydra_compose_all_s415_data_model_and_matrix_configs() -> None:
    """Hydra compose both new data configs, all 12 S4.15 model configs, and all 28 matrix jobs."""
    with initialize_config_dir(version_base=None, config_dir=_CONFIG_DIR):
        for data_cfg in ("fnspid_stage1_ewma_full", "fnspid_stage1_clean300_ewma_full"):
            cfg = compose(config_name="config", overrides=[f"data={data_cfg}"])
            assert cfg.data.revin_vol_mode == "ewma_full"
            assert cfg.data.use_frozen_gjr_anchor is False

        for backbone in ("dlinear", "patchtst", "itransformer", "timexer"):
            for mode in ("direct", "timemmd", "msgca"):
                model_cfg = f"{backbone}_s415_{mode}"
                cfg = compose(
                    config_name="config",
                    overrides=["data=fnspid_stage1_ewma_full", f"model={model_cfg}"],
                )
                assert cfg.model.name == model_cfg
                assert cfg.model.head_type == "direct_iqf"
                assert cfg.model.scale_feature_mode == "asym_har_v2"
                assert cfg.model.loss.kind == "crps_winkler"
                if mode == "direct":
                    assert cfg.model.use_news_scale is False
                else:
                    assert cfg.model.use_news_scale is True
                    assert cfg.model.lambda_text_aux == pytest.approx(0.15)
                    assert cfg.model.ogm_alpha == pytest.approx(0.5)
                    if mode == "timemmd":
                        assert cfg.model.pooling_mode == "masked_recency"

        assert len(S415_GATE_A_MODELS) == 12
        assert len(S415_GATE_B_MODELS) == 16
        assert len(S415_GATE_A_CORE_MODELS) == 6
        assert len(S415_GATE_B_TOP2_MODELS) == 4
        assert set(S415_MATRIX_GROUPS.keys()) == {
            "s415_gateA_c100",
            "s415_gateA_c300",
            "s415_gateA_core_c300",
            "s415_gateB_c100",
            "s415_gateB_c300",
            "s415_gateB_top2_c100",
            "s415_gateB_top2_c300",
        }
        for group_name in ("s415_gateA_c100", "s415_gateB_c100"):
            jobs = build_stage1_matrix_jobs(group=group_name, folds=(1,), seeds=(42,))
            for job in jobs:
                # Extract Hydra overrides from command (skip python, -m, src.training.train)
                hydra_overrides = list(job.command[3:])
                cfg = compose(config_name="config", overrides=hydra_overrides)
                assert cfg.data.use_frozen_gjr_anchor is False
                assert cfg.train.lr == pytest.approx(0.0003)

        jobs_core_c300 = build_stage1_matrix_jobs(
            group="s415_gateA_core_c300", folds=(1, 2, 3), seeds=(42,)
        )
        assert len(jobs_core_c300) == 18
        jobs_top2_c100 = build_stage1_matrix_jobs(
            group="s415_gateB_top2_c100", folds=(1, 2, 3), seeds=(42,)
        )
        assert len(jobs_top2_c100) == 12
        jobs_top2_c300 = build_stage1_matrix_jobs(
            group="s415_gateB_top2_c300", folds=(1, 2, 3), seeds=(42,)
        )
        assert len(jobs_top2_c300) == 12
