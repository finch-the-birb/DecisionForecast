"""Smoke & unit tests for Sprint 4.15 multimodal OGM-GE, news-to-scale, and train.py wiring."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.panel_dataset import SynchronizedPanelDataset
from src.models.baselines_neural import DLinearQR, PatchTSTQR, iTransformerQR
from src.models.direct_quantile_heads import NeuralHorizonScaleHead
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
    compute_causal_news_scale_feats,
)
from src.models.quantile_losses import STAGE1_QUANTILES, ScaleNormalizedCRPSWinklerLoss
from src.models.text_mil import GatedAttentionMILTextEncoder
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    _build_stage1_optimizer,
    _compute_backbone_grad_norm,
    _compute_direct_head_grad_norm,
    _iter_ts_backbone_encoder_params,
    _resolve_multimodal_knob,
    build_model,
    build_stage1_loss,
    compute_ogm_k_ts,
    evaluate_stage1_panel,
    train_stage1_epoch,
)

pytestmark = pytest.mark.smoke

SEQ_LEN = 20
HORIZON = 4
D_ENDO = 3
D_EXO = 19
D_TEXT = 17
QUANTILES = STAGE1_QUANTILES


def _make_backbone(family: str) -> torch.nn.Module:
    if family == "dlinear":
        return DLinearQR(
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_endo=D_ENDO,
            d_exo=D_EXO,
            kernel_size=5,
            d_model=16,
            dropout=0.0,
            quantiles=QUANTILES,
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_head_hidden=16,
            enable_token_repr=True,
        )
    if family == "patchtst":
        return PatchTSTQR(
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_endo=D_ENDO,
            d_exo=D_EXO,
            patch_len=4,
            patch_stride=4,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            quantiles=QUANTILES,
            channel_readout="target_only",
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_head_hidden=16,
        )
    if family == "itransformer":
        return iTransformerQR(
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_endo=D_ENDO,
            d_exo=D_EXO,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            quantiles=QUANTILES,
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_head_hidden=16,
        )
    if family == "timexer":
        return TimeXerQR(
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_endo=D_ENDO,
            d_exo=D_EXO,
            d_text=D_TEXT,
            mode="M1",
            patch_len=4,
            patch_stride=4,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            quantiles=QUANTILES,
            head_type="direct_iqf",
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_head_hidden=16,
        )
    raise ValueError(f"Unknown family {family}")


def _attach_news_scale_head(backbone: torch.nn.Module) -> None:
    """Attach a news-enabled NeuralHorizonScaleHead to verify news-to-scale path."""
    head = NeuralHorizonScaleHead(
        horizon=HORIZON,
        hidden_dim=16,
        scale_feature_mode="asym_har_v2",
        use_news_scale=True,
        news_gate_init=0.2,
    )
    assert head.out_proj is not None
    with torch.no_grad():
        head.out_proj.weight.fill_(0.1)
    if getattr(backbone, "neural_horizon_scale_head", None) is not None:
        backbone.neural_horizon_scale_head = head
    else:
        backbone.horizon_scale_head = head


@pytest.mark.parametrize("family", ["dlinear", "patchtst", "itransformer", "timexer"])
@pytest.mark.parametrize("fusion", ["timemmd", "msgca"])
def test_zero_news_bit_exact_parity_even_after_training(family: str, fusion: str) -> None:
    """With gate=0.05 and use_news_scale=True, x_text==0 matches TS-only bit-for-bit."""
    torch.manual_seed(17)
    bb_fused = _make_backbone(family)
    _attach_news_scale_head(bb_fused)

    wrapper: torch.nn.Module
    if fusion == "timemmd":
        wrapper = TimeMMDLateFusionWrapper(
            bb_fused,
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_text=D_TEXT,
            hidden_dim=16,
            dropout=0.0,
            quantiles=QUANTILES,
            weight_text_init=0.05,
            use_news_scale=True,
        )
    else:
        wrapper = MSGCACrossModalFusionWrapper(
            bb_fused,
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_text=D_TEXT,
            n_heads=4,
            dropout=0.0,
            quantiles=QUANTILES,
            msgca_gate_init=0.05,
            enable_text_aux=True,
            use_news_scale=True,
        )

    # Simulate 1 training update on non-empty news so fusion & news_scale weights are non-trivial.
    opt = torch.optim.SGD(wrapper.parameters(), lr=1e-2)
    x_endo = torch.randn(2, SEQ_LEN, D_ENDO)
    x_exo = torch.randn(2, SEQ_LEN, D_EXO)
    x_text_active = torch.randn(2, SEQ_LEN, D_TEXT)
    revin_mu = torch.zeros(2)
    revin_sigma = torch.full((2,), 0.02)

    wrapper.train()
    out_train = wrapper(
        x_endo, x_exo=x_exo, x_text=x_text_active, revin_mu=revin_mu, revin_sigma=revin_sigma
    )
    out_train.pow(2).mean().backward()
    opt.step()

    # Clone the post-update backbone for unimodal comparison.
    bb_unimodal = copy.deepcopy(wrapper.backbone)
    wrapper.eval()
    bb_unimodal.eval()

    x_text_zero = torch.zeros(2, SEQ_LEN, D_TEXT)
    with torch.no_grad():
        q_fused_zero = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_zero, revin_mu=revin_mu, revin_sigma=revin_sigma
        )
        q_ts_only = bb_unimodal(
            x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma
        )

    assert q_fused_zero.shape == (2, HORIZON, len(QUANTILES))
    assert torch.equal(q_fused_zero, q_ts_only), (
        f"Zero-news parity violated for {family}/{fusion}: "
        f"max_diff={(q_fused_zero - q_ts_only).abs().max().item():.3e}"
    )


def test_compute_causal_news_scale_feats_zero_on_empty() -> None:
    x_text = torch.randn(3, SEQ_LEN, D_TEXT)
    x_text[1].zero_()
    txt_repr = torch.randn(3, 16)
    day_has_news = x_text.abs().sum(dim=-1, keepdim=True) > 0
    win_has_news_2d = day_has_news.any(dim=1).to(dtype=x_text.dtype)
    feats = compute_causal_news_scale_feats(x_text, txt_repr, day_has_news, win_has_news_2d)
    assert feats.shape == (3, 4)
    assert torch.isfinite(feats).all()
    assert torch.equal(feats[1], torch.zeros(4))
    assert float(feats[0, 1].item()) == 1.0


@pytest.mark.parametrize("fusion", ["timemmd", "msgca"])
def test_step0_text_grads_and_empty_news_aux_safety(fusion: str) -> None:
    """Non-zero Step-0 text_encoder & text-branch grads on news; clean 0.0 aux loss on empty news."""
    torch.manual_seed(42)
    bb = _make_backbone("patchtst")
    wrapper: torch.nn.Module
    if fusion == "timemmd":
        wrapper = TimeMMDLateFusionWrapper(
            bb,
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_text=D_TEXT,
            hidden_dim=16,
            dropout=0.0,
            quantiles=QUANTILES,
            weight_text_init=0.05,
            use_news_scale=True,
        )
    else:
        wrapper = MSGCACrossModalFusionWrapper(
            bb,
            seq_len=SEQ_LEN,
            horizon=HORIZON,
            d_text=D_TEXT,
            n_heads=4,
            dropout=0.0,
            quantiles=QUANTILES,
            msgca_gate_init=0.05,
            enable_text_aux=True,
            use_news_scale=True,
        )

    text_enc = GatedAttentionMILTextEncoder(
        raw_dim=8, d_bot=32, d_mil=8, d_out=D_TEXT - 1, dropout=0.3
    )
    criterion = ScaleNormalizedCRPSWinklerLoss(quantiles=QUANTILES, lambda_winkler=0.05)
    opt = torch.optim.AdamW(
        list(wrapper.parameters()) + list(text_enc.parameters()), lr=1e-3
    )

    def _make_batch(has_news: bool) -> dict[str, Any]:
        b_dates, n_assets, k_max = 2, 2, 3
        bag_embs = torch.randn(b_dates, n_assets, SEQ_LEN, k_max, 8) if has_news else torch.zeros(
            b_dates, n_assets, SEQ_LEN, k_max, 8
        )
        bag_mask = torch.ones(b_dates, n_assets, SEQ_LEN, k_max, dtype=torch.bool) if has_news else torch.zeros(
            b_dates, n_assets, SEQ_LEN, k_max, dtype=torch.bool
        )
        return {
            "x_endo": torch.randn(b_dates, n_assets, SEQ_LEN, D_ENDO),
            "x_exo": torch.randn(b_dates, n_assets, SEQ_LEN, D_EXO),
            "bag_embs": bag_embs,
            "bag_mask": bag_mask,
            "msg_count": (
                torch.full((b_dates, n_assets, SEQ_LEN), float(k_max))
                if has_news
                else torch.zeros(b_dates, n_assets, SEQ_LEN)
            ),
            "y": torch.randn(b_dates, n_assets, HORIZON) * 0.02,
            "is_tradable": torch.ones(b_dates, n_assets, dtype=torch.bool),
            "revin_mu": torch.zeros(b_dates, n_assets),
            "revin_sigma": torch.full((b_dates, n_assets), 0.02),
        }

    # 1. News-active batch: grad_norm_text_step0 > 0 and text_encoder receives gradients
    stats_active = train_stage1_epoch(
        wrapper,
        text_enc,
        [_make_batch(True)],  # type: ignore[arg-type]
        opt,
        criterion,
        torch.device("cpu"),
        grad_clip=1.0,
        lambda_text_aux=0.15,
        ogm_alpha=0.5,
    )
    assert stats_active["grad_norm_text_step0"] > 0.0
    assert stats_active["grad_norm_backbone_step0"] > 0.0
    assert stats_active["grad_norm_direct_head_step0"] > 0.0
    assert math.isfinite(stats_active["loss_text_aux_mean"])
    assert stats_active["loss_text_aux_mean"] > 0.0

    # 2. All-empty news batch: clean 0.0 aux loss, finite loss, no NaNs
    stats_empty = train_stage1_epoch(
        wrapper,
        text_enc,
        [_make_batch(False)],  # type: ignore[arg-type]
        opt,
        criterion,
        torch.device("cpu"),
        grad_clip=1.0,
        lambda_text_aux=0.15,
        ogm_alpha=0.5,
    )
    assert stats_empty["loss_text_aux_mean"] == 0.0
    assert math.isfinite(stats_empty["loss"])


def test_ogm_ge_modulation_formula_and_selective_param_scaling() -> None:
    """OGM-GE scales ONLY TS backbone encoder grads when rho_ts > 1, never text/fusion/scale heads."""
    k_val = compute_ogm_k_ts(loss_txt=2.0, loss_ts=1.0, ogm_alpha=0.5)
    expected = 1.0 - math.tanh(0.5 * 1.0)
    assert math.isclose(k_val, expected, rel_tol=1e-6)
    assert 0.0 < k_val < 1.0
    assert compute_ogm_k_ts(loss_txt=0.8, loss_ts=1.0, ogm_alpha=0.5) == 1.0
    assert compute_ogm_k_ts(loss_txt=2.0, loss_ts=1.0, ogm_alpha=0.0) == 1.0

    bb = _make_backbone("patchtst")
    _attach_news_scale_head(bb)
    wrapper = TimeMMDLateFusionWrapper(
        bb,
        seq_len=SEQ_LEN,
        horizon=HORIZON,
        d_text=D_TEXT,
        hidden_dim=16,
        dropout=0.0,
        quantiles=QUANTILES,
        weight_text_init=0.05,
        use_news_scale=True,
    )
    enc_ids = {id(p) for p in _iter_ts_backbone_encoder_params(wrapper)}
    assert len(enc_ids) > 0
    for p in wrapper.backbone.direct_head.parameters():  # type: ignore[union-attr]
        assert id(p) not in enc_ids
    for p in wrapper.backbone.horizon_scale_head.parameters():  # type: ignore[union-attr]
        assert id(p) not in enc_ids
    for p in wrapper.text_proj.parameters():
        assert id(p) not in enc_ids
    assert id(wrapper.weight_text) not in enc_ids


@pytest.mark.parametrize("family", ["dlinear", "patchtst", "itransformer", "timexer"])
def test_symmetric_backbone_grad_norm_excludes_heads_across_all_4_backbones(family: str) -> None:
    """Mutating direct_head or horizon_scale_head grads must NOT change _compute_backbone_grad_norm."""
    torch.manual_seed(7)
    model = _make_backbone(family)
    x_endo = torch.randn(2, SEQ_LEN, D_ENDO)
    x_exo = torch.randn(2, SEQ_LEN, D_EXO)
    revin_mu = torch.zeros(2)
    revin_sigma = torch.full((2,), 0.02)

    out = model(x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma)
    out.pow(2).mean().backward()

    norm_before = _compute_backbone_grad_norm(model)
    head_norm_before = _compute_direct_head_grad_norm(model)
    assert norm_before > 0.0
    assert head_norm_before > 0.0

    for attr in ("direct_head", "horizon_scale_head", "neural_horizon_scale_head"):
        sub = getattr(model, attr, None)
        if sub is not None:
            for p in sub.parameters():
                if p.grad is not None:
                    p.grad.mul_(100.0)

    norm_after = _compute_backbone_grad_norm(model)
    head_norm_after = _compute_direct_head_grad_norm(model)
    assert math.isclose(norm_before, norm_after, rel_tol=1e-7)
    assert head_norm_after > head_norm_before * 50.0


@pytest.mark.parametrize("vol_mode", ["ewma_full", "pdv_asym"])
def test_crps_winkler_and_causal_prefix_vol_modes_smoke(vol_mode: str) -> None:
    """1-batch train/val smoke pass for build_stage1_loss(crps_winkler) + ewma_full/pdv_asym."""
    cfg = OmegaConf.create(
        {
            "model": {
                "quantiles": list(QUANTILES),
                "loss": {
                    "kind": "crps_winkler",
                    "delta": 1e-3,
                    "alpha_interval": 0.10,
                    "lambda_winkler": 0.05,
                    "lambda_sym_tail": 0.1,
                },
            }
        }
    )
    criterion = build_stage1_loss(cfg)
    assert isinstance(criterion, ScaleNormalizedCRPSWinklerLoss)

    rng = np.random.default_rng(123)
    t_len, n_assets = 40, 2
    calendar = pd.date_range("2022-01-03", periods=t_len, freq="B")
    endo_panel = rng.normal(0.0, 0.015, size=(t_len, n_assets, D_ENDO)).astype(np.float32)
    exo_panel = rng.normal(0.0, 1.0, size=(t_len, n_assets, D_EXO)).astype(np.float32)
    close_panel = np.exp(np.cumsum(endo_panel[:, :, 0], axis=0)).astype(np.float32) * 100.0
    is_tradable = np.ones((t_len, n_assets), dtype=bool)
    sample_indices = np.arange(SEQ_LEN, t_len - HORIZON, dtype=np.int64)[:4]

    ds = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=["AAPL", "MSFT"],
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable,
        sample_indices=sample_indices,
        lookback=SEQ_LEN,
        horizon=HORIZON,
        quantiles=QUANTILES,
        revin_vol_mode=vol_mode,  # type: ignore[arg-type]
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    model = _make_backbone("dlinear")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    train_stats = train_stage1_epoch(
        model, None, loader, opt, criterion, torch.device("cpu"), grad_clip=1.0
    )
    val_metrics = evaluate_stage1_panel(
        model,
        None,
        loader,
        criterion,
        torch.device("cpu"),
        quantiles=QUANTILES,
        return_tensors=False,
    )
    assert math.isfinite(train_stats["loss"])
    assert "loss_total" in val_metrics
    assert "crps_winkler" in val_metrics
    assert "winkler_norm" in val_metrics
    assert math.isfinite(val_metrics["loss_total"])
    assert math.isfinite(val_metrics["winkler_norm"])


def test_compute_causal_news_scale_feats_single_log1p_and_recent_5d() -> None:
    """Slot 0 is raw last-day msg_vol (no double log1p), slot 3 is 5-day mean, empty is exact 0."""
    x_text = torch.zeros(2, SEQ_LEN, D_TEXT)
    # Active window: populate last 5 days with known msg_vol values in channel -1
    recent_vals = torch.tensor([0.5, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    x_text[0, -5:, 0] = 1.0
    x_text[0, -5:, -1] = recent_vals
    txt_repr = torch.ones(2, 16)
    day_has_news = x_text.abs().sum(dim=-1, keepdim=True) > 0
    win_has_news_2d = day_has_news.any(dim=1).to(dtype=x_text.dtype)

    feats = compute_causal_news_scale_feats(x_text, txt_repr, day_has_news, win_has_news_2d)
    assert feats.shape == (2, 4)
    assert math.isclose(float(feats[0, 0].item()), 4.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(feats[0, 1].item()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(feats[0, 2].item()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(feats[0, 3].item()), float(recent_vals.mean().item()), rel_tol=1e-6, abs_tol=1e-6)
    assert torch.equal(feats[1], torch.zeros(4))


def test_timemmd_masked_recency_sparsity_invariance_parity_and_grad() -> None:
    """masked_recency pooling is sparsity-invariant, bit-exact on empty news, and trains decay."""
    torch.manual_seed(77)
    bb = _make_backbone("patchtst")
    _attach_news_scale_head(bb)
    wrapper = TimeMMDLateFusionWrapper(
        bb,
        seq_len=SEQ_LEN,
        horizon=HORIZON,
        d_text=D_TEXT,
        hidden_dim=16,
        dropout=0.0,
        quantiles=QUANTILES,
        weight_text_init=0.05,
        use_news_scale=True,
        pooling_mode="masked_recency",
    )
    assert wrapper.temporal_pool is None
    assert wrapper.recency_decay_raw is not None
    diag = wrapper.get_fusion_diagnostics()
    assert math.isclose(diag["timemmd_recency_decay"], math.log(2.0) / 5.0, rel_tol=1e-5)

    # 1. Sparsity invariance: identical constant news vector on 1 day vs 15 days -> identical pooled repr.
    wrapper.eval()
    v = torch.randn(1, 1, D_TEXT)
    v[0, 0, -1] = 1.5
    x_1day = torch.zeros(1, SEQ_LEN, D_TEXT)
    x_1day[0, -1, :] = v[0, 0]
    x_15day = torch.zeros(1, SEQ_LEN, D_TEXT)
    x_15day[0, -15:, :] = v[0, 0]

    pooled_outputs: list[torch.Tensor] = []

    def _capture_pooled(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        pooled_outputs.append(inp[0].detach().clone())

    hook = wrapper.text_head.register_forward_pre_hook(_capture_pooled)
    x_endo = torch.randn(1, SEQ_LEN, D_ENDO)
    x_exo = torch.randn(1, SEQ_LEN, D_EXO)
    revin_mu = torch.zeros(1)
    revin_sigma = torch.full((1,), 0.02)
    try:
        with torch.no_grad():
            _ = wrapper(x_endo, x_exo=x_exo, x_text=x_1day, revin_mu=revin_mu, revin_sigma=revin_sigma)
            _ = wrapper(x_endo, x_exo=x_exo, x_text=x_15day, revin_mu=revin_mu, revin_sigma=revin_sigma)
    finally:
        hook.remove()
    assert len(pooled_outputs) == 2
    assert torch.allclose(pooled_outputs[0], pooled_outputs[1], atol=1e-6, rtol=1e-5)

    # 2. Empty-news bit-exact parity even with weight_text_init=0.05 & use_news_scale=True.
    bb_unimodal = copy.deepcopy(wrapper.backbone)
    bb_unimodal.eval()
    x_zero = torch.zeros(1, SEQ_LEN, D_TEXT)
    with torch.no_grad():
        q_fused_zero = wrapper(x_endo, x_exo=x_exo, x_text=x_zero, revin_mu=revin_mu, revin_sigma=revin_sigma)
        q_ts_only = bb_unimodal(x_endo, x_exo=x_exo, revin_mu=revin_mu, revin_sigma=revin_sigma)
    assert torch.equal(q_fused_zero, q_ts_only)

    # 3. Non-zero gradient on recency_decay_raw when >=2 active days have distinct features.
    wrapper.train()
    wrapper.zero_grad()
    x_distinct = torch.zeros(2, SEQ_LEN, D_TEXT)
    x_distinct[:, -1, :] = torch.randn(2, D_TEXT)
    x_distinct[:, -6, :] = torch.randn(2, D_TEXT)
    out = wrapper(
        x_endo.expand(2, -1, -1),
        x_exo=x_exo.expand(2, -1, -1),
        x_text=x_distinct,
        revin_mu=revin_mu.expand(2),
        revin_sigma=revin_sigma.expand(2),
    )
    out.pow(2).mean().backward()
    assert wrapper.recency_decay_raw.grad is not None
    assert float(wrapper.recency_decay_raw.grad.abs().item()) > 0.0


def test_hydra_multimodal_knob_precedence_and_timemmd_pooling() -> None:
    """Hydra null defaults let cfg.model knobs win unless overridden on CLI; s415 timemmd uses masked_recency."""
    config_dir = str((Path(__file__).resolve().parents[1] / "configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg_msgca = compose(config_name="config", overrides=["model=patchtst_s415_msgca"])
        assert _resolve_multimodal_knob(cfg_msgca, "lambda_text_aux", 0.0) == pytest.approx(0.15)
        assert _resolve_multimodal_knob(cfg_msgca, "ogm_alpha", 0.0) == pytest.approx(0.5)

        cfg_override = compose(
            config_name="config",
            overrides=["model=patchtst_s415_msgca", "train.ogm_alpha=0.25"],
        )
        assert _resolve_multimodal_knob(cfg_override, "ogm_alpha", 0.0) == pytest.approx(0.25)

        cfg_timemmd = compose(config_name="config", overrides=["model=patchtst_s415_timemmd"])
        model = build_model(cfg_timemmd)
        assert isinstance(model, TimeMMDLateFusionWrapper)
        assert model.pooling_mode == "masked_recency"


def test_crps_winkler_optimizer_head_groups_and_exact_panel_loss_total() -> None:
    """_build_stage1_optimizer splits head/backbone for crps_winkler; evaluate_stage1_panel is batch-size invariant."""
    torch.manual_seed(99)
    model = _make_backbone("patchtst")
    cfg = OmegaConf.create(
        {
            "model": {"loss": {"kind": "crps_winkler", "lambda_winkler": 0.05, "lambda_sym_tail": 0.1}},
            "train": {
                "lr": 1e-3,
                "head_lr_mult": 0.5,
                "weight_decay": 1e-4,
                "text_lr_mult": 0.5,
                "text_weight_decay": 1e-2,
            },
        }
    )
    opt, _ = _build_stage1_optimizer(cfg, model, None)
    lrs = sorted({float(g["lr"]) for g in opt.param_groups})
    assert lrs == pytest.approx([5e-4, 1e-3])

    criterion = build_stage1_loss(cfg)
    assert isinstance(criterion, ScaleNormalizedCRPSWinklerLoss)

    rng = np.random.default_rng(321)
    t_len, n_assets = 44, 2
    calendar = pd.date_range("2022-01-03", periods=t_len, freq="B")
    endo_panel = rng.normal(0.0, 0.015, size=(t_len, n_assets, D_ENDO)).astype(np.float32)
    exo_panel = rng.normal(0.0, 1.0, size=(t_len, n_assets, D_EXO)).astype(np.float32)
    close_panel = np.exp(np.cumsum(endo_panel[:, :, 0], axis=0)).astype(np.float32) * 100.0
    is_tradable = np.ones((t_len, n_assets), dtype=bool)
    sample_indices = np.arange(SEQ_LEN, t_len - HORIZON, dtype=np.int64)[:8]

    ds = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=["AAPL", "MSFT"],
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable,
        sample_indices=sample_indices,
        lookback=SEQ_LEN,
        horizon=HORIZON,
        quantiles=QUANTILES,
        revin_vol_mode="ewma_full",
    )
    loader_partial = DataLoader(ds, batch_size=3, shuffle=False, num_workers=0)
    loader_full = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

    m_partial = evaluate_stage1_panel(
        model, None, loader_partial, criterion, torch.device("cpu"), quantiles=QUANTILES, return_tensors=False
    )
    m_full = evaluate_stage1_panel(
        model, None, loader_full, criterion, torch.device("cpu"), quantiles=QUANTILES, return_tensors=False
    )
    assert m_partial["loss_total"] == pytest.approx(m_full["loss_total"], rel=1e-6, abs=1e-6)
    assert m_partial["loss_total"] == pytest.approx(m_partial["crps_winkler"], rel=1e-7, abs=1e-7)
