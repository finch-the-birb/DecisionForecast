"""Smoke tests for Sprint 4.6 Task 2: EWMA/zero-drift RevIN, exo clipping, and TimeXerQR norms."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from src.data.selective_norm import RobustExoScaler, selective_revin_stage1
from src.features.orthogonal_basis import EXO_MACRO_COLUMNS, EXO_TECH_COLUMNS
from src.models.baselines_neural import TimeMMDLateFusionWrapper
from src.models.quantile_losses import STAGE1_QUANTILES, Stage1QuantileHuberLoss
from src.models.timexer_qr import TimeXerQR

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _copy_shared_endo_exo_weights(src_m1: TimeXerQR, dst_m3: TimeXerQR) -> None:
    """Copy all shared endo/exo weights from M1 into M3 so only text modules differ."""
    m1_state = src_m1.state_dict()
    m3_state = dst_m3.state_dict()
    for name, tensor in m1_state.items():
        assert name in m3_state, f"Missing shared parameter {name} in M3"
        m3_state[name].copy_(tensor)


def test_selective_revin_ewma_strict_causality_and_spike_sensitivity() -> None:
    rng = np.random.default_rng(42)
    seq_len = 96
    x_endo = np.column_stack(
        [
            rng.normal(0.0005, 0.01, size=seq_len),
            np.abs(rng.normal(0.01, 0.003, size=seq_len)) + 0.002,
            np.abs(rng.normal(0.01, 0.003, size=seq_len)) + 0.002,
        ]
    ).astype(np.float32)
    x_exo = rng.normal(0.0, 1.0, size=(seq_len, 19)).astype(np.float32)

    # Strict causality: perturbing indices > s cannot alter sigma on prefix [: s + 1]
    s_cut = 47
    x_endo_pert = x_endo.copy()
    x_endo_pert[s_cut + 1 :, 0] += 0.25

    _, _, _, sigma_prefix = selective_revin_stage1(
        x_endo[: s_cut + 1],
        x_exo[: s_cut + 1],
        vol_mode="ewma",
        ewma_span=20,
    )
    _, _, _, sigma_prefix_pert = selective_revin_stage1(
        x_endo_pert[: s_cut + 1],
        x_exo[: s_cut + 1],
        vol_mode="ewma",
        ewma_span=20,
    )
    assert sigma_prefix == pytest.approx(sigma_prefix_pert, rel=0.0, abs=0.0)

    # End-of-window volatility spike produces larger EWMA sigma than window_std
    x_endo_spike = x_endo.copy()
    x_endo_spike[-5:, 0] = np.array([0.12, -0.14, 0.15, -0.13, 0.16], dtype=np.float32)
    _, _, _, sigma_win = selective_revin_stage1(
        x_endo_spike,
        x_exo,
        vol_mode="window_std",
    )
    _, _, _, sigma_ewma = selective_revin_stage1(
        x_endo_spike,
        x_exo,
        vol_mode="ewma",
        ewma_span=20,
    )
    assert sigma_ewma > sigma_win

    with pytest.raises(ValueError, match="vol_mode"):
        selective_revin_stage1(x_endo, x_exo, vol_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ewma_span"):
        selective_revin_stage1(x_endo, x_exo, vol_mode="ewma", ewma_span=0)


def test_robust_exo_scaler_clipping_and_unclipped_behavior() -> None:
    rng = np.random.default_rng(19)
    t_len, n_tickers = 80, 3
    names = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    rsi_idx = names.index("rsi_14")
    pctb_idx = names.index("bb_pctb_20d")
    stat_idx = names.index("vix_log_level")

    panel = rng.normal(0.0, 1.0, size=(t_len, n_tickers, len(names))).astype(np.float32)
    panel[..., rsi_idx] = 85.0
    panel[..., pctb_idx] = 0.9
    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:50] = True

    panel_outliers = panel.copy()
    panel_outliers[60, 0, stat_idx] = 500.0
    panel_outliers[61, 1, stat_idx] = -500.0

    scaler_clipped = RobustExoScaler(clip_value=10.0).fit(panel, names, train_mask)
    assert scaler_clipped.clip_value == pytest.approx(10.0)
    out_clipped = scaler_clipped.transform(panel_outliers)
    assert out_clipped[60, 0, stat_idx] == pytest.approx(10.0)
    assert out_clipped[61, 1, stat_idx] == pytest.approx(-10.0)
    assert float(out_clipped[..., stat_idx].max()) <= 10.0
    assert float(out_clipped[..., stat_idx].min()) >= -10.0
    # Bounded columns remain in [-1, 1]
    assert np.all((out_clipped[..., rsi_idx] >= -1.0) & (out_clipped[..., rsi_idx] <= 1.0))
    assert np.all((out_clipped[..., pctb_idx] >= -1.0) & (out_clipped[..., pctb_idx] <= 1.0))

    scaler_unclipped = RobustExoScaler(clip_value=None).fit(panel, names, train_mask)
    assert scaler_unclipped.clip_value is None
    out_unclipped = scaler_unclipped.transform(panel_outliers)
    assert out_unclipped[60, 0, stat_idx] > 100.0
    assert out_unclipped[61, 1, stat_idx] < -100.0

    with pytest.raises(ValueError, match="clip_value"):
        RobustExoScaler(clip_value=0.0)
    with pytest.raises(ValueError, match="clip_value"):
        RobustExoScaler(clip_value=-5.0)


def test_selective_revin_zero_drift_denorm_preserves_endo_norm() -> None:
    rng = np.random.default_rng(77)
    x_endo = np.column_stack(
        [
            rng.normal(0.015, 0.02, size=96),
            np.abs(rng.normal(0.018, 0.004, size=96)) + 0.001,
            np.abs(rng.normal(0.016, 0.004, size=96)) + 0.001,
        ]
    ).astype(np.float32)
    x_exo = rng.normal(0.0, 1.0, size=(96, 19)).astype(np.float32)

    endo_std, exo_std, mu_std, sigma_std = selective_revin_stage1(
        x_endo,
        x_exo,
        vol_mode="ewma",
        ewma_span=20,
        zero_drift_denorm=False,
    )
    endo_zero, exo_zero, mu_zero, sigma_zero = selective_revin_stage1(
        x_endo,
        x_exo,
        vol_mode="ewma",
        ewma_span=20,
        zero_drift_denorm=True,
    )
    assert abs(mu_std) > 1e-4
    assert mu_zero == 0.0
    assert sigma_zero == pytest.approx(sigma_std, rel=0.0, abs=0.0)
    np.testing.assert_array_equal(endo_zero, endo_std)
    np.testing.assert_array_equal(exo_zero, exo_std)


@pytest.mark.parametrize("use_exo_instance_norm", [False, True])
@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
def test_timexer_qr_m3_m1_equivalence_and_grad_flow(
    use_exo_instance_norm: bool,
    decoding_mode: str,
) -> None:
    torch.manual_seed(11)
    bsz, seq_len, horizon = 3, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17

    m1 = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M1",
        dropout=0.0,
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        use_exo_instance_norm=use_exo_instance_norm,
    )
    m3 = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        text_gate_init=0.0,
        use_exo_instance_norm=use_exo_instance_norm,
    )
    assert isinstance(m3.final_norm, torch.nn.LayerNorm)
    with torch.no_grad():
        _copy_shared_endo_exo_weights(m1, m3)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo) * 20.0 + 5.0
    x_text = torch.randn(bsz, seq_len, d_text) * 2.0
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01

    for is_train in (False, True):
        m1.train(is_train)
        m3.train(is_train)
        with torch.no_grad():
            out_m1 = m1(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
            out_m3 = m3(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
            raw_m3 = m3._forward_raw(x_endo, x_exo=x_exo, x_text=x_text)
        assert torch.equal(out_m3, out_m1)
        assert raw_m3.shape == (bsz, horizon, len(STAGE1_QUANTILES))
        assert torch.isfinite(raw_m3).all()

    # 1-batch forward/backward finite non-zero gradients
    m3.train()
    y = torch.randn(bsz, horizon) * 0.02
    preds = m3(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    loss, _ = Stage1QuantileHuberLoss()(preds, y)
    assert torch.isfinite(loss)
    m3.zero_grad(set_to_none=True)
    loss.backward()

    grad_norms = [
        float(p.grad.detach().norm().item())
        for p in m3.parameters()
        if p.requires_grad and p.grad is not None
    ]
    missing = [name for name, p in m3.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters missing gradients: {missing}"
    assert all(math.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0


def test_late_fusion_picks_up_forward_raw_and_config_default() -> None:
    torch.manual_seed(23)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17
    backbone = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        mode="M1",
        dropout=0.0,
        use_exo_instance_norm=True,
    )
    wrapper = TimeMMDLateFusionWrapper(
        backbone=backbone,
        seq_len=seq_len,
        horizon=horizon,
        d_text=d_text,
        hidden_dim=32,
        dropout=0.0,
    )
    wrapper.eval()
    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo) * 50.0 + 10.0
    with torch.no_grad():
        std_out = wrapper._forward_backbone_standardized(x_endo, x_exo=x_exo)
        raw_out = backbone._forward_raw(x_endo, x_exo=x_exo)
    assert torch.equal(std_out, raw_out)

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["data=fnspid_stage1", "model=timexer_qr"])
    assert cfg.model.use_exo_instance_norm is False
