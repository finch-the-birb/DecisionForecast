"""Sprint 4.9 smoke tests for Stage 1 neural baseline fixes and weekly-aligned L=60 configs."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    iTransformerQR,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.training.train import build_model

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _assert_all_grads_finite_nonzero(model: nn.Module) -> None:
    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing, f"Parameters missing gradients: {missing}"
    grad_norms = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0, "No trainable parameters found"
    assert all(
        torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ), "Non-finite gradient detected"
    assert sum(grad_norms) > 0.0, "All parameter gradients are zero"


@pytest.mark.smoke
def test_sprint49_hydra_baseline_defaults_and_lookback_interpolation() -> None:
    """Verify Hydra YAML defaults (individual=True, TSLib use_instance_norm=True) and data.* patching."""
    # 1) Default L=96 Stage 1 composition
    cfg_dl = _compose_cfg(["data=fnspid_stage1", "model=dlinear_qr"])
    m_dl = build_model(cfg_dl)
    assert isinstance(m_dl, DLinearQR)
    assert m_dl.individual is True
    assert isinstance(m_dl.linear_seasonal, nn.ModuleList)
    assert isinstance(m_dl.linear_trend, nn.ModuleList)
    assert len(m_dl.linear_seasonal) == m_dl.total_channels

    cfg_pt = _compose_cfg(["data=fnspid_stage1", "model=patchtst_qr"])
    m_pt = build_model(cfg_pt)
    assert isinstance(m_pt, PatchTSTQR)
    assert m_pt.use_instance_norm is True
    assert (m_pt.seq_len, m_pt.patch_len, m_pt.patch_stride, m_pt.n_patches) == (96, 16, 8, 12)

    cfg_it = _compose_cfg(["data=fnspid_stage1", "model=itransformer_qr"])
    m_it = build_model(cfg_it)
    assert isinstance(m_it, iTransformerQR)
    assert m_it.use_instance_norm is True
    assert m_it.seq_len == 96

    # 2) Weekly-aligned L=60 interpolation from data.patch_len & data.patch_stride
    for p_len, p_stride, expected_n_patches in [(10, 5, 12), (5, 5, 13)]:
        cfg_pt_60 = _compose_cfg(
            [
                "data=fnspid_stage1",
                "model=patchtst_qr",
                "data.lookback_T=60",
                f"data.patch_len={p_len}",
                f"data.patch_stride={p_stride}",
            ]
        )
        m_pt_60 = build_model(cfg_pt_60)
        assert isinstance(m_pt_60, PatchTSTQR)
        assert m_pt_60.use_instance_norm is True
        assert (m_pt_60.seq_len, m_pt_60.patch_len, m_pt_60.patch_stride, m_pt_60.n_patches) == (
            60,
            p_len,
            p_stride,
            expected_n_patches,
        )

        cfg_pt_mmd_60 = _compose_cfg(
            [
                "data=fnspid_stage1",
                "model=patchtst_qr_timemmd",
                "data.lookback_T=60",
                f"data.patch_len={p_len}",
                f"data.patch_stride={p_stride}",
                "+model.use_instance_norm=false",
            ]
        )
        m_pt_mmd_60 = build_model(cfg_pt_mmd_60)
        assert isinstance(m_pt_mmd_60, TimeMMDLateFusionWrapper)
        assert isinstance(m_pt_mmd_60.backbone, PatchTSTQR)
        assert m_pt_mmd_60.backbone.use_instance_norm is False
        assert (
            m_pt_mmd_60.backbone.seq_len,
            m_pt_mmd_60.backbone.patch_len,
            m_pt_mmd_60.backbone.patch_stride,
            m_pt_mmd_60.backbone.n_patches,
        ) == (60, p_len, p_stride, expected_n_patches)

    # 3) Explicit model.patch_len / model.patch_stride overrides remain supported
    cfg_pt_override = _compose_cfg(
        [
            "data=fnspid_stage1",
            "model=patchtst_qr",
            "data.lookback_T=32",
            "model.patch_len=8",
            "model.patch_stride=4",
        ]
    )
    m_pt_ov = build_model(cfg_pt_override)
    assert isinstance(m_pt_ov, PatchTSTQR)
    assert (m_pt_ov.seq_len, m_pt_ov.patch_len, m_pt_ov.patch_stride, m_pt_ov.n_patches) == (
        32,
        8,
        4,
        8,
    )


@pytest.mark.smoke
def test_patchtst_qr_strict_patch_divisibility_guard() -> None:
    """Sprint 4.14 TSLib parity: ReplicationPad1d((0, patch_stride)) supports arbitrary stride >= 1."""
    with pytest.raises(ValueError, match="Invalid patching params"):
        PatchTSTQR(seq_len=8, patch_len=16, patch_stride=8)

    # Arbitrary unaligned strides now succeed via TSLib ReplicationPad1d((0, S)) and emit finite [B, H, Q]
    for unaligned_seq, unaligned_p, unaligned_s in [(60, 16, 8), (96, 15, 8), (60, 12, 5)]:
        want_n = (unaligned_seq + unaligned_s - unaligned_p) // unaligned_s + 1
        model_u = PatchTSTQR(
            seq_len=unaligned_seq,
            horizon=10,
            d_endo=3,
            d_exo=19,
            patch_len=unaligned_p,
            patch_stride=unaligned_s,
        )
        assert model_u.n_patches == want_n
        x_endo = torch.randn(2, unaligned_seq, 3)
        x_exo = torch.randn(2, unaligned_seq, 19)
        out_u = model_u(x_endo, x_exo=x_exo)
        assert out_u.shape == (2, 10, len(STAGE1_QUANTILES))
        assert torch.isfinite(out_u).all()

    cfg_unaligned = _compose_cfg(["data=fnspid_stage1", "model=patchtst_qr", "data.lookback_T=60"])
    m_unaligned = build_model(cfg_unaligned)
    assert isinstance(m_unaligned, PatchTSTQR)
    assert m_unaligned.n_patches == (60 + 8 - 16) // 8 + 1

    for seq_len, p_len, p_stride, want_n in [
        (96, 16, 8, 12),
        (32, 8, 4, 8),
        (60, 10, 5, 12),
        (60, 5, 5, 13),
    ]:
        model = PatchTSTQR(
            seq_len=seq_len,
            horizon=10,
            d_endo=3,
            d_exo=19,
            patch_len=p_len,
            patch_stride=p_stride,
            use_instance_norm=False,
        )
        assert model.n_patches == want_n
        # Exact unfold tail alignment: (n_patches - 1) * S + P == L + S
        assert (model.n_patches - 1) * p_stride + p_len == seq_len + p_stride


@pytest.mark.smoke
@pytest.mark.parametrize("model_kind", ["patchtst", "itransformer"])
def test_selective_revin_scale_preservation_patchtst_and_itransformer(model_kind: str) -> None:
    """Defect #7: use_instance_norm=False preserves positive volatility/VIX scale & level shifts."""
    torch.manual_seed(49)
    bsz, seq_len, horizon, d_endo, d_exo = 2, 60, 10, 3, 19

    if model_kind == "patchtst":
        m_preserve: nn.Module = PatchTSTQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=10,
            patch_stride=5,
            dropout=0.0,
            use_instance_norm=False,
        )
        m_wipe: nn.Module = PatchTSTQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=10,
            patch_stride=5,
            dropout=0.0,
            use_instance_norm=True,
        )
    else:
        m_preserve = iTransformerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            dropout=0.0,
            use_instance_norm=False,
        )
        m_wipe = iTransformerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            dropout=0.0,
            use_instance_norm=True,
        )

    m_wipe.load_state_dict(copy.deepcopy(m_preserve.state_dict()))
    m_preserve.eval()
    m_wipe.eval()

    x_endo = torch.randn(bsz, seq_len, d_endo)
    # Non-negative Selective-RevIN volatility channels: parkinson_vol (idx 1), gk_vol (idx 2)
    x_endo[:, :, 1] = torch.abs(torch.randn(bsz, seq_len)) * 0.8 + 0.5
    x_endo[:, :, 2] = torch.abs(torch.randn(bsz, seq_len)) * 0.7 + 0.4
    x_exo = torch.randn(bsz, seq_len, d_exo) * 0.6
    # Stationary RobustExoScaler VIX channel (idx 16)
    x_exo[:, :, 16] = torch.abs(torch.randn(bsz, seq_len)) * 0.9 + 0.3

    # Positive affine regime jump (3x scale + +2.0 positive level shift) in vol & VIX channels
    x_endo_stressed = x_endo.clone()
    x_endo_stressed[:, :, 1] = 3.0 * x_endo[:, :, 1] + 2.0
    x_endo_stressed[:, :, 2] = 3.0 * x_endo[:, :, 2] + 2.0
    x_exo_stressed = x_exo.clone()
    x_exo_stressed[:, :, 16] = 3.0 * x_exo[:, :, 16] + 2.0

    with torch.no_grad():
        out_preserve_calm = m_preserve(x_endo, x_exo=x_exo)
        out_preserve_stress = m_preserve(x_endo_stressed, x_exo=x_exo_stressed)
        diff_preserve = float((out_preserve_stress - out_preserve_calm).abs().max().item())

        out_wipe_calm = m_wipe(x_endo, x_exo=x_exo)
        out_wipe_stress = m_wipe(x_endo_stressed, x_exo=x_exo_stressed)
        diff_wipe = float((out_wipe_stress - out_wipe_calm).abs().max().item())

    # Instance norm wipes out per-channel affine positive scale+offset shifts (~0 up to eps=1e-5),
    # whereas use_instance_norm=False preserves them strongly.
    assert diff_wipe < 1e-4, f"Expected instance norm to wipe out affine scale shift, got {diff_wipe}"
    assert diff_preserve > 1e-2, (
        f"Expected use_instance_norm=False to respond to vol/VIX scale shift, got {diff_preserve}"
    )
    assert diff_preserve > 100.0 * max(diff_wipe, 1e-8)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "spec",
    [
        "patchtst_p10_s5",
        "patchtst_p5_s5",
        "itransformer_l60",
        "dlinear_indiv_l60",
    ],
)
def test_weekly_aligned_lookback60_forward_backward_smoke(spec: str) -> None:
    """Full 1-batch forward/backward finite non-zero grad smoke for weekly-aligned L=60 baselines."""
    torch.manual_seed(60)
    bsz, seq_len, horizon = 2, 60, 10
    d_endo, d_exo = 3, 19
    n_quantiles = len(STAGE1_QUANTILES)

    if spec == "patchtst_p10_s5":
        model: nn.Module = PatchTSTQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=10,
            patch_stride=5,
            use_instance_norm=False,
        )
    elif spec == "patchtst_p5_s5":
        model = PatchTSTQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            patch_len=5,
            patch_stride=5,
            use_instance_norm=False,
        )
    elif spec == "itransformer_l60":
        model = iTransformerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            use_instance_norm=False,
        )
    else:
        model = DLinearQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            individual=True,
        )

    model.train()
    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    mu = torch.randn(bsz) * 0.005
    sigma = torch.rand(bsz) * 0.04 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    out = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    assert out.shape == (bsz, horizon, n_quantiles)
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, metrics = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())

    model.zero_grad(set_to_none=True)
    loss.backward()
    _assert_all_grads_finite_nonzero(model)

    # Panel wrapper + eval() Chernozhukov non-crossing check at L=60
    model.eval()
    x_endo_p = torch.randn(2, 3, seq_len, d_endo)
    x_exo_p = torch.randn(2, 3, seq_len, d_exo)
    mu_p = torch.randn(2, 3) * 0.005
    sigma_p = torch.rand(2, 3) * 0.04 + 0.01
    with torch.no_grad():
        out_p = model.forward_panel(  # type: ignore[operator]
            x_endo_p, x_exo=x_exo_p, revin_mu=mu_p, revin_sigma=sigma_p
        )
    assert out_p.shape == (2, 3, horizon, n_quantiles)
    assert torch.isfinite(out_p).all()
    assert torch.all(out_p[..., :-1] <= out_p[..., 1:])
    assert float(non_crossing_penalty_general(out_p)) == 0.0
