"""Sprint 4.13 smoke and mathematical invariant tests for nested multi-scale TimeXerQR heads.

Covers:
- Hard causal receptive-field isolation on ``_encode_multiscale_summaries`` (L_m in [20, 60, 120])
  with and without explicit ``regime_stats`` and active ``use_destat_conditioning=True``.
- ``MultiScaleLowRankMoEHead`` (``head_type='multiscale_lowrank_resmoe'``) and
  ``MultiScaleDirectLinearHead`` (``head_type='multiscale_linear'``) across M1/M3 and HAR on/off.
- Step-0 gradient flow through shared backbone, ``scale_emb``, ``enc_pool_proj``, experts/scale_heads,
  and ``_MultiScaleRegimeRouter``, zero eval quantile crossings, ``fc_out_bias_norm == 0.0``,
  Switch-style ``compute_aux_loss``, and ``B=1`` safe ``get_head_diagnostics``.
- Hydra YAML config parity for ``timexer_qr_lowrank_ms.yaml`` and ``timexer_qr_m1_1_ms.yaml``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import pytest
import scipy.stats
import torch
from omegaconf import OmegaConf
from torch import nn

from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import (
    MultiScaleDirectLinearHead,
    MultiScaleLowRankMoEHead,
    TimeXerQR,
    _LowRankExpert,
    _MultiScaleRegimeRouter,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_grad_finite_positive(tensor: torch.Tensor | None, label: str) -> None:
    assert tensor is not None, f"Expected parameter {label} to exist"
    assert tensor.grad is not None, f"Missing gradient on {label}"
    assert torch.isfinite(tensor.grad).all(), f"Non-finite gradient on {label}"
    assert float(tensor.grad.norm().item()) > 0.0, f"Zero gradient norm on {label}"


def _assert_module_grads_finite_positive(module: nn.Module, label: str) -> None:
    params = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
    assert params, f"Expected trainable parameters in {label}"
    for name, p in params:
        _assert_grad_finite_positive(p, f"{label}.{name}")


def test_multiscale_validation_and_default_contract() -> None:
    """Verify scale_lengths validation, decoding_mode check, and HAR/alpha_res defaults."""
    m_res = TimeXerQR(
        seq_len=120,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        head_type="multiscale_lowrank_resmoe",
        scale_lengths=(20, 60, 120),
    )
    assert m_res.scale_lengths == (20, 60, 120)
    assert m_res.use_har_features is True
    assert m_res.alpha_res == pytest.approx(0.25)
    assert isinstance(m_res.multiscale_lowrank_head, MultiScaleLowRankMoEHead)
    assert m_res.multiscale_linear_head is None
    assert m_res.enc_pool_proj is not None
    assert m_res.scale_emb is not None and m_res.scale_emb.shape == (3, 64)

    m_lin = TimeXerQR(
        seq_len=120,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        head_type="multiscale_linear",
        scale_lengths=[20, 60, 120],
        use_horizon_scale_head=True,
    )
    assert m_lin.scale_lengths == (20, 60, 120)
    assert m_lin.use_har_features is False
    assert m_lin.alpha_res == pytest.approx(0.01)
    assert isinstance(m_lin.multiscale_linear_head, MultiScaleDirectLinearHead)
    assert m_lin.multiscale_lowrank_head is None
    assert m_lin.horizon_scale_head is not None
    assert m_lin.linear_har_proj is None

    for bad_head in ("multiscale_lowrank_resmoe", "multiscale_linear"):
        with pytest.raises(ValueError, match="direct"):
            TimeXerQR(
                seq_len=120,
                patch_len=10,
                patch_stride=5,
                head_type=bad_head,  # type: ignore[arg-type]
                decoding_mode="recursive",
            )

    for bad_scales in (
        (120,),  # len < 2
        (60, 60, 120),  # not strictly increasing
        (60, 20, 120),  # decreasing
        (5, 60, 120),  # < patch_len
        (20, 60, 140),  # > seq_len
        (22, 60, 120),  # (22 - 10) % 5 != 0
    ):
        with pytest.raises(ValueError):
            TimeXerQR(
                seq_len=120,
                patch_len=10,
                patch_stride=5,
                mode="M1",
                head_type="multiscale_lowrank_resmoe",
                scale_lengths=bad_scales,
            )


@pytest.mark.parametrize("provide_regime_stats", [False, True])
@pytest.mark.parametrize("perturb_destat_heads", [False, True])
def test_hard_receptive_field_isolation_across_scales(
    provide_regime_stats: bool,
    perturb_destat_heads: bool,
) -> None:
    """Assert d h^(L_m) / d x_endo[:, :120-L_m, :] == 0.0 identically and trailing window > 0.0."""
    torch.manual_seed(413)
    bsz, seq_len, d_endo, d_exo = 4, 120, 3, 19

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=10,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        head_type="multiscale_lowrank_resmoe",
        scale_lengths=(20, 60, 120),
        exo_embed_mode="tide_gate",
        use_destat_conditioning=True,
        dropout=0.0,
    )
    model.eval()
    assert model.destat_proj is not None

    if perturb_destat_heads:
        # Activate non-zero tau, delta, and FiLM heads so destat_proj actively modulates attention & g_m
        with torch.no_grad():
            for p in model.destat_proj.parameters():
                p.normal_(mean=0.0, std=0.25)

    x_exo = torch.randn(bsz, seq_len, d_exo)
    ext_regime = torch.randn(bsz, 4) if provide_regime_stats else None

    # Check L_1 = 20 (trailing indices 100..119)
    x_endo_20 = torch.randn(bsz, seq_len, d_endo, requires_grad=True)
    resolved_reg_20 = model._resolve_regime_stats(x_endo_20.detach(), None, ext_regime)
    h_scales_20 = model._encode_multiscale_summaries(
        x_endo_20,
        x_exo,
        None,
        resolved_regime=resolved_reg_20,
        regime_stats=ext_regime,
    )
    assert h_scales_20.shape == (bsz, 3, 64)
    h_scales_20[:, 0, :].sum().backward()
    assert x_endo_20.grad is not None
    assert x_endo_20.grad[:, :100, :].abs().max().item() == 0.0
    assert x_endo_20.grad[:, 100:, :].abs().max().item() > 0.0

    # Check L_2 = 60 (trailing indices 60..119)
    x_endo_60 = torch.randn(bsz, seq_len, d_endo, requires_grad=True)
    resolved_reg_60 = model._resolve_regime_stats(x_endo_60.detach(), None, ext_regime)
    h_scales_60 = model._encode_multiscale_summaries(
        x_endo_60,
        x_exo,
        None,
        resolved_regime=resolved_reg_60,
        regime_stats=ext_regime,
    )
    h_scales_60[:, 1, :].sum().backward()
    assert x_endo_60.grad is not None
    assert x_endo_60.grad[:, :60, :].abs().max().item() == 0.0
    assert x_endo_60.grad[:, 60:, :].abs().max().item() > 0.0

    # Check L_3 = 120 (full window 0..119)
    x_endo_120 = torch.randn(bsz, seq_len, d_endo, requires_grad=True)
    resolved_reg_120 = model._resolve_regime_stats(x_endo_120.detach(), None, ext_regime)
    h_scales_120 = model._encode_multiscale_summaries(
        x_endo_120,
        x_exo,
        None,
        resolved_regime=resolved_reg_120,
        regime_stats=ext_regime,
    )
    h_scales_120[:, 2, :].sum().backward()
    assert x_endo_120.grad is not None
    assert x_endo_120.grad[:, :60, :].abs().max().item() > 0.0
    assert x_endo_120.grad[:, 100:, :].abs().max().item() > 0.0


@pytest.mark.parametrize("head_type", ["multiscale_lowrank_resmoe", "multiscale_linear"])
@pytest.mark.parametrize("mode", ["M1", "M3"])
@pytest.mark.parametrize("use_har_features", [False, True])
def test_multiscale_heads_forward_step0_grads_noncrossing_and_b1_diagnostics(
    head_type: Literal["multiscale_lowrank_resmoe", "multiscale_linear"],
    mode: Literal["M1", "M3"],
    use_har_features: bool,
) -> None:
    """Test output shape, 0.0 eval crossings, step-0 gradients, aux loss, and B=1 diagnostics."""
    torch.manual_seed(2026)
    bsz, seq_len, horizon = 4, 120, 10
    d_endo, d_exo, d_text, d_har = 3, 19, 17, 16
    n_q = len(STAGE1_QUANTILES)

    is_res = head_type == "multiscale_lowrank_resmoe"
    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        patch_len=10,
        patch_stride=5,
        mode=mode,
        head_type=head_type,
        scale_lengths=(20, 60, 120),
        exo_embed_mode="tide_gate",
        use_market_gate=True,
        exo_use_variate_emb=True,
        use_har_features=use_har_features,
        d_har=d_har,
        use_destat_conditioning=True,
        use_horizon_scale_head=(not is_res),
        monotonicity_mode=("none" if is_res else "chernozhukov"),
        text_gate_init=(0.2 if mode == "M3" else 0.0),
        alpha_res=0.25,
        beta_smooth=0.05,
        lambda_lb=0.01,
        dropout=0.0,
    )
    model.train()

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text) if mode == "M3" else None
    revin_mu = torch.randn(bsz) * 0.003
    revin_sigma = torch.rand(bsz) * 0.03 + 0.01
    gjr_sigma = torch.rand(bsz, horizon) * 0.04 + 0.01
    anchor_gjr_mu = torch.randn(bsz, horizon) * 0.005
    anchor_z_q = torch.tensor(
        scipy.stats.norm.ppf(STAGE1_QUANTILES).tolist(), dtype=torch.float32
    )
    regime_stats = torch.tensor(
        [
            [-4.3, -0.4, 0.5, 0.4],
            [-3.6, 0.6, -1.1, -0.9],
            [-4.6, -0.7, 0.2, 0.3],
            [-2.8, 1.3, -2.0, -1.7],
        ],
        dtype=torch.float32,
    )
    har_features = (torch.randn(bsz, d_har) * 0.7 + 0.25) if use_har_features else None
    y = torch.randn(bsz, horizon) * 0.03

    criterion = ScaleNormalizedTrapezoidalCRPSLoss(
        quantiles=STAGE1_QUANTILES,
        lambda_cross=(0.0 if is_res else 0.05),
    )

    # Step-0 pure CRPS backward (without aux_loss) -> non-zero finite grads on backbone, router, and heads
    model.zero_grad(set_to_none=True)
    out_train = model(
        x_endo,
        x_exo=x_exo,
        x_text=x_text,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=gjr_sigma,
        regime_stats=regime_stats,
        har_features=har_features,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_z_q=anchor_z_q,
    )
    assert out_train.shape == (bsz, horizon, n_q)
    assert torch.isfinite(out_train).all()
    if is_res:
        assert float(non_crossing_penalty_general(out_train).detach().item()) == 0.0

    crps_loss, _ = criterion(out_train, y, scale_sigma=gjr_sigma)
    assert torch.isfinite(crps_loss)
    crps_loss.backward()

    _assert_module_grads_finite_positive(model.patch_proj, "patch_proj")
    _assert_grad_finite_positive(model.global_token, "global_token")
    _assert_grad_finite_positive(model.scale_emb, "scale_emb")
    assert model.enc_pool_proj is not None
    _assert_module_grads_finite_positive(model.enc_pool_proj, "enc_pool_proj")
    _assert_module_grads_finite_positive(model.layers, "layers")
    _assert_module_grads_finite_positive(model.final_norm, "final_norm")
    assert model.exo_embed is not None
    _assert_module_grads_finite_positive(model.exo_embed, "exo_embed")
    if mode == "M3":
        assert model.text_embed is not None and model.msg_vol_embed is not None
        _assert_module_grads_finite_positive(model.text_embed, "text_embed")
        _assert_module_grads_finite_positive(model.msg_vol_embed, "msg_vol_embed")

    if is_res:
        assert model.multiscale_lowrank_head is not None
        for exp in model.multiscale_lowrank_head.experts:
            assert isinstance(exp, _LowRankExpert)
            assert exp.fc_out.bias is None
        _assert_module_grads_finite_positive(
            model.multiscale_lowrank_head.experts, "multiscale_lowrank_head.experts"
        )
        _assert_module_grads_finite_positive(
            model.multiscale_lowrank_head.expert_norms, "multiscale_lowrank_head.expert_norms"
        )
        assert isinstance(model.multiscale_lowrank_head.router, _MultiScaleRegimeRouter)
        _assert_module_grads_finite_positive(
            model.multiscale_lowrank_head.router, "multiscale_lowrank_head.router"
        )
    else:
        assert model.multiscale_linear_head is not None
        _assert_module_grads_finite_positive(
            model.multiscale_linear_head.scale_heads, "multiscale_linear_head.scale_heads"
        )
        _assert_module_grads_finite_positive(
            model.multiscale_linear_head.scale_norms, "multiscale_linear_head.scale_norms"
        )
        assert isinstance(model.multiscale_linear_head.router, _MultiScaleRegimeRouter)
        _assert_module_grads_finite_positive(
            model.multiscale_linear_head.router, "multiscale_linear_head.router"
        )
        if use_har_features:
            assert model.linear_har_proj is not None
            _assert_module_grads_finite_positive(model.linear_har_proj, "linear_har_proj")

    # Verify compute_aux_loss values & backward gradients independently
    model.zero_grad(set_to_none=True)
    _ = model(
        x_endo,
        x_exo=x_exo,
        x_text=x_text,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=gjr_sigma,
        regime_stats=regime_stats,
        har_features=har_features,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_z_q=anchor_z_q,
    )
    valid_mask = torch.tensor([True, True, False, True])
    aux_loss, aux_metrics = model.compute_aux_loss(valid_mask=valid_mask)
    assert torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
    for key in ("l_aux_total", "l_aux_res", "l_aux_lb", "l_aux_smooth"):
        assert key in aux_metrics and math.isfinite(aux_metrics[key])
    # Switch-style M * sum(pi_bar^2) has minimum 1.0 (uniform 1/M) and maximum M=3.0
    assert 1.0 - 1e-6 <= aux_metrics["l_aux_lb"] <= 3.0 + 1e-6
    if is_res:
        expected_aux = (
            0.25 * aux_metrics["l_aux_res"]
            + 0.05 * aux_metrics["l_aux_smooth"]
            + 0.01 * aux_metrics["l_aux_lb"]
        )
        assert aux_metrics["l_aux_total"] == pytest.approx(expected_aux, rel=1e-5)
    else:
        assert aux_metrics["l_aux_res"] == 0.0
        assert aux_metrics["l_aux_smooth"] == 0.0
        assert aux_metrics["l_aux_total"] == pytest.approx(
            0.01 * aux_metrics["l_aux_lb"], rel=1e-5
        )
    aux_loss.backward()
    active_router = (
        model.multiscale_lowrank_head.router  # type: ignore[union-attr]
        if is_res
        else model.multiscale_linear_head.router  # type: ignore[union-attr]
    )
    _assert_grad_finite_positive(active_router.router_out.weight, "router_out.weight_from_aux")

    # Eval mode: 0.0 quantile crossings AND B=1 diagnostics finite (never NaN!)
    model.eval()
    with torch.no_grad():
        out_eval_b1 = model(
            x_endo[:1],
            x_exo=x_exo[:1],
            x_text=(x_text[:1] if x_text is not None else None),
            revin_mu=revin_mu[:1],
            revin_sigma=revin_sigma[:1],
            gjr_cum_sigma=gjr_sigma[:1],
            regime_stats=regime_stats[:1],
            har_features=(har_features[:1] if har_features is not None else None),
            anchor_gjr_mu=anchor_gjr_mu[:1],
            anchor_z_q=anchor_z_q,
        )
    assert out_eval_b1.shape == (1, horizon, n_q)
    assert torch.isfinite(out_eval_b1).all()
    assert float(non_crossing_penalty_general(out_eval_b1).item()) == 0.0
    assert torch.all(out_eval_b1[..., :-1] <= out_eval_b1[..., 1:])

    diag_b1 = model.get_head_diagnostics()
    expected_keys = [
        "router_entropy",
        "fc_out_bias_norm",
        "pi_mean_scale_20",
        "pi_mean_scale_60",
        "pi_mean_scale_120",
        "pi_std_scale_20",
        "pi_std_scale_60",
        "pi_std_scale_120",
    ]
    if is_res:
        expected_keys.extend(["r_eff_mean_abs", "r_eff_l2"])
    for k in expected_keys:
        assert k in diag_b1, f"Missing diagnostic key {k}"
        assert math.isfinite(diag_b1[k]), f"Non-finite B=1 diagnostic {k}={diag_b1[k]}"
    assert diag_b1["fc_out_bias_norm"] == 0.0
    assert (
        diag_b1["pi_std_scale_20"] == 0.0
        and diag_b1["pi_std_scale_60"] == 0.0
        and diag_b1["pi_std_scale_120"] == 0.0
    )
    pi_sum = (
        diag_b1["pi_mean_scale_20"]
        + diag_b1["pi_mean_scale_60"]
        + diag_b1["pi_mean_scale_120"]
    )
    assert pi_sum == pytest.approx(1.0, abs=1e-5)


def test_scale_expert_specialization_and_hydra_configs() -> None:
    """Verify scale-m expert isolation, M2/panel forward, and Hydra YAML config instantiation."""
    torch.manual_seed(99)
    head = MultiScaleLowRankMoEHead(
        d_model=32,
        horizon=10,
        quantiles=STAGE1_QUANTILES,
        scale_lengths=(20, 60, 120),
        use_har_features=False,
    )
    # Pin router strictly to scale 0 (L_1 = 20) by zeroing router_out weights and setting bias=[50, -50, -50]
    with torch.no_grad():
        head.router.router_out.weight.zero_()
        head.router.router_out.bias.copy_(torch.tensor([50.0, -50.0, -50.0]))

    h_a = torch.randn(3, 3, 32)
    h_b = h_a.clone()
    h_b[:, 1:, :] += 25.0  # drastically perturb scales 60 and 120 while keeping scale 20 fixed
    reg = torch.zeros(3, 4)
    a_mu = torch.zeros(3, 10)
    a_sig = torch.full((3, 10), 0.02)
    with torch.no_grad():
        q_a = head(h_a, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg)
        q_b = head(h_b, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg)
    assert torch.allclose(q_a, q_b, atol=1e-7)

    # Panel wrapper + M2 mode receptive-field & shape check
    m_m2 = TimeXerQR(
        seq_len=120,
        horizon=10,
        d_endo=3,
        d_exo=19,
        d_text=17,
        patch_len=10,
        patch_stride=5,
        mode="M2",
        head_type="multiscale_linear",
        scale_lengths=(20, 60, 120),
        use_cross_sectional_attn=True,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        q_panel = m_m2.forward_panel(
            torch.randn(2, 3, 120, 3),
            x_exo=torch.randn(2, 3, 120, 19),
            x_text=torch.randn(2, 3, 120, 17),
            revin_mu=torch.zeros(2, 3),
            revin_sigma=torch.full((2, 3), 0.02),
        )
    assert q_panel.shape == (2, 3, 10, len(STAGE1_QUANTILES))
    assert float(non_crossing_penalty_general(q_panel).item()) == 0.0

    # Verify Hydra YAML configs
    cfg_lr = OmegaConf.load(REPO_ROOT / "configs" / "model" / "timexer_qr_lowrank_ms.yaml")
    assert cfg_lr.name == "timexer_qr_lowrank_ms"
    assert cfg_lr.variant == "timexer_qr"
    assert cfg_lr.mode == "M1"
    assert cfg_lr.head_type == "multiscale_lowrank_resmoe"
    assert list(cfg_lr.scale_lengths) == [20, 60, 120]
    assert cfg_lr.exo_embed_mode == "tide_gate"
    assert cfg_lr.use_market_gate is True
    assert cfg_lr.exo_use_variate_emb is True
    assert cfg_lr.use_har_features is False
    assert cfg_lr.use_destat_conditioning is True
    assert cfg_lr.use_horizon_scale_head is False
    assert float(cfg_lr.alpha_res) == pytest.approx(0.25)
    assert float(cfg_lr.beta_smooth) == pytest.approx(0.05)
    assert float(cfg_lr.lambda_lb) == pytest.approx(0.01)
    assert cfg_lr.monotonicity_mode == "none"
    assert cfg_lr.loss.kind == "crps_norm"
    assert float(cfg_lr.loss.lambda_cross) == 0.0

    cfg_m11 = OmegaConf.load(REPO_ROOT / "configs" / "model" / "timexer_qr_m1_1_ms.yaml")
    assert cfg_m11.name == "timexer_qr_m1_1_ms"
    assert cfg_m11.variant == "timexer_qr"
    assert cfg_m11.mode == "M1"
    assert cfg_m11.head_type == "multiscale_linear"
    assert cfg_m11.decoding_mode == "direct"
    assert list(cfg_m11.scale_lengths) == [20, 60, 120]
    assert cfg_m11.exo_embed_mode == "tide_gate"
    assert cfg_m11.use_market_gate is True
    assert cfg_m11.exo_use_variate_emb is True
    assert cfg_m11.use_har_features is False
    assert cfg_m11.use_destat_conditioning is True
    assert cfg_m11.use_horizon_scale_head is True
    assert float(cfg_m11.lambda_lb) == pytest.approx(0.01)
    assert cfg_m11.monotonicity_mode == "chernozhukov"
    assert cfg_m11.chernozhukov_sort_eval_only is True
    assert cfg_m11.loss.kind == "crps_norm"
    assert float(cfg_m11.loss.lambda_cross) == pytest.approx(0.05)
    assert cfg_m11.loss.scale_cross_by_delta_tau is True
