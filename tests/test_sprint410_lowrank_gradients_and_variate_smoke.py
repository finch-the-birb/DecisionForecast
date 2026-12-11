"""Sprint 4.10 smoke and mathematical invariant tests for LowRankResidualMoEHead, step-0 gradient flow, variate identity disambiguation, and per-horizon baseline channel aggregation."""

from __future__ import annotations

import copy
import math

import pytest
import scipy.stats
import torch
from torch import nn

from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    iTransformerQR,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import (
    LowRankResidualMoEHead,
    TimeXerQR,
    _LowRankExpert,
    _TiDEMarketExogenousEncoder,
)

pytestmark = pytest.mark.smoke


def _assert_module_grads_finite_positive(module: nn.Module, label: str) -> None:
    params = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
    assert params, f"Expected trainable parameters in {label}"
    for name, p in params:
        assert p.grad is not None, f"Missing batch-0 gradient on {label}.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite batch-0 gradient on {label}.{name}"
        grad_norm = float(p.grad.norm().item())
        assert grad_norm > 0.0, f"Zero batch-0 gradient norm on {label}.{name}"


def _assert_param_grad_finite_positive(param: nn.Parameter | None, label: str) -> None:
    assert param is not None, f"Expected parameter {label} to exist"
    assert param.grad is not None, f"Missing batch-0 gradient on {label}"
    assert torch.isfinite(param.grad).all(), f"Non-finite batch-0 gradient on {label}"
    assert float(param.grad.norm().item()) > 0.0, f"Zero batch-0 gradient norm on {label}"


def test_zero_step0_gradient_deadlock_mandatory_audit_gate() -> None:
    """Verify 1 single batch-0 pure CRPS backward (all aux losses 0.0, zero prior steps) yields strictly positive finite grads everywhere."""
    torch.manual_seed(410)
    bsz, seq_len, horizon = 4, 60, 10
    d_endo, d_exo, d_har = 3, 19, 16

    model = TimeXerQR(
        mode="M1",
        head_type="lowrank_resmoe",
        exo_embed_mode="tide_gate",
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=10,
        patch_stride=5,
        dropout=0.0,
        lambda_lb=0.0,
        alpha_res=0.0,
        beta_smooth=0.0,
    )
    model.train()

    assert model.lowrank_head is not None
    assert model.enc_pool_proj is not None
    assert isinstance(model.exo_encoder, _TiDEMarketExogenousEncoder)
    assert model.exo_encoder is model.exo_embed
    assert model.exo_encoder.variate_id_emb is not None
    assert model.exo_encoder.pool_scale_emb is not None

    # Confirm zero output bias (bias=False) and distinct non-zero initial expert output weights
    for k, exp in enumerate(model.lowrank_head.experts):
        assert isinstance(exp, _LowRankExpert)
        assert exp.fc_out.bias is None, f"Expert {k} fc_out must have bias=False"
        assert float(exp.fc_out.weight.norm().item()) > 0.0
    exp0 = model.lowrank_head.experts[0]
    exp1 = model.lowrank_head.experts[1]
    assert isinstance(exp0, _LowRankExpert) and isinstance(exp1, _LowRankExpert)
    assert not torch.allclose(exp0.fc_out.weight, exp1.fc_out.weight)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    revin_mu = torch.randn(bsz) * 0.003
    revin_sigma = torch.rand(bsz) * 0.03 + 0.01
    gjr_sigma = torch.rand(bsz, horizon) * 0.04 + 0.01
    anchor_gjr_mu = torch.randn(bsz, horizon) * 0.01
    anchor_z_q = torch.tensor(
        scipy.stats.norm.ppf(STAGE1_QUANTILES).tolist(), dtype=torch.float32
    )
    regime_stats = torch.tensor(
        [
            [-4.2, -0.3, 0.4, 0.3],
            [-3.7, 0.5, -1.2, -1.0],
            [-4.5, -0.8, 0.1, 0.2],
            [-2.9, 1.4, -2.1, -1.8],
        ],
        dtype=torch.float32,
    )
    har_features = torch.randn(bsz, d_har) * 0.8 + 0.2
    y = torch.randn(bsz, horizon) * 0.035

    criterion = ScaleNormalizedTrapezoidalCRPSLoss(
        quantiles=STAGE1_QUANTILES, lambda_cross=0.0
    )

    # Pure CRPS loss on batch 0 WITHOUT aux_loss and WITHOUT any prior optimizer step
    model.zero_grad(set_to_none=True)
    preds = model(
        x_endo,
        x_exo=x_exo,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=gjr_sigma,
        regime_stats=regime_stats,
        har_features=har_features,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_z_q=anchor_z_q,
    )
    assert preds.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(preds).all()

    loss_crps, _ = criterion(preds, y, scale_sigma=gjr_sigma)
    assert torch.isfinite(loss_crps)
    loss_crps.backward()

    # Mandatory audit assertions across every required module and parameter group
    _assert_module_grads_finite_positive(model.patch_proj, "patch_proj")
    _assert_module_grads_finite_positive(model.layers[0], "layers[0]")
    assert isinstance(model.layers[-1].ffn, nn.Module)
    _assert_module_grads_finite_positive(model.layers[-1].ffn, "layers[-1].ffn")
    _assert_module_grads_finite_positive(model.enc_pool_proj, "enc_pool_proj")
    _assert_param_grad_finite_positive(
        model.exo_encoder.variate_id_emb, "exo_encoder.variate_id_emb"
    )
    _assert_param_grad_finite_positive(
        model.exo_encoder.pool_scale_emb, "exo_encoder.pool_scale_emb"
    )
    _assert_module_grads_finite_positive(
        model.exo_encoder.var_bottleneck, "exo_encoder.var_bottleneck"
    )
    for k, exp in enumerate(model.lowrank_head.experts):
        assert isinstance(exp, _LowRankExpert)
        assert exp.fc_out.bias is None
        _assert_module_grads_finite_positive(exp.fc1, f"lowrank_head.experts[{k}].fc1")
        _assert_module_grads_finite_positive(exp.fc_out, f"lowrank_head.experts[{k}].fc_out")

    _assert_module_grads_finite_positive(
        model.lowrank_head.router_proj_h, "lowrank_head.router_proj_h"
    )
    _assert_module_grads_finite_positive(
        model.lowrank_head.router_proj_reg, "lowrank_head.router_proj_reg"
    )
    _assert_param_grad_finite_positive(
        model.lowrank_head.router_scale_reg, "lowrank_head.router_scale_reg"
    )
    assert model.lowrank_head.router_proj_har is not None
    _assert_module_grads_finite_positive(
        model.lowrank_head.router_proj_har, "lowrank_head.router_proj_har"
    )
    _assert_param_grad_finite_positive(
        model.lowrank_head.router_scale_har, "lowrank_head.router_scale_har"
    )
    _assert_module_grads_finite_positive(
        model.lowrank_head.router_out, "lowrank_head.router_out"
    )

    # Every trainable parameter in the entire model must have non-zero finite gradient on step 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            _assert_param_grad_finite_positive(param, name)


def test_step0_anchor_closeness_and_100_random_noncrossing_stress_trials() -> None:
    """Verify < 5e-3 * sigma closeness at init_std=1e-3, < 1e-6 at init_std=0.0, and 0.00% crossings across 100 random trials."""
    torch.manual_seed(2026)
    b_dates, n_assets, seq_len, horizon = 2, 3, 60, 10
    bsz = b_dates * n_assets
    n_q = len(STAGE1_QUANTILES)

    with pytest.raises(ValueError, match="decoding_mode='direct'"):
        TimeXerQR(head_type="lowrank_resmoe", decoding_mode="recursive")

    base_z = torch.tensor(scipy.stats.norm.ppf(STAGE1_QUANTILES).tolist(), dtype=torch.float32)
    skew_shifts = torch.tensor([[-0.2], [0.0], [0.15]], dtype=torch.float32)
    anchor_z_q_asset = (
        torch.where(base_z < 0.0, 1.22 * base_z, 0.94 * base_z).unsqueeze(0)
        + skew_shifts * 0.1
    )  # [N, Q]

    x_endo_panel = torch.randn(b_dates, n_assets, seq_len, 3)
    x_exo_panel = torch.randn(b_dates, n_assets, seq_len, 19)
    anchor_gjr_mu = torch.randn(b_dates, n_assets, horizon) * 0.012
    gjr_cum_sigma = torch.rand(b_dates, n_assets, horizon) * 0.04 + 0.01
    regime_panel = torch.randn(b_dates, n_assets, 4)
    har_panel = torch.randn(b_dates, n_assets, 16)
    expected_panel = anchor_gjr_mu.unsqueeze(-1) + gjr_cum_sigma.unsqueeze(
        -1
    ) * anchor_z_q_asset.view(1, n_assets, 1, n_q)

    # 1. Default lowrank_init_std=1e-3: near-exact Skew-t anchor closeness (< 5e-3 * sigma)
    m_default = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="lowrank_resmoe",
        exo_embed_mode="tide_gate",
        lowrank_init_std=1e-3,
    )
    assert m_default.lowrank_head is not None
    # Check deterministic smooth horizon basis [H=10, n_basis=3]
    basis = m_default.lowrank_head._horizon_basis
    assert basis.shape == (horizon, 3)
    assert torch.allclose(basis[:, 0], torch.ones(horizon))
    assert float(basis[0, 1].item()) == pytest.approx(-0.5)
    assert float(basis[-1, 1].item()) == pytest.approx(0.5)
    assert float(basis[0, 2].item()) == pytest.approx(1.0)
    assert float(basis[-1, 2].item()) == pytest.approx(math.exp(-9.0 / 2.5), rel=1e-5)

    for is_train in (False, True):
        m_default.train(is_train)
        with torch.no_grad():
            out_p = m_default.forward_panel(
                x_endo_panel,
                x_exo=x_exo_panel,
                revin_mu=torch.randn(b_dates, n_assets) * 0.2,
                revin_sigma=torch.rand(b_dates, n_assets) * 0.05 + 0.01,
                gjr_cum_sigma=gjr_cum_sigma,
                regime_stats=regime_panel,
                har_features=har_panel,
                anchor_gjr_mu=anchor_gjr_mu,
                anchor_z_q=anchor_z_q_asset,
            )
        rel_err = float(
            ((out_p - expected_panel).abs() / gjr_cum_sigma.unsqueeze(-1)).max().item()
        )
        assert rel_err < 5e-3, f"Expected step-0 error < 5e-3 * sigma, got {rel_err:.4e}"
        assert torch.all(out_p[..., :-1] < out_p[..., 1:])
        assert float(non_crossing_penalty_general(out_p).item()) == 0.0

    # Also check direct 3D forward() closeness at init_std=1e-3
    m_default.eval()
    with torch.no_grad():
        out_flat = m_default(
            x_endo_panel.reshape(bsz, seq_len, 3),
            x_exo=x_exo_panel.reshape(bsz, seq_len, 19),
            anchor_mu=anchor_gjr_mu.reshape(bsz, horizon),
            anchor_sigma=gjr_cum_sigma.reshape(bsz, horizon),
            anchor_z_q=anchor_z_q_asset.repeat(b_dates, 1),
        )
    rel_err_flat = float(
        (
            (out_flat - expected_panel.reshape(bsz, horizon, n_q)).abs()
            / gjr_cum_sigma.reshape(bsz, horizon, 1)
        )
        .max()
        .item()
    )
    assert rel_err_flat < 5e-3

    # 2. Exact zero-init mode (lowrank_init_std=0.0): < 1e-6 anchor reproduction
    m_zero = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="lowrank_resmoe",
        exo_embed_mode="tide_gate",
        lowrank_init_std=0.0,
    )
    m_zero.eval()
    with torch.no_grad():
        out_zero = m_zero.forward_panel(
            x_endo_panel,
            x_exo=x_exo_panel,
            revin_mu=torch.zeros(b_dates, n_assets),
            revin_sigma=torch.ones(b_dates, n_assets) * 0.02,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_panel,
            har_features=har_panel,
            anchor_gjr_mu=anchor_gjr_mu,
            anchor_z_q=anchor_z_q_asset,
        )
    assert float((out_zero - expected_panel).abs().max().item()) < 1e-6

    # 3. 100 random stress trials -> 0.00% quantile crossings everywhere
    head = LowRankResidualMoEHead(
        d_model=64,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        n_experts=4,
        hidden_dim=32,
        router_hidden=32,
        d_har=16,
        d_regime=4,
        use_har_features=True,
        lowrank_modes=4,  # also exercises cosine basis mode k >= 3
    )
    assert head._horizon_basis.shape == (horizon, 4)
    for trial in range(100):
        with torch.no_grad():
            for p in head.parameters():
                p.normal_(mean=0.0, std=2.5)
        h_enc = torch.randn(4, 64) * 8.0
        reg = torch.randn(4, 4) * 6.0
        har = torch.randn(4, 16) * 6.0
        a_mu = torch.randn(4, horizon) * 0.1
        a_sig = torch.rand(4, horizon) * 0.15 + 1e-4
        z_q = (
            torch.randn(4, n_q)
            if trial % 2 == 1
            else torch.sort(torch.randn(4, n_q), dim=-1).values
        )
        for is_train in (True, False):
            head.train(is_train)
            with torch.no_grad():
                q_out = head(
                    h_enc,
                    anchor_mu=a_mu,
                    anchor_sigma=a_sig,
                    regime_stats=reg,
                    har_features=har,
                    anchor_z_q=z_q,
                )
            assert torch.isfinite(q_out).all(), f"Non-finite output on trial {trial}"
            assert torch.all(q_out[..., :-1] < q_out[..., 1:]), f"Crossing on trial {trial}"
            assert float(non_crossing_penalty_general(q_out).item()) == 0.0

    # Extreme +/-500 stress + bfloat16 AMP safety
    head_bf16 = copy.deepcopy(head).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        q_bf16 = head_bf16(
            torch.full((2, 64), 500.0, dtype=torch.bfloat16),
            anchor_mu=torch.zeros(2, horizon, dtype=torch.bfloat16),
            anchor_sigma=torch.full((2, horizon), 0.03, dtype=torch.bfloat16),
            regime_stats=torch.full((2, 4), -500.0, dtype=torch.bfloat16),
            har_features=torch.full((2, 16), 500.0, dtype=torch.bfloat16),
        )
    assert q_bf16.dtype == torch.bfloat16
    assert torch.isfinite(q_bf16).all()
    assert torch.all(q_bf16[..., :-1] <= q_bf16[..., 1:])


def test_decoupled_winkler_body_vs_tail_aux_loss_and_head_diagnostics() -> None:
    """Verify decoupled Winkler [0.05, 0.95] body vs tail flexibility, aux loss terms, and get_head_diagnostics()."""
    torch.manual_seed(77)
    bsz, horizon, d_model = 4, 10, 32
    idx_0005 = STAGE1_QUANTILES.index(0.005)
    idx_005 = STAGE1_QUANTILES.index(0.05)
    idx_095 = STAGE1_QUANTILES.index(0.95)
    idx_099 = STAGE1_QUANTILES.index(0.99)

    head = LowRankResidualMoEHead(
        d_model=d_model,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        n_experts=4,
        hidden_dim=32,
        router_hidden=32,
        init_std=0.0,
        max_delta_med=0.5,
        max_log_inc=0.6,
    )
    h_enc = torch.ones(bsz, d_model)
    reg = torch.tensor([[-4.0, 0.0, 0.0, 0.0]] * bsz, dtype=torch.float32)
    har = torch.ones(bsz, 16) * 0.5
    a_mu = torch.zeros(bsz, horizon)
    a_sig = torch.full((bsz, horizon), 0.03)

    # 1. Regime/HAR router preserves uniform magnitude shifts without cross-feature LayerNorm wipeout
    with torch.no_grad():
        head.router_proj_har.weight.normal_(0.0, 0.3)  # type: ignore[union-attr]
        head.router_out.weight.normal_(0.0, 0.5)
        _ = head(h_enc, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg, har_features=har)
        pi_calm = head._last_pi.clone()  # type: ignore[union-attr]
        # Pure positive constant HAR shock (3x uniform vector) would be wiped to 0 by LayerNorm(16),
        # but elementwise router_scale_har preserves it!
        _ = head(
            h_enc,
            anchor_mu=a_mu,
            anchor_sigma=a_sig,
            regime_stats=reg,
            har_features=har * 4.0,
        )
        pi_har_jump = head._last_pi.clone()  # type: ignore[union-attr]
    assert not torch.allclose(pi_calm, pi_har_jump, atol=1e-4)

    # 2. Exact mask decoupling: exciting ONLY d_left / d_right leaves 90% Winkler width [0.05, 0.95] untouched!
    with torch.no_grad():
        q_anc = head(h_enc, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg, har_features=har)
        w90_anc = q_anc[..., idx_095] - q_anc[..., idx_005]
        left_anc = q_anc[..., idx_005] - q_anc[..., idx_0005]
        right_anc = q_anc[..., idx_099] - q_anc[..., idx_095]

        for exp in head.experts:
            assert isinstance(exp, _LowRankExpert)
            exp.fc1.weight.zero_()
            exp.fc1.bias.fill_(1.0)
            w_out = exp.fc_out.weight.view(head.n_basis, 4, head.hidden_dim)
            w_out.zero_()
            w_out[0, 2, :] = 0.08  # positive d_left (constant horizon mode)
            w_out[0, 3, :] = -0.08  # negative d_right

        q_tail_only = head(
            h_enc, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg, har_features=har
        )
        w90_tail_only = q_tail_only[..., idx_095] - q_tail_only[..., idx_005]
        left_tail_only = q_tail_only[..., idx_005] - q_tail_only[..., idx_0005]
        right_tail_only = q_tail_only[..., idx_099] - q_tail_only[..., idx_095]

    assert torch.allclose(w90_tail_only, w90_anc, atol=1e-7)
    assert torch.all(left_tail_only > 1.25 * left_anc)
    assert torch.all(right_tail_only < 0.80 * right_anc)

    # 3. Verify compute_aux_loss (res_l2 + smooth_l2 + lb_loss) and get_head_diagnostics() on TimeXerQR
    assert TimeXerQR(mode="M0", head_type="linear").get_head_diagnostics() == {}

    model = TimeXerQR(
        seq_len=60,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="lowrank_resmoe",
        exo_embed_mode="tide_gate",
        alpha_res=0.25,
        beta_smooth=0.05,
        lambda_lb=0.05,
    )
    assert model.alpha_res == pytest.approx(0.25)
    assert model.beta_smooth == pytest.approx(0.05)

    x_endo_p = torch.randn(2, 3, 60, 3)
    x_exo_p = torch.randn(2, 3, 60, 19)
    valid_mask = torch.tensor([[True, True, False], [True, False, True]], dtype=torch.bool)
    model.train()
    _ = model.forward_panel(x_endo_p, x_exo=x_exo_p, is_tradable=valid_mask)
    aux_loss, aux_metrics = model.compute_aux_loss(valid_mask=valid_mask)
    assert torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
    for key in ("l_aux_total", "l_aux_res", "l_aux_lb", "l_aux_smooth"):
        assert key in aux_metrics
        assert math.isfinite(aux_metrics[key]) and aux_metrics[key] >= 0.0
    expected_total = (
        0.25 * aux_metrics["l_aux_res"]
        + 0.05 * aux_metrics["l_aux_smooth"]
        + 0.05 * aux_metrics["l_aux_lb"]
    )
    assert aux_metrics["l_aux_total"] == pytest.approx(expected_total, rel=1e-5)

    diag = model.get_head_diagnostics()
    for key in (
        "r_eff_mean_abs",
        "r_eff_l2",
        "fc_out_bias_norm",
        "router_entropy",
        "pi_mean_expert_0",
        "pi_mean_expert_1",
        "pi_mean_expert_2",
        "pi_mean_expert_3",
    ):
        assert key in diag
        assert math.isfinite(diag[key])
    assert diag["fc_out_bias_norm"] == 0.0
    assert diag["r_eff_mean_abs"] > 0.0
    assert diag["r_eff_l2"] > 0.0
    assert diag["router_entropy"] > 0.0
    pi_sum = sum(diag[f"pi_mean_expert_{k}"] for k in range(4))
    assert pi_sum == pytest.approx(1.0, abs=1e-5)

    # All-False valid_mask returns finite 0.0 safely
    all_false = torch.zeros_like(valid_mask)
    _ = model.forward_panel(x_endo_p, x_exo=x_exo_p, is_tradable=all_false)
    zero_aux, zero_m = model.compute_aux_loss(valid_mask=all_false)
    assert torch.isfinite(zero_aux) and float(zero_aux.item()) == 0.0
    assert zero_m == {
        "l_aux_total": 0.0,
        "l_aux_res": 0.0,
        "l_aux_lb": 0.0,
        "l_aux_smooth": 0.0,
    }


def test_variate_disambiguation_and_per_horizon_channel_agg_baselines() -> None:
    """Verify variate_id_emb channel swap sensitivity and DLinearQR/PatchTSTQR per_horizon_channel_agg smoke."""
    torch.manual_seed(99)
    bsz, seq_len, horizon, d_endo, d_exo = 2, 60, 10, 3, 19

    # 1. _TiDEMarketExogenousEncoder variate disambiguation on swapped exogenous channels
    m_var_id = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="lowrank_resmoe",
        exo_embed_mode="tide_gate",
        use_market_gate=False,
        exo_use_variate_emb=True,
        lowrank_init_std=0.5,
    )
    m_no_var_id = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="lowrank_resmoe",
        exo_embed_mode="tide_gate",
        use_market_gate=False,
        exo_use_variate_emb=False,
        lowrank_init_std=0.5,
    )
    with torch.no_grad():
        assert isinstance(m_var_id.exo_encoder, _TiDEMarketExogenousEncoder)
        assert m_var_id.exo_encoder.variate_id_emb is not None
        # Amplify variate_id_emb contrast between channel 0 and 1 so cross-attn disambiguates strongly
        m_var_id.exo_encoder.variate_id_emb[:, 0, :].fill_(0.5)
        m_var_id.exo_encoder.variate_id_emb[:, 1, :].fill_(-0.5)
        src_sd = m_var_id.state_dict()
        dst_sd = m_no_var_id.state_dict()
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
        # Make step_skip & step_mlp symmetric on channels 0 and 1 to isolate pure variate-token disambiguation
        for mod in (m_var_id.exo_encoder, m_no_var_id.exo_encoder):
            assert isinstance(mod, _TiDEMarketExogenousEncoder)
            mod.step_skip.weight[:, 1].copy_(mod.step_skip.weight[:, 0])
            mod.step_mlp[0].weight[:, 1].copy_(mod.step_mlp[0].weight[:, 0])  # type: ignore[index]

    m_var_id.eval()
    m_no_var_id.eval()
    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo) * 2.0
    x_exo_swapped = x_exo.clone()
    x_exo_swapped[:, :, [0, 1]] = x_exo[:, :, [1, 0]]

    with torch.no_grad():
        # Identical channel values produce distinct variate token embeddings ONLY when variate_id_emb is active
        x_exo_ident = x_exo.clone()
        x_exo_ident[:, :, 1] = x_exo_ident[:, :, 0]
        assert isinstance(m_var_id.exo_encoder, _TiDEMarketExogenousEncoder)
        assert isinstance(m_no_var_id.exo_encoder, _TiDEMarketExogenousEncoder)
        tok_no_id = m_no_var_id.exo_encoder(x_exo_ident)
        tok_with_id = m_var_id.exo_encoder(x_exo_ident)
        assert torch.allclose(tok_no_id[:, 0, :], tok_no_id[:, 1, :], rtol=0.0, atol=1e-6)
        assert float((tok_with_id[:, 0, :] - tok_with_id[:, 1, :]).abs().max().item()) > 0.5

        # Swapping channels 0 & 1 leaves anonymous cross-attention invariant, but changes output with variate_id_emb
        out_no_a = m_no_var_id(x_endo, x_exo=x_exo)
        out_no_b = m_no_var_id(x_endo, x_exo=x_exo_swapped)
        out_id_a = m_var_id(x_endo, x_exo=x_exo)
        out_id_b = m_var_id(x_endo, x_exo=x_exo_swapped)
    diff_no_id = float((out_no_a - out_no_b).abs().max().item())
    diff_with_id = float((out_id_a - out_id_b).abs().max().item())
    assert diff_no_id < 1e-6
    assert diff_with_id > 1e-4
    assert diff_with_id > 100.0 * max(diff_no_id, 1e-8)

    # 2. iTransformerQR variate disambiguation (use_variate_emb=False vs True) + backward smoke
    it_anon = iTransformerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        dropout=0.0,
        use_instance_norm=False,
        use_variate_emb=False,
    )
    it_var = iTransformerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        dropout=0.0,
        use_instance_norm=False,
        use_variate_emb=True,
    )
    assert it_anon.variate_id_emb is None
    assert it_var.variate_id_emb is not None
    with torch.no_grad():
        for k, v in it_anon.state_dict().items():
            it_var.state_dict()[k].copy_(v)
    it_anon.eval()
    it_var.eval()
    with torch.no_grad():
        it_anon_a = it_anon(x_endo, x_exo=x_exo)
        it_anon_b = it_anon(x_endo, x_exo=x_exo_swapped)
        it_var_a = it_var(x_endo, x_exo=x_exo)
        it_var_b = it_var(x_endo, x_exo=x_exo_swapped)
    assert torch.allclose(it_anon_a, it_anon_b, atol=1e-6)
    assert not torch.allclose(it_var_a, it_var_b, atol=1e-5)

    it_var.train()
    it_var.zero_grad(set_to_none=True)
    y = torch.randn(bsz, horizon) * 0.02
    loss_it, _ = Stage1QuantileHuberLoss()(it_var(x_endo, x_exo=x_exo), y)
    loss_it.backward()
    _assert_module_grads_finite_positive(it_var, "iTransformerQR(use_variate_emb=True)")

    # 3. DLinearQR(per_horizon_channel_agg=True) & PatchTSTQR(per_horizon_channel_agg=True) forward/backward smoke
    dlinear_h = DLinearQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        individual=True,
        per_horizon_channel_agg=True,
    )
    patchtst_h = PatchTSTQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=10,
        patch_stride=5,
        dropout=0.0,
        use_instance_norm=False,
        per_horizon_channel_agg=True,
    )

    for name, baseline in (("DLinearQR", dlinear_h), ("PatchTSTQR", patchtst_h)):
        assert baseline.channel_agg is None
        assert baseline.channel_agg_h is not None
        assert baseline.channel_agg_bias is not None
        assert baseline.channel_agg_h.shape == (horizon, d_endo + d_exo)
        assert baseline.channel_agg_bias.shape == (horizon, 1)

        baseline.train()
        baseline.zero_grad(set_to_none=True)
        out_b = baseline(
            x_endo,
            x_exo=x_exo,
            revin_mu=torch.zeros(bsz),
            revin_sigma=torch.full((bsz,), 0.02),
        )
        assert out_b.shape == (bsz, horizon, len(STAGE1_QUANTILES))
        assert torch.isfinite(out_b).all()
        loss_b, _ = Stage1QuantileHuberLoss()(out_b, y)
        assert torch.isfinite(loss_b)
        loss_b.backward()
        _assert_module_grads_finite_positive(baseline, f"{name}(per_horizon_channel_agg=True)")

        baseline.eval()
        with torch.no_grad():
            out_panel = baseline.forward_panel(
                x_endo.unsqueeze(0),
                x_exo=x_exo.unsqueeze(0),
                revin_mu=torch.zeros(1, bsz),
                revin_sigma=torch.full((1, bsz), 0.02),
            )
        assert out_panel.shape == (1, bsz, horizon, len(STAGE1_QUANTILES))
        assert torch.isfinite(out_panel).all()
        assert torch.all(out_panel[..., :-1] <= out_panel[..., 1:])
        assert float(non_crossing_penalty_general(out_panel).item()) == 0.0
