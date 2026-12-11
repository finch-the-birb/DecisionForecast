"""Sprint 4.9 smoke and mathematical invariant tests for TimeXerQR IQF-ResMoE, TiDE+MASTER exo, Pre-LN, L=60, and CS attention."""

from __future__ import annotations

import math

import pytest
import scipy.stats
import torch

from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedTrapezoidalCRPSLoss,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import (
    IQFResidualMoEHead,
    SparseCrossSectionalBlock,
    TimeXerQR,
    _IQFExpert,
    _TiDEMarketExogenousEncoder,
)

pytestmark = pytest.mark.smoke


def _copy_shared_weights(src: TimeXerQR, dst: TimeXerQR) -> None:
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    for name, tensor in src_state.items():
        if name in dst_state and dst_state[name].shape == tensor.shape:
            dst_state[name].copy_(tensor)


def test_patch_divisibility_guard_lookback60_and_sprint48_param_invariant() -> None:
    """Verify strict patch divisibility guard, L=60/L=96 patch counts, and exact 186,622 HTQF param invariant."""
    for bad_seq, bad_p, bad_s in ((60, 16, 8), (95, 16, 8), (60, 10, 7)):
        with pytest.raises(ValueError, match="divisible by patch_stride"):
            TimeXerQR(seq_len=bad_seq, patch_len=bad_p, patch_stride=bad_s, mode="M1")

    with pytest.raises(ValueError, match="decoding_mode='direct'"):
        TimeXerQR(head_type="iqf_resmoe", decoding_mode="recursive")
    with pytest.raises(ValueError, match="exo_embed_mode"):
        TimeXerQR(exo_embed_mode="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="market_gate_temp"):
        TimeXerQR(exo_embed_mode="tide_gate", market_gate_temp=0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        IQFResidualMoEHead(d_model=32, horizon=7, quantiles=(0.1, 0.5, 0.5, 0.9))

    # Exact Sprint 4.8 parameter count invariant (186,622 with destat=True; 180,721 with destat=False)
    m_htqf_cs = TimeXerQR(
        seq_len=96,
        horizon=10,
        d_model=64,
        mode="M1",
        head_type="htqf_residual",
        use_cross_sectional_attn=True,
        use_destat_conditioning=True,
    )
    assert m_htqf_cs.enc_pool_proj is None
    assert m_htqf_cs.iqf_head is None
    assert sum(p.numel() for p in m_htqf_cs.parameters()) == 186_622

    # Verify (96, 16, 8) -> 11, (60, 10, 5) -> 11, (60, 5, 5) -> 12 forward + backward smoke
    configs = [
        (96, 16, 8, 11),
        (60, 10, 5, 11),
        (60, 5, 5, 12),
    ]
    for seq_len, patch_len, patch_stride, expected_np in configs:
        torch.manual_seed(100 + seq_len + patch_len)
        bsz, horizon = 2, 7
        model = TimeXerQR(
            seq_len=seq_len,
            horizon=horizon,
            patch_len=patch_len,
            patch_stride=patch_stride,
            mode="M1",
            head_type="iqf_resmoe",
            exo_embed_mode="tide_gate",
        )
        assert model.n_patches == expected_np
        model.train()

        x_endo = torch.randn(bsz, seq_len, 3)
        x_exo = torch.randn(bsz, seq_len, 19)
        mu = torch.zeros(bsz)
        sigma = torch.ones(bsz) * 0.02
        y = torch.randn(bsz, horizon) * 0.02

        preds = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
        assert preds.shape == (bsz, horizon, len(STAGE1_QUANTILES))
        assert torch.isfinite(preds).all()

        loss_pred, _ = Stage1QuantileHuberLoss()(preds, y)
        loss_aux, aux_metrics = model.compute_aux_loss()
        total = loss_pred + loss_aux
        assert torch.isfinite(total)
        assert all(math.isfinite(v) for v in aux_metrics.values())
        total.backward()
        assert model.iqf_head is not None
        for exp in model.iqf_head.experts:
            assert isinstance(exp, _IQFExpert)
            assert exp.fc_out.weight.grad is not None
            assert torch.isfinite(exp.fc_out.weight.grad).all()


def test_epoch0_exact_skewt_anchor_identity_and_100_random_noncrossing_trials() -> None:
    """Verify exact epoch-0 Skew-t anchor reproduction (< 1e-6) and 0.00% crossings across 100 random trials."""
    torch.manual_seed(2026)
    b_dates, n_assets, seq_len, horizon = 2, 3, 60, 7
    bsz = b_dates * n_assets
    n_q = len(STAGE1_QUANTILES)

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="iqf_resmoe",
        exo_embed_mode="tide_gate",
        use_market_gate=True,
        use_cross_sectional_attn=True,
        cs_max_attn_k=0.0,
        cs_use_asset_embeddings=True,
    )

    # Skew-t-like asymmetric non-decreasing standardized quantiles per asset [N, Q]
    base_z = torch.tensor(scipy.stats.norm.ppf(STAGE1_QUANTILES).tolist(), dtype=torch.float32)
    skew_shifts = torch.tensor([[-0.25], [0.0], [0.15]], dtype=torch.float32)
    tail_stretch = torch.where(base_z < 0.0, 1.25 * base_z, 0.92 * base_z).unsqueeze(0)
    anchor_z_q_asset = tail_stretch + skew_shifts * 0.1  # [N, Q], strictly increasing
    assert torch.all(anchor_z_q_asset[:, :-1] < anchor_z_q_asset[:, 1:])

    # 1. Direct forward() epoch-0 exact identity
    x_endo_flat = torch.randn(bsz, seq_len, 3)
    x_exo_flat = torch.randn(bsz, seq_len, 19)
    anchor_mu_flat = torch.randn(bsz, horizon) * 0.015
    anchor_sigma_flat = torch.rand(bsz, horizon) * 0.04 + 0.008
    anchor_z_q_flat = anchor_z_q_asset.repeat(b_dates, 1)  # [B, Q]
    expected_flat = anchor_mu_flat.unsqueeze(-1) + anchor_sigma_flat.unsqueeze(
        -1
    ) * anchor_z_q_flat.unsqueeze(1)

    for is_train in (False, True):
        model.train(is_train)
        with torch.no_grad():
            out_flat = model(
                x_endo_flat,
                x_exo=x_exo_flat,
                revin_mu=torch.randn(bsz) * 0.5,  # must NOT double-add revin_mu
                revin_sigma=torch.rand(bsz) * 0.2 + 0.01,
                anchor_mu=anchor_mu_flat,
                anchor_sigma=anchor_sigma_flat,
                anchor_z_q=anchor_z_q_flat,
            )
        max_err = float((out_flat - expected_flat).abs().max().item())
        assert max_err < 1e-6, f"Epoch-0 direct anchor error {max_err:.3e} >= 1e-6"
        assert torch.all(out_flat[..., :-1] < out_flat[..., 1:])
        assert float(non_crossing_penalty_general(out_flat).item()) == 0.0

    # 2. Panel forward_panel() epoch-0 exact identity with anchor_gjr_mu + gjr_cum_sigma + [N, Q] / [B_dates, N, Q]
    x_endo_panel = x_endo_flat.view(b_dates, n_assets, seq_len, 3)
    x_exo_panel = x_exo_flat.view(b_dates, n_assets, seq_len, 19)
    anchor_gjr_mu = torch.randn(b_dates, n_assets, horizon) * 0.01
    gjr_cum_sigma = torch.rand(b_dates, n_assets, horizon) * 0.05 + 0.01
    # Pass conflicting legacy HTQF anchor_mu/anchor_sigma to verify anchor_gjr_mu + gjr_cum_sigma take precedence
    distractor_mu = anchor_gjr_mu + 5.0
    distractor_sigma = gjr_cum_sigma * 3.0
    expected_panel = anchor_gjr_mu.unsqueeze(-1) + gjr_cum_sigma.unsqueeze(
        -1
    ) * anchor_z_q_asset.view(1, n_assets, 1, n_q)

    model.eval()
    with torch.no_grad():
        out_panel_nq = model.forward_panel(
            x_endo_panel,
            x_exo=x_exo_panel,
            revin_mu=torch.zeros(b_dates, n_assets),
            revin_sigma=torch.ones(b_dates, n_assets) * 0.02,
            gjr_cum_sigma=gjr_cum_sigma,
            anchor_mu=distractor_mu,
            anchor_sigma=distractor_sigma,
            anchor_gjr_mu=anchor_gjr_mu,
            anchor_z_q=anchor_z_q_asset,  # [N, Q] broadcast
        )
        out_panel_bnq = model.forward_panel(
            x_endo_panel,
            x_exo=x_exo_panel,
            revin_mu=torch.zeros(b_dates, n_assets),
            revin_sigma=torch.ones(b_dates, n_assets) * 0.02,
            gjr_cum_sigma=gjr_cum_sigma,
            anchor_gjr_mu=anchor_gjr_mu,
            anchor_z_q=anchor_z_q_asset.unsqueeze(0).expand(b_dates, n_assets, n_q),
        )
    assert float((out_panel_nq - expected_panel).abs().max().item()) < 1e-6
    assert torch.equal(out_panel_nq, out_panel_bnq)

    # 3. 100 randomized weight/input trials -> 0.00% quantile crossings
    head = IQFResidualMoEHead(
        d_model=64,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        n_experts=4,
        hidden_dim=32,
        router_hidden=32,
        d_har=16,
        d_regime=4,
        use_har_features=True,
    )
    for trial in range(100):
        with torch.no_grad():
            for p in head.parameters():
                p.normal_(mean=0.0, std=2.5)
        h_enc = torch.randn(4, 64) * 8.0
        reg = torch.randn(4, 4) * 6.0
        har = torch.randn(4, 16) * 6.0
        a_mu = torch.randn(4, horizon) * 0.1
        a_sig = torch.rand(4, horizon) * 0.15 + 1e-4
        # Include unsorted z_q on odd trials to verify defensive sort on q_anchor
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

    # Extreme +/-500 stress + bfloat16 safety
    with torch.no_grad():
        q_stress = head(
            torch.full((2, 64), 500.0),
            anchor_mu=torch.zeros(2, horizon),
            anchor_sigma=torch.ones(2, horizon) * 0.03,
            regime_stats=torch.full((2, 4), -500.0),
            har_features=torch.full((2, 16), 500.0),
        )
    assert torch.isfinite(q_stress).all()
    assert torch.all(q_stress[..., :-1] < q_stress[..., 1:])


def test_iqf_independent_body_shrink_and_extreme_left_tail_widening() -> None:
    """Verify IQFResidualMoEHead can shrink 90% Winkler width while widening extreme left tail without crossings."""
    torch.manual_seed(7)
    bsz, horizon, d_model = 4, 7, 32
    idx_0005 = STAGE1_QUANTILES.index(0.005)  # 0
    idx_005 = STAGE1_QUANTILES.index(0.05)  # 5
    idx_095 = STAGE1_QUANTILES.index(0.95)  # 12

    head = IQFResidualMoEHead(
        d_model=d_model,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        n_experts=4,
        hidden_dim=32,
        router_hidden=32,
        max_delta_med=0.5,
        max_log_inc=0.6,
    )
    h_enc = torch.randn(bsz, d_model)
    reg = torch.randn(bsz, 4)
    har = torch.randn(bsz, 16)
    a_mu = torch.zeros(bsz, horizon)
    a_sig = torch.full((bsz, horizon), 0.03)

    # Anchor widths at epoch 0
    with torch.no_grad():
        q_anc = head(
            h_enc, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg, har_features=har
        )
    w90_anc = q_anc[..., idx_095] - q_anc[..., idx_005]
    tail_left_anc = q_anc[..., idx_005] - q_anc[..., idx_0005]

    # Optimize head directly toward a target quantile profile with narrower 90% body (0.65x)
    # and much heavier extreme left tail (1.65x), verifying decoupled body/tail flexibility.
    z_base = head._default_z_q.clone()  # [1, 15]
    dq_base = z_base[:, 1:] - z_base[:, :-1]  # [1, 14]
    dq_target = dq_base.clone()
    dq_target[:, idx_0005:idx_005] *= 1.65  # widen [0.005..0.05]
    dq_target[:, idx_005:idx_095] *= 0.65  # shrink [0.05..0.95]
    m_idx = head.median_idx
    left_t = torch.flip(torch.cumsum(torch.flip(dq_target[:, :m_idx], dims=[-1]), dim=-1), dims=[-1])
    right_t = torch.cumsum(dq_target[:, m_idx:], dim=-1)
    z_target = torch.cat([-left_t, torch.zeros(1, 1), right_t], dim=-1)
    q_target = a_sig.unsqueeze(-1) * z_target.unsqueeze(1)  # [B, H, Q]

    opt = torch.optim.AdamW(head.parameters(), lr=5e-2)
    head.train()
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        q_pred = head(
            h_enc, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg, har_features=har
        )
        loss = torch.nn.functional.mse_loss(q_pred, q_target)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        q_fit = head(
            h_enc, anchor_mu=a_mu, anchor_sigma=a_sig, regime_stats=reg, har_features=har
        )
    assert torch.all(q_fit[..., :-1] < q_fit[..., 1:])
    assert float(non_crossing_penalty_general(q_fit).item()) == 0.0

    w90_fit = q_fit[..., idx_095] - q_fit[..., idx_005]
    tail_left_fit = q_fit[..., idx_005] - q_fit[..., idx_0005]
    assert torch.all(w90_fit < 0.72 * w90_anc), (
        f"Expected 90% Winkler width to shrink significantly: {(w90_fit / w90_anc).mean().item():.3f}"
    )
    assert torch.all(tail_left_fit > 1.45 * tail_left_anc), (
        f"Expected extreme left tail to widen significantly: {(tail_left_fit / tail_left_anc).mean().item():.3f}"
    )


def test_full_step0_step1_gradient_flow_all_patches_and_modality_isolation() -> None:
    """Verify step-0 -> step-1 gradient flow across every parameter, all N_p patches, TiDE+MASTER, and router isolation."""
    torch.manual_seed(42)
    b_dates, n_assets = 2, 3
    bsz = b_dates * n_assets
    seq_len, patch_len, patch_stride, horizon = 60, 10, 5, 7

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=3,
        d_exo=19,
        d_text=17,
        mode="M1",
        patch_len=patch_len,
        patch_stride=patch_stride,
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_ff=128,
        dropout=0.0,
        head_type="iqf_resmoe",
        exo_embed_mode="tide_gate",
        use_market_gate=True,
        tide_rank=8,
        macro_exo_dim=7,
        use_destat_conditioning=True,
        n_experts=4,
        iqf_hidden=32,
        router_hidden=32,
        use_har_features=True,
        d_har=16,
    )
    assert model.n_patches == 11
    assert isinstance(model.exo_embed, _TiDEMarketExogenousEncoder)
    assert model.exo_embed.market_gate_proj is not None
    assert model.enc_pool_proj is not None
    assert model.iqf_head is not None

    # Verify MASTER market gate step-0 identity (alpha == 1.0 everywhere -> matches use_market_gate=False)
    model_no_mgate = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        mode="M1",
        patch_len=patch_len,
        patch_stride=patch_stride,
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_ff=128,
        dropout=0.0,
        head_type="iqf_resmoe",
        exo_embed_mode="tide_gate",
        use_market_gate=False,
    )
    with torch.no_grad():
        _copy_shared_weights(model, model_no_mgate)
        sample_exo = torch.randn(bsz, seq_len, 19)
        assert isinstance(model_no_mgate.exo_embed, _TiDEMarketExogenousEncoder)
        assert torch.allclose(model.exo_embed(sample_exo), model_no_mgate.exo_embed(sample_exo), atol=1e-6)

    x_endo = torch.randn(b_dates, n_assets, seq_len, 3)
    x_exo = torch.randn(b_dates, n_assets, seq_len, 19)
    revin_mu = torch.randn(b_dates, n_assets) * 0.005
    revin_sigma = torch.rand(b_dates, n_assets) * 0.03 + 0.01
    gjr_sigma = torch.rand(b_dates, n_assets, horizon) * 0.05 + 0.01
    anchor_gjr_mu = torch.randn(b_dates, n_assets, horizon) * 0.01
    anchor_z_q = torch.tensor(
        scipy.stats.norm.ppf(STAGE1_QUANTILES).tolist(), dtype=torch.float32
    ).unsqueeze(0).repeat(n_assets, 1)
    regime_stats = torch.randn(b_dates, n_assets, 4)
    har_features = torch.randn(b_dates, n_assets, 16)
    valid_mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    y = torch.randn(b_dates, n_assets, horizon) * 0.04

    criterion = ScaleNormalizedTrapezoidalCRPSLoss(quantiles=STAGE1_QUANTILES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Step 0: prediction loss unfreezes all K=4 expert fc_out layers; compute_aux_loss updates router
    model.train()
    optimizer.zero_grad(set_to_none=True)
    preds0 = model.forward_panel(
        x_endo,
        x_exo=x_exo,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=gjr_sigma,
        regime_stats=regime_stats,
        har_features=har_features,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_z_q=anchor_z_q,
        is_tradable=valid_mask,
    )
    loss_pred0, _ = criterion(preds0, y, valid_mask=valid_mask, scale_sigma=gjr_sigma)
    loss_aux0, aux_m0 = model.compute_aux_loss(valid_mask=valid_mask)
    assert aux_m0["l_aux_res"] == pytest.approx(0.0, abs=1e-12)
    assert aux_m0["l_aux_lb"] > 0.0
    (loss_pred0 + loss_aux0).backward()

    for k, exp in enumerate(model.iqf_head.experts):
        assert isinstance(exp, _IQFExpert)
        assert exp.fc_out.weight.grad is not None
        assert float(exp.fc_out.weight.grad.abs().sum().item()) > 0.0, (
            f"Expert {k} fc_out received zero grad at step 0"
        )
    assert model.iqf_head.router_out.weight.grad is not None
    assert float(model.iqf_head.router_out.weight.grad.abs().sum().item()) > 0.0
    optimizer.step()

    # Verify expert symmetry broke immediately after step 0
    exp0 = model.iqf_head.experts[0]
    exp1 = model.iqf_head.experts[1]
    assert isinstance(exp0, _IQFExpert) and isinstance(exp1, _IQFExpert)
    assert not torch.allclose(exp0.fc_out.weight, exp1.fc_out.weight)

    # Step 1: EVERY parameter in the entire model + EVERY patch slice in x_endo receives finite non-zero grad
    optimizer.zero_grad(set_to_none=True)
    x_endo_grad = x_endo.clone().detach().requires_grad_(True)
    preds1 = model.forward_panel(
        x_endo_grad,
        x_exo=x_exo,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=gjr_sigma,
        regime_stats=regime_stats,
        har_features=har_features,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_z_q=anchor_z_q,
        is_tradable=valid_mask,
    )
    loss_pred1, _ = criterion(preds1, y, valid_mask=valid_mask, scale_sigma=gjr_sigma)
    loss_aux1, aux_m1 = model.compute_aux_loss(valid_mask=valid_mask)
    assert aux_m1["l_aux_res"] > 0.0
    assert aux_m1["l_aux_total"] > 0.0
    (loss_pred1 + loss_aux1).backward()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"None grad on step 1 for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on step 1 for {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad on step 1 for {name}"

    assert x_endo_grad.grad is not None
    assert torch.isfinite(x_endo_grad.grad).all()
    for p_idx in range(model.n_patches):
        start = p_idx * patch_stride
        end = start + patch_len
        patch_grad_mass = float(x_endo_grad.grad[:, :, start:end, :].abs().sum().item())
        assert patch_grad_mass > 0.0, f"Zero input gradient on patch {p_idx} [{start}:{end}]"

    # Verify modality isolation: extreme regime/HAR shocks NEVER alter expert raw outputs
    model.eval()
    with torch.no_grad():
        h_test = torch.randn(4, 64)
        calm_reg = torch.tensor([[-4.2, -1.0, 0.2, 0.1]] * 4, dtype=torch.float32)
        crisis_reg = torch.tensor([[-2.4, 1.8, -2.5, -3.0]] * 4, dtype=torch.float32)
        calm_har = torch.linspace(-0.5, 0.5, 16).unsqueeze(0).repeat(4, 1)
        crisis_har = torch.linspace(8.0, -4.0, 16).unsqueeze(0).repeat(4, 1)
        exp_calm = torch.stack(
            [exp(model.iqf_head.expert_norm(h_test)) for exp in model.iqf_head.experts], dim=1
        )
        _ = model.iqf_head(
            h_test,
            anchor_mu=torch.zeros(4, horizon),
            anchor_sigma=torch.ones(4, horizon) * 0.02,
            regime_stats=calm_reg,
            har_features=calm_har,
        )
        pi_calm = model.iqf_head._last_pi.clone()  # type: ignore[union-attr]
        _ = model.iqf_head(
            h_test,
            anchor_mu=torch.zeros(4, horizon),
            anchor_sigma=torch.ones(4, horizon) * 0.02,
            regime_stats=crisis_reg,
            har_features=crisis_har,
        )
        pi_shock = model.iqf_head._last_pi.clone()  # type: ignore[union-attr]
        exp_shock = torch.stack(
            [exp(model.iqf_head.expert_norm(h_test)) for exp in model.iqf_head.experts], dim=1
        )
    assert torch.equal(exp_calm, exp_shock)
    assert not torch.allclose(pi_calm, pi_shock, atol=1e-5)

    # All-False valid_mask edge case on forward_panel + compute_aux_loss returns finite 0.0 safely
    all_false = torch.zeros_like(valid_mask)
    model.train()
    _ = model.forward_panel(x_endo, x_exo=x_exo, is_tradable=all_false)
    zero_aux, zero_m = model.compute_aux_loss(valid_mask=all_false)
    assert torch.isfinite(zero_aux) and float(zero_aux.item()) == 0.0
    assert zero_m == {"l_aux_total": 0.0, "l_aux_res": 0.0, "l_aux_lb": 0.0}

    # Non-iqf_resmoe model compute_aux_loss returns zero scalar on model device
    zero_htqf, m_htqf = TimeXerQR(mode="M0").compute_aux_loss()
    assert float(zero_htqf.item()) == 0.0 and m_htqf["l_aux_total"] == 0.0


def test_sparse_cs_block_asset_embeddings_and_per_date_independence() -> None:
    """Verify SparseCrossSectionalBlock(use_asset_embeddings=True, max_attn_k=0.0) per-date independence."""
    torch.manual_seed(99)
    b_dates, n_assets, d_model = 3, 5, 32

    with pytest.raises(ValueError, match="max_assets"):
        SparseCrossSectionalBlock(
            d_model=d_model, n_heads=4, max_attn_k=0.0, use_asset_embeddings=True, max_assets=4
        )(torch.randn(2, 5, d_model))

    block = SparseCrossSectionalBlock(
        d_model=d_model,
        n_heads=4,
        dropout=0.0,
        max_attn_k=0.0,
        use_asset_embeddings=True,
        max_assets=16,
    )
    assert block.asset_emb is not None

    g_panel = torch.randn(b_dates, n_assets, d_model)
    is_tradable = torch.tensor(
        [
            [True, True, False, True, True],
            [True, False, True, False, True],
            [False, True, True, True, True],
        ],
        dtype=torch.bool,
    )

    # 1. Step-0 exact bypass (cs_gate == 0) despite non-zero asset_emb
    block.eval()
    with torch.no_grad():
        out_step0 = block(g_panel, is_tradable=is_tradable)
    assert torch.equal(out_step0, g_panel)

    # 2. Open cs_gate: verify modifying/shuffling date b=1 or b=2 has ZERO effect on date b=0
    with torch.no_grad():
        block.cs_gate.fill_(0.75)
        out_orig = block(g_panel, is_tradable=is_tradable)

        g_pert = g_panel.clone()
        g_pert[1] = g_panel[1, torch.tensor([4, 2, 0, 3, 1])] * 50.0 - 12.0
        g_pert[2] = torch.randn_like(g_panel[2]) * 100.0
        mask_pert = is_tradable.clone()
        mask_pert[1] = torch.tensor([False, False, True, True, False])
        mask_pert[2] = torch.zeros(n_assets, dtype=torch.bool)
        out_pert = block(g_pert, is_tradable=mask_pert)

    assert torch.allclose(out_orig[0], out_pert[0], atol=1e-7), (
        f"Date b=0 leaked across batch when max_attn_k=0.0: "
        f"max diff={(out_orig[0] - out_pert[0]).abs().max().item()}"
    )
    assert not torch.allclose(out_orig[1], out_pert[1], atol=1e-4)

    # 3. Verify asset embeddings break symmetry for identical per-ticker inputs and receive non-zero grads
    g_identical = torch.ones(1, 3, d_model, requires_grad=True)
    block.train()
    block.zero_grad(set_to_none=True)
    out_ident = block(g_identical)
    assert not torch.allclose(out_ident[0, 0], out_ident[0, 1], atol=1e-5)
    (out_ident[0, 0].sum() - out_ident[0, 2].sum()).backward()
    assert block.asset_emb.weight.grad is not None
    assert torch.isfinite(block.asset_emb.weight.grad).all()
    assert float(block.asset_emb.weight.grad[:3].abs().sum().item()) > 0.0
    assert float(block.asset_emb.weight.grad[3:].abs().sum().item()) == 0.0


def test_pre_ln_m3_equals_m1_at_zero_text_gate_with_iqf_and_tide() -> None:
    """Verify Pre-LN encoder preserves exact M3 == M1 equivalence at text_gate=0 with TiDE + IQF-ResMoE."""
    torch.manual_seed(17)
    bsz, seq_len, horizon = 3, 60, 7
    m1 = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M1",
        dropout=0.0,
        head_type="iqf_resmoe",
        exo_embed_mode="tide_gate",
    )
    m3 = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        patch_len=10,
        patch_stride=5,
        mode="M3",
        dropout=0.0,
        text_gate_init=0.0,
        head_type="iqf_resmoe",
        exo_embed_mode="tide_gate",
    )
    with torch.no_grad():
        # Unfreeze expert fc_out weights identically so predictions actively depend on h_enc
        assert m1.iqf_head is not None
        for exp in m1.iqf_head.experts:
            assert isinstance(exp, _IQFExpert)
            exp.fc_out.weight.normal_(0.0, 0.1)
            exp.fc_out.bias.normal_(0.0, 0.05)
        _copy_shared_weights(m1, m3)

    x_endo = torch.randn(bsz, seq_len, 3)
    x_exo = torch.randn(bsz, seq_len, 19)
    x_text = torch.randn(bsz, seq_len, 17) * 3.0
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.03 + 0.01

    for is_train in (False, True):
        m1.train(is_train)
        m3.train(is_train)
        with torch.no_grad():
            out_m1 = m1(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
            out_m3 = m3(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
        assert torch.equal(out_m3, out_m1)
