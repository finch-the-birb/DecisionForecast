"""Smoke and mathematical invariant tests for Sprint 4.8 HTQFResidualHead and SparseCrossSectionalBlock."""

from __future__ import annotations

import math

import pytest
import scipy.stats
import torch

from src.models.baselines_neural import TimeMMDLateFusionWrapper
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import (
    HTQFResidualHead,
    SparseCrossSectionalBlock,
    TimeXerQR,
)

pytestmark = pytest.mark.smoke


def _analytical_htqf(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    z_tau: torch.Tensor,
    htqf_a: float = 4.0,
) -> torch.Tensor:
    """Exact Yan (2018) Eqs. (6)-(9) HTQF formula for test verification."""
    arg_u = (u.unsqueeze(-1) * z_tau / htqf_a).clamp(-12.0, 12.0)
    arg_v = (-v.unsqueeze(-1) * z_tau / htqf_a).clamp(-12.0, 12.0)
    psi = 0.25 * z_tau * (torch.exp(arg_u) + 1.0) * (torch.exp(arg_v) + 1.0)
    return mu.unsqueeze(-1) + sigma.clamp_min(1e-6).unsqueeze(-1) * psi


def _copy_shared_timexer_weights(src: TimeXerQR, dst: TimeXerQR) -> None:
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    for name, tensor in src_state.items():
        if name in dst_state:
            dst_state[name].copy_(tensor)


def test_constructor_validation_and_param_counts() -> None:
    with pytest.raises(ValueError, match="head_type"):
        TimeXerQR(head_type="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decoding_mode='direct'"):
        TimeXerQR(head_type="htqf_residual", decoding_mode="recursive")
    with pytest.raises(ValueError, match="htqf_a"):
        TimeXerQR(head_type="htqf_residual", htqf_a=0.0)
    with pytest.raises(ValueError, match="cs_max_attn_k"):
        TimeXerQR(use_cross_sectional_attn=True, cs_max_attn_k=1.5)
    with pytest.raises(ValueError, match="d_har"):
        HTQFResidualHead(
            d_model=64, horizon=10, quantiles=STAGE1_QUANTILES, d_har=0, use_har_features=True
        )
    with pytest.raises(ValueError, match="max_attn_k"):
        SparseCrossSectionalBlock(d_model=64, n_heads=4, max_attn_k=-0.1)

    htqf_head = HTQFResidualHead(
        d_model=64,
        horizon=10,
        quantiles=STAGE1_QUANTILES,
        d_har=16,
        d_regime=4,
        use_har_features=True,
        hidden_dim=32,
    )
    head_params = sum(p.numel() for p in htqf_head.parameters())
    assert head_params < 10_000, f"Expected HTQFResidualHead params < 10,000, got {head_params}"

    m_linear = TimeXerQR(head_type="linear", d_model=64, horizon=10, mode="M3")
    m_htqf = TimeXerQR(head_type="htqf_residual", d_model=64, horizon=10, mode="M3")
    assert m_linear.head is not None and m_linear.htqf_head is None
    assert m_htqf.head is None and m_htqf.htqf_head is not None

    n_params_linear = sum(p.numel() for p in m_linear.parameters())
    n_params_htqf = sum(p.numel() for p in m_htqf.parameters())
    assert n_params_linear - n_params_htqf > 100_000, (
        f"Expected >100k param reduction without 115k linear head: "
        f"linear={n_params_linear}, htqf={n_params_htqf}"
    )


def test_step0_bit_exact_htqf_anchor_and_revin_mu_invariance() -> None:
    torch.manual_seed(11)
    bsz, seq_len, horizon = 3, 96, 10
    d_endo, d_exo, d_text, d_har = 3, 19, 17, 16

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        head_type="htqf_residual",
        use_har_features=True,
        d_har=d_har,
    )
    assert model.htqf_head is not None
    z_tau = torch.tensor(
        scipy.stats.norm.ppf(STAGE1_QUANTILES).tolist(), dtype=torch.float32
    ).view(1, 1, -1)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text)
    regime_stats = torch.randn(bsz, 4)
    har_features = torch.randn(bsz, d_har)

    anchor_mu = torch.randn(bsz, horizon) * 0.02
    anchor_sigma = torch.rand(bsz, horizon) * 0.04 + 0.01
    anchor_u = torch.tensor([[0.0, 0.35, 1.1]]).T.expand(bsz, horizon).clone()
    anchor_v = torch.tensor([[0.0, 0.55, 0.9]]).T.expand(bsz, horizon).clone()
    expected_q0 = _analytical_htqf(anchor_mu, anchor_sigma, anchor_u, anchor_v, z_tau, htqf_a=4.0)

    for is_train in (False, True):
        model.train(is_train)
        with torch.no_grad():
            # revin_mu=0 vs arbitrary revin_mu must NOT double-add h*mu when explicit anchor_mu is given
            out_zero_mu = model(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=torch.zeros(bsz),
                revin_sigma=torch.ones(bsz) * 0.02,
                regime_stats=regime_stats,
                har_features=har_features,
                anchor_mu=anchor_mu,
                anchor_sigma=anchor_sigma,
                anchor_u_init=anchor_u,
                anchor_v_init=anchor_v,
            )
            out_arb_mu = model(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=torch.tensor([0.25, -0.4, 0.15]),
                revin_sigma=torch.tensor([0.5, 0.01, 0.2]),
                regime_stats=regime_stats,
                har_features=None,  # also verify fallback zeros for har_features
                anchor_mu=anchor_mu,
                anchor_sigma=anchor_sigma,
                anchor_u_init=anchor_u,
                anchor_v_init=anchor_v,
            )
        assert torch.equal(out_zero_mu, expected_q0), (
            f"Expected bit-exact step-0 HTQF equality (train={is_train}), "
            f"max diff={(out_zero_mu - expected_q0).abs().max().item()}"
        )
        assert torch.equal(out_arb_mu, expected_q0)

    # Also verify fallback anchors when explicit anchor_* args are omitted
    revin_mu = torch.tensor([0.002, -0.001, 0.003], dtype=torch.float32)
    revin_sigma = torch.tensor([0.02, 0.03, 0.015], dtype=torch.float32)
    gjr_cum_sigma = (
        torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon)
        * revin_sigma.view(bsz, 1)
        * 1.1
    )
    h_steps = torch.arange(1, horizon + 1, dtype=torch.float32).view(1, horizon)
    expected_fallback = (h_steps * revin_mu.view(bsz, 1)).unsqueeze(-1) + gjr_cum_sigma.unsqueeze(
        -1
    ) * z_tau
    model.eval()
    with torch.no_grad():
        out_fallback = model(
            x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=regime_stats,
        )
    assert torch.equal(out_fallback, expected_fallback), (
        f"Expected bit-exact fallback anchor equality, "
        f"max diff={(out_fallback - expected_fallback).abs().max().item()}"
    )


def test_htqf_strict_analytical_monotonicity_across_100_random_trials() -> None:
    torch.manual_seed(2026)
    bsz, horizon, d_model, d_har, d_regime = 4, 10, 64, 16, 4
    head = HTQFResidualHead(
        d_model=d_model,
        horizon=horizon,
        quantiles=STAGE1_QUANTILES,
        d_har=d_har,
        d_regime=d_regime,
        use_har_features=True,
        hidden_dim=32,
    )

    for trial in range(100):
        with torch.no_grad():
            for param in head.parameters():
                param.normal_(mean=0.0, std=2.5)

        g_feat = torch.randn(bsz, d_model) * 10.0
        regime_stats = torch.randn(bsz, d_regime) * 5.0
        har_features = torch.randn(bsz, d_har) * 5.0
        anchor_mu = torch.randn(bsz, horizon) * 0.1
        anchor_sigma = torch.rand(bsz, horizon) * 0.2 + 1e-4
        anchor_u = torch.rand(bsz, horizon) * 2.5
        anchor_v = torch.rand(bsz, horizon) * 2.5

        for is_train in (True, False):
            head.train(is_train)
            with torch.no_grad():
                q_out = head(
                    g_feat,
                    anchor_mu=anchor_mu,
                    anchor_sigma=anchor_sigma,
                    anchor_u_init=anchor_u,
                    anchor_v_init=anchor_v,
                    regime_stats=regime_stats,
                    har_features=har_features,
                )
            assert torch.isfinite(q_out).all(), f"Non-finite output at trial={trial}"
            assert torch.all(q_out[..., :-1] < q_out[..., 1:]), (
                f"Crossing detected at trial={trial}, train={is_train}"
            )
            assert float(non_crossing_penalty_general(q_out).item()) == 0.0

    # Extreme +/-500 stress input safety
    with torch.no_grad():
        q_ext = head(
            torch.full((bsz, d_model), 500.0),
            anchor_mu=torch.zeros(bsz, horizon),
            anchor_sigma=torch.ones(bsz, horizon) * 0.05,
            anchor_u_init=torch.full((bsz, horizon), 2.5),
            anchor_v_init=torch.full((bsz, horizon), 2.5),
            regime_stats=torch.full((bsz, d_regime), -500.0),
            har_features=torch.full((bsz, d_har), 500.0),
        )
    assert torch.isfinite(q_ext).all()
    assert torch.all(q_ext[..., :-1] < q_ext[..., 1:])


def test_sparse_cs_attn_step0_bypass_tradable_masking_and_gradients() -> None:
    torch.manual_seed(77)
    b_dates, n_assets, seq_len, horizon = 3, 5, 96, 10
    d_endo, d_exo, d_text, d_har = 3, 19, 17, 16

    m_no_cs = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        head_type="htqf_residual",
        use_har_features=True,
        d_har=d_har,
        use_cross_sectional_attn=False,
    )
    m_cs = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        head_type="htqf_residual",
        use_har_features=True,
        d_har=d_har,
        use_cross_sectional_attn=True,
        cs_max_attn_k=0.1,
    )
    with torch.no_grad():
        _copy_shared_timexer_weights(m_no_cs, m_cs)

    x_endo = torch.randn(b_dates, n_assets, seq_len, d_endo)
    x_exo = torch.randn(b_dates, n_assets, seq_len, d_exo)
    x_text = torch.randn(b_dates, n_assets, seq_len, d_text)
    mu = torch.randn(b_dates, n_assets) * 0.01
    sigma = torch.rand(b_dates, n_assets) * 0.03 + 0.01
    gjr = torch.rand(b_dates, n_assets, horizon) * 0.05 + 0.01
    regime = torch.randn(b_dates, n_assets, 4)
    har = torch.randn(b_dates, n_assets, d_har)
    # Date 0: mixed tradable/non-tradable; Date 1: ALL non-tradable; Date 2: 1 tradable
    is_tradable = torch.tensor(
        [
            [True, False, True, True, False],
            [False, False, False, False, False],
            [False, False, True, False, False],
        ],
        dtype=torch.bool,
    )

    # 1. Step-0 exact bypass (cs_gate == 0 -> identical to use_cross_sectional_attn=False)
    for is_train in (False, True):
        m_no_cs.train(is_train)
        m_cs.train(is_train)
        with torch.no_grad():
            out_base = m_no_cs.forward_panel(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=mu,
                revin_sigma=sigma,
                gjr_cum_sigma=gjr,
                regime_stats=regime,
                har_features=har,
                is_tradable=is_tradable,
            )
            out_cs0 = m_cs.forward_panel(
                x_endo,
                x_exo=x_exo,
                x_text=x_text,
                revin_mu=mu,
                revin_sigma=sigma,
                gjr_cum_sigma=gjr,
                regime_stats=regime,
                har_features=har,
                is_tradable=is_tradable,
            )
        assert torch.equal(out_cs0, out_base), (
            f"Expected bit-exact step-0 CS bypass (train={is_train}), "
            f"max diff={(out_cs0 - out_base).abs().max().item()}"
        )

    # 2. Verify non-tradable keys are strictly ignored even when cs_gate != 0
    assert m_cs.cs_block is not None and m_cs.htqf_head is not None
    m_cs.eval()
    with torch.no_grad():
        m_cs.cs_block.cs_gate.fill_(0.5)
        for p in m_cs.htqf_head.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.1)
            else:
                p.normal_(0.0, 0.05)

        out_orig = m_cs.forward_panel(
            x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=mu,
            revin_sigma=sigma,
            gjr_cum_sigma=gjr,
            regime_stats=regime,
            har_features=har,
            is_tradable=is_tradable,
        )
        # Perturb non-tradable ticker index 1 on date 0 and all non-tradable on date 1
        x_endo_pert = x_endo.clone()
        x_endo_pert[0, 1] += 100.0
        x_endo_pert[1, :] -= 100.0
        out_pert = m_cs.forward_panel(
            x_endo_pert,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=mu,
            revin_sigma=sigma,
            gjr_cum_sigma=gjr,
            regime_stats=regime,
            har_features=har,
            is_tradable=is_tradable,
        )
    assert torch.isfinite(out_orig).all()
    assert torch.isfinite(out_pert).all()
    # Tradable tickers on date 0 (indices 0, 2, 3) and date 2 (index 2) must be untouched by
    # perturbation of non-tradable ticker 1 on date 0 or non-tradable date 1.
    assert torch.allclose(out_pert[0, [0, 2, 3]], out_orig[0, [0, 2, 3]], atol=1e-6)
    assert torch.allclose(out_pert[2, [2]], out_orig[2, [2]], atol=1e-6)

    # Also test all-non-tradable batch edge case and N=1 edge case without NaNs
    with torch.no_grad():
        all_false = torch.zeros_like(is_tradable)
        out_all_false = m_cs.forward_panel(
            x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=mu,
            revin_sigma=sigma,
            gjr_cum_sigma=gjr,
            regime_stats=regime,
            har_features=har,
            is_tradable=all_false,
        )
        out_n1 = m_cs.forward_panel(
            x_endo[:, :1],
            x_exo=x_exo[:, :1],
            x_text=x_text[:, :1],
            revin_mu=mu[:, :1],
            revin_sigma=sigma[:, :1],
            gjr_cum_sigma=gjr[:, :1],
            regime_stats=regime[:, :1],
            har_features=har[:, :1],
            is_tradable=is_tradable[:, :1],
        )
    assert torch.isfinite(out_all_false).all()
    assert torch.isfinite(out_n1).all()

    # 3. Finite non-zero backward gradients from zero-init across 2 AdamW steps (Step 0 -> Step 1)
    m_fresh = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M3",
        dropout=0.0,
        head_type="htqf_residual",
        use_har_features=True,
        d_har=d_har,
        use_cross_sectional_attn=True,
        cs_max_attn_k=0.1,
    )
    m_fresh.train()
    assert m_fresh.cs_block is not None and m_fresh.htqf_head is not None
    y = torch.randn(b_dates, n_assets, horizon) * 0.03
    criterion = Stage1QuantileHuberLoss()
    opt_fresh = torch.optim.AdamW(m_fresh.parameters(), lr=1e-2)

    # Step 0: unfreezes zero-init htqf_head.fc_out
    # Step 1: unfreezes zero-init cs_block.cs_gate (and htqf_head trunk)
    # Step 2: all params in htqf_head and cs_block receive finite non-zero gradients
    for step_idx in range(3):
        opt_fresh.zero_grad(set_to_none=True)
        preds_s = m_fresh.forward_panel(
            x_endo,
            x_exo=x_exo,
            x_text=x_text,
            revin_mu=mu,
            revin_sigma=sigma,
            gjr_cum_sigma=gjr,
            regime_stats=regime,
            har_features=har,
            is_tradable=is_tradable,
        )
        loss_s, _ = criterion(preds_s, y, valid_mask=is_tradable)
        assert torch.isfinite(loss_s)
        loss_s.backward()
        if step_idx < 2:
            opt_fresh.step()

    assert float(m_fresh.htqf_head.fc_out.weight.abs().sum().item()) > 0.0
    assert float(m_fresh.cs_block.cs_gate.abs().sum().item()) > 0.0

    for mod_name, mod in (("htqf_head", m_fresh.htqf_head), ("cs_block", m_fresh.cs_block)):
        for p_name, param in mod.named_parameters():
            assert param.grad is not None, f"Missing grad for {mod_name}.{p_name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {mod_name}.{p_name}"
            assert float(param.grad.abs().sum().item()) > 0.0, (
                f"Expected non-zero grad for {mod_name}.{p_name}"
            )

    # 4. Also verify all-non-tradable backward produces zero/finite grads without NaNs
    optimizer = torch.optim.AdamW(m_cs.parameters(), lr=1e-2)
    m_cs.train()
    optimizer.zero_grad(set_to_none=True)
    preds_empty = m_cs.forward_panel(
        x_endo,
        x_exo=x_exo,
        x_text=x_text,
        revin_mu=mu,
        revin_sigma=sigma,
        gjr_cum_sigma=gjr,
        regime_stats=regime,
        har_features=har,
        is_tradable=torch.zeros_like(is_tradable),
    )
    loss_empty, _ = criterion(preds_empty, y, valid_mask=torch.zeros_like(is_tradable))
    loss_empty.backward()
    for p_name, param in m_cs.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"NaN grad on all-false batch for {p_name}"


def test_sparse_cs_block_max_attention_pruning_and_bf16_safety() -> None:
    torch.manual_seed(9)
    # Use small d_model=4, n_heads=1 to verify exact K * row_max pruning behavior
    block = SparseCrossSectionalBlock(d_model=4, n_heads=1, dropout=0.0, max_attn_k=0.5)
    block.eval()
    with torch.no_grad():
        block.cs_gate.fill_(1.0)
        block.norm1.weight.fill_(1.0)
        block.norm1.bias.zero_()
        block.qkv_proj.weight.zero_()
        block.qkv_proj.bias.zero_()
        # Map input dims [0..3] cleanly into Q=K=V identity (moderate scale so dense softmax
        # gives Asset 2 ~10% weight, while max_attn_k=0.5 prunes Asset 2 completely)
        eye4 = torch.eye(4)
        block.qkv_proj.weight[0:4, :] = eye4 * 0.9
        block.qkv_proj.weight[4:8, :] = eye4 * 0.9
        block.qkv_proj.weight[8:12, :] = eye4
        block.out_proj.weight.copy_(eye4)
        block.out_proj.bias.zero_()
        for mod in block.ffn:
            if isinstance(mod, torch.nn.Linear):
                mod.weight.zero_()
                mod.bias.zero_()

        # Asset 0 and 1 have nearly identical Q/K along dim 0 (strong mutual attention),
        # while Asset 2 is orthogonal along dim 2 -> P_bar[0, 2] << 0.5 * P_bar[0, 0] -> pruned!
        g_panel = torch.tensor(
            [
                [
                    [2.0, -2.0, 0.0, 0.0],
                    [1.9, -1.9, 0.0, 0.0],
                    [0.0, 0.0, 2.0, -2.0],
                ]
            ],
            dtype=torch.float32,
        )
        out_orig = block(g_panel)
        # Perturb Asset 2's value-carrying orthogonal subspace? Actually changing Asset 2 completely
        # should NOT affect Asset 0/1 if Asset 2 is pruned for queries 0 and 1!
        g_pert = g_panel.clone()
        g_pert[0, 2] = torch.tensor([-0.5, -0.5, 2.5, -1.5])
        out_pert = block(g_pert)
        # Wait: changing Asset 2's input changes its K slightly, still orthogonal enough to be < 0.5*max,
        # so Asset 0 and 1 outputs remain identical!
        assert torch.allclose(out_orig[0, :2], out_pert[0, :2], atol=1e-6)

        # Also compare against max_attn_k=0.0 (dense) to verify sparsification changes output
        block_dense = SparseCrossSectionalBlock(d_model=4, n_heads=1, dropout=0.0, max_attn_k=0.0)
        block_dense.load_state_dict(block.state_dict())
        block_dense.eval()
        out_dense = block_dense(g_panel)
        assert not torch.allclose(out_orig[0, 0], out_dense[0, 0], atol=1e-5)

    # bfloat16 AMP-safety check for HTQFResidualHead + SparseCrossSectionalBlock
    m_bf16 = TimeXerQR(
        seq_len=96,
        horizon=7,
        d_endo=3,
        d_exo=19,
        d_text=17,
        mode="M1",
        head_type="htqf_residual",
        use_cross_sectional_attn=True,
    ).to(dtype=torch.bfloat16)
    m_bf16.eval()
    with torch.no_grad():
        out_bf16 = m_bf16.forward_panel(
            torch.randn(2, 3, 96, 3, dtype=torch.bfloat16),
            x_exo=torch.randn(2, 3, 96, 19, dtype=torch.bfloat16),
            revin_mu=torch.zeros(2, 3, dtype=torch.bfloat16),
            revin_sigma=torch.ones(2, 3, dtype=torch.bfloat16) * 0.02,
        )
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    assert torch.all(out_bf16[..., :-1] <= out_bf16[..., 1:])


@pytest.mark.parametrize("mode", ["M0", "M1", "M2", "M3"])
@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
def test_linear_head_backward_compatibility_and_late_fusion(
    mode: str, decoding_mode: str
) -> None:
    torch.manual_seed(123)
    bsz, n_assets, seq_len, horizon = 2, 3, 96, 7
    d_endo, d_exo, d_text = 3, 19, 17

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode=mode,  # type: ignore[arg-type]
        decoding_mode=decoding_mode,  # type: ignore[arg-type]
        head_type="linear",
        dropout=0.0,
    )
    model.eval()
    x_endo = torch.randn(bsz, n_assets, seq_len, d_endo)
    x_exo = torch.randn(bsz, n_assets, seq_len, d_exo) if mode in ("M1", "M2", "M3") else None
    x_text = torch.randn(bsz, n_assets, seq_len, d_text) if mode in ("M2", "M3") else None
    mu = torch.randn(bsz, n_assets) * 0.01
    sigma = torch.rand(bsz, n_assets) * 0.03 + 0.01

    with torch.no_grad():
        out_panel = model.forward_panel(
            x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma
        )
        out_flat = model(
            x_endo[0],
            x_exo=x_exo[0] if x_exo is not None else None,
            x_text=x_text[0] if x_text is not None else None,
            revin_mu=mu[0],
            revin_sigma=sigma[0],
        )
    assert out_panel.shape == (bsz, n_assets, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_panel).all()
    assert torch.allclose(out_panel[0], out_flat, atol=1e-6)
    assert math.isclose(float(non_crossing_penalty_general(out_panel).item()), 0.0, abs_tol=1e-7)

    if mode == "M1" and decoding_mode == "direct":
        wrapper = TimeMMDLateFusionWrapper(
            backbone=model,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            hidden_dim=32,
            dropout=0.0,
        )
        wrapper.eval()
        with torch.no_grad():
            late_out = wrapper(
                x_endo[0],
                x_exo=x_exo[0],
                x_text=torch.randn(n_assets, seq_len, d_text),
                revin_mu=mu[0],
                revin_sigma=sigma[0],
            )
        assert late_out.shape == (n_assets, horizon, len(STAGE1_QUANTILES))
        assert torch.isfinite(late_out).all()
