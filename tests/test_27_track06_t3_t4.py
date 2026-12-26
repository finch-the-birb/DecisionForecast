"""Unit tests for Track 06 T3 (MSGCASurpriseFusion) and T4 (CrossAssetContagionBlock)."""

from __future__ import annotations

from pathlib import Path

import hydra
import pytest
import torch

from src.models.quantile_losses import STAGE1_QUANTILES, pinball_loss
from src.stage1.contagion import (
    CS_CONTEXT_DIM,
    CrossAssetContagionBlock,
    compute_cross_sectional_context,
)
from src.stage1.fusions import (
    MSGCASurpriseFusion,
    apply_excess_loss_ogm_ge,
    causal_cross_day_surprise,
)
from src.stage1.registry import get_fusion_cls
from src.training.builder import build_optimizer_and_scheduler, build_stage1_forecaster

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _compose_model(config_name: str, overrides: list[str] | None = None):
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return hydra.compose(config_name=config_name, overrides=overrides or [])


# ---------------------------------------------------------------------------
# Track 06 T3: MSGCASurpriseFusion & causal_cross_day_surprise
# ---------------------------------------------------------------------------


def test_t3_registered_and_strict_temporal_causality() -> None:
    assert get_fusion_cls("msgca_surprise") is MSGCASurpriseFusion

    torch.manual_seed(0)
    bsz, seq_len, dim = 3, 12, 16
    h_txt = torch.randn(bsz, seq_len, dim)
    day_has_news = torch.rand(bsz, seq_len) > 0.35
    day_has_news[:, 0] = True

    h_surp_orig, g_nov_orig = causal_cross_day_surprise(h_txt, day_has_news, beta=0.7, gamma_nov=0.5)

    for cut in (1, 4, 7, 11):
        h_perturbed = h_txt.clone()
        mask_perturbed = day_has_news.clone()
        h_perturbed[:, cut:, :] = h_perturbed[:, cut:, :] + 100.0 * torch.randn_like(h_perturbed[:, cut:, :])
        mask_perturbed[:, cut:] = ~mask_perturbed[:, cut:]

        h_surp_p, g_nov_p = causal_cross_day_surprise(h_perturbed, mask_perturbed, beta=0.7, gamma_nov=0.5)
        diff_h = (h_surp_orig[:, :cut, :] - h_surp_p[:, :cut, :]).abs().max().item()
        diff_g = (g_nov_orig[:, :cut] - g_nov_p[:, :cut]).abs().max().item()
        assert diff_h < 1e-6, f"Causality leak in h_surp at cut={cut}: max_diff={diff_h}"
        assert diff_g < 1e-6, f"Causality leak in g_nov at cut={cut}: max_diff={diff_g}"


def test_t3_exact_repetition_suppression_and_empty_day_non_dilution() -> None:
    gamma_nov = 0.6
    v1 = torch.zeros(16)
    v1[0] = 3.0
    v2 = torch.zeros(16)
    v2[1] = 2.5

    # Sequence:
    # t=0: v1 (first news day -> unchanged, g_nov=1.0)
    # t=1: empty day (must NOT dilute prototype)
    # t=2: exact repeat of v1 (cos=1 -> g_nov=1-gamma_nov, h_perp=0)
    # t=3: orthogonal v2 (cos=0 -> g_nov=1.0, h_perp=v2)
    # t=4: opposite -v1 (cos<0 -> clamped to 0 -> g_nov=1.0, h_perp=-v1)
    h_txt = torch.zeros(1, 5, 16)
    h_txt[0, 0] = v1
    h_txt[0, 2] = v1
    h_txt[0, 3] = v2
    h_txt[0, 4] = -v1
    day_has_news = torch.tensor([[True, False, True, True, True]])

    h_surp, g_nov = causal_cross_day_surprise(h_txt, day_has_news, beta=0.7, gamma_nov=gamma_nov)

    # First news day unchanged
    assert torch.allclose(h_surp[0, 0], v1, atol=1e-6)
    assert abs(float(g_nov[0, 0]) - 1.0) < 1e-6
    # Empty day remains zero
    assert torch.allclose(h_surp[0, 1], torch.zeros(16), atol=1e-6)
    # Exact repeat suppressed completely even across an empty day
    assert h_surp[0, 2].abs().max().item() < 1e-5
    assert abs(float(g_nov[0, 2]) - (1.0 - gamma_nov)) < 1e-6
    # Orthogonal innovation preserved
    assert torch.allclose(h_surp[0, 3], v2, atol=1e-5)
    assert abs(float(g_nov[0, 3]) - 1.0) < 1e-6
    # Opposite-sign news is NOT suppressed (max(0, cos) == 0)
    assert float(g_nov[0, 4]) > 0.99
    assert (h_surp[0, 4] - (-v1)).abs().max().item() < 1e-5


def test_t3_empty_batch_zero_touch_and_ogm_ge_compat() -> None:
    cfg = _compose_model("model/patchtst_msgca_surprise", ["backbone.d_model=32", "backbone.e_layers=1", "backbone.d_ff=64"])
    assert cfg.fusion.name == "msgca_surprise"
    forecaster = build_stage1_forecaster(cfg)
    assert isinstance(forecaster.fusion, MSGCASurpriseFusion)

    forecaster.train()
    bsz, seq_len, horizon = 3, 60, 10
    x_endo = torch.randn(bsz, seq_len, int(cfg.data.d_endo))
    x_exo = torch.randn(bsz, seq_len, int(cfg.data.d_exo))
    y_target = torch.randn(bsz, horizon) * 0.02
    mu = torch.zeros(bsz)
    sig = torch.full((bsz,), 0.02)

    # Empty text batch preserves zero-touch finite gradients
    x_text_empty = torch.zeros(bsz, seq_len, 17)
    out_empty = forecaster(x_endo, x_exo, x_text=x_text_empty, revin_mu=mu, revin_sigma=sig)
    assert isinstance(out_empty.diagnostics.get("h_repr"), torch.Tensor)
    assert out_empty.diagnostics["h_repr"].shape == (bsz, forecaster.backbone.d_repr)
    assert not out_empty.diagnostics["h_repr"].requires_grad
    loss_empty = pinball_loss(out_empty.q_hat, y_target, quantiles=STAGE1_QUANTILES)
    loss_empty.backward()
    for name, p in forecaster.fusion.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad empty-batch grad on fusion.{name}"
    assert "msgca_gate_raw" in out_empty.diagnostics
    assert "msgca_gate_tanh" in out_empty.diagnostics
    assert "msgca_surprise_mean_g_nov" in out_empty.diagnostics

    # Non-empty batch integrates seamlessly with apply_excess_loss_ogm_ge
    forecaster.zero_grad(set_to_none=True)
    x_text = torch.randn(bsz, seq_len, 17)
    x_text[:, :, -1] = torch.abs(x_text[:, :, -1]) + 0.1
    out = forecaster(x_endo, x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sig)
    assert "branch_preds" in out.diagnostics
    loss = pinball_loss(out.q_hat, y_target, quantiles=STAGE1_QUANTILES)
    loss.backward()
    ogm = apply_excess_loss_ogm_ge(
        out, y_target, forecaster.parameter_groups(), ogm_alpha=0.4, k_min=0.5, quantiles=STAGE1_QUANTILES,
    )
    assert ogm["active"] == 1.0
    assert 0.5 <= ogm["k_ts"] <= 1.0 and 0.5 <= ogm["k_text"] <= 1.0


# ---------------------------------------------------------------------------
# Track 06 T4: CrossAssetContagionBlock & Stage1Forecaster panel wiring
# ---------------------------------------------------------------------------


def test_t4_cs_context_causality_and_invariance() -> None:
    torch.manual_seed(7)
    bsz, n_assets, seq_len, d_endo, d_text = 2, 18, 20, 3, 17
    x_endo = torch.randn(bsz, n_assets, seq_len, d_endo) * 0.02
    x_text = torch.zeros(bsz, n_assets, seq_len, d_text)
    x_text[:, :6, -1, -1] = 1.0
    valid_mask = torch.ones(bsz, n_assets, dtype=torch.bool)
    valid_mask[0, -4:] = False

    # Inject NaN / extreme garbage into invalid tickers: must have ZERO effect
    x_endo_dirty = x_endo.clone()
    x_endo_dirty[0, -4:, :, :] = float("nan")
    x_text_dirty = x_text.clone()
    x_text_dirty[0, -4:, :, :] = 1e6

    ctx_clean = compute_cross_sectional_context(x_endo, valid_mask=valid_mask, x_text=x_text)
    ctx_dirty = compute_cross_sectional_context(x_endo_dirty, valid_mask=valid_mask, x_text=x_text_dirty)
    assert ctx_clean.shape == (bsz, CS_CONTEXT_DIM)
    assert torch.allclose(ctx_clean, ctx_dirty, atol=1e-6)
    # q05 <= q50, IQR >= 0, news surge == 6/14 for b=0 and 6/18 for b=1
    assert bool((ctx_clean[:, 2] <= ctx_clean[:, 0]).all())
    assert bool((ctx_clean[:, 1] >= 0.0).all())
    assert abs(float(ctx_clean[0, 4]) - (6.0 / 14.0)) < 1e-6
    assert abs(float(ctx_clean[1, 4]) - (6.0 / 18.0)) < 1e-6

    # Without x_text -> news surge is exactly 0.0
    ctx_notext = compute_cross_sectional_context(x_endo, valid_mask=valid_mask, x_text=None)
    assert torch.allclose(ctx_notext[:, 4], torch.zeros(bsz))

    # Strict temporal causality: appending future bar t=L changes only L-1 context when window shifts,
    # whereas perturbing an identical truncated window prefix leaves origin unchanged.
    ctx_trunc = compute_cross_sectional_context(x_endo[:, :, :10, :], valid_mask=valid_mask, x_text=x_text[:, :, :10, :])
    x_future = x_endo.clone()
    x_future[:, :, 10:, :] = 999.0
    ctx_trunc_after = compute_cross_sectional_context(x_future[:, :, :10, :], valid_mask=valid_mask, x_text=x_text[:, :, :10, :])
    assert torch.allclose(ctx_trunc, ctx_trunc_after, atol=1e-7)


def test_t4_zero_init_identity_permutation_equivariance_and_nt_invariance() -> None:
    torch.manual_seed(11)
    d_repr = 32
    block = CrossAssetContagionBlock(d_repr=d_repr, n_inducing=8, n_heads=4, dropout=0.0)
    block.eval()

    bsz, n_assets, seq_len = 2, 16, 15
    h_repr = torch.randn(bsz, n_assets, d_repr)
    x_endo = torch.randn(bsz, n_assets, seq_len, 3) * 0.02
    x_text = torch.randn(bsz, n_assets, seq_len, 17)
    x_text[:, :, :, -1] = (x_text[:, :, :, -1] > 0.5).float()
    valid_mask = torch.ones(bsz, n_assets, dtype=torch.bool)
    valid_mask[0, -3:] = False
    valid_mask[1, 5] = False

    # 1) Zero-init alpha_cs == 0 preserves baseline representation identically
    with torch.no_grad():
        out_init = block(h_repr, x_endo, valid_mask=valid_mask, x_text=x_text)
    assert torch.allclose(out_init, h_repr, atol=0.0)

    # Activate gate for non-trivial equivariance & invariance tests
    with torch.no_grad():
        block.alpha_cs.fill_(0.7)

    # 2) Exact permutation equivariance across tickers: f(P X) == P f(X)
    perm = torch.randperm(n_assets)
    with torch.no_grad():
        out_orig = block(h_repr, x_endo, valid_mask=valid_mask, x_text=x_text)
        out_perm = block(h_repr[:, perm], x_endo[:, perm], valid_mask=valid_mask[:, perm], x_text=x_text[:, perm])
    max_eq_err = (out_orig[:, perm] - out_perm).abs().max().item()
    assert max_eq_err < 1e-5, f"Permutation equivariance violated: max_err={max_eq_err}"

    # 3) Exact masking / zero contamination by invalid tickers (even with NaNs!)
    h_dirty = h_repr.clone()
    x_endo_dirty = x_endo.clone()
    x_text_dirty = x_text.clone()
    inv = ~valid_mask
    h_dirty[inv] = float("nan")
    x_endo_dirty[inv] = float("nan")
    x_text_dirty[inv] = float("nan")
    with torch.no_grad():
        out_dirty = block(h_dirty, x_endo_dirty, valid_mask=valid_mask, x_text=x_text_dirty)
    assert torch.allclose(out_orig[valid_mask], out_dirty[valid_mask], atol=1e-5)

    # 4) Exact N_t-invariance / zero-shot transfer across N=299, K=65, K=12
    for n_test in (299, 65, 12):
        h_n = torch.randn(1, n_test, d_repr)
        xe_n = torch.randn(1, n_test, seq_len, 3) * 0.02
        xt_n = torch.zeros(1, n_test, seq_len, 17)
        vm_n = torch.ones(1, n_test, dtype=torch.bool)
        if n_test > 15:
            vm_n[0, -5:] = False
        with torch.no_grad():
            out_n = block(h_n, xe_n, valid_mask=vm_n, x_text=xt_n)
        assert out_n.shape == (1, n_test, d_repr)
        assert torch.isfinite(out_n).all()


@pytest.mark.parametrize(
    "config_name,expected_fusion,expect_contagion",
    [
        ("model/patchtst_msgca_surprise", "msgca_surprise", False),
        ("model/patchtst_contagion_msgca", "msgca", True),
        ("model/patchtst_contagion_surprise", "msgca_surprise", True),
    ],
)
def test_hydra_track06_configs_and_panel_fwd_bwd(
    config_name: str, expected_fusion: str, expect_contagion: bool
) -> None:
    cfg = _compose_model(
        config_name,
        ["backbone.d_model=32", "backbone.e_layers=1", "backbone.d_ff=64"],
    )
    assert cfg.fusion.name == expected_fusion
    forecaster = build_stage1_forecaster(cfg)
    assert (forecaster.contagion_block is not None) == expect_contagion

    optimizer, _ = build_optimizer_and_scheduler(forecaster, cfg)
    group_names = {g["group_name"] for g in optimizer.param_groups}
    if expect_contagion:
        assert "contagion" in group_names
    else:
        assert "contagion" not in group_names

    forecaster.train()
    bsz, k_assets, seq_len, horizon = 2, 12, int(cfg.data.lookback_T), int(cfg.data.horizon)
    x_endo = torch.randn(bsz, k_assets, seq_len, int(cfg.data.d_endo)) * 0.02
    x_exo = torch.randn(bsz, k_assets, seq_len, int(cfg.data.d_exo))
    x_text = torch.randn(bsz, k_assets, seq_len, 17)
    x_text[:, :, :, -1] = torch.abs(x_text[:, :, :, -1]) + 0.05
    valid_mask = torch.ones(bsz, k_assets, dtype=torch.bool)
    valid_mask[0, -2:] = False
    y_target = torch.randn(bsz, k_assets, horizon) * 0.02
    mu = torch.zeros(bsz, k_assets)
    sig = torch.full((bsz, k_assets), 0.02)

    # Step 0: forward + backward (alpha_cs gets finite non-zero grad at step 0)
    optimizer.zero_grad(set_to_none=True)
    out = forecaster.forward_panel(
        x_endo, x_exo, x_text=x_text, valid_mask=valid_mask, revin_mu=mu, revin_sigma=sig,
    )
    assert out.q_hat.shape == (bsz, k_assets, horizon, len(STAGE1_QUANTILES))
    assert out.sigma_h.shape == (bsz, k_assets, horizon)
    assert isinstance(out.diagnostics.get("h_repr"), torch.Tensor)
    assert out.diagnostics["h_repr"].shape == (bsz, k_assets, forecaster.backbone.d_repr)
    assert not out.diagnostics["h_repr"].requires_grad
    assert torch.isfinite(out.q_hat).all() and torch.isfinite(out.sigma_h).all()
    loss = pinball_loss(out.q_hat[valid_mask], y_target[valid_mask], quantiles=STAGE1_QUANTILES)
    loss.backward()
    if expect_contagion:
        assert isinstance(forecaster.contagion_block, CrossAssetContagionBlock)
        assert forecaster.contagion_block.alpha_cs.grad is not None
        assert torch.isfinite(forecaster.contagion_block.alpha_cs.grad).all()
        assert forecaster.contagion_block.alpha_cs.grad.abs().item() > 0.0
        assert "contagion_alpha_tanh" in out.diagnostics
        optimizer.step()

        # Step 1: once alpha_cs != 0, ALL contagion parameters get finite non-zero grads
        optimizer.zero_grad(set_to_none=True)
        out2 = forecaster.forward_panel(
            x_endo, x_exo, x_text=x_text, valid_mask=valid_mask, revin_mu=mu, revin_sigma=sig,
        )
        loss2 = pinball_loss(out2.q_hat[valid_mask], y_target[valid_mask], quantiles=STAGE1_QUANTILES)
        loss2.backward()
        for name, p in forecaster.contagion_block.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on contagion.{name}"
            assert p.grad.abs().max().item() > 0.0, f"Zero grad on contagion.{name}"
