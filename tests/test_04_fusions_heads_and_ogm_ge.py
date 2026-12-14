"""Contract suite 04: Stage 1 fusions, quantile/scale heads, and Excess-Loss OGM-GE."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.models.quantile_losses import STAGE1_QUANTILES, pinball_loss
from src.stage1 import (
    AsymHARScaleHead,
    DirectIQFQuantileHead,
    IdentityFusion,
    LinearQuantileHead,
    MSGCAFusion,
    RevINSqrtHScaleHead,
    Stage1Forecaster,
    TimeMMDFusion,
    apply_excess_loss_ogm_ge,
    build_clean_golden_forecaster,
    build_synthetic_golden_batch,
    get_backbone_cls,
)

pytestmark = pytest.mark.smoke


def _l2_grad_norm(params: list[nn.Parameter]) -> float:
    return math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None))


def test_identity_timemmd_and_msgca_fusions_fp16_cast_and_empty_grad_safety() -> None:
    torch.manual_seed(42)
    tokens = torch.randn(2, 6, 16, requires_grad=True)  # [B=2, T_tok=6, d_token=16]
    pool_fn = lambda t: t.mean(dim=1)

    id_state = IdentityFusion()(tokens, pool_fn, x_text=None)
    assert id_state.h_repr.shape == (2, 16) and id_state.branch_aux is None

    # TimeMMDFusion: float16 x_text with NaN/Inf -> upfront cast to float32 before nan_to_num
    timemmd = TimeMMDFusion(seq_len=16, horizon=10, d_text=17, hidden_dim=16, weight_text_init=0.2)
    x_text_fp16 = torch.randn(2, 16, 17, dtype=torch.float16)
    x_text_fp16[0] = 0.0  # b=0 empty news
    x_text_fp16[1, 0, 0] = float("nan")
    x_text_fp16[1, 1, 1] = float("inf")
    mmd_state = timemmd(tokens, pool_fn, x_text=x_text_fp16)
    assert mmd_state.h_repr.shape == (2, 16) and mmd_state.h_repr.dtype == torch.float32
    assert mmd_state.news_scale_feats is not None and mmd_state.news_scale_feats.shape == (2, 4)
    assert torch.isfinite(mmd_state.news_scale_feats).all()
    assert torch.equal(mmd_state.news_scale_feats[0], torch.zeros(4))

    # MSGCAFusion: safe_day 0/0 NaN protection + zero-init residual gate unimodal identity
    msgca_zero = MSGCAFusion(d_token=16, seq_len=16, horizon=10, d_text=17, n_heads=4, msgca_gate_init=0.0)
    msg_state = msgca_zero(tokens, pool_fn, x_text=x_text_fp16)
    assert torch.isfinite(msg_state.h_repr).all()
    torch.testing.assert_close(msg_state.h_repr, pool_fn(tokens), atol=1e-7, rtol=1e-7)

    # Pre-reconstruction DirectIQF increment fusion + all-empty batch zero-touch grad safety
    for fus_kind in ("timemmd", "msgca"):
        bb = get_backbone_cls("dlinear")(seq_len=16, d_endo=1, d_exo=4, d_model=16)
        fus: nn.Module = (
            TimeMMDFusion(seq_len=16, horizon=10, d_text=17, hidden_dim=16, weight_text_init=0.3)
            if fus_kind == "timemmd"
            else MSGCAFusion(d_token=16, seq_len=16, horizon=10, d_text=17, n_heads=4, msgca_gate_init=0.2, enable_text_aux=False)
        )
        fc = Stage1Forecaster(
            backbone=bb,
            quantile_head=DirectIQFQuantileHead(d_in=bb.d_repr, horizon=10, hidden_dim=16, dropout=0.0),
            scale_head=AsymHARScaleHead(horizon=10, hidden_dim=16, d_enc=bb.d_repr, use_news_scale=True),
            fusion=fus,
        )
        fc.train()
        out_empty = fc(
            torch.randn(2, 16, 1),
            torch.randn(2, 16, 4),
            x_text=torch.zeros(2, 16, 17, dtype=torch.float16),
            revin_mu=torch.zeros(2),
            revin_sigma=torch.tensor([0.015, 0.02]),
        )
        assert out_empty.q_hat.shape == (2, 10, len(STAGE1_QUANTILES))
        assert float(torch.diff(out_empty.q_hat, dim=-1).min().item()) > 0.0
        loss = pinball_loss(out_empty.q_hat, torch.randn(2, 10) * 0.02)
        fc.zero_grad(set_to_none=True)
        loss.backward()
        for pname, param in fc.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), f"{fus_kind} missing grad on {pname}"


def test_quantile_and_scale_heads_non_crossing_and_diffusion_scaling() -> None:
    torch.manual_seed(7)
    h_repr = torch.randn(8, 32) * 25.0  # Extreme representation magnitudes
    iqf = DirectIQFQuantileHead(d_in=32, horizon=10, hidden_dim=32, dropout=0.0)
    raw_logits = iqf(h_repr, return_raw_logits=True)
    q_iqf = iqf(h_repr)
    assert raw_logits.shape == (8, 10, 15) and q_iqf.shape == (8, 10, 15)
    assert torch.isfinite(q_iqf).all()
    assert float(torch.diff(q_iqf, dim=-1).min().item()) > 0.0  # 0% quantile crossings
    torch.testing.assert_close(iqf.reconstruct_from_logits(raw_logits), q_iqf, atol=1e-7, rtol=1e-7)

    lin = LinearQuantileHead(d_in=32, horizon=10)
    q_lin = lin(h_repr)
    assert q_lin.shape == (8, 10, 15) and torch.isfinite(q_lin).all()

    x_endo = torch.randn(2, 60, 3) * 0.02
    x_exo = torch.randn(2, 60, 19)
    revin_sig = torch.tensor([0.012, 0.025], dtype=torch.float32)

    asym_har = AsymHARScaleHead(horizon=10, hidden_dim=16, d_enc=32, use_news_scale=True)
    sig_har = asym_har(
        x_endo=x_endo, x_exo=x_exo, revin_sigma=revin_sig,
        h_enc=h_repr[:2], news_scale_feats=torch.rand(2, 4),
    )
    assert sig_har.shape == (2, 10) and torch.isfinite(sig_har).all() and bool((sig_har > 0.0).all())

    sqrt_head = RevINSqrtHScaleHead(horizon=10)
    sig_sqrt = sqrt_head(x_endo=x_endo, revin_sigma=revin_sig)
    expected_sqrt = revin_sig.view(2, 1) * torch.arange(1, 11, dtype=torch.float32).sqrt().view(1, 10)
    torch.testing.assert_close(sig_sqrt, expected_sqrt, atol=1e-7, rtol=1e-7)


def test_bidirectional_apply_excess_loss_ogm_ge() -> None:
    batch = build_synthetic_golden_batch(seed=42, batch_size=2)
    forecaster = build_clean_golden_forecaster("dlinear", "timemmd", "naive_mean", seed=42, init_weights_path=None)
    n_q = len(STAGE1_QUANTILES)
    med_idx = [h * n_q + 7 for h in range(10)]

    with torch.no_grad():
        assert isinstance(forecaster.fusion, TimeMMDFusion)
        assert isinstance(forecaster.quantile_head, DirectIQFQuantileHead)
        forecaster.fusion.weight_text.fill_(0.25)
        assert forecaster.quantile_head.out_proj.bias is not None
        forecaster.quantile_head.out_proj.bias[med_idx] = 30.0

    forecaster.train()
    groups = forecaster.parameter_groups()
    out_ts = forecaster(
        batch["x_endo"], batch["x_exo"], bag_embs=batch["bag_embs"], bag_mask=batch["bag_mask"],
        msg_count=batch["msg_count"], revin_mu=batch["revin_mu"], revin_sigma=batch["revin_sigma"],
    )
    y_ts = out_ts.diagnostics["branch_preds"]["q_hat_ts_det"][:, :, 7].detach().clone()
    forecaster.zero_grad(set_to_none=True)
    pinball_loss(out_ts.q_hat, y_ts).backward()
    bb_pre, tf_pre = _l2_grad_norm(groups["backbone"]), _l2_grad_norm(groups["text_fusion"])

    stats_ts = apply_excess_loss_ogm_ge(out_ts, y_ts, groups, ogm_alpha=0.8, k_min=0.5, ge_std=0.0)
    assert stats_ts["active"] == 1.0 and stats_ts["rho_ts_excess"] > 1.0
    assert 0.5 <= stats_ts["k_ts"] < 1.0 and stats_ts["k_text"] == 1.0
    assert abs(_l2_grad_norm(groups["backbone"]) - bb_pre * stats_ts["k_ts"]) < 1e-5
    assert abs(_l2_grad_norm(groups["text_fusion"]) - tf_pre) < 1e-6

    with torch.no_grad():
        assert forecaster.quantile_head.out_proj.bias is not None
        forecaster.quantile_head.out_proj.bias.zero_()
        txt_lin = forecaster.fusion.text_head[1]
        assert isinstance(txt_lin, nn.Linear) and txt_lin.bias is not None
        txt_lin.bias[med_idx] = -3.0

    out_txt = forecaster(
        batch["x_endo"], batch["x_exo"], bag_embs=batch["bag_embs"], bag_mask=batch["bag_mask"],
        msg_count=batch["msg_count"], revin_mu=batch["revin_mu"], revin_sigma=batch["revin_sigma"],
    )
    y_txt = out_txt.diagnostics["branch_preds"]["q_hat_txt_live"][:, :, 7].detach().clone()
    forecaster.zero_grad(set_to_none=True)
    pinball_loss(out_txt.q_hat, y_txt).backward()

    gen = torch.Generator().manual_seed(99)
    stats_txt = apply_excess_loss_ogm_ge(out_txt, y_txt, groups, ogm_alpha=0.8, k_min=0.5, ge_std=1e-5, generator=gen)
    assert stats_txt["active"] == 1.0 and stats_txt["rho_ts_excess"] < 1.0
    assert stats_txt["k_ts"] == 1.0 and 0.5 <= stats_txt["k_text"] < 1.0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in groups["text_fusion"])
