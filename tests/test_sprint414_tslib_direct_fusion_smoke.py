"""Sprint 4.14 smoke and invariant tests for TSLib parity, direct quantile heads, qwCRPS+ES, SetTransformer (T3), model-agnostic Time-MMD/MSGCA fusion, and paper_clean_300 wiring."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
import scipy.stats  # type: ignore[import-untyped]
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from torch import nn

import scripts.prepare_stage1_cache as cache_script
from scripts.prepare_stage1_cache import (
    _resolve_clean_universe_manifest_path,
    resolve_ticker_universe,
)
from scripts.run_stage1_econometric import build_parser as build_eco_parser
from scripts.run_stage1_matrix import build_parser as build_matrix_parser
from src.models.baselines_neural import DLinearQR, PatchTSTQR, iTransformerQR
from src.models.direct_quantile_heads import (
    DirectHTQFHead,
    DirectIQFHead,
    NeuralHorizonScaleHead,
)
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    TailRobustDirectQuantileLoss,
    non_crossing_penalty_general,
)
from src.models.text_mil import GatedAttentionMILTextEncoder, SetTransformerTextEncoder
from src.models.timexer_qr import TimeXerQR
from src.training.train import build_model, build_stage1_loss, build_text_encoder

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> DictConfig:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _assert_grads_finite_and_some_nonzero(module: nn.Module, *, require_all: bool = True) -> None:
    missing: list[str] = []
    grad_norms: list[float] = []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing.append(name)
            continue
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        grad_norms.append(float(p.grad.detach().norm().item()))
    if require_all:
        assert not missing, f"Parameters missing gradients: {missing}"
    assert len(grad_norms) > 0, f"No gradients collected on {type(module).__name__}"
    assert sum(grad_norms) > 0.0, f"All gradients are zero on {type(module).__name__}"


def _make_tslib_backbone(
    family: Literal["dlinear", "patchtst", "itransformer", "timexer"],
    *,
    seq_len: int = 20,
    patch_len: int = 10,
    patch_stride: int = 10,
    head_type: Literal["direct_iqf", "direct_htqf"] = "direct_iqf",
    dropout: float = 0.0,
) -> nn.Module:
    if family == "dlinear":
        return DLinearQR(
            seq_len=seq_len,
            horizon=10,
            d_endo=3,
            d_exo=19,
            kernel_size=25,
            individual=True,
            target_only_readout=True,
            use_instance_norm=False,
            d_model=16,
            dropout=dropout,
            head_type=head_type,
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=8,
            enable_token_repr=True,
        )
    if family == "patchtst":
        return PatchTSTQR(
            seq_len=seq_len,
            horizon=10,
            d_endo=3,
            d_exo=19,
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=dropout,
            use_instance_norm=True,
            norm_scope="all",
            channel_readout="target_only",
            head_dropout=dropout,
            head_type=head_type,
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=8,
        )
    if family == "itransformer":
        return iTransformerQR(
            seq_len=seq_len,
            horizon=10,
            d_endo=3,
            d_exo=19,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=dropout,
            use_instance_norm=True,
            norm_scope="all",
            use_variate_emb=True,
            head_type=head_type,
            direct_head_hidden=16,
            use_horizon_scale_head=True,
            scale_source="revin_neural",
            scale_head_hidden=8,
        )
    return TimeXerQR(
        seq_len=seq_len,
        horizon=10,
        d_endo=3,
        d_exo=19,
        mode="M1",
        patch_len=patch_len,
        patch_stride=patch_stride,
        d_model=16,
        n_heads=4,
        e_layers=1,
        d_ff=32,
        dropout=dropout,
        exo_embed_mode="linear",
        exo_use_variate_emb=False,
        endo_target_only_to_exo=True,
        use_exo_instance_norm=True,
        use_destat_conditioning=False,
        use_har_features=False,
        use_cross_sectional_attn=False,
        head_type=head_type,
        direct_head_hidden=16,
        use_horizon_scale_head=True,
        scale_source="revin_neural",
        scale_head_hidden=8,
    )


def test_sprint414_tslib_backbone_parity_invariants() -> None:
    """Verify SPEC §2 TSLib parity fixes across DLinearQR, PatchTSTQR, iTransformerQR, and TimeXerQR."""
    torch.manual_seed(414)
    bsz, d_endo, d_exo = 2, 3, 19

    # 1) DLinearQR: kernel_size > seq_len odd clamping + target_only_readout isolation
    dl_even = DLinearQR(
        seq_len=20,
        horizon=10,
        d_endo=d_endo,
        d_exo=d_exo,
        kernel_size=25,
        target_only_readout=True,
        head_type="linear",
        use_horizon_scale_head=False,
    )
    dl_odd = DLinearQR(
        seq_len=21,
        horizon=10,
        d_endo=d_endo,
        d_exo=d_exo,
        kernel_size=25,
        target_only_readout=True,
    )
    assert dl_even.eff_kernel == 19
    assert dl_odd.eff_kernel == 21
    dl_even.eval()
    x_endo = torch.randn(bsz, 20, d_endo)
    x_exo = torch.randn(bsz, 20, d_exo)
    x_endo_pert = x_endo.clone()
    x_endo_pert[:, :, 1:] = x_endo[:, :, 1:] * 5.0 + 3.0
    x_exo_pert = x_exo * -4.0 + 7.0
    with torch.no_grad():
        assert torch.equal(
            dl_even(x_endo, x_exo=x_exo),
            dl_even(x_endo_pert, x_exo=x_exo_pert),
        )
    dl_tok = _make_tslib_backbone("dlinear", seq_len=20)
    assert isinstance(dl_tok, DLinearQR)
    toks_dl = dl_tok.encode_tokens(x_endo, x_exo=x_exo)
    assert toks_dl.shape == (bsz, 1, 16)
    assert dl_tok.encode_repr(x_endo, x_exo=x_exo).shape == (bsz, 16)

    # 2) PatchTSTQR: ReplicationPad1d unaligned stride + target_only readout + norm_scope='non_target_only'
    pt_unaligned = PatchTSTQR(
        seq_len=20,
        horizon=10,
        d_endo=d_endo,
        d_exo=d_exo,
        patch_len=8,
        patch_stride=5,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        dropout=0.0,
        use_instance_norm=True,
        norm_scope="non_target_only",
        channel_readout="target_only",
        head_type="direct_iqf",
        direct_head_hidden=32,
    )
    assert pt_unaligned.n_patches == (20 + 5 - 8) // 5 + 1 == 4
    pt_unaligned.eval()
    with torch.no_grad():
        toks_pt = pt_unaligned.encode_tokens(x_endo, x_exo=x_exo)
        toks_pt_exo_shift = pt_unaligned.encode_tokens(x_endo_pert, x_exo=x_exo_pert)
        assert toks_pt.shape == (bsz, 4, 32)
        assert torch.equal(toks_pt, toks_pt_exo_shift)
        # Scaling target channel 0 IS preserved under norm_scope='non_target_only'
        x_endo_target_scaled = x_endo.clone()
        x_endo_target_scaled[:, :, 0] = 3.5 * x_endo[:, :, 0] + 1.5
        toks_pt_target_scaled = pt_unaligned.encode_tokens(x_endo_target_scaled, x_exo=x_exo)
        assert float((toks_pt_target_scaled - toks_pt).abs().max().item()) > 1e-2

    # 3) iTransformerQR: use_instance_norm=True + norm_scope='non_target_only'
    it_nt = iTransformerQR(
        seq_len=20,
        horizon=10,
        d_endo=d_endo,
        d_exo=d_exo,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        dropout=0.0,
        use_instance_norm=True,
        norm_scope="non_target_only",
        head_type="direct_iqf",
        direct_head_hidden=32,
    )
    it_nt.eval()
    x_exo_pos_shift = 3.0 * x_exo + 2.5
    x_endo_non_target_shift = x_endo.clone()
    x_endo_non_target_shift[:, :, 1:] = 3.0 * x_endo[:, :, 1:] + 2.5
    with torch.no_grad():
        out_it_base = it_nt.forward_standardized(x_endo, x_exo=x_exo)
        out_it_exo_shift = it_nt.forward_standardized(
            x_endo_non_target_shift, x_exo=x_exo_pos_shift
        )
        out_it_target_shift = it_nt.forward_standardized(x_endo_target_scaled, x_exo=x_exo)
    assert float((out_it_exo_shift - out_it_base).abs().max().item()) < 1e-4
    assert float((out_it_target_shift - out_it_base).abs().max().item()) > 1e-3
    assert it_nt.encode_tokens(x_endo, x_exo=x_exo).shape == (bsz, 1, 32)
    assert it_nt.encode_repr(x_endo, x_exo=x_exo).shape == (bsz, 32)

    # 4) TimeXerQR: endo_target_only_to_exo=True routes aux endo channels (1..d_endo-1) to exo tokens
    tx_clean = _make_tslib_backbone("timexer", seq_len=20, patch_len=10, patch_stride=10)
    assert isinstance(tx_clean, TimeXerQR)
    assert tx_clean.endo_target_only_to_exo is True
    assert tx_clean.patch_proj.in_features == 1 * 10
    assert tx_clean.eff_d_exo == d_exo + (d_endo - 1) == 21
    assert tx_clean.text_embed is None
    toks_tx = tx_clean.encode_tokens(x_endo, x_exo=x_exo)
    assert toks_tx.shape == (bsz, 3, 16)
    assert tx_clean.encode_repr(x_endo, x_exo=x_exo).shape == (bsz, 3 * 16)


def test_sprint414_direct_heads_and_neural_scale_head_invariants() -> None:
    """Verify SPEC §3.2-3.3 DirectIQFHead, DirectHTQFHead, and NeuralHorizonScaleHead invariants."""
    torch.manual_seed(415)
    n_q = len(STAGE1_QUANTILES)
    median_idx = STAGE1_QUANTILES.index(0.5)

    iqf = DirectIQFHead(d_in=32, horizon=10, hidden_dim=32, dropout=0.0)
    htqf = DirectHTQFHead(d_in=32, horizon=10, hidden_dim=32, dropout=0.0)

    # 1) 0% quantile crossings across 50 random heavy-variance draws in both train() and eval()
    rand_logits = torch.randn(50, 10, n_q) * 6.0
    rand_params = torch.randn(50, 10, 4) * 6.0
    for is_train in (True, False):
        iqf.train(is_train)
        htqf.train(is_train)
        q_iqf = iqf.reconstruct_from_logits(rand_logits)
        q_htqf = htqf.reconstruct_from_params(rand_params)
        assert q_iqf.shape == (50, 10, n_q)
        assert q_htqf.shape == (50, 10, n_q)
        assert torch.all(q_iqf[..., :-1] < q_iqf[..., 1:])
        assert torch.all(q_htqf[..., :-1] < q_htqf[..., 1:])
        assert float(non_crossing_penalty_general(q_iqf)) == 0.0
        assert float(non_crossing_penalty_general(q_htqf)) == 0.0

    # 2) Neutral Student-t_5 / HTQF Step-0 symmetry on zero raw logits/params + non-zero h_enc grad
    q_iqf_zero = iqf.reconstruct_from_logits(torch.zeros(2, 10, n_q))
    assert torch.allclose(q_iqf_zero[..., median_idx], torch.zeros(2, 10), atol=1e-6)
    unit_scale = math.sqrt((5.0 - 2.0) / 5.0)
    z_t5 = torch.tensor(
        [float(scipy.stats.t.ppf(tau, df=5.0)) * unit_scale for tau in STAGE1_QUANTILES],
        dtype=torch.float32,
    )
    expected_dz = z_t5[1:] - z_t5[:-1] + iqf.eps_delta
    actual_dz = q_iqf_zero[0, 0, 1:] - q_iqf_zero[0, 0, :-1]
    assert torch.allclose(actual_dz, expected_dz, atol=1e-4)

    q_htqf_zero = htqf.reconstruct_from_params(torch.zeros(2, 10, 4))
    idx_025 = STAGE1_QUANTILES.index(0.025)
    idx_975 = STAGE1_QUANTILES.index(0.975)
    assert torch.allclose(q_htqf_zero[..., median_idx], torch.zeros(2, 10), atol=1e-6)
    assert torch.allclose(q_htqf_zero[..., idx_025], -q_htqf_zero[..., idx_975], atol=1e-5)

    for head in (iqf, htqf):
        h_enc = torch.randn(3, 32, requires_grad=True)
        q_out = head(h_enc)
        assert torch.all(q_out[..., :-1] < q_out[..., 1:])
        q_out.sum().backward()
        assert h_enc.grad is not None and float(h_enc.grad.norm().item()) > 0.0

    # 3) NeuralHorizonScaleHead Step-0 exact sqrt(h) * revin_sigma parity & zero gjr_cum_sigma dependency
    scale_head = NeuralHorizonScaleHead(
        horizon=10, hidden_dim=16, max_log_scale=1.0, scale_source="revin_neural"
    )
    x_endo = torch.randn(3, 20, 3)
    x_exo = torch.randn(3, 20, 19)
    revin_sigma = torch.tensor([0.012, 0.025, 0.041], dtype=torch.float32)
    sigma_h_none = scale_head(
        x_endo=x_endo, x_exo=x_exo, revin_sigma=revin_sigma, gjr_cum_sigma=None
    )
    sigma_h_ignored_gjr = scale_head(
        x_endo=x_endo,
        x_exo=x_exo,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=torch.full((3, 10), 99.0),
    )
    sqrt_h = torch.arange(1, 11, dtype=torch.float32).sqrt().unsqueeze(0)
    expected_step0 = revin_sigma.unsqueeze(1) * sqrt_h
    assert torch.allclose(sigma_h_none, expected_step0, atol=1e-6)
    assert torch.equal(sigma_h_none, sigma_h_ignored_gjr)


def test_sprint414_tail_robust_direct_quantile_loss_invariants() -> None:
    """Verify SPEC §3.4 TailRobustDirectQuantileLoss across es_kind, asymmetry, NaN masks, and bf16."""
    torch.manual_seed(416)
    bsz, horizon, n_q = 4, 10, len(STAGE1_QUANTILES)
    base_knots = torch.linspace(-2.5, 2.5, n_q).view(1, 1, n_q)

    # 1) Finite positive loss & finite non-zero gradients across all es_kind variants
    for es_kind in ("fz_sigmoid", "huber_es", "fz0", "none"):
        criterion = TailRobustDirectQuantileLoss(
            lambda_left=3.0,
            p_left=2.0,
            alpha_es=0.05,
            lambda_es=0.05,
            es_kind=es_kind,
            lambda_cal=0.01,
        )
        pred = (base_knots * 0.03 + 0.001 * torch.randn(bsz, horizon, 1)).clone().requires_grad_(True)
        target = torch.randn(bsz, horizon) * 0.025
        scale_sigma = torch.full((bsz, horizon), 0.02)
        center_mu = torch.zeros(bsz, horizon)
        loss, metrics = criterion(
            pred, target, scale_sigma=scale_sigma, center_mu=center_mu
        )
        assert torch.isfinite(loss) and float(loss.item()) > 0.0
        assert all(math.isfinite(v) for v in metrics.values())
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert float(pred.grad.norm().item()) > 0.0

    # 2) Left-tail weight asymmetry: v(0.025) > v(0.975)
    crit_qw = TailRobustDirectQuantileLoss(lambda_left=3.0, p_left=2.0, es_kind="none")
    idx_left = STAGE1_QUANTILES.index(0.025)
    idx_right = STAGE1_QUANTILES.index(0.975)
    v_left = 1.0 + 3.0 * ((1.0 - 0.025) ** 2.0)
    v_right = 1.0 + 3.0 * ((1.0 - 0.975) ** 2.0)
    assert v_left > 3.5 * v_right
    # Check stored qw_weights reflect exact v(tau) * w_trap(tau) ratio
    w_trap_left = 0.5 * (STAGE1_QUANTILES[idx_left + 1] - STAGE1_QUANTILES[idx_left - 1])
    w_trap_right = 0.5 * (STAGE1_QUANTILES[idx_right + 1] - STAGE1_QUANTILES[idx_right - 1])
    assert (crit_qw.qw_weights[idx_left] / w_trap_left) > 3.5 * (
        crit_qw.qw_weights[idx_right] / w_trap_right
    )

    # 3) Masked NaN/Inf targets safety + bf16 autocast safety
    crit_fz = TailRobustDirectQuantileLoss(es_kind="fz_sigmoid")
    pred_nan_test = (base_knots * 0.02).expand(bsz, horizon, n_q).clone().requires_grad_(True)
    target_with_nan = torch.randn(bsz, horizon) * 0.02
    target_with_nan[1, :] = float("nan")
    target_with_nan[2, 5:] = float("inf")
    valid_mask = torch.ones((bsz, horizon), dtype=torch.bool)
    valid_mask[1, :] = False
    valid_mask[2, 5:] = False
    scale_with_nan = torch.full((bsz, horizon), 0.02)
    scale_with_nan[1, :] = float("nan")

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf16, metrics_bf16 = crit_fz(
            pred_nan_test,
            target_with_nan,
            valid_mask=valid_mask,
            scale_sigma=scale_with_nan,
        )
    assert torch.isfinite(loss_bf16)
    assert all(math.isfinite(v) for v in metrics_bf16.values())
    loss_bf16.backward()
    assert pred_nan_test.grad is not None
    assert torch.isfinite(pred_nan_test.grad).all()
    assert float(pred_nan_test.grad.norm().item()) > 0.0


def test_sprint414_set_transformer_text_encoder_invariants() -> None:
    """Verify SPEC §4.3 SetTransformerTextEncoder permutation invariance, dedup, M=0 safety, and Hawkes grads."""
    torch.manual_seed(417)
    raw_dim = 32
    bsz, seq_len, max_items = 2, 6, 4

    # 1) Strict permutation invariance when dedup_intra_bag_cos_threshold == 0.0 and temporal decay off
    enc_perm = SetTransformerTextEncoder(
        raw_dim=raw_dim,
        d_bot=16,
        d_out=8,
        n_heads=4,
        n_seeds=2,
        dropout=0.0,
        dedup_intra_bag_cos_threshold=0.0,
        use_temporal_decay=False,
    )
    enc_perm.eval()
    embs = torch.randn(bsz, seq_len, max_items, raw_dim)
    mask = torch.tensor(
        [[True, True, True, False]] * seq_len, dtype=torch.bool
    ).unsqueeze(0).expand(bsz, seq_len, max_items).clone()
    msg_count = torch.full((bsz, seq_len), 3, dtype=torch.int64)
    # Put sentinel garbage in masked slot 3 to confirm masked items never leak
    embs[:, :, 3, :] = 999.0
    perm_order = [2, 0, 1, 3]
    embs_perm = embs[:, :, perm_order, :]
    mask_perm = mask[:, :, perm_order]
    with torch.no_grad():
        out_orig = enc_perm(embs, mask, msg_count)
        out_perm = enc_perm(embs_perm, mask_perm, msg_count)
    assert out_orig.shape == (bsz, seq_len, 9)
    assert torch.allclose(out_orig, out_perm, atol=1e-5)

    # 2) Causal syndication duplicate discounting when dedup_intra_bag_cos_threshold=0.9
    enc_nodup = SetTransformerTextEncoder(
        raw_dim=raw_dim,
        d_bot=16,
        d_out=8,
        n_heads=4,
        n_seeds=2,
        dropout=0.0,
        dedup_intra_bag_cos_threshold=0.0,
        dedup_duplicate_weight=0.1,
        use_temporal_decay=False,
    )
    enc_dedup = SetTransformerTextEncoder(
        raw_dim=raw_dim,
        d_bot=16,
        d_out=8,
        n_heads=4,
        n_seeds=2,
        dropout=0.0,
        dedup_intra_bag_cos_threshold=0.9,
        dedup_duplicate_weight=0.1,
        use_temporal_decay=False,
    )
    enc_dedup.load_state_dict(enc_nodup.state_dict())
    enc_nodup.eval()
    enc_dedup.eval()

    headline_a = torch.randn(raw_dim)
    headline_a_reprint = headline_a + 1e-3 * torch.randn(raw_dim)
    headline_b = -headline_a + 0.5 * torch.randn(raw_dim)
    bag_synd = torch.zeros(1, 1, 3, raw_dim)
    bag_synd[0, 0, 0] = headline_a
    bag_synd[0, 0, 1] = headline_a_reprint
    bag_synd[0, 0, 2] = headline_b
    mask_3 = torch.ones(1, 1, 3, dtype=torch.bool)
    mask_unique = torch.tensor([[[True, False, True]]], dtype=torch.bool)
    cnt_2 = torch.tensor([[2]], dtype=torch.int64)
    with torch.no_grad():
        _, w_nodup = enc_nodup(bag_synd, mask_3, cnt_2, return_weights=True)
        out_dedup, w_dedup = enc_dedup(bag_synd, mask_3, cnt_2, return_weights=True)
        dup_rate_synd = enc_dedup.get_text_diagnostics()["text_syndication_dup_rate"]
        out_unique = enc_dedup(bag_synd, mask_unique, cnt_2)
        dup_rate_unique = enc_dedup.get_text_diagnostics()["text_syndication_dup_rate"]
        out_unpenalized = enc_nodup(bag_synd, mask_3, cnt_2)
    # Duplicate slot 1 receives strictly lower PMA attention weight under dedup=0.9
    assert float(w_dedup[0, 0, 1].item()) < float(w_nodup[0, 0, 1].item())
    assert dup_rate_synd == pytest.approx(1.0 / 3.0)
    assert dup_rate_unique == 0.0
    dist_dedup = float((out_dedup[..., :-1] - out_unique[..., :-1]).norm().item())
    dist_nodup = float((out_unpenalized[..., :-1] - out_unique[..., :-1]).norm().item())
    assert dist_dedup < dist_nodup

    # 3) M=0 and all-empty-bag 0-NaN safety in forward & backward + Hawkes temporal bias grads
    enc_hawkes = SetTransformerTextEncoder(
        raw_dim=raw_dim,
        d_bot=16,
        d_out=8,
        n_heads=4,
        n_seeds=2,
        dropout=0.0,
        dedup_intra_bag_cos_threshold=0.9,
        use_temporal_decay=True,
    )
    out_m0 = enc_hawkes(
        torch.zeros(bsz, seq_len, 0, raw_dim),
        torch.zeros(bsz, seq_len, 0, dtype=torch.bool),
        torch.zeros(bsz, seq_len, dtype=torch.int64),
    )
    assert torch.equal(out_m0, torch.zeros(bsz, seq_len, 9))

    empty_embs = torch.randn(bsz, seq_len, 3, raw_dim, requires_grad=True)
    empty_mask = torch.zeros(bsz, seq_len, 3, dtype=torch.bool)
    empty_cnt = torch.zeros(bsz, seq_len, dtype=torch.int64)
    out_empty = enc_hawkes(empty_embs, empty_mask, empty_cnt)
    assert torch.equal(out_empty, torch.zeros(bsz, seq_len, 9))
    out_empty.sum().backward()
    assert empty_embs.grad is not None and torch.isfinite(empty_embs.grad).all()

    enc_hawkes.train()
    enc_hawkes.zero_grad(set_to_none=True)
    age_h = torch.tensor([1.0, 6.0, 36.0, 0.0]).view(1, 1, 4).expand(bsz, seq_len, 4).clone()
    off_h = torch.tensor([0.0, 1.0, 1.0, 0.0]).view(1, 1, 4).expand(bsz, seq_len, 4).clone()
    out_hw = enc_hawkes(
        embs, mask, msg_count, bag_age_hours=age_h, bag_is_offhours=off_h
    )
    assert out_hw.shape == (bsz, seq_len, 9)
    assert torch.isfinite(out_hw).all()
    (out_hw ** 2).mean().backward()
    _assert_grads_finite_and_some_nonzero(enc_hawkes, require_all=True)
    assert enc_hawkes.alpha_age is not None and enc_hawkes.alpha_age.grad is not None
    assert float(enc_hawkes.alpha_age.grad.abs().item()) > 0.0


@pytest.mark.parametrize("family", ["dlinear", "patchtst", "itransformer", "timexer"])
@pytest.mark.parametrize("fusion_kind", ["timemmd", "msgca"])
@pytest.mark.parametrize("head_type", ["direct_iqf", "direct_htqf"])
def test_sprint414_multimodal_fusion_wrappers_across_all_4_backbones(
    family: Literal["dlinear", "patchtst", "itransformer", "timexer"],
    fusion_kind: Literal["timemmd", "msgca"],
    head_type: Literal["direct_iqf", "direct_htqf"],
) -> None:
    """Verify SPEC §4.1-4.2 unimodal Step-0/empty-news bit-exact parity, 0% crossings, and 2-step grads."""
    torch.manual_seed(418)
    bsz, seq_len, horizon, d_endo, d_exo, d_text = 2, 20, 10, 3, 19, 17
    backbone = _make_tslib_backbone(
        family, seq_len=seq_len, patch_len=10, patch_stride=10, head_type=head_type, dropout=0.0
    )
    wrapper: nn.Module
    if fusion_kind == "timemmd":
        wrapper = TimeMMDLateFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            hidden_dim=32,
            dropout=0.0,
            weight_text_init=0.0,
        )
    else:
        wrapper = MSGCACrossModalFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            n_heads=4,
            dropout=0.0,
        )

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text_mixed = torch.randn(bsz, seq_len, d_text)
    x_text_mixed[:, :, -1] = torch.abs(x_text_mixed[:, :, -1]) + 0.5
    # Sample 1 has completely empty news (including x_text[..., -1] == 0)
    x_text_mixed[1].zero_()
    x_text_all_empty = torch.zeros(bsz, seq_len, d_text)
    mu = torch.tensor([0.001, -0.002], dtype=torch.float32)
    sigma = torch.tensor([0.018, 0.027], dtype=torch.float32)

    # (a) Exact bit-for-bit equality to unimodal backbone at Step 0 (even with non-empty news)
    #     AND when fusion gate is non-zero whenever a sample's news window is empty (x_text == 0)
    wrapper.eval()
    backbone.eval()
    with torch.no_grad():
        unimodal_out = backbone(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
        fused_step0 = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_mixed, revin_mu=mu, revin_sigma=sigma
        )
        assert torch.equal(fused_step0, unimodal_out)

        if isinstance(wrapper, TimeMMDLateFusionWrapper):
            wrapper.weight_text.fill_(0.35)
        else:
            assert isinstance(wrapper, MSGCACrossModalFusionWrapper)
            wrapper.msgca_gate.fill_(0.45)
        fused_nonzero_gate_mixed = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_mixed, revin_mu=mu, revin_sigma=sigma
        )
        fused_nonzero_gate_empty = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_all_empty, revin_mu=mu, revin_sigma=sigma
        )
        assert torch.equal(fused_nonzero_gate_empty, unimodal_out)
        assert torch.equal(fused_nonzero_gate_mixed[1], unimodal_out[1])
        assert not torch.equal(fused_nonzero_gate_mixed[0], unimodal_out[0])
        if isinstance(wrapper, TimeMMDLateFusionWrapper):
            wrapper.weight_text.zero_()
        else:
            wrapper.msgca_gate.zero_()

    # (b) 2-step synthetic training loop: Step 0 wakes gate, Step 1 updates both numeric & text branches
    criterion = TailRobustDirectQuantileLoss(es_kind="fz_sigmoid")
    optimizer = torch.optim.AdamW(wrapper.parameters(), lr=5e-3)
    target = torch.randn(bsz, horizon) * 0.02
    scale_sigma = sigma.unsqueeze(1) * torch.arange(1, horizon + 1, dtype=torch.float32).sqrt()

    wrapper.train()
    for step_idx in range(2):
        optimizer.zero_grad(set_to_none=True)
        out_train = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_mixed, revin_mu=mu, revin_sigma=sigma
        )
        # 0% quantile crossings in train()
        assert torch.all(out_train[..., :-1] < out_train[..., 1:])
        loss, _ = criterion(out_train, target, scale_sigma=scale_sigma)
        assert torch.isfinite(loss)
        loss.backward()
        if step_idx == 0:
            if isinstance(wrapper, TimeMMDLateFusionWrapper):
                assert wrapper.weight_text.grad is not None
                assert float(wrapper.weight_text.grad.abs().item()) > 0.0
            else:
                assert isinstance(wrapper, MSGCACrossModalFusionWrapper)
                assert wrapper.msgca_gate.grad is not None
                assert float(wrapper.msgca_gate.grad.abs().item()) > 0.0
        else:
            # Step 1: gate != 0 -> all numeric backbone & text fusion parameters receive finite non-zero grads
            _assert_grads_finite_and_some_nonzero(wrapper, require_all=True)
        optimizer.step()

    # (c) Post-training eval(): 0% quantile crossings & strict invariance of empty-news windows to text gate
    wrapper.eval()
    with torch.no_grad():
        fused_mixed_after = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_mixed, revin_mu=mu, revin_sigma=sigma
        )
        fused_empty_after = wrapper(
            x_endo, x_exo=x_exo, x_text=x_text_all_empty, revin_mu=mu, revin_sigma=sigma
        )
        if isinstance(wrapper, TimeMMDLateFusionWrapper):
            saved_gate = float(wrapper.weight_text.item())
            wrapper.weight_text.zero_()
            fused_empty_gate0 = wrapper(
                x_endo, x_exo=x_exo, x_text=x_text_all_empty, revin_mu=mu, revin_sigma=sigma
            )
            wrapper.weight_text.fill_(saved_gate)
        else:
            assert isinstance(wrapper, MSGCACrossModalFusionWrapper)
            saved_gate = float(wrapper.msgca_gate.item())
            wrapper.msgca_gate.zero_()
            fused_empty_gate0 = wrapper(
                x_endo, x_exo=x_exo, x_text=x_text_all_empty, revin_mu=mu, revin_sigma=sigma
            )
            wrapper.msgca_gate.fill_(saved_gate)
    assert torch.all(fused_mixed_after[..., :-1] < fused_mixed_after[..., 1:])
    assert torch.equal(fused_empty_after, fused_empty_gate0)
    assert torch.equal(fused_mixed_after[1], fused_empty_after[1])
    assert not torch.equal(fused_mixed_after[0], fused_empty_after[0])


def test_sprint414_paper_clean_300_and_hydra_train_wiring_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SPEC §5-6 paper_clean_300 resolution and Hydra train.py 1-batch wiring across all 13 configs."""
    # 1) CLI & config wiring for paper_clean_300
    cache_args = cache_script.build_arg_parser().parse_args(
        ["--ticker-set", "paper_clean_300", "--diagnose-only"]
    )
    assert cache_args.ticker_set == "paper_clean_300"
    eco_args = build_eco_parser().parse_args(
        ["--model", "gjr_garch", "--ticker-set", "paper_clean_300"]
    )
    assert eco_args.ticker_set == "paper_clean_300"
    mat_args = build_matrix_parser().parse_args(
        ["--ticker-set", "paper_clean_300", "--dry-run"]
    )
    assert mat_args.ticker_set == "paper_clean_300"

    cfg_c300 = _compose_cfg(["data=fnspid_stage1_clean300", "model=timexer_tslib_direct"])
    assert cfg_c300.data.name == "fnspid_stage1_clean300"
    assert int(cfg_c300.data.clean_universe_size) == 300
    assert str(cfg_c300.data.revin_vol_mode) == "ewma"
    assert bool(cfg_c300.data.use_frozen_gjr_anchor) is False
    assert str(cfg_c300.data.clean_universe_manifest).endswith(
        "/cache/paper_clean_300_universe.json"
    )

    # Verify default fnspid_stage1.yaml auto-routes paper_clean_300 -> target_size=300 & paper_clean_300_universe.json
    raw_default_data_cfg = OmegaConf.load(CONFIG_DIR / "data" / "fnspid_stage1.yaml")
    assert isinstance(raw_default_data_cfg, DictConfig)
    auto_manifest_path = _resolve_clean_universe_manifest_path(
        raw_default_data_cfg, tmp_path, None, ticker_set="paper_clean_300"
    )
    assert auto_manifest_path == tmp_path / "cache" / "paper_clean_300_universe.json"

    captured_scan: dict[str, Any] = {}

    def _fake_load_spy(root: Path, spy_path: Path | None = None) -> pd.DataFrame:
        idx = pd.bdate_range("2020-01-02", periods=10)
        return pd.DataFrame({"Close": np.linspace(300.0, 310.0, 10)}, index=idx)

    def _fake_select_universe(prices_dir: Path, spy_df: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
        captured_scan.update(kwargs)
        t_size = int(kwargs["target_size"])
        selected = [f"EQ{i:03d}" for i in range(t_size)]
        return {
            "tickers": selected,
            "n_selected": t_size,
            "n_passed_filters": t_size,
            "n_candidates_scanned": t_size + 5,
            "exclude_non_equity": bool(kwargs.get("exclude_non_equity", True)),
        }

    monkeypatch.setattr(cache_script, "_load_spy_df_for_root", _fake_load_spy)
    monkeypatch.setattr(cache_script, "select_clean_liquid_universe", _fake_select_universe)

    tickers_300, written_manifest = resolve_ticker_universe(
        raw_default_data_cfg,
        root=tmp_path,
        ticker_set="paper_clean_300",
        folds=(1, 2, 3),
    )
    assert captured_scan["target_size"] == 300
    assert len(tickers_300) == 300
    assert written_manifest == tmp_path / "cache" / "paper_clean_300_universe.json"
    assert written_manifest.is_file()

    # 2) End-to-end Hydra build_model + build_text_encoder + build_stage1_loss + 1-batch fwd/bwd
    torch.manual_seed(419)
    b_dates, n_assets, seq_len, horizon, max_items = 1, 2, 20, 10, 2
    x_endo_p = torch.randn(b_dates, n_assets, seq_len, 3)
    x_exo_p = torch.randn(b_dates, n_assets, seq_len, 19)
    mu_p = torch.randn(b_dates, n_assets) * 0.003
    sigma_p = torch.rand(b_dates, n_assets) * 0.02 + 0.01
    target_p = torch.randn(b_dates, n_assets, horizon) * 0.02
    scale_p = sigma_p.unsqueeze(-1) * torch.arange(1, horizon + 1, dtype=torch.float32).sqrt()

    bag_embs = torch.randn(b_dates * n_assets, seq_len, max_items, 768)
    bag_mask = torch.zeros(b_dates * n_assets, seq_len, max_items, dtype=torch.bool)
    bag_mask[:, ::5, :2] = True
    msg_count = bag_mask.sum(dim=-1)
    bag_age = torch.rand(b_dates * n_assets, seq_len, max_items) * 30.0
    bag_off = (bag_age > 16.0).to(dtype=torch.float32)

    unimodal_models = [
        "dlinear_tslib_direct",
        "patchtst_tslib_direct",
        "itransformer_tslib_direct",
        "timexer_tslib_direct",
    ]
    multimodal_models = [
        "dlinear_tslib_timemmd",
        "patchtst_tslib_timemmd",
        "itransformer_tslib_timemmd",
        "timexer_tslib_timemmd",
        "dlinear_tslib_msgca",
        "patchtst_tslib_msgca",
        "itransformer_tslib_msgca",
        "timexer_tslib_msgca",
        "itransformer_qr_timemmd",
    ]
    fast_bb_overrides = [
        "model.d_model=16",
        "model.n_heads=4",
        "model.e_layers=1",
        "model.d_ff=32",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for m_name in unimodal_models:
            cfg_u = compose(
                config_name="config",
                overrides=[
                    "data=fnspid_stage1_clean300",
                    f"model={m_name}",
                    f"data.lookback_T={seq_len}",
                    "data.patch_len=10",
                    "data.patch_stride=10",
                    *fast_bb_overrides,
                ],
            )
            model_u = build_model(cfg_u)
            assert build_text_encoder(cfg_u) is None
            crit_u = build_stage1_loss(cfg_u)
            assert isinstance(crit_u, TailRobustDirectQuantileLoss)
            model_u.train()
            preds_u = model_u.forward_panel(  # type: ignore[operator]
                x_endo_p, x_exo=x_exo_p, revin_mu=mu_p, revin_sigma=sigma_p
            )
            assert preds_u.shape == (b_dates, n_assets, horizon, len(STAGE1_QUANTILES))
            assert torch.all(preds_u[..., :-1] < preds_u[..., 1:])
            loss_u, _ = crit_u(preds_u, target_p, scale_sigma=scale_p)
            assert torch.isfinite(loss_u)
            model_u.zero_grad(set_to_none=True)
            loss_u.backward()
            _assert_grads_finite_and_some_nonzero(model_u, require_all=False)

        for m_name in multimodal_models:
            for agg in ("gated_mil", "set_transformer"):
                cfg_m = compose(
                    config_name="config",
                    overrides=[
                        "data=fnspid_stage1_clean300",
                        f"model={m_name}",
                        f"data.lookback_T={seq_len}",
                        "data.patch_len=10",
                        "data.patch_stride=10",
                        f"data.text.aggregation={agg}",
                        "data.text.dedup_intra_bag_cos_threshold=0.9",
                        "data.text.d_bot=32",
                        *fast_bb_overrides,
                    ],
                )
                model_m = build_model(cfg_m)
                text_enc = build_text_encoder(cfg_m)
                if agg == "gated_mil":
                    assert isinstance(text_enc, GatedAttentionMILTextEncoder)
                else:
                    assert isinstance(text_enc, SetTransformerTextEncoder)
                crit_m = build_stage1_loss(cfg_m)

                with torch.no_grad():
                    if isinstance(model_m, TimeMMDLateFusionWrapper):
                        model_m.weight_text.fill_(0.15)
                    elif isinstance(model_m, MSGCACrossModalFusionWrapper):
                        model_m.msgca_gate.fill_(0.15)

                model_m.train()
                text_enc.train()
                x_text_flat = text_enc(
                    bag_embs,
                    bag_mask,
                    msg_count,
                    bag_age_hours=bag_age,
                    bag_is_offhours=bag_off,
                )
                x_text_p = x_text_flat.reshape(b_dates, n_assets, seq_len, -1)
                preds_m = model_m.forward_panel(  # type: ignore[operator]
                    x_endo_p,
                    x_exo=x_exo_p,
                    x_text=x_text_p,
                    revin_mu=mu_p,
                    revin_sigma=sigma_p,
                )
                assert preds_m.shape == (b_dates, n_assets, horizon, len(STAGE1_QUANTILES))
                assert torch.isfinite(preds_m).all()
                if "_tslib_" in m_name:
                    assert torch.all(preds_m[..., :-1] < preds_m[..., 1:])
                loss_m, _ = crit_m(preds_m, target_p, scale_sigma=scale_p)
                assert torch.isfinite(loss_m)
                model_m.zero_grad(set_to_none=True)
                text_enc.zero_grad(set_to_none=True)
                loss_m.backward()
                _assert_grads_finite_and_some_nonzero(model_m, require_all=False)
                _assert_grads_finite_and_some_nonzero(text_enc, require_all=True)
