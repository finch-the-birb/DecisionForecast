"""Synthetic 1-batch smoke & invariant tests for Stage 1 model ablations (M2, T1, N0-N3, D1)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.models.text_mil import NaiveMeanTextEncoder
from src.models.timexer_qr import TimeXerQR, pava_isotonic_projection

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _reference_sequential_pava_1d(values: list[float]) -> list[float]:
    """Classic O(Q) stack-based Pool Adjacent Violators reference for 1D verification."""
    blocks: list[list[float]] = []  # [sum, count]
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            last_sum, last_cnt = blocks.pop()
            blocks[-1][0] += last_sum
            blocks[-1][1] += last_cnt
    out: list[float] = []
    for total, cnt in blocks:
        mean_val = total / cnt
        out.extend([mean_val] * int(cnt))
    return out


def test_pava_isotonic_projection_exact_and_flat_plateaus() -> None:
    # Known inverted examples produce flat averaged plateaus
    x1 = torch.tensor([3.0, 1.0, 2.0], dtype=torch.float32)
    p1 = pava_isotonic_projection(x1)
    assert torch.allclose(p1, torch.tensor([2.0, 2.0, 2.0]), atol=1e-6)

    x2 = torch.tensor([0.4, 0.1, 0.8, 0.6], dtype=torch.float64)
    p2 = pava_isotonic_projection(x2)
    assert p2.dtype == torch.float64
    assert torch.allclose(p2, torch.tensor([0.25, 0.25, 0.7, 0.7], dtype=torch.float64), atol=1e-12)
    # PAVA flat plateaus differ from Chernozhukov rearrangement
    assert not torch.allclose(p2, torch.sort(x2).values)

    # Single-element edge case & dtype preservation
    x_single = torch.tensor([[0.42]], dtype=torch.float16)
    p_single = pava_isotonic_projection(x_single)
    assert p_single.dtype == torch.float16
    assert torch.allclose(p_single, x_single)

    # Randomized [B, H, Q] verification against sequential stack-based PAVA
    torch.manual_seed(7)
    rand_q = torch.randn(3, 5, 15, dtype=torch.float32)
    proj = pava_isotonic_projection(rand_q)
    assert proj.shape == rand_q.shape
    assert proj.dtype == rand_q.dtype
    assert proj.device == rand_q.device
    assert torch.all(proj[..., :-1] <= proj[..., 1:] + 1e-6)

    for b in range(rand_q.size(0)):
        for h in range(rand_q.size(1)):
            ref = _reference_sequential_pava_1d(rand_q[b, h].tolist())
            assert torch.allclose(proj[b, h], torch.tensor(ref, dtype=torch.float32), atol=1e-5)


def test_timexer_qr_m2_early_concat_one_batch_smoke() -> None:
    torch.manual_seed(11)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode="M2",
    )
    assert model.patch_proj.in_features == (d_endo + d_text) * model.patch_len
    assert model.exo_embed is not None
    assert model.text_embed is None

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text)
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    with pytest.raises(ValueError, match="x_text is required"):
        model(x_endo, x_exo=x_exo, x_text=None)

    model.train()
    out = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert out.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, metrics = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())

    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad
    ]
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in grads)
    assert sum(grads) > 0.0

    # Also check forward_panel in eval()
    model.eval()
    with torch.no_grad():
        panel_out = model.forward_panel(
            x_endo.unsqueeze(1),
            x_exo=x_exo.unsqueeze(1),
            x_text=x_text.unsqueeze(1),
            revin_mu=mu.unsqueeze(1),
            revin_sigma=sigma.unsqueeze(1),
        )
    assert panel_out.shape == (bsz, 1, horizon, len(STAGE1_QUANTILES))
    assert torch.all(panel_out[..., :-1] <= panel_out[..., 1:])


@pytest.mark.parametrize("monotonicity_mode", ["none", "softplus", "pava", "chernozhukov"])
def test_timexer_qr_monotonicity_modes_smoke(monotonicity_mode: str) -> None:
    torch.manual_seed(21)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo = 3, 19
    n_q = len(STAGE1_QUANTILES)

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        mode="M1",
        dropout=0.0,
        monotonicity_mode=monotonicity_mode,  # type: ignore[arg-type]
    )

    # Force descending quantile biases so unconstrained predictions violate monotonicity
    with torch.no_grad():
        descending = torch.linspace(1.0, -1.0, n_q)
        model.head.weight.mul_(0.01)
        model.head.bias.copy_(descending.repeat(horizon))

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    mu = torch.zeros(bsz)
    sigma = torch.ones(bsz)
    y = torch.randn(bsz, horizon) * 0.02

    model.train()
    out_train = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    assert out_train.shape == (bsz, horizon, n_q)
    assert torch.isfinite(out_train).all()

    criterion = Stage1QuantileHuberLoss()
    loss, _ = criterion(out_train, y)
    assert torch.isfinite(loss)
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )

    model.eval()
    with torch.no_grad():
        out_eval = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)

    if monotonicity_mode == "none":
        assert float(non_crossing_penalty_general(out_train.detach())) > 0.0
        assert float(non_crossing_penalty_general(out_eval)) > 0.0
        assert torch.allclose(out_eval, out_train.detach(), atol=1e-6)
    elif monotonicity_mode == "softplus":
        assert torch.all(out_train[..., :-1] <= out_train[..., 1:])
        assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
        assert float(non_crossing_penalty_general(out_train.detach())) == 0.0
        assert float(non_crossing_penalty_general(out_eval)) == 0.0
        # Verify exact softplus parameterization formula
        with torch.no_grad():
            flat_repr = model._encode_representation(x_endo, x_exo, None)
            raw = model.head(flat_repr).reshape(bsz, horizon, n_q)
            q_tilde_expected = torch.cat(
                [raw[..., :1], raw[..., :1] + torch.cumsum(F.softplus(raw[..., 1:]), dim=-1)],
                dim=-1,
            )
            sqrt_h = torch.arange(1, horizon + 1, dtype=torch.float32).sqrt().view(1, horizon, 1)
            assert torch.allclose(out_eval, sqrt_h * q_tilde_expected, atol=1e-5)
    elif monotonicity_mode == "pava":
        assert float(non_crossing_penalty_general(out_train.detach())) > 0.0
        assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:] + 1e-6)
        assert float(non_crossing_penalty_general(out_eval)) == 0.0
        expected_pava = pava_isotonic_projection(out_train.detach())
        assert torch.allclose(out_eval, expected_pava, atol=1e-6)
        # Verify PAVA produces flat plateaus distinct from Chernozhukov sort
        assert not torch.allclose(out_eval, torch.sort(out_train.detach(), dim=-1).values)
    else:  # chernozhukov
        assert float(non_crossing_penalty_general(out_train.detach())) > 0.0
        assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
        assert float(non_crossing_penalty_general(out_eval)) == 0.0
        assert torch.allclose(out_eval, torch.sort(out_train.detach(), dim=-1).values, atol=1e-6)


@pytest.mark.parametrize(
    ("mode", "monotonicity_mode"),
    [("M3", "chernozhukov"), ("M3", "softplus"), ("M2", "pava")],
)
def test_timexer_qr_d1_recursive_one_batch_smoke(mode: str, monotonicity_mode: str) -> None:
    torch.manual_seed(33)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17
    n_q = len(STAGE1_QUANTILES)

    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=d_endo,
        d_exo=d_exo,
        d_text=d_text,
        mode=mode,  # type: ignore[arg-type]
        dropout=0.0,
        monotonicity_mode=monotonicity_mode,  # type: ignore[arg-type]
        decoding_mode="recursive",
    )
    assert model.head.out_features == n_q  # 1-step head [B, 1, Q]

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text)
    mu = torch.tensor([0.002, -0.001], dtype=torch.float32)
    sigma = torch.tensor([0.02, 0.04], dtype=torch.float32)
    y = torch.randn(bsz, horizon) * 0.02

    model.train()
    out_train = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert out_train.shape == (bsz, horizon, n_q)
    assert torch.isfinite(out_train).all()
    if monotonicity_mode == "softplus":
        assert torch.all(out_train[..., :-1] <= out_train[..., 1:])

    criterion = Stage1QuantileHuberLoss()
    loss, metrics = criterion(out_train, y)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())

    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.requires_grad
    ]
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in grads)
    assert sum(grads) > 0.0

    # Verify diffusion denormalization relation against standardized rollout in eval/train
    q_tilde = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=None, revin_sigma=None)
    for h in range(1, horizon + 1):
        expected_h = h * mu.view(bsz, 1) + math.sqrt(h) * sigma.view(bsz, 1) * q_tilde[:, h - 1, :]
        assert torch.allclose(out_train[:, h - 1, :], expected_h, atol=1e-6)

    model.eval()
    with torch.no_grad():
        out_eval = model(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert out_eval.shape == (bsz, horizon, n_q)
    assert torch.isfinite(out_eval).all()
    assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:] + 1e-6)


@pytest.mark.parametrize("layer_mode", ["layer11", "scalar_mix"])
def test_naive_mean_text_encoder_t1_smoke(layer_mode: str) -> None:
    torch.manual_seed(44)
    bsz, seq_len, max_items = 2, 96, 4
    encoder = NaiveMeanTextEncoder(
        raw_dim=768,
        d_bot=64,
        d_out=16,
        dropout=0.4,
        layer_mode=layer_mode,  # type: ignore[arg-type]
    )
    encoder.train()

    if layer_mode == "layer11":
        bag_embs = torch.randn(bsz, seq_len, max_items, 768)
    else:
        bag_embs = torch.randn(bsz, seq_len, max_items, 4, 768)

    bag_mask = torch.zeros(bsz, seq_len, max_items, dtype=torch.bool)
    msg_count = torch.zeros(bsz, seq_len, dtype=torch.int64)
    # Active days
    bag_mask[0, 0, :3] = True
    msg_count[0, 0] = 3
    bag_mask[0, 5, :1] = True
    msg_count[0, 5] = 6
    bag_mask[1, 10, :2] = True
    msg_count[1, 10] = 2
    # Partial mismatch (mask non-empty but msg_count == 0 -> treated as empty)
    bag_mask[0, 1, 0] = True

    out, weights = encoder(bag_embs, bag_mask, msg_count, return_weights=True)
    assert out.shape == (bsz, seq_len, 17)
    assert out.dtype == torch.float32
    assert weights.shape == (bsz, seq_len, max_items)
    assert torch.isfinite(out).all()

    # Empty days have s_empty = 0 and ln(1+0) = 0
    assert torch.equal(out[0, 1], torch.zeros(17))
    assert torch.equal(out[1, 0], torch.zeros(17))
    assert torch.equal(weights[0, 1], torch.zeros(max_items))

    # Uniform arithmetic mean weights on active days
    assert torch.allclose(weights[0, 0, :3], torch.full((3,), 1.0 / 3.0))
    assert torch.equal(weights[0, 0, 3:], torch.zeros(1))
    assert torch.allclose(out[0, 5, 16], torch.log1p(torch.tensor(6.0)))

    # End-to-end backward through TimeXerQR(M3)
    forecaster = TimeXerQR(seq_len=seq_len, horizon=10, mode="M3", text_gate_init=0.1)
    forecaster.train()
    x_endo = torch.randn(bsz, seq_len, 3)
    x_exo = torch.randn(bsz, seq_len, 19)
    y = torch.randn(bsz, 10) * 0.02
    preds = forecaster(x_endo, x_exo=x_exo, x_text=out)
    loss, _ = Stage1QuantileHuberLoss()(preds, y)
    assert torch.isfinite(loss)

    encoder.zero_grad(set_to_none=True)
    forecaster.zero_grad(set_to_none=True)
    loss.backward()
    enc_grads = [p.grad.detach().norm().item() for p in encoder.parameters() if p.requires_grad]
    assert all(p.grad is not None for p in encoder.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in enc_grads)
    assert sum(enc_grads) > 0.0

    # Padded slots must not affect output in eval mode
    encoder.eval()
    bag_embs_pert = bag_embs.clone()
    bag_embs_pert[0, 0, 3] = 1e4
    with torch.no_grad():
        out_a = encoder(bag_embs, bag_mask, msg_count)
        out_b = encoder(bag_embs_pert, bag_mask, msg_count)
    assert torch.allclose(out_a, out_b, atol=1e-6)

    # Zero-item bag edge case
    zero_embs = (
        torch.empty(bsz, seq_len, 0, 768)
        if layer_mode == "layer11"
        else torch.empty(bsz, seq_len, 0, 4, 768)
    )
    zero_mask = torch.empty(bsz, seq_len, 0, dtype=torch.bool)
    out_zero, w_zero = encoder(zero_embs, zero_mask, msg_count, return_weights=True)
    assert out_zero.shape == (bsz, seq_len, 17)
    assert w_zero.shape == (bsz, seq_len, 0)
    assert torch.equal(out_zero, torch.zeros_like(out_zero))


@pytest.mark.parametrize(
    ("model_cfg_name", "expected_mode", "expected_decoding"),
    [
        ("timexer_qr_m2", "M2", "direct"),
        ("timexer_qr_d1", "M3", "recursive"),
    ],
)
def test_stage1_ablation_hydra_configs_compose(
    model_cfg_name: str,
    expected_mode: str,
    expected_decoding: str,
) -> None:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["data=fnspid_stage1", f"model={model_cfg_name}"])

    assert cfg.model.name == model_cfg_name
    assert cfg.model.variant == "timexer_qr"
    assert cfg.model.mode == expected_mode
    assert cfg.model.decoding_mode == expected_decoding
    assert cfg.model.monotonicity_mode == "chernozhukov"
    assert cfg.model.horizon == 10
    assert len(cfg.model.quantiles) == 15
    assert list(cfg.model.quantiles) == pytest.approx(list(STAGE1_QUANTILES))
    assert cfg.model.chernozhukov_sort_eval_only is True

    model = TimeXerQR(
        seq_len=int(cfg.data.lookback_T),
        horizon=int(cfg.model.horizon),
        d_endo=int(cfg.model.d_endo),
        d_exo=int(cfg.model.d_exo),
        d_text=int(cfg.model.d_text),
        mode=str(cfg.model.mode),  # type: ignore[arg-type]
        patch_len=int(cfg.model.patch_len),
        patch_stride=int(cfg.model.patch_stride),
        d_model=int(cfg.model.d_model),
        n_heads=int(cfg.model.n_heads),
        e_layers=int(cfg.model.e_layers),
        d_ff=int(cfg.model.d_ff),
        dropout=float(cfg.model.dropout),
        quantiles=tuple(float(q) for q in cfg.model.quantiles),
        monotonicity_mode=str(cfg.model.monotonicity_mode),  # type: ignore[arg-type]
        decoding_mode=str(cfg.model.decoding_mode),  # type: ignore[arg-type]
    )
    bsz = 2
    out = model(
        torch.randn(bsz, int(cfg.data.lookback_T), int(cfg.model.d_endo)),
        x_exo=torch.randn(bsz, int(cfg.data.lookback_T), int(cfg.model.d_exo)),
        x_text=torch.randn(bsz, int(cfg.data.lookback_T), int(cfg.model.d_text)),
    )
    assert out.shape == (bsz, int(cfg.model.horizon), len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()
