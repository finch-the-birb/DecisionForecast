"""Smoke and invariant tests for TimeXerQR M3 text cross-attention gate and empty-news masking."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from src.models.quantile_losses import Stage1QuantileHuberLoss
from src.models.text_mil import GatedAttentionMILTextEncoder, NaiveMeanTextEncoder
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


@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
def test_m3_zero_gate_exact_forward_equivalence_with_m1(decoding_mode: str) -> None:
    torch.manual_seed(7)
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
    )
    with torch.no_grad():
        _copy_shared_endo_exo_weights(m1, m3)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text) * 3.0
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01

    for is_train in (False, True):
        m1.train(is_train)
        m3.train(is_train)
        with torch.no_grad():
            out_m1 = m1(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
            out_m3 = m3(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
        assert torch.equal(out_m3, out_m1), (
            f"Expected exact M3==M1 equivalence at text_gate=0.0 ({decoding_mode}, train={is_train}); "
            f"max diff={(out_m3 - out_m1).abs().max().item()}"
        )


@pytest.mark.parametrize("decoding_mode", ["direct", "recursive"])
def test_m3_empty_news_strictly_zero_delta_even_with_open_gate(decoding_mode: str) -> None:
    torch.manual_seed(13)
    bsz, seq_len, horizon = 2, 96, 10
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
        text_gate_init=0.5,
    )
    assert m3.text_embed is not None and m3.text_embed.bias is None
    assert m3.msg_vol_embed is not None and m3.msg_vol_embed.bias is None

    with torch.no_grad():
        _copy_shared_endo_exo_weights(m1, m3)

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    # Sample 0 has news, sample 1 has strictly empty news
    x_text_mixed = torch.zeros(bsz, seq_len, d_text)
    x_text_mixed[0] = torch.randn(seq_len, d_text)
    x_text_all_zero = torch.zeros(bsz, seq_len, d_text)
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01

    m1.eval()
    m3.eval()
    with torch.no_grad():
        out_m1 = m1(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
        out_m3_zero = m3(x_endo, x_exo=x_exo, x_text=x_text_all_zero, revin_mu=mu, revin_sigma=sigma)
        out_m3_mixed = m3(x_endo, x_exo=x_exo, x_text=x_text_mixed, revin_mu=mu, revin_sigma=sigma)

    assert torch.equal(out_m3_zero, out_m1)
    assert torch.equal(out_m3_mixed[1], out_m1[1])
    assert not torch.allclose(out_m3_mixed[0], out_m1[0], atol=1e-6)


@pytest.mark.parametrize("encoder_cls", [GatedAttentionMILTextEncoder, NaiveMeanTextEncoder])
def test_m3_text_gate_step0_and_step1_gradient_flow(
    encoder_cls: type[GatedAttentionMILTextEncoder | NaiveMeanTextEncoder],
) -> None:
    torch.manual_seed(29)
    bsz, seq_len, max_items, horizon = 2, 96, 3, 10
    text_encoder = encoder_cls(raw_dim=768, d_bot=64, d_out=16, dropout=0.4)
    model = TimeXerQR(
        seq_len=seq_len,
        horizon=horizon,
        d_endo=3,
        d_exo=19,
        d_text=17,
        mode="M3",
        text_gate_init=0.0,
    )
    text_encoder.train()
    model.train()

    bag_embs = torch.randn(bsz, seq_len, max_items, 768)
    bag_mask = torch.zeros(bsz, seq_len, max_items, dtype=torch.bool)
    msg_count = torch.zeros(bsz, seq_len, dtype=torch.int64)
    bag_mask[:, ::4, :2] = True
    msg_count[:, ::4] = 2

    x_endo = torch.randn(bsz, seq_len, 3)
    x_exo = torch.randn(bsz, seq_len, 19)
    mu = torch.zeros(bsz)
    sigma = torch.ones(bsz) * 0.02
    y = torch.randn(bsz, horizon) * 0.02

    criterion = Stage1QuantileHuberLoss()
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(text_encoder.parameters()), lr=1e-2
    )

    # Step 0: text_gate == 0 -> all parameters have finite non-None grads and text_gate receives non-zero grad
    optimizer.zero_grad(set_to_none=True)
    x_text0 = text_encoder(bag_embs, bag_mask, msg_count)
    preds0 = model(x_endo, x_exo=x_exo, x_text=x_text0, revin_mu=mu, revin_sigma=sigma)
    loss0, _ = criterion(preds0, y)
    loss0.backward()

    gate_grads0 = [
        float(layer.text_gate.grad.detach().abs().item())
        for layer in model.layers
        if layer.text_gate is not None and layer.text_gate.grad is not None
    ]
    assert len(gate_grads0) == len(model.layers)
    assert all(math.isfinite(g) and g > 0.0 for g in gate_grads0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    optimizer.step()
    gate_vals_after_step0 = model.get_text_gate_values()
    assert gate_vals_after_step0["mean_abs"] > 0.0

    # Step 1: now text_gate != 0 -> gradients propagate into both text_gate and text_encoder
    optimizer.zero_grad(set_to_none=True)
    x_text1 = text_encoder(bag_embs, bag_mask, msg_count)
    preds1 = model(x_endo, x_exo=x_exo, x_text=x_text1, revin_mu=mu, revin_sigma=sigma)
    loss1, _ = criterion(preds1, y)
    loss1.backward()

    enc_grad_norms = [
        float(p.grad.detach().norm().item())
        for p in text_encoder.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(enc_grad_norms) == sum(1 for p in text_encoder.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in enc_grad_norms)
    assert sum(enc_grad_norms) > 0.0

    assert model.text_embed is not None and model.text_embed.weight.grad is not None
    assert float(model.text_embed.weight.grad.abs().sum().item()) > 0.0
    assert model.msg_vol_embed is not None and model.msg_vol_embed.weight.grad is not None
    assert float(model.msg_vol_embed.weight.grad.abs().sum().item()) > 0.0


def test_get_text_gate_values_and_config_defaults() -> None:
    m3_zero = TimeXerQR(mode="M3", e_layers=2, text_gate_init=0.0)
    vals_zero = m3_zero.get_text_gate_values()
    assert set(vals_zero.keys()) == {"layer_0", "layer_1", "mean_abs"}
    assert all(math.isfinite(v) and v == 0.0 for v in vals_zero.values())

    m3_open = TimeXerQR(mode="M3", e_layers=3, text_gate_init=0.5)
    vals_open = m3_open.get_text_gate_values()
    assert set(vals_open.keys()) == {"layer_0", "layer_1", "layer_2", "mean_abs"}
    expected = math.tanh(0.5)
    assert vals_open["layer_0"] == pytest.approx(expected)
    assert vals_open["layer_1"] == pytest.approx(expected)
    assert vals_open["layer_2"] == pytest.approx(expected)
    assert vals_open["mean_abs"] == pytest.approx(abs(expected))

    for mode in ("M0", "M1", "M2"):
        m_other = TimeXerQR(mode=mode)  # type: ignore[arg-type]
        assert m_other.text_embed is None
        assert m_other.msg_vol_embed is None
        assert m_other.get_text_gate_values() == {}

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config", overrides=["data=fnspid_stage1", "model=timexer_qr"])
    assert float(cfg.model.text_gate_init) == pytest.approx(0.0)


@pytest.mark.parametrize("encoder_cls", [GatedAttentionMILTextEncoder, NaiveMeanTextEncoder])
def test_text_encoder_out_norm_and_msg_vol_scale(
    encoder_cls: type[GatedAttentionMILTextEncoder | NaiveMeanTextEncoder],
) -> None:
    torch.manual_seed(37)
    enc_default = encoder_cls(raw_dim=768, d_bot=64, d_out=16, dropout=0.4)
    enc_scaled = encoder_cls(raw_dim=768, d_bot=64, d_out=16, dropout=0.4, msg_vol_scale=0.25)
    enc_scaled.load_state_dict(enc_default.state_dict())
    enc_default.eval()
    enc_scaled.eval()

    bag_embs = torch.randn(2, 4, 2, 768)
    bag_mask = torch.zeros(2, 4, 2, dtype=torch.bool)
    msg_count = torch.zeros(2, 4, dtype=torch.int64)
    bag_mask[0, 0, :2] = True
    msg_count[0, 0] = 4

    with torch.no_grad():
        out_def = enc_default(bag_embs, bag_mask, msg_count)
        out_scl = enc_scaled(bag_embs, bag_mask, msg_count)

    # Empty days remain strictly 0.0 despite out_norm
    assert torch.equal(out_def[0, 1], torch.zeros(17))
    assert torch.equal(out_def[1], torch.zeros(4, 17))
    # Active day s_text is LayerNorm-stabilized (zero mean, unit std at init)
    assert out_def[0, 0, :16].mean().item() == pytest.approx(0.0, abs=1e-5)
    assert out_def[0, 0, :16].std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)
    # msg_vol_scale scales ln(1 + msg_count) cleanly
    assert out_def[0, 0, 16].item() == pytest.approx(math.log1p(4.0))
    assert out_scl[0, 0, 16].item() == pytest.approx(0.25 * math.log1p(4.0))
