"""Synthetic 1-batch smoke and invariant tests for Stage 1 econometric and neural baselines."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.models.baselines_econometric import (
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    QRRidgeBaseline,
)
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    TimeMMDLateFusionWrapper,
    _diffusion_denormalize,
    iTransformerQR,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    Stage1QuantileHuberLoss,
    non_crossing_penalty_general,
)
from src.models.timexer_qr import TimeXerQR


def _assert_all_grads_finite_nonzero(model: torch.nn.Module) -> None:
    named_grads = [
        (name, p.grad.detach().norm().item())
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    ]
    missing = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing, f"Parameters missing gradients: {missing}"
    assert len(named_grads) > 0, "No trainable parameters found"
    assert all(math.isfinite(g) for _, g in named_grads), "Non-finite gradient detected"
    assert sum(g for _, g in named_grads) > 0.0, "All parameter gradients are zero"


@pytest.mark.smoke
def test_qr_ridge_baseline_smoke() -> None:
    rng = np.random.default_rng(0)
    n_train, n_test, seq_len, n_ch, horizon = 24, 6, 16, 4, 10
    x_train = rng.normal(0.0, 1.0, size=(n_train, seq_len, n_ch))
    signal = 0.02 * x_train[:, -1, 0][:, None]
    y_train = signal + rng.normal(0.0, 0.03, size=(n_train, horizon))
    x_test = rng.normal(0.0, 1.0, size=(n_test, seq_len, n_ch))

    model = QRRidgeBaseline(horizon=horizon, quantiles=STAGE1_QUANTILES, l2_alpha=1e-2, max_iter=50)
    fitted = model.fit(x_train, y_train)
    assert fitted is model

    preds = model.predict(x_test)
    assert preds.shape == (n_test, horizon, len(STAGE1_QUANTILES))
    assert np.isfinite(preds).all()
    assert np.all(preds[..., :-1] <= preds[..., 1:])


@pytest.mark.smoke
def test_gjr_garch_skewt_baseline_smoke_and_fallback() -> None:
    rng = np.random.default_rng(1)
    rets = rng.normal(0.0003, 0.015, size=250)

    model = GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)
    preds = model.fit_predict(rets)
    assert preds.shape == (10, len(STAGE1_QUANTILES))
    assert np.isfinite(preds).all()
    assert np.all(preds[..., :-1] <= preds[..., 1:])
    assert (preds[9, -1] - preds[9, 0]) > (preds[0, -1] - preds[0, 0])

    # Short and flat series fallbacks must stay finite and monotone
    for edge_rets in (rng.normal(0.0, 0.01, size=40), np.full(150, 0.001), np.zeros(0)):
        edge_preds = model.fit_predict(edge_rets)
        assert edge_preds.shape == (10, len(STAGE1_QUANTILES))
        assert np.isfinite(edge_preds).all()
        assert np.all(edge_preds[..., :-1] <= edge_preds[..., 1:])


@pytest.mark.smoke
def test_caviar_as_baseline_smoke_and_fallback() -> None:
    rng = np.random.default_rng(2)
    shocks = rng.normal(0.0, 1.0, size=200)
    rets = np.empty(200, dtype=np.float64)
    vol = 0.012
    for t in range(200):
        rets[t] = vol * shocks[t]
        vol = math.sqrt(0.00002 + 0.12 * (rets[t] ** 2) + 0.80 * (vol**2))

    model = CAViaRASBaseline(horizon=10, quantiles=STAGE1_QUANTILES)
    preds = model.fit_predict(rets)
    assert preds.shape == (10, len(STAGE1_QUANTILES))
    assert np.isfinite(preds).all()
    assert np.all(preds[..., :-1] <= preds[..., 1:])
    assert (preds[9, -1] - preds[9, 0]) > (preds[0, -1] - preds[0, 0])

    # Fallback on short and constant series
    for edge_rets in (rng.normal(0.0, 0.01, size=15), np.full(80, 0.002)):
        edge_preds = model.fit_predict(edge_rets)
        assert edge_preds.shape == (10, len(STAGE1_QUANTILES))
        assert np.isfinite(edge_preds).all()
        assert np.all(edge_preds[..., :-1] <= edge_preds[..., 1:])


@pytest.mark.smoke
@pytest.mark.parametrize("model_cls", [DLinearQR, PatchTSTQR, iTransformerQR])
def test_unimodal_neural_baselines_one_batch_smoke(model_cls: type[torch.nn.Module]) -> None:
    torch.manual_seed(0)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo = 3, 19

    model = model_cls(seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo)
    model.train()

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.05 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    out = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    assert out.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, metrics = criterion(out, y)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in metrics.values())

    model.zero_grad(set_to_none=True)
    loss.backward()
    _assert_all_grads_finite_nonzero(model)


@pytest.mark.smoke
@pytest.mark.parametrize("model_cls", [DLinearQR, PatchTSTQR, iTransformerQR])
def test_unimodal_neural_baselines_panel_and_denorm_and_chernozhukov(
    model_cls: type[torch.nn.Module],
) -> None:
    torch.manual_seed(3)
    b_dates, n_assets, seq_len, horizon = 2, 3, 96, 10
    d_endo, d_exo = 3, 19

    kwargs: dict[str, object] = {
        "seq_len": seq_len,
        "horizon": horizon,
        "d_endo": d_endo,
        "d_exo": d_exo,
    }
    if model_cls is not DLinearQR:
        kwargs["dropout"] = 0.0

    model = model_cls(**kwargs)  # type: ignore[arg-type]

    # Exact diffusion denormalization check
    model.train()
    x_endo = torch.randn(b_dates, seq_len, d_endo)
    x_exo = torch.randn(b_dates, seq_len, d_exo)
    mu = torch.tensor([0.002, -0.003], dtype=torch.float32)
    sigma = torch.tensor([0.02, 0.05], dtype=torch.float32)

    q_tilde = model(x_endo, x_exo=x_exo, revin_mu=None, revin_sigma=None)
    q_hat = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    for h in range(1, horizon + 1):
        expected_h = h * mu.view(b_dates, 1) + math.sqrt(h) * sigma.view(b_dates, 1) * q_tilde[:, h - 1, :]
        assert torch.allclose(q_hat[:, h - 1, :], expected_h, atol=1e-6)

    # Panel forward + valid_mask check
    x_endo_p = torch.randn(b_dates, n_assets, seq_len, d_endo)
    x_exo_p = torch.randn(b_dates, n_assets, seq_len, d_exo)
    mu_p = torch.randn(b_dates, n_assets) * 0.01
    sigma_p = torch.rand(b_dates, n_assets) * 0.04 + 0.01
    out_p = model.forward_panel(x_endo_p, x_exo=x_exo_p, revin_mu=mu_p, revin_sigma=sigma_p)
    assert out_p.shape == (b_dates, n_assets, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_p).all()

    # Chernozhukov train() vs eval() sorting invariant
    descending = torch.linspace(1.0, -1.0, len(STAGE1_QUANTILES))
    with torch.no_grad():
        if isinstance(model, DLinearQR):
            assert isinstance(model.linear_seasonal, torch.nn.Linear)
            assert isinstance(model.linear_trend, torch.nn.Linear)
            model.linear_seasonal.weight.mul_(0.01)
            model.linear_trend.weight.mul_(0.01)
            model.linear_seasonal.bias.copy_(descending.repeat(horizon))
            model.linear_trend.bias.zero_()
            model.channel_agg.weight.fill_(1.0 / model.total_channels)
            model.channel_agg.bias.zero_()
        elif isinstance(model, PatchTSTQR):
            model.head.weight.mul_(0.01)
            model.head.bias.copy_(descending.repeat(horizon))
            model.channel_agg.weight.fill_(1.0 / model.total_channels)
            model.channel_agg.bias.zero_()
        elif isinstance(model, iTransformerQR):
            model.head.weight.mul_(0.01)
            model.head.bias.copy_(descending.repeat(horizon))

    model.train()
    out_train = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
    l_cross_train = non_crossing_penalty_general(out_train)
    assert float(l_cross_train.detach()) > 0.0
    model.zero_grad(set_to_none=True)
    l_cross_train.backward()
    _assert_all_grads_finite_nonzero(model)

    model.eval()
    with torch.no_grad():
        out_eval = model(x_endo, x_exo=x_exo, revin_mu=mu, revin_sigma=sigma)
        unsorted_eval = _diffusion_denormalize(
            model._forward_raw(x_endo, x_exo=x_exo),  # type: ignore[operator]
            mu,
            sigma,
            model._h_steps,  # type: ignore[arg-type]
            model._sqrt_h_steps,  # type: ignore[arg-type]
        )
    assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
    assert float(non_crossing_penalty_general(out_eval)) == 0.0
    assert torch.allclose(out_eval, torch.sort(unsorted_eval, dim=-1).values, atol=1e-6)


@pytest.mark.smoke
@pytest.mark.parametrize("backbone_kind", ["dlinear", "patchtst", "timexer_m1"])
def test_time_mmd_late_fusion_wrapper_one_batch_smoke(backbone_kind: str) -> None:
    torch.manual_seed(7)
    bsz, seq_len, horizon = 2, 96, 10
    d_endo, d_exo, d_text = 3, 19, 17

    if backbone_kind == "dlinear":
        backbone: torch.nn.Module = DLinearQR(
            seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo
        )
    elif backbone_kind == "patchtst":
        backbone = PatchTSTQR(
            seq_len=seq_len, horizon=horizon, d_endo=d_endo, d_exo=d_exo, dropout=0.0
        )
    else:
        backbone = TimeXerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            mode="M1",
            dropout=0.0,
        )

    wrapper = TimeMMDLateFusionWrapper(
        backbone=backbone,
        seq_len=seq_len,
        horizon=horizon,
        d_text=d_text,
        hidden_dim=64,
        dropout=0.0,
    )
    wrapper.train()
    assert float(wrapper.weight_text.detach().item()) == 0.0

    x_endo = torch.randn(bsz, seq_len, d_endo)
    x_exo = torch.randn(bsz, seq_len, d_exo)
    x_text = torch.randn(bsz, seq_len, d_text)
    mu = torch.randn(bsz) * 0.01
    sigma = torch.rand(bsz) * 0.04 + 0.01
    y = torch.randn(bsz, horizon) * 0.02

    # Step 0: weight_text == 0.0 preserves unimodal residual start while waking weight_text.grad
    out = wrapper(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    assert out.shape == (bsz, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out).all()

    criterion = Stage1QuantileHuberLoss()
    loss, _ = criterion(out, y)
    assert torch.isfinite(loss)
    wrapper.zero_grad(set_to_none=True)
    loss.backward()
    _assert_all_grads_finite_nonzero(wrapper.backbone)
    assert wrapper.weight_num.grad is not None and torch.isfinite(wrapper.weight_num.grad).all()
    assert float(wrapper.weight_num.grad.detach().abs().item()) > 0.0
    assert wrapper.weight_text.grad is not None and torch.isfinite(wrapper.weight_text.grad).all()
    assert float(wrapper.weight_text.grad.detach().abs().item()) > 0.0

    # Non-zero weight_text (after step 0 or weight_text_init=0.1) propagates gradients across all params
    with torch.no_grad():
        wrapper.weight_text.fill_(0.1)
    out_active = wrapper(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    loss_active, _ = criterion(out_active, y)
    assert torch.isfinite(loss_active)
    wrapper.zero_grad(set_to_none=True)
    loss_active.backward()
    _assert_all_grads_finite_nonzero(wrapper)

    # Panel wrapper smoke check
    x_endo_p = torch.randn(2, 3, seq_len, d_endo)
    x_exo_p = torch.randn(2, 3, seq_len, d_exo)
    x_text_p = torch.randn(2, 3, seq_len, d_text)
    mu_p = torch.randn(2, 3) * 0.01
    sigma_p = torch.rand(2, 3) * 0.04 + 0.01
    out_p = wrapper.forward_panel(
        x_endo_p, x_exo=x_exo_p, x_text=x_text_p, revin_mu=mu_p, revin_sigma=sigma_p
    )
    assert out_p.shape == (2, 3, horizon, len(STAGE1_QUANTILES))
    assert torch.isfinite(out_p).all()

    # Chernozhukov train() vs eval() sorting invariant (verifies no premature double-sorting)
    descending = torch.linspace(1.0, -1.0, len(STAGE1_QUANTILES))
    with torch.no_grad():
        wrapper.text_head[-1].weight.mul_(0.01)
        wrapper.text_head[-1].bias.zero_()
        if isinstance(backbone, DLinearQR):
            assert isinstance(backbone.linear_seasonal, torch.nn.Linear)
            assert isinstance(backbone.linear_trend, torch.nn.Linear)
            backbone.linear_seasonal.weight.mul_(0.01)
            backbone.linear_trend.weight.mul_(0.01)
            backbone.linear_seasonal.bias.copy_(descending.repeat(horizon))
            backbone.linear_trend.bias.zero_()
            backbone.channel_agg.weight.fill_(1.0 / backbone.total_channels)
            backbone.channel_agg.bias.zero_()
        elif isinstance(backbone, PatchTSTQR):
            backbone.head.weight.mul_(0.01)
            backbone.head.bias.copy_(descending.repeat(horizon))
            backbone.channel_agg.weight.fill_(1.0 / backbone.total_channels)
            backbone.channel_agg.bias.zero_()
        elif isinstance(backbone, TimeXerQR):
            backbone.head.weight.mul_(0.01)
            backbone.head.bias.copy_(descending.repeat(horizon))

    wrapper.train()
    out_train = wrapper(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
    l_cross_train = non_crossing_penalty_general(out_train)
    assert float(l_cross_train.detach()) > 0.0

    wrapper.eval()
    with torch.no_grad():
        out_eval = wrapper(x_endo, x_exo=x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sigma)
        q_num_eval = wrapper._forward_backbone_standardized(x_endo, x_exo=x_exo)
        txt_feat_eval = wrapper.text_proj(x_text)
        txt_pooled_eval = wrapper.temporal_pool(txt_feat_eval.transpose(1, 2)).squeeze(-1)
        q_txt_eval = wrapper.text_head(txt_pooled_eval).reshape(bsz, horizon, len(STAGE1_QUANTILES))
        q_tilde_eval = wrapper.weight_num * q_num_eval + wrapper.weight_text * q_txt_eval
        unsorted_eval = _diffusion_denormalize(
            q_tilde_eval,
            mu,
            sigma,
            wrapper._h_steps,
            wrapper._sqrt_h_steps,
        )
    assert torch.all(out_eval[..., :-1] <= out_eval[..., 1:])
    assert float(non_crossing_penalty_general(out_eval)) == 0.0
    assert torch.allclose(out_eval, torch.sort(unsorted_eval, dim=-1).values, atol=1e-6)
