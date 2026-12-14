"""Contract suite 02: Clean Stage 1 backbones, backward grads, strict purity, and Selective-RevIN."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
from torch import nn

from src.models.backbones import (
    BUILTIN_BACKBONES,
    DLinearBackbone,
    PatchTSTBackbone,
    TimeMixerBackbone,
    TimeXerBackbone,
    iTransformerBackbone,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)
from src.stage1.contracts import TSBackboneProtocol

pytestmark = pytest.mark.smoke

FORBIDDEN_BACKBONE_ATTRS: tuple[str, ...] = (
    "direct_head",
    "head",
    "horizon_scale_head",
    "neural_horizon_scale_head",
    "forward_panel",
    "denormalize_standardized",
    "project_repr_to_standardized_quantiles",
    "forward_standardized",
)

EXPECTED_SHAPES: dict[str, tuple[tuple[int, int, int], tuple[int, int]]] = {
    "dlinear": ((2, 1, 32), (2, 32)),
    "patchtst": ((2, 10, 32), (2, 64)),
    "itransformer": ((2, 1, 32), (2, 32)),
    "timemixer": ((2, 3, 32), (2, 64)),
    "timexer": ((2, 11, 32), (2, 64)),
}


def _build_backbone(name: str, *, channel_indep_timemixer: bool = True) -> nn.Module:
    if name == "dlinear":
        return DLinearBackbone(
            seq_len=60, d_endo=1, d_exo=12, d_model=32, dropout=0.0,
            use_instance_norm=True, norm_scope="target_only", target_only_readout=False,
        )
    if name == "patchtst":
        return PatchTSTBackbone(
            seq_len=60, d_endo=1, d_exo=12, patch_len=12, patch_stride=6, d_model=32,
            n_heads=4, e_layers=1, d_ff=64, dropout=0.0, use_instance_norm=True,
            norm_scope="target_only", channel_readout="agg", pool_mode="mean_last",
        )
    if name == "itransformer":
        return iTransformerBackbone(
            seq_len=60, d_endo=1, d_exo=12, d_model=32, n_heads=4, e_layers=1, d_ff=64,
            dropout=0.0, use_instance_norm=True, norm_scope="target_only",
        )
    if name == "timemixer":
        return TimeMixerBackbone(
            seq_len=60, d_endo=1, d_exo=12, d_model=32, d_ff=64, e_layers=1, dropout=0.0,
            down_sampling_layers=2, down_sampling_window=2,
            channel_independence=channel_indep_timemixer, fmm_pool_mode="mean_last",
            use_instance_norm=True, norm_scope="target_only",
        )
    if name == "timexer":
        return TimeXerBackbone(
            seq_len=60, d_endo=1, d_exo=12, patch_len=12, patch_stride=6, d_model=32,
            n_heads=4, e_layers=1, d_ff=64, dropout=0.0, use_instance_norm=True,
            norm_scope="target_only", use_replication_pad=True, pool_mode="mean_last",
        )
    raise AssertionError(f"Unknown backbone {name!r}")


def _make_inputs(seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x_endo = torch.randn(2, 60, 1, generator=gen, dtype=torch.float32)  # [B=2, L=60, d_endo=1]
    x_exo = torch.randn(2, 60, 12, generator=gen, dtype=torch.float32)  # [B=2, L=60, d_exo=12]
    return x_endo, x_exo


@pytest.mark.parametrize("bad_scope", ["all", "non_target_only", "exo_only"])
def test_selective_revin_rejects_forbidden_norm_scopes(bad_scope: str) -> None:
    x = torch.randn(2, 60, 13)
    with pytest.raises(ValueError, match="norm_scope"):
        validate_backbone_norm_scope(bad_scope)
    with pytest.raises(ValueError, match="norm_scope"):
        selective_target_instance_norm(x, norm_scope=cast(Any, bad_scope))

    for name, cls in BUILTIN_BACKBONES.items():
        kwargs: dict[str, Any] = {"seq_len": 60, "d_endo": 1, "d_exo": 12, "d_model": 32, "norm_scope": bad_scope}
        if name in ("patchtst", "timexer"):
            kwargs.update({"patch_len": 12, "patch_stride": 6})
        with pytest.raises(ValueError, match="norm_scope"):
            cls(**kwargs)

    with pytest.raises(ValueError, match="exo_norm_scope"):
        TimeXerBackbone(seq_len=60, d_endo=1, d_exo=12, patch_len=12, patch_stride=6, d_model=32, exo_norm_scope="all")


@pytest.mark.parametrize("backbone_name", tuple(BUILTIN_BACKBONES.keys()))
def test_backbone_shapes_finite_backward_grads_and_strict_purity(backbone_name: str) -> None:
    torch.manual_seed(42)
    backbone = _build_backbone(backbone_name)
    assert isinstance(backbone, TSBackboneProtocol)

    for forbidden_attr in FORBIDDEN_BACKBONE_ATTRS:
        assert not hasattr(backbone, forbidden_attr), f"{backbone_name} violates purity: {forbidden_attr}"

    x_endo_raw, x_exo_raw = _make_inputs(seed=42)
    x_endo = x_endo_raw.clone().requires_grad_(True)
    x_exo = x_exo_raw.clone().requires_grad_(True)

    backbone.train()
    bb_proto = cast(TSBackboneProtocol, backbone)
    tokens = bb_proto.encode_tokens(x_endo, x_exo)
    h_repr = bb_proto.pool_tokens_to_repr(tokens)
    h_fwd = backbone(x_endo, x_exo)

    exp_tok_shape, exp_repr_shape = EXPECTED_SHAPES[backbone_name]
    assert tokens.shape == exp_tok_shape
    assert h_repr.shape == exp_repr_shape
    assert torch.isfinite(tokens).all() and torch.isfinite(h_repr).all()
    torch.testing.assert_close(h_fwd, h_repr, atol=0.0, rtol=0.0)

    weights = torch.linspace(-0.6, 0.8, steps=h_repr.numel(), dtype=torch.float32).reshape_as(h_repr)
    loss = (h_repr * weights).sum()
    assert torch.isfinite(loss)
    backbone.zero_grad(set_to_none=True)
    loss.backward()

    grad_norms: list[float] = []
    for pname, param in backbone.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"{backbone_name}: None grad on {pname}"
            assert torch.isfinite(param.grad).all(), f"{backbone_name}: non-finite grad on {pname}"
            grad_norms.append(float(param.grad.detach().norm().item()))
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0
    assert x_endo.grad is not None and torch.isfinite(x_endo.grad).all() and float(x_endo.grad.norm().item()) > 0.0
    if backbone_name != "timemixer":
        assert x_exo.grad is not None and torch.isfinite(x_exo.grad).all() and float(x_exo.grad.norm().item()) > 0.0


@pytest.mark.parametrize("backbone_name", tuple(BUILTIN_BACKBONES.keys()))
def test_selective_revin_preserves_exo_crisis_level_shift(backbone_name: str) -> None:
    torch.manual_seed(17)
    x_endo, x_exo = _make_inputs(seed=17)
    backbone = _build_backbone(backbone_name, channel_indep_timemixer=False)
    backbone.eval()
    bb_proto = cast(TSBackboneProtocol, backbone)

    with torch.no_grad():
        repr_base = bb_proto.pool_tokens_to_repr(bb_proto.encode_tokens(x_endo, x_exo))
        repr_exo_shift = bb_proto.pool_tokens_to_repr(bb_proto.encode_tokens(x_endo, x_exo + 100.0))
        repr_endo_shift = bb_proto.pool_tokens_to_repr(bb_proto.encode_tokens(x_endo + 100.0, x_exo))

    exo_diff = float((repr_exo_shift - repr_base).abs().max().item())
    endo_diff = float((repr_endo_shift - repr_base).abs().max().item())
    assert exo_diff > 1e-3, f"{backbone_name}: +100.0 x_exo crisis shift was erased ({exo_diff:.3e})"
    assert endo_diff < 1e-4, f"{backbone_name}: target_only RevIN did not standardize x_endo shift ({endo_diff:.3e})"
