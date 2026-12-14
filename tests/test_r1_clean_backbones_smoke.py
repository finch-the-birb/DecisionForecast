"""Sprint R1 smoke & legacy-parity tests for the 5 clean Stage 1 time-series backbones."""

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
    copy_legacy_encoder_weights,
    iTransformerBackbone,
    selective_target_instance_norm,
    validate_backbone_norm_scope,
)
from src.models.baselines_neural import DLinearQR, PatchTSTQR, iTransformerQR
from src.models.timemixer_qr import TimeMixerQR
from src.models.timexer_qr import TimeXerQR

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


def _make_synthetic_inputs(
    seed: int = 42,
    batch_size: int = 2,
    seq_len: int = 60,
    d_endo: int = 1,
    d_exo: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x_endo = torch.randn(batch_size, seq_len, d_endo, generator=gen, dtype=torch.float32)
    x_exo = torch.randn(batch_size, seq_len, d_exo, generator=gen, dtype=torch.float32)
    return x_endo, x_exo


def _build_clean_backbone_for_exo_test(name: str) -> nn.Module:
    if name == "dlinear":
        return DLinearBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            dropout=0.0,
            use_instance_norm=True,
            norm_scope="target_only",
            target_only_readout=False,
        )
    if name == "patchtst":
        return PatchTSTBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            use_instance_norm=True,
            norm_scope="target_only",
            channel_readout="agg",
            pool_mode="mean_last",
        )
    if name == "itransformer":
        return iTransformerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            use_instance_norm=True,
            norm_scope="target_only",
        )
    if name == "timemixer":
        return TimeMixerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            d_ff=64,
            e_layers=1,
            dropout=0.0,
            down_sampling_layers=2,
            down_sampling_window=2,
            channel_independence=False,
            fmm_pool_mode="mean_last",
            use_instance_norm=True,
            norm_scope="target_only",
        )
    if name == "timexer":
        return TimeXerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            use_instance_norm=True,
            norm_scope="target_only",
            use_replication_pad=True,
            pool_mode="mean_last",
        )
    raise AssertionError(f"Unknown backbone {name!r}")


def _build_parity_pair(name: str) -> tuple[nn.Module, nn.Module, tuple[int, int, int], tuple[int, int]]:
    if name == "dlinear":
        legacy: nn.Module = DLinearQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            d_model=32,
            dropout=0.0,
            enable_token_repr=True,
            norm_scope="target_only",
            head_type="direct_iqf",
        )
        clean: nn.Module = DLinearBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            dropout=0.0,
            norm_scope="target_only",
        )
        return legacy, clean, (2, 1, 32), (2, 32)

    if name == "patchtst":
        legacy = PatchTSTQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            pool_mode="mean_last",
            norm_scope="target_only",
            head_type="direct_iqf",
        )
        clean = PatchTSTBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            pool_mode="mean_last",
            norm_scope="target_only",
        )
        return legacy, clean, (2, 10, 32), (2, 64)

    if name == "itransformer":
        legacy = iTransformerQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            norm_scope="target_only",
            head_type="direct_iqf",
            use_variate_emb=True,
            use_var_gate=True,
        )
        clean = iTransformerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            norm_scope="target_only",
            use_variate_emb=True,
            use_var_gate=True,
        )
        return legacy, clean, (2, 1, 32), (2, 32)

    if name == "timemixer":
        legacy = TimeMixerQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            d_model=32,
            d_ff=64,
            e_layers=1,
            dropout=0.0,
            down_sampling_layers=2,
            down_sampling_window=2,
            fmm_pool_mode="mean_last",
            head_type="direct_iqf",
        )
        clean = TimeMixerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            d_ff=64,
            e_layers=1,
            dropout=0.0,
            down_sampling_layers=2,
            down_sampling_window=2,
            fmm_pool_mode="mean_last",
        )
        return legacy, clean, (2, 3, 32), (2, 64)

    if name == "timexer":
        legacy = TimeXerQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            mode="M1",
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            use_replication_pad=True,
            pool_mode="mean_last",
            use_exo_instance_norm=False,
            use_destat_conditioning=False,
            head_type="direct_iqf",
            use_var_gate=True,
        )
        clean = TimeXerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            dropout=0.0,
            use_replication_pad=True,
            pool_mode="mean_last",
            use_var_gate=True,
        )
        return legacy, clean, (2, 11, 32), (2, 64)

    raise AssertionError(f"Unknown backbone {name!r}")


@pytest.mark.smoke
@pytest.mark.parametrize("bad_scope", ["all", "non_target_only", "exo_only"])
def test_selective_revin_rejects_forbidden_norm_scopes(bad_scope: str) -> None:
    x = torch.randn(2, 60, 13)
    with pytest.raises(ValueError, match="norm_scope"):
        validate_backbone_norm_scope(bad_scope)
    with pytest.raises(ValueError, match="norm_scope"):
        selective_target_instance_norm(x, norm_scope=cast(Any, bad_scope))

    for name, cls in BUILTIN_BACKBONES.items():
        kwargs: dict[str, Any] = {
            "seq_len": 60,
            "d_endo": 1,
            "d_exo": 12,
            "d_model": 32,
            "norm_scope": bad_scope,
        }
        if name in ("patchtst", "timexer"):
            kwargs.update({"patch_len": 12, "patch_stride": 6})
        with pytest.raises(ValueError, match="norm_scope"):
            cls(**kwargs)

    with pytest.raises(ValueError, match="exo_norm_scope"):
        TimeXerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=32,
            exo_norm_scope="all",
        )


@pytest.mark.smoke
@pytest.mark.parametrize("backbone_name", tuple(BUILTIN_BACKBONES.keys()))
def test_exo_shift_is_not_wiped_by_selective_instance_norm(backbone_name: str) -> None:
    torch.manual_seed(17)
    x_endo, x_exo = _make_synthetic_inputs(seed=17)
    backbone = _build_clean_backbone_for_exo_test(backbone_name)
    backbone.eval()

    with torch.no_grad():
        tok_base = backbone.encode_tokens(x_endo, x_exo)  # type: ignore[operator]
        repr_base = backbone.pool_tokens_to_repr(tok_base)  # type: ignore[operator]

        tok_exo_shift = backbone.encode_tokens(x_endo, x_exo + 100.0)  # type: ignore[operator]
        repr_exo_shift = backbone.pool_tokens_to_repr(tok_exo_shift)  # type: ignore[operator]

        tok_endo_shift = backbone.encode_tokens(x_endo + 100.0, x_exo)  # type: ignore[operator]
        repr_endo_shift = backbone.pool_tokens_to_repr(tok_endo_shift)  # type: ignore[operator]

    exo_diff = float((repr_exo_shift - repr_base).abs().max().item())
    endo_diff = float((repr_endo_shift - repr_base).abs().max().item())
    assert exo_diff > 1e-3, (
        f"{backbone_name}: shifting x_exo by +100.0 did not alter representation "
        f"(max diff={exo_diff:.3e}); exogenous level regime was wiped!"
    )
    assert endo_diff < 1e-4, (
        f"{backbone_name}: target_only Selective-RevIN should standardize target shift "
        f"(got max diff={endo_diff:.3e})"
    )


@pytest.mark.smoke
@pytest.mark.parametrize("backbone_name", tuple(BUILTIN_BACKBONES.keys()))
def test_strict_backbone_purity(backbone_name: str) -> None:
    _, clean, _, _ = _build_parity_pair(backbone_name)
    assert isinstance(getattr(clean, "d_token", None), int)
    assert isinstance(getattr(clean, "d_repr", None), int)
    assert callable(getattr(clean, "encode_tokens", None))
    assert callable(getattr(clean, "pool_tokens_to_repr", None))

    for forbidden_attr in FORBIDDEN_BACKBONE_ATTRS:
        assert not hasattr(clean, forbidden_attr), (
            f"{type(clean).__name__} violates Strict Backbone Purity: found {forbidden_attr!r}"
        )


@pytest.mark.smoke
@pytest.mark.parametrize("backbone_name", tuple(BUILTIN_BACKBONES.keys()))
def test_legacy_weight_transfer_forward_and_backward_parity(backbone_name: str) -> None:
    torch.manual_seed(42)
    x_endo_raw, x_exo_raw = _make_synthetic_inputs(seed=42)
    legacy, clean, expected_tok_shape, expected_repr_shape = _build_parity_pair(backbone_name)

    copy_legacy_encoder_weights(legacy, clean)

    legacy.train()
    clean.train()

    x_endo_leg = x_endo_raw.clone().requires_grad_(True)
    x_exo_leg = x_exo_raw.clone().requires_grad_(True)
    x_endo_cln = x_endo_raw.clone().requires_grad_(True)
    x_exo_cln = x_exo_raw.clone().requires_grad_(True)

    tok_leg: torch.Tensor = legacy.encode_tokens(x_endo_leg, x_exo_leg)  # type: ignore[operator]
    repr_leg: torch.Tensor = legacy.pool_tokens_to_repr(tok_leg)  # type: ignore[operator]

    tok_cln: torch.Tensor = clean.encode_tokens(x_endo_cln, x_exo_cln)  # type: ignore[operator]
    repr_cln: torch.Tensor = clean.pool_tokens_to_repr(tok_cln)  # type: ignore[operator]

    assert tok_cln.shape == expected_tok_shape
    assert repr_cln.shape == expected_repr_shape
    assert torch.isfinite(tok_cln).all()
    assert torch.isfinite(repr_cln).all()

    max_tok_diff = float((tok_cln - tok_leg).abs().max().item())
    max_repr_diff = float((repr_cln - repr_leg).abs().max().item())
    assert max_tok_diff < 1e-6, f"{backbone_name}: encode_tokens diff {max_tok_diff:.3e} >= 1e-6"
    assert max_repr_diff < 1e-6, (
        f"{backbone_name}: pool_tokens_to_repr diff {max_repr_diff:.3e} >= 1e-6"
    )

    proj_w = torch.linspace(-0.5, 0.75, steps=repr_cln.numel(), dtype=torch.float32).reshape_as(
        repr_cln
    )
    loss_leg = (repr_leg * proj_w).sum()
    loss_cln = (repr_cln * proj_w).sum()
    assert torch.isfinite(loss_cln)

    legacy.zero_grad(set_to_none=True)
    clean.zero_grad(set_to_none=True)
    loss_leg.backward()
    loss_cln.backward()

    legacy_params = dict(legacy.named_parameters())
    grad_norms: list[float] = []
    for pname, c_param in clean.named_parameters():
        assert c_param.grad is not None, f"{backbone_name}: missing gradient on {pname}"
        assert torch.isfinite(c_param.grad).all(), f"{backbone_name}: non-finite grad on {pname}"
        grad_norms.append(float(c_param.grad.detach().norm().item()))

        l_param = legacy_params[pname]
        assert l_param.grad is not None, f"{backbone_name}: missing legacy grad on {pname}"
        grad_diff = float((c_param.grad - l_param.grad).abs().max().item())
        assert grad_diff < 1e-6, (
            f"{backbone_name}: grad mismatch on {pname}: {grad_diff:.3e} >= 1e-6"
        )

    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0
    assert x_endo_cln.grad is not None and x_endo_leg.grad is not None
    assert torch.isfinite(x_endo_cln.grad).all()
    assert float((x_endo_cln.grad - x_endo_leg.grad).abs().max().item()) < 1e-6
    if backbone_name != "timemixer":
        assert x_exo_cln.grad is not None and x_exo_leg.grad is not None
        assert torch.isfinite(x_exo_cln.grad).all()
        assert float((x_exo_cln.grad - x_exo_leg.grad).abs().max().item()) < 1e-6


@pytest.mark.smoke
@pytest.mark.parametrize(
    "variant",
    [
        "dlinear_target_only_inorm",
        "patchtst_weighted_flatten",
        "patchtst_target_only",
        "timemixer_multivar_dft_concat",
        "timexer_unpadded_flatten",
    ],
)
def test_additional_variant_weight_transfer_parity(variant: str) -> None:
    torch.manual_seed(99)
    x_endo, x_exo = _make_synthetic_inputs(seed=99)

    if variant == "dlinear_target_only_inorm":
        legacy: nn.Module = DLinearQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            d_model=32,
            dropout=0.0,
            enable_token_repr=True,
            use_instance_norm=True,
            norm_scope="target_only",
            target_only_readout=True,
            head_type="direct_iqf",
        )
        clean: nn.Module = DLinearBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=32,
            dropout=0.0,
            use_instance_norm=True,
            norm_scope="target_only",
            target_only_readout=True,
        )
    elif variant == "patchtst_weighted_flatten":
        legacy = PatchTSTQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            channel_readout="weighted_concat",
            pool_mode="flatten",
            norm_scope="target_only",
            head_type="direct_iqf",
        )
        clean = PatchTSTBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            channel_readout="weighted_concat",
            pool_mode="flatten",
            norm_scope="target_only",
        )
    elif variant == "patchtst_target_only":
        legacy = PatchTSTQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            channel_readout="target_only",
            pool_mode="mean_last",
            norm_scope="target_only",
            head_type="direct_iqf",
        )
        clean = PatchTSTBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            channel_readout="target_only",
            pool_mode="mean_last",
            norm_scope="target_only",
        )
    elif variant == "timemixer_multivar_dft_concat":
        legacy = TimeMixerQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            d_model=16,
            d_ff=32,
            e_layers=1,
            dropout=0.0,
            down_sampling_layers=2,
            down_sampling_window=2,
            decomp_method="dft_decomp",
            channel_independence=False,
            fmm_pool_mode="concat",
            head_type="direct_iqf",
        )
        clean = TimeMixerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            d_model=16,
            d_ff=32,
            e_layers=1,
            dropout=0.0,
            down_sampling_layers=2,
            down_sampling_window=2,
            decomp_method="dft_decomp",
            channel_independence=False,
            fmm_pool_mode="concat",
        )
    elif variant == "timexer_unpadded_flatten":
        legacy = TimeXerQR(
            seq_len=60,
            horizon=10,
            d_endo=1,
            d_exo=12,
            mode="M1",
            patch_len=12,
            patch_stride=6,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            use_replication_pad=False,
            pool_mode="flatten",
            head_type="direct_iqf",
        )
        clean = TimeXerBackbone(
            seq_len=60,
            d_endo=1,
            d_exo=12,
            patch_len=12,
            patch_stride=6,
            d_model=16,
            n_heads=4,
            e_layers=1,
            d_ff=32,
            dropout=0.0,
            use_replication_pad=False,
            pool_mode="flatten",
        )
    else:
        raise AssertionError(f"Unexpected variant {variant!r}")

    copy_legacy_encoder_weights(legacy, clean)
    legacy.eval()
    clean.eval()

    with torch.no_grad():
        tok_leg = legacy.encode_tokens(x_endo, x_exo)  # type: ignore[operator]
        repr_leg = legacy.pool_tokens_to_repr(tok_leg)  # type: ignore[operator]
        tok_cln = clean.encode_tokens(x_endo, x_exo)  # type: ignore[operator]
        repr_cln = clean.pool_tokens_to_repr(tok_cln)  # type: ignore[operator]
        repr_fwd = clean(x_endo, x_exo)

    assert float((tok_cln - tok_leg).abs().max().item()) < 1e-6
    assert float((repr_cln - repr_leg).abs().max().item()) < 1e-6
    assert float((repr_fwd - repr_cln).abs().max().item()) == 0.0
