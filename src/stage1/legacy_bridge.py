"""Bijective legacy-to-Stage1Forecaster construction and weight transfer bridge."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from src.models.backbones import (
    DLinearBackbone,
    PatchTSTBackbone,
    TimeMixerBackbone,
    TimeXerBackbone,
    copy_legacy_encoder_weights,
    iTransformerBackbone,
)
from src.models.baselines_neural import DLinearQR, PatchTSTQR, iTransformerQR
from src.models.direct_quantile_heads import DirectIQFHead, NeuralHorizonScaleHead
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
)
from src.models.text_mil import (
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)
from src.models.timemixer_qr import TimeMixerQR
from src.models.timexer_qr import TimeXerQR
from src.stage1.forecaster import Stage1Forecaster
from src.stage1.fusions import IdentityFusion, MSGCAFusion, TimeMMDFusion
from src.stage1.golden_snapshot import build_legacy_combo, resolve_golden_key
from src.stage1.heads import (
    AsymHARScaleHead,
    DirectIQFQuantileHead,
    LinearQuantileHead,
    RevINSqrtHScaleHead,
)


def _copy_state_dict_bijective(
    src_state: dict[str, torch.Tensor],
    dst_module: nn.Module,
    *,
    label: str,
) -> set[str]:
    """Copy ``src_state`` strictly into ``dst_module`` and return populated parameter keys."""
    dst_state = dst_module.state_dict()
    if set(src_state.keys()) != set(dst_state.keys()):
        missing = sorted(set(dst_state.keys()) - set(src_state.keys()))
        extra = sorted(set(src_state.keys()) - set(dst_state.keys()))
        raise ValueError(
            f"State-dict key mismatch on {label}: missing={missing}, unexpected={extra}"
        )
    populated: dict[str, torch.Tensor] = {}
    for key, target in dst_state.items():
        src_val = src_state[key]
        if src_val.shape != target.shape:
            raise ValueError(
                f"Shape mismatch on {label}.{key}: src {tuple(src_val.shape)} != "
                f"dst {tuple(target.shape)}"
            )
        populated[key] = src_val.detach().clone().to(device=target.device, dtype=target.dtype)
    incompat = dst_module.load_state_dict(populated, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    return set(populated.keys())


def _copy_nonpersistent_buffers(src_module: nn.Module, dst_module: nn.Module) -> None:
    src_buffers = dict(src_module.named_buffers())
    dst_sd_keys = set(dst_module.state_dict().keys())
    with torch.no_grad():
        for buf_name, dst_buf in dst_module.named_buffers():
            if buf_name not in dst_sd_keys and buf_name in src_buffers:
                src_buf = src_buffers[buf_name]
                if src_buf.shape == dst_buf.shape:
                    dst_buf.copy_(src_buf.to(device=dst_buf.device, dtype=dst_buf.dtype))


def _build_clean_backbone_from_legacy(legacy_bb: nn.Module) -> nn.Module:
    if isinstance(legacy_bb, DLinearQR):
        if legacy_bb.norm_scope not in ("none", "target_only"):
            raise ValueError(f"Unsupported Selective-RevIN norm_scope={legacy_bb.norm_scope!r}")
        return DLinearBackbone(
            seq_len=legacy_bb.seq_len,
            d_endo=legacy_bb.d_endo,
            d_exo=legacy_bb.d_exo,
            kernel_size=legacy_bb.kernel_size,
            d_model=legacy_bb.d_model,
            dropout=legacy_bb.dropout_p,
            use_instance_norm=legacy_bb.use_instance_norm,
            norm_scope=legacy_bb.norm_scope,
            target_only_readout=legacy_bb.target_only_readout,
        )

    if isinstance(legacy_bb, PatchTSTQR):
        if legacy_bb.norm_scope not in ("none", "target_only"):
            raise ValueError(f"Unsupported Selective-RevIN norm_scope={legacy_bb.norm_scope!r}")
        layer0 = cast(nn.TransformerEncoderLayer, legacy_bb.encoder.layers[0])
        return PatchTSTBackbone(
            seq_len=legacy_bb.seq_len,
            d_endo=legacy_bb.d_endo,
            d_exo=legacy_bb.d_exo,
            patch_len=legacy_bb.patch_len,
            patch_stride=legacy_bb.patch_stride,
            d_model=legacy_bb.d_model,
            n_heads=int(layer0.self_attn.num_heads),
            e_layers=len(legacy_bb.encoder.layers),
            d_ff=int(layer0.linear1.out_features),
            dropout=float(legacy_bb.embed_dropout.p),
            use_instance_norm=legacy_bb.use_instance_norm,
            norm_scope=legacy_bb.norm_scope,
            channel_readout=legacy_bb.channel_readout,
            head_dropout=legacy_bb.head_dropout_p,
            post_ln=legacy_bb.post_ln,
            pool_mode=legacy_bb.pool_mode,
            use_replication_pad=True,
        )

    if isinstance(legacy_bb, iTransformerQR):
        if legacy_bb.norm_scope not in ("none", "target_only"):
            raise ValueError(f"Unsupported Selective-RevIN norm_scope={legacy_bb.norm_scope!r}")
        layer0 = cast(nn.TransformerEncoderLayer, legacy_bb.encoder.layers[0])
        return iTransformerBackbone(
            seq_len=legacy_bb.seq_len,
            d_endo=legacy_bb.d_endo,
            d_exo=legacy_bb.d_exo,
            d_model=legacy_bb.d_model,
            n_heads=int(layer0.self_attn.num_heads),
            e_layers=len(legacy_bb.encoder.layers),
            d_ff=int(layer0.linear1.out_features),
            dropout=float(legacy_bb.embed_dropout.p),
            use_instance_norm=legacy_bb.use_instance_norm,
            use_variate_emb=legacy_bb.use_variate_emb,
            norm_scope=legacy_bb.norm_scope,
            post_ln=legacy_bb.post_ln,
            exo_subset=legacy_bb.exo_subset,
            variate_dropout=legacy_bb.variate_dropout,
            use_var_gate=legacy_bb.use_var_gate,
        )

    if isinstance(legacy_bb, TimeMixerQR):
        return TimeMixerBackbone(
            seq_len=legacy_bb.seq_len,
            d_endo=legacy_bb.d_endo,
            d_exo=legacy_bb.d_exo,
            d_model=legacy_bb.d_model,
            d_ff=legacy_bb.d_ff,
            e_layers=legacy_bb.e_layers,
            dropout=legacy_bb.dropout_p,
            down_sampling_layers=legacy_bb.down_sampling_layers,
            down_sampling_window=legacy_bb.down_sampling_window,
            down_sampling_method=legacy_bb.down_sampling_method,
            decomp_method=legacy_bb.decomp_method,
            moving_avg=legacy_bb.moving_avg,
            top_k=legacy_bb.top_k,
            channel_independence=legacy_bb.channel_independence,
            fmm_pool_mode=legacy_bb.fmm_pool_mode,
            exo_subset=legacy_bb.exo_subset,
            use_instance_norm=False,
            norm_scope="target_only",
        )

    if isinstance(legacy_bb, TimeXerQR):
        blk0 = cast(Any, legacy_bb.layers[0])
        ffn0 = cast(nn.Linear, blk0.ffn[0])
        return TimeXerBackbone(
            seq_len=legacy_bb.seq_len,
            d_endo=legacy_bb.d_endo,
            d_exo=legacy_bb.d_exo,
            patch_len=legacy_bb.patch_len,
            patch_stride=legacy_bb.patch_stride,
            d_model=legacy_bb.d_model,
            n_heads=int(blk0.self_attn.num_heads),
            e_layers=len(legacy_bb.layers),
            d_ff=int(ffn0.out_features),
            dropout=float(legacy_bb.embed_dropout.p),
            endo_ret_idx=legacy_bb.endo_ret_idx,
            endo_target_only_to_exo=legacy_bb.endo_target_only_to_exo,
            use_instance_norm=False,
            norm_scope="none",
            exo_norm_scope="none",
            exo_subset=legacy_bb.exo_subset,
            variate_dropout=legacy_bb.variate_dropout,
            use_var_gate=legacy_bb.use_var_gate,
            use_exo_var_id_emb=False,
            use_replication_pad=(legacy_bb.patch_pad is not None),
            pool_mode=legacy_bb.pool_mode,
        )

    raise TypeError(f"Unsupported legacy backbone class: {type(legacy_bb).__name__}")


def _build_and_copy_quantile_head(legacy_bb: nn.Module) -> nn.Module:
    direct_head = getattr(legacy_bb, "direct_head", None)
    if isinstance(direct_head, DirectIQFHead):
        init_res = (
            float(direct_head.residual_scale.detach().item())
            if direct_head.residual_scale is not None
            else None
        )
        clean_head = DirectIQFQuantileHead(
            d_in=direct_head.d_in,
            horizon=direct_head.horizon,
            quantiles=direct_head.quantiles,
            hidden_dim=direct_head.hidden_dim,
            dropout=direct_head.dropout_p,
            eps_delta=direct_head.eps_delta,
            student_t_df=direct_head.student_t_df,
            use_regime_conditioning=direct_head.use_regime_conditioning,
            d_regime=direct_head.d_regime,
            student_t_df_end=direct_head.student_t_df_end,
            init_residual_scale=init_res,
        )
        _copy_state_dict_bijective(
            direct_head.state_dict(), clean_head, label="DirectIQFQuantileHead"
        )
        _copy_nonpersistent_buffers(direct_head, clean_head)
        return clean_head

    linear_head = getattr(legacy_bb, "head", None)
    if isinstance(linear_head, nn.Linear):
        bb_any = cast(Any, legacy_bb)
        clean_lin = LinearQuantileHead(
            d_in=int(bb_any.d_repr),
            horizon=int(bb_any.horizon),
            quantiles=tuple(float(q) for q in bb_any.quantiles),
        )
        _copy_state_dict_bijective(
            linear_head.state_dict(), clean_lin.proj, label="LinearQuantileHead.proj"
        )
        return clean_lin

    raise TypeError(
        f"Legacy backbone {type(legacy_bb).__name__} has neither DirectIQFHead nor Linear head"
    )


def _build_and_copy_scale_head(legacy_bb: nn.Module) -> nn.Module:
    legacy_scale = getattr(legacy_bb, "horizon_scale_head", None)
    if not isinstance(legacy_scale, NeuralHorizonScaleHead):
        legacy_scale = getattr(legacy_bb, "neural_horizon_scale_head", None)

    if isinstance(legacy_scale, NeuralHorizonScaleHead):
        if legacy_scale.scale_source == "revin_sqrt_h":
            clean_sqrt = RevINSqrtHScaleHead(horizon=legacy_scale.horizon)
            _copy_nonpersistent_buffers(legacy_scale, clean_sqrt)
            return clean_sqrt

        if legacy_scale.scale_feature_mode != "asym_har_v2":
            raise ValueError(
                f"Expected scale_feature_mode='asym_har_v2', got {legacy_scale.scale_feature_mode!r}"
            )
        clean_scale = AsymHARScaleHead(
            horizon=legacy_scale.horizon,
            hidden_dim=legacy_scale.hidden_dim,
            max_log_scale=legacy_scale.max_log_scale,
            vix_exo_idx=legacy_scale.vix_exo_idx,
            endo_ret_idx=legacy_scale.endo_ret_idx,
            d_enc=legacy_scale.d_enc,
            use_news_scale=legacy_scale.use_news_scale,
            d_news_scale=legacy_scale.d_news_scale,
        )
        _copy_state_dict_bijective(
            legacy_scale.state_dict(), clean_scale, label="AsymHARScaleHead"
        )
        _copy_nonpersistent_buffers(legacy_scale, clean_scale)
        return clean_scale

    bb_any = cast(Any, legacy_bb)
    return RevINSqrtHScaleHead(horizon=int(bb_any.horizon))


def _build_and_copy_fusion(legacy_model: nn.Module) -> nn.Module:
    if isinstance(legacy_model, TimeMMDLateFusionWrapper):
        clean_tmm = TimeMMDFusion(
            seq_len=legacy_model.seq_len,
            horizon=legacy_model.horizon,
            d_text=legacy_model.d_text,
            hidden_dim=legacy_model.hidden_dim,
            dropout=legacy_model.dropout_p,
            quantiles=legacy_model.quantiles,
            use_news_scale=legacy_model.use_news_scale,
            pooling_mode=legacy_model.pooling_mode,
            text_out_dim=legacy_model.text_out_dim,
        )
        wrapper_only_sd = {
            k: v for k, v in legacy_model.state_dict().items() if not k.startswith("backbone.")
        }
        _copy_state_dict_bijective(wrapper_only_sd, clean_tmm, label="TimeMMDFusion")
        return clean_tmm

    if isinstance(legacy_model, MSGCACrossModalFusionWrapper):
        aux_out_dim = (
            int(legacy_model.text_aux_head.out_features)
            if legacy_model.text_aux_head is not None
            else None
        )
        clean_msgca = MSGCAFusion(
            d_token=legacy_model.d_token,
            seq_len=legacy_model.seq_len,
            horizon=legacy_model.horizon,
            d_text=legacy_model.d_text,
            n_heads=legacy_model.n_heads,
            dropout=legacy_model.dropout_p,
            quantiles=legacy_model.quantiles,
            enable_text_aux=legacy_model.enable_text_aux,
            use_news_scale=legacy_model.use_news_scale,
            text_out_dim=aux_out_dim,
        )
        wrapper_only_sd = {
            k: v for k, v in legacy_model.state_dict().items() if not k.startswith("backbone.")
        }
        _copy_state_dict_bijective(wrapper_only_sd, clean_msgca, label="MSGCAFusion")
        _copy_nonpersistent_buffers(legacy_model, clean_msgca)
        return clean_msgca

    return IdentityFusion()


def _build_and_copy_text_aggregator(legacy_agg: nn.Module | None) -> nn.Module | None:
    if legacy_agg is None:
        return None

    clean_agg: nn.Module
    if isinstance(legacy_agg, NaiveMeanTextEncoder):
        clean_agg = NaiveMeanTextEncoder(
            raw_dim=legacy_agg.raw_dim,
            d_bot=legacy_agg.d_bot,
            d_out=legacy_agg.d_out,
            dropout=legacy_agg.dropout_p,
            layer_mode=legacy_agg.layer_mode,
            msg_vol_scale=legacy_agg.msg_vol_scale,
        )
    elif isinstance(legacy_agg, GatedAttentionMILTextEncoder):
        clean_agg = GatedAttentionMILTextEncoder(
            raw_dim=legacy_agg.raw_dim,
            d_bot=legacy_agg.d_bot,
            d_mil=legacy_agg.d_mil,
            d_out=legacy_agg.d_out,
            dropout=legacy_agg.dropout_p,
            layer_mode=legacy_agg.layer_mode,
            msg_vol_scale=legacy_agg.msg_vol_scale,
            use_temporal_decay=legacy_agg.use_temporal_decay,
            alpha_age_init=legacy_agg.alpha_age_init,
            carryover_threshold_hours=legacy_agg.carryover_threshold_hours,
        )
    elif isinstance(legacy_agg, SetTransformerTextEncoder):
        clean_agg = SetTransformerTextEncoder(
            raw_dim=legacy_agg.raw_dim,
            d_bot=legacy_agg.d_bot,
            d_out=legacy_agg.d_out,
            n_heads=legacy_agg.n_heads,
            n_seeds=legacy_agg.n_seeds,
            dropout=legacy_agg.dropout_p,
            layer_mode=legacy_agg.layer_mode,
            msg_vol_scale=legacy_agg.msg_vol_scale,
            dedup_intra_bag_cos_threshold=legacy_agg.dedup_intra_bag_cos_threshold,
            dedup_duplicate_weight=legacy_agg.dedup_duplicate_weight,
            use_temporal_decay=legacy_agg.use_temporal_decay,
            alpha_age_init=legacy_agg.alpha_age_init,
            carryover_threshold_hours=legacy_agg.carryover_threshold_hours,
        )
    else:
        raise TypeError(f"Unsupported legacy text aggregator: {type(legacy_agg).__name__}")

    _copy_state_dict_bijective(
        legacy_agg.state_dict(), clean_agg, label=type(clean_agg).__name__
    )
    _copy_nonpersistent_buffers(legacy_agg, clean_agg)
    return clean_agg


def build_stage1_from_legacy_combo(
    backbone_name: str,
    fusion_name: str,
    aggregator_name: str = "none",
    *,
    seed: int = 42,
    **kwargs: Any,
) -> Stage1Forecaster:
    """Build a pure :class:`Stage1Forecaster` with bijectively transferred legacy weights.

    Asserts 100% of ``Stage1Forecaster`` trainable parameters were populated from
    ``build_legacy_combo`` and that active trainable parameter counts match identically.
    """
    _ = resolve_golden_key(backbone_name, fusion_name, aggregator_name)
    legacy_model, legacy_agg = build_legacy_combo(
        backbone_name,
        fusion_name,
        aggregator_name,
        seed=seed,
        **kwargs,
    )

    legacy_bb: nn.Module = (
        legacy_model.backbone
        if isinstance(legacy_model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
        else legacy_model
    )

    clean_backbone = _build_clean_backbone_from_legacy(legacy_bb)
    copy_legacy_encoder_weights(legacy_bb, clean_backbone)

    clean_head = _build_and_copy_quantile_head(legacy_bb)
    clean_scale = _build_and_copy_scale_head(legacy_bb)
    clean_fusion = _build_and_copy_fusion(legacy_model)
    clean_agg = _build_and_copy_text_aggregator(legacy_agg)

    forecaster = Stage1Forecaster(
        backbone=clean_backbone,
        quantile_head=clean_head,
        scale_head=clean_scale,
        fusion=clean_fusion,
        text_aggregator=clean_agg,
    )

    legacy_trainable = [p for p in legacy_model.parameters() if p.requires_grad]
    if legacy_agg is not None:
        legacy_trainable.extend(p for p in legacy_agg.parameters() if p.requires_grad)

    clean_trainable = [p for p in forecaster.parameters() if p.requires_grad]
    legacy_numel = sum(p.numel() for p in legacy_trainable)
    clean_numel = sum(p.numel() for p in clean_trainable)

    if len(clean_trainable) != len(legacy_trainable) or clean_numel != legacy_numel:
        raise AssertionError(
            f"Bijective parameter count mismatch for ({backbone_name}, {fusion_name}, "
            f"{aggregator_name}): clean=({len(clean_trainable)} tensors, {clean_numel} params) "
            f"!= legacy=({len(legacy_trainable)} tensors, {legacy_numel} params)"
        )

    _ = forecaster.parameter_groups()
    return forecaster


__all__ = ["build_stage1_from_legacy_combo"]
