"""Stage 1 panel training, Val-1 evaluation, and Val-2 -> Test asymmetric CQR+ACI wiring."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast, overload

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import (
    FrozenGJRAnchorPanel,
    GJRParams,
    RobustExoScaler,
    compute_har_range_vol_panel,
    compute_stationary_har_features_panel,
    fit_train_gjr_ewma_baselines,
    precompute_frozen_gjr_anchor_panel,
)
from src.data.stage1_cache import (
    load_clean_universe_manifest,
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.evaluation.asymmetric_cqr_aci import (
    _TAIL_SHIFT_MODES,
    CALIBRATION_MODES,
    AsymmetricCQRACIResult,
    ScoreScaleMode,
    TailShiftMode,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_raw_passthrough,
    calibrate_panel_static_split_cqr,
)
from src.evaluation.stage1_scoring import evaluate_stage1_scores
from src.features.orthogonal_basis import EXO_MACRO_COLUMNS, EXO_TECH_COLUMNS
from src.models.baselines_neural import (
    DLinearQR,
    PatchTSTQR,
    iTransformerQR,
)
from src.models.direct_quantile_heads import DirectHTQFHead, DirectIQFHead
from src.models.multimodal_fusion import (
    MSGCACrossModalFusionWrapper,
    TimeMMDLateFusionWrapper,
)
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ESLossKind,
    ScaleNormalizedCRPSWinklerLoss,
    ScaleNormalizedTrapezoidalCRPSLoss,
    Stage1QuantileHuberLoss,
    TailRobustDirectQuantileLoss,
)
from src.models.text_mil import (
    GatedAttentionMILTextEncoder,
    NaiveMeanTextEncoder,
    SetTransformerTextEncoder,
)
from src.models.timemixer_qr import TimeMixerQR
from src.models.timexer_qr import TimeXerQR
from src.utils.device import log_cuda_memory, log_torch_device, resolve_device
from src.utils.mlflow_helpers import log_cfg_params
from src.utils.run_summary import (
    classify_exception_status,
    sanitize_flat_metrics,
    write_run_summary,
)
from src.utils.seed import set_seed

log = logging.getLogger(__name__)

_LEGACY_TIMEXER_NAMES = frozenset(
    {
        "timexer_qr",
        "timexer_qr_m2",
        "timexer_qr_d1",
        "timexer_qr_htqf",
        "timexer_qr_iqf",
        "timexer_qr_lowrank",
        "timexer_qr_m1_1",
        "timexer_qr_lowrank_ms",
        "timexer_qr_m1_1_ms",
    }
)

STAGE1_MODEL_NAMES = frozenset(
    {
        "timexer_qr",
        "timexer_late",
        "timexer_qr_timemmd",
        "timexer_tslib",
        "timexer_tslib_clean",
        "timexer_tslib_direct",
        "timexer_tslib_timemmd",
        "timexer_tslib_direct_timemmd",
        "timexer_qr_msgca",
        "timexer_tslib_msgca",
        "timexer_tslib_direct_msgca",
        "dlinear_qr",
        "dlinear_tslib",
        "dlinear_tslib_direct",
        "dlinear_qr_timemmd",
        "dlinear_tslib_timemmd",
        "dlinear_tslib_direct_timemmd",
        "dlinear_qr_msgca",
        "dlinear_tslib_msgca",
        "dlinear_tslib_direct_msgca",
        "patchtst_qr",
        "patchtst_tslib",
        "patchtst_tslib_direct",
        "patchtst_qr_timemmd",
        "patchtst_tslib_timemmd",
        "patchtst_tslib_direct_timemmd",
        "patchtst_qr_msgca",
        "patchtst_tslib_msgca",
        "patchtst_tslib_direct_msgca",
        "itransformer_qr",
        "itransformer_tslib",
        "itransformer_tslib_direct",
        "itransformer_qr_timemmd",
        "itransformer_tslib_timemmd",
        "itransformer_tslib_direct_timemmd",
        "itransformer_qr_msgca",
        "itransformer_tslib_msgca",
        "itransformer_tslib_direct_msgca",
        "dlinear_s415_direct",
        "dlinear_s415_timemmd",
        "dlinear_s415_msgca",
        "patchtst_s415_direct",
        "patchtst_s415_timemmd",
        "patchtst_s415_msgca",
        "itransformer_s415_direct",
        "itransformer_s415_timemmd",
        "itransformer_s415_msgca",
        "timexer_s415_direct",
        "timexer_s415_timemmd",
        "timexer_s415_msgca",
        "dlinear_s416_direct",
        "dlinear_s416_timemmd",
        "dlinear_s416_msgca",
        "patchtst_s416_direct",
        "patchtst_s416_timemmd",
        "patchtst_s416_msgca",
        "itransformer_s416_direct",
        "itransformer_s416_timemmd",
        "itransformer_s416_msgca",
        "timexer_s416_direct",
        "timexer_s416_timemmd",
        "timexer_s416_msgca",
        "timemixer_qr",
        "timemixer_direct",
        "timemixer_timemmd",
        "timemixer_msgca",
        "timemixer_qr_timemmd",
        "timemixer_qr_msgca",
        "timemixer_s416_direct",
        "timemixer_s416_timemmd",
        "timemixer_s416_msgca",
    }
)
_TEXT_MODEL_NAMES = frozenset(
    name
    for name in STAGE1_MODEL_NAMES
    if name == "timexer_late" or name.endswith(("_timemmd", "_msgca"))
)
TextEncoder = GatedAttentionMILTextEncoder | NaiveMeanTextEncoder | SetTransformerTextEncoder
Stage1Loss = (
    Stage1QuantileHuberLoss
    | ScaleNormalizedTrapezoidalCRPSLoss
    | ScaleNormalizedCRPSWinklerLoss
    | TailRobustDirectQuantileLoss
)


def _resolve_device(device_cfg: str) -> torch.device:
    return resolve_device(device_cfg)


def _resolve_quantiles(cfg: DictConfig) -> tuple[float, ...]:
    model_cfg = cfg.get("model")
    raw_q = model_cfg.get("quantiles", STAGE1_QUANTILES) if model_cfg is not None else STAGE1_QUANTILES
    taus = tuple(float(q) for q in raw_q)
    if len(taus) == 0:
        raise ValueError("cfg.model.quantiles must be non-empty")
    return taus


def _parse_stage1_architecture(
    cfg: DictConfig,
) -> tuple[str, str, str, Literal["none", "timemmd", "msgca"], bool, bool]:
    """Parse ``(model_key, backbone_family, mode, fusion_mode, is_tslib_profile, implies_direct)``."""
    raw_name = str(cfg.model.name).strip().lower()
    raw_variant_obj = cfg.model.get("variant")
    raw_variant = str(raw_variant_obj).strip().lower() if raw_variant_obj is not None else raw_name

    raw_fusion_obj = cfg.model.get("fusion_mode", None)
    explicit_fusion: Literal["none", "timemmd", "msgca"] | None = None
    if raw_fusion_obj is not None:
        fusion_str = str(raw_fusion_obj).strip().lower()
        if fusion_str not in ("none", "timemmd", "msgca"):
            raise ValueError(
                f"Unsupported cfg.model.fusion_mode {raw_fusion_obj!r}; "
                "expected 'none', 'timemmd', or 'msgca'"
            )
        explicit_fusion = cast(Literal["none", "timemmd", "msgca"], fusion_str)

    is_legacy_tx = (
        raw_name in _LEGACY_TIMEXER_NAMES
        and raw_variant not in (STAGE1_MODEL_NAMES - {"timexer_qr"})
    ) or raw_variant in ("timexer_qr", "m0", "m1", "m2", "m3")

    if is_legacy_tx:
        fusion_mode: Literal["none", "timemmd", "msgca"] = (
            explicit_fusion if explicit_fusion is not None else "none"
        )
        if fusion_mode in ("timemmd", "msgca"):
            raw_bb_mode = str(
                cfg.model.get("backbone_mode", cfg.model.get("mode", "M1"))
            ).strip().upper()
            mode = "M1" if raw_bb_mode in ("", "M2", "M3") else raw_bb_mode
        elif raw_variant in ("m0", "m1", "m2", "m3"):
            mode = raw_variant.upper()
        else:
            mode = str(cfg.model.get("mode", "M3")).strip().upper()
        if mode not in ("M0", "M1", "M2", "M3"):
            raise ValueError(
                f"Unsupported TimeXer-QR mode {mode!r}; expected M0, M1, M2, or M3"
            )
        return "timexer_qr", "timexer", mode, fusion_mode, False, False

    if raw_variant in STAGE1_MODEL_NAMES:
        model_key = raw_variant
    elif raw_name in STAGE1_MODEL_NAMES:
        model_key = raw_name
    else:
        raise ValueError(
            f"Unsupported Stage 1 model name={cfg.model.name!r}, variant={raw_variant_obj!r}"
        )

    if model_key.startswith("dlinear_"):
        backbone_family = "dlinear"
    elif model_key.startswith("patchtst_"):
        backbone_family = "patchtst"
    elif model_key.startswith("itransformer_"):
        backbone_family = "itransformer"
    elif model_key.startswith("timexer_"):
        backbone_family = "timexer"
    elif model_key.startswith("timemixer_"):
        backbone_family = "timemixer"
    else:
        raise ValueError(f"Cannot infer backbone family from model key {model_key!r}")

    if model_key == "timexer_late" or model_key.endswith("_timemmd"):
        name_fusion: Literal["none", "timemmd", "msgca"] = "timemmd"
    elif model_key.endswith("_msgca"):
        name_fusion = "msgca"
    else:
        name_fusion = "none"

    if explicit_fusion in ("timemmd", "msgca"):
        fusion_mode = explicit_fusion
    elif name_fusion in ("timemmd", "msgca"):
        fusion_mode = name_fusion
    else:
        fusion_mode = "none"

    is_tslib_profile = ("_tslib" in model_key) or ("_s415" in model_key) or ("_s416" in model_key)
    implies_direct = ("_direct" in model_key) or ("_s415" in model_key) or ("_s416" in model_key)

    if backbone_family == "timexer":
        raw_bb_mode = str(
            cfg.model.get("backbone_mode", cfg.model.get("mode", "M1"))
        ).strip().upper()
        if fusion_mode in ("timemmd", "msgca") or is_tslib_profile:
            if raw_bb_mode in ("", "M2", "M3"):
                mode = "M1"
            elif raw_bb_mode in ("M0", "M1"):
                mode = raw_bb_mode
            else:
                raise ValueError(
                    f"Unsupported TimeXer backbone mode {raw_bb_mode!r}; expected M0 or M1"
                )
        else:
            mode = raw_bb_mode or "M1"
            if mode not in ("M0", "M1", "M2", "M3"):
                raise ValueError(
                    f"Unsupported TimeXer-QR mode {mode!r}; expected M0, M1, M2, or M3"
                )
    else:
        mode = str(cfg.model.get("mode", "")).strip().upper()

    return model_key, backbone_family, mode, fusion_mode, is_tslib_profile, implies_direct


def _resolve_model_spec(cfg: DictConfig) -> tuple[str, str]:
    model_key, _, mode, _, _, _ = _parse_stage1_architecture(cfg)
    return model_key, mode


def _model_uses_text(cfg: DictConfig) -> bool:
    model_key, backbone_family, mode, fusion_mode, _, _ = _parse_stage1_architecture(cfg)
    if fusion_mode in ("timemmd", "msgca") or model_key in _TEXT_MODEL_NAMES:
        return True
    if backbone_family == "timexer":
        return mode in ("M2", "M3")
    return False


def _filter_init_kwargs(cls: type[Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Filter optional constructor kwargs to those accepted by ``cls.__init__``."""
    sig_params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in extra.items() if k in sig_params}


def _resolve_multimodal_knob(cfg: DictConfig, key: str, default: float = 0.0) -> float:
    """Resolve multimodal training knob with None-aware ``cfg.train -> cfg.model -> default`` precedence."""
    train_cfg = cfg.get("train", None)
    raw_train = train_cfg.get(key, None) if train_cfg is not None else None
    if raw_train is not None:
        return float(raw_train)
    model_cfg = cfg.get("model", None)
    raw_model = model_cfg.get(key, None) if model_cfg is not None else None
    if raw_model is not None:
        return float(raw_model)
    return float(default)


def build_model(cfg: DictConfig) -> torch.nn.Module:
    """Instantiate a Stage 1 quantile model, clean TSLib Direct model, or fusion wrapper."""
    model_key, backbone_family, mode, fusion_mode, is_tslib_profile, implies_direct = (
        _parse_stage1_architecture(cfg)
    )
    is_modern_s4 = ("_s415" in model_key) or ("_s416" in model_key)
    seq_len = int(cfg.data.lookback_T)
    horizon = int(cfg.data.horizon)
    quantiles = _resolve_quantiles(cfg)

    d_endo = int(cfg.model.get("d_endo", 3))
    d_exo = int(cfg.model.get("d_exo", 19))
    text_cfg = cfg.data.get("text", {})
    default_d_text = int(text_cfg.get("text_dim", 16)) + 1
    d_text = int(cfg.model.get("d_text", default_d_text))

    patch_len = int(cfg.model.get("patch_len", cfg.data.get("patch_len", 16)))
    patch_stride = int(cfg.model.get("patch_stride", cfg.data.get("patch_stride", 8)))
    d_model = int(cfg.model.get("d_model", 64))
    n_heads = int(cfg.model.get("n_heads", 4))
    e_layers = int(cfg.model.get("e_layers", 2))
    d_ff = int(cfg.model.get("d_ff", 256))
    dropout = float(cfg.model.get("dropout", 0.1))
    kernel_size = int(cfg.model.get("kernel_size", 25))
    fusion_hidden_dim = int(cfg.model.get("fusion_hidden_dim", 64))
    fusion_dropout = float(
        cfg.model.get("fusion_dropout", 0.1 if fusion_mode == "msgca" else 0.2)
    )
    fusion_n_heads = int(cfg.model.get("fusion_n_heads", n_heads))
    weight_text_init = float(cfg.model.get("weight_text_init", 0.05 if is_modern_s4 else 0.0))
    msgca_gate_init = float(cfg.model.get("msgca_gate_init", 0.05 if is_modern_s4 else 0.0))
    lambda_text_aux = _resolve_multimodal_knob(cfg, "lambda_text_aux", 0.0)
    ogm_alpha = _resolve_multimodal_knob(cfg, "ogm_alpha", 0.0)
    enable_text_aux = bool(
        cfg.model.get("enable_text_aux", (lambda_text_aux > 0.0) or (ogm_alpha > 0.0))
    )

    student_t_df = float(cfg.model.get("student_t_df", 5.0))
    raw_df_end = cfg.model.get("student_t_df_end", 12.0 if is_modern_s4 else None)
    student_t_df_end: float | None = None if raw_df_end is None else float(raw_df_end)
    raw_res_scale = cfg.model.get("init_residual_scale", 0.1)
    init_residual_scale: float | None = None if raw_res_scale is None else float(raw_res_scale)
    raw_out_std = cfg.model.get("out_proj_init_std", None)
    out_proj_init_std: float | None = None if raw_out_std is None else float(raw_out_std)
    scale_feature_mode_raw = str(
        cfg.model.get("scale_feature_mode", "asym_har_v2" if is_modern_s4 else "legacy4")
    ).strip().lower()
    if scale_feature_mode_raw not in ("legacy4", "asym_har_v2"):
        raise ValueError(
            f"Unsupported scale_feature_mode {scale_feature_mode_raw!r}; "
            "expected 'legacy4' or 'asym_har_v2'"
        )
    scale_feature_mode = cast(Literal["legacy4", "asym_har_v2"], scale_feature_mode_raw)
    scale_use_enc_repr = bool(cfg.model.get("scale_use_enc_repr", is_modern_s4))
    use_news_scale = bool(
        cfg.model.get("use_news_scale", is_modern_s4 and fusion_mode in ("timemmd", "msgca"))
    )
    exo_subset = str(cfg.model.get("exo_subset", "all"))
    variate_dropout = float(cfg.model.get("variate_dropout", 0.0))
    use_var_gate = bool(cfg.model.get("use_var_gate", False))

    s415_extra_kwargs: dict[str, Any] = {
        "student_t_df": student_t_df,
        "student_t_df_end": student_t_df_end,
        "init_residual_scale": init_residual_scale,
        "out_proj_init_std": out_proj_init_std,
        "scale_feature_mode": scale_feature_mode,
        "scale_use_enc_repr": scale_use_enc_repr,
        "use_news_scale": use_news_scale,
        "exo_subset": exo_subset,
        "variate_dropout": variate_dropout,
        "use_var_gate": use_var_gate,
    }

    monotonicity_mode = str(cfg.model.get("monotonicity_mode", "chernozhukov")).strip().lower()
    if monotonicity_mode not in ("none", "softplus", "pava", "chernozhukov"):
        raise ValueError(
            f"Unsupported monotonicity_mode {monotonicity_mode!r}; "
            "expected 'none', 'softplus', 'pava', or 'chernozhukov'"
        )
    decoding_mode = str(cfg.model.get("decoding_mode", "direct")).strip().lower()
    if decoding_mode not in ("direct", "recursive"):
        raise ValueError(
            f"Unsupported decoding_mode {decoding_mode!r}; expected 'direct' or 'recursive'"
        )
    text_gate_init = float(cfg.model.get("text_gate_init", 0.0))
    individual = bool(cfg.model.get("individual", True))
    per_horizon_channel_agg = bool(cfg.model.get("per_horizon_channel_agg", False))
    use_variate_emb = bool(cfg.model.get("use_variate_emb", False))
    use_horizon_scale_head = bool(cfg.model.get("use_horizon_scale_head", implies_direct))
    use_destat_conditioning = bool(cfg.model.get("use_destat_conditioning", False))
    rollout_step_clip = float(cfg.model.get("rollout_step_clip", 6.0))

    default_head_type = "direct_iqf" if implies_direct else "linear"
    head_type_raw = str(cfg.model.get("head_type", default_head_type)).strip().lower()
    if head_type_raw not in (
        "linear",
        "direct_iqf",
        "direct_htqf",
        "htqf_residual",
        "iqf_resmoe",
        "lowrank_resmoe",
        "multiscale_lowrank_resmoe",
        "multiscale_linear",
    ):
        raise ValueError(
            f"Unsupported head_type {head_type_raw!r}; "
            "expected 'linear', 'direct_iqf', 'direct_htqf', 'htqf_residual', "
            "'iqf_resmoe', 'lowrank_resmoe', 'multiscale_lowrank_resmoe', or 'multiscale_linear'"
        )

    direct_head_hidden = int(cfg.model.get("direct_head_hidden", 64))
    scale_head_hidden = int(cfg.model.get("scale_head_hidden", 32))
    max_log_scale = float(cfg.model.get("max_log_scale", 1.25 if is_modern_s4 else 1.0))
    raw_scale_source = cfg.model.get("scale_source", None)
    if raw_scale_source is not None:
        scale_source_str = str(raw_scale_source).strip().lower()
        if scale_source_str not in ("revin_neural", "revin_sqrt_h", "gjr"):
            raise ValueError(
                f"Unsupported scale_source {raw_scale_source!r}; "
                "expected 'revin_neural', 'revin_sqrt_h', or 'gjr'"
            )
        parsed_scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] | None = cast(
            Literal["revin_neural", "revin_sqrt_h", "gjr"], scale_source_str
        )
    else:
        parsed_scale_source = None

    norm_scope_raw = str(cfg.model.get("norm_scope", "all")).strip().lower()
    if norm_scope_raw not in ("all", "non_target_only", "target_only", "none"):
        raise ValueError(
            f"Unsupported norm_scope {norm_scope_raw!r}; "
            "expected 'all', 'non_target_only', 'target_only', or 'none'"
        )
    norm_scope = cast(Literal["all", "non_target_only", "target_only", "none"], norm_scope_raw)
    pool_mode_raw = str(cfg.model.get("pool_mode", "flatten")).strip().lower()
    if pool_mode_raw not in ("flatten", "mean_last"):
        raise ValueError(
            f"Unsupported pool_mode {pool_mode_raw!r}; expected 'flatten' or 'mean_last'"
        )
    pool_mode = cast(Literal["flatten", "mean_last"], pool_mode_raw)
    use_replication_pad = bool(cfg.model.get("use_replication_pad", False))
    post_ln = bool(cfg.model.get("post_ln", False))
    head_dropout = float(cfg.model.get("head_dropout", 0.0))
    htqf_a = float(cfg.model.get("htqf_a", 4.0))

    backbone: torch.nn.Module
    if backbone_family == "timexer":
        tx_head_type = cast(
            Literal[
                "linear",
                "direct_iqf",
                "direct_htqf",
                "htqf_residual",
                "iqf_resmoe",
                "lowrank_resmoe",
                "multiscale_lowrank_resmoe",
                "multiscale_linear",
            ],
            head_type_raw,
        )
        raw_scales = cfg.model.get("scale_lengths", (20, 60, 120))
        scale_lengths = tuple(int(s) for s in raw_scales)
        htqf_hidden = int(cfg.model.get("htqf_hidden", 32))
        htqf_max_delta_mu = float(cfg.model.get("htqf_max_delta_mu", 0.5))
        htqf_max_log_scale = float(cfg.model.get("htqf_max_log_scale", 0.5))
        htqf_max_delta_tail = float(cfg.model.get("htqf_max_delta_tail", 0.5))
        raw_use_har = cfg.model.get("use_har_features", None)
        use_har_features: bool | None = None if raw_use_har is None else bool(raw_use_har)
        d_har = int(cfg.model.get("d_har", 16))
        use_cross_sectional_attn = bool(cfg.model.get("use_cross_sectional_attn", False))
        cs_max_attn_k = float(cfg.model.get("cs_max_attn_k", 0.1))
        cs_use_asset_embeddings = bool(cfg.model.get("cs_use_asset_embeddings", False))
        cs_max_assets = int(cfg.model.get("cs_max_assets", 128))
        exo_embed_mode_raw = str(cfg.model.get("exo_embed_mode", "linear")).strip().lower()
        if exo_embed_mode_raw not in ("linear", "tide_gate"):
            raise ValueError(
                f"Unsupported exo_embed_mode {exo_embed_mode_raw!r}; expected 'linear' or 'tide_gate'"
            )
        exo_embed_mode = cast(Literal["linear", "tide_gate"], exo_embed_mode_raw)
        use_market_gate = bool(cfg.model.get("use_market_gate", True))
        exo_use_variate_emb = bool(cfg.model.get("exo_use_variate_emb", True))
        tide_rank = int(cfg.model.get("tide_rank", 8))
        macro_exo_dim = int(cfg.model.get("macro_exo_dim", 7))
        market_gate_temp = float(cfg.model.get("market_gate_temp", 1.0))
        n_experts = int(cfg.model.get("n_experts", cfg.model.get("iqf_n_experts", 4)))
        iqf_hidden = int(cfg.model.get("iqf_hidden", 32))
        router_hidden = int(cfg.model.get("router_hidden", cfg.model.get("iqf_router_hidden", 32)))
        max_delta_med = float(
            cfg.model.get("max_delta_med", cfg.model.get("iqf_max_delta_med", 0.5))
        )
        max_log_inc = float(cfg.model.get("max_log_inc", cfg.model.get("iqf_max_log_inc", 0.6)))
        default_alpha_res = (
            0.25 if tx_head_type in ("lowrank_resmoe", "multiscale_lowrank_resmoe") else 0.01
        )
        alpha_res = float(
            cfg.model.get("alpha_res", cfg.model.get("iqf_alpha_res", default_alpha_res))
        )
        default_lambda_lb = (
            0.01 if tx_head_type in ("multiscale_lowrank_resmoe", "multiscale_linear") else 0.05
        )
        lambda_lb = float(
            cfg.model.get("lambda_lb", cfg.model.get("iqf_lambda_lb", default_lambda_lb))
        )
        lowrank_modes = int(cfg.model.get("lowrank_modes", 3))
        lowrank_init_std = float(cfg.model.get("lowrank_init_std", 1e-3))
        beta_smooth = float(cfg.model.get("beta_smooth", 0.05))
        use_exo_instance_norm = bool(
            cfg.model.get("use_exo_instance_norm", is_tslib_profile)
        )
        endo_target_only_to_exo = bool(
            cfg.model.get("endo_target_only_to_exo", is_tslib_profile)
        )

        backbone = TimeXerQR(
            seq_len=seq_len,
            horizon=horizon,
            d_endo=d_endo,
            d_exo=d_exo,
            d_text=d_text,
            mode=cast(Literal["M0", "M1", "M2", "M3"], mode),
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            dropout=dropout,
            quantiles=quantiles,
            monotonicity_mode=cast(
                Literal["none", "softplus", "pava", "chernozhukov"], monotonicity_mode
            ),
            decoding_mode=cast(Literal["direct", "recursive"], decoding_mode),
            text_gate_init=text_gate_init,
            use_exo_instance_norm=use_exo_instance_norm,
            use_horizon_scale_head=use_horizon_scale_head,
            scale_head_hidden=scale_head_hidden,
            max_log_scale=max_log_scale,
            use_destat_conditioning=use_destat_conditioning,
            rollout_step_clip=rollout_step_clip,
            head_type=tx_head_type,
            scale_lengths=scale_lengths,
            htqf_a=htqf_a,
            htqf_hidden=htqf_hidden,
            htqf_max_delta_mu=htqf_max_delta_mu,
            htqf_max_log_scale=htqf_max_log_scale,
            htqf_max_delta_tail=htqf_max_delta_tail,
            use_har_features=use_har_features,
            d_har=d_har,
            use_cross_sectional_attn=use_cross_sectional_attn,
            cs_max_attn_k=cs_max_attn_k,
            cs_use_asset_embeddings=cs_use_asset_embeddings,
            cs_max_assets=cs_max_assets,
            exo_embed_mode=exo_embed_mode,
            use_market_gate=use_market_gate,
            tide_rank=tide_rank,
            macro_exo_dim=macro_exo_dim,
            market_gate_temp=market_gate_temp,
            n_experts=n_experts,
            iqf_hidden=iqf_hidden,
            router_hidden=router_hidden,
            max_delta_med=max_delta_med,
            max_log_inc=max_log_inc,
            alpha_res=alpha_res,
            lambda_lb=lambda_lb,
            exo_use_variate_emb=exo_use_variate_emb,
            lowrank_modes=lowrank_modes,
            lowrank_init_std=lowrank_init_std,
            beta_smooth=beta_smooth,
            endo_target_only_to_exo=endo_target_only_to_exo,
            direct_head_hidden=direct_head_hidden,
            scale_source=parsed_scale_source,
            pool_mode=pool_mode,
            use_replication_pad=use_replication_pad,
            **_filter_init_kwargs(TimeXerQR, s415_extra_kwargs),
        )
    else:
        if head_type_raw not in ("linear", "direct_iqf", "direct_htqf"):
            raise ValueError(
                f"Backbone {backbone_family!r} requires head_type in "
                f"('linear', 'direct_iqf', 'direct_htqf'), got {head_type_raw!r}"
            )
        base_head_type = cast(Literal["linear", "direct_iqf", "direct_htqf"], head_type_raw)
        base_scale_source: Literal["revin_neural", "revin_sqrt_h", "gjr"] = (
            "revin_neural" if parsed_scale_source is None else parsed_scale_source
        )
        if backbone_family == "dlinear":
            dlinear_use_in = bool(cfg.model.get("use_instance_norm", False))
            target_only_readout = bool(
                cfg.model.get("target_only_readout", is_tslib_profile)
            )
            enable_token_repr = bool(
                cfg.model.get("enable_token_repr", fusion_mode == "msgca")
            )
            backbone = DLinearQR(
                seq_len=seq_len,
                horizon=horizon,
                d_endo=d_endo,
                d_exo=d_exo,
                kernel_size=kernel_size,
                quantiles=quantiles,
                individual=individual,
                per_horizon_channel_agg=per_horizon_channel_agg,
                use_instance_norm=dlinear_use_in,
                norm_scope=norm_scope,
                target_only_readout=target_only_readout,
                d_model=d_model,
                dropout=dropout,
                head_type=base_head_type,
                direct_head_hidden=direct_head_hidden,
                use_horizon_scale_head=use_horizon_scale_head,
                scale_source=base_scale_source,
                scale_head_hidden=scale_head_hidden,
                max_log_scale=max_log_scale,
                enable_token_repr=enable_token_repr,
                htqf_a=htqf_a,
                **_filter_init_kwargs(DLinearQR, s415_extra_kwargs),
            )
        elif backbone_family == "patchtst":
            patchtst_use_in = bool(cfg.model.get("use_instance_norm", is_tslib_profile))
            default_ch_readout = (
                "target_only"
                if (is_tslib_profile or fusion_mode == "msgca")
                else "legacy_agg"
            )
            ch_readout_raw = (
                str(cfg.model.get("channel_readout", default_ch_readout)).strip().lower()
            )
            if ch_readout_raw not in ("legacy_agg", "target_only", "weighted_concat"):
                raise ValueError(
                    f"Unsupported channel_readout {ch_readout_raw!r}; "
                    "expected 'legacy_agg', 'target_only', or 'weighted_concat'"
                )
            channel_readout = cast(
                Literal["legacy_agg", "target_only", "weighted_concat"], ch_readout_raw
            )
            backbone = PatchTSTQR(
                seq_len=seq_len,
                horizon=horizon,
                d_endo=d_endo,
                d_exo=d_exo,
                patch_len=patch_len,
                patch_stride=patch_stride,
                d_model=d_model,
                n_heads=n_heads,
                e_layers=e_layers,
                d_ff=d_ff,
                dropout=dropout,
                quantiles=quantiles,
                use_instance_norm=patchtst_use_in,
                per_horizon_channel_agg=per_horizon_channel_agg,
                norm_scope=norm_scope,
                channel_readout=channel_readout,
                pool_mode=pool_mode,
                head_dropout=head_dropout,
                post_ln=post_ln,
                head_type=base_head_type,
                direct_head_hidden=direct_head_hidden,
                use_horizon_scale_head=use_horizon_scale_head,
                scale_source=base_scale_source,
                scale_head_hidden=scale_head_hidden,
                max_log_scale=max_log_scale,
                htqf_a=htqf_a,
                **_filter_init_kwargs(PatchTSTQR, s415_extra_kwargs),
            )
        elif backbone_family == "itransformer":
            itrans_use_in = bool(cfg.model.get("use_instance_norm", is_tslib_profile))
            backbone = iTransformerQR(
                seq_len=seq_len,
                horizon=horizon,
                d_endo=d_endo,
                d_exo=d_exo,
                d_model=d_model,
                n_heads=n_heads,
                e_layers=e_layers,
                d_ff=d_ff,
                dropout=dropout,
                quantiles=quantiles,
                use_instance_norm=itrans_use_in,
                use_variate_emb=use_variate_emb,
                norm_scope=norm_scope,
                post_ln=post_ln,
                head_type=base_head_type,
                direct_head_hidden=direct_head_hidden,
                use_horizon_scale_head=use_horizon_scale_head,
                scale_source=base_scale_source,
                scale_head_hidden=scale_head_hidden,
                max_log_scale=max_log_scale,
                htqf_a=htqf_a,
                **_filter_init_kwargs(iTransformerQR, s415_extra_kwargs),
            )
        elif backbone_family == "timemixer":
            # Grounded in [models/TSmodels/TimeMixer.pdf | pp. 4-5 | Eqs. (1)-(6)]
            tm_d_ff = int(cfg.model.get("d_ff", 128))
            down_sampling_layers = int(cfg.model.get("down_sampling_layers", 2))
            down_sampling_window = int(cfg.model.get("down_sampling_window", 2))
            down_sampling_method_raw = (
                str(cfg.model.get("down_sampling_method", "avg")).strip().lower()
            )
            if down_sampling_method_raw not in ("avg", "max", "conv"):
                raise ValueError(
                    f"Unsupported down_sampling_method {down_sampling_method_raw!r}; "
                    "expected 'avg', 'max', or 'conv'"
                )
            down_sampling_method = cast(
                Literal["avg", "max", "conv"], down_sampling_method_raw
            )
            decomp_method_raw = str(cfg.model.get("decomp_method", "moving_avg")).strip().lower()
            if decomp_method_raw not in ("moving_avg", "dft_decomp"):
                raise ValueError(
                    f"Unsupported decomp_method {decomp_method_raw!r}; "
                    "expected 'moving_avg' or 'dft_decomp'"
                )
            decomp_method = cast(Literal["moving_avg", "dft_decomp"], decomp_method_raw)
            moving_avg = int(cfg.model.get("moving_avg", 15))
            top_k = int(cfg.model.get("top_k", 5))
            channel_independence = bool(cfg.model.get("channel_independence", True))
            fmm_pool_mode_raw = str(cfg.model.get("fmm_pool_mode", "sum")).strip().lower()
            if fmm_pool_mode_raw not in ("sum", "concat", "mean_last"):
                raise ValueError(
                    f"Unsupported fmm_pool_mode {fmm_pool_mode_raw!r}; "
                    "expected 'sum', 'concat', or 'mean_last'"
                )
            fmm_pool_mode = cast(Literal["sum", "concat", "mean_last"], fmm_pool_mode_raw)
            tm_exo_subset_raw = str(cfg.model.get("exo_subset", "vol_macro")).strip().lower()
            if tm_exo_subset_raw not in ("all", "vol_macro"):
                raise ValueError(
                    f"Unsupported exo_subset {tm_exo_subset_raw!r}; expected 'all' or 'vol_macro'"
                )
            tm_exo_subset = cast(Literal["all", "vol_macro"], tm_exo_subset_raw)
            backbone = TimeMixerQR(
                seq_len=seq_len,
                horizon=horizon,
                d_endo=d_endo,
                d_exo=d_exo,
                d_model=d_model,
                d_ff=tm_d_ff,
                e_layers=e_layers,
                dropout=dropout,
                down_sampling_layers=down_sampling_layers,
                down_sampling_window=down_sampling_window,
                down_sampling_method=down_sampling_method,
                decomp_method=decomp_method,
                moving_avg=moving_avg,
                top_k=top_k,
                channel_independence=channel_independence,
                fmm_pool_mode=fmm_pool_mode,
                exo_subset=tm_exo_subset,
                quantiles=quantiles,
                head_type=base_head_type,
                direct_head_hidden=direct_head_hidden,
                use_horizon_scale_head=use_horizon_scale_head,
                scale_source=base_scale_source,
                scale_head_hidden=scale_head_hidden,
                max_log_scale=max_log_scale,
                htqf_a=htqf_a,
                student_t_df=student_t_df,
                student_t_df_end=student_t_df_end,
                init_residual_scale=init_residual_scale,
                out_proj_init_std=out_proj_init_std,
                scale_feature_mode=scale_feature_mode,
                scale_use_enc_repr=scale_use_enc_repr,
                use_news_scale=use_news_scale,
            )
        else:
            raise ValueError(f"Unhandled Stage 1 backbone family {backbone_family!r}")

    if fusion_mode == "none":
        return backbone
    if fusion_mode == "timemmd":
        pooling_mode_raw = (
            str(cfg.model.get("pooling_mode", "masked_recency" if is_modern_s4 else "linear"))
            .strip()
            .lower()
        )
        if pooling_mode_raw not in ("masked_recency", "linear"):
            raise ValueError(
                f"Unsupported pooling_mode {pooling_mode_raw!r}; "
                "expected 'masked_recency' or 'linear'"
            )
        pooling_mode: Literal["masked_recency", "linear"] = (
            "masked_recency" if pooling_mode_raw == "masked_recency" else "linear"
        )
        return TimeMMDLateFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            hidden_dim=fusion_hidden_dim,
            dropout=fusion_dropout,
            quantiles=quantiles,
            weight_text_init=weight_text_init,
            use_news_scale=use_news_scale,
            pooling_mode=pooling_mode,
        )
    if fusion_mode == "msgca":
        return MSGCACrossModalFusionWrapper(
            backbone=backbone,
            seq_len=seq_len,
            horizon=horizon,
            d_text=d_text,
            n_heads=fusion_n_heads,
            dropout=fusion_dropout,
            quantiles=quantiles,
            msgca_gate_init=msgca_gate_init,
            enable_text_aux=enable_text_aux,
            use_news_scale=use_news_scale,
        )
    raise ValueError(f"Unhandled fusion_mode {fusion_mode!r}")


def build_text_encoder(cfg: DictConfig) -> TextEncoder | None:
    """Return SetTransformer (T3), GatedAttentionMIL (T2), or NaiveMean (T1) when text is active."""
    text_cfg = cfg.data.get("text", {})
    if not bool(text_cfg.get("enabled", True)):
        return None
    if not _model_uses_text(cfg):
        return None

    model_cfg = cfg.get("model")
    raw_model_agg = (
        model_cfg.get("text_aggregation", model_cfg.get("text_encoder_type", None))
        if model_cfg is not None
        else None
    )
    raw_agg = (
        raw_model_agg
        if raw_model_agg is not None
        else text_cfg.get("text_encoder_type", text_cfg.get("aggregation", "gated_mil"))
    )
    aggregation = str(raw_agg).strip().lower()
    raw_dim = int(text_cfg.get("raw_dim", 768))
    d_bot = int(text_cfg.get("d_bot", 64))
    d_mil = int(text_cfg.get("d_mil", 32))
    d_out = int(text_cfg.get("text_dim", 16))
    dropout = float(text_cfg.get("dropout", 0.4))
    msg_vol_scale = float(text_cfg.get("msg_vol_scale", 1.0))
    layer_mode = cast(
        Literal["layer11", "scalar_mix"],
        str(text_cfg.get("layer_mode", "layer11")),
    )
    use_temporal_decay = bool(text_cfg.get("use_temporal_decay", True))
    alpha_age_init = float(text_cfg.get("alpha_age_init", -1.5))
    carryover_threshold_hours = float(text_cfg.get("carryover_threshold_hours", 24.0))

    if aggregation in ("gated_mil", "t2"):
        return GatedAttentionMILTextEncoder(
            raw_dim=raw_dim,
            d_bot=d_bot,
            d_mil=d_mil,
            d_out=d_out,
            dropout=dropout,
            layer_mode=layer_mode,
            msg_vol_scale=msg_vol_scale,
            use_temporal_decay=use_temporal_decay,
            alpha_age_init=alpha_age_init,
            carryover_threshold_hours=carryover_threshold_hours,
        )
    if aggregation in ("set_transformer", "t3"):
        n_heads = int(text_cfg.get("n_heads", 4))
        n_seeds = int(text_cfg.get("n_seeds", 2))
        dedup_threshold = float(text_cfg.get("dedup_intra_bag_cos_threshold", 0.0))
        dedup_weight = float(text_cfg.get("dedup_duplicate_weight", 0.1))
        return SetTransformerTextEncoder(
            raw_dim=raw_dim,
            d_bot=d_bot,
            d_out=d_out,
            n_heads=n_heads,
            n_seeds=n_seeds,
            dropout=dropout,
            layer_mode=layer_mode,
            msg_vol_scale=msg_vol_scale,
            dedup_intra_bag_cos_threshold=dedup_threshold,
            dedup_duplicate_weight=dedup_weight,
            use_temporal_decay=use_temporal_decay,
            alpha_age_init=alpha_age_init,
            carryover_threshold_hours=carryover_threshold_hours,
        )
    if aggregation in ("naive_mean", "t1"):
        return NaiveMeanTextEncoder(
            raw_dim=raw_dim,
            d_bot=d_bot,
            d_out=d_out,
            dropout=dropout,
            layer_mode=layer_mode,
            msg_vol_scale=msg_vol_scale,
        )
    raise ValueError(
        f"Unsupported text aggregation {aggregation!r}; "
        "expected 'gated_mil' ('t2'), 'set_transformer' ('t3'), or 'naive_mean' ('t1')"
    )


def build_stage1_loss(cfg: DictConfig) -> Stage1Loss:
    """Construct Stage 1 loss (Quantile Huber, Scale-Normalized CRPS, or qwCRPS + Joint-ES)."""
    quantiles = _resolve_quantiles(cfg)
    loss_cfg = cfg.model.get("loss", {})
    kind = str(loss_cfg.get("kind", "quantile_huber")).strip().lower()
    delta = float(loss_cfg.get("delta", 1e-3))
    scale_cross_by_delta_tau = bool(loss_cfg.get("scale_cross_by_delta_tau", True))
    if kind == "quantile_huber":
        lambda_cross = float(loss_cfg.get("lambda_cross", 0.05))
        return Stage1QuantileHuberLoss(
            quantiles=quantiles,
            delta=delta,
            lambda_cross=lambda_cross,
            scale_cross_by_delta_tau=scale_cross_by_delta_tau,
        )
    if kind == "crps_norm":
        lambda_cross = float(loss_cfg.get("lambda_cross", 0.0))
        return ScaleNormalizedTrapezoidalCRPSLoss(
            quantiles=quantiles,
            delta=delta,
            lambda_cross=lambda_cross,
            scale_cross_by_delta_tau=scale_cross_by_delta_tau,
            tail_weight=float(loss_cfg.get("tail_weight", 0.05)),
            tail_tau_max=float(loss_cfg.get("tail_tau_max", 0.05)),
            sigma_floor=float(loss_cfg.get("sigma_floor", 1e-4)),
            use_huber=bool(loss_cfg.get("use_huber", True)),
        )
    if kind == "crps_winkler":
        return ScaleNormalizedCRPSWinklerLoss(
            quantiles=quantiles,
            delta=delta,
            alpha_interval=float(loss_cfg.get("alpha_interval", 0.10)),
            lambda_winkler=float(loss_cfg.get("lambda_winkler", 0.05)),
            lambda_sym_tail=float(loss_cfg.get("lambda_sym_tail", 0.0)),
            lambda_cross=float(loss_cfg.get("lambda_cross", 0.0)),
            scale_cross_by_delta_tau=scale_cross_by_delta_tau,
            sigma_floor=float(loss_cfg.get("sigma_floor", 1e-4)),
            use_huber=bool(loss_cfg.get("use_huber", True)),
        )
    if kind == "qwcrps_es":
        es_kind_raw = str(loss_cfg.get("es_kind", "fz_sigmoid")).strip().lower()
        return TailRobustDirectQuantileLoss(
            quantiles=quantiles,
            delta=delta,
            lambda_left=float(loss_cfg.get("lambda_left", 3.0)),
            p_left=float(loss_cfg.get("p_left", 2.0)),
            alpha_es=float(loss_cfg.get("alpha_es", 0.05)),
            lambda_es=float(loss_cfg.get("lambda_es", 0.05)),
            es_kind=cast(ESLossKind, es_kind_raw),
            huber_es_tau=float(loss_cfg.get("huber_es_tau", 1.0)),
            fz0_es_floor=float(loss_cfg.get("fz0_es_floor", -1e-2)),
            lambda_cross=float(loss_cfg.get("lambda_cross", 0.0)),
            scale_cross_by_delta_tau=scale_cross_by_delta_tau,
            lambda_cal=float(loss_cfg.get("lambda_cal", 0.0)),
            sigma_floor=float(loss_cfg.get("sigma_floor", 1e-4)),
            use_huber=bool(loss_cfg.get("use_huber", True)),
        )
    raise ValueError(
        "Stage 1 requires loss.kind in ('quantile_huber', 'crps_norm', 'crps_winkler', 'qwcrps_es'), "
        f"got {kind!r}"
    )


def _forecast_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    text: torch.Tensor,
    text_seq: torch.Tensor,
    ts: torch.Tensor | None,
) -> Any:
    """Compatibility helper retained for plot_inference callers."""
    if ts is None:
        return model(x, text, text_seq=text_seq)
    return model(x, text, text_seq=text_seq, ts=ts)


def _resolve_loader_text_store(loader: DataLoader) -> IndexedTextBagStore | None:
    ds: Any = getattr(loader, "dataset", None)
    while ds is not None:
        store = getattr(ds, "text_bag_store", None)
        if isinstance(store, IndexedTextBagStore):
            return store
        ds = getattr(ds, "dataset", getattr(ds, "base", None))
    return None


def _resolve_panel_text(
    batch: dict[str, Any],
    text_encoder: TextEncoder | None,
    device: torch.device,
    b_dates: int,
    n_assets: int,
    seq_len: int,
    *,
    text_bag_store: IndexedTextBagStore | None = None,
) -> torch.Tensor | None:
    if text_encoder is not None:
        if "bag_embs" in batch:
            bag_embs = batch["bag_embs"].to(device)
            bag_mask = batch["bag_mask"].to(device)
            msg_count = batch["msg_count"].to(device)
            assert bag_embs.shape[:3] == (b_dates, n_assets, seq_len), (
                f"Expected bag_embs leading shape {(b_dates, n_assets, seq_len)}, "
                f"got {tuple(bag_embs.shape[:3])}"
            )
            assert bag_mask.shape[:3] == (b_dates, n_assets, seq_len), (
                f"Expected bag_mask leading shape {(b_dates, n_assets, seq_len)}, "
                f"got {tuple(bag_mask.shape[:3])}"
            )
            assert msg_count.shape == (b_dates, n_assets, seq_len), (
                f"Expected msg_count shape {(b_dates, n_assets, seq_len)}, "
                f"got {tuple(msg_count.shape)}"
            )
            flat_b = b_dates * n_assets
            max_items = bag_mask.size(3)
            flat_embs = bag_embs.reshape(flat_b, seq_len, max_items, *bag_embs.shape[4:])
            flat_mask = bag_mask.reshape(flat_b, seq_len, max_items)
            flat_msg = msg_count.reshape(flat_b, seq_len)
            if bool(getattr(text_encoder, "accepts_temporal_metadata", False)) and (
                "bag_age_hours" in batch or "bag_is_offhours" in batch
            ):
                raw_age = batch.get("bag_age_hours")
                raw_off = batch.get("bag_is_offhours")
                flat_age = (
                    raw_age.to(device=device, dtype=torch.float32).reshape(flat_b, seq_len, max_items)
                    if isinstance(raw_age, torch.Tensor)
                    else None
                )
                flat_off = (
                    raw_off.to(device=device, dtype=torch.float32).reshape(flat_b, seq_len, max_items)
                    if isinstance(raw_off, torch.Tensor)
                    else None
                )
                x_text_flat = cast(
                    torch.Tensor,
                    text_encoder(
                        flat_embs,
                        flat_mask,
                        flat_msg,
                        bag_age_hours=flat_age,
                        bag_is_offhours=flat_off,
                    ),
                )
            else:
                x_text_flat = cast(
                    torch.Tensor,
                    text_encoder(flat_embs, flat_mask, flat_msg),
                )
            return x_text_flat.reshape(b_dates, n_assets, seq_len, -1)

        if text_bag_store is not None and "date_idx" in batch:
            x_text = text_bag_store.encode_windows(
                batch["date_idx"],
                seq_len,
                text_encoder,
                device,
            )
            assert x_text.shape[:3] == (b_dates, n_assets, seq_len), (
                f"Expected indexed x_text leading shape {(b_dates, n_assets, seq_len)}, "
                f"got {tuple(x_text.shape[:3])}"
            )
            return x_text

        if "x_text" in batch and batch["x_text"] is not None:
            x_text = batch["x_text"].to(device)
            assert x_text.shape[:3] == (b_dates, n_assets, seq_len), (
                f"Expected x_text leading shape {(b_dates, n_assets, seq_len)}, "
                f"got {tuple(x_text.shape[:3])}"
            )
            return x_text

        raise KeyError(
            "text_encoder is active; batch must contain 'bag_embs'/'bag_mask'/'msg_count', "
            "indexed 'date_idx' with text_bag_store, or 'x_text'"
        )

    if "x_text" in batch and batch["x_text"] is not None:
        x_text = batch["x_text"].to(device)
        assert x_text.shape[:3] == (b_dates, n_assets, seq_len), (
            f"Expected x_text leading shape {(b_dates, n_assets, seq_len)}, "
            f"got {tuple(x_text.shape[:3])}"
        )
        return x_text
    return None


@dataclass(frozen=True)
class _PanelBatch:
    x_endo: torch.Tensor
    x_exo: torch.Tensor | None
    x_text: torch.Tensor | None
    revin_mu: torch.Tensor | None
    revin_sigma: torch.Tensor | None
    gjr_cum_sigma: torch.Tensor | None
    regime_stats: torch.Tensor | None
    har_features: torch.Tensor | None
    anchor_mu: torch.Tensor | None
    anchor_sigma: torch.Tensor | None
    anchor_gjr_mu: torch.Tensor | None
    anchor_gjr_sigma: torch.Tensor | None
    anchor_z_q: torch.Tensor | None
    anchor_u_init: torch.Tensor | None
    anchor_v_init: torch.Tensor | None
    y: torch.Tensor
    is_tradable: torch.Tensor


def _optional_tensor(
    batch: Mapping[str, Any],
    key: str,
    device: torch.device,
) -> torch.Tensor | None:
    raw = batch.get(key)
    return raw.to(device) if isinstance(raw, torch.Tensor) else None


def _unpack_panel_batch(
    batch: dict[str, Any],
    text_encoder: TextEncoder | None,
    device: torch.device,
    *,
    text_bag_store: IndexedTextBagStore | None = None,
) -> _PanelBatch:
    x_endo = batch["x_endo"].to(device)
    assert x_endo.ndim == 4, f"Expected x_endo [B_dates, N, L, d_endo], got {tuple(x_endo.shape)}"
    b_dates, n_assets, seq_len, _ = x_endo.shape

    x_exo = _optional_tensor(batch, "x_exo", device)
    if x_exo is not None:
        assert x_exo.shape[:3] == (b_dates, n_assets, seq_len), (
            f"Expected x_exo leading shape {(b_dates, n_assets, seq_len)}, got {tuple(x_exo.shape[:3])}"
        )

    y = batch["y"].to(device)
    assert y.ndim == 3 and y.shape[:2] == (b_dates, n_assets), (
        f"Expected y [B_dates, N, H], got {tuple(y.shape)}"
    )
    horizon = y.size(2)

    revin_mu = _optional_tensor(batch, "revin_mu", device)
    revin_sigma = _optional_tensor(batch, "revin_sigma", device)
    if revin_mu is not None:
        assert revin_mu.shape == (b_dates, n_assets), (
            f"Expected revin_mu {(b_dates, n_assets)}, got {tuple(revin_mu.shape)}"
        )
    if revin_sigma is not None:
        assert revin_sigma.shape == (b_dates, n_assets), (
            f"Expected revin_sigma {(b_dates, n_assets)}, got {tuple(revin_sigma.shape)}"
        )

    gjr_cum_sigma = _optional_tensor(batch, "gjr_cum_sigma", device)
    if gjr_cum_sigma is not None:
        assert gjr_cum_sigma.shape == (b_dates, n_assets, horizon), (
            f"Expected gjr_cum_sigma {(b_dates, n_assets, horizon)}, "
            f"got {tuple(gjr_cum_sigma.shape)}"
        )

    regime_stats = _optional_tensor(batch, "regime_stats", device)
    if regime_stats is not None:
        assert regime_stats.shape == (b_dates, n_assets, 4), (
            f"Expected regime_stats {(b_dates, n_assets, 4)}, got {tuple(regime_stats.shape)}"
        )

    har_features = _optional_tensor(batch, "har_features", device)
    if har_features is not None:
        assert har_features.ndim == 3 and har_features.shape[:2] == (b_dates, n_assets), (
            f"Expected har_features {(b_dates, n_assets, 'D_har')}, got {tuple(har_features.shape)}"
        )

    anchor_mu = _optional_tensor(batch, "anchor_mu", device)
    anchor_sigma = _optional_tensor(batch, "anchor_sigma", device)
    anchor_gjr_mu = _optional_tensor(batch, "anchor_gjr_mu", device)
    anchor_gjr_sigma = _optional_tensor(batch, "anchor_gjr_sigma", device)
    anchor_z_q = _optional_tensor(batch, "anchor_z_q", device)
    anchor_u_init = _optional_tensor(batch, "anchor_u_init", device)
    anchor_v_init = _optional_tensor(batch, "anchor_v_init", device)
    for name, tensor in (
        ("anchor_mu", anchor_mu),
        ("anchor_sigma", anchor_sigma),
        ("anchor_gjr_mu", anchor_gjr_mu),
        ("anchor_u_init", anchor_u_init),
        ("anchor_v_init", anchor_v_init),
    ):
        if tensor is not None:
            assert tensor.shape[:2] == (b_dates, n_assets), (
                f"Expected {name} leading shape {(b_dates, n_assets)}, got {tuple(tensor.shape)}"
            )
    if anchor_gjr_sigma is not None:
        assert anchor_gjr_sigma.shape == (b_dates, n_assets, horizon), (
            f"Expected anchor_gjr_sigma {(b_dates, n_assets, horizon)}, "
            f"got {tuple(anchor_gjr_sigma.shape)}"
        )
    if anchor_z_q is not None and anchor_z_q.ndim >= 3:
        assert anchor_z_q.shape[:2] == (b_dates, n_assets), (
            f"Expected anchor_z_q leading shape {(b_dates, n_assets)}, got {tuple(anchor_z_q.shape)}"
        )

    tradable_raw = batch.get("is_tradable")
    if isinstance(tradable_raw, torch.Tensor):
        is_tradable = tradable_raw.to(device=device, dtype=torch.bool)
    else:
        is_tradable = torch.ones((b_dates, n_assets), dtype=torch.bool, device=device)
    assert is_tradable.shape == (b_dates, n_assets), (
        f"Expected is_tradable {(b_dates, n_assets)}, got {tuple(is_tradable.shape)}"
    )

    x_text = _resolve_panel_text(
        batch,
        text_encoder,
        device,
        b_dates,
        n_assets,
        seq_len,
        text_bag_store=text_bag_store,
    )
    return _PanelBatch(
        x_endo=x_endo,
        x_exo=x_exo,
        x_text=x_text,
        revin_mu=revin_mu,
        revin_sigma=revin_sigma,
        gjr_cum_sigma=gjr_cum_sigma,
        regime_stats=regime_stats,
        har_features=har_features,
        anchor_mu=anchor_mu,
        anchor_sigma=anchor_sigma,
        anchor_gjr_mu=anchor_gjr_mu,
        anchor_gjr_sigma=anchor_gjr_sigma,
        anchor_z_q=anchor_z_q,
        anchor_u_init=anchor_u_init,
        anchor_v_init=anchor_v_init,
        y=y,
        is_tradable=is_tradable,
    )


def _panel_forward(
    model: torch.nn.Module,
    batch: _PanelBatch,
) -> torch.Tensor:
    if isinstance(model, TimeXerQR):
        return model.forward_panel(
            batch.x_endo,
            x_exo=batch.x_exo,
            x_text=batch.x_text,
            revin_mu=batch.revin_mu,
            revin_sigma=batch.revin_sigma,
            gjr_cum_sigma=batch.gjr_cum_sigma,
            regime_stats=batch.regime_stats,
            har_features=batch.har_features,
            anchor_mu=batch.anchor_mu,
            anchor_sigma=batch.anchor_sigma,
            anchor_u_init=batch.anchor_u_init,
            anchor_v_init=batch.anchor_v_init,
            anchor_gjr_mu=batch.anchor_gjr_mu,
            anchor_z_q=batch.anchor_z_q,
            is_tradable=batch.is_tradable,
        )
    if isinstance(
        model,
        (
            DLinearQR,
            PatchTSTQR,
            iTransformerQR,
            TimeMixerQR,
            TimeMMDLateFusionWrapper,
            MSGCACrossModalFusionWrapper,
        ),
    ):
        return model.forward_panel(
            batch.x_endo,
            x_exo=batch.x_exo,
            x_text=batch.x_text,
            revin_mu=batch.revin_mu,
            revin_sigma=batch.revin_sigma,
            gjr_cum_sigma=batch.gjr_cum_sigma,
            regime_stats=batch.regime_stats,
        )
    forward_panel = getattr(model, "forward_panel", None)
    if not callable(forward_panel):
        raise TypeError(f"{type(model).__name__} must implement forward_panel")
    return cast(
        torch.Tensor,
        forward_panel(
            batch.x_endo,
            x_exo=batch.x_exo,
            x_text=batch.x_text,
            revin_mu=batch.revin_mu,
            revin_sigma=batch.revin_sigma,
        ),
    )


_READOUT_AND_SCALE_HEAD_ATTRS: tuple[str, ...] = (
    "direct_head",
    "head",
    "horizon_scale_head",
    "neural_horizon_scale_head",
    "htqf_head",
    "iqf_resmoe_head",
    "lowrank_resmoe_head",
    "multiscale_lowrank_head",
    "multiscale_linear_head",
)


def _iter_ts_backbone_encoder_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return TS backbone encoder parameters excluding all readout/scale heads and fusion/text layers."""
    core = (
        model.backbone
        if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
        else model
    )
    excluded_ids: set[int] = set()
    for attr in (
        *_READOUT_AND_SCALE_HEAD_ATTRS,
        "text_encoder",
        "text_proj",
        "text_cross_attn",
        "text_gate",
    ):
        submod = getattr(core, attr, None)
        if isinstance(submod, torch.nn.Module):
            for p in submod.parameters():
                excluded_ids.add(id(p))
        elif isinstance(submod, torch.nn.Parameter):
            excluded_ids.add(id(submod))

    seen: set[int] = set()
    out: list[torch.nn.Parameter] = []
    for p in core.parameters():
        pid = id(p)
        if pid in excluded_ids or pid in seen:
            continue
        seen.add(pid)
        out.append(p)
    return out


def _compute_backbone_grad_norm(model: torch.nn.Module) -> float:
    """Compute symmetric L2 gradient norm over TS backbone encoder parameters across all 4 backbones."""
    sq_sum = 0.0
    for p in _iter_ts_backbone_encoder_params(model):
        if p.grad is not None:
            sq_sum += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


def _compute_direct_head_grad_norm(model: torch.nn.Module) -> float:
    """Compute L2 gradient norm over readout and horizon-scale head parameters."""
    core = (
        model.backbone
        if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
        else model
    )
    seen: set[int] = set()
    sq_sum = 0.0
    for attr in _READOUT_AND_SCALE_HEAD_ATTRS:
        submod = getattr(core, attr, None)
        if isinstance(submod, torch.nn.Module):
            for p in submod.parameters():
                pid = id(p)
                if pid in seen or p.grad is None:
                    continue
                seen.add(pid)
                sq_sum += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


def _compute_text_grad_norm(
    model: torch.nn.Module,
    text_encoder: TextEncoder | None = None,
) -> float:
    """Compute L2 gradient norm over text encoder, fusion layers, and news-to-scale parameters."""
    seen: set[int] = set()
    sq_sum = 0.0

    def _accum_module(mod: object) -> None:
        nonlocal sq_sum
        if isinstance(mod, torch.nn.Parameter):
            pid = id(mod)
            if pid not in seen and mod.grad is not None:
                seen.add(pid)
                sq_sum += float(mod.grad.detach().float().pow(2).sum().item())
        elif isinstance(mod, torch.nn.Module):
            for p in mod.parameters():
                pid = id(p)
                if pid in seen or p.grad is None:
                    continue
                seen.add(pid)
                sq_sum += float(p.grad.detach().float().pow(2).sum().item())

    if text_encoder is not None:
        _accum_module(text_encoder)

    if isinstance(model, TimeMMDLateFusionWrapper):
        for attr in ("text_proj", "temporal_pool", "recency_decay_raw", "text_head", "weight_text"):
            _accum_module(getattr(model, attr, None))
    elif isinstance(model, MSGCACrossModalFusionWrapper):
        for attr in (
            "text_in_proj",
            "cross_attn",
            "attn_norm",
            "proj_a",
            "proj_b",
            "msgca_gate",
            "text_aux_head",
        ):
            _accum_module(getattr(model, attr, None))

    core = (
        model.backbone
        if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
        else model
    )
    for scale_attr in ("horizon_scale_head", "neural_horizon_scale_head"):
        scale_head = getattr(core, scale_attr, None)
        if isinstance(scale_head, torch.nn.Module):
            _accum_module(getattr(scale_head, "news_scale_mlp", None))
            _accum_module(getattr(scale_head, "alpha_news", None))

    return math.sqrt(sq_sum)


def _resolve_panel_scale_sigma(
    unpacked: _PanelBatch,
    *,
    use_frozen_gjr_anchor: bool = True,
) -> torch.Tensor | None:
    """Resolve horizon-specific volatility scale ``[B_dates, N, H]`` for scale-normalized losses."""
    horizon = unpacked.y.size(2)
    if use_frozen_gjr_anchor:
        if unpacked.anchor_gjr_sigma is not None:
            return unpacked.anchor_gjr_sigma
        if unpacked.gjr_cum_sigma is not None:
            return unpacked.gjr_cum_sigma
    if unpacked.revin_sigma is not None:
        sqrt_h = (
            torch.arange(
                1,
                horizon + 1,
                device=unpacked.revin_sigma.device,
                dtype=unpacked.revin_sigma.dtype,
            )
            .sqrt()
            .view(1, 1, horizon)
        )
        return unpacked.revin_sigma.unsqueeze(-1) * sqrt_h
    if unpacked.gjr_cum_sigma is not None:
        return unpacked.gjr_cum_sigma
    return unpacked.anchor_gjr_sigma


def _resolve_panel_center_mu(unpacked: _PanelBatch) -> torch.Tensor | None:
    """Resolve horizon-scaled RevIN location ``h * revin_mu [B_dates, N, H]`` when present."""
    if unpacked.revin_mu is None:
        return None
    horizon = unpacked.y.size(2)
    h_steps = torch.arange(
        1,
        horizon + 1,
        device=unpacked.revin_mu.device,
        dtype=unpacked.revin_mu.dtype,
    ).view(1, 1, horizon)
    return unpacked.revin_mu.unsqueeze(-1) * h_steps


def _evaluate_criterion(
    criterion: Stage1Loss,
    preds: torch.Tensor,
    target: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None,
    scale_sigma: torch.Tensor | None,
    center_mu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if isinstance(criterion, ScaleNormalizedCRPSWinklerLoss):
        loss_val, raw_metrics = criterion(
            preds,
            target,
            valid_mask=valid_mask,
            scale_sigma=scale_sigma,
            center_mu=center_mu,
        )
        metrics: dict[str, float] = {
            **raw_metrics,
            "l_total": float(raw_metrics["loss_total"]),
            "l_huber": float(raw_metrics["crps_norm"]),
            "l_cross": float(raw_metrics["crossing_penalty"]),
            "crossing_rate": 0.0,
        }
        return loss_val, metrics
    if isinstance(criterion, TailRobustDirectQuantileLoss):
        return criterion(
            preds,
            target,
            valid_mask=valid_mask,
            scale_sigma=scale_sigma,
            center_mu=center_mu,
        )
    return criterion(
        preds,
        target,
        valid_mask=valid_mask,
        scale_sigma=scale_sigma,
    )


def _clear_timexer_aux_cache(model: torch.nn.Module) -> None:
    """Clear cached routing/residual tensors on active TimeXerQR MoE and multi-scale heads."""
    if not isinstance(model, TimeXerQR):
        return
    if model.head_type not in (
        "iqf_resmoe",
        "lowrank_resmoe",
        "multiscale_lowrank_resmoe",
        "multiscale_linear",
    ):
        return
    for subhead in (
        model.iqf_head,
        model.lowrank_head,
        model.multiscale_lowrank_head,
        model.multiscale_linear_head,
    ):
        if subhead is not None and hasattr(subhead, "clear_aux_cache"):
            subhead.clear_aux_cache()


def _resolve_loader_sample_indices(loader: DataLoader) -> torch.Tensor:
    """Resolve 1D int64 forecast-origin ``date_idx`` array across all items in ``loader.dataset``."""
    ds: Any = getattr(loader, "dataset", None)
    if isinstance(ds, torch.utils.data.Subset):
        base_indices = getattr(ds.dataset, "sample_indices", None)
        if base_indices is not None:
            sub_idx = np.asarray(ds.indices, dtype=np.int64)
            return torch.as_tensor(np.asarray(base_indices, dtype=np.int64)[sub_idx], dtype=torch.int64)
    cur: Any = ds
    while cur is not None:
        raw_indices = getattr(cur, "sample_indices", None)
        if raw_indices is not None:
            return torch.as_tensor(np.asarray(raw_indices, dtype=np.int64), dtype=torch.int64)
        cur = getattr(cur, "dataset", getattr(cur, "base", None))
    if ds is not None and hasattr(ds, "__len__"):
        collected = [int(ds[idx]["date_idx"]) for idx in range(len(ds))]
        return torch.tensor(collected, dtype=torch.int64)
    raise ValueError("Cannot resolve train sample_indices from train_loader.dataset")


def compute_causal_train_recency_weights(
    date_idx: torch.Tensor | np.ndarray | Sequence[int],
    train_end_indices: torch.Tensor | np.ndarray | Sequence[int],
    halflife_days: float,
) -> torch.Tensor:
    """Compute zero-leakage Train-only exponential recency weights with ``E_train[w] == 1.0``."""
    halflife = float(halflife_days)
    if not math.isfinite(halflife) or halflife <= 0.0:
        raise ValueError(f"recency_halflife_days must be finite and > 0, got {halflife_days!r}")

    all_train_idx = torch.as_tensor(train_end_indices, dtype=torch.int64).reshape(-1)
    if all_train_idx.numel() == 0:
        raise ValueError("train_end_indices must be non-empty")

    max_train_date_idx = int(all_train_idx.max().item())
    decay_rate = math.log(2.0) / halflife

    all_age_days = (max_train_date_idx - all_train_idx).clamp_min(0).to(dtype=torch.float32)
    all_raw_w = torch.exp(-decay_rate * all_age_days)
    mean_raw_w = float(all_raw_w.mean().clamp_min(1e-12).item())

    batch_idx = torch.as_tensor(date_idx, dtype=torch.int64)
    age_days = (max_train_date_idx - batch_idx).clamp_min(0).to(dtype=torch.float32)
    raw_w = torch.exp(-decay_rate * age_days)
    return raw_w / mean_raw_w


def _clear_fusion_branch_cache(model: torch.nn.Module) -> None:
    clear_fn = getattr(model, "clear_branch_cache", None)
    if callable(clear_fn):
        clear_fn()


def compute_ogm_excess_ratio(
    loss_txt: float,
    loss_ts: float,
    loss_null: float,
    *,
    eps: float = 1e-4,
) -> float:
    """Compute prior-anchored excess-loss skill ratio ``rho_ts^ex = e_ts / e_txt``.

    Grounded in [models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11), Sec. 3.2]:
    removes the irreducible analytical prior CRPS floor ``L_0 = loss_null`` so modality
    discrepancy reflects genuine skill gain ``e_m = max(L_0 - L_m, eps)`` above the null prior.
    """
    eps_f = max(float(eps), 1e-12)
    l0 = float(loss_null)
    e_ts = max(l0 - float(loss_ts), eps_f)
    e_txt = max(l0 - float(loss_txt), eps_f)
    return float(e_ts / e_txt)


def compute_ogm_k_ts(
    loss_txt: float,
    loss_ts: float,
    ogm_alpha: float,
    *,
    loss_null: float | None = None,
    k_min: float = 0.5,
    eps: float = 1e-4,
) -> float:
    """Compute OGM-GE TS-backbone gradient modulation coefficient ``k_t^ts`` in ``(0, 1]``.

    Grounded in [models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11), Sec. 3.2]:
    - When ``loss_null`` is provided, computes the prior-anchored excess-loss ratio
      ``rho_ex = compute_ogm_excess_ratio(loss_txt, loss_ts, loss_null, eps=eps)`` and returns
      ``max(k_min, 1 - tanh(alpha * clip(rho_ex - 1, 0, 2)))`` when ``rho_ex > 1``.
    - When ``loss_null`` is ``None``, preserves the legacy raw-loss ratio
      ``rho_ts = (L_txt + 1e-6) / (L_ts + 1e-6)`` for backward compatibility.
    """
    if ogm_alpha <= 0.0:
        return 1.0
    if loss_null is None:
        rho_ts = float((float(loss_txt) + 1e-6) / (float(loss_ts) + 1e-6))
        if rho_ts <= 1.0:
            return 1.0
        return float(1.0 - math.tanh(float(ogm_alpha) * min(max(rho_ts - 1.0, 0.0), 2.0)))

    rho_ex = compute_ogm_excess_ratio(loss_txt, loss_ts, loss_null, eps=eps)
    if rho_ex <= 1.0:
        return 1.0
    return float(
        max(
            float(k_min),
            1.0 - math.tanh(float(ogm_alpha) * min(max(rho_ex - 1.0, 0.0), 2.0)),
        )
    )


def train_stage1_epoch(
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: Stage1Loss,
    device: torch.device,
    *,
    grad_clip: float = 1.0,
    text_bag_store: IndexedTextBagStore | None = None,
    recency_halflife_days: float | None = None,
    train_end_indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    use_frozen_gjr_anchor: bool = True,
    lambda_text_aux: float = 0.0,
    ogm_alpha: float = 0.0,
    ogm_ge_std: float = 0.0,
    ogm_k_min: float = 0.5,
) -> dict[str, float]:
    """Run one Stage 1 panel training epoch jointly updating model and optional text_encoder."""
    model.train()
    if text_encoder is not None:
        text_encoder.train()

    resolved_store = (
        text_bag_store if text_bag_store is not None else _resolve_loader_text_store(loader)
    )
    use_recency = recency_halflife_days is not None and float(recency_halflife_days) > 0.0
    if recency_halflife_days is not None and (
        not math.isfinite(float(recency_halflife_days)) or float(recency_halflife_days) < 0.0
    ):
        raise ValueError(
            f"recency_halflife_days must be None or >= 0, got {recency_halflife_days!r}"
        )
    resolved_train_indices: torch.Tensor | None = None
    if use_recency:
        resolved_train_indices = (
            torch.as_tensor(train_end_indices, dtype=torch.int64).reshape(-1)
            if train_end_indices is not None
            else _resolve_loader_sample_indices(loader)
        )

    use_multimodal_aux = isinstance(
        model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper)
    ) and (float(lambda_text_aux) > 0.0 or float(ogm_alpha) > 0.0)
    aux_crps_fn: ScaleNormalizedTrapezoidalCRPSLoss | None = (
        ScaleNormalizedTrapezoidalCRPSLoss(
            quantiles=criterion.quantiles,
            delta=1e-3,
            lambda_cross=0.0,
            tail_weight=0.0,
        ).to(device)
        if use_multimodal_aux
        else None
    )

    sum_total = 0.0
    sum_huber = 0.0
    sum_es = 0.0
    sum_cross = 0.0
    sum_cross_rate = 0.0
    sum_aux_res = 0.0
    sum_aux_lb = 0.0
    sum_aux_smooth = 0.0
    sum_text_aux = 0.0
    sum_ogm_k_ts = 0.0
    sum_ogm_rho_excess = 0.0
    n_ogm_steps = 0
    step0_backbone_grad_norm = 0.0
    step0_text_grad_norm = 0.0
    step0_direct_head_grad_norm = 0.0
    n_batches = 0

    params: list[torch.nn.Parameter] = list(model.parameters())
    if text_encoder is not None:
        params.extend(text_encoder.parameters())

    for batch in loader:
        unpacked = _unpack_panel_batch(
            batch,
            text_encoder,
            device,
            text_bag_store=resolved_store,
        )
        optimizer.zero_grad(set_to_none=True)
        _clear_timexer_aux_cache(model)
        _clear_fusion_branch_cache(model)
        preds = _panel_forward(model, unpacked)  # [B_dates, N, H, Q]
        assert preds.shape[:3] == unpacked.y.shape, (
            f"Expected preds leading shape {tuple(unpacked.y.shape)}, got {tuple(preds.shape[:3])}"
        )

        scale_sigma = _resolve_panel_scale_sigma(
            unpacked, use_frozen_gjr_anchor=use_frozen_gjr_anchor
        )
        center_mu = _resolve_panel_center_mu(unpacked)
        if use_recency:
            assert resolved_train_indices is not None
            assert recency_halflife_days is not None
            if "date_idx" not in batch:
                raise KeyError(
                    "recency_halflife_days > 0 requires 'date_idx' in training DataLoader batches"
                )
            date_weights = compute_causal_train_recency_weights(
                batch["date_idx"],
                resolved_train_indices,
                float(recency_halflife_days),
            ).to(device=preds.device, dtype=preds.dtype)
            b_dates = int(preds.size(0))
            assert date_weights.shape == (b_dates,), (
                f"Expected date_weights shape ({b_dates},), got {tuple(date_weights.shape)}"
            )
            acc_loss: torch.Tensor | None = None
            acc_huber = 0.0
            acc_es = 0.0
            acc_cross = 0.0
            acc_cross_rate = 0.0
            total_valid = 0
            for b_idx in range(b_dates):
                mask_b = unpacked.is_tradable[b_idx : b_idx + 1]
                n_valid_b = int(mask_b.sum().item())
                if n_valid_b == 0:
                    continue
                sigma_b = scale_sigma[b_idx : b_idx + 1] if scale_sigma is not None else None
                mu_b = center_mu[b_idx : b_idx + 1] if center_mu is not None else None
                loss_b, metrics_b = _evaluate_criterion(
                    criterion,
                    preds[b_idx : b_idx + 1],
                    unpacked.y[b_idx : b_idx + 1],
                    valid_mask=mask_b,
                    scale_sigma=sigma_b,
                    center_mu=mu_b,
                )
                w_b = date_weights[b_idx]
                w_b_f = float(w_b.detach().item())
                scaled_b = loss_b * (w_b * float(n_valid_b))
                acc_loss = scaled_b if acc_loss is None else (acc_loss + scaled_b)
                acc_huber += w_b_f * float(n_valid_b) * float(metrics_b["l_huber"])
                acc_es += w_b_f * float(n_valid_b) * float(metrics_b.get("l_es", 0.0))
                acc_cross += w_b_f * float(n_valid_b) * float(metrics_b["l_cross"])
                acc_cross_rate += float(n_valid_b) * float(metrics_b["crossing_rate"])
                total_valid += n_valid_b

            if acc_loss is not None and total_valid > 0:
                inv_valid = 1.0 / float(total_valid)
                loss = acc_loss * inv_valid
                step_metrics = {
                    "l_total": float(loss.detach().item()),
                    "l_huber": acc_huber * inv_valid,
                    "l_es": acc_es * inv_valid,
                    "l_cross": acc_cross * inv_valid,
                    "crossing_rate": acc_cross_rate * inv_valid,
                }
            else:
                loss = preds.sum() * 0.0
                step_metrics = {
                    "l_total": 0.0,
                    "l_huber": 0.0,
                    "l_es": 0.0,
                    "l_cross": 0.0,
                    "crossing_rate": 0.0,
                }
        else:
            loss, step_metrics = _evaluate_criterion(
                criterion,
                preds,
                unpacked.y,
                valid_mask=unpacked.is_tradable,
                scale_sigma=scale_sigma,
                center_mu=center_mu,
            )
        if isinstance(model, TimeXerQR) and model.head_type in (
            "iqf_resmoe",
            "lowrank_resmoe",
            "multiscale_lowrank_resmoe",
            "multiscale_linear",
        ):
            aux_loss, aux_metrics = model.compute_aux_loss(valid_mask=unpacked.is_tradable)
            total_loss = loss + aux_loss
            step_aux_total = float(aux_metrics["l_aux_total"])
            step_aux_res = float(aux_metrics["l_aux_res"])
            step_aux_lb = float(aux_metrics["l_aux_lb"])
            step_aux_smooth = float(aux_metrics.get("l_aux_smooth", 0.0))
        else:
            total_loss = loss
            step_aux_total = 0.0
            step_aux_res = 0.0
            step_aux_lb = 0.0
            step_aux_smooth = 0.0

        step_text_aux = 0.0
        k_ts = 1.0
        try:
            if use_multimodal_aux and aux_crps_fn is not None:
                get_branch_fn = getattr(model, "get_latest_branch_predictions", None)
                branch_preds = get_branch_fn() if callable(get_branch_fn) else None
                if branch_preds is not None:
                    q_hat_ts_det, q_hat_txt_live, win_has_news_mask = branch_preds
                    news_valid_mask = win_has_news_mask.to(
                        device=unpacked.is_tradable.device, dtype=torch.bool
                    ) & unpacked.is_tradable.to(dtype=torch.bool)
                    if bool(news_valid_mask.any()):
                        loss_text_aux, _ = aux_crps_fn(
                            q_hat_txt_live,
                            unpacked.y,
                            valid_mask=news_valid_mask,
                            scale_sigma=scale_sigma,
                        )
                        step_text_aux = float(loss_text_aux.detach().item())
                        if float(lambda_text_aux) > 0.0:
                            total_loss = total_loss + float(lambda_text_aux) * loss_text_aux
                        if float(ogm_alpha) > 0.0:
                            with torch.no_grad():
                                loss_ts_det, _ = aux_crps_fn(
                                    q_hat_ts_det,
                                    unpacked.y,
                                    valid_mask=news_valid_mask,
                                    scale_sigma=scale_sigma,
                                )
                                core_bb = (
                                    model.backbone
                                    if isinstance(
                                        model,
                                        (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper),
                                    )
                                    else model
                                )
                                direct_head = getattr(core_bb, "direct_head", None)
                                horizon_dim = int(unpacked.y.size(2))
                                n_quantiles_dim = int(preds.size(-1))
                                if isinstance(direct_head, DirectIQFHead):
                                    q_tilde_0 = direct_head.reconstruct_from_logits(
                                        torch.zeros(
                                            (1, horizon_dim, n_quantiles_dim),
                                            device=device,
                                            dtype=unpacked.y.dtype,
                                        )
                                    )
                                elif isinstance(direct_head, DirectHTQFHead):
                                    q_tilde_0 = direct_head.reconstruct_from_params(
                                        torch.zeros(
                                            (1, horizon_dim, 4),
                                            device=device,
                                            dtype=unpacked.y.dtype,
                                        )
                                    )
                                else:
                                    q_tilde_0 = torch.zeros(
                                        (1, horizon_dim, n_quantiles_dim),
                                        device=device,
                                        dtype=unpacked.y.dtype,
                                    )
                                center_3d = (
                                    center_mu
                                    if center_mu is not None
                                    else torch.zeros_like(unpacked.y)
                                )
                                base_sig_3d = (
                                    scale_sigma
                                    if scale_sigma is not None
                                    else torch.ones_like(unpacked.y)
                                )
                                q_hat_null = center_3d.unsqueeze(-1) + (
                                    base_sig_3d.unsqueeze(-1) * q_tilde_0.unsqueeze(0)
                                )
                                loss_null_t, _ = aux_crps_fn(
                                    q_hat_null,
                                    unpacked.y,
                                    valid_mask=news_valid_mask,
                                    scale_sigma=scale_sigma,
                                )
                                loss_null_val = float(loss_null_t.item())
                            loss_ts_val = float(loss_ts_det.detach().item())
                            rho_ex_val = compute_ogm_excess_ratio(
                                step_text_aux,
                                loss_ts_val,
                                loss_null_val,
                            )
                            k_ts = compute_ogm_k_ts(
                                step_text_aux,
                                loss_ts_val,
                                float(ogm_alpha),
                                loss_null=loss_null_val,
                                k_min=float(ogm_k_min),
                            )
                            sum_ogm_k_ts += k_ts
                            sum_ogm_rho_excess += rho_ex_val
                            n_ogm_steps += 1

            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"Non-finite training loss encountered: {total_loss.item()}"
                )

            total_loss.backward()
        finally:
            _clear_timexer_aux_cache(model)
            _clear_fusion_branch_cache(model)

        if float(ogm_alpha) > 0.0 and k_ts < 1.0:
            for p in _iter_ts_backbone_encoder_params(model):
                if p.grad is not None:
                    p.grad.mul_(k_ts)
                    if float(ogm_ge_std) > 0.0:
                        p.grad.add_(torch.randn_like(p.grad) * float(ogm_ge_std))

        if n_batches == 0:
            step0_backbone_grad_norm = _compute_backbone_grad_norm(model)
            step0_text_grad_norm = _compute_text_grad_norm(model, text_encoder)
            step0_direct_head_grad_norm = _compute_direct_head_grad_norm(model)
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
        optimizer.step()

        sum_total += float(step_metrics["l_total"]) + step_aux_total
        sum_huber += step_metrics["l_huber"]
        sum_es += float(step_metrics.get("l_es", 0.0))
        sum_cross += step_metrics["l_cross"]
        sum_cross_rate += step_metrics["crossing_rate"]
        sum_aux_res += step_aux_res
        sum_aux_lb += step_aux_lb
        sum_aux_smooth += step_aux_smooth
        sum_text_aux += step_text_aux
        n_batches += 1

    denom = max(n_batches, 1)
    out_stats: dict[str, float] = {
        "loss": sum_total / denom,
        "l_total": sum_total / denom,
        "l_huber": sum_huber / denom,
        "l_cross": sum_cross / denom,
        "crossing_rate": sum_cross_rate / denom,
        "l_aux_res": sum_aux_res / denom,
        "l_aux_lb": sum_aux_lb / denom,
        "l_aux_smooth": sum_aux_smooth / denom,
        "grad_norm_backbone_step0": step0_backbone_grad_norm,
        "grad_norm_text_step0": step0_text_grad_norm,
        "grad_norm_direct_head_step0": step0_direct_head_grad_norm,
    }
    if use_multimodal_aux:
        out_stats["loss_text_aux_mean"] = sum_text_aux / denom
        if float(ogm_alpha) > 0.0:
            out_stats["ogm_k_ts_mean"] = (
                sum_ogm_k_ts / float(n_ogm_steps) if n_ogm_steps > 0 else 1.0
            )
            out_stats["ogm_rho_excess_mean"] = (
                sum_ogm_rho_excess / float(n_ogm_steps) if n_ogm_steps > 0 else 0.0
            )
    if isinstance(criterion, TailRobustDirectQuantileLoss):
        out_stats["l_qwcrps"] = sum_huber / denom
        out_stats["l_es"] = sum_es / denom
    return out_stats


def _masked_cross_sectional_mean(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute per-date mean over finite, tradable tickers (fallback 0.0 when row has none)."""
    vals = values.detach().to(device="cpu", dtype=torch.float32)
    mask = valid_mask.detach().to(device="cpu", dtype=torch.bool) & torch.isfinite(vals)
    counts = mask.sum(dim=1)
    safe_vals = torch.where(mask, vals, torch.zeros_like(vals))
    return torch.where(
        counts > 0,
        safe_vals.sum(dim=1) / counts.clamp_min(1).to(dtype=torch.float32),
        torch.zeros(vals.size(0), dtype=torch.float32),
    )


@overload
def evaluate_stage1_panel(
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
    loader: DataLoader,
    criterion: Stage1Loss,
    device: torch.device,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    return_tensors: Literal[False] = False,
    text_bag_store: IndexedTextBagStore | None = None,
    use_frozen_gjr_anchor: bool = True,
) -> dict[str, float]: ...


@overload
def evaluate_stage1_panel(
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
    loader: DataLoader,
    criterion: Stage1Loss,
    device: torch.device,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    return_tensors: Literal[True],
    text_bag_store: IndexedTextBagStore | None = None,
    use_frozen_gjr_anchor: bool = True,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]: ...


@torch.no_grad()
def evaluate_stage1_panel(
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
    loader: DataLoader,
    criterion: Stage1Loss,
    device: torch.device,
    *,
    quantiles: Sequence[float] = STAGE1_QUANTILES,
    alpha: float = 0.10,
    return_tensors: bool = False,
    text_bag_store: IndexedTextBagStore | None = None,
    use_frozen_gjr_anchor: bool = True,
) -> dict[str, float] | tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Evaluate Stage 1 panel predictions (eval-only sorting/projection active) and proper scores."""
    model.eval()
    if text_encoder is not None:
        text_encoder.eval()

    resolved_store = (
        text_bag_store if text_bag_store is not None else _resolve_loader_text_store(loader)
    )

    preds_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    valid_list: list[torch.Tensor] = []
    sigma_list: list[torch.Tensor] = []
    sigma_panel_list: list[torch.Tensor] = []
    msg_vol_list: list[torch.Tensor] = []
    has_sigma = True
    has_sigma_panel = True
    has_msg_vol = True
    sum_total = 0.0
    sum_huber = 0.0
    sum_es = 0.0
    sum_cross = 0.0
    sum_cross_rate = 0.0
    n_batches = 0

    for batch in loader:
        unpacked = _unpack_panel_batch(
            batch,
            text_encoder,
            device,
            text_bag_store=resolved_store,
        )
        preds = _panel_forward(model, unpacked)  # [B_dates, N, H, Q]
        scale_sigma = _resolve_panel_scale_sigma(
            unpacked, use_frozen_gjr_anchor=use_frozen_gjr_anchor
        )
        center_mu = _resolve_panel_center_mu(unpacked)
        _, step_metrics = _evaluate_criterion(
            criterion,
            preds,
            unpacked.y,
            valid_mask=unpacked.is_tradable,
            scale_sigma=scale_sigma,
            center_mu=center_mu,
        )

        if scale_sigma is not None:
            batch_sigma_panel = scale_sigma.detach().to(device="cpu", dtype=torch.float32)
        else:
            batch_sigma_panel = torch.ones_like(unpacked.y, device="cpu", dtype=torch.float32)
            has_sigma_panel = False

        preds_list.append(preds.cpu())
        targets_list.append(unpacked.y.cpu())
        valid_list.append(unpacked.is_tradable.cpu())
        sigma_panel_list.append(batch_sigma_panel)
        if return_tensors:
            if unpacked.revin_sigma is not None and has_sigma:
                sigma_list.append(
                    _masked_cross_sectional_mean(unpacked.revin_sigma, unpacked.is_tradable)
                )
            else:
                has_sigma = False
            if unpacked.x_text is not None and has_msg_vol:
                msg_vol_list.append(
                    _masked_cross_sectional_mean(unpacked.x_text[:, :, -1, -1], unpacked.is_tradable)
                )
            else:
                has_msg_vol = False

        sum_total += step_metrics["l_total"]
        sum_huber += step_metrics["l_huber"]
        sum_es += float(step_metrics.get("l_es", 0.0))
        sum_cross += step_metrics["l_cross"]
        sum_cross_rate += step_metrics["crossing_rate"]
        n_batches += 1

    if n_batches == 0:
        raise ValueError("Evaluation DataLoader yielded zero batches")

    preds_cat = torch.cat(preds_list, dim=0)  # [T, N, H, Q]
    targets_cat = torch.cat(targets_list, dim=0)  # [T, N, H]
    valid_cat = torch.cat(valid_list, dim=0)  # [T, N]
    sigma_panel_cat = torch.cat(sigma_panel_list, dim=0)  # [T, N, H]

    crps_norm_fn = ScaleNormalizedTrapezoidalCRPSLoss(
        quantiles=quantiles,
        lambda_cross=0.0,
        tail_weight=0.0,
        sigma_floor=1e-4,
        use_huber=False,
    )
    crps_norm_val, _ = crps_norm_fn(
        preds_cat,
        targets_cat,
        valid_mask=valid_cat,
        scale_sigma=sigma_panel_cat,
    )

    scores = evaluate_stage1_scores(
        preds_cat.numpy(),
        targets_cat.numpy(),
        quantiles=quantiles,
        alpha=alpha,
        valid_mask=valid_cat.numpy(),
    )
    denom = max(n_batches, 1)
    metrics: dict[str, float] = {
        "loss": sum_total / denom,
        "loss_total": sum_total / denom,
        "crps_winkler": sum_total / denom,
        "l_total": sum_total / denom,
        "l_huber": sum_huber / denom,
        "l_cross": sum_cross / denom,
        "crossing_rate": sum_cross_rate / denom,
        "crps_norm": float(crps_norm_val.detach().item()),
        **scores,
    }
    if isinstance(criterion, ScaleNormalizedCRPSWinklerLoss):
        winkler_norm_val, winkler_metrics = criterion(
            preds_cat,
            targets_cat,
            valid_mask=valid_cat,
            scale_sigma=sigma_panel_cat,
        )
        exact_loss = float(winkler_norm_val.detach().item())
        metrics["loss"] = exact_loss
        metrics["loss_total"] = exact_loss
        metrics["winkler_norm"] = float(winkler_metrics["winkler_norm"])
        metrics["crps_winkler"] = exact_loss
    if isinstance(criterion, TailRobustDirectQuantileLoss):
        metrics["l_qwcrps"] = sum_huber / denom
        metrics["l_es"] = sum_es / denom
    if return_tensors:
        tensors: dict[str, torch.Tensor] = {
            "preds": preds_cat,
            "targets": targets_cat,
            "valid_mask": valid_cat,
        }
        if has_sigma and sigma_list:
            tensors["sigma"] = torch.cat(sigma_list, dim=0)
        if has_sigma_panel and sigma_panel_list:
            tensors["sigma_panel"] = sigma_panel_cat
        if has_msg_vol and msg_vol_list:
            tensors["msg_vol"] = torch.cat(msg_vol_list, dim=0)
        return metrics, tensors
    return metrics


def make_panel_loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a Stage 1 panel DataLoader keeping dataset workers on CPU."""
    nw = max(0, int(num_workers))
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": nw,
        "pin_memory": bool(pin_memory),
    }
    if nw > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def _calibrate_and_score_test(
    val2_tensors: dict[str, torch.Tensor],
    test_tensors: dict[str, torch.Tensor],
    *,
    quantiles: Sequence[float],
    alpha: float,
    gamma: float,
    window_size: int,
    calibration_mode: str = "asymmetric_cqr_aci",
    scale_gamma_by_horizon: bool = True,
    score_scale_mode: str = "none",
    tail_mode: str = "flat",
) -> tuple[AsymmetricCQRACIResult, dict[str, float]]:
    mode_norm = str(calibration_mode).strip().lower()
    if mode_norm not in CALIBRATION_MODES:
        raise ValueError(
            f"Unsupported calibration.mode {calibration_mode!r}; expected one of {sorted(CALIBRATION_MODES)}"
        )
    scale_mode_norm = str(score_scale_mode).strip().lower()
    if scale_mode_norm not in ("none", "spread", "sigma"):
        raise ValueError(
            f"Unsupported calibration.score_scale_mode {score_scale_mode!r}; "
            "expected 'none', 'spread', or 'sigma'"
        )
    tail_mode_norm = str(tail_mode).strip().lower()
    if tail_mode_norm not in _TAIL_SHIFT_MODES:
        raise ValueError(
            f"Unsupported calibration.tail_mode {tail_mode!r}; "
            f"expected one of {sorted(_TAIL_SHIFT_MODES)}"
        )
    resolved_tail_mode = cast(TailShiftMode, tail_mode_norm)

    y_test_np = test_tensors["targets"].numpy()
    valid_test_np = test_tensors["valid_mask"].numpy()
    test_preds_np = test_tensors["preds"].numpy()

    sigma_cal_t = (
        val2_tensors.get("sigma_panel")
        if val2_tensors.get("sigma_panel") is not None
        else val2_tensors.get("sigma")
    )
    sigma_test_t = (
        test_tensors.get("sigma_panel")
        if test_tensors.get("sigma_panel") is not None
        else test_tensors.get("sigma")
    )
    has_sigma = sigma_cal_t is not None and sigma_test_t is not None

    if mode_norm == "raw":
        cal_res = calibrate_panel_raw_passthrough(
            test_preds_np,
            y_test_np,
            quantiles=quantiles,
            alpha=alpha,
            test_valid_mask=valid_test_np,
        )
    elif mode_norm == "static_split_cqr":
        eff_static_mode = cast(
            ScoreScaleMode,
            "spread" if (scale_mode_norm == "sigma" and not has_sigma) else scale_mode_norm,
        )
        cal_res = calibrate_panel_static_split_cqr(
            val2_tensors["preds"].numpy(),
            val2_tensors["targets"].numpy(),
            test_preds_np,
            y_test_np,
            quantiles=quantiles,
            alpha=alpha,
            val_valid_mask=val2_tensors["valid_mask"].numpy(),
            test_valid_mask=valid_test_np,
            score_scale_mode=eff_static_mode,
            scale_cal=sigma_cal_t.numpy() if (eff_static_mode == "sigma" and sigma_cal_t is not None) else None,
            scale_test=sigma_test_t.numpy() if (eff_static_mode == "sigma" and sigma_test_t is not None) else None,
            tail_mode=resolved_tail_mode,
        )
    else:
        raw_eff_mode = (
            "spread"
            if (mode_norm == "vol_scaled_cqr_aci" and scale_mode_norm == "none")
            else scale_mode_norm
        )
        eff_aci_mode = cast(
            ScoreScaleMode,
            "spread" if (raw_eff_mode == "sigma" and not has_sigma) else raw_eff_mode,
        )
        cal_res = calibrate_panel_asymmetric_cqr_aci(
            val2_tensors["preds"].numpy(),
            val2_tensors["targets"].numpy(),
            test_preds_np,
            y_test_np,
            quantiles=quantiles,
            alpha=alpha,
            gamma=gamma,
            window_size=window_size,
            valid_cal=val2_tensors["valid_mask"].numpy(),
            valid_test=valid_test_np,
            scale_gamma_by_horizon=bool(scale_gamma_by_horizon),
            score_scale_mode=eff_aci_mode,
            scale_cal=sigma_cal_t.numpy() if (eff_aci_mode == "sigma" and sigma_cal_t is not None) else None,
            scale_test=sigma_test_t.numpy() if (eff_aci_mode == "sigma" and sigma_test_t is not None) else None,
            tail_mode=resolved_tail_mode,
        )
    assert cal_res.quantiles_cal is not None
    cal_scores = evaluate_stage1_scores(
        cal_res.quantiles_cal,
        y_test_np,
        quantiles=quantiles,
        alpha=alpha,
        valid_mask=valid_test_np,
    )
    cal_metrics = {f"cal_{k}": float(v) for k, v in cal_scores.items()}
    for k, v in cal_res.summary.items():
        cal_metrics[f"aci_{k}"] = float(v)
    return cal_res, cal_metrics


def _save_stage1_checkpoint(
    path: Path,
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
) -> None:
    payload: dict[str, Any] = {"model": model.state_dict()}
    if text_encoder is not None:
        payload["text_encoder"] = text_encoder.state_dict()
    torch.save(payload, path)


def _load_stage1_checkpoint(
    path: Path,
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
    device: torch.device,
) -> None:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if text_encoder is not None and ckpt.get("text_encoder") is not None:
            text_encoder.load_state_dict(ckpt["text_encoder"])
    else:
        model.load_state_dict(ckpt)


def _cap_sample_indices(indices: np.ndarray, limit: Any) -> np.ndarray:
    if limit is None:
        return indices
    cap = int(limit)
    if cap < 1:
        raise ValueError(f"max_*_windows must be >= 1 when set, got {cap}")
    return indices[:cap]


def _load_optional_text_bags(
    cfg: DictConfig,
    *,
    root: Path,
    ticker_set: str,
    fold_id: int,
    calendar: pd.DatetimeIndex,
    tickers: list[str],
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    text_cfg = cfg.data.get("text", {})
    if not bool(text_cfg.get("enabled", True)) or not _model_uses_text(cfg):
        return None, None, None, None, None

    layer_mode = str(text_cfg.get("layer_mode", "layer11"))
    text_cache_path = stage1_text_bag_cache_path(
        root, ticker_set, fold_id, layer_mode=layer_mode
    )
    if not text_cache_path.is_file():
        if _model_uses_text(cfg):
            raise FileNotFoundError(
                f"Fold-isolated Stage 1 FinBERT text-bag cache not found at {text_cache_path} "
                f"for multimodal model {cfg.model.name!r} (fold={fold_id}, layer_mode={layer_mode!r}). "
                "Run scripts/prepare_stage1_cache.py or set data.text.enabled=false."
            )
        return None, None, None, None, None

    text_cache = load_stage1_text_bag_cache(text_cache_path)
    text_calendar = pd.DatetimeIndex(pd.to_datetime(text_cache["calendar"])).normalize()
    if len(text_calendar) != len(calendar) or not text_calendar.equals(calendar):
        raise ValueError(
            f"Text-bag cache calendar at {text_cache_path} does not match panel cache calendar"
        )
    text_tickers = [str(t) for t in text_cache["tickers"].tolist()]
    if text_tickers != tickers:
        raise ValueError(
            f"Text-bag cache tickers {text_tickers[:5]}... do not match config {tickers[:5]}..."
        )
    if int(text_cache["fold_id"]) != fold_id:
        raise ValueError(
            f"Text-bag cache fold_id={text_cache['fold_id']} does not match fold={fold_id}"
        )
    cached_layer_mode = str(text_cache.get("layer_mode", layer_mode))
    if cached_layer_mode != layer_mode:
        raise ValueError(
            f"Text-bag cache layer_mode={cached_layer_mode!r} does not match config {layer_mode!r}"
        )

    bag_age_hours = text_cache.get("bag_age_hours")
    bag_is_offhours = text_cache.get("bag_is_offhours")
    if bag_age_hours is None or bag_is_offhours is None:
        with np.load(text_cache_path, allow_pickle=False) as npz:
            if bag_age_hours is None and "bag_age_hours" in npz.files:
                bag_age_hours = np.asarray(npz["bag_age_hours"], dtype=np.float32)
            if bag_is_offhours is None and "bag_is_offhours" in npz.files:
                bag_is_offhours = np.asarray(npz["bag_is_offhours"], dtype=np.float32)

    return (
        text_cache["bag_embs"],
        text_cache["bag_mask"],
        text_cache["msg_count"],
        bag_age_hours,
        bag_is_offhours,
    )


def build_stage1_panel_loaders(cfg: DictConfig) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Load precomputed Stage 1 FNSPID panel/text caches and build 4-stage DataLoaders."""
    root = Path(str(cfg.data.root))
    fold_id = int(cfg.data.get("fold", 3))
    if fold_id < 1 or fold_id > len(DEFAULT_FOLDS):
        raise ValueError(f"Unsupported Stage 1 fold {fold_id}; expected 1..{len(DEFAULT_FOLDS)}")
    lookback = int(cfg.data.lookback_T)
    horizon = int(cfg.data.horizon)
    embargo = int(cfg.data.get("embargo_bars", 14))
    ticker_set = str(cfg.train.get("ticker_set", "dev"))

    cache_path = stage1_panel_cache_path(root, ticker_set, fold_id)
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Stage 1 panel cache not found at {cache_path}. "
            "Prepare the FNSPID synchronized panel cache before running full Stage 1 training."
        )

    panel = load_stage1_panel_cache(cache_path)
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    cached_tickers = [str(t) for t in panel["tickers"].tolist()]

    tickers_map = cfg.data.get("tickers", {})
    raw_cfg_tickers = tickers_map.get(ticker_set) if tickers_map is not None else None
    tickers = [str(t) for t in raw_cfg_tickers] if raw_cfg_tickers is not None else []
    if not tickers and ticker_set.startswith("paper_clean"):
        raw_manifest = cfg.data.get("clean_universe_manifest", None)
        default_manifest_path = root / "cache" / f"{ticker_set}_universe.json"
        if raw_manifest is not None and str(raw_manifest).strip():
            candidate_manifest = Path(str(raw_manifest))
            if (
                ticker_set != "paper_clean"
                and candidate_manifest.name == "paper_clean_universe.json"
            ):
                manifest_path = default_manifest_path
            else:
                manifest_path = candidate_manifest
        else:
            manifest_path = default_manifest_path
        if manifest_path.is_file():
            loaded_manifest = load_clean_universe_manifest(manifest_path)
            tickers = [str(t) for t in loaded_manifest.get("tickers", [])]
            if not tickers:
                raise ValueError(
                    f"Clean universe manifest at {manifest_path} contains 0 tickers"
                )
        else:
            tickers = list(cached_tickers)
    elif raw_cfg_tickers is None:
        raise KeyError(f"Unknown ticker_set {ticker_set!r} in cfg.data.tickers")

    if cached_tickers != tickers:
        raise ValueError(f"Cached tickers {cached_tickers[:5]}... do not match config {tickers[:5]}...")
    endo_panel = panel["endo_panel"].astype(np.float32)
    exo_raw_panel = panel["exo_panel"].astype(np.float32)
    close_panel = panel["close_panel"].astype(np.float64)
    is_tradable_panel = panel["is_tradable_panel"].astype(bool)

    (
        bag_embs_panel,
        bag_mask_panel,
        msg_count_panel,
        bag_age_hours_panel,
        bag_is_offhours_panel,
    ) = _load_optional_text_bags(
        cfg,
        root=root,
        ticker_set=ticker_set,
        fold_id=fold_id,
        calendar=calendar,
        tickers=tickers,
    )

    text_cfg = cfg.data.get("text", {})
    use_indexed = bool(text_cfg.get("indexed", True))
    storage_dtype_raw = str(text_cfg.get("storage_dtype", "float16")).strip().lower()
    if storage_dtype_raw not in ("float16", "float32"):
        raise ValueError(
            f"Unsupported data.text.storage_dtype {storage_dtype_raw!r}; expected 'float16' or 'float32'"
        )
    storage_dtype = cast(Literal["float16", "float32"], storage_dtype_raw)

    text_bag_store: IndexedTextBagStore | None = None
    text_bag_mode: Literal["dense", "indexed"] = "indexed" if use_indexed else "dense"
    if use_indexed and bag_embs_panel is not None:
        assert bag_mask_panel is not None
        assert msg_count_panel is not None
        text_bag_store = IndexedTextBagStore.from_dense_arrays(
            bag_embs_panel,
            bag_mask_panel,
            msg_count_panel,
            bag_age_hours=bag_age_hours_panel,
            bag_is_offhours=bag_is_offhours_panel,
            storage_dtype=storage_dtype,
        )
        bag_embs_panel = None
        bag_mask_panel = None
        msg_count_panel = None
        bag_age_hours_panel = None
        bag_is_offhours_panel = None

    fw = stage1_walk_forward_splits(
        calendar,
        horizon=horizon,
        embargo=embargo,
        lookback=lookback,
        folds=(DEFAULT_FOLDS[fold_id - 1],),
    )[0]
    train_idx = _cap_sample_indices(fw.train_end_idx, cfg.train.get("max_train_windows"))
    val1_idx = _cap_sample_indices(fw.val1_end_idx, cfg.train.get("max_val_windows"))
    val2_idx = _cap_sample_indices(fw.val2_end_idx, cfg.train.get("max_val_windows"))
    test_idx = _cap_sample_indices(fw.test_end_idx, cfg.train.get("max_test_windows"))

    raw_exo_clip = cfg.data.get("exo_clip", 10.0)
    exo_clip = None if raw_exo_clip is None else float(raw_exo_clip)
    revin_vol_mode = str(cfg.data.get("revin_vol_mode", "window_std")).strip().lower()
    if revin_vol_mode not in (
        "window_std",
        "ewma",
        "gjr_ewma",
        "gjr_garch_frozen",
        "ewma_full",
        "pdv_asym",
    ):
        raise ValueError(
            f"Unsupported data.revin_vol_mode {revin_vol_mode!r}; "
            "expected 'window_std', 'ewma', 'gjr_ewma', 'gjr_garch_frozen', 'ewma_full', or 'pdv_asym'"
        )
    revin_ewma_span = int(cfg.data.get("revin_ewma_span", 20))
    zero_drift_denorm = bool(cfg.data.get("zero_drift_denorm", False))

    train_mask = np.zeros(len(calendar), dtype=bool)
    train_last = int(train_idx.max())
    train_mask[:train_last] = True
    exo_names = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    exo_scaled = (
        RobustExoScaler(clip_value=exo_clip)
        .fit(exo_raw_panel, exo_names, train_mask, is_tradable=is_tradable_panel)
        .transform(exo_raw_panel)
    )
    default_gjr = GJRParams(
        alpha_arch=float(cfg.data.get("gjr_alpha", 0.05)),
        gamma_lev=float(cfg.data.get("gjr_gamma", 0.08)),
        beta_garch=float(cfg.data.get("gjr_beta", 0.90)),
    )
    use_frozen_gjr_anchor = bool(cfg.data.get("use_frozen_gjr_anchor", False)) or (
        revin_vol_mode == "gjr_garch_frozen"
    )
    need_gjr_fit = (revin_vol_mode in ("gjr_ewma", "gjr_garch_frozen")) or use_frozen_gjr_anchor
    fit_gjr_params = bool(cfg.data.get("fit_gjr_params", True)) and need_gjr_fit
    sigma_train_per_ticker, gjr_params = fit_train_gjr_ewma_baselines(
        endo_panel,
        is_tradable_panel,
        train_mask,
        fit_gjr_params=fit_gjr_params,
        default_params=default_gjr,
    )

    quantiles = _resolve_quantiles(cfg)
    anchor_panel: FrozenGJRAnchorPanel | None = None
    if use_frozen_gjr_anchor:
        anchor_htqf_a = float(cfg.data.get("anchor_htqf_a", 4.0))
        anchor_panel = precompute_frozen_gjr_anchor_panel(
            endo_panel,
            is_tradable_panel,
            train_mask,
            horizon=horizon,
            quantiles=quantiles,
            htqf_a=anchor_htqf_a,
        )
        har_sigma_ref = anchor_panel.sigma_train_per_ticker
    else:
        har_sigma_ref = sigma_train_per_ticker

    har_mode_raw = str(cfg.data.get("har_mode", "raw_scaled")).strip().lower()
    if har_mode_raw not in ("raw_scaled", "stationary_log_ratio"):
        raise ValueError(
            f"Unsupported data.har_mode {har_mode_raw!r}; "
            "expected 'raw_scaled' or 'stationary_log_ratio'"
        )
    har_mode = cast(Literal["raw_scaled", "stationary_log_ratio"], har_mode_raw)
    if har_mode == "stationary_log_ratio":
        har_features_panel = compute_stationary_har_features_panel(
            endo_panel,
            is_tradable_panel,
        )
    else:
        har_features_panel = compute_har_range_vol_panel(
            endo_panel,
            is_tradable_panel,
            har_sigma_ref,
        )

    datasets = [
        SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo_panel,
            exo_panel=exo_scaled,
            close_panel=close_panel,
            is_tradable_panel=is_tradable_panel,
            sample_indices=split_idx,
            lookback=lookback,
            horizon=horizon,
            quantiles=quantiles,
            revin_vol_mode=cast(
                Literal[
                    "window_std",
                    "ewma",
                    "gjr_ewma",
                    "gjr_garch_frozen",
                    "ewma_full",
                    "pdv_asym",
                ],
                revin_vol_mode,
            ),
            revin_ewma_span=revin_ewma_span,
            zero_drift_denorm=zero_drift_denorm,
            sigma_train_per_ticker=sigma_train_per_ticker,
            gjr_params=gjr_params,
            anchor_panel=anchor_panel,
            har_features_panel=har_features_panel,
            har_mode=har_mode,
            bag_embs_panel=bag_embs_panel,
            bag_mask_panel=bag_mask_panel,
            msg_count_panel=msg_count_panel,
            text_bag_mode=text_bag_mode,
            text_bag_store=text_bag_store,
        )
        for split_idx in (train_idx, val1_idx, val2_idx, test_idx)
    ]

    device = _resolve_device(str(cfg.train.device))
    pin_memory = device.type == "cuda"
    batch_size = int(cfg.train.batch_size)
    num_workers = int(cfg.train.num_workers)
    return (
        make_panel_loader(datasets[0], batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory),
        make_panel_loader(datasets[1], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
        make_panel_loader(datasets[2], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
        make_panel_loader(datasets[3], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
    )


def _resolve_summary_target(
    cfg: DictConfig,
    *,
    run_id: str | None,
    runs_dir: Path | str | None,
) -> tuple[str, Path]:
    if run_id is not None:
        resolved_run_id = str(run_id)
    else:
        exp_cfg = cfg.get("experiment", {})
        cfg_run_id = exp_cfg.get("run_id") if exp_cfg is not None else None
        resolved_run_id = (
            str(cfg_run_id)
            if cfg_run_id
            else str(exp_cfg.get("name", "stage1_run") if exp_cfg is not None else "stage1_run")
        )
    clean_run_id = resolved_run_id.strip()
    if (
        not clean_run_id
        or "/" in clean_run_id
        or "\\" in clean_run_id
        or clean_run_id in {".", ".."}
    ):
        raise ValueError(
            f"Invalid run_id {resolved_run_id!r}; expected a single non-empty directory name"
        )

    if runs_dir is not None:
        resolved_runs_dir = Path(runs_dir)
    else:
        paths_cfg = cfg.get("paths", {})
        raw_runs_dir = (
            paths_cfg.get("runs_dir", "artifacts/runs")
            if paths_cfg is not None
            else "artifacts/runs"
        )
        resolved_runs_dir = Path(str(raw_runs_dir))

    return clean_run_id, resolved_runs_dir


def _has_non_finite_metric(metrics: dict[str, float]) -> bool:
    _, has_non_finite = sanitize_flat_metrics(metrics)
    return has_non_finite


def _exception_indicates_nan(exc: BaseException) -> bool:
    if isinstance(exc, FloatingPointError):
        return True
    msg = str(exc).lower()
    if "non-finite" in msg or "nonfinite" in msg:
        return True
    tokens = set(re.findall(r"[a-z0-9_]+", msg))
    return bool(tokens & {"nan", "inf"})


def _build_stage1_optimizer(
    cfg: DictConfig,
    model: torch.nn.Module,
    text_encoder: TextEncoder | None,
) -> tuple[torch.optim.AdamW, int]:
    """Build AdamW with decoupled param groups for backbone, direct/residual heads, and text_encoder."""
    base_lr = float(cfg.train.lr)
    base_wd = float(cfg.train.weight_decay)
    head_lr_mult = float(cfg.train.get("head_lr_mult", 0.15))
    text_lr_mult = float(cfg.train.get("text_lr_mult", 0.5))
    text_wd = float(cfg.train.get("text_weight_decay", 0.01))

    loss_cfg = cfg.model.get("loss", {}) if cfg.get("model") is not None else {}
    loss_kind = str(loss_cfg.get("kind", "quantile_huber")).strip().lower()

    core_backbone: torch.nn.Module = (
        model.backbone
        if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
        else model
    )
    head_param_ids: set[int] = set()
    if isinstance(core_backbone, TimeXerQR) and core_backbone.head_type in (
        "lowrank_resmoe",
        "multiscale_lowrank_resmoe",
        "iqf_resmoe",
        "htqf_residual",
    ):
        for submod in (
            core_backbone.lowrank_head,
            core_backbone.multiscale_lowrank_head,
            core_backbone.iqf_head,
            core_backbone.htqf_head,
            core_backbone.enc_pool_proj,
        ):
            if submod is not None:
                for p in submod.parameters():
                    if p.requires_grad:
                        head_param_ids.add(id(p))
        if (
            isinstance(core_backbone.scale_emb, torch.nn.Parameter)
            and core_backbone.scale_emb.requires_grad
        ):
            head_param_ids.add(id(core_backbone.scale_emb))
    elif loss_kind in ("crps_norm", "crps_winkler", "qwcrps_es"):
        candidate_head_mods: list[torch.nn.Module | None] = [
            getattr(core_backbone, "direct_head", None),
            getattr(core_backbone, "horizon_scale_head", None),
            getattr(core_backbone, "neural_horizon_scale_head", None),
        ]
        if isinstance(core_backbone, TimeXerQR) and core_backbone.head_type in (
            "linear",
            "multiscale_linear",
        ):
            candidate_head_mods.extend(
                [
                    core_backbone.head,
                    core_backbone.multiscale_linear_head,
                    core_backbone.linear_har_proj,
                ]
            )
        for head_mod in candidate_head_mods:
            if head_mod is not None:
                for p in head_mod.parameters():
                    if p.requires_grad:
                        head_param_ids.add(id(p))

    fusion_param_ids: set[int] = set()
    if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper)):
        fusion_attrs: tuple[str, ...] = (
            ("text_proj", "temporal_pool", "recency_decay_raw", "text_head", "weight_text")
            if isinstance(model, TimeMMDLateFusionWrapper)
            else (
                "text_in_proj",
                "cross_attn",
                "attn_norm",
                "proj_a",
                "proj_b",
                "msgca_gate",
                "text_aux_head",
            )
        )
        for attr in fusion_attrs:
            submod = getattr(model, attr, None)
            if isinstance(submod, torch.nn.Parameter):
                if submod.requires_grad:
                    fusion_param_ids.add(id(submod))
            elif isinstance(submod, torch.nn.Module):
                for p in submod.parameters():
                    if p.requires_grad:
                        fusion_param_ids.add(id(p))
        for scale_attr in ("horizon_scale_head", "neural_horizon_scale_head"):
            scale_head = getattr(core_backbone, scale_attr, None)
            if isinstance(scale_head, torch.nn.Module):
                for news_attr in ("news_scale_mlp", "alpha_news"):
                    news_sub = getattr(scale_head, news_attr, None)
                    if isinstance(news_sub, torch.nn.Parameter):
                        if news_sub.requires_grad:
                            fusion_param_ids.add(id(news_sub))
                    elif isinstance(news_sub, torch.nn.Module):
                        for p in news_sub.parameters():
                            if p.requires_grad:
                                fusion_param_ids.add(id(p))

    head_param_ids.difference_update(fusion_param_ids)

    model_trainable = [p for p in model.parameters() if p.requires_grad]
    fusion_params = [p for p in model_trainable if id(p) in fusion_param_ids]
    non_fusion_trainable = [p for p in model_trainable if id(p) not in fusion_param_ids]
    param_groups: list[dict[str, Any]] = []
    if head_param_ids and head_lr_mult != 1.0:
        backbone_params = [p for p in non_fusion_trainable if id(p) not in head_param_ids]
        head_params = [p for p in non_fusion_trainable if id(p) in head_param_ids]
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": base_lr, "weight_decay": base_wd}
            )
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": base_lr * head_lr_mult,
                    "weight_decay": base_wd,
                }
            )
    else:
        if non_fusion_trainable:
            param_groups.append(
                {"params": non_fusion_trainable, "lr": base_lr, "weight_decay": base_wd}
            )
    if fusion_params:
        param_groups.append(
            {"params": fusion_params, "lr": base_lr, "weight_decay": text_wd}
        )

    text_trainable: list[torch.nn.Parameter] = []
    if text_encoder is not None:
        text_trainable = [p for p in text_encoder.parameters() if p.requires_grad]
        if text_trainable:
            param_groups.append(
                {
                    "params": text_trainable,
                    "lr": base_lr * text_lr_mult,
                    "weight_decay": text_wd,
                }
            )

    seen_ids: set[int] = set()
    for group in param_groups:
        for p in group["params"]:
            assert id(p) not in seen_ids, "Duplicate parameter in optimizer param_groups"
            seen_ids.add(id(p))
    expected_total = sum(p.numel() for p in model_trainable) + sum(
        p.numel() for p in text_trainable
    )
    n_params = sum(p.numel() for group in param_groups for p in group["params"])
    assert n_params == expected_total, (
        f"Optimizer n_params={n_params} != total trainable params={expected_total}"
    )
    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=base_wd)
    return optimizer, n_params


def _build_stage1_scheduler(
    cfg: DictConfig,
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build optional epoch-level linear-warmup + cosine-annealing LR scheduler."""
    sched_cfg = cfg.train.get("scheduler", {})
    if sched_cfg is None:
        sched_cfg = {}
    kind = str(sched_cfg.get("kind", "none")).strip().lower()
    if kind in ("none", "constant", ""):
        return None
    if kind != "cosine":
        raise ValueError(f"Unsupported train.scheduler.kind {kind!r}; expected 'none' or 'cosine'")

    total_epochs = int(cfg.train.epochs)
    warmup_epochs = max(0, int(sched_cfg.get("warmup_epochs", 2)))
    min_lr_ratio = float(sched_cfg.get("min_lr_ratio", 0.05))
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"train.scheduler.min_lr_ratio must lie in [0, 1], got {min_lr_ratio}")

    if total_epochs <= 1:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _epoch: 1.0)

    eff_warmup = min(warmup_epochs, total_epochs - 1)
    decay_steps = max(total_epochs - 1 - eff_warmup, 1)

    def _lr_lambda(epoch_idx: int) -> float:
        if eff_warmup > 0 and epoch_idx < eff_warmup:
            return float(epoch_idx + 1) / float(eff_warmup + 1)
        progress = min(1.0, max(0.0, float(epoch_idx - eff_warmup) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _build_prediction_payload(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    payload: dict[str, torch.Tensor] = {
        "preds": tensors["preds"],
        "targets": tensors["targets"],
        "valid_mask": tensors["valid_mask"],
    }
    if "sigma" in tensors:
        payload["sigma"] = tensors["sigma"]
    if "sigma_panel" in tensors:
        payload["sigma_panel"] = tensors["sigma_panel"]
    if "msg_vol" in tensors:
        payload["msg_vol"] = tensors["msg_vol"]
    return payload


def _resolve_loader_tickers(loader: DataLoader, cfg: DictConfig, n_tickers: int) -> list[str] | None:
    ds: Any = getattr(loader, "dataset", None)
    while ds is not None:
        raw_tickers = getattr(ds, "tickers", None)
        if raw_tickers is not None and len(raw_tickers) == n_tickers:
            return [str(t) for t in raw_tickers]
        ds = getattr(ds, "dataset", getattr(ds, "base", None))

    data_cfg = cfg.get("data", {})
    tickers_map = data_cfg.get("tickers", {}) if data_cfg is not None else {}
    ticker_set = str(cfg.train.get("ticker_set", "dev"))
    cfg_tickers = tickers_map.get(ticker_set) if tickers_map is not None else None
    if cfg_tickers is not None and len(cfg_tickers) == n_tickers:
        return [str(t) for t in cfg_tickers]
    return None


def _clone_cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Compute arithmetic mean across floating-point tensors while preserving #1 non-float buffers."""
    if len(state_dicts) < 1:
        raise ValueError("state_dicts must contain at least 1 state dict")
    best_sd = state_dicts[0]
    if len(state_dicts) == 1:
        return {k: v.clone() for k, v in best_sd.items()}
    averaged: dict[str, torch.Tensor] = {}
    inv_k = 1.0 / float(len(state_dicts))
    for key, ref_tensor in best_sd.items():
        if torch.is_floating_point(ref_tensor):
            acc = torch.zeros_like(ref_tensor, dtype=torch.float64)
            for sd in state_dicts:
                acc.add_(sd[key].to(dtype=torch.float64))
            averaged[key] = (acc * inv_k).to(dtype=ref_tensor.dtype)
        else:
            averaged[key] = ref_tensor.clone()
    return averaged


def _extract_head_diagnostics(model: torch.nn.Module) -> dict[str, float]:
    core = (
        model.backbone
        if isinstance(model, (TimeMMDLateFusionWrapper, MSGCACrossModalFusionWrapper))
        else model
    )
    if not isinstance(core, TimeXerQR):
        return {}
    out: dict[str, float] = {}
    for diag_key, diag_val in core.get_head_diagnostics().items():
        f_val = float(diag_val)
        if math.isfinite(f_val):
            out[str(diag_key)] = f_val
    return out


def _extract_fusion_diagnostics(model: torch.nn.Module) -> dict[str, float]:
    diag_fn = getattr(model, "get_fusion_diagnostics", None)
    if callable(diag_fn):
        raw_diag = diag_fn()
        if isinstance(raw_diag, Mapping):
            return {
                str(diag_key): float(diag_val)
                for diag_key, diag_val in raw_diag.items()
                if math.isfinite(float(diag_val))
            }
    if isinstance(model, TimeMMDLateFusionWrapper):
        return {
            "timemmd_weight_num_mean": float(model.weight_num.detach().float().mean().item()),
            "timemmd_weight_text_mean": float(model.weight_text.detach().float().mean().item()),
        }
    return {}


def _extract_hawkes_text_diagnostics(text_encoder: TextEncoder | None) -> dict[str, float]:
    if text_encoder is None:
        return {}
    if hasattr(text_encoder, "get_text_diagnostics"):
        raw_diag = text_encoder.get_text_diagnostics()
        if isinstance(raw_diag, Mapping):
            return {
                str(diag_key): float(diag_val)
                for diag_key, diag_val in raw_diag.items()
                if math.isfinite(float(diag_val))
            }
    out: dict[str, float] = {}
    alpha_age = getattr(text_encoder, "alpha_age", None)
    if isinstance(alpha_age, torch.Tensor):
        out["text_hawkes_alpha"] = float(
            torch.nn.functional.softplus(alpha_age.detach()).item()
        )
    beta_carryover = getattr(text_encoder, "beta_carryover", None)
    if isinstance(beta_carryover, torch.Tensor):
        out["text_hawkes_beta_carryover"] = float(beta_carryover.detach().item())
    beta_offhours = getattr(text_encoder, "beta_offhours", None)
    if isinstance(beta_offhours, torch.Tensor):
        out["text_hawkes_beta_offhours"] = float(beta_offhours.detach().item())
    return out


def run_stage1_training(
    cfg: DictConfig,
    train_loader: DataLoader,
    val1_loader: DataLoader,
    val2_loader: DataLoader,
    test_loader: DataLoader,
    *,
    device: torch.device | None = None,
    run_id: str | None = None,
    runs_dir: Path | str | None = None,
    text_bag_store: IndexedTextBagStore | None = None,
) -> dict[str, float]:
    """Execute full Stage 1 Train -> Val-1 selection -> Val-2/Test CQR+ACI calibration."""
    resolved_run_id, resolved_runs_dir = _resolve_summary_target(
        cfg, run_id=run_id, runs_dir=runs_dir
    )
    last_metrics: dict[str, float] = {}
    nan_detected = False

    try:
        set_seed(int(cfg.train.seed))
        resolved_device = device if device is not None else _resolve_device(str(cfg.train.device))
        log_torch_device(resolved_device, role="train")

        quantiles = _resolve_quantiles(cfg)
        cal_cfg = cfg.train.get("calibration", {})
        cal_mode = str(cal_cfg.get("mode", "asymmetric_cqr_aci")).strip().lower()
        if cal_mode not in CALIBRATION_MODES:
            raise ValueError(
                f"Unsupported train.calibration.mode {cal_mode!r}; expected one of {sorted(CALIBRATION_MODES)}"
            )
        score_scale_mode_raw = str(cal_cfg.get("score_scale_mode", "none")).strip().lower()
        if score_scale_mode_raw not in ("none", "spread", "sigma"):
            raise ValueError(
                f"Unsupported train.calibration.score_scale_mode {score_scale_mode_raw!r}; "
                "expected 'none', 'spread', or 'sigma'"
            )
        tail_mode_raw = str(cal_cfg.get("tail_mode", "flat")).strip().lower()
        if tail_mode_raw not in _TAIL_SHIFT_MODES:
            raise ValueError(
                f"Unsupported train.calibration.tail_mode {tail_mode_raw!r}; "
                f"expected one of {sorted(_TAIL_SHIFT_MODES)}"
            )
        alpha = float(cal_cfg.get("alpha", 0.10))
        gamma = float(cal_cfg.get("gamma", 0.005))
        window_size = int(cal_cfg.get("window_size", 250))
        scale_gamma_by_horizon = bool(cal_cfg.get("scale_gamma_by_horizon", True))

        data_cfg = cfg.get("data", {})
        use_frozen_gjr_anchor = (
            bool(data_cfg.get("use_frozen_gjr_anchor", True))
            if data_cfg is not None
            else True
        )

        model = build_model(cfg).to(resolved_device)
        text_encoder = build_text_encoder(cfg)
        if text_encoder is not None:
            text_encoder = text_encoder.to(resolved_device)
        criterion = build_stage1_loss(cfg)

        optimizer, n_params = _build_stage1_optimizer(cfg, model, text_encoder)
        scheduler = _build_stage1_scheduler(cfg, optimizer)
        log.info("Stage 1 model=%s parameters=%d device=%s", cfg.model.name, n_params, resolved_device)
        log_cuda_memory("after model.to")

        out_dir = Path(str(cfg.paths.output_dir))
        ckpt_dir = Path(str(cfg.paths.checkpoint_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best.pt"

        val_metric_name = str(cfg.train.get("val_metric", "crps")).lower()
        patience = int(cfg.train.get("patience", 5))
        eval_every = max(1, int(cfg.train.get("eval_every", 1)))
        grad_clip = float(cfg.train.get("grad_clip", 1.0))
        raw_recency = cfg.train.get("recency_halflife_days", None)
        recency_halflife_days: float | None = (
            None if raw_recency is None else float(raw_recency)
        )
        if recency_halflife_days is not None and (
            not math.isfinite(recency_halflife_days) or recency_halflife_days < 0.0
        ):
            raise ValueError(
                f"train.recency_halflife_days must be null or >= 0, got {raw_recency!r}"
            )
        raw_swa_k = cfg.train.get("swa_last_k", 0)
        swa_last_k = 0 if raw_swa_k is None else int(raw_swa_k)
        if swa_last_k < 0:
            raise ValueError(f"train.swa_last_k must be >= 0, got {raw_swa_k!r}")

        is_anchor_residual_head = isinstance(model, TimeXerQR) and model.head_type in (
            "htqf_residual",
            "iqf_resmoe",
            "lowrank_resmoe",
            "multiscale_lowrank_resmoe",
        )
        raw_allow_ep0 = cfg.train.get("allow_epoch0_checkpoint", None)
        allow_epoch0_checkpoint = (
            is_anchor_residual_head if raw_allow_ep0 is None else bool(raw_allow_ep0)
        )
        lambda_text_aux = _resolve_multimodal_knob(cfg, "lambda_text_aux", 0.0)
        ogm_alpha = _resolve_multimodal_knob(cfg, "ogm_alpha", 0.0)
        ogm_ge_std = _resolve_multimodal_knob(cfg, "ogm_ge_std", 0.0)
        ogm_k_min = _resolve_multimodal_knob(cfg, "ogm_k_min", default=0.5)
        best_val = float("inf")
        best_epoch = 0
        epochs_trained = 0
        step0_backbone_grad_norm = 0.0
        step0_text_grad_norm = 0.0
        step0_direct_head_grad_norm = 0.0
        last_ogm_k_ts_mean: float | None = None
        last_ogm_rho_excess_mean: float | None = None
        last_loss_text_aux_mean: float | None = None
        patience_left = patience
        top_k_states: list[
            tuple[float, int, dict[str, torch.Tensor], dict[str, torch.Tensor] | None]
        ] = []

        def _record_swa_candidate(score: float, ep_num: int) -> None:
            if swa_last_k < 2 or not math.isfinite(score):
                return
            model_sd = _clone_cpu_state_dict(model)
            text_sd = _clone_cpu_state_dict(text_encoder) if text_encoder is not None else None
            top_k_states.append((float(score), int(ep_num), model_sd, text_sd))
            top_k_states.sort(key=lambda item: (item[0], item[1]))
            if len(top_k_states) > swa_last_k:
                del top_k_states[swa_last_k:]

        mlflow_cfg = cfg.train.get("mlflow", {})
        mlflow_enabled = bool(mlflow_cfg.get("enabled", False))
        if mlflow_enabled:
            mlflow.set_tracking_uri(str(mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")))
            mlflow.set_experiment(str(mlflow_cfg.get("experiment_name", "decision-forecast")))

        with (
            mlflow.start_run(run_name=str(cfg.experiment.name), nested=False)
            if mlflow_enabled
            else _nullcontext()
        ):
            if mlflow_enabled:
                log_cfg_params(cfg)
                mlflow.log_param("device", str(resolved_device))
                mlflow.log_param("n_params", n_params)
                mlflow.log_param("val_metric", val_metric_name)

            val1_epoch0 = evaluate_stage1_panel(
                model,
                text_encoder,
                val1_loader,
                criterion,
                resolved_device,
                quantiles=quantiles,
                alpha=alpha,
                return_tensors=False,
                text_bag_store=text_bag_store,
                use_frozen_gjr_anchor=use_frozen_gjr_anchor,
            )
            if _has_non_finite_metric(val1_epoch0):
                nan_detected = True
            if val_metric_name not in val1_epoch0:
                raise KeyError(
                    f"val_metric={val_metric_name!r} missing from Val-1 metrics {sorted(val1_epoch0)}"
                )
            epoch_0_val1_crps = float(val1_epoch0["crps"])
            epoch_0_val1_crps_norm = float(val1_epoch0["crps_norm"])
            last_metrics["epoch_0_val1_crps"] = epoch_0_val1_crps
            last_metrics["epoch_0_val1_crps_norm"] = epoch_0_val1_crps_norm
            if allow_epoch0_checkpoint:
                best_val = float(val1_epoch0[val_metric_name])
                best_epoch = 0
                _save_stage1_checkpoint(best_path, model, text_encoder)
                if not _has_non_finite_metric(val1_epoch0):
                    _record_swa_candidate(best_val, 0)
            last_metrics.update(_extract_head_diagnostics(model))
            last_metrics.update(_extract_fusion_diagnostics(model))
            last_metrics.update(_extract_hawkes_text_diagnostics(text_encoder))
            log.info(
                "Epoch 0 — val1_%s=%.5f val1_crps=%.5f val1_crps_norm=%.5f (allow_epoch0_checkpoint=%s)",
                val_metric_name,
                float(val1_epoch0[val_metric_name]),
                epoch_0_val1_crps,
                epoch_0_val1_crps_norm,
                allow_epoch0_checkpoint,
            )
            if mlflow_enabled:
                mlflow.log_metrics(
                    {f"val1_{k}": v for k, v in val1_epoch0.items()},
                    step=0,
                )

            for epoch in range(1, int(cfg.train.epochs) + 1):
                train_stats = train_stage1_epoch(
                    model,
                    text_encoder,
                    train_loader,
                    optimizer,
                    criterion,
                    resolved_device,
                    grad_clip=grad_clip,
                    text_bag_store=text_bag_store,
                    recency_halflife_days=recency_halflife_days,
                    use_frozen_gjr_anchor=use_frozen_gjr_anchor,
                    lambda_text_aux=lambda_text_aux,
                    ogm_alpha=ogm_alpha,
                    ogm_ge_std=ogm_ge_std,
                    ogm_k_min=ogm_k_min,
                )
                epochs_trained = epoch
                if epoch == 1:
                    step0_backbone_grad_norm = float(
                        train_stats.get("grad_norm_backbone_step0", 0.0)
                    )
                    step0_text_grad_norm = float(
                        train_stats.get("grad_norm_text_step0", 0.0)
                    )
                    step0_direct_head_grad_norm = float(
                        train_stats.get("grad_norm_direct_head_step0", 0.0)
                    )
                if "ogm_k_ts_mean" in train_stats:
                    last_ogm_k_ts_mean = float(train_stats["ogm_k_ts_mean"])
                if "ogm_rho_excess_mean" in train_stats:
                    last_ogm_rho_excess_mean = float(train_stats["ogm_rho_excess_mean"])
                if "loss_text_aux_mean" in train_stats:
                    last_loss_text_aux_mean = float(train_stats["loss_text_aux_mean"])
                if scheduler is not None:
                    scheduler.step()
                if _has_non_finite_metric(train_stats):
                    nan_detected = True
                last_metrics["epoch"] = float(epoch)
                last_metrics.update({f"train_{k}": float(v) for k, v in train_stats.items()})
                last_metrics.update(_extract_fusion_diagnostics(model))
                last_metrics.update(_extract_hawkes_text_diagnostics(text_encoder))
                if epoch % eval_every != 0:
                    continue

                val1_metrics = evaluate_stage1_panel(
                    model,
                    text_encoder,
                    val1_loader,
                    criterion,
                    resolved_device,
                    quantiles=quantiles,
                    alpha=alpha,
                    return_tensors=False,
                    text_bag_store=text_bag_store,
                    use_frozen_gjr_anchor=use_frozen_gjr_anchor,
                )
                if _has_non_finite_metric(val1_metrics):
                    nan_detected = True
                last_metrics.update({f"val1_{k}": float(v) for k, v in val1_metrics.items()})
                last_metrics.update(_extract_head_diagnostics(model))
                last_metrics.update(_extract_fusion_diagnostics(model))
                last_metrics.update(_extract_hawkes_text_diagnostics(text_encoder))
                if val_metric_name not in val1_metrics:
                    raise KeyError(
                        f"val_metric={val_metric_name!r} missing from Val-1 metrics {sorted(val1_metrics)}"
                    )
                current_val = float(val1_metrics[val_metric_name])
                if not _has_non_finite_metric(val1_metrics):
                    _record_swa_candidate(current_val, epoch)
                log.info(
                    "Epoch %d — train_loss=%.5f val1_%s=%.5f val1_crps=%.5f val1_winkler=%.5f val1_fz0=%.5f",
                    epoch,
                    train_stats["loss"],
                    val_metric_name,
                    current_val,
                    val1_metrics["crps"],
                    val1_metrics["winkler"],
                    val1_metrics["fz0"],
                )
                if mlflow_enabled:
                    mlflow_row = {f"train_{k}": v for k, v in train_stats.items()}
                    mlflow_row.update({f"val1_{k}": v for k, v in val1_metrics.items()})
                    mlflow.log_metrics(mlflow_row, step=epoch)

                if current_val < best_val:
                    best_val = current_val
                    best_epoch = epoch
                    patience_left = patience
                    _save_stage1_checkpoint(best_path, model, text_encoder)
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        log.info("Early stopping at epoch %d", epoch)
                        break

            if best_path.exists():
                _load_stage1_checkpoint(best_path, model, text_encoder, resolved_device)

            swa_n_averaged = 0
            val1_final: dict[str, float] | None = None
            if swa_last_k >= 2 and len(top_k_states) >= 2:
                top_k_states.sort(key=lambda item: (item[0], item[1]))
                avg_model_sd = _average_state_dicts([entry[2] for entry in top_k_states])
                model.load_state_dict(
                    {k: v.to(resolved_device) for k, v in avg_model_sd.items()}
                )
                if text_encoder is not None:
                    text_sds = [entry[3] for entry in top_k_states if entry[3] is not None]
                    if len(text_sds) == len(top_k_states):
                        avg_text_sd = _average_state_dicts(text_sds)
                        text_encoder.load_state_dict(
                            {k: v.to(resolved_device) for k, v in avg_text_sd.items()}
                        )
                val1_swa = evaluate_stage1_panel(
                    model,
                    text_encoder,
                    val1_loader,
                    criterion,
                    resolved_device,
                    quantiles=quantiles,
                    alpha=alpha,
                    return_tensors=False,
                    text_bag_store=text_bag_store,
                    use_frozen_gjr_anchor=use_frozen_gjr_anchor,
                )
                if not _has_non_finite_metric(val1_swa):
                    _save_stage1_checkpoint(best_path, model, text_encoder)
                    val1_final = val1_swa
                    swa_n_averaged = len(top_k_states)
                    last_metrics.update({f"val1_{k}": float(v) for k, v in val1_final.items()})
                    last_metrics["swa_n_averaged"] = float(swa_n_averaged)
                    log.info(
                        "Applied top-%d checkpoint SWA across epochs %s -> val1_%s=%.5f",
                        swa_n_averaged,
                        [entry[1] for entry in top_k_states],
                        val_metric_name,
                        float(val1_final[val_metric_name]),
                    )
                else:
                    log.warning(
                        "SWA Val-1 metrics contained non-finite values; reverting to single best checkpoint"
                    )
                    if best_path.exists():
                        _load_stage1_checkpoint(best_path, model, text_encoder, resolved_device)

            if val1_final is None:
                val1_final = evaluate_stage1_panel(
                    model,
                    text_encoder,
                    val1_loader,
                    criterion,
                    resolved_device,
                    quantiles=quantiles,
                    alpha=alpha,
                    return_tensors=False,
                    text_bag_store=text_bag_store,
                    use_frozen_gjr_anchor=use_frozen_gjr_anchor,
                )
            _, val2_tensors = evaluate_stage1_panel(
                model,
                text_encoder,
                val2_loader,
                criterion,
                resolved_device,
                quantiles=quantiles,
                alpha=alpha,
                return_tensors=True,
                text_bag_store=text_bag_store,
                use_frozen_gjr_anchor=use_frozen_gjr_anchor,
            )
            test_raw_metrics, test_tensors = evaluate_stage1_panel(
                model,
                text_encoder,
                test_loader,
                criterion,
                resolved_device,
                quantiles=quantiles,
                alpha=alpha,
                return_tensors=True,
                text_bag_store=text_bag_store,
                use_frozen_gjr_anchor=use_frozen_gjr_anchor,
            )

            cal_res, cal_metrics = _calibrate_and_score_test(
                val2_tensors,
                test_tensors,
                quantiles=quantiles,
                alpha=alpha,
                gamma=gamma,
                window_size=window_size,
                calibration_mode=cal_mode,
                scale_gamma_by_horizon=scale_gamma_by_horizon,
                score_scale_mode=score_scale_mode_raw,
                tail_mode=tail_mode_raw,
            )

            torch.save(_build_prediction_payload(val2_tensors), out_dir / "val2_predictions.pt")
            torch.save(_build_prediction_payload(test_tensors), out_dir / "test_predictions.pt")
            torch.save(
                {
                    "quantiles_cal": torch.from_numpy(cal_res.quantiles_cal)
                    if cal_res.quantiles_cal is not None
                    else None,
                    "lower_cal": torch.from_numpy(cal_res.lower_cal),
                    "upper_cal": torch.from_numpy(cal_res.upper_cal),
                    "es_cal": torch.from_numpy(cal_res.es_cal) if cal_res.es_cal is not None else None,
                },
                out_dir / "calibrated_predictions.pt",
            )

            combined: dict[str, float] = {
                **{f"val1_{k}": float(v) for k, v in val1_final.items()},
                **{f"test_raw_{k}": float(v) for k, v in test_raw_metrics.items()},
                **cal_metrics,
                "best_epoch": float(best_epoch),
                "epochs_trained": float(epochs_trained),
                "epoch_0_val1_crps": epoch_0_val1_crps,
                "epoch_0_val1_crps_norm": epoch_0_val1_crps_norm,
                "grad_norm_backbone_step0": step0_backbone_grad_norm,
                "grad_norm_text_step0": step0_text_grad_norm,
                "grad_norm_direct_head_step0": step0_direct_head_grad_norm,
            }
            if last_ogm_k_ts_mean is not None:
                combined["ogm_k_ts_mean"] = last_ogm_k_ts_mean
            if last_ogm_rho_excess_mean is not None:
                combined["ogm_rho_excess_mean"] = last_ogm_rho_excess_mean
            if last_loss_text_aux_mean is not None:
                combined["loss_text_aux_mean"] = last_loss_text_aux_mean

            combined.update(_extract_head_diagnostics(model))
            combined.update(_extract_fusion_diagnostics(model))

            if swa_n_averaged >= 2:
                combined["swa_n_averaged"] = float(swa_n_averaged)

            combined.update(_extract_hawkes_text_diagnostics(text_encoder))

            gate_fn = getattr(model, "get_text_gate_values", None)
            if callable(gate_fn):
                gate_vals = gate_fn()
                if isinstance(gate_vals, Mapping) and gate_vals:
                    for gate_key, gate_val in gate_vals.items():
                        combined[f"text_gate_{gate_key}"] = float(gate_val)

            valid_mask_test = test_tensors["valid_mask"]
            n_tickers = int(valid_mask_test.size(1))
            active_mask = valid_mask_test.sum(dim=0) >= 2
            n_active_tickers = int(active_mask.sum().item())
            combined["n_active_tickers"] = float(n_active_tickers)
            if n_active_tickers < n_tickers:
                ticker_names = _resolve_loader_tickers(test_loader, cfg, n_tickers)
                inactive_labels = [
                    ticker_names[k] if ticker_names is not None else f"idx={k}"
                    for k in range(n_tickers)
                    if not bool(active_mask[k].item())
                ]
                log.warning(
                    "Stage 1 Test split has %d/%d active tickers (>=2 valid bars); inactive tickers: %s",
                    n_active_tickers,
                    n_tickers,
                    ", ".join(inactive_labels),
                )

            if _has_non_finite_metric(combined):
                nan_detected = True
            last_metrics = dict(combined)

            metrics_path = out_dir / "metrics.json"
            metrics_payload: dict[str, Any] = {
                "model": str(cfg.model.name),
                "variant": str(cfg.model.get("variant", cfg.model.name)),
                "calibration_mode": cal_mode,
                "calibration_score_scale_mode": score_scale_mode_raw,
                "calibration_tail_mode": tail_mode_raw,
                "horizon": int(cfg.data.horizon),
                "seed": int(cfg.train.seed),
                "val_metric": val_metric_name,
                **combined,
            }
            metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
            OmegaConf.save(cfg, out_dir / "config_resolved.yaml")

            summary_path = write_run_summary(
                resolved_run_id,
                combined,
                status="ok",
                nan_detected=nan_detected,
                runs_dir=resolved_runs_dir,
            )
            log.info("Wrote deterministic run summary to %s", summary_path)

            if mlflow_enabled:
                mlflow.log_metrics(combined)
                mlflow.log_artifact(str(metrics_path))

            return combined
    except BaseException as exc:
        exc_status = classify_exception_status(exc)
        exc_nan = (
            nan_detected
            or _exception_indicates_nan(exc)
            or _has_non_finite_metric(last_metrics)
        )
        write_run_summary(
            resolved_run_id,
            last_metrics,
            status=exc_status,
            nan_detected=exc_nan,
            runs_dir=resolved_runs_dir,
        )
        raise


def run_training(cfg: DictConfig) -> dict[str, float]:
    """Build Stage 1 panel loaders from config and run full Stage 1 training."""
    train_loader, val1_loader, val2_loader, test_loader = build_stage1_panel_loaders(cfg)
    return run_stage1_training(cfg, train_loader, val1_loader, val2_loader, test_loader)


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> Literal[False]:
        return False


def _run_cli(cfg: DictConfig) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    log.info("Resolved Stage 1 experiment: %s", cfg.experiment.name)
    run_training(cfg)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    _run_cli(cfg)


if __name__ == "__main__":
    if sys.version_info >= (3, 14):
        config_dir = str(Path(__file__).resolve().parents[2] / "configs")
        with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = hydra.compose(config_name="config", overrides=sys.argv[1:])
        _run_cli(cfg)
    else:
        main()
