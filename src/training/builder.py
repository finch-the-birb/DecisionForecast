"""Dynamic registry-driven Stage 1 model, loss, optimizer, and scheduler builders."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from src.models.quantile_losses import STAGE1_QUANTILES, ScaleNormalizedCRPSWinklerLoss, ScaleNormalizedTrapezoidalCRPSLoss, _validate_quantiles  # isort: skip
from src.stage1 import Stage1Forecaster, TextBagAggregatorProtocol, TSBackboneProtocol, get_backbone_cls, get_fusion_cls, get_head_cls, get_scale_head_cls, get_text_aggregator_cls, validate_stage1_norm_scope  # isort: skip
from src.stage1.contagion import CrossAssetContagionBlock  # isort: skip

_FUSION_TRAIN_ONLY_KEYS: frozenset[str] = frozenset({"name", "lambda_text_aux", "ogm_alpha", "ogm_k_min", "ogm_ge_std"})


def cfg_section_to_dict(section: Any) -> dict[str, Any]:
    """Convert an OmegaConf DictConfig or plain Mapping section into a resolved dict."""
    if section is None:
        return {}
    if OmegaConf.is_config(section):
        resolved = OmegaConf.to_container(section, resolve=True)
        if not isinstance(resolved, dict):
            raise TypeError(f"Expected mapping config section, got {type(resolved).__name__}")
        return {str(k): v for k, v in resolved.items()}
    if isinstance(section, Mapping):
        return {str(k): v for k, v in section.items()}
    raise TypeError(f"Expected DictConfig or Mapping, got {type(section).__name__}")


def resolve_cfg_quantiles(cfg: DictConfig | Mapping[str, Any]) -> tuple[float, ...]:
    """Resolve and strictly validate the Stage 1 quantile grid from ``cfg``."""
    raw_q = cfg.get("quantiles", STAGE1_QUANTILES)
    if OmegaConf.is_config(raw_q):
        raw_q = OmegaConf.to_container(raw_q, resolve=True)
    assert isinstance(raw_q, (list, tuple))
    return _validate_quantiles([float(q) for q in raw_q], strict=True)


def _bind_kwargs(cls: type[Any], provided: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    if getattr(cls, "__init__", None) is nn.Module.__init__:
        return {}
    params = inspect.signature(cls).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    merged = dict(provided)
    if "pool_mode" in merged and not has_varkw and "pool_mode" not in params and "fmm_pool_mode" in params:
        merged.setdefault("fmm_pool_mode", merged.pop("pool_mode"))
    for key, val in defaults.items():
        if key not in merged and (has_varkw or key in params):
            merged[key] = val
    return merged if has_varkw else {k: v for k, v in merged.items() if k in params and k != "self"}


def build_stage1_forecaster(
    cfg: DictConfig | Mapping[str, Any], *, cache_meta: Mapping[str, Any] | None = None
) -> Stage1Forecaster:
    """Instantiate :class:`Stage1Forecaster` exclusively via ``src.stage1`` registries."""
    dc, bc = cfg_section_to_dict(cfg.get("data")), cfg_section_to_dict(cfg.get("backbone"))
    fc, ec = cfg_section_to_dict(cfg.get("fusion")), cfg_section_to_dict(cfg.get("embedding"))
    ac, hc = cfg_section_to_dict(cfg.get("aggregator")), cfg_section_to_dict(cfg.get("head"))
    sc = cfg_section_to_dict(cfg.get("scale"))
    quantiles = resolve_cfg_quantiles(cfg)

    seq_len, horizon = int(dc.get("lookback_T", 60)), int(dc.get("horizon", 10))
    d_endo, d_exo = int(dc.get("d_endo", 3)), int(dc.get("d_exo", 19))

    bb_name = str(bc.pop("name", "patchtst")).strip().lower()
    allow_unsafe = bool(bc.get("allow_unsafe_norm_scope", False))
    if "norm_scope" in bc:
        bc["norm_scope"] = validate_stage1_norm_scope(str(bc["norm_scope"]), allow_unsafe_norm_scope=allow_unsafe)
    bb_cls = get_backbone_cls(bb_name)
    backbone = bb_cls(**_bind_kwargs(bb_cls, bc, {"seq_len": seq_len, "d_endo": d_endo, "d_exo": d_exo}))
    bb_proto = cast(TSBackboneProtocol, backbone)

    fusion_name = str(fc.get("name", "none")).strip().lower()
    agg_name = str(ac.pop("name", "set_transformer")).strip().lower()
    text_aggregator: nn.Module | None = None
    d_text = int(fc.get("d_text", 17))
    if fusion_name != "none" and agg_name != "none":
        raw_dim = (
            int(cache_meta["raw_dim"])
            if (cache_meta is not None and cache_meta.get("raw_dim") is not None)
            else int(ec.get("raw_dim", ac.get("raw_dim", 768)))
        )
        ac["raw_dim"] = raw_dim
        agg_cls = get_text_aggregator_cls(agg_name)
        text_aggregator = agg_cls(**_bind_kwargs(agg_cls, ac, {"raw_dim": raw_dim}))
        d_text = int(cast(TextBagAggregatorProtocol, text_aggregator).out_dim)

    news_scale = fusion_name != "none" and bool(fc.get("use_news_scale", True)) and bool(sc.get("use_news_scale", True))
    fus_in = {k: v for k, v in fc.items() if k not in _FUSION_TRAIN_ONLY_KEYS}
    fus_in["use_news_scale"] = news_scale
    fus_cls = get_fusion_cls(fusion_name)
    fusion = fus_cls(**_bind_kwargs(fus_cls, fus_in, {
        "d_token": int(bb_proto.d_token), "seq_len": seq_len, "horizon": horizon,
        "d_text": d_text, "quantiles": quantiles, "use_news_scale": news_scale,
    }))

    head_type = str(hc.pop("type", hc.pop("name", "direct_iqf"))).strip().lower()
    hc.pop("name", None)
    head_cls = get_head_cls(head_type)
    quantile_head = head_cls(**_bind_kwargs(head_cls, hc, {"d_in": int(bb_proto.d_repr), "horizon": horizon, "quantiles": quantiles}))

    scale_type = str(sc.pop("type", sc.pop("name", "asym_har_v2"))).strip().lower()
    sc.pop("name", None)
    use_enc = bool(sc.pop("use_enc_repr", True))
    sc["use_news_scale"] = news_scale
    scale_cls = get_scale_head_cls(scale_type)
    scale_head = scale_cls(**_bind_kwargs(scale_cls, sc, {
        "horizon": horizon, "d_enc": int(bb_proto.d_repr) if use_enc else 0, "use_news_scale": news_scale,
    }))
    mc = cfg_section_to_dict(cfg.get("model"))
    contagion_block: nn.Module | None = None
    if bool(mc.get("enable_contagion", False)):
        contagion_block = CrossAssetContagionBlock(
            d_repr=int(bb_proto.d_repr),
            n_inducing=int(mc.get("contagion_n_inducing", 8)),
            n_heads=int(mc.get("contagion_n_heads", 4)),
            dropout=float(mc.get("contagion_dropout", 0.1)),
        )
    return Stage1Forecaster(
        backbone=backbone, quantile_head=quantile_head, scale_head=scale_head,
        fusion=fusion, text_aggregator=text_aggregator, contagion_block=contagion_block,
    )


def build_stage1_loss(cfg: DictConfig | Mapping[str, Any]) -> nn.Module:
    """Build Stage 1 proper quantile/interval criterion from ``cfg.loss``."""
    lc, quantiles = cfg_section_to_dict(cfg.get("loss")), resolve_cfg_quantiles(cfg)
    kind = str(lc.get("kind", "crps_winkler")).strip().lower()
    if kind == "crps_winkler":
        return ScaleNormalizedCRPSWinklerLoss(
            quantiles=quantiles, delta=float(lc.get("delta", 1e-3)), alpha_interval=float(lc.get("alpha_interval", 0.10)),
            lambda_winkler=float(lc.get("lambda_winkler", 0.05)), lambda_sym_tail=float(lc.get("lambda_sym_tail", 0.0)),
            lambda_cross=float(lc.get("lambda_cross", 0.0)), scale_cross_by_delta_tau=bool(lc.get("scale_cross_by_delta_tau", True)),
            sigma_floor=float(lc.get("sigma_floor", 1e-4)), use_huber=bool(lc.get("use_huber", True)),
        )
    if kind in ("crps_norm", "trapezoidal_crps"):
        return ScaleNormalizedTrapezoidalCRPSLoss(
            quantiles=quantiles, delta=float(lc.get("delta", 1e-3)), lambda_cross=float(lc.get("lambda_cross", 0.0)),
            tail_weight=float(lc.get("tail_weight", 0.0)), sigma_floor=float(lc.get("sigma_floor", 1e-4)),
            use_huber=bool(lc.get("use_huber", True)),
        )
    raise ValueError(f"Unsupported loss.kind {kind!r}; expected 'crps_winkler' or 'crps_norm'")


def build_optimizer_and_scheduler(
    forecaster: Stage1Forecaster, cfg: DictConfig | Mapping[str, Any]
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LRScheduler | None]:
    """Wire ``forecaster.parameter_groups()`` into AdamW and optional cosine warmup schedule."""
    tc = cfg_section_to_dict(cfg.get("train"))
    lr, wd = float(tc.get("lr", 1e-3)), float(tc.get("weight_decay", 1e-4))
    h_mult, t_mult, t_wd = float(tc.get("head_lr_mult", 0.15)), float(tc.get("text_lr_mult", 0.5)), float(tc.get("text_weight_decay", 1e-2))

    groups = forecaster.parameter_groups()
    specs = (
        ("backbone", lr, wd),
        ("head", lr * h_mult, wd),
        ("scale", lr * h_mult, wd),
        ("text_fusion", lr * t_mult, t_wd),
        ("contagion", lr, wd),
    )
    opt_groups: list[dict[str, Any]] = [
        {"params": groups[n], "lr": glr, "weight_decay": gwd, "group_name": n}
        for n, glr, gwd in specs if groups.get(n)
    ]
    assert sum(int(p.numel()) for g in opt_groups for p in cast(list[nn.Parameter], g["params"])) == sum(
        int(p.numel()) for p in forecaster.parameters() if p.requires_grad
    )
    optimizer = torch.optim.AdamW(opt_groups, lr=lr, weight_decay=wd)

    sc = cfg_section_to_dict(tc.get("scheduler")) if isinstance(tc.get("scheduler"), Mapping) else {}
    kind = str(sc.get("kind", "cosine")).strip().lower()
    if kind in ("none", "constant", ""):
        return optimizer, None
    if kind != "cosine":
        raise ValueError(f"Unsupported train.scheduler.kind {kind!r}; expected 'cosine' or 'none'")

    total_ep, warmup_ep = max(1, int(tc.get("epochs", 20))), max(0, int(sc.get("warmup_epochs", 2)))
    min_ratio = float(sc.get("min_lr_ratio", 0.05))
    if not (0.0 <= min_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must lie in [0, 1], got {min_ratio}")
    if total_ep <= 1:
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _ep: 1.0)

    eff_w = min(warmup_ep, total_ep - 1)
    decay = max(total_ep - 1 - eff_w, 1)

    def _lr_lambda(ep: int) -> float:
        if eff_w > 0 and ep < eff_w:
            return float(ep + 1) / float(eff_w + 1)
        prog = min(1.0, max(0.0, float(ep - eff_w) / float(decay)))
        return float(min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
