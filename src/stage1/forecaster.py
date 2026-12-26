"""Unified Stage 1 probabilistic forecaster orchestrating plug-in backbones, fusions, and heads."""
from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from src.models.backbones.norm import selective_target_instance_norm
from src.models.direct_quantile_heads import (
    DirectIQFHead,
    compute_causal_revin_regime_stats,
)
from src.models.quantile_losses import chernozhukov_sort_eval_only
from src.stage1.contracts import (
    FusionProtocol,
    FusionState,
    QuantileHeadProtocol,
    ScaleHeadProtocol,
    Stage1Output,
    TextBagAggregatorProtocol,
    TSBackboneProtocol,
)
from src.stage1.fusions import IdentityFusion


def _fallback_causal_sigma(x_endo: torch.Tensor) -> torch.Tensor:
    r_series = torch.nan_to_num(x_endo[:, :, 0].float(), nan=0.0, posinf=10.0, neginf=-10.0)
    return torch.sqrt(r_series.var(dim=1, unbiased=False) + 1e-8).clamp_min(1e-6).to(dtype=x_endo.dtype)


class Stage1Forecaster(nn.Module):
    """Unified Stage 1 quantile & volatility forecaster invoking submodules via ``nn.Module.__call__``."""

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self, backbone: nn.Module | TSBackboneProtocol, quantile_head: nn.Module | QuantileHeadProtocol,
        scale_head: nn.Module | ScaleHeadProtocol, fusion: nn.Module | FusionProtocol | None = None,
        text_aggregator: nn.Module | TextBagAggregatorProtocol | None = None,
        contagion_block: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(backbone, nn.Module) or not isinstance(backbone, TSBackboneProtocol):
            raise TypeError(f"backbone ({type(backbone).__name__}) must be an nn.Module satisfying TSBackboneProtocol")
        if not isinstance(quantile_head, nn.Module) or not isinstance(quantile_head, QuantileHeadProtocol):
            raise TypeError(f"quantile_head ({type(quantile_head).__name__}) must satisfy QuantileHeadProtocol")
        if not isinstance(scale_head, nn.Module) or not isinstance(scale_head, ScaleHeadProtocol):
            raise TypeError(f"scale_head ({type(scale_head).__name__}) must satisfy ScaleHeadProtocol")
        resolved_fus: nn.Module | FusionProtocol = IdentityFusion() if fusion is None else fusion
        if not isinstance(resolved_fus, nn.Module) or not isinstance(resolved_fus, FusionProtocol):
            raise TypeError(f"fusion ({type(resolved_fus).__name__}) must satisfy FusionProtocol")
        resolved_agg: nn.Module | None = None
        if text_aggregator is not None:
            if not isinstance(text_aggregator, nn.Module) or not isinstance(text_aggregator, TextBagAggregatorProtocol):
                raise TypeError(f"text_aggregator ({type(text_aggregator).__name__}) must satisfy TextBagAggregatorProtocol")
            resolved_agg = text_aggregator
        if int(quantile_head.horizon) != int(scale_head.horizon):
            raise ValueError(f"quantile_head.horizon ({quantile_head.horizon}) != scale_head.horizon ({scale_head.horizon})")

        if type(backbone).forward is nn.Module.forward:
            cast(Any, backbone).forward = backbone.encode_tokens
            cast(Any, backbone)._forward_is_encode_tokens = True

        if contagion_block is not None and not isinstance(contagion_block, nn.Module):
            raise TypeError(f"contagion_block ({type(contagion_block).__name__}) must be an nn.Module or None")
        self.backbone: nn.Module = backbone
        self.text_aggregator: nn.Module | None = resolved_agg
        self.fusion: nn.Module = resolved_fus
        self.contagion_block: nn.Module | None = contagion_block
        self.quantile_head: nn.Module = quantile_head
        self.scale_head: nn.Module = scale_head
        self.horizon, self.n_quantiles = int(quantile_head.horizon), int(quantile_head.n_quantiles)
        h_steps = torch.arange(1, self.horizon + 1, dtype=torch.float32)
        self.register_buffer("_h_steps", h_steps.view(1, self.horizon, 1), persistent=False)
        self.register_buffer("_sqrt_h_steps", h_steps.sqrt().view(1, self.horizon, 1), persistent=False)

    def _encode_backbone_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None) -> torch.Tensor:
        if bool(getattr(self.backbone, "_supports_return_tokens", False)):
            return cast(torch.Tensor, cast(Any, self.backbone)(x_endo, x_exo, return_tokens=True))
        if bool(getattr(self.backbone, "_forward_is_encode_tokens", False)):
            return cast(torch.Tensor, cast(Any, self.backbone)(x_endo, x_exo))
        tokens = cast(TSBackboneProtocol, self.backbone).encode_tokens(x_endo, x_exo)
        for hook in self.backbone._forward_hooks.values():
            hook_res = cast(Any, hook)(self.backbone, (x_endo, x_exo), tokens)
            if isinstance(hook_res, torch.Tensor):
                tokens = hook_res
        return tokens

    def _resolve_text_sequence(
        self, *, bsz: int, seq_len: int, x_text: torch.Tensor | None, bag_embs: torch.Tensor | None,
        bag_mask: torch.Tensor | None, msg_count: torch.Tensor | None,
        bag_age_hours: torch.Tensor | None, bag_is_offhours: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if x_text is not None:
            if x_text.ndim != 3 or x_text.shape[:2] != (bsz, seq_len):
                raise ValueError(f"Expected x_text [B={bsz}, L={seq_len}, d_text], got {tuple(x_text.shape)}")
            return x_text
        if bag_embs is None:
            return None
        if self.text_aggregator is None or bag_mask is None:
            raise ValueError("bag_embs requires non-None Stage1Forecaster.text_aggregator and bag_mask")
        if bool(getattr(self.text_aggregator, "accepts_temporal_metadata", False)):
            agg_out = cast(Any, self.text_aggregator)(
                bag_embs, bag_mask, msg_count=msg_count, bag_age_hours=bag_age_hours, bag_is_offhours=bag_is_offhours
            )
            assert isinstance(agg_out, torch.Tensor) and agg_out.ndim == 3 and agg_out.shape[:2] == (bsz, seq_len)
            return agg_out

        if bag_embs.ndim != 4 or bag_embs.shape[:2] != (bsz, seq_len):
            raise ValueError(f"Expected 4D bag_embs [B={bsz}, L={seq_len}, M, raw_dim], got {tuple(bag_embs.shape)}")
        max_bag, raw_dim = bag_embs.size(2), bag_embs.size(3)
        if bag_mask.shape != (bsz, seq_len, max_bag):
            raise ValueError(f"Expected bag_mask {(bsz, seq_len, max_bag)}, got {tuple(bag_mask.shape)}")
        flat_k = bsz * seq_len
        ages_flat = bag_age_hours.reshape(flat_k, max_bag) if bag_age_hours is not None else None
        out_2d = cast(torch.Tensor, cast(Any, self.text_aggregator)(
            bag_embs.reshape(flat_k, max_bag, raw_dim), bag_mask.reshape(flat_k, max_bag), ages_flat
        ))
        return out_2d.reshape(bsz, seq_len, cast(TextBagAggregatorProtocol, self.text_aggregator).out_dim)

    def _encode_to_repr(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, *, x_text: torch.Tensor | None = None,
        bag_embs: torch.Tensor | None = None, bag_mask: torch.Tensor | None = None, msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None, bag_is_offhours: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None, revin_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, FusionState, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if x_endo.ndim != 3:
            raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
        if (revin_mu is None) != (revin_sigma is None):
            raise ValueError("revin_mu and revin_sigma must both be provided or both be None")
        bsz, seq_len, _ = x_endo.shape
        if valid_mask is not None and valid_mask.shape != (bsz,):
            raise ValueError(f"Expected valid_mask shape ({bsz},), got {tuple(valid_mask.shape)}")
        resolved_valid = valid_mask.to(device=x_endo.device, dtype=torch.bool) if valid_mask is not None else None

        resolved_x_text = self._resolve_text_sequence(
            bsz=bsz, seq_len=seq_len, x_text=x_text, bag_embs=bag_embs, bag_mask=bag_mask,
            msg_count=msg_count, bag_age_hours=bag_age_hours, bag_is_offhours=bag_is_offhours,
        )
        unsafe_all_norm = bool(getattr(self.backbone, "allow_unsafe_norm_scope", False)) and getattr(self.backbone, "norm_scope", None) == "all"
        x_endo_head = selective_target_instance_norm(x_endo, norm_scope="all", allow_unsafe_norm_scope=True) if unsafe_all_norm else x_endo
        x_exo_head = (
            selective_target_instance_norm(x_exo, norm_scope="all", allow_unsafe_norm_scope=True)
            if (unsafe_all_norm and x_exo is not None and x_exo.size(-1) > 0) else x_exo
        )
        resolved_regime = (
            compute_causal_revin_regime_stats(x_endo_head, revin_sigma=None, regime_stats=None)
            if unsafe_all_norm else compute_causal_revin_regime_stats(x_endo, revin_sigma=revin_sigma, regime_stats=regime_stats)
        )
        bb_proto = cast(TSBackboneProtocol, self.backbone)

        tokens = self._encode_backbone_tokens(x_endo, x_exo)
        assert tokens.ndim == 3 and tokens.size(0) == bsz and tokens.size(2) == bb_proto.d_token
        fusion_state = cast(FusionState, cast(Any, self.fusion)(tokens, bb_proto.pool_tokens_to_repr, x_text=resolved_x_text))
        h_repr = fusion_state.h_repr
        assert h_repr.shape == (bsz, bb_proto.d_repr)
        return h_repr, fusion_state, resolved_regime, x_endo_head, x_exo_head, resolved_valid, resolved_x_text

    def _finalize_from_repr(
        self, h_repr: torch.Tensor, fusion_state: FusionState, resolved_regime: torch.Tensor,
        x_endo: torch.Tensor, x_endo_head: torch.Tensor, x_exo_head: torch.Tensor | None, *,
        revin_mu: torch.Tensor | None = None, revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None, resolved_valid: torch.Tensor | None = None,
        apply_eval_sort: bool = True,
    ) -> Stage1Output:
        bsz = x_endo.size(0)
        qh_proto = cast(QuantileHeadProtocol, self.quantile_head)
        q_tilde_ts_det: torch.Tensor | None = None
        q_tilde_txt_live: torch.Tensor | None = None
        win_has_news_mask: torch.Tensor | None = None
        branch_aux = fusion_state.branch_aux

        if branch_aux is not None and branch_aux.get("fusion_mode") == "timemmd":
            txt_out = cast(torch.Tensor, branch_aux["txt_out"])
            w_n, w_t = cast(torch.Tensor, branch_aux["weight_num"]), cast(torch.Tensor, branch_aux["weight_text"])
            win_news, win_news_b = cast(torch.Tensor, branch_aux["win_has_news"]), cast(torch.Tensor, branch_aux["win_has_news_b"])
            win_has_news_mask = cast(torch.Tensor, branch_aux["win_has_news_mask"])
            zero_touch = cast(torch.Tensor | None, branch_aux.get("zero_touch"))
            if isinstance(self.quantile_head, DirectIQFHead):
                a_num = cast(torch.Tensor, cast(Any, self.quantile_head)(h_repr, regime_stats=resolved_regime, return_raw_logits=True))
                a_txt = txt_out.to(device=a_num.device, dtype=a_num.dtype).reshape(bsz, self.horizon, self.n_quantiles)
                txt_s = w_t.to(device=a_num.device, dtype=a_num.dtype) * win_news.to(device=a_num.device, dtype=a_num.dtype)
                q_tilde = self.quantile_head.reconstruct_from_logits(torch.where(win_news_b, w_n.to(device=a_num.device, dtype=a_num.dtype) * a_num + txt_s * a_txt, a_num))
                if self.training:
                    q_tilde_ts_det = self.quantile_head.reconstruct_from_logits(a_num.detach())
                    q_tilde_txt_live = self.quantile_head.reconstruct_from_logits(a_txt)
            else:
                q_num = cast(torch.Tensor, cast(Any, self.quantile_head)(h_repr, regime_stats=resolved_regime))
                q_txt = txt_out.to(device=q_num.device, dtype=q_num.dtype).reshape(bsz, self.horizon, self.n_quantiles)
                txt_s = w_t.to(device=q_num.device, dtype=q_num.dtype) * win_news.to(device=q_num.device, dtype=q_num.dtype)
                q_tilde = torch.where(win_news_b, w_n.to(device=q_num.device, dtype=q_num.dtype) * q_num + txt_s * q_txt, q_num)
                if self.training:
                    q_tilde_ts_det, q_tilde_txt_live = q_num.detach(), q_txt
            if zero_touch is not None:
                q_tilde = q_tilde + zero_touch.to(device=q_tilde.device, dtype=q_tilde.dtype)
        else:
            q_tilde = cast(torch.Tensor, cast(Any, self.quantile_head)(h_repr, regime_stats=resolved_regime))
            if branch_aux is not None:
                zt_other = branch_aux.get("zero_touch")
                if isinstance(zt_other, torch.Tensor):
                    q_tilde = q_tilde + zt_other.to(device=q_tilde.device, dtype=q_tilde.dtype)
                if self.training and branch_aux.get("fusion_mode") == "msgca_aux":
                    h_ts_det = cast(torch.Tensor, branch_aux["h_ts_repr_det"])
                    txt_aux = cast(torch.Tensor, branch_aux["txt_aux_raw"]).reshape(bsz, self.horizon, self.n_quantiles)
                    win_has_news_mask = cast(torch.Tensor, branch_aux["win_has_news_mask"])
                    with torch.no_grad():
                        q_tilde_ts_det = qh_proto.forward(h_ts_det, regime_stats=resolved_regime).detach()
                    q_tilde_txt_live = self.quantile_head.reconstruct_from_logits(txt_aux) if isinstance(self.quantile_head, DirectIQFHead) else txt_aux

        sigma_input = revin_sigma if revin_sigma is not None else _fallback_causal_sigma(x_endo)
        sigma_h = cast(torch.Tensor, cast(Any, self.scale_head)(
            x_endo=x_endo_head, x_exo=x_exo_head, revin_sigma=sigma_input, gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=resolved_regime, h_enc=h_repr, news_scale_feats=fusion_state.news_scale_feats,
        ))
        assert q_tilde.shape == (bsz, self.horizon, self.n_quantiles) and sigma_h.shape == (bsz, self.horizon)

        if revin_mu is not None and revin_sigma is not None:
            if revin_mu.shape != (bsz,) or revin_sigma.shape != (bsz,):
                raise ValueError(f"Expected revin_mu and revin_sigma shape ({bsz},), got {tuple(revin_mu.shape)} and {tuple(revin_sigma.shape)}")
            mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
            q_hat = self._h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype) * mu + sigma_h.to(device=q_tilde.device, dtype=q_tilde.dtype).unsqueeze(-1) * q_tilde
        else:
            q_hat = q_tilde
        if apply_eval_sort and not self.training:
            q_hat = chernozhukov_sort_eval_only(q_hat)

        diagnostics: dict[str, Any] = dict(fusion_state.diagnostics)
        diagnostics["h_repr"] = h_repr.detach()
        if self.text_aggregator is not None:
            get_txt_diag = getattr(self.text_aggregator, "get_text_diagnostics", None)
            if callable(get_txt_diag):
                diagnostics.update(cast(dict[str, float], get_txt_diag()))
        if self.contagion_block is not None:
            get_cs_diag = getattr(self.contagion_block, "get_contagion_diagnostics", None)
            if callable(get_cs_diag):
                diagnostics.update(cast(dict[str, float], get_cs_diag()))

        if self.training and q_tilde_ts_det is not None and q_tilde_txt_live is not None and win_has_news_mask is not None:
            with torch.no_grad():
                q_tilde_0 = (
                    self.quantile_head.reconstruct_from_logits(q_tilde.new_zeros((1, self.horizon, self.n_quantiles))).expand(bsz, self.horizon, self.n_quantiles)
                    if isinstance(self.quantile_head, DirectIQFHead) else q_tilde.new_zeros((bsz, self.horizon, self.n_quantiles))
                )
            if revin_mu is not None and revin_sigma is not None:
                mu_d = revin_mu.detach().to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
                hs_d, sig_d = self._h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype), sigma_h.detach().to(device=q_tilde.device, dtype=q_tilde.dtype).unsqueeze(-1)
                q_ts_d, q_txt_l, q_null_d = hs_d * mu_d + sig_d * q_tilde_ts_det, hs_d * mu_d + sig_d * q_tilde_txt_live, hs_d * mu_d + sig_d * q_tilde_0
            else:
                q_ts_d, q_txt_l, q_null_d = q_tilde_ts_det, q_tilde_txt_live, q_tilde_0
            diagnostics["branch_preds"] = {
                "q_hat_ts_det": q_ts_d, "q_hat_txt_live": q_txt_l, "q_hat_null": q_null_d,
                "win_has_news": win_has_news_mask.to(device=q_tilde.device, dtype=torch.bool),
            }
        return Stage1Output(q_hat=q_hat, sigma_h=sigma_h, valid_mask=resolved_valid, diagnostics=diagnostics)

    def forward(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, *, x_text: torch.Tensor | None = None,
        bag_embs: torch.Tensor | None = None, bag_mask: torch.Tensor | None = None, msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None, bag_is_offhours: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None, revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None, regime_stats: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None, apply_eval_sort: bool = True,
    ) -> Stage1Output:
        h_repr, fusion_state, resolved_regime, x_endo_head, x_exo_head, resolved_valid, _ = self._encode_to_repr(
            x_endo, x_exo, x_text=x_text, bag_embs=bag_embs, bag_mask=bag_mask, msg_count=msg_count,
            bag_age_hours=bag_age_hours, bag_is_offhours=bag_is_offhours, revin_mu=revin_mu,
            revin_sigma=revin_sigma, regime_stats=regime_stats, valid_mask=valid_mask,
        )
        return self._finalize_from_repr(
            h_repr, fusion_state, resolved_regime, x_endo, x_endo_head, x_exo_head,
            revin_mu=revin_mu, revin_sigma=revin_sigma, gjr_cum_sigma=gjr_cum_sigma,
            resolved_valid=resolved_valid, apply_eval_sort=apply_eval_sort,
        )

    def forward_panel(
        self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, *, valid_mask: torch.Tensor | None = None, **kwargs: Any
    ) -> Stage1Output:
        if x_endo.ndim != 4:
            raise ValueError(f"Expected x_endo [B, K, L, d_endo], got {tuple(x_endo.shape)}")
        b_dates, k_assets, seq_len, d_endo = x_endo.shape
        flat_b = b_dates * k_assets

        def _flat(tensor: torch.Tensor | None, name: str, min_ndim: int) -> torch.Tensor | None:
            if tensor is None:
                return None
            if tensor.ndim < min_ndim or tensor.shape[:2] != (b_dates, k_assets):
                raise ValueError(f"Expected {name} leading shape {(b_dates, k_assets)}, got {tuple(tensor.shape)}")
            return tensor.reshape(flat_b, *tensor.shape[2:])

        kw_flat = {
            k: _flat(kwargs.pop(k, None), k, nd)
            for k, nd in (("x_text", 4), ("bag_embs", 5), ("bag_mask", 4), ("msg_count", 3), ("bag_age_hours", 4), ("bag_is_offhours", 4), ("revin_mu", 2), ("revin_sigma", 2), ("gjr_cum_sigma", 3), ("regime_stats", 3))
        }
        eval_sort = bool(kwargs.pop("apply_eval_sort", True))
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments in forward_panel: {', '.join(sorted(kwargs.keys()))}")

        x_endo_flat = x_endo.reshape(flat_b, seq_len, d_endo)
        x_exo_flat = _flat(x_exo, "x_exo", 4)
        valid_flat = _flat(valid_mask, "valid_mask", 2)
        if self.contagion_block is None:
            out_flat = self.forward(
                x_endo_flat, x_exo_flat, valid_mask=valid_flat, apply_eval_sort=eval_sort, **kw_flat,
            )
        else:
            h_repr, fusion_state, resolved_regime, x_endo_head, x_exo_head, resolved_valid, resolved_x_text = self._encode_to_repr(
                x_endo_flat, x_exo_flat,
                x_text=kw_flat["x_text"], bag_embs=kw_flat["bag_embs"], bag_mask=kw_flat["bag_mask"],
                msg_count=kw_flat["msg_count"], bag_age_hours=kw_flat["bag_age_hours"],
                bag_is_offhours=kw_flat["bag_is_offhours"], revin_mu=kw_flat["revin_mu"],
                revin_sigma=kw_flat["revin_sigma"], regime_stats=kw_flat["regime_stats"],
                valid_mask=valid_flat,
            )
            x_text_panel = (
                resolved_x_text.reshape(b_dates, k_assets, seq_len, resolved_x_text.size(-1))
                if resolved_x_text is not None else None
            )
            valid_panel = resolved_valid.reshape(b_dates, k_assets) if resolved_valid is not None else None
            h_panel = cast(torch.Tensor, cast(Any, self.contagion_block)(
                h_repr.reshape(b_dates, k_assets, -1), x_endo, valid_mask=valid_panel, x_text=x_text_panel,
            ))
            out_flat = self._finalize_from_repr(
                h_panel.reshape(flat_b, -1), fusion_state, resolved_regime, x_endo_flat, x_endo_head, x_exo_head,
                revin_mu=kw_flat["revin_mu"], revin_sigma=kw_flat["revin_sigma"],
                gjr_cum_sigma=kw_flat["gjr_cum_sigma"], resolved_valid=resolved_valid, apply_eval_sort=eval_sort,
            )
        panel_diag: dict[str, Any] = dict(out_flat.diagnostics)
        if isinstance(panel_diag.get("h_repr"), torch.Tensor):
            panel_diag["h_repr"] = panel_diag["h_repr"].reshape(b_dates, k_assets, -1)
        bp = panel_diag.get("branch_preds")
        if isinstance(bp, dict):
            panel_diag["branch_preds"] = {
                k: bp[k].reshape(b_dates, k_assets, self.horizon, self.n_quantiles) if k != "win_has_news" else bp[k].reshape(b_dates, k_assets)
                for k in ("q_hat_ts_det", "q_hat_txt_live", "q_hat_null", "win_has_news")
            }
        return Stage1Output(
            q_hat=out_flat.q_hat.reshape(b_dates, k_assets, self.horizon, self.n_quantiles),
            sigma_h=out_flat.sigma_h.reshape(b_dates, k_assets, self.horizon),
            valid_mask=out_flat.valid_mask.reshape(b_dates, k_assets) if out_flat.valid_mask is not None else None,
            diagnostics=panel_diag,
        )

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        tf_params = [p for p in self.fusion.parameters() if p.requires_grad]
        if self.text_aggregator is not None:
            tf_params.extend(p for p in self.text_aggregator.parameters() if p.requires_grad)
        groups: dict[str, list[nn.Parameter]] = {
            "backbone": [p for p in self.backbone.parameters() if p.requires_grad],
            "head": [p for p in self.quantile_head.parameters() if p.requires_grad],
            "scale": [p for p in self.scale_head.parameters() if p.requires_grad],
            "text_fusion": tf_params,
        }
        if self.contagion_block is not None:
            groups["contagion"] = [p for p in self.contagion_block.parameters() if p.requires_grad]
        seen: set[int] = set()
        for grp_name, plist in groups.items():
            ids = [id(p) for p in plist]
            if len(ids) != len(set(ids)) or bool(seen & set(ids)):
                raise RuntimeError(f"Overlapping parameter reference detected in group {grp_name!r}")
            seen.update(ids)
        if seen != {id(p) for p in self.parameters() if p.requires_grad}:
            raise RuntimeError("parameter_groups() did not cover 100% of trainable parameters")
        return groups


__all__ = ["Stage1Forecaster"]
