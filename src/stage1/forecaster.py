"""Unified Stage 1 probabilistic forecaster orchestrating plug-in backbones, fusions, and heads."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from src.models.direct_quantile_heads import (
    DirectIQFHead,
    compute_causal_revin_regime_stats,
)
from src.stage1.contracts import (
    FusionProtocol,
    QuantileHeadProtocol,
    ScaleHeadProtocol,
    Stage1Output,
    TextBagAggregatorProtocol,
    TSBackboneProtocol,
)
from src.stage1.fusions import IdentityFusion


def _fallback_causal_sigma(x_endo: torch.Tensor) -> torch.Tensor:
    """Compute causal per-window target standard deviation ``[B]`` when ``revin_sigma`` is omitted."""
    r_series = torch.nan_to_num(
        x_endo[:, :, 0].float(),
        nan=0.0,
        posinf=10.0,
        neginf=-10.0,
    )  # [B, L]
    return (
        torch.sqrt(r_series.var(dim=1, unbiased=False) + 1e-8)
        .clamp_min(1e-6)
        .to(dtype=x_endo.dtype)
    )


class Stage1Forecaster(nn.Module):
    """Unified Stage 1 quantile & volatility forecaster without per-backbone duplication.

    Orchestrates any :class:`~src.stage1.contracts.TSBackboneProtocol`,
    optional :class:`~src.stage1.contracts.TextBagAggregatorProtocol`,
    :class:`~src.stage1.contracts.FusionProtocol`,
    :class:`~src.stage1.contracts.QuantileHeadProtocol`, and
    :class:`~src.stage1.contracts.ScaleHeadProtocol`.
    """

    _h_steps: torch.Tensor
    _sqrt_h_steps: torch.Tensor

    def __init__(
        self,
        backbone: nn.Module | TSBackboneProtocol,
        quantile_head: nn.Module | QuantileHeadProtocol,
        scale_head: nn.Module | ScaleHeadProtocol,
        fusion: nn.Module | FusionProtocol | None = None,
        text_aggregator: nn.Module | TextBagAggregatorProtocol | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(backbone, nn.Module) or not isinstance(backbone, TSBackboneProtocol):
            raise TypeError(
                f"backbone ({type(backbone).__name__}) must be an nn.Module satisfying TSBackboneProtocol"
            )
        if not isinstance(quantile_head, nn.Module) or not isinstance(
            quantile_head, QuantileHeadProtocol
        ):
            raise TypeError(
                f"quantile_head ({type(quantile_head).__name__}) must be an nn.Module satisfying QuantileHeadProtocol"
            )
        if not isinstance(scale_head, nn.Module) or not isinstance(scale_head, ScaleHeadProtocol):
            raise TypeError(
                f"scale_head ({type(scale_head).__name__}) must be an nn.Module satisfying ScaleHeadProtocol"
            )
        resolved_fusion_obj: nn.Module | FusionProtocol = (
            IdentityFusion() if fusion is None else fusion
        )
        if not isinstance(resolved_fusion_obj, nn.Module) or not isinstance(
            resolved_fusion_obj, FusionProtocol
        ):
            raise TypeError(
                f"fusion ({type(resolved_fusion_obj).__name__}) must be an nn.Module satisfying FusionProtocol"
            )
        resolved_agg: nn.Module | None = None
        if text_aggregator is not None:
            if not isinstance(text_aggregator, nn.Module) or not isinstance(
                text_aggregator, TextBagAggregatorProtocol
            ):
                raise TypeError(
                    f"text_aggregator ({type(text_aggregator).__name__}) must be an nn.Module satisfying "
                    "TextBagAggregatorProtocol"
                )
            resolved_agg = text_aggregator

        if int(quantile_head.horizon) != int(scale_head.horizon):
            raise ValueError(
                f"quantile_head.horizon ({quantile_head.horizon}) != "
                f"scale_head.horizon ({scale_head.horizon})"
            )

        self.backbone: nn.Module = backbone
        self.text_aggregator: nn.Module | None = resolved_agg
        self.fusion: nn.Module = resolved_fusion_obj
        self.quantile_head: nn.Module = quantile_head
        self.scale_head: nn.Module = scale_head

        self.horizon: int = int(quantile_head.horizon)
        self.n_quantiles: int = int(quantile_head.n_quantiles)

        h_steps = torch.arange(1, self.horizon + 1, dtype=torch.float32)
        self.register_buffer("_h_steps", h_steps.view(1, self.horizon, 1), persistent=False)
        self.register_buffer(
            "_sqrt_h_steps", h_steps.sqrt().view(1, self.horizon, 1), persistent=False
        )

    def _resolve_text_sequence(
        self,
        *,
        bsz: int,
        seq_len: int,
        x_text: torch.Tensor | None,
        bag_embs: torch.Tensor | None,
        bag_mask: torch.Tensor | None,
        msg_count: torch.Tensor | None,
        bag_age_hours: torch.Tensor | None,
        bag_is_offhours: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if x_text is not None:
            if x_text.ndim != 3 or x_text.shape[:2] != (bsz, seq_len):
                raise ValueError(
                    f"Expected x_text [B={bsz}, L={seq_len}, d_text], got {tuple(x_text.shape)}"
                )
            return x_text

        if bag_embs is None:
            return None

        if self.text_aggregator is None:
            raise ValueError(
                "bag_embs provided without x_text, but Stage1Forecaster.text_aggregator is None"
            )
        if bag_mask is None:
            raise ValueError("bag_mask is required when bag_embs is provided")

        if bool(getattr(self.text_aggregator, "accepts_temporal_metadata", False)):
            agg_out = cast(Any, self.text_aggregator)(
                bag_embs,
                bag_mask,
                msg_count=msg_count,
                bag_age_hours=bag_age_hours,
                bag_is_offhours=bag_is_offhours,
            )
            assert isinstance(agg_out, torch.Tensor)
            assert agg_out.ndim == 3 and agg_out.shape[:2] == (bsz, seq_len)
            return agg_out

        if bag_embs.ndim != 4 or bag_embs.shape[:2] != (bsz, seq_len):
            raise ValueError(
                f"Expected 4D bag_embs [B={bsz}, L={seq_len}, M, raw_dim], "
                f"got {tuple(bag_embs.shape)}"
            )
        max_bag, raw_dim = bag_embs.size(2), bag_embs.size(3)
        if bag_mask.shape != (bsz, seq_len, max_bag):
            raise ValueError(
                f"Expected bag_mask {(bsz, seq_len, max_bag)}, got {tuple(bag_mask.shape)}"
            )
        flat_k = bsz * seq_len
        ages_flat = (
            bag_age_hours.reshape(flat_k, max_bag) if bag_age_hours is not None else None
        )
        agg_proto = cast(TextBagAggregatorProtocol, self.text_aggregator)
        out_2d = agg_proto.forward(
            bag_embs.reshape(flat_k, max_bag, raw_dim),
            bag_mask.reshape(flat_k, max_bag),
            ages_flat,
        )  # [B * L, out_dim]
        out_3d = out_2d.reshape(bsz, seq_len, agg_proto.out_dim)  # [B, L, out_dim]
        assert out_3d.shape == (bsz, seq_len, agg_proto.out_dim)
        return out_3d

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        x_text: torch.Tensor | None = None,
        bag_embs: torch.Tensor | None = None,
        bag_mask: torch.Tensor | None = None,
        msg_count: torch.Tensor | None = None,
        bag_age_hours: torch.Tensor | None = None,
        bag_is_offhours: torch.Tensor | None = None,
        revin_mu: torch.Tensor | None = None,
        revin_sigma: torch.Tensor | None = None,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        apply_eval_sort: bool = True,
    ) -> Stage1Output:
        """Run unified Stage 1 forward pass returning :class:`~src.stage1.contracts.Stage1Output`."""
        if x_endo.ndim != 3:
            raise ValueError(f"Expected x_endo [B, L, d_endo], got {tuple(x_endo.shape)}")
        if (revin_mu is None) != (revin_sigma is None):
            raise ValueError("revin_mu and revin_sigma must both be provided or both be None")

        bsz, seq_len, _ = x_endo.shape
        resolved_valid: torch.Tensor | None = None
        if valid_mask is not None:
            if valid_mask.shape != (bsz,):
                raise ValueError(
                    f"Expected valid_mask shape ({bsz},), got {tuple(valid_mask.shape)}"
                )
            resolved_valid = valid_mask.to(device=x_endo.device, dtype=torch.bool)

        resolved_x_text = self._resolve_text_sequence(
            bsz=bsz,
            seq_len=seq_len,
            x_text=x_text,
            bag_embs=bag_embs,
            bag_mask=bag_mask,
            msg_count=msg_count,
            bag_age_hours=bag_age_hours,
            bag_is_offhours=bag_is_offhours,
        )

        resolved_regime = compute_causal_revin_regime_stats(
            x_endo,
            revin_sigma=revin_sigma,
            regime_stats=regime_stats,
        )  # [B, 4]

        bb_proto = cast(TSBackboneProtocol, self.backbone)
        fus_proto = cast(FusionProtocol, self.fusion)
        qh_proto = cast(QuantileHeadProtocol, self.quantile_head)
        sh_proto = cast(ScaleHeadProtocol, self.scale_head)

        tokens = bb_proto.encode_tokens(x_endo, x_exo)  # [B, T_tok, d_token]
        assert tokens.ndim == 3 and tokens.size(0) == bsz and tokens.size(2) == bb_proto.d_token

        fusion_state = fus_proto.forward(
            tokens,
            bb_proto.pool_tokens_to_repr,
            x_text=resolved_x_text,
        )
        h_repr = fusion_state.h_repr  # [B, d_repr]
        assert h_repr.shape == (bsz, bb_proto.d_repr)

        q_tilde_ts_det: torch.Tensor | None = None
        q_tilde_txt_live: torch.Tensor | None = None
        win_has_news_mask: torch.Tensor | None = None
        branch_aux = fusion_state.branch_aux

        if branch_aux is not None and branch_aux.get("fusion_mode") == "timemmd":
            txt_out = cast(torch.Tensor, branch_aux["txt_out"])
            weight_num = cast(torch.Tensor, branch_aux["weight_num"])
            weight_text = cast(torch.Tensor, branch_aux["weight_text"])
            win_has_news = cast(torch.Tensor, branch_aux["win_has_news"])
            win_has_news_b = cast(torch.Tensor, branch_aux["win_has_news_b"])
            win_has_news_mask = cast(torch.Tensor, branch_aux["win_has_news_mask"])
            zero_touch = cast(torch.Tensor | None, branch_aux.get("zero_touch"))

            if isinstance(self.quantile_head, DirectIQFHead):
                a_num = self.quantile_head.forward_raw_logits(
                    h_repr, regime_stats=resolved_regime
                )  # [B, H, Q]
                a_txt = txt_out.to(device=a_num.device, dtype=a_num.dtype).reshape(
                    bsz, self.horizon, self.n_quantiles
                )
                w_num = weight_num.to(device=a_num.device, dtype=a_num.dtype)
                txt_scale = weight_text.to(
                    device=a_num.device, dtype=a_num.dtype
                ) * win_has_news.to(device=a_num.device, dtype=a_num.dtype)
                a_fused = torch.where(win_has_news_b, w_num * a_num + txt_scale * a_txt, a_num)
                q_tilde = self.quantile_head.reconstruct_from_logits(a_fused)  # [B, H, Q]
                if self.training:
                    q_tilde_ts_det = self.quantile_head.reconstruct_from_logits(a_num.detach())
                    q_tilde_txt_live = self.quantile_head.reconstruct_from_logits(a_txt)
            else:
                q_num = qh_proto.forward(h_repr, regime_stats=resolved_regime)  # [B, H, Q]
                q_txt = txt_out.to(device=q_num.device, dtype=q_num.dtype).reshape(
                    bsz, self.horizon, self.n_quantiles
                )
                w_num = weight_num.to(device=q_num.device, dtype=q_num.dtype)
                txt_scale = weight_text.to(
                    device=q_num.device, dtype=q_num.dtype
                ) * win_has_news.to(device=q_num.device, dtype=q_num.dtype)
                q_tilde = torch.where(
                    win_has_news_b, w_num * q_num + txt_scale * q_txt, q_num
                )  # [B, H, Q]
                if self.training:
                    q_tilde_ts_det = q_num.detach()
                    q_tilde_txt_live = q_txt

            if zero_touch is not None:
                q_tilde = q_tilde + zero_touch.to(device=q_tilde.device, dtype=q_tilde.dtype)
        else:
            q_tilde = qh_proto.forward(h_repr, regime_stats=resolved_regime)  # [B, H, Q]
            if branch_aux is not None:
                zero_touch_other = branch_aux.get("zero_touch")
                if isinstance(zero_touch_other, torch.Tensor):
                    q_tilde = q_tilde + zero_touch_other.to(
                        device=q_tilde.device, dtype=q_tilde.dtype
                    )
                if self.training and branch_aux.get("fusion_mode") == "msgca_aux":
                    h_ts_repr_det = cast(torch.Tensor, branch_aux["h_ts_repr_det"])
                    txt_aux_raw = cast(torch.Tensor, branch_aux["txt_aux_raw"])
                    win_has_news_mask = cast(torch.Tensor, branch_aux["win_has_news_mask"])
                    with torch.no_grad():
                        q_tilde_ts_det = qh_proto.forward(
                            h_ts_repr_det, regime_stats=resolved_regime
                        ).detach()
                    if isinstance(self.quantile_head, DirectIQFHead):
                        q_tilde_txt_live = self.quantile_head.reconstruct_from_logits(
                            txt_aux_raw.reshape(bsz, self.horizon, self.n_quantiles)
                        )
                    else:
                        q_tilde_txt_live = txt_aux_raw.reshape(
                            bsz, self.horizon, self.n_quantiles
                        )

        assert q_tilde.shape == (bsz, self.horizon, self.n_quantiles)

        sigma_input = revin_sigma if revin_sigma is not None else _fallback_causal_sigma(x_endo)
        sigma_h = sh_proto.forward(
            x_endo=x_endo,
            x_exo=x_exo,
            revin_sigma=sigma_input,
            gjr_cum_sigma=gjr_cum_sigma,
            regime_stats=resolved_regime,
            h_enc=h_repr,
            news_scale_feats=fusion_state.news_scale_feats,
        )  # [B, H]
        assert sigma_h.shape == (bsz, self.horizon)

        if revin_mu is not None and revin_sigma is not None:
            if revin_mu.shape != (bsz,) or revin_sigma.shape != (bsz,):
                raise ValueError(
                    f"Expected revin_mu and revin_sigma shape ({bsz},), "
                    f"got {tuple(revin_mu.shape)} and {tuple(revin_sigma.shape)}"
                )
            mu = revin_mu.to(device=q_tilde.device, dtype=q_tilde.dtype).view(bsz, 1, 1)
            h_steps = self._h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype)
            q_hat = (
                h_steps * mu
                + sigma_h.to(device=q_tilde.device, dtype=q_tilde.dtype).unsqueeze(-1) * q_tilde
            )  # [B, H, Q]
        else:
            q_hat = q_tilde

        if apply_eval_sort and not self.training:
            q_hat = torch.sort(q_hat, dim=-1).values
        assert q_hat.shape == (bsz, self.horizon, self.n_quantiles)

        diagnostics: dict[str, Any] = dict(fusion_state.diagnostics)
        if self.text_aggregator is not None:
            get_txt_diag = getattr(self.text_aggregator, "get_text_diagnostics", None)
            if callable(get_txt_diag):
                diagnostics.update(cast(dict[str, float], get_txt_diag()))

        if (
            self.training
            and q_tilde_ts_det is not None
            and q_tilde_txt_live is not None
            and win_has_news_mask is not None
        ):
            with torch.no_grad():
                if isinstance(self.quantile_head, DirectIQFHead):
                    zero_logits = q_tilde.new_zeros((1, self.horizon, self.n_quantiles))
                    q_tilde_0 = self.quantile_head.reconstruct_from_logits(zero_logits).expand(
                        bsz, self.horizon, self.n_quantiles
                    )
                else:
                    q_tilde_0 = q_tilde.new_zeros((bsz, self.horizon, self.n_quantiles))

            if revin_mu is not None and revin_sigma is not None:
                mu_det = revin_mu.detach().to(device=q_tilde.device, dtype=q_tilde.dtype).view(
                    bsz, 1, 1
                )
                h_steps_d = self._h_steps.to(device=q_tilde.device, dtype=q_tilde.dtype)
                sig_det = (
                    sigma_h.detach()
                    .to(device=q_tilde.device, dtype=q_tilde.dtype)
                    .unsqueeze(-1)
                )
                q_hat_ts_det = h_steps_d * mu_det + sig_det * q_tilde_ts_det
                q_hat_txt_live = h_steps_d * mu_det + sig_det * q_tilde_txt_live
                q_hat_null = h_steps_d * mu_det + sig_det * q_tilde_0
            else:
                q_hat_ts_det = q_tilde_ts_det
                q_hat_txt_live = q_tilde_txt_live
                q_hat_null = q_tilde_0

            diagnostics["branch_preds"] = {
                "q_hat_ts_det": q_hat_ts_det,
                "q_hat_txt_live": q_hat_txt_live,
                "q_hat_null": q_hat_null,
                "win_has_news": win_has_news_mask.to(device=q_tilde.device, dtype=torch.bool),
            }

        return Stage1Output(
            q_hat=q_hat,
            sigma_h=sigma_h,
            valid_mask=resolved_valid,
            diagnostics=diagnostics,
        )

    def forward_panel(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Stage1Output:
        """Panel wrapper flattening ``[B, K, ...]`` -> ``[B * K, ...]`` and reshaping outputs."""
        if x_endo.ndim != 4:
            raise ValueError(f"Expected x_endo [B, K, L, d_endo], got {tuple(x_endo.shape)}")
        b_dates, k_assets, seq_len, d_endo = x_endo.shape
        flat_b = b_dates * k_assets

        def _flatten_lead(
            tensor: torch.Tensor | None,
            name: str,
            min_ndim: int,
        ) -> torch.Tensor | None:
            if tensor is None:
                return None
            if tensor.ndim < min_ndim or tensor.shape[:2] != (b_dates, k_assets):
                raise ValueError(
                    f"Expected {name} leading shape {(b_dates, k_assets)} (ndim>={min_ndim}), "
                    f"got {tuple(tensor.shape)}"
                )
            return tensor.reshape(flat_b, *tensor.shape[2:])

        x_endo_flat = x_endo.reshape(flat_b, seq_len, d_endo)
        x_exo_flat = _flatten_lead(x_exo, "x_exo", 4)
        valid_flat = _flatten_lead(valid_mask, "valid_mask", 2)

        x_text_flat = _flatten_lead(kwargs.pop("x_text", None), "x_text", 4)
        bag_embs_flat = _flatten_lead(kwargs.pop("bag_embs", None), "bag_embs", 5)
        bag_mask_flat = _flatten_lead(kwargs.pop("bag_mask", None), "bag_mask", 4)
        msg_count_flat = _flatten_lead(kwargs.pop("msg_count", None), "msg_count", 3)
        bag_age_flat = _flatten_lead(kwargs.pop("bag_age_hours", None), "bag_age_hours", 4)
        bag_off_flat = _flatten_lead(kwargs.pop("bag_is_offhours", None), "bag_is_offhours", 4)
        revin_mu_flat = _flatten_lead(kwargs.pop("revin_mu", None), "revin_mu", 2)
        revin_sigma_flat = _flatten_lead(kwargs.pop("revin_sigma", None), "revin_sigma", 2)
        gjr_flat = _flatten_lead(kwargs.pop("gjr_cum_sigma", None), "gjr_cum_sigma", 3)
        regime_flat = _flatten_lead(kwargs.pop("regime_stats", None), "regime_stats", 3)
        apply_eval_sort = bool(kwargs.pop("apply_eval_sort", True))
        if kwargs:
            unexpected = ", ".join(sorted(kwargs.keys()))
            raise TypeError(f"Unexpected keyword arguments in forward_panel: {unexpected}")

        out_flat = self.forward(
            x_endo_flat,
            x_exo_flat,
            x_text=x_text_flat,
            bag_embs=bag_embs_flat,
            bag_mask=bag_mask_flat,
            msg_count=msg_count_flat,
            bag_age_hours=bag_age_flat,
            bag_is_offhours=bag_off_flat,
            revin_mu=revin_mu_flat,
            revin_sigma=revin_sigma_flat,
            gjr_cum_sigma=gjr_flat,
            regime_stats=regime_flat,
            valid_mask=valid_flat,
            apply_eval_sort=apply_eval_sort,
        )

        q_hat_panel = out_flat.q_hat.reshape(
            b_dates, k_assets, self.horizon, self.n_quantiles
        )  # [B, K, H, Q]
        sigma_h_panel = out_flat.sigma_h.reshape(b_dates, k_assets, self.horizon)  # [B, K, H]
        valid_panel = (
            out_flat.valid_mask.reshape(b_dates, k_assets)
            if out_flat.valid_mask is not None
            else None
        )

        panel_diag: dict[str, Any] = dict(out_flat.diagnostics)
        branch_preds = panel_diag.get("branch_preds")
        if isinstance(branch_preds, dict):
            panel_diag["branch_preds"] = {
                "q_hat_ts_det": branch_preds["q_hat_ts_det"].reshape(
                    b_dates, k_assets, self.horizon, self.n_quantiles
                ),
                "q_hat_txt_live": branch_preds["q_hat_txt_live"].reshape(
                    b_dates, k_assets, self.horizon, self.n_quantiles
                ),
                "q_hat_null": branch_preds["q_hat_null"].reshape(
                    b_dates, k_assets, self.horizon, self.n_quantiles
                ),
                "win_has_news": branch_preds["win_has_news"].reshape(b_dates, k_assets),
            }

        assert q_hat_panel.shape == (b_dates, k_assets, self.horizon, self.n_quantiles)
        assert sigma_h_panel.shape == (b_dates, k_assets, self.horizon)
        return Stage1Output(
            q_hat=q_hat_panel,
            sigma_h=sigma_h_panel,
            valid_mask=valid_panel,
            diagnostics=panel_diag,
        )

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return disjoint trainable parameter groups covering 100% of active parameters."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.quantile_head.parameters() if p.requires_grad]
        scale_params = [p for p in self.scale_head.parameters() if p.requires_grad]
        text_fusion_params = [p for p in self.fusion.parameters() if p.requires_grad]
        if self.text_aggregator is not None:
            text_fusion_params.extend(
                p for p in self.text_aggregator.parameters() if p.requires_grad
            )

        groups: dict[str, list[nn.Parameter]] = {
            "backbone": backbone_params,
            "head": head_params,
            "scale": scale_params,
            "text_fusion": text_fusion_params,
        }

        seen_ids: set[int] = set()
        for grp_name, plist in groups.items():
            grp_ids = [id(p) for p in plist]
            if len(grp_ids) != len(set(grp_ids)) or bool(seen_ids & set(grp_ids)):
                raise RuntimeError(
                    f"Overlapping parameter reference detected in group {grp_name!r}"
                )
            seen_ids.update(grp_ids)

        all_trainable_ids = {id(p) for p in self.parameters() if p.requires_grad}
        if seen_ids != all_trainable_ids:
            raise RuntimeError(
                f"parameter_groups() covered {len(seen_ids)} params, expected {len(all_trainable_ids)}"
            )
        return groups


__all__ = ["Stage1Forecaster"]
