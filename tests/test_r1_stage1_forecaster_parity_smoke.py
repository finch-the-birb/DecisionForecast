"""Sprint R1 Wave 2 golden parity (all 35 retained combos) and plug-in smoke tests for Stage1Forecaster."""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import src.stage1 as stage1_pkg
import src.stage1.registry as reg
from src.data.embedding_providers import HFTransformerEmbeddingProvider
from src.models.quantile_losses import STAGE1_QUANTILES
from src.models.text_mil import SetTransformerTextEncoder
from src.stage1 import (
    AsymHARScaleHead,
    DirectIQFQuantileHead,
    FusionProtocol,
    IdentityFusion,
    LinearQuantileHead,
    MSGCAFusion,
    QuantileHeadProtocol,
    RevINSqrtHScaleHead,
    ScaleHeadProtocol,
    Stage1Forecaster,
    TimeMMDFusion,
    TSBackboneProtocol,
    apply_excess_loss_ogm_ge,
    build_stage1_from_legacy_combo,
    compute_causal_revin_regime_stats,
    get_backbone_cls,
    get_fusion_cls,
    get_head_cls,
    get_scale_head_cls,
    list_backbones,
    list_embedding_providers,
    list_fusions,
    list_heads,
    list_scale_heads,
    list_text_aggregators,
    register_backbone,
)
from src.stage1.golden_snapshot import (
    RETAINED_AGGREGATORS,
    RETAINED_BACKBONES,
    RETAINED_FUSIONS,
    build_synthetic_golden_batch,
    generate_or_load_golden_snapshot,
    iter_canonical_golden_combos,
    lookup_golden_combo,
    pinball_loss,
)

pytestmark = pytest.mark.smoke


def _total_l2_grad_norm(params: Sequence[nn.Parameter]) -> float:
    sq_sum = 0.0
    for param in params:
        if param.grad is not None:
            val = float(torch.linalg.vector_norm(param.grad.detach().float()).item())
            sq_sum += val * val
    return math.sqrt(sq_sum)


def test_stage1_package_registries_protocols_and_no_side_channels() -> None:
    """Verify public Stage 1 registrations, runtime protocols, and zero inspect/side-channel hacks."""
    assert {"dlinear", "patchtst", "itransformer", "timemixer", "timexer"}.issubset(
        set(list_backbones())
    )
    assert {"none", "timemmd", "msgca"}.issubset(set(list_fusions()))
    assert {"direct_iqf", "linear"}.issubset(set(list_heads()))
    assert {"asym_har_v2", "revin_sqrt_h"}.issubset(set(list_scale_heads()))
    assert {"finbert", "hf_transformer", "precomputed"}.issubset(
        set(list_embedding_providers())
    )
    assert {"naive_mean", "gated_mil", "set_transformer"}.issubset(
        set(list_text_aggregators())
    )

    assert isinstance(DirectIQFQuantileHead(d_in=32), QuantileHeadProtocol)
    assert isinstance(LinearQuantileHead(d_in=32), QuantileHeadProtocol)
    assert isinstance(AsymHARScaleHead(horizon=10, d_enc=32), ScaleHeadProtocol)
    assert isinstance(RevINSqrtHScaleHead(horizon=10), ScaleHeadProtocol)
    assert isinstance(IdentityFusion(), FusionProtocol)
    assert isinstance(TimeMMDFusion(seq_len=16, horizon=10), FusionProtocol)
    assert isinstance(MSGCAFusion(d_token=32, seq_len=16, horizon=10), FusionProtocol)

    stage1_dir = Path(stage1_pkg.__file__).resolve().parent
    for fname in ("__init__.py", "heads.py", "fusions.py", "forecaster.py", "legacy_bridge.py"):
        source = (stage1_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "signature", f"Forbidden inspect.signature usage in {fname}"
                assert not node.attr.startswith("_latest_"), (
                    f"Forbidden mutable _latest_* side-channel in {fname}: {node.attr}"
                )


def test_all_35_combos_5step_golden_parity_and_45_triple_lookup() -> None:
    """Hard Exit Gate: verify <1e-6 5-step q_hat, sigma_h, loss and <1e-5 grad_norm parity on all 35 combos."""
    snapshot = generate_or_load_golden_snapshot()
    assert len(snapshot) == 35

    # Verify lookup across all 45 (5 x 3 x 3) triples resolves cleanly
    for bb in RETAINED_BACKBONES:
        uni_ref = lookup_golden_combo(snapshot, bb, "none", "none")
        for fus in RETAINED_FUSIONS:
            for agg in RETAINED_AGGREGATORS:
                entry = lookup_golden_combo(snapshot, bb, fus, agg)
                if fus == "none":
                    assert entry is uni_ref
                else:
                    assert entry["q_hat_steps"].shape == (5, 4, 10, len(STAGE1_QUANTILES))

    batch = build_synthetic_golden_batch(seed=42)
    x_endo = batch["x_endo"]
    x_exo = batch["x_exo"]
    y_target = batch["y_target"]
    revin_mu = batch["revin_mu"]
    revin_sigma = batch["revin_sigma"]
    bag_embs = batch["bag_embs"]
    bag_mask = batch["bag_mask"]
    msg_count = batch["msg_count"]
    bag_age_hours = batch["bag_age_hours"]
    bag_is_offhours = batch["bag_is_offhours"]
    regime_stats = compute_causal_revin_regime_stats(x_endo, revin_sigma=revin_sigma)

    max_q_err_all = 0.0
    max_sig_err_all = 0.0
    max_loss_err_all = 0.0
    max_gnorm_err_all = 0.0

    canonical_combos = iter_canonical_golden_combos()
    assert len(canonical_combos) == 35

    for bb, fus, agg in canonical_combos:
        golden = lookup_golden_combo(snapshot, bb, fus, agg)
        forecaster = build_stage1_from_legacy_combo(bb, fus, agg, seed=42)
        forecaster.train()

        groups = forecaster.parameter_groups()
        all_trainable = [p for p in forecaster.parameters() if p.requires_grad]
        assert sum(len(v) for v in groups.values()) == len(all_trainable)
        if fus == "none":
            assert len(groups["text_fusion"]) == 0
        else:
            assert len(groups["text_fusion"]) > 0

        optimizer = torch.optim.AdamW(all_trainable, lr=1e-3, weight_decay=1e-4)

        q_steps: list[np.ndarray] = []
        sig_steps: list[np.ndarray] = []
        loss_steps: list[float] = []
        gnorm_steps: list[float] = []

        for step_idx in range(5):
            optimizer.zero_grad(set_to_none=True)
            out = forecaster(
                x_endo,
                x_exo,
                bag_embs=bag_embs if fus != "none" else None,
                bag_mask=bag_mask if fus != "none" else None,
                msg_count=msg_count if fus != "none" else None,
                bag_age_hours=bag_age_hours if fus != "none" else None,
                bag_is_offhours=bag_is_offhours if fus != "none" else None,
                revin_mu=revin_mu,
                revin_sigma=revin_sigma,
                regime_stats=regime_stats,
            )
            assert out.q_hat.shape == (4, 10, len(STAGE1_QUANTILES))
            assert out.sigma_h.shape == (4, 10)
            assert torch.isfinite(out.q_hat).all()
            assert torch.isfinite(out.sigma_h).all()

            loss = pinball_loss(out.q_hat, y_target, quantiles=STAGE1_QUANTILES)
            loss.backward()

            gnorm = _total_l2_grad_norm(all_trainable)
            if step_idx == 0:
                # Golden group order: ("backbone", "head", "scale", "fusion", "aggregator")
                g_ref = golden["step0_group_grad_norms"]
                assert abs(_total_l2_grad_norm(groups["backbone"]) - float(g_ref[0])) < 1e-5
                assert abs(_total_l2_grad_norm(groups["head"]) - float(g_ref[1])) < 1e-5
                assert abs(_total_l2_grad_norm(groups["scale"]) - float(g_ref[2])) < 1e-5
                expected_tf_norm = math.hypot(float(g_ref[3]), float(g_ref[4]))
                assert abs(_total_l2_grad_norm(groups["text_fusion"]) - expected_tf_norm) < 1e-5

            optimizer.step()

            q_steps.append(out.q_hat.detach().cpu().to(dtype=torch.float32).numpy())
            sig_steps.append(out.sigma_h.detach().cpu().to(dtype=torch.float32).numpy())
            loss_steps.append(float(loss.detach().cpu().item()))
            gnorm_steps.append(float(gnorm))

        new_q_hat = np.stack(q_steps, axis=0)
        new_sigma_h = np.stack(sig_steps, axis=0)
        new_loss = np.asarray(loss_steps, dtype=np.float32)
        new_grad_norms = np.asarray(gnorm_steps, dtype=np.float32)

        q_err = float(np.max(np.abs(new_q_hat - golden["q_hat_steps"])))
        sig_err = float(np.max(np.abs(new_sigma_h - golden["sigma_h_steps"])))
        loss_err = float(np.max(np.abs(new_loss - golden["loss_steps"])))
        gnorm_err = float(np.max(np.abs(new_grad_norms - golden["grad_norms"])))

        max_q_err_all = max(max_q_err_all, q_err)
        max_sig_err_all = max(max_sig_err_all, sig_err)
        max_loss_err_all = max(max_loss_err_all, loss_err)
        max_gnorm_err_all = max(max_gnorm_err_all, gnorm_err)

        combo_tag = f"({bb}, {fus}, {agg})"
        assert q_err < 1e-6, f"{combo_tag} q_hat diff {q_err:.3e} >= 1e-6"
        assert sig_err < 1e-6, f"{combo_tag} sigma_h diff {sig_err:.3e} >= 1e-6"
        assert loss_err < 1e-6, f"{combo_tag} loss diff {loss_err:.3e} >= 1e-6"
        assert gnorm_err < 1e-5, f"{combo_tag} grad_norms diff {gnorm_err:.3e} >= 1e-5"

    assert max_q_err_all < 1e-6
    assert max_sig_err_all < 1e-6
    assert max_loss_err_all < 1e-6
    assert max_gnorm_err_all < 1e-5


def test_forward_panel_parameter_groups_and_alt_heads_smoke() -> None:
    """Verify forward_panel [2, 3, 60, 1], valid_mask, Linear/RevINSqrtH heads, and all-empty grad safety."""
    forecaster = build_stage1_from_legacy_combo("patchtst", "timemmd", "naive_mean", seed=42)
    forecaster.train()

    groups = forecaster.parameter_groups()
    assert set(groups.keys()) == {"backbone", "head", "scale", "text_fusion"}
    group_id_sets = [set(map(id, plist)) for plist in groups.values()]
    for i in range(len(group_id_sets)):
        for j in range(i + 1, len(group_id_sets)):
            assert not (group_id_sets[i] & group_id_sets[j])
    union_ids = set().union(*group_id_sets)
    assert union_ids == {id(p) for p in forecaster.parameters() if p.requires_grad}

    b_dates, k_assets = 2, 3
    flat_batch = build_synthetic_golden_batch(seed=7, batch_size=b_dates * k_assets)
    x_endo_p = flat_batch["x_endo"].reshape(b_dates, k_assets, 60, 1)
    x_exo_p = flat_batch["x_exo"].reshape(b_dates, k_assets, 60, 12)
    bag_embs_p = flat_batch["bag_embs"].reshape(b_dates, k_assets, 60, 4, 768)
    bag_mask_p = flat_batch["bag_mask"].reshape(b_dates, k_assets, 60, 4)
    msg_count_p = flat_batch["msg_count"].reshape(b_dates, k_assets, 60)
    revin_mu_p = flat_batch["revin_mu"].reshape(b_dates, k_assets)
    revin_sigma_p = flat_batch["revin_sigma"].reshape(b_dates, k_assets)
    y_panel = flat_batch["y_target"].reshape(b_dates, k_assets, 10)
    valid_mask_p = torch.tensor([[True, True, False], [True, False, True]], dtype=torch.bool)

    out_panel = forecaster.forward_panel(
        x_endo_p,
        x_exo_p,
        bag_embs=bag_embs_p,
        bag_mask=bag_mask_p,
        msg_count=msg_count_p,
        revin_mu=revin_mu_p,
        revin_sigma=revin_sigma_p,
        valid_mask=valid_mask_p,
    )
    n_q = len(STAGE1_QUANTILES)
    assert out_panel.q_hat.shape == (b_dates, k_assets, 10, n_q)
    assert out_panel.sigma_h.shape == (b_dates, k_assets, 10)
    assert out_panel.valid_mask is not None and torch.equal(out_panel.valid_mask, valid_mask_p)
    assert "branch_preds" in out_panel.diagnostics
    assert out_panel.diagnostics["branch_preds"]["q_hat_txt_live"].shape == (
        b_dates,
        k_assets,
        10,
        n_q,
    )

    out_flat_ref = forecaster(
        flat_batch["x_endo"],
        flat_batch["x_exo"],
        bag_embs=flat_batch["bag_embs"],
        bag_mask=flat_batch["bag_mask"],
        msg_count=flat_batch["msg_count"],
        revin_mu=flat_batch["revin_mu"],
        revin_sigma=flat_batch["revin_sigma"],
    )
    torch.testing.assert_close(
        out_panel.q_hat,
        out_flat_ref.q_hat.reshape(b_dates, k_assets, 10, n_q),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        out_panel.sigma_h,
        out_flat_ref.sigma_h.reshape(b_dates, k_assets, 10),
        atol=1e-6,
        rtol=1e-6,
    )

    masked_loss = pinball_loss(out_panel.q_hat[valid_mask_p], y_panel[valid_mask_p])
    assert torch.isfinite(masked_loss)
    forecaster.zero_grad(set_to_none=True)
    masked_loss.backward()
    assert _total_l2_grad_norm(groups["backbone"]) > 0.0
    assert _total_l2_grad_norm(groups["head"]) > 0.0
    assert _total_l2_grad_norm(groups["scale"]) > 0.0

    # LinearQuantileHead + RevINSqrtHScaleHead + all-empty batch zero-touch grad safety
    torch.manual_seed(11)
    bb_cls = get_backbone_cls("dlinear")
    lin_head_cls = get_head_cls("linear")
    sqrt_scale_cls = get_scale_head_cls("revin_sqrt_h")
    fus_cls = get_fusion_cls("msgca")
    bb_inst = bb_cls(seq_len=16, d_endo=1, d_exo=4, d_model=16)
    alt_model = Stage1Forecaster(
        backbone=bb_inst,
        quantile_head=lin_head_cls(d_in=bb_inst.d_repr, horizon=10),
        scale_head=sqrt_scale_cls(horizon=10),
        fusion=fus_cls(
            d_token=bb_inst.d_token,
            seq_len=16,
            horizon=10,
            d_text=17,
            n_heads=4,
            enable_text_aux=True,
        ),
    )
    x_e2 = torch.randn(2, 16, 1)
    x_x2 = torch.randn(2, 16, 4)
    x_t_empty = torch.zeros(2, 16, 17)
    mu2 = torch.zeros(2)
    sig2 = torch.tensor([0.02, 0.03], dtype=torch.float32)

    alt_model.train()
    out_empty = alt_model(x_e2, x_x2, x_text=x_t_empty, revin_mu=mu2, revin_sigma=sig2)
    loss_alt = pinball_loss(out_empty.q_hat, torch.randn(2, 10))
    loss_alt.backward()
    for name, p in alt_model.named_parameters():
        if p.requires_grad and not name.startswith("fusion.text_aux_head."):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    alt_model.eval()
    with torch.no_grad():
        out_eval = alt_model(x_e2, x_x2, x_text=x_t_empty, revin_mu=mu2, revin_sigma=sig2)
    assert float(torch.diff(out_eval.q_hat, dim=-1).min().item()) >= 0.0


def test_apply_excess_loss_ogm_ge_modulates_dominant_modality() -> None:
    """Verify functional apply_excess_loss_ogm_ge attenuates dominant modality gradients cleanly."""
    torch.manual_seed(42)
    batch2 = build_synthetic_golden_batch(seed=42, batch_size=2)
    forecaster = build_stage1_from_legacy_combo("dlinear", "timemmd", "naive_mean", seed=42)
    n_q = len(STAGE1_QUANTILES)
    med_indices = [h * n_q + 7 for h in range(10)]

    with torch.no_grad():
        assert isinstance(forecaster.fusion, TimeMMDFusion)
        assert isinstance(forecaster.quantile_head, DirectIQFQuantileHead)
        forecaster.fusion.weight_text.fill_(0.25)
        assert forecaster.quantile_head.out_proj.bias is not None
        forecaster.quantile_head.out_proj.bias[med_indices] = 30.0

    forecaster.train()
    groups = forecaster.parameter_groups()

    out = forecaster(
        batch2["x_endo"],
        batch2["x_exo"],
        bag_embs=batch2["bag_embs"],
        bag_mask=batch2["bag_mask"],
        msg_count=batch2["msg_count"],
        revin_mu=batch2["revin_mu"],
        revin_sigma=batch2["revin_sigma"],
    )
    assert "branch_preds" in out.diagnostics
    y_pos = out.diagnostics["branch_preds"]["q_hat_ts_det"][:, :, 7].detach().clone()

    loss = pinball_loss(out.q_hat, y_pos)
    forecaster.zero_grad(set_to_none=True)
    loss.backward()

    bb_norm_before = _total_l2_grad_norm(groups["backbone"])
    tf_norm_before = _total_l2_grad_norm(groups["text_fusion"])
    assert bb_norm_before > 0.0 and tf_norm_before > 0.0

    ogm_stats = apply_excess_loss_ogm_ge(
        out,
        y_pos,
        groups,
        ogm_alpha=0.8,
        k_min=0.5,
        ge_std=0.0,
    )
    assert ogm_stats["active"] == 1.0
    assert ogm_stats["loss_ts"] < ogm_stats["loss_null"]
    assert ogm_stats["rho_ts_excess"] > 1.0
    assert 0.5 <= ogm_stats["k_ts"] < 1.0
    assert ogm_stats["k_text"] == 1.0

    bb_norm_after = _total_l2_grad_norm(groups["backbone"])
    tf_norm_after = _total_l2_grad_norm(groups["text_fusion"])
    assert abs(bb_norm_after - bb_norm_before * ogm_stats["k_ts"]) < 1e-5
    assert abs(tf_norm_after - tf_norm_before) < 1e-6

    # Conversely, let text branch predict a negative shock better than both null prior and TS
    with torch.no_grad():
        forecaster.quantile_head.out_proj.bias.zero_()
        txt_linear = forecaster.fusion.text_head[1]
        assert isinstance(txt_linear, nn.Linear) and txt_linear.bias is not None
        txt_linear.bias[med_indices] = -3.0

    out_neg = forecaster(
        batch2["x_endo"],
        batch2["x_exo"],
        bag_embs=batch2["bag_embs"],
        bag_mask=batch2["bag_mask"],
        msg_count=batch2["msg_count"],
        revin_mu=batch2["revin_mu"],
        revin_sigma=batch2["revin_sigma"],
    )
    y_neg = out_neg.diagnostics["branch_preds"]["q_hat_txt_live"][:, :, 7].detach().clone()
    loss_neg = pinball_loss(out_neg.q_hat, y_neg)
    forecaster.zero_grad(set_to_none=True)
    loss_neg.backward()

    gen = torch.Generator().manual_seed(123)
    ogm_txt_dom = apply_excess_loss_ogm_ge(
        out_neg,
        y_neg,
        groups,
        ogm_alpha=0.8,
        k_min=0.5,
        ge_std=1e-5,
        generator=gen,
    )
    assert ogm_txt_dom["active"] == 1.0
    assert ogm_txt_dom["loss_txt"] < ogm_txt_dom["loss_null"]
    assert ogm_txt_dom["rho_ts_excess"] < 1.0
    assert ogm_txt_dom["k_ts"] == 1.0
    assert 0.5 <= ogm_txt_dom["k_text"] < 1.0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in groups["text_fusion"]
    )


def test_custom_external_backbone_and_384d_hf_embedding_plugin_smoke() -> None:
    """Plug in a custom @register_backbone('dummy_sota') and offline 384D HF provider -> SetTransformer -> Stage1Forecaster."""

    class _Offline384Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(512, 384)
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del attention_mask
            return self.emb(input_ids % 512)

    try:

        @register_backbone("dummy_sota")
        class _DummySOTABackbone(nn.Module):
            def __init__(
                self,
                seq_len: int = 16,
                d_endo: int = 1,
                d_exo: int = 4,
                d_model: int = 24,
            ) -> None:
                super().__init__()
                self.seq_len = seq_len
                self.d_endo = d_endo
                self.d_exo = d_exo
                self.d_token: int = d_model
                self.d_repr: int = d_model
                self.in_proj = nn.Linear(d_endo + d_exo, d_model)
                self.temporal_mix = nn.Linear(seq_len, 4)

            def encode_tokens(
                self,
                x_endo: torch.Tensor,
                x_exo: torch.Tensor | None = None,
            ) -> torch.Tensor:
                bsz = x_endo.size(0)
                exo = (
                    x_endo.new_zeros((bsz, self.seq_len, self.d_exo))
                    if x_exo is None
                    else x_exo
                )
                feat = torch.tanh(self.in_proj(torch.cat([x_endo, exo], dim=-1)))  # [B, L, D]
                tokens = self.temporal_mix(feat.transpose(1, 2)).transpose(1, 2)  # [B, 4, D]
                assert tokens.shape == (bsz, 4, self.d_token)
                return tokens

            def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
                out = tokens.mean(dim=1)  # [B, D]
                assert out.shape == (tokens.size(0), self.d_repr)
                return out

        torch.manual_seed(42)
        sota_cls = get_backbone_cls("dummy_sota")
        sota_bb = sota_cls(seq_len=16, d_endo=1, d_exo=4, d_model=24)
        assert isinstance(sota_bb, TSBackboneProtocol)

        provider = HFTransformerEmbeddingProvider(
            model_name="offline/bge-small-384",
            raw_dim=384,
            pooling_mode="mean",
            normalize_l2=True,
            device="cpu",
            encoder=_Offline384Encoder(),
        )
        headlines = [
            "Earnings beat consensus estimates",
            "Guidance raised for Q4 semiconductor demand",
            "",
            "Federal Reserve signals steady rate path",
        ]
        vecs_np = provider.encode_texts(headlines)
        assert vecs_np.shape == (4, 384) and vecs_np.dtype == np.float32
        assert np.all(vecs_np[2] == 0.0)

        # Build batch_size=2, seq_len=16, max_bag=2, raw_dim=384 (b=0 empty news, b=1 active news)
        bag_embs = torch.zeros((2, 16, 2, 384), dtype=torch.float32)
        bag_mask = torch.zeros((2, 16, 2), dtype=torch.bool)
        bag_embs[1, -2, 0] = torch.from_numpy(vecs_np[0])
        bag_embs[1, -2, 1] = torch.from_numpy(vecs_np[1])
        bag_mask[1, -2, :2] = True
        bag_embs[1, -1, 0] = torch.from_numpy(vecs_np[3])
        bag_mask[1, -1, 0] = True
        msg_count = bag_mask.to(dtype=torch.float32).sum(dim=-1)

        text_agg = SetTransformerTextEncoder(
            raw_dim=384,
            d_bot=24,
            d_out=16,
            n_heads=4,
            n_seeds=2,
            dropout=0.0,
        )
        fusion = MSGCAFusion(
            d_token=sota_bb.d_token,
            seq_len=16,
            horizon=10,
            d_text=text_agg.out_dim,
            n_heads=4,
            dropout=0.0,
            msgca_gate_init=0.1,
            use_news_scale=True,
        )
        q_head = DirectIQFQuantileHead(
            d_in=sota_bb.d_repr,
            horizon=10,
            hidden_dim=32,
            dropout=0.0,
        )
        s_head = AsymHARScaleHead(
            horizon=10,
            hidden_dim=16,
            d_enc=sota_bb.d_repr,
            use_news_scale=True,
        )
        forecaster = Stage1Forecaster(
            backbone=sota_bb,
            quantile_head=q_head,
            scale_head=s_head,
            fusion=fusion,
            text_aggregator=text_agg,
        )
        forecaster.train()

        x_endo = torch.randn(2, 16, 1)
        x_exo = torch.randn(2, 16, 4)
        revin_mu = torch.tensor([0.0002, -0.0001], dtype=torch.float32)
        revin_sigma = torch.tensor([0.015, 0.022], dtype=torch.float32)
        y_target = torch.randn(2, 10) * 0.02

        out = forecaster(
            x_endo,
            x_exo,
            bag_embs=bag_embs,
            bag_mask=bag_mask,
            msg_count=msg_count,
            revin_mu=revin_mu,
            revin_sigma=revin_sigma,
        )
        assert out.q_hat.shape == (2, 10, len(STAGE1_QUANTILES))
        assert out.sigma_h.shape == (2, 10)
        assert torch.isfinite(out.q_hat).all()
        assert torch.isfinite(out.sigma_h).all()
        assert float(torch.diff(out.q_hat, dim=-1).min().item()) > 0.0

        loss = pinball_loss(out.q_hat, y_target)
        assert torch.isfinite(loss)
        forecaster.zero_grad(set_to_none=True)
        loss.backward()

        groups = forecaster.parameter_groups()
        for grp_name, plist in groups.items():
            gnorm = _total_l2_grad_norm(plist)
            assert math.isfinite(gnorm) and gnorm > 0.0, (
                f"Expected positive finite grad norm on {grp_name}, got {gnorm}"
            )
    finally:
        reg._BACKBONE_REGISTRY.pop("dummy_sota", None)
