"""Contract suite 05: Stage1Forecaster forward/forward_panel, parameter_groups, AST purity, and hooks."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import src.stage1 as stage1_pkg
from src.models.quantile_losses import STAGE1_QUANTILES, pinball_loss
from src.stage1 import (
    build_clean_golden_forecaster,
    build_synthetic_golden_batch,
)

pytestmark = pytest.mark.smoke


def _group_norm(params: list[nn.Parameter]) -> float:
    return math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None))


def test_stage1_ast_has_zero_inspect_signature_and_zero_latest_side_channels() -> None:
    stage1_dir = Path(stage1_pkg.__file__).resolve().parent
    py_files = sorted(stage1_dir.glob("*.py"))
    assert len(py_files) >= 5

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "signature", f"Forbidden inspect.signature in {py_path.name}"
                assert not node.attr.startswith("_latest_"), (
                    f"Forbidden mutable _latest_* side-channel in {py_path.name}: {node.attr}"
                )


def test_stage1_forecaster_forward_panel_and_disjoint_parameter_groups() -> None:
    forecaster = build_clean_golden_forecaster("patchtst", "timemmd", "naive_mean", seed=42, init_weights_path=None)
    forecaster.train()

    groups = forecaster.parameter_groups()
    assert set(groups.keys()) == {"backbone", "head", "scale", "text_fusion"}
    id_sets = [set(map(id, plist)) for plist in groups.values()]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert not (id_sets[i] & id_sets[j]), "Overlapping parameters between groups"
    assert set().union(*id_sets) == {id(p) for p in forecaster.parameters() if p.requires_grad}

    b_dates, k_assets = 2, 3
    flat = build_synthetic_golden_batch(seed=7, batch_size=b_dates * k_assets)
    x_endo_p = flat["x_endo"].reshape(b_dates, k_assets, 60, 1)  # [B=2, K=3, L=60, d_endo=1]
    x_exo_p = flat["x_exo"].reshape(b_dates, k_assets, 60, 12)  # [B=2, K=3, L=60, d_exo=12]
    bag_embs_p = flat["bag_embs"].reshape(b_dates, k_assets, 60, 4, 768)
    bag_mask_p = flat["bag_mask"].reshape(b_dates, k_assets, 60, 4)
    msg_cnt_p = flat["msg_count"].reshape(b_dates, k_assets, 60)
    mu_p = flat["revin_mu"].reshape(b_dates, k_assets)
    sig_p = flat["revin_sigma"].reshape(b_dates, k_assets)
    y_p = flat["y_target"].reshape(b_dates, k_assets, 10)
    valid_p = torch.tensor([[True, True, False], [True, False, True]], dtype=torch.bool)

    out_panel = forecaster.forward_panel(
        x_endo_p, x_exo_p, bag_embs=bag_embs_p, bag_mask=bag_mask_p,
        msg_count=msg_cnt_p, revin_mu=mu_p, revin_sigma=sig_p, valid_mask=valid_p,
    )
    n_q = len(STAGE1_QUANTILES)
    assert out_panel.q_hat.shape == (b_dates, k_assets, 10, n_q)
    assert out_panel.sigma_h.shape == (b_dates, k_assets, 10)
    assert out_panel.valid_mask is not None and torch.equal(out_panel.valid_mask, valid_p)
    assert out_panel.diagnostics["branch_preds"]["q_hat_txt_live"].shape == (b_dates, k_assets, 10, n_q)

    out_flat = forecaster(
        flat["x_endo"], flat["x_exo"], bag_embs=flat["bag_embs"], bag_mask=flat["bag_mask"],
        msg_count=flat["msg_count"], revin_mu=flat["revin_mu"], revin_sigma=flat["revin_sigma"],
    )
    torch.testing.assert_close(out_panel.q_hat, out_flat.q_hat.reshape(b_dates, k_assets, 10, n_q), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_panel.sigma_h, out_flat.sigma_h.reshape(b_dates, k_assets, 10), atol=1e-6, rtol=1e-6)

    loss = pinball_loss(out_panel.q_hat[valid_p], y_p[valid_p])
    assert torch.isfinite(loss)
    forecaster.zero_grad(set_to_none=True)
    loss.backward()
    assert _group_norm(groups["backbone"]) > 0.0
    assert _group_norm(groups["head"]) > 0.0
    assert _group_norm(groups["scale"]) > 0.0

    forecaster.eval()
    with torch.no_grad():
        out_eval = forecaster.forward_panel(
            x_endo_p, x_exo_p, bag_embs=bag_embs_p, bag_mask=bag_mask_p,
            msg_count=msg_cnt_p, revin_mu=mu_p, revin_sigma=sig_p, valid_mask=valid_p,
        )
    assert float(torch.diff(out_eval.q_hat, dim=-1).min().item()) >= 0.0


@pytest.mark.parametrize("fusion_name", ["msgca", "timemmd"])
def test_register_forward_hook_fires_on_all_five_submodules(fusion_name: str) -> None:
    forecaster = build_clean_golden_forecaster("patchtst", fusion_name, "set_transformer", seed=42, init_weights_path=None)
    assert forecaster.text_aggregator is not None

    fired: dict[str, int] = {k: 0 for k in ("backbone", "text_aggregator", "fusion", "quantile_head", "scale_head")}
    handles = []
    submodules: dict[str, nn.Module] = {
        "backbone": forecaster.backbone,
        "text_aggregator": forecaster.text_aggregator,
        "fusion": forecaster.fusion,
        "quantile_head": forecaster.quantile_head,
        "scale_head": forecaster.scale_head,
    }
    for name, mod in submodules.items():
        def _make_hook(key: str) -> Any:
            def _hook(_m: nn.Module, _inp: Any, _out: Any) -> None:
                fired[key] += 1
            return _hook
        handles.append(mod.register_forward_hook(_make_hook(name)))

    try:
        batch = build_synthetic_golden_batch(seed=11, batch_size=2)
        forecaster.train()
        out = forecaster(
            batch["x_endo"], batch["x_exo"], bag_embs=batch["bag_embs"], bag_mask=batch["bag_mask"],
            msg_count=batch["msg_count"], bag_age_hours=batch["bag_age_hours"],
            bag_is_offhours=batch["bag_is_offhours"], revin_mu=batch["revin_mu"], revin_sigma=batch["revin_sigma"],
        )
        assert out.q_hat.shape == (2, 10, len(STAGE1_QUANTILES))
        for name, count in fired.items():
            assert count == 1, f"{fusion_name}: expected forward hook on {name} to fire once, got {count}"
    finally:
        for handle in handles:
            handle.remove()
