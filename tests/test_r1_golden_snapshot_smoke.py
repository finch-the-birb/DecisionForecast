"""Sprint R1 Phase 0 deterministic golden snapshot smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.quantile_losses import STAGE1_QUANTILES
from src.stage1.golden_snapshot import (
    DEFAULT_GOLDEN_PATH,
    GOLDEN_GRAD_GROUPS,
    RETAINED_AGGREGATORS,
    RETAINED_BACKBONES,
    RETAINED_FUSIONS,
    build_legacy_combo,
    build_synthetic_golden_batch,
    generate_or_load_golden_snapshot,
    iter_canonical_golden_combos,
    lookup_golden_combo,
    pinball_loss,
    resolve_golden_key,
    run_legacy_5step_trajectory,
)

pytestmark = pytest.mark.smoke


def test_golden_grid_keys_and_synthetic_batch_contracts() -> None:
    """Verify 35 unique canonical combos cover all 45 5x3x3 triples and batch edge cases."""
    canonical = iter_canonical_golden_combos()
    assert len(canonical) == 35
    canonical_keys = {resolve_golden_key(bb, fus, agg) for bb, fus, agg in canonical}
    assert len(canonical_keys) == 35

    # All 45 (5 x 3 x 3) triples resolve onto the 35 canonical keys
    resolved_45 = {
        resolve_golden_key(bb, fus, agg)
        for bb in RETAINED_BACKBONES
        for fus in RETAINED_FUSIONS
        for agg in RETAINED_AGGREGATORS
    }
    assert resolved_45 == canonical_keys

    with pytest.raises(ValueError, match="Unknown backbone_name"):
        resolve_golden_key("unknown_bb", "none", "none")
    with pytest.raises(ValueError, match="Unknown fusion_name"):
        resolve_golden_key("dlinear", "unknown_fus", "none")
    with pytest.raises(ValueError, match="requires aggregator_name"):
        resolve_golden_key("dlinear", "msgca", "none")

    batch = build_synthetic_golden_batch(seed=42)
    assert batch["x_endo"].shape == (4, 60, 1)
    assert batch["x_exo"].shape == (4, 60, 12)
    assert batch["y_target"].shape == (4, 10)
    assert batch["revin_mu"].shape == (4,)
    assert batch["revin_sigma"].shape == (4,)
    assert bool(((batch["revin_sigma"] >= 0.01) & (batch["revin_sigma"] <= 0.035)).all())
    assert batch["bag_embs"].shape == (4, 60, 4, 768)
    assert batch["bag_mask"].shape == (4, 60, 4) and batch["bag_mask"].dtype == torch.bool
    assert batch["msg_count"].shape == (4, 60)
    assert batch["bag_age_hours"].shape == (4, 60, 4)
    assert batch["bag_is_offhours"].shape == (4, 60, 4)

    # b=0: 100% empty-news window
    assert not bool(batch["bag_mask"][0].any())
    assert float(batch["msg_count"][0].sum().item()) == 0.0

    # b=1: sparse news (exactly 3 active days)
    active_days_b1 = int((batch["msg_count"][1] > 0).sum().item())
    assert active_days_b1 == 3

    # b=2, 3: dense news across days with ages (>24h carryover present) and off-hours flags
    for b_idx in (2, 3):
        assert int((batch["msg_count"][b_idx] > 0).sum().item()) >= 20
        assert float(batch["bag_age_hours"][b_idx].max().item()) > 24.0
        assert float(batch["bag_is_offhours"][b_idx].sum().item()) > 0.0


def test_golden_snapshot_generation_reproducibility_and_invariants(tmp_path: Path) -> None:
    """Generate DEFAULT_GOLDEN_PATH .npz, verify <1e-7 self-reproducibility and all invariants."""
    snapshot_main = generate_or_load_golden_snapshot(DEFAULT_GOLDEN_PATH, force_rebuild=True)
    assert DEFAULT_GOLDEN_PATH.is_file(), f"Missing golden snapshot at {DEFAULT_GOLDEN_PATH}"
    assert len(snapshot_main) == 35

    # Reloading from disk without rebuild and regenerating into tmp_path must match to < 1e-7
    snapshot_cached = generate_or_load_golden_snapshot(DEFAULT_GOLDEN_PATH, force_rebuild=False)
    regen_path = tmp_path / "stage1_golden_s42_regen.npz"
    snapshot_regen = generate_or_load_golden_snapshot(regen_path, force_rebuild=True)
    assert regen_path.is_file()

    n_q = len(STAGE1_QUANTILES)
    for combo_key, entry in snapshot_main.items():
        q_hat = entry["q_hat_steps"]
        sigma_h = entry["sigma_h_steps"]
        losses = entry["loss_steps"]
        gnorms = entry["grad_norms"]
        g0 = entry["step0_grad_norm"]
        grp0 = entry["step0_group_grad_norms"]

        assert q_hat.shape == (5, 4, 10, n_q), f"Bad q_hat shape for {combo_key}: {q_hat.shape}"
        assert sigma_h.shape == (5, 4, 10), f"Bad sigma_h shape for {combo_key}: {sigma_h.shape}"
        assert losses.shape == (5,), f"Bad loss_steps shape for {combo_key}: {losses.shape}"
        assert gnorms.shape == (5,), f"Bad grad_norms shape for {combo_key}: {gnorms.shape}"
        assert g0.shape == (1,)
        assert grp0.shape == (len(GOLDEN_GRAD_GROUPS),)

        for field, arr in entry.items():
            assert np.isfinite(arr).all(), f"Non-finite {field} in {combo_key}"
            max_diff_regen = float(np.max(np.abs(arr - snapshot_regen[combo_key][field])))
            max_diff_cache = float(np.max(np.abs(arr - snapshot_cached[combo_key][field])))
            assert max_diff_regen < 1e-7, (
                f"Self-reproducibility failed for {combo_key}.{field}: {max_diff_regen:.3e}"
            )
            assert max_diff_cache < 1e-7, (
                f"Cached reload mismatch for {combo_key}.{field}: {max_diff_cache:.3e}"
            )

        # Strictly positive horizon volatility scales
        assert bool((sigma_h > 0.0).all()), f"Non-positive sigma_h in {combo_key}"

        # Zero quantile crossings across all 5 steps, batch items, and horizons
        q_diffs = np.diff(q_hat, axis=-1)
        min_q_diff = float(np.min(q_diffs))
        assert min_q_diff >= -1e-7, (
            f"Quantile crossing detected in {combo_key}: min_diff={min_q_diff:.3e}"
        )

        # Valid positive decreasing 5-step pinball loss & finite non-zero gradients
        assert bool((losses > 0.0).all()), f"Non-positive pinball loss in {combo_key}: {losses}"
        assert float(losses[-1]) < float(losses[0]), (
            f"Expected 5-step AdamW loss decrease for {combo_key}: {losses}"
        )
        assert bool((gnorms > 0.0).all()), f"Zero total grad norm in {combo_key}: {gnorms}"

        # Step-0 component group gradient checks: backbone, head, scale > 0; fusion > 0 if multimodal
        assert float(grp0[0]) > 0.0 and float(grp0[1]) > 0.0 and float(grp0[2]) > 0.0, (
            f"Expected positive backbone/head/scale step-0 grads in {combo_key}, got {grp0}"
        )
        if "__none__none" not in combo_key:
            assert float(grp0[3]) > 0.0, (
                f"Expected positive step-0 fusion gate grad in {combo_key}, got {grp0}"
            )

    # Empty-news invariance at Step 0 for sample b=0 across all 5 backbones x {timemmd, msgca} x 3 aggs
    for bb in RETAINED_BACKBONES:
        uni_entry = lookup_golden_combo(snapshot_main, bb, "none", "none")
        q_uni_b0 = uni_entry["q_hat_steps"][0, 0]  # [H, Q]
        sig_uni_b0 = uni_entry["sigma_h_steps"][0, 0]  # [H]

        for agg in RETAINED_AGGREGATORS:
            assert lookup_golden_combo(snapshot_main, bb, "none", agg) is uni_entry
            for fus in ("timemmd", "msgca"):
                mm_entry = lookup_golden_combo(snapshot_main, bb, fus, agg)
                q_mm_b0 = mm_entry["q_hat_steps"][0, 0]
                sig_mm_b0 = mm_entry["sigma_h_steps"][0, 0]

                q_err = float(np.max(np.abs(q_mm_b0 - q_uni_b0)))
                sig_err = float(np.max(np.abs(sig_mm_b0 - sig_uni_b0)))
                assert q_err < 1e-6, (
                    f"Empty-news Step-0 q_hat mismatch for ({bb}, {fus}, {agg}): {q_err:.3e}"
                )
                assert sig_err < 1e-6, (
                    f"Empty-news Step-0 sigma_h mismatch for ({bb}, {fus}, {agg}): {sig_err:.3e}"
                )


def test_one_batch_bsz2_multimodal_grad_flow_smoke() -> None:
    """1-batch (batch_size=2) synthetic smoke test verifying step-0 & step-1 aggregator grad flow."""
    batch2 = build_synthetic_golden_batch(seed=42, batch_size=2)
    traj = run_legacy_5step_trajectory(
        "patchtst",
        "msgca",
        "set_transformer",
        seed=42,
        n_steps=2,
        batch=batch2,
    )
    assert traj["q_hat_steps"].shape == (2, 2, 10, len(STAGE1_QUANTILES))
    assert traj["sigma_h_steps"].shape == (2, 2, 10)
    assert len(traj["step0_param_grad_norms"]) > 0

    # Verify post-step-0 live backward populates non-zero text aggregator gradients once gate opens
    model, text_agg = build_legacy_combo("timemixer", "timemmd", "gated_mil", seed=42)
    assert text_agg is not None
    model.train()
    text_agg.train()
    params = [p for p in model.parameters() if p.requires_grad] + [
        p for p in text_agg.parameters() if p.requires_grad
    ]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        x_txt = text_agg(
            batch2["bag_embs"],
            batch2["bag_mask"],
            batch2["msg_count"],
            bag_age_hours=batch2["bag_age_hours"],
            bag_is_offhours=batch2["bag_is_offhours"],
        )
        out = model(
            batch2["x_endo"],
            x_exo=batch2["x_exo"],
            x_text=x_txt,
            revin_mu=batch2["revin_mu"],
            revin_sigma=batch2["revin_sigma"],
        )
        loss = pinball_loss(out, batch2["y_target"])
        loss.backward()
        opt.step()

    agg_grads = [
        float(p.grad.detach().norm().item())
        for p in text_agg.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(agg_grads) > 0 and sum(agg_grads) > 0.0
