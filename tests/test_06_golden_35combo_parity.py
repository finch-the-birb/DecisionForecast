"""Contract suite 06: Decoupled 35-combo (45-triple) 5-step golden parity exit gate (< 1e-6)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

import src.stage1.golden_snapshot as gs_mod
from src.models.quantile_losses import STAGE1_QUANTILES
from src.stage1.golden_snapshot import (
    DEFAULT_GOLDEN_INIT_WEIGHTS_PATH,
    DEFAULT_GOLDEN_PATH,
    RETAINED_AGGREGATORS,
    RETAINED_BACKBONES,
    RETAINED_FUSIONS,
    build_synthetic_golden_batch,
    generate_or_load_golden_snapshot,
    iter_canonical_golden_combos,
    lookup_golden_combo,
    resolve_golden_key,
    run_stage1_5step_trajectory,
)

pytestmark = pytest.mark.smoke

FORBIDDEN_LEGACY_MODULES: frozenset[str] = frozenset({
    "src.models.timexer_qr",
    "src.models.timemixer_qr",
    "src.models.baselines_neural",
    "src.models.multimodal_fusion",
    "src.stage1.legacy_bridge",
})


def test_zero_legacy_imports_and_45_triple_canonical_resolution() -> None:
    gs_path = Path(gs_mod.__file__).resolve()
    tree = ast.parse(gs_path.read_text(encoding="utf-8"), filename=gs_path.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module not in FORBIDDEN_LEGACY_MODULES
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in FORBIDDEN_LEGACY_MODULES
    for mod_name in FORBIDDEN_LEGACY_MODULES:
        assert mod_name not in sys.modules

    canonical = iter_canonical_golden_combos()
    assert len(canonical) == 35
    canonical_keys = {resolve_golden_key(bb, fus, agg) for bb, fus, agg in canonical}
    assert len(canonical_keys) == 35

    resolved_45 = {
        resolve_golden_key(bb, fus, agg)
        for bb in RETAINED_BACKBONES
        for fus in RETAINED_FUSIONS
        for agg in RETAINED_AGGREGATORS
    }
    assert resolved_45 == canonical_keys

    with pytest.raises(ValueError):
        resolve_golden_key("unknown_bb", "none", "none")
    with pytest.raises(ValueError):
        resolve_golden_key("dlinear", "msgca", "none")


def test_all_35_combos_5step_golden_parity_and_empty_news_invariance() -> None:
    assert DEFAULT_GOLDEN_PATH.is_file(), f"Missing golden snapshot: {DEFAULT_GOLDEN_PATH}"
    assert DEFAULT_GOLDEN_INIT_WEIGHTS_PATH.is_file(), f"Missing golden init weights: {DEFAULT_GOLDEN_INIT_WEIGHTS_PATH}"

    snapshot = generate_or_load_golden_snapshot(DEFAULT_GOLDEN_PATH, force_rebuild=False)
    assert len(snapshot) == 35

    for bb in RETAINED_BACKBONES:
        uni_ref = lookup_golden_combo(snapshot, bb, "none", "none")
        for agg in RETAINED_AGGREGATORS:
            assert lookup_golden_combo(snapshot, bb, "none", agg) is uni_ref

    batch = build_synthetic_golden_batch(seed=42)
    assert not bool(batch["bag_mask"][0].any()) and float(batch["msg_count"][0].sum().item()) == 0.0

    n_q = len(STAGE1_QUANTILES)
    max_q_err = max_sig_err = max_loss_err = max_gnorm_err = 0.0

    for bb, fus, agg in iter_canonical_golden_combos():
        golden = lookup_golden_combo(snapshot, bb, fus, agg)
        traj = run_stage1_5step_trajectory(
            bb, fus, agg, seed=42, n_steps=5, batch=batch,
            init_weights_path=DEFAULT_GOLDEN_INIT_WEIGHTS_PATH,
        )
        new_q = traj["q_hat_steps"]
        new_sig = traj["sigma_h_steps"]
        new_loss = traj["loss_steps"]
        new_gnorm = traj["grad_norms"]
        new_grp0 = traj["step0_group_grad_norms"]

        assert new_q.shape == (5, 4, 10, n_q)
        assert new_sig.shape == (5, 4, 10)
        assert bool((new_sig > 0.0).all())
        assert float(np.min(np.diff(new_q, axis=-1))) >= -1e-7
        assert float(new_loss[-1]) < float(new_loss[0])

        q_err = float(np.max(np.abs(new_q - golden["q_hat_steps"])))
        sig_err = float(np.max(np.abs(new_sig - golden["sigma_h_steps"])))
        loss_err = float(np.max(np.abs(new_loss - golden["loss_steps"])))
        gnorm_err = float(np.max(np.abs(new_gnorm - golden["grad_norms"])))
        grp0_err = float(np.max(np.abs(new_grp0 - golden["step0_group_grad_norms"])))

        tag = f"({bb}, {fus}, {agg})"
        assert q_err < 1e-6, f"{tag} q_hat diff {q_err:.3e} >= 1e-6"
        assert sig_err < 1e-6, f"{tag} sigma_h diff {sig_err:.3e} >= 1e-6"
        assert loss_err < 1e-6, f"{tag} loss diff {loss_err:.3e} >= 1e-6"
        assert gnorm_err < 1e-5, f"{tag} grad_norms diff {gnorm_err:.3e} >= 1e-5"
        assert grp0_err < 1e-5, f"{tag} step0_group_grad_norms diff {grp0_err:.3e} >= 1e-5"

        if fus != "none":
            uni = lookup_golden_combo(snapshot, bb, "none", "none")
            b0_q_err = float(np.max(np.abs(new_q[0, 0] - uni["q_hat_steps"][0, 0])))
            b0_sig_err = float(np.max(np.abs(new_sig[0, 0] - uni["sigma_h_steps"][0, 0])))
            assert b0_q_err < 1e-6, f"{tag} empty-news b=0 q_hat mismatch {b0_q_err:.3e}"
            assert b0_sig_err < 1e-6, f"{tag} empty-news b=0 sigma_h mismatch {b0_sig_err:.3e}"

        max_q_err = max(max_q_err, q_err)
        max_sig_err = max(max_sig_err, sig_err)
        max_loss_err = max(max_loss_err, loss_err)
        max_gnorm_err = max(max_gnorm_err, gnorm_err)

    assert max_q_err < 1e-6 and max_sig_err < 1e-6 and max_loss_err < 1e-6 and max_gnorm_err < 1e-5


def test_clean_seed42_fallback_when_init_weights_omitted(tmp_path: Path) -> None:
    batch2 = build_synthetic_golden_batch(seed=42, batch_size=2)
    missing_archive = tmp_path / "nonexistent_init_weights.npz"

    traj_none = run_stage1_5step_trajectory(
        "patchtst", "msgca", "set_transformer", seed=42, n_steps=5, batch=batch2, init_weights_path=None,
    )
    traj_missing = run_stage1_5step_trajectory(
        "patchtst", "msgca", "set_transformer", seed=42, n_steps=5, batch=batch2, init_weights_path=missing_archive,
    )
    np.testing.assert_allclose(traj_none["q_hat_steps"], traj_missing["q_hat_steps"], atol=1e-7, rtol=0.0)
    np.testing.assert_allclose(traj_none["loss_steps"], traj_missing["loss_steps"], atol=1e-7, rtol=0.0)
    assert np.isfinite(traj_none["q_hat_steps"]).all()
    assert float(traj_none["loss_steps"][-1]) < float(traj_none["loss_steps"][0])
    assert bool((traj_none["grad_norms"] > 0.0).all())
