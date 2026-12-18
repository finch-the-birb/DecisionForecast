"""Contract suite 16: Level 3 Prep gate (opt-in Standard-RevIN, shared intra-bag dedup, L3 matrix, OOS export, SSH alias)."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any, cast

import hydra
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

import src.models.backbones.norm as norm_mod
import src.stage1 as stg1
import src.training.builder as bld
import src.training.engine as eng
import src.training.evaluator as evl
from scripts import pod_sync_ssh, run_stage1_matrix, run_stage1_oos_eval

pytestmark = pytest.mark.smoke
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
L3_MATRIX_PATH = CONFIG_DIR / "matrices" / "level3_validation.yaml"


def _compose(overrides: list[str]) -> DictConfig:
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return hydra.compose(config_name="config", overrides=overrides)


def test_w21_opt_in_standard_revin_guard_parity_gradients_and_shift_invariance() -> None:
    torch.manual_seed(2026)
    x_num = 2.0 + 0.5 * torch.randn(2, 60, 5)
    for fn in (
        lambda: stg1.validate_stage1_norm_scope("all"), lambda: norm_mod.validate_backbone_norm_scope("all"),
        lambda: norm_mod.selective_target_instance_norm(x_num, norm_scope="all"),
        lambda: stg1.PatchTSTBackbone(seq_len=60, d_endo=3, d_exo=2, patch_len=12, patch_stride=6, norm_scope="all"),
        lambda: bld.build_stage1_forecaster(_compose(["backbone=patchtst", "backbone.norm_scope=all"])),
    ):
        with pytest.raises(ValueError):
            fn()
    z_all = norm_mod.selective_target_instance_norm(x_num, norm_scope="all", eps=1e-5, allow_unsafe_norm_scope=True)
    z_tgt, v_raw = norm_mod.selective_target_instance_norm(x_num, norm_scope="target_only", eps=1e-5), x_num.var(dim=1, unbiased=False)
    assert z_all.shape == (2, 60, 5) and float(z_all.mean(dim=1).abs().max().item()) < 1e-5
    assert torch.allclose(z_all.var(dim=1, unbiased=False), v_raw / (v_raw + 1e-5), atol=1e-5) and float((z_all[:, :, 0] - z_tgt[:, :, 0]).abs().max().item()) < 1e-6
    cfg_all = _compose(["backbone=patchtst", "fusion=msgca", "aggregator=set_transformer", "backbone.allow_unsafe_norm_scope=true", "backbone.norm_scope=all"])
    m_tgt, m_all = bld.build_stage1_forecaster(_compose(["backbone=patchtst", "fusion=msgca", "aggregator=set_transformer"])), bld.build_stage1_forecaster(cfg_all)
    assert isinstance(m_all.backbone, stg1.PatchTSTBackbone) and m_all.backbone.channel_readout == "target_only"
    with torch.no_grad():
        cast(Any, m_tgt.scale_head).scale_gate.fill_(0.5)
    m_all.load_state_dict(m_tgt.state_dict())
    x_endo, x_exo, x_text = torch.randn(2, 60, 3) * 0.02, 2.5 + 0.4 * torch.randn(2, 60, 19), torch.randn(2, 60, 17)
    x_endo[:, :, 1:] = 0.06 + 0.02 * torch.abs(torch.randn(2, 60, 2))
    mu, sig, y = torch.zeros(2), torch.full((2,), 0.02), torch.randn(2, 10) * 0.02
    out_tr = m_all.train()(x_endo, x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sig)
    loss, _ = bld.build_stage1_loss(cfg_all)(out_tr.q_hat, y, scale_sigma=out_tr.sigma_h.detach())
    loss.backward()
    grads = [p.grad for p in m_all.parameters() if p.requires_grad and p.grad is not None]
    assert torch.isfinite(out_tr.q_hat).all() and torch.isfinite(out_tr.sigma_h).all() and torch.isfinite(loss)
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads) and any(float(g.abs().sum().item()) > 0.0 for g in grads)
    x_endo_shift = x_endo.clone()
    x_endo_shift[:, :, 1:] += 3.5
    out_tgt, out_all = m_tgt.eval()(x_endo, x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sig), m_all.eval()(x_endo, x_exo, x_text=x_text, revin_mu=mu, revin_sigma=sig)
    out_shift = m_all(x_endo_shift, x_exo + 5.0, x_text=x_text, revin_mu=mu, revin_sigma=sig)
    assert float((out_all.q_hat - out_tgt.q_hat).abs().max().item()) > 1e-5 and float((out_all.sigma_h - out_tgt.sigma_h).abs().max().item()) > 1e-5
    assert torch.allclose(out_all.q_hat, out_shift.q_hat, atol=1e-5) and torch.allclose(out_all.sigma_h, out_shift.sigma_h, atol=1e-5)


@pytest.mark.parametrize("agg_name", ["naive_mean", "gated_mil", "set_transformer"])
def test_w23_shared_intra_bag_cosine_dedup_across_all_text_aggregators(agg_name: str) -> None:
    torch.manual_seed(42)
    agg_cls = stg1.get_text_aggregator_cls(agg_name)
    enc0 = agg_cls(raw_dim=32, d_bot=16, d_out=8, dropout=0.0, dedup_intra_bag_cos_threshold=0.0).eval()
    enc90 = agg_cls(raw_dim=32, d_bot=16, d_out=8, dropout=0.0, dedup_intra_bag_cos_threshold=0.90).eval()
    enc90.load_state_dict(enc0.state_dict())
    u = torch.nn.functional.normalize(torch.randn(1, 1, 32), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(1, 1, 32) - 2.0 * u, dim=-1)
    dup_u = torch.nn.functional.normalize(u + 0.02 * v, dim=-1)
    assert float(torch.nn.functional.cosine_similarity(u.view(1, 32), dup_u.view(1, 32)).item()) > 0.99
    bag_embs = torch.cat([u, dup_u, v, torch.zeros(1, 1, 32)], dim=1).unsqueeze(1).expand(2, 3, 4, 32).clone().requires_grad_(True)
    bag_mask = torch.tensor([True, True, True, False]).view(1, 1, 4).expand(2, 3, 4).clone()
    out0, out90 = enc0(bag_embs, bag_mask), enc90(bag_embs, bag_mask)
    assert out90.shape == (2, 3, 9) and float((out90 - out0).abs().max().item()) > 1e-4
    assert enc0.get_text_diagnostics()["text_syndication_dup_rate"] == 0.0 and enc90.get_text_diagnostics()["text_syndication_dup_rate"] > 0.0
    out90.square().mean().backward()
    assert bag_embs.grad is not None and torch.isfinite(bag_embs.grad).all() and float(bag_embs.grad.abs().sum().item()) > 0.0
    assert all(bool(torch.isfinite(p.grad).all()) for p in enc90.parameters() if p.grad is not None)
    model = bld.build_stage1_forecaster(_compose(["fusion=msgca", f"aggregator={agg_name}", "aggregator.dedup_intra_bag_cos_threshold=0.90"]))
    assert model.text_aggregator is not None and cast(Any, model.text_aggregator).dedup_intra_bag_cos_threshold == pytest.approx(0.90)


def test_level3_validation_matrix_expansion_and_full_hydra_instantiation(tmp_path: Path) -> None:
    jobs = run_stage1_matrix.build_stage1_matrix_jobs(matrix_path=L3_MATRIX_PATH, runs_dir=tmp_path / "runs", outputs_root=tmp_path / "out")
    assert run_stage1_matrix.main(["--matrix", str(L3_MATRIX_PATH), "--dry-run", "--runs-dir", str(tmp_path / "runs"), "--outputs-root", str(tmp_path / "out")]) == 0
    assert dict(Counter(j.group for j in jobs)) == {"group_a_patchtst_late": 15, "group_b_core_ablations": 36, "group_c_agg_dedup_factorial": 45, "group_d_dlinear_parity": 30, "group_e_c100_scaling": 18, "group_cpu_baselines": 18}
    cpu_jobs = [j for j in jobs if j.runner == "econometric"]
    s416_ovs = ("data.patch_stride=12", "train.batch_size=16", "train.lr=5e-4", "train.head_lr_mult=1.0", "train.text_lr_mult=1.0", "train.text_weight_decay=0.02", "train.epochs=25", "train.patience=7", "train.val_metric=loss_total")
    assert len(jobs) == 162 and sum(j.runner == "neural" for j in jobs) == 144 and len(cpu_jobs) == 18
    assert all(all(ov in j.command for ov in s416_ovs) for j in jobs if j.runner == "neural") and all("--lookback 60" in " ".join(j.command) and "--gamma 0.0" in " ".join(j.command) for j in cpu_jobs)
    built: dict[str, Any] = {}
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for spec in (s for s in run_stage1_matrix.load_matrix_specs(L3_MATRIX_PATH) if s.runner == "neural"):
            cfg = hydra.compose(config_name="config", overrides=["data=c300" if spec.ticker_set == "paper_clean_300" else "data=c100", *spec.overrides])
            assert cfg.data.patch_stride == 12 and cfg.train.batch_size == 16 and cfg.train.epochs == 25 and cfg.train.patience == 7 and cfg.train.val_metric == "loss_total"
            assert cfg.train.lr == pytest.approx(5e-4) and cfg.train.head_lr_mult == pytest.approx(1.0) and cfg.train.text_lr_mult == pytest.approx(1.0) and cfg.train.text_weight_decay == pytest.approx(0.02)
            for lhs, rhs in (o.split("=", 1) for o in spec.overrides if "." in o.split("=", 1)[0]):
                val = OmegaConf.select(cfg, lhs)
                assert val is not None and (str(val).lower() == rhs.lower() or float(val) == pytest.approx(float(rhs)))
            model = bld.build_stage1_forecaster(cfg)
            assert bld.build_stage1_loss(cfg) is not None and bld.build_optimizer_and_scheduler(model, cfg)[1] is not None
            built[spec.name] = model
    assert len(built) == 14 and cast(Any, built["patchtst_msgca_std_revin"].backbone).norm_scope == "all" and cast(Any, built["patchtst_msgca_std_revin"].backbone).allow_unsafe_norm_scope is True
    assert isinstance(built["patchtst_msgca_g1"].scale_head, stg1.RevINSqrtHScaleHead) and all(cast(Any, built[k].text_aggregator).dedup_intra_bag_cos_threshold == pytest.approx(0.90) for k in ("patchtst_msgca_naive_dedup90", "patchtst_msgca_mil_dedup90"))


def test_evaluator_fold_export_to_oos_eval_loader_roundtrip(tmp_path: Path) -> None:
    fold_dir = tmp_path / "fold1"
    cfg = _compose(["backbone=dlinear", "fusion=msgca", "embedding=hf_generic", "aggregator=naive_mean", f"paths.output_dir={fold_dir}", f"paths.runs_dir={tmp_path / 'runs'}"])
    val2_l = DataLoader(cast(Dataset[Any], eng._make_synthetic_items(4, 3, 60, 10, 3, 19, 384, seed=11)), batch_size=2, num_workers=0)
    test_l = DataLoader(cast(Dataset[Any], eng._make_synthetic_items(5, 3, 60, 10, 3, 19, 384, seed=22)), batch_size=3, num_workers=0)
    evl.evaluate_and_export_fold(bld.build_stage1_forecaster(cfg), val2_l, test_l, bld.build_stage1_loss(cfg), cfg, torch.device("cpu"), output_dir=fold_dir, run_id="rt_f1", runs_dir=tmp_path / "runs")
    assert (fold_dir / "val2_predictions.pt").is_file() and (fold_dir / "test_predictions.pt").is_file()
    loaded = run_stage1_oos_eval._load_model_folds([fold_dir], score_scale_mode="sigma")
    assert len(loaded) == 1 and loaded[0].val2_preds.shape == (4, 3, 10, len(eng.STAGE1_QUANTILES)) and loaded[0].test_preds.shape == (5, 3, 10, len(eng.STAGE1_QUANTILES))


def test_pod_sync_ssh_alias_offline_and_injection_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "offline-unit-test-key")
    monkeypatch.setattr(pod_sync_ssh, "RUNPOD_CONFIG_PATH", tmp_path / "no_runpod.toml")
    monkeypatch.setattr(pod_sync_ssh, "CONFIG_PATH", tmp_path / "no_default_ssh")
    monkeypatch.setattr(pod_sync_ssh, "query_runpod_graphql", lambda *_a, **_kw: {"pod": {"id": "podabc123", "desiredStatus": "RUNNING", "runtime": {"ports": [{"ip": "203.0.113.10", "isIpPublic": True, "privatePort": 22, "publicPort": 40123, "type": "tcp"}]}}})
    assert pod_sync_ssh.main(["podabc123", "--alias", "runpod-p1", "--config-dir", str(tmp_path)]) == 0
    alias_file = tmp_path / "runpod_p1"
    assert alias_file.is_file() and (alias_file.stat().st_mode & 0o777) == 0o600 and "Host runpod-p1\n" in alias_file.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        pod_sync_ssh.validate_ssh_alias("bad alias\nProxyCommand")


def test_indexed_text_bag_store_to_device_parity_and_4gb_staging_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = (np.arange(6)[:, None, None] % 2 == 1) & (np.arange(3)[None, :, None] < 2) & (np.arange(4)[None, None, :] < 2)
    embs = (torch.randn(6, 3, 4, 16, generator=torch.Generator().manual_seed(17)).numpy() * mask[..., None]).astype(np.float32)
    age, off = (np.arange(72, dtype=np.float32).reshape(6, 3, 4) + 2.0) * mask, (np.arange(72).reshape(6, 3, 4) % 2).astype(np.float32) * mask
    store = eng.IndexedTextBagStore.from_dense_arrays(embs, mask, mask.sum(axis=-1), bag_age_hours=age, bag_is_offhours=off, storage_dtype="float16")
    nb, date_idx, enc = store.nbytes, torch.tensor([3, 5]), stg1.SetTransformerTextEncoder(raw_dim=16, d_bot=8, d_out=8, n_heads=2, dropout=0.0).eval()
    assert 0 < store.n_slots < 18 and store.to("cpu") is store and store.slot_embs.dtype == torch.float16 and store.nbytes == nb
    w_res, w_host = (store.encode_windows(date_idx, lookback=3, text_encoder=enc, device=torch.device("cpu"), _force_host_gather=f) for f in (False, True))
    assert float((w_res - w_host).abs().max().item()) == 0.0 and torch.allclose(w_res, w_host, atol=1e-6)
    if torch.cuda.is_available():
        cu, enc_cu, store_cu = torch.device("cuda"), copy.deepcopy(enc).to("cuda"), copy.deepcopy(store).to("cuda")
        assert store_cu.slot_embs.dtype == torch.float16 and float((store.encode_windows(date_idx, 3, enc_cu, cu) - store_cu.encode_windows(date_idx, 3, enc_cu, cu)).abs().max().item()) < 1e-6
    calls: list[torch.device] = []
    monkeypatch.setattr(store, "to", lambda d: calls.__iadd__([torch.device(d)]) and store)
    assert eng.MAX_GPU_TEXT_STORE_BYTES == 4_000_000_000 and eng.maybe_stage_text_store_on_device(store, torch.device("cpu")) is store and calls == [] and eng.maybe_stage_text_store_on_device(store, torch.device("cuda", 0)) is store and calls == [torch.device("cuda", 0)]
    monkeypatch.setattr(eng.IndexedTextBagStore, "nbytes", property(lambda _s: eng.MAX_GPU_TEXT_STORE_BYTES + 1))
    assert eng.maybe_stage_text_store_on_device(store, torch.device("cuda", 0)) is store and calls == [torch.device("cuda", 0)]


def test_amp_bf16_config_plumbing_cpu_noop_and_fp32_tail_loss_casts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _compose([]).train.amp_bf16 is True and evl.resolve_amp_bf16(torch.device("cpu"), True) is False
    cfg, cpu, orig_fwd = _compose(["backbone=dlinear", "fusion=msgca", "embedding=hf_generic", "aggregator=naive_mean"]), torch.device("cpu"), evl.forward_stage1_batch
    m_t, crit = bld.build_stage1_forecaster(cfg), bld.build_stage1_loss(cfg)
    m_f = copy.deepcopy(m_t)
    loader = DataLoader(cast(Dataset[Any], eng._make_synthetic_items(2, 3, 60, 10, 3, 19, 384, seed=31)), batch_size=2, num_workers=0)
    st_t, st_f = ((torch.manual_seed(99), eng.train_one_epoch(m, loader, bld.build_optimizer_and_scheduler(m, cfg)[0], crit, cpu, lambda_text_aux=0.15, ogm_alpha=0.4, amp_bf16=fl))[1] for m, fl in ((m_t, True), (m_f, False)))
    assert st_t["loss"] == st_f["loss"] and all(float((p1 - p2).abs().max().item()) == 0.0 for p1, p2 in zip(m_t.parameters(), m_f.parameters(), strict=True))
    out, y, vm, sig, xt = orig_fwd(m_t.train(), next(iter(loader)), cpu)
    bf_bp = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in out.diagnostics["branch_preds"].items()}
    bf_out = stg1.Stage1Output(q_hat=out.q_hat.to(torch.bfloat16), sigma_h=out.sigma_h.to(torch.bfloat16), valid_mask=vm, diagnostics={"branch_preds": bf_bp})
    loss_bf, ogm_bf = crit(bf_out.q_hat.float(), y.float(), scale_sigma=sig.float())[0], stg1.apply_excess_loss_ogm_ge(bf_out, y.float(), m_t.parameter_groups(), ogm_alpha=0.4, valid_mask=vm)
    assert loss_bf.dtype == torch.float32 and torch.isfinite(loss_bf) and ogm_bf["active"] == 1.0
    monkeypatch.setattr(evl, "forward_stage1_batch", lambda *_a, **_kw: (bf_out, y.to(torch.bfloat16), vm, sig.to(torch.bfloat16), None if xt is None else xt.to(torch.bfloat16)))
    split = evl.predict_forecaster_split(m_t, loader, cpu)
    assert split["preds"].dtype == torch.float32 and split["sigma_h"].dtype == torch.float32 and split["preds"].numpy().dtype == np.float32
