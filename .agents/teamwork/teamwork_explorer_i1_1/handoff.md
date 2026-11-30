# Handoff Report — Iteration-1 Explorer 1 (Legacy Import-Graph & Safe Archiving Audit)

**Handoff Type:** Hard  
**Agent:** `teamwork_explorer_i1_1`  
**Output Artifacts:**
- `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_1\analysis.md` (full verified tables & move plan)
- `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_1\handoff.md` (this report)

---

## 1. Observation

Direct file reads (`read_file`) and `Select-String` / `git ls-files` scans across `src/`, `configs/`, `scripts/`, `notebooks/`, `tests/`, `data/`, `agent-handoff/`, `.gitignore`, and `pyproject.toml` observed:

1. **`src/models/__init__.py:3-20` & `src/training/train.py:17-31`:** Both import all 14–15 legacy model/prototype modules at module top-level (`dlinear`, `prototypes`, `timexer_b`, `timexer_c0`, `timexer_c1`, `timexer_c1_compact`, `timexer_dual`, `timexer_factored`, `timexer_inverted`, `timexer_late_fusion`, `timexer_plain`, `timexer_selected`, `timexl_a`, `timexl_integration`). Ten of those legacy models import `ForecastHead` from `src/models/head.py` at top-level (`timexer_b.py:16`, `timexer_c0.py:16`, `timexer_c1.py:16`, `timexer_c1_compact.py:20`, `timexer_factored.py:18`, `timexer_inverted.py:19`, `timexer_late_fusion.py:19`, `timexer_plain.py:8`, `timexer_selected.py:18`, `timexl_a.py:10`).
2. **`src/models/timexer_hierarchical.py:27-30`:** Imports `PrototypeLosses` (`src/models/prototypes.py`), `n_patches` (`src/models/timexer_backbone.py`), `EnEmbeddingDual, FlattenHead` (`src/models/timexer_dual.py`), and `PrototypeResidual` (`src/models/timexl_integration.py`).
3. **`src/evaluation/__init__.py:3`:** Executes `from src.evaluation.ablation import format_ab_table, format_ablation_table`. Meanwhile, `src/evaluation/ablation_table.py` has 0 incoming imports across `src/`, `configs/`, `scripts/`, `tests/`.
4. **`src/training/train.py:16,32,499,965`:** Imports `write_h3_artifacts` (`src/explain/h3.py`) and `collect_segment_bank` (`src/explain/bank.py`) and calls `write_h3_artifacts(...)` unconditionally at `train.py:965`. `src/explain/h3.py:13-14` imports `faithfulness.py` and `projection.py`; `src/explain/projection.py:14` imports `bank.py`; `src/explain/__init__.py:3-4` imports `faithfulness.py` and `projection.py`. Only `src/explain/run.py` has 0 incoming imports.
5. **`configs/config.yaml:3-8`:** Composes `data: fnspid`, `model: a`, `train: default`, `explain: default`.
6. **`configs/data/fnspid_dual_ts.yaml:4-12` & `src/data/dataset.py:758-766`:** `fnspid_dual_ts.yaml:11` sets `signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}` (with `fnspid.yaml:5` `root: ${oc.env:FNSPID_ROOT,Data/FNSPID}`), and `dataset.py:758-766` falls back between `paper_fold1_signature_30ts.json` and `paper_fold1_signature.json`. Both JSON files in `data/FNSPID/cache/selected_signatures/` are 1,105 bytes and untracked/gitignored (`git ls-files data` lists only `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json`).
7. **`pyproject.toml:36-37` & `tests/` (38 files):** `testpaths = ["tests"]`. 19 tests compose legacy `configs/model/*.yaml` or `configs/data/fnspid_selected.yaml` or test removed/MSE-only legacy code (`test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`, `test_timexer_b.py`, `test_timexer_c1.py`, `test_fusion_invariants.py`, `test_feature_overrides.py`, `test_forecast_head.py`, `test_timexer_selected.py`, `test_c1_compact.py`, `test_timexer_backbone.py`, `test_prototypes.py`, `test_losses.py`, `test_timexer_dual.py`, `test_timexer_hierarchical.py`, `test_canonical_timexers.py`, `test_penalties_and_deltas.py`, `test_hierarchical_mlp_and_fft_selection.py`, `test_scale_penalty.py`). The other 19 tests (`test_quantile_forecasting.py`, `test_conformal_aci.py`, `test_garch_baseline.py`, `test_paper_economic_eval.py`, `test_plot_inference.py`, `test_walk_forward.py`, `test_walk_forward_dataset.py`, `test_selective_norm.py`, `test_text_compact.py`, `test_text_series.py`, `test_becker_features.py`, `test_causal_features.py`, `test_feature_selection.py`, `test_patch_fft.py`, `test_dataset_protocol.py`, `test_coverage_loader.py`, `test_metrics.py`, `test_per_window_norm.py`, `test_selected_pipeline.py`) have 0 references to any Group A YAML or module.
8. **`scripts/` & `notebooks/`:** `scripts/load_fnspid.py`, `scripts/precache_text_embeddings.py`, the 5 `scripts/generate_*diagram*.py` scripts, and `notebooks/fnspid_streaming.ipynb` have 0 incoming code/config/test references. `scripts/purge_agent_handoff_history.{ps1,sh}` are active release utilities (referenced in `.gitignore:48` and `agent-handoff/README.md:5`).
9. **`agent-handoff/`:** Tracked in Git (`git ls-files agent-handoff`); 47 legacy items (`__phase01-smoke/`, `2026-09-11_1735_validation-brief.md`, and 45 folders `2026-09-08_1834`..`2026-10-11_0200`) have 0 incoming code/config/test references, while 6 items (`README.md` + 5 folders `2026-10-12_*`, `2026-10-14_*`, including `scripts/generate_corridor_comparison_plots.py:52` default dir) are active.
10. **`.gitignore`:** Does not ignore `archive/`. Lines `14-15` (`/Data/`, `/data/`) are root-anchored; line `22` (`notebooks/`) is unanchored and thus ignores `archive/legacy_candidates_2026-11-21/notebooks/`.

---

## 2. Logic Chain

1. Because `src/models/__init__.py` and `src/training/train.py` import all 14–15 legacy model/prototype files at top level (Observation 1), and `src/models/timexer_hierarchical.py` imports `timexer_dual.py`, `timexer_backbone.py`, `prototypes.py`, and `timexl_integration.py` (Observation 2), and 10 of those legacy models import `src/models/head.py` (Observation 1), **zero files in `src/models/`** can be safely moved without first refactoring `src/models/__init__.py`, `src/training/train.py`, and `src/models/timexer_hierarchical.py` -> all 16 legacy `src/models/*.py` files belong to **Group B**.
2. Because Python executes `src/evaluation/__init__.py` on any `from src.evaluation.<submod> import ...`, Observation 3 places `src/evaluation/ablation.py` in **Group B** and `src/evaluation/ablation_table.py` in **Group A**.
3. Because `src/training/train.py` imports and calls `src.explain.h3` / `bank` (Observation 4), `src/explain/{__init__,bank,faithfulness,h3,projection}.py` belong to **Group B**, while standalone CLI `src/explain/run.py` belongs to **Group A**.
4. Because `configs/config.yaml` defaults to `model: a` and `explain: default` (Observation 5), `configs/model/a.yaml` and `configs/explain/default.yaml` belong to **Group B**.
5. Because `configs/data/fnspid_dual_ts.yaml:11` defaults `signature_path` to `paper_fold1_signature_30ts.json` (with `paper_fold1_signature.json` fallback, Observation 6), moving those two untracked cache files breaks bare `data=fnspid_dual_ts` execution -> **Group B** until `fnspid_dual_ts.yaml:11` is updated.
6. Because the 31 remaining legacy `configs/model/*.yaml` files and `configs/data/fnspid_selected.yaml` are referenced ONLY by legacy tests (Observation 7) and `pyproject.toml:37` restricts `pytest` to `tests/`, co-moving those 19 legacy `tests/test_*.py` files alongside the 31 model YAMLs + `fnspid_selected.yaml` + `configs/README.md` into `archive/legacy_candidates_2026-11-21/` keeps all 19 active tests in `tests/` green under `uv run pytest`.
7. By Observations 8–10, the 7 legacy `scripts/*.py` files, `notebooks/fnspid_streaming.ipynb` (noting `.gitignore:22` unanchored `notebooks/`), and the 47 legacy `agent-handoff/` items (noting git history requires `scripts/purge_agent_handoff_history.*` at release time) belong to **Group A**.

---

## 3. Caveats

- **Co-move invariant for `configs/model/*.yaml` and `tests/`:** If the Worker chooses NOT to move the 19 legacy tests from `tests/`, then the 30 legacy model YAMLs + `fnspid_selected.yaml` referenced by those tests cannot be moved without breaking `uv run pytest` (only `configs/model/timexer_selected.yaml` and `configs/README.md` would be movable). Co-moving both together solves this cleanly.
- **`data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json`:** Even though `scripts/paper_economic_eval.py:281` and `scripts/generate_corridor_comparison_plots.py:41` override `data.signature_path`, `configs/data/fnspid_dual_ts.yaml:11` does not; keeping those two JSONs in Group B avoids breaking default CLI runs unless `fnspid_dual_ts.yaml:11` is fixed in the same step.
- **`.gitignore:22` (`notebooks/`):** Unanchored `notebooks/` ignores `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` in Git unless anchored to `/notebooks/`.
- **Static audit only:** No Python imports or `pytest` commands were executed in this audit (per strict static audit constraint); the Worker must run the verification commands below after moving Group A files.

---

## 4. Conclusion

- **Group A (Safe Standalone Move into `archive/legacy_candidates_2026-11-21/`, preserving relative paths — 109 items):**
  - `src/` (2): `src/evaluation/ablation_table.py`, `src/explain/run.py`.
  - `configs/` (33): `configs/README.md`, `configs/data/fnspid_selected.yaml`, and 31 legacy `configs/model/*.yaml` files (all except `a.yaml` [Group B] and `c1_hierarchical_mlp_quantile.yaml` [Active]).
  - `scripts/` (7): `scripts/load_fnspid.py`, `scripts/precache_text_embeddings.py`, `scripts/generate_architecture_diagrams.py`, `scripts/generate_canonical_comparison_diagram.py`, `scripts/generate_canonical_timexer_diagram.py`, `scripts/generate_dual_diagram.py`, `scripts/generate_updated_canonical_diagrams.py`.
  - `notebooks/` (1, untracked/ignored): `notebooks/fnspid_streaming.ipynb`.
  - `tests/` (19, co-moved with Group A configs): `test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`, `test_timexer_b.py`, `test_timexer_c1.py`, `test_fusion_invariants.py`, `test_feature_overrides.py`, `test_forecast_head.py`, `test_timexer_selected.py`, `test_c1_compact.py`, `test_timexer_backbone.py`, `test_prototypes.py`, `test_losses.py`, `test_timexer_dual.py`, `test_timexer_hierarchical.py`, `test_canonical_timexers.py`, `test_penalties_and_deltas.py`, `test_hierarchical_mlp_and_fft_selection.py`, `test_scale_penalty.py`.
  - `agent-handoff/` (47): `agent-handoff/__phase01-smoke/`, `agent-handoff/2026-09-11_1735_validation-brief.md`, and 45 folders `2026-09-08_1834_phase1-data-smoke/` through `2026-10-11_0200_hierarchical-mlp-delta-scale-penalty/`.
- **Group B (Coupled Legacy — Keep in Place Until Decoupled, Document in `archive/legacy_candidates_2026-11-21/MANIFEST.md` — 28 items):**
  - `src/evaluation/ablation.py` (imported by `src/evaluation/__init__.py:3`).
  - `src/explain/{__init__.py,bank.py,faithfulness.py,h3.py,projection.py}` (imported/called by `src/training/train.py:16,32,965`).
  - `src/models/{timexer_dual.py,timexer_backbone.py,prototypes.py,timexl_integration.py,head.py,timexl_a.py,timexer_b.py,timexer_c0.py,timexer_c1.py,timexer_c1_compact.py,timexer_selected.py,timexer_factored.py,timexer_inverted.py,timexer_late_fusion.py,timexer_plain.py,dlinear.py}` (16 files imported directly or transitively by `src/models/__init__.py`, `src/training/train.py`, and/or `src/models/timexer_hierarchical.py`).
  - `src/features/selection.py` (TreeSHAP — legacy vs. theory, actively imported by `selected_pipeline.py`, `prepare_selected_data.py`, active tests).
  - `configs/model/a.yaml`, `configs/explain/default.yaml` (referenced by `configs/config.yaml:5,7`).
  - `data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json` (referenced by `configs/data/fnspid_dual_ts.yaml:11`).

---

## 5. Verification Method

After the Worker executes Group A moves and creates `archive/legacy_candidates_2026-11-21/MANIFEST.md`, verify independently with:
1. `uv run python -c "import src.models, src.training.train, src.evaluation.metrics, src.evaluation.conformal, src.evaluation.garch_baseline; print('imports ok')"` — confirms zero broken Python imports.
2. `uv run python -c "from hydra import compose, initialize_config_dir; initialize_config_dir(version_base=None, config_dir='configs'); cfg1=compose('config'); cfg2=compose('config', overrides=['data=fnspid_dual_ts','model=c1_hierarchical_mlp_quantile']); print(cfg1.model.name, cfg2.model.name, cfg2.model.head.quantiles)"` — confirms `configs/config.yaml` and active `fnspid_dual_ts` + `c1_hierarchical_mlp_quantile` compose cleanly.
3. `uv run pytest` — confirms all 19 remaining tests in `tests/` pass (invalidated if any Group B file was moved without decoupling or if a Group A model YAML was moved while its coupled test remained in `tests/`).
