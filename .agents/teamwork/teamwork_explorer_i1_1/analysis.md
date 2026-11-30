# Legacy Import-Graph & Safe Archiving Audit (Iteration 1, Explorer 1)

**Audit Date:** 2026-11-21  
**Mode:** Strictly Static Audit (no repo file modifications, no training/pipeline runs)  
**Target Archive Directory:** `archive/legacy_candidates_2026-11-21/`

---

## Executive Summary

Exhaustive incoming-reference checks across `src/`, `configs/`, `scripts/`, `tests/`, `data/`, `notebooks/`, and `agent-handoff/` establish a strict two-group partition for all legacy candidates identified in Survey 1 (§1.3–§1.4) and Survey 2 (§4.2):

1. **Critical Corrections to Initial Survey Assumptions:**
   - **Zero `src/models/*.py` files can be moved standalone right now:** All 16 legacy model/backbone/head/prototype modules (`timexl_a.py`, `timexer_b.py`, `timexer_c0.py`, `timexer_c1.py`, `timexer_c1_compact.py`, `timexer_selected.py`, `timexer_factored.py`, `timexer_inverted.py`, `timexer_late_fusion.py`, `timexer_plain.py`, `timexer_dual.py`, `timexer_backbone.py`, `dlinear.py`, `head.py`, `prototypes.py`, `timexl_integration.py`) are imported at **module top-level** (directly or transitively) by `src/models/__init__.py:3-20`, `src/training/train.py:17-31`, and/or `src/models/timexer_hierarchical.py:27-30`. Moving any of them without refactoring those imports breaks `import src.models` and `src/training/train.py`.
   - **`src/evaluation/ablation.py` is Group B (NOT Group A):** `src/evaluation/__init__.py:3` imports `from src.evaluation.ablation import format_ab_table, format_ablation_table`. Because Python executes `src/evaluation/__init__.py` on any `from src.evaluation.<submod> import ...` (e.g., `metrics.py`, `conformal.py`, `garch_baseline.py`), moving `ablation.py` breaks all active evaluation imports. By contrast, `src/evaluation/ablation_table.py` has **0 incoming imports** (Group A).
   - **`src/explain/run.py` is Group A, while the rest of `src/explain/` is Group B:** `src/training/train.py:16,32` imports `write_h3_artifacts` (`src/explain/h3.py`) and `collect_segment_bank` (`src/explain/bank.py`) and calls `write_h3_artifacts` unconditionally at `train.py:965`. Only `src/explain/run.py` has 0 incoming imports.
   - **`data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json` are Group B (until `configs/data/fnspid_dual_ts.yaml:11` is updated):** `fnspid_dual_ts.yaml:11` defaults `signature_path` to `${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json` (with fallback to `paper_fold1_signature.json` in `src/data/dataset.py:758-766`). Moving them breaks bare `data=fnspid_dual_ts` execution without CLI `data.signature_path=...` override. Moreover, `/data/` is gitignored (`.gitignore:15`), whereas `archive/` is not.
   - **Legacy Hydra YAMLs ↔ Legacy Tests Coupling:** Moving the 31 legacy `configs/model/*.yaml` files + `configs/data/fnspid_selected.yaml` requires **co-moving the 19 legacy `tests/test_*.py` files** that invoke `hydra.compose` on them (`test_timexer_b.py`, `test_timexer_c1.py`, `test_fusion_invariants.py`, `test_feature_overrides.py`, `test_forecast_head.py`, `test_c1_compact.py`, `test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`, `test_timexer_dual.py`, `test_timexer_hierarchical.py`, `test_canonical_timexers.py`, `test_penalties_and_deltas.py`, `test_hierarchical_mlp_and_fft_selection.py`, `test_scale_penalty.py`, plus non-Hydra legacy `test_timexer_selected.py`, `test_timexer_backbone.py`, `test_prototypes.py`, `test_losses.py`). Because `pyproject.toml:37` sets `testpaths = ["tests"]`, co-moving those 19 legacy tests into `archive/legacy_candidates_2026-11-21/tests/` leaves the 19 active tests in `tests/` completely intact and runnable via `uv run pytest`.
   - **`.gitignore` Hazard for `notebooks/`:** `.gitignore:22` specifies `notebooks/` **without a leading slash**, so `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` will be ignored by Git (just as `notebooks/fnspid_streaming.ipynb` already is) unless `.gitignore:22` is anchored to `/notebooks/`.

---

## 1. Core Entrypoint & Active Config Inspection

### 1.1. `src/models/__init__.py` (45 lines)
Top-level imports (lines `3-20`) unconditionally import all 18 model/component modules on `import src.models` or `import src.models.<any>`:
- Active / Core: `heads.py` (`4`), `outputs.py` (`5`), `timexer_hierarchical.py` (`13`), `timexer_hierarchical_mlp.py` (`14`).
- Coupled Legacy (14 modules imported here): `dlinear.py` (`3`), `prototypes.py` (`6`), `timexer_b.py` (`7`), `timexer_c0.py` (`8`), `timexer_c1.py` (`9`), `timexer_c1_compact.py` (`10`), `timexer_dual.py` (`11`), `timexer_factored.py` (`12`), `timexer_inverted.py` (`15`), `timexer_late_fusion.py` (`16`), `timexer_plain.py` (`17`), `timexer_selected.py` (`18`), `timexl_a.py` (`19`), `timexl_integration.py` (`20`).

### 1.2. `src/training/train.py` (999 lines)
- **Top-level imports (`lines 13-35`):**
  - Active/Infra: `src.data.collate` (`13`), `src.data.dataset` (`14`), `src.evaluation.metrics` (`15` -> triggers `src/evaluation/__init__.py:3` -> `src/evaluation/ablation.py`), `src.models.fusion` (`18`), `src.models.timexer_hierarchical` (`25`), `src.models.timexer_hierarchical_mlp` (`26`), `src.utils.{device,mlflow_helpers,seed}` (`33-35`).
  - Coupled Legacy Model Imports (`17, 19-24, 27-31`): `DLinear`, `TimeXerB`, `TimeXerC0`, `TimeXerC1`, `TimeXerC1Compact`, `TimeXerDual`, `TimeXerFactored`, `TimeXerInverted`, `TimeXerLateFusion`, `TimeXerPlain`, `TimeXerSelected`, `TimeXLModelA`.
  - Coupled Legacy Explainability Imports (`16, 32`): `from src.explain.h3 import write_h3_artifacts`, `from src.explain.bank import collect_segment_bank`.
  - Dynamic import (`836`): `from src.evaluation.conformal import apply_adaptive_conformal_inference` (also triggers `src/evaluation/__init__.py`).
- **`build_model(cfg)` (`lines 44-352`):** Instantiates `TimeXLModelA` (`72`), `DLinear` (`101`), `TimeXerPlain` (`109`), `TimeXerB` (`126`), `TimeXerC0` (`148`), `TimeXerC1` (`169`), `TimeXerHierarchicalMLP`/`TimeXerHierarchical`/`TimeXerDual` (`216-250`), `TimeXerC1Compact` (`258`), `TimeXerFactored`/`TimeXerInverted`/`TimeXerLateFusion` (`320-327`), `TimeXerSelected` (`329`).
- **Explainability runtime calls:**
  - `lines 495-512`: `collect_segment_bank(...)` and `cfg.explain.get("max_bank_segments", 5000)` when `hasattr(model, "proto")`.
  - `lines 965-974`: `h3_paths = write_h3_artifacts(model, train_ds, test_loader, cfg, Path(cfg.paths.output_dir))` called unconditionally at the end of `run_training()`.

### 1.3. `src/models/timexer_hierarchical.py` (413 lines) & `timexer_hierarchical_mlp.py` (86 lines)
- `timexer_hierarchical_mlp.py:14-15` imports ONLY `src.models.heads.build_head` and `src.models.timexer_hierarchical.TimeXerHierarchical`.
- `timexer_hierarchical.py:24-30` imports:
  - `src.models.ablate.apply_feature_ablation` (`24`) — active infra
  - `src.models.fusion.assert_fusion` (`25`) — active infra
  - `src.models.outputs.{ModelOutput, compute_pred_loss}` (`26`) — active core
  - `src.models.prototypes.PrototypeLosses` (`27`) — **Coupled Legacy** (type annotation + optional `use_prototypes=True`)
  - `src.models.timexer_backbone.n_patches` (`28`) — **Coupled Legacy** (helper `n_patches(seq_len, patch_len, patch_stride)` used at `line 228`)
  - `src.models.timexer_dual.{EnEmbeddingDual, FlattenHead}` (`29`) — **Coupled Legacy** (shared embedding & head classes used at `lines 234, 267`)
  - `src.models.timexl_integration.PrototypeResidual` (`30`) — **Coupled Legacy** (optional `use_prototypes=True` at `line 263`)

### 1.4. Hydra Configs & Active Data/Model Resolution
- **`configs/config.yaml:3-8`:**
  ```yaml
  defaults:
    - data: fnspid
    - model: a
    - train: default
    - explain: default
    - _self_
  ```
  Directly binds `configs/data/fnspid.yaml`, `configs/model/a.yaml`, `configs/train/default.yaml`, and `configs/explain/default.yaml` on any bare `compose("config")` or `python -m src.training.train`.
- **`configs/data/fnspid_dual_ts.yaml:4-12`:** Inherits `fnspid_selective` -> `fnspid_compact` -> `fnspid` (`configs/data/fnspid_selective.yaml:5`, `fnspid_compact.yaml:5`). Line `11`:
  ```yaml
  signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}
  ```
  And `configs/data/fnspid.yaml:5` sets `root: ${oc.env:FNSPID_ROOT,Data/FNSPID}`.
- **`configs/model/c1_hierarchical_mlp_quantile.yaml:1-46`:** Self-contained model YAML (`variant: timexer_hierarchical_mlp`, `head.type: quantile`, `quantiles: [0.1, 0.5, 0.9]`, `loss.kind: pinball`, `train.val_metric: pinball`, `n_ts_features: 30`). Does not inherit any other model YAML.

---

## 2. Complete Candidate Classification (Group A vs. Group B)

### 2.1. Group A — Safe Standalone Move (Zero Incoming References from Active Code/Configs/Active Tests)

Total Group A items: **109 items** (`2` in `src/`, `33` in `configs/`, `7` in `scripts/`, `1` in `notebooks/`, `19` coupled legacy tests in `tests/`, `47` legacy items in `agent-handoff/`).

#### A.1. Source Code (`src/` — 2 files)
| Path | Last Modified / Status | Incoming References (Verified) | Move Destination |
|---|---|---|---|
| `src/evaluation/ablation_table.py` | Legacy (`2026-10-02`) | **0 Python imports** in `src/`, `scripts/`, `tests/`. Only CLI doc mention in `configs/README.md:58`. | `archive/legacy_candidates_2026-11-21/src/evaluation/ablation_table.py` |
| `src/explain/run.py` | Legacy (`2026-10-02`) | **0 Python imports** in `src/`, `scripts/`, `tests/`. Only comment/doc mention in `configs/explain/default.yaml:5` and `configs/README.md:39,64`. | `archive/legacy_candidates_2026-11-21/src/explain/run.py` |

#### A.2. Configs (`configs/` — 33 files)
*(Note: 30 of the 31 model YAMLs and `fnspid_selected.yaml` are referenced by the 19 legacy tests in §A.5; co-moving those legacy tests guarantees `uv run pytest` has 0 missing-config errors.)*

| Path(s) | Count | Incoming References (Verified) |
|---|---|---|
| `configs/README.md` | 1 | **0** code/config/test references. Documents obsolete Sept 2026 A/B/C0/C1 MSE/MAE protocol. |
| `configs/data/fnspid_selected.yaml` | 1 | **0** active refs. Referenced only by broken legacy `tests/test_model_tokens.py:230`. |
| `configs/model/timexer_selected.yaml` | 1 | **0** references in `src/`, `configs/`, `scripts/`, or `tests/`. |
| `configs/model/b.yaml`, `c0.yaml`, `c1.yaml`, `dlinear.yaml`, `timexer_plain.yaml` | 5 | **0** active refs. Referenced only in `configs/README.md` and legacy tests `test_timexer_b.py:108`, `test_fusion_invariants.py:184`, `test_timexer_c1.py:189`, `test_feature_overrides.py:34,47,57,66`, `test_forecast_head.py:249-283`, `test_model_tokens.py:200,229`. |
| `configs/model/c1_compact.yaml`, `c1_factored.yaml`, `c1_inverted.yaml`, `c1_late_fusion.yaml` | 4 | **0** active refs. Referenced only in legacy tests `test_c1_compact.py:146,150`, `test_all_4_architectures.py:249,255,261`, and legacy diagram scripts. |
| `configs/model/c1_dual.yaml`, `c1_dual_bridge_fft.yaml`, `c1_dual_patch_fft.yaml` | 3 | **0** active refs. Referenced only in legacy tests `test_timexer_dual.py:119,201..239`, `test_all_4_architectures.py:170`, `test_capacity_budgets.py:132,151`, `test_canonical_timexers.py:214-226`. |
| `configs/model/c1_hierarchical.yaml`, `c1_hierarchical_bridge_fft.yaml`, `c1_hierarchical_patch_fft.yaml`, `c1_hierarchical_delta.yaml` | 4 | **0** active refs. Referenced only in legacy tests `test_timexer_hierarchical.py:118`, `test_capacity_budgets.py:160`, `test_canonical_timexers.py:216-226`, `test_penalties_and_deltas.py:271,277`. |
| `configs/model/c1_hierarchical_penalties_g01_a01.yaml`, `g01_a03.yaml`, `g02_a01.yaml`, `g02_a03.yaml` | 4 | **0** active refs. Referenced only in legacy `tests/test_penalties_and_deltas.py:267-270,277`. |
| `configs/model/c1_hierarchical_mlp_delta_g02_a03.yaml`, `g04_a03.yaml`, `g04_a05.yaml`, `g06_a03.yaml`, `g06_a03_b001.yaml`, `g06_a03_b005.yaml`, `g06_a03_b010.yaml`, `g06_a05.yaml` | 8 | **0** active refs. Referenced only in legacy `tests/test_hierarchical_mlp_and_fft_selection.py:187-199` and `tests/test_scale_penalty.py:166-176`. |

#### A.3. Scripts (`scripts/` — 7 files)
| Path | Incoming References (Verified) | Notes |
|---|---|---|
| `scripts/load_fnspid.py` | **0** incoming refs | Early helper hardcoding `Data/FNSPID`; superseded by `src/data/paths.py` & `src/data/dataset.py`. |
| `scripts/precache_text_embeddings.py` | **0** code/test refs (only `configs/README.md:46`) | Legacy 768D `text_series` precacher; superseded by `scripts/prepare_selected_data.py`. |
| `scripts/generate_architecture_diagrams.py` | **0** incoming refs | Oct 10 static diagram generator (`c1_late_fusion`, `c1_hierarchical`, `c1_inverted`). |
| `scripts/generate_canonical_comparison_diagram.py` | **0** incoming refs | Oct 10 static diagram generator. |
| `scripts/generate_canonical_timexer_diagram.py` | **0** incoming refs | Oct 10 static diagram generator. |
| `scripts/generate_dual_diagram.py` | **0** incoming refs | Oct 10 static diagram generator. |
| `scripts/generate_updated_canonical_diagrams.py` | **0** incoming refs | Oct 10 static diagram generator. |

*(Kept in `scripts/`: `download_fnspid.py`, `precache_fnspid_news.py`, `prepare_selected_data.py`, `eval_saved_predictions.py`, `paper_economic_eval.py`, `generate_corridor_comparison_plots.py`, and release-prep utilities `purge_agent_handoff_history.ps1` / `.sh`.)*

#### A.4. Notebooks (`notebooks/` — 1 untracked/gitignored file)
| Path | Incoming References | `.gitignore` Caveat |
|---|---|---|
| `notebooks/fnspid_streaming.ipynb` | **0** incoming refs | Already ignored by `.gitignore:22` (`notebooks/`). Because `.gitignore:22` has no leading slash, `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` will also be ignored unless `.gitignore:22` is changed to `/notebooks/`. |

#### A.5. Legacy Tests (`tests/` — 19 files, Co-Moved with Group A Configs)
Because `pyproject.toml:37` sets `testpaths = ["tests"]`, co-moving these 19 legacy tests to `archive/legacy_candidates_2026-11-21/tests/` prevents `uv run pytest` from failing on archived YAMLs and isolates the 3 already-broken tests (`test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`):
- **Already broken against current `src/` (3):** `test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`.
- **Legacy Sept–Oct 11 point-forecast / MSE / Huber / delta tests (16):** `test_timexer_b.py`, `test_timexer_c1.py`, `test_fusion_invariants.py`, `test_feature_overrides.py`, `test_forecast_head.py`, `test_timexer_selected.py`, `test_c1_compact.py`, `test_timexer_backbone.py`, `test_prototypes.py`, `test_losses.py` (line 78 asserts `loss_kind="quantile"` raises `ValueError`), `test_timexer_dual.py`, `test_timexer_hierarchical.py`, `test_canonical_timexers.py`, `test_penalties_and_deltas.py`, `test_hierarchical_mlp_and_fft_selection.py`, `test_scale_penalty.py`.

*(Remaining 19 active/compatible tests in `tests/` — ALL kept in place: `test_quantile_forecasting.py`, `test_conformal_aci.py`, `test_garch_baseline.py`, `test_paper_economic_eval.py`, `test_plot_inference.py`, `test_walk_forward.py`, `test_walk_forward_dataset.py`, `test_selective_norm.py`, `test_text_compact.py`, `test_text_series.py`, `test_becker_features.py`, `test_causal_features.py`, `test_feature_selection.py`, `test_patch_fft.py`, `test_dataset_protocol.py`, `test_coverage_loader.py`, `test_metrics.py`, `test_per_window_norm.py`, `test_selected_pipeline.py`.)*

#### A.6. Legacy `agent-handoff/` Items (47 git-tracked items)
- **Keep in `agent-handoff/` (6 items):** `README.md`, `2026-10-12_1000_hierarchical-mlp-quantile-tunnel/`, `2026-10-12_1200_quantile-tunnel-methodological-fix/`, `2026-10-12_1500_uncertainty-features-and-pareto-validation/`, `2026-10-14_1200_walkforward-folds-and-garch-baseline/` (default output path in `scripts/generate_corridor_comparison_plots.py:52`), `2026-10-14_1400_paper-economic-eval/`.
- **Group A Move (47 items — 0 code/config/test references):** `agent-handoff/__phase01-smoke/`, `agent-handoff/2026-09-11_1735_validation-brief.md`, and all 45 folders from `2026-09-08_1834_phase1-data-smoke/` through `2026-10-11_0200_hierarchical-mlp-delta-scale-penalty/`.
- **Git History vs. Purge Caveat:** All `agent-handoff/` items are git-tracked (`git ls-files agent-handoff`). Moving them via `git mv` into `archive/legacy_candidates_2026-11-21/agent-handoff/` cleans the active `agent-handoff/` folder without breaking anything, **but does not purge Git history**. At final thesis/paper submission, `scripts/purge_agent_handoff_history.{ps1,sh}` (currently hardcoded to `--path agent-handoff/`) should be run (and extended to also strip `archive/legacy_candidates_2026-11-21/agent-handoff/` if archived there).

---

### 2.2. Group B — Coupled Legacy (Keep in Place Until Decoupled; Document in Archive `MANIFEST.md`)

Total Group B items: **28 items** (`24` in `src/`, `2` in `configs/`, `2` in `data/`).

| Category | File Path | Exact Coupling Dependency (Why Moving Now Breaks Execution/Imports) | Decoupling Prerequisite |
|---|---|---|---|
| **Evaluation** | `src/evaluation/ablation.py` | Imported unconditionally at `src/evaluation/__init__.py:3` (`from src.evaluation.ablation import format_ab_table, format_ablation_table`). Breaks every `src.evaluation.*` import (`train.py:15,836`, `paper_economic_eval.py:26-27`, active tests). | Remove line `3` & `__all__` exports in `src/evaluation/__init__.py`. |
| **Explainability (H3)** | `src/explain/__init__.py`, `bank.py`, `faithfulness.py`, `h3.py`, `projection.py` | `src/training/train.py:16,32` imports `write_h3_artifacts` (`h3.py`) and `collect_segment_bank` (`bank.py`) and calls `write_h3_artifacts` unconditionally at `train.py:965`. `h3.py:13-14` imports `faithfulness.py` & `projection.py`; `projection.py:14` imports `bank.py`; `__init__.py:3-4` imports `faithfulness.py` & `projection.py`. | Remove `src.explain` imports and calls (`lines 16,32,499,965`) from `src/training/train.py`. |
| **Shared Backbone / Dual** | `src/models/timexer_dual.py`, `src/models/timexer_backbone.py` | `src/models/timexer_hierarchical.py:28-29` imports `n_patches` (`timexer_backbone.py`) and `EnEmbeddingDual`, `FlattenHead` (`timexer_dual.py`), plus `src/models/__init__.py:11` & `train.py:23`. | Extract `n_patches`, `EnEmbeddingDual`, `FlattenHead` (and `PositionalEmbedding`) into a shared `src/models/layers.py` or `timexer_hierarchical.py`. |
| **Prototypes** | `src/models/prototypes.py`, `src/models/timexl_integration.py` | `src/models/timexer_hierarchical.py:27,30` imports `PrototypeLosses` and `PrototypeResidual`; `src/models/outputs.py:10` imports `PrototypeLosses`; `src/models/__init__.py:6,20` exports them. | Remove unused `use_prototypes` path from `timexer_hierarchical.py` & `PrototypeLosses` from `outputs.py`, `models/__init__.py`, `train.py`. |
| **Legacy Models (Top-level registry)** | `src/models/timexl_a.py`, `timexer_b.py`, `timexer_c0.py`, `timexer_c1.py`, `timexer_c1_compact.py`, `timexer_selected.py`, `timexer_factored.py`, `timexer_inverted.py`, `timexer_late_fusion.py`, `timexer_plain.py`, `dlinear.py` (11 files) | Imported at module top-level in `src/models/__init__.py:3,7-10,12,15-19` and `src/training/train.py:17,19-22,24,27-31` (`build_model` lines `72-346`). `timexer_selected.py` also used in `tests/test_selected_pipeline.py:251`. | Remove legacy imports & `build_model` branches from `src/models/__init__.py` and `src/training/train.py` (and archive `test_selected_pipeline.py` or update it). |
| **Legacy Head** | `src/models/head.py` | Imported at module top-level by the 10 legacy models above (`timexl_a.py:10`, `timexer_b.py:16`, `c0.py:16`, `c1.py:16`, `c1_compact.py:20`, `selected.py:18`, `factored.py:18`, `inverted.py:19`, `late_fusion.py:19`, `plain.py:8`). | Decouple the 10 legacy models from `src/models/__init__.py` & `train.py` first. |
| **Transitional Feature Selection** | `src/features/selection.py` | Legacy vs. 4-group + `SPY`/`VIX` theory, but actively imported by `src/data/selected_pipeline.py:25`, `scripts/prepare_selected_data.py:48`, `tests/test_quantile_forecasting.py:263`, `tests/test_feature_selection.py:10`, `tests/test_becker_features.py:17`, `tests/test_selected_pipeline.py:30`. | Replace TreeSHAP pipeline with 4-group orthogonal basis + `SPY`/`VIX` pipeline. |
| **Hydra Root Defaults** | `configs/model/a.yaml`, `configs/explain/default.yaml` | Directly referenced in `configs/config.yaml:5,7` (`- model: a`, `- explain: default`); `cfg.explain` also read at `train.py:502` & `h3.py:20,44`. | Update `configs/config.yaml:5,7` (e.g., `model: c1_hierarchical_mlp_quantile`, remove `explain: default`) and remove `write_h3_artifacts` from `train.py`. |
| **Stale Default Signature Stubs** | `data/FNSPID/cache/selected_signatures/paper_fold1_signature.json`, `paper_fold1_signature_30ts.json` (untracked, ignored under `/data/`) | `configs/data/fnspid_dual_ts.yaml:11` defaults `signature_path` to `${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json` (with `src/data/dataset.py:758-766` fallback to `paper_fold1_signature.json`). Bare `data=fnspid_dual_ts` runs without `data.signature_path=...` override fail with `FileNotFoundError` if moved. | Fix `configs/data/fnspid_dual_ts.yaml:11` to `data/signatures/paper_fold${data.fold}_signature_volatility_30ts.json`. |

---

## 3. Exact Archiving Strategy for the Worker

1. **Create `archive/legacy_candidates_2026-11-21/` preserving exact relative paths:**
   - Move all **Group A** files into `archive/legacy_candidates_2026-11-21/<original_relative_path>` using `git mv` for git-tracked files (`src/evaluation/ablation_table.py`, `src/explain/run.py`, 33 `configs/` files, 7 `scripts/` files, 19 `tests/` files, 47 `agent-handoff/` items) and filesystem move (`Move-Item`) for untracked `notebooks/fnspid_streaming.ipynb`.
   - **Check `.gitignore`:**
     - `archive/` is NOT ignored by `.gitignore`.
     - `/Data/` and `/data/` (`.gitignore:14-15`) are root-anchored, so nothing under `archive/` collides.
     - **Actionable note on `.gitignore:22`:** `notebooks/` is currently unanchored (`notebooks/` instead of `/notebooks/`), which ignores `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` in Git (matching its existing ignored status). Either leave it ignored as before, or anchor line `22` to `/notebooks/` if the Worker/user wants the archived notebook tracked.
2. **Write `archive/legacy_candidates_2026-11-21/MANIFEST.md`:**
   - Document **Part 1 — Moved Files (Group A)** with exact original -> archived paths, classification rationale, and verification that zero active imports/configs/tests remain.
   - Document **Part 2 — Coupled Legacy Kept in Place (Group B)** with exact blocking dependencies (`src/models/__init__.py`, `src/training/train.py`, `src/models/timexer_hierarchical.py`, `src/evaluation/__init__.py`, `configs/config.yaml`, `configs/data/fnspid_dual_ts.yaml:11`) and the refactoring steps required before they can be archived.
3. **Post-Move Static & Pytest Verification (for Worker):**
   - Run `uv run python -c "import src.models; import src.training.train; import src.evaluation.metrics; import src.evaluation.conformal"` to prove zero broken imports.
   - Run `uv run pytest` (collects only `tests/` per `pyproject.toml:37`) to prove all 19 remaining tests pass.
   - Run Hydra config composition smoke check (`compose("config")` and `compose("config", overrides=["data=fnspid_dual_ts", "model=c1_hierarchical_mlp_quantile"])`) to prove `configs/config.yaml` and the active quantile pipeline compose cleanly.
