# Sprint 1 Legacy Archive Manifest (`archive/legacy_sprint1/`)

**Task:** `t1-legacy-cleanup-and-configs`  
**Branch:** `sprint-1/t1-legacy-cleanup-and-configs`  
**Policy:** Safe archival via `git mv` only — zero permanent deletions, zero changes to `data/`.

---

## Archived Items (35 files)

### 1. Evaluation & Explainability (`src/evaluation/`, `src/explain/` — 6 files)
| # | Original Path | Archived Path | Reason |
|---|---|---|---|
| 1 | `src/evaluation/ablation.py` | `archive/legacy_sprint1/src/evaluation/ablation.py` | Group B #1: legacy MSE/MAE `A/B/C0/C1` table formatter decoupled from `src/evaluation/__init__.py` |
| 2 | `src/explain/__init__.py` | `archive/legacy_sprint1/src/explain/__init__.py` | Group B #2: legacy Phase 4 H3 prototype explainability package |
| 3 | `src/explain/bank.py` | `archive/legacy_sprint1/src/explain/bank.py` | Group B #3: legacy segment bank collector for prototype init/projection |
| 4 | `src/explain/faithfulness.py` | `archive/legacy_sprint1/src/explain/faithfulness.py` | Group B #4: legacy H3 prototype/text knockout ablation |
| 5 | `src/explain/h3.py` | `archive/legacy_sprint1/src/explain/h3.py` | Group B #5: legacy H3 artifact writer decoupled from `src/training/train.py` |
| 6 | `src/explain/projection.py` | `archive/legacy_sprint1/src/explain/projection.py` | Group B #6: legacy prototype-to-segment projection |

### 2. Feature Selection & Selected Pipeline (`src/features/`, `src/data/`, `scripts/` — 3 files)
| # | Original Path | Archived Path | Reason |
|---|---|---|---|
| 7 | `src/features/selection.py` | `archive/legacy_sprint1/src/features/selection.py` | Group B #23: TreeSHAP + LightGBM selector replaced by Stage 1 4-group orthogonal basis + SPY/VIX |
| 8 | `src/data/selected_pipeline.py` | `archive/legacy_sprint1/src/data/selected_pipeline.py` | Tightly coupled to `src/features/selection.py` and fold-less `text_compact` cache |
| 9 | `scripts/prepare_selected_data.py` | `archive/legacy_sprint1/scripts/prepare_selected_data.py` | Tightly coupled to `src/data/selected_pipeline.py` and `src/features/selection.py` |

### 3. Legacy Models & Prototypes (`src/models/` — 19 files)
| # | Original Path | Archived Path | Reason |
|---|---|---|---|
| 10 | `src/models/timexer_dual.py` | `archive/legacy_sprint1/src/models/timexer_dual.py` | Group B #7: legacy MSE dual-stream TimeXer model |
| 11 | `src/models/timexer_backbone.py` | `archive/legacy_sprint1/src/models/timexer_backbone.py` | Group B #8: legacy backbone used by archived A/B/C0/C1/Dual models |
| 12 | `src/models/prototypes.py` | `archive/legacy_sprint1/src/models/prototypes.py` | Group B #9: legacy TimeXL prototype bank & losses |
| 13 | `src/models/timexl_integration.py` | `archive/legacy_sprint1/src/models/timexl_integration.py` | Group B #10: legacy `PrototypeResidual` adapter |
| 14 | `src/models/dlinear.py` | `archive/legacy_sprint1/src/models/dlinear.py` | Group B #11: legacy point-MSE DLinear (to be replaced by `DLinear-QR`) |
| 15 | `src/models/timexl_a.py` | `archive/legacy_sprint1/src/models/timexl_a.py` | Group B #12: legacy Model A (1D-CNN + prototypes) |
| 16 | `src/models/timexer_b.py` | `archive/legacy_sprint1/src/models/timexer_b.py` | Group B #13: legacy Model B |
| 17 | `src/models/timexer_c0.py` | `archive/legacy_sprint1/src/models/timexer_c0.py` | Group B #14: legacy Model C0 |
| 18 | `src/models/timexer_c1.py` | `archive/legacy_sprint1/src/models/timexer_c1.py` | Group B #15: legacy Model C1 |
| 19 | `src/models/timexer_c1_compact.py` | `archive/legacy_sprint1/src/models/timexer_c1_compact.py` | Group B #16: legacy C1 compact text MSE model |
| 20 | `src/models/timexer_selected.py` | `archive/legacy_sprint1/src/models/timexer_selected.py` | Group B #17: legacy `selected_40d` model |
| 21 | `src/models/timexer_factored.py` | `archive/legacy_sprint1/src/models/timexer_factored.py` | Group B #18: legacy factored-token point MSE sweep |
| 22 | `src/models/timexer_inverted.py` | `archive/legacy_sprint1/src/models/timexer_inverted.py` | Group B #19: legacy inverted-token point MSE sweep |
| 23 | `src/models/timexer_late_fusion.py` | `archive/legacy_sprint1/src/models/timexer_late_fusion.py` | Group B #20: legacy late-fusion point MSE sweep |
| 24 | `src/models/timexer_plain.py` | `archive/legacy_sprint1/src/models/timexer_plain.py` | Group B #21: legacy text-free point MSE baseline |
| 25 | `src/models/head.py` | `archive/legacy_sprint1/src/models/head.py` | Group B #22: legacy `ForecastHead` used solely by archived point models |
| 26 | `src/models/fft_patch.py` | `archive/legacy_sprint1/src/models/fft_patch.py` | Tightly coupled to `timexer_hierarchical.py` (rFFT excluded in Stage 1) |
| 27 | `src/models/timexer_hierarchical.py` | `archive/legacy_sprint1/src/models/timexer_hierarchical.py` | Legacy 3-layer hierarchical point/prototype TimeXer superseded by `TimeXerQR` |
| 28 | `src/models/timexer_hierarchical_mlp.py` | `archive/legacy_sprint1/src/models/timexer_hierarchical_mlp.py` | Early `Q=3` prototype wrapper superseded by Stage 1 `TimeXerQR` (`Q=15`, `H=10`) |

### 4. Legacy Configs (`configs/` — 2 files)
| # | Original Path | Archived Path | Reason |
|---|---|---|---|
| 29 | `configs/model/a.yaml` | `archive/legacy_sprint1/configs/model/a.yaml` | Group B #24: legacy Model A default removed from `configs/config.yaml` |
| 30 | `configs/explain/default.yaml` | `archive/legacy_sprint1/configs/explain/default.yaml` | Group B #25: legacy H3 explainability default removed from `configs/config.yaml` |

### 5. Obsolete Tests (`tests/` — 5 files)
| # | Original Path | Archived Path | Reason |
|---|---|---|---|
| 31 | `tests/test_feature_selection.py` | `archive/legacy_sprint1/tests/test_feature_selection.py` | Tests archived `src/features/selection.py` (TreeSHAP) |
| 32 | `tests/test_selected_pipeline.py` | `archive/legacy_sprint1/tests/test_selected_pipeline.py` | Tests archived `src/data/selected_pipeline.py` & `timexer_selected.py` |
| 33 | `tests/test_becker_features.py` | `archive/legacy_sprint1/tests/test_becker_features.py` | Tests legacy Becker/rFFT feature blocks & TreeSHAP selection |
| 34 | `tests/test_patch_fft.py` | `archive/legacy_sprint1/tests/test_patch_fft.py` | Tests archived `src/models/fft_patch.py` |
| 35 | `tests/test_quantile_forecasting.py` | `archive/legacy_sprint1/tests/test_quantile_forecasting.py` | Tests archived `timexer_hierarchical_mlp.py` & `selected_pipeline.py` |
