# ADR-020: Modular Stage 1 Training, Composable Hydra Tree, Aggressive Pruning, and Stage 2 Handoff Gate

- **Date:** 2026-12-14
- **Status:** Accepted
- **Sprint:** Sprint R2 (Track 1 Work Package 1A — Phases 2, 3 & 4)

## Context
After Sprint R1 (`ADR-019`) proved `< 1e-6` 5-step equivalence between `Stage1Forecaster` and the frozen Stage 1 baseline (`v1.0-paper-stage1-pre-refactor`) across all 35 retained `(backbone, fusion, aggregator)` combinations, the repository still carried `~69.1k` LOC of accumulated research debt: a `3,641`-LOC monolithic `src/training/train.py`, `63` copied per-sprint Hydra YAMLs (`4,388` LOC) with `W2.6` default mismatches (`lookback_T=96`, `patch_len=16`, `batch_size=32`, `gamma=0.005`, `norm_scope=all`), `2,441` LOC of hardcoded tuple matrices in `scripts/run_stage1_matrix.py`, superseded neural wrappers/heads/losses/data pipelines, and `80` additive test files (`28,973` LOC).

## Decision
1. **Modular Registry-Driven Training (`src/training/{builder,engine,evaluator,cli}.py` + `src/train.py`, `913` LOC):**
   - Replaced `src/training/train.py` with `builder.py` (resolving backbones, text aggregators, fusions, quantile heads, and scale heads dynamically via `src.stage1` registries and auto-adapting `TextBagAggregator.raw_dim` from fold cache metadata), `engine.py` (causal epoch loop, functional `apply_excess_loss_ogm_ge`, `val_1` early stopping, and offline 1-batch `run_synthetic_dry_run`), `evaluator.py` (`.pt` fold exports, `val_2 -> test` asymmetric $\sigma$-CQR calibration aligned on `sigma_panel`/`sigma_h`, and RFC-8259 `summary.json`), and `cli.py` (`python -m src.training.cli`).
   - Slimmed `src/training/econometric_runner.py` (`1,299 -> 528` LOC) while preserving 100% of `GJR-GARCH`, `CAViaR-AS`, and `QR-Ridge` fold evaluation entrypoints for Sprint R3.
2. **Composable Hydra Config Tree (`63 -> 18` YAMLs, `336` LOC) & Declarative Matrix Runner (`276` LOC):**
   - Replaced all `53` `configs/model/*.yaml` and `8` `configs/data/fnspid*.yaml` files with orthogonal groups (`configs/backbone/`, `configs/fusion/`, `configs/embedding/`, `configs/aggregator/`, `configs/data/{c100,c300}.yaml` referencing `${data.root}/cache/paper_clean*_universe.json`, `configs/train/default.yaml`, `configs/matrices/stage1_ablation.yaml`), aligning defaults to canonical Stage 1 values (`lookback_T=60`, `patch_len=12`, `patch_stride=6`, `batch_size=16`, `calibration.gamma=0.0`, `score_scale_mode=sigma`, `tail_mode=endpoint_only`, `norm_scope=target_only`).
   - Replaced `scripts/run_stage1_matrix.py` (`2,441 -> 276` LOC) with a declarative YAML runner enforcing single-SHA purity via `resolve_git_sha`.
3. **Decoupled 35-Combo Golden Parity & Aggressive Non-Ablation Pruning (`69,099 -> 16,485` Tracked LOC, `-76.1%`):**
   - Exported mapped initial `Stage1Forecaster` weights (`2,723` tensors across 35 combos, `seed=42`) to gitignored `artifacts/golden/stage1_golden_init_weights_s42.npz` alongside immutable Phase-0 `stage1_golden_s42.npz` (`max|q_hat_diff| = 4.470e-8 < 1e-6`), removing all legacy imports from `src/stage1/golden_snapshot.py` (`235` LOC).
   - Deleted superseded modules (`src/data/{dataset,text_series,text_compact,collate,embeddings}.py`, `src/models/{timexer_qr,baselines_neural,multimodal_fusion,timemixer_qr,heads,losses,fusion,outputs,ablate}.py`, `src/stage1/legacy_bridge.py`, `src/evaluation/{conformal,garch_baseline,metrics,plot_inference}.py`, `DirectHTQFHead`, `TailRobustDirectQuantileLoss`, `Stage1QuantileHuberLoss`, and 5 one-off diagnostic scripts), persisting `embedding_provider` & `raw_dim` fold metadata in `src/data/stage1_cache.py` (`555` LOC) and keeping `src/` at **`9,657` LOC** (`<= 10,500` cap).
4. **Phase 4 Submodule Hook Polish & 14 Contract Test Suites (`tests/` = `2,206` LOC):**
   - Invoked all `Stage1Forecaster` `nn.Module` submodules via `nn.Module.__call__` (enabling PyTorch `register_forward_hook` and Stage 2 LoRA adapters) and cast `x_text` upfront to `(tokens.device, tokens.dtype)` in `TimeMMDFusion`.
   - Consolidated `80` legacy test files (`28,973` LOC) into `14` parameterized contract suites (`test_01`..`test_14`, `2,206` LOC), verifying Stage 2 `Stage1Output` SOCP + frozen-base rank-2 LoRA hooks and zero-edit external `@register_backbone` / 384D `HFTransformerEmbeddingProvider` execution.

## Grounding
- Papers:
  - `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)]`
  - `[models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, App. J]`
  - `[models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]`
  - `[models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)]`
  - `[models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5 | Sec. 3]`, `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]`, `[models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | pp. 5-7 | Eqs. (6)-(8)]`

## Rejected Alternatives
- **Regenerating Golden Reference From Clean Scratch Init Only:** Rejected; keeping immutable Phase-0 `stage1_golden_s42.npz` paired with `stage1_golden_init_weights_s42.npz` proves genuine `< 1e-6` mathematical parity against the pre-refactor codebase even after legacy classes are deleted.
- **Mutating `pyproject.toml` to Suppress Untyped Imports:** Rejected; explicit `# type: ignore[import-untyped]` annotations on third-party `pandas`/`scipy`/`arch` imports achieved `0` raw `uv run mypy src/ tests/` errors without touching locked configuration files.

## Verification Results
- `LOC`: `src/ = 9,657` (`<= 10,500`), `configs/ = 336` (`<= 450`), `tests/ = 2,206` (`<= 3,800`), `scripts/ = 4,286` tracked (`4,725` incl. untracked local scripts), **total = `16,485` tracked / `16,924` on-disk (`<= 18,000`)**.
- `ruff`: `0` errors across all `src/`, `tests/`, `configs/`, and non-pod `scripts/` *(untouched `scripts/pod_sync_ssh.py` retains 1 pre-existing `EXE001` mode warning per strict `scripts/pod_*` no-touch boundary)*.
- `mypy`: `uv run mypy src/ tests/` — `Success: no issues found in 64 source files` (`0` errors).
- `pytest`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -q --tb=short` — **`76 passed` (`100%` pass, `0` failures, `0` warnings)**.

## Consequences
- Work Package 1A (`SPEC-STAGE1-FRAMEWORK-REFACTOR.md` Phases 0–4) is 100% complete on `refactor/stage1-framework`.
- **Next (`Sprint R3`):** Execute Work Package 1B (`SPEC-LEVEL3-EVAL-CQR-AND-BASELINES.md`) on `refactor/stage1-framework` (`auto_nw94` `L_HAC` + HLN DM/GW, multi-reference `PatchTST + CA` & per-fold `2021/2022/2023` OOS breakdown, unified & panel-shrunk $\sigma$-CQR + `left_tail_smooth` + Basel III traffic-light audit, equal-info CPU baselines `GARCH-X` & `LightGBM-QR`, and FNSPID survivorship/descriptive stats CLI) prior to `GATE-1` (`/audit-state`).
