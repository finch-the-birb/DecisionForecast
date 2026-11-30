# Sprint 1 Task Report: `t1-legacy-cleanup-and-configs`

**Branch:** `sprint-1/t1-legacy-cleanup-and-configs`  
**Task ID:** `t1-legacy-cleanup-and-configs`  

## Changes Made

1. **Legacy Archival (`archive/legacy_sprint1/`):**
   - Moved 35 Group B / tightly coupled legacy files via `git mv` (zero permanent deletions, zero `data/` edits) and documented every move in `archive/legacy_sprint1/MANIFEST.md`:
     - `src/evaluation/ablation.py`
     - `src/explain/{__init__,bank,faithfulness,h3,projection}.py`
     - `src/features/selection.py`
     - `src/data/selected_pipeline.py`
     - `scripts/prepare_selected_data.py`
     - `src/models/{timexer_dual,timexer_backbone,prototypes,timexl_integration,dlinear,timexl_a,timexer_b,timexer_c0,timexer_c1,timexer_c1_compact,timexer_selected,timexer_factored,timexer_inverted,timexer_late_fusion,timexer_plain,head,fft_patch,timexer_hierarchical,timexer_hierarchical_mlp}.py`
     - `configs/model/a.yaml`, `configs/explain/default.yaml`
     - `tests/{test_feature_selection,test_selected_pipeline,test_becker_features,test_patch_fft,test_quantile_forecasting}.py`

2. **Surgical Decoupling:**
   - `src/evaluation/__init__.py`: removed `ablation` import/exports; kept metrics exports.
   - `src/features/__init__.py`: removed `selection` import/exports; kept `technical` exports.
   - `src/models/__init__.py`: removed archived model/prototype imports; kept `heads` and `outputs` exports.
   - `src/models/outputs.py`: removed `PrototypeLosses` import/usage; kept `ModelOutput(pred, segments=None)` and `compute_pred_loss`.
   - `src/training/train.py`: removed dead top-level imports (`src.explain`, archived `src.models.*`), prototype init/projection/logging, H3 explainability calls, and legacy model branches so `import src.training.train` succeeds cleanly.

3. **Config Fixes & Stage 1 Skeleton:**
   - `configs/data/fnspid_dual_ts.yaml`: replaced stub `${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json` with `data/signatures/paper_fold${data.fold}_signature_volatility_30ts.json`.
   - `configs/data/fnspid_stage1.yaml`: created Stage 1 protocol config (`lookback_T: 96`, `patch_len: 16`, `patch_stride: 8`, `horizon: 10`, `purge_bars: 9`, `embargo_bars: 14`, `folds: [1, 2, 3]`, `splits: [train, val_1, val_2, test]`, 61 `tickers.paper` excluding `UNH` and `VZ`, `selective_revin: true`, `basis: four_group_orthogonal_plus_macro`, FinBERT `layer11` text config with `raw_dim: 768`, `d_bot: 64`, `d_mil: 32`, `text_dim: 16`, `dropout: 0.4`, `market_tz: America/New_York`, `close_time: '16:00'`, `fold_isolated_cache: true`).
   - `configs/model/timexer_qr.yaml`: created Stage 1 `TimeXer-QR` config (`mode: M3`, `horizon: 10`, `d_model: 64`, `n_heads: 4`, `e_layers: 2`, `d_ff: 256`, `dropout: 0.1`, `patch_len: 16`, `patch_stride: 8`, Q=15 left-skewed quantile grid, `loss: {kind: quantile_huber, delta: 0.001, lambda_cross: 1.0}`, `chernozhukov_sort_eval_only: true`).
   - `configs/config.yaml`: updated defaults to `[data: fnspid_stage1, model: timexer_qr, train: default, _self_]`.

4. **Smoke Tests (`tests/test_stage1_configs_smoke.py`):**
   - Verified Stage 1 Hydra composition (`L=96, P=16, S=8, H=10, Q=15`, 61 paper tickers without `UNH`/`VZ`), absence of `paper_fold1_signature_30ts.json` in `configs/`, fold-interpolated `fnspid_dual_ts.yaml`, clean imports of all surviving `src/` modules, and `ModelOutput`/`compute_pred_loss` finite backward gradients.

## Grounding Citations
- `AUDIT_REPORT_2026-11-21.md` | Section R1 & R2 Node 1 (P0 signature stub and Group B legacy dependencies)
- `archive/legacy_candidates_2026-11-21/MANIFEST.md` | Part 2 (Group B items #1–25)
- `Articles/text/Драфт_отчета_v6.md` | Section 3.1–3.3 (Q=15 grid, H=10, L=96, P=16, S=8, Quantile Huber `delta=1e-3`, `lambda_cross`, FinBERT + Gated MIL + Next-Session Binding `16:00 America/New_York`)
- `Articles/text/Диплом_v2.md` | Section 5.1.1–5.1.2 (`N=61` excluding `UNH` and `VZ`, 4-stage walk-forward `Train/Val-1/Val-2/Test`, `purge=9`, `embargo=14`)

## Verification Commands & Outputs

1. **Ruff (touched Python files):**
   `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/evaluation/__init__.py src/features/__init__.py src/models/__init__.py src/models/outputs.py src/training/train.py tests/test_stage1_configs_smoke.py`
   -> `All checks passed!` (exit code 0)

2. **Mypy:**
   `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/models/outputs.py src/evaluation/__init__.py src/features/__init__.py | head -n 60`
   -> `Success: no issues found in 3 source files` (exit code 0)

3. **Smoke Pytest:**
   `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_stage1_configs_smoke.py -q --tb=short`
   -> `4 passed in 2.34s` (exit code 0)

4. **Full Pytest Suite:**
   `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short`
   -> `78 passed, 5 warnings in 5.77s` (exit code 0)
