# Sprint 3 Task Report: `t4-train-summary-and-text-cache-wiring`

- **Branch:** `sprint-3/t4-train-summary-and-text-cache-wiring`
- **Task ID:** `t4-train-summary-and-text-cache-wiring`
- **Allowed Paths:**
  - `src/training/train.py`
  - `tests/test_train_summary_smoke.py`
  - `docs/reports/sprint-3/task-t4-train-summary-and-text-cache-wiring.md`

## Summary of Changes

1. **`src/training/train.py`**:
   - **`build_stage1_panel_loaders(cfg: DictConfig)`**:
     - Switched panel cache resolution/loading to `stage1_panel_cache_path` and `load_stage1_panel_cache` from `src.data.stage1_cache`.
     - Scoped `stage1_walk_forward_splits` to the configured `fold` (`folds=(DEFAULT_FOLDS[fold_id - 1],)`) so single-fold panel caches do not require future-fold calendar dates.
     - Added `_load_optional_text_bags`: when `cfg.data.text.enabled` is true and `stage1_text_bag_cache_path(root, ticker_set, fold_id, layer_mode=...)` exists, validates calendar, ticker order, `fold_id`, and `layer_mode`, then passes `bag_embs_panel`, `bag_mask_panel`, and `msg_count_panel` into `SynchronizedPanelDataset` for all 4 splits (`train`, `val1`, `val2`, `test`). When `cfg.data.text.enabled` is true and a multimodal model requiring text (`_model_uses_text(cfg)`) has no text-bag cache, raises a clear `FileNotFoundError`.
   - **`run_stage1_training(..., run_id=None, runs_dir=None)`**:
     - Added `_resolve_summary_target` defaulting `run_id` to `cfg.experiment.get("run_id") or cfg.experiment.name` and `runs_dir` to `cfg.paths.get("runs_dir", "artifacts/runs")`, validating `run_id` upfront.
     - Saves `val2_predictions.pt` (`{"preds", "targets", "valid_mask"}`) in `out_dir` alongside `test_predictions.pt` and `calibrated_predictions.pt`.
     - Tracks non-finite losses/metrics (`nan_detected`) across `train_stage1_epoch`, `evaluate_stage1_panel`, and final `combined` metrics via `sanitize_flat_metrics` and `_exception_indicates_nan`.
     - Emits deterministic `runs_dir / run_id / "summary.json"` via `write_run_summary` on success (`status="ok"`) and wraps execution in `try ... except BaseException` so OOM (`classify_exception_status` -> `"oom"`) and runtime/NaN failures (`status="failed"`, `nan_detected`) still emit `summary.json` before re-raising.

2. **`tests/test_train_summary_smoke.py`**:
   - Added 1-batch end-to-end synthetic smoke test (`batch_size=2`, `N=4`, `L=96`, `H=10`, `Q=15`, `num_workers=0`, 1 epoch) building panel + FinBERT text-bag caches in `tmp_path`, loading via `build_stage1_panel_loaders`, running `run_stage1_training`, verifying `val2_predictions.pt` and `summary.json`, and checking `scripts.compare_runs.load_run_summary` (`"OK"`) and `build_markdown_table`.
   - Added missing text-bag cache policy tests (`FileNotFoundError` for multimodal `timexer_qr` M3 with text enabled; clean pass when `data.text.enabled=false` or numerical-only `dlinear_qr`).
   - Added failure/NaN/OOM smoke tests verifying `status="failed"` + `nan_detected=True` (`FloatingPointError`), `status="ok"` + `nan_detected=True` (non-finite metric sanitized to `null`), `status="failed"` (runtime exception), and `status="oom"` (`CUDA out of memory`), all validated via `scripts.compare_runs`.

## Grounding

- `.agent/skills/05-remote-experiments/references/metrics-contract.md` | Minimal Envelope Schema & Separation of Concerns
- `scripts/compare_runs.py` | `load_run_summary`, `_resolve_status_label`, `build_markdown_table`
- `Articles/text/Диплом_v2.md` | Section 5.1.1–5.1.2 (4-stage walk-forward split, fold-isolated FinBERT bags, Val-2 predictions for OOS stitching)

## Verification

1. **Ruff check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/training/train.py tests/test_train_summary_smoke.py | head -n 60
   ```
   Output: `All checks passed!` (exit code `0`)

2. **Mypy type check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/training/train.py | head -n 60
   ```
   Output: `Success: no issues found in 1 source file` (exit code `0`)

3. **Smoke tests:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_train_summary_smoke.py tests/test_stage1_train_wiring_smoke.py -q --tb=short
   ```
   Output: `19 passed in 6.89s` (exit code `0`)

4. **Full pytest suite:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short
   ```
   Output: `153 passed, 37 warnings in 12.39s` (exit code `0`)

> Note: `tests/test_train_summary_smoke.py` writes exclusively to `tmp_path`. Running the pre-existing `tests/test_stage1_train_wiring_smoke.py` (outside `allowed_paths`) invokes `run_stage1_training` without setting `cfg.paths.runs_dir`, which writes to `artifacts/runs/` under the default contract; that untracked directory was removed after verification so the repository stays clean.
