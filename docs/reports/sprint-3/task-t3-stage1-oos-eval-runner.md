# Sprint 3 Task Report: `t3-stage1-oos-eval-runner`

- **Branch:** `sprint-3/t3-stage1-oos-eval-runner`
- **Task ID:** `t3-stage1-oos-eval-runner`
- **Allowed Paths:**
  - `src/evaluation/oos_pipeline.py`
  - `scripts/run_stage1_oos_eval.py`
  - `tests/test_stage1_oos_eval_smoke.py`
  - `docs/reports/sprint-3/task-t3-stage1-oos-eval-runner.md`

## Summary of Changes

1. **OOS Evaluation Pipeline (`src/evaluation/oos_pipeline.py`):**
   - `FoldPredictions`: frozen dataclass holding per-fold `val2_*` (`[T_val2, N, H, Q]`, `[T_val2, N, H]`, `[T_val2, N]`) and `test_*` (`[T_test, N, H, Q]`, `[T_test, N, H]`, `[T_test, N]`) arrays plus optional `msg_vol_test` and `sigma_test` (`[T_test]`), with strict shape validation in `__post_init__`.
   - `stitch_calibrated_oos_folds(...)`: sorts folds chronologically by `fold_id`, calibrates each fold strictly isolated on its own Val-2 split via `calibrate_panel_asymmetric_cqr_aci`, and concatenates test trajectories along axis 0 (`raw_preds`, `cal_preds`, `targets`, `valid_mask`, `lower_cal`, `upper_cal`, `es_cal`, `eta_left`, `eta_right`, `alpha_left_traj`, `alpha_right_traj`, `fold_ids`, and optional `msg_vol`/`sigma`).
   - `audit_stitched_oos_model(...)`: evaluates Phase 1 (`raw_*`) and Phase 2 (`cal_*`) proper scores via `evaluate_stage1_scores`, computes per-ticker pass rates (`p >= 0.05`) across anchor horizons `h in {1, 5, 10}` separately for left & right `LR_uc`, `LR_cc`, and `DQ_OOS` via `non_overlapping_hmp_test` (Wilson HMP), and computes strictly one-sided left-tail-only `acerbi_szekely_z2` pass rates.
   - `compare_stitched_oos_models(...)`: audits all models, runs pairwise `panel_diebold_mariano` and `panel_giacomini_white` (Newey-West HAC with `L_HAC = h - 1` and optional `[1, msg_vol, sigma]` instruments) on `L_FZ0`, `WQL`, `Winkler`, and `CRPS`, applies step-down `holm_bonferroni` FWER control per metric family, and computes Hansen `model_confidence_set` with `block_len = max(h, 10)`.
   - `run_oos_evaluation_and_emit_summary(...)`: writes strict RFC-8259 `oos_report.json` atomically alongside deterministic `summary.json` via `src.utils.run_summary.write_run_summary`, catching runtime/OOM exceptions to emit `status="oom"` / `"failed"` before re-raising.

2. **CLI Runner (`scripts/run_stage1_oos_eval.py`):**
   - Exposes `--run-id`, `--model-spec NAME=FOLD1_DIR,FOLD2_DIR,FOLD3_DIR`, `--reference-model`, `--runs-dir`, `--alpha`, `--gamma`, `--window-size`, `--mc-samples`, `--n-boot`, `--anchor-horizons`, and `--seed`.
   - Loads `val2_predictions.pt` and `test_predictions.pt` safely (`weights_only=True`), runs fold-isolated stitching and OOS evaluation, and emits `FAILED`/`OOM` `summary.json` on input or runtime errors.

3. **Smoke Tests (`tests/test_stage1_oos_eval_smoke.py`):**
   - Marked `@pytest.mark.smoke` and isolated to `tmp_path` (zero writes to repo `artifacts/`).
   - Verifies chronological stitching and strict fold-isolated Val-2 warmup (perturbing Fold 2 Val-2 leaves Fold 1 and Fold 3 calibrated OOS outputs bit-identical).
   - Verifies Phase 1/Phase 2 metrics, left-tail-only `Z2` and separate left/right `LR_uc`/`LR_cc`/`DQ_OOS` pass rates in `[0, 1]`, pairwise DM/GW HAC lags (`h - 1`), Holm-Bonferroni adjustment, Hansen MCS (`block_len = max(h, 10)`), OOM/failure `summary.json` emission, and end-to-end CLI compatibility with `scripts.compare_runs.load_run_summary` (`status_label == 'OK'`) and `build_markdown_table`.

## Grounding

- `Articles/text/Диплом_v2.md` | Section 5.1.2 & 5.2.1-5.2.3 (Expanding Walk-Forward OOS 2021-2023 stitching, fold-isolated M=250 warmup, exact/MC non-overlapping Wilson HMP, left-tail Z2, panel DM/GW NW-HAC, Holm, MCS)
- `Articles/text/Драфт_отчета_v6.md` | Section 4.1-4.4
- `.agent/skills/05-remote-experiments/references/metrics-contract.md` | Minimal Envelope Schema & Agnostic Aggregation
- `src/utils/run_summary.py`, `src/evaluation/asymmetric_cqr_aci.py`, `src/evaluation/stage1_scoring.py`, `src/evaluation/econometric_tests.py`, `scripts/compare_runs.py`

## Verification

1. **Ruff check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/evaluation/oos_pipeline.py scripts/run_stage1_oos_eval.py tests/test_stage1_oos_eval_smoke.py | head -n 60
   ```
   Output: `All checks passed!` (exit code `0`)

2. **Mypy type check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/evaluation/oos_pipeline.py scripts/run_stage1_oos_eval.py | head -n 60
   ```
   Output: `Success: no issues found in 2 source files` (exit code `0`)

3. **Smoke tests:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_stage1_oos_eval_smoke.py -q --tb=short
   ```
   Output: `5 passed in 5.77s` (exit code `0`)

4. **Full test suite:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short
   ```
   Output: `155 passed, 37 warnings in 15.73s` (exit code `0`)
