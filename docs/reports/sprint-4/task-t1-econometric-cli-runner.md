# Sprint 4 Task Report — `t1-econometric-cli-runner`

## Summary
Implemented the causal Stage 1 econometric baselines runner and CLI wrapper for `qr_ridge`, `gjr_garch`, and `caviar_as` on fold-isolated `stage1_panel_{ticker_set}_fold{fold_id}.npz` caches, with Asymmetric CQR+ACI calibration, Stage 1 proper scoring, `.pt` bundle export compatible with `scripts/run_stage1_oos_eval.py::_load_model_folds`, and RFC-8259 `summary.json` emission compatible with `scripts/compare_runs.py`.

## Files Created
- `src/training/econometric_runner.py`
  - `ECONOMETRIC_MODELS = frozenset({"qr_ridge", "gjr_garch", "caviar_as"})`
  - `predict_econometric_split(...)`: strictly causal panel prediction returning `(preds [T_eval, N, H, Q] float64, targets [T_eval, N, H] float64, valid_mask [T_eval, N] bool)`. For `qr_ridge`, fits `RobustExoScaler` + `QRRidgeBaseline` strictly on `train_indices` using per-window `selective_revin_stage1` and direct cumulative log-return targets; for `gjr_garch` and `caviar_as`, feeds strictly causal tradable return histories `returns[:end_idx, k]` (optionally capped via `max_history` and refitted on `refit_every` cadence in chronological order) to `GJRGARCHSkewTBaseline.fit_predict` / `CAViaRASBaseline.fit_predict`.
  - `run_stage1_econometric_fold(...)`: loads `stage1_panel_{ticker_set}_fold{fold_id}.npz`, splits via `stage1_walk_forward_splits`, computes Val-2 & Test predictions, calibrates via `calibrate_panel_asymmetric_cqr_aci`, scores via `evaluate_stage1_scores`, saves `val2_predictions.pt`, `test_predictions.pt`, `calibrated_predictions.pt`, `metrics.json`, and emits `runs_dir/<run_id>/summary.json` via `write_run_summary` (catching exceptions to emit `status='oom'`/`'failed'` before re-raising).
- `scripts/run_stage1_econometric.py`
  - CLI entrypoint (`build_parser`, `main`) supporting `--model`, `--data-root`, `--ticker-set`, `--fold`, `--output-dir`, `--run-id`, `--runs-dir`, `--lookback`, `--horizon`, `--embargo-bars`, `--alpha`, `--gamma`, `--window-size`, `--l2-alpha`, `--qr-max-iter`, `--min-history`, `--max-history`, `--refit-every`, `--max-train-windows`, and `--max-eval-windows`.
- `tests/test_econometric_runner_smoke.py`
  - Synthetic `@pytest.mark.smoke` suite (`N=3`, `L=32`, `H=10`, `Q=15`, exclusively in `tmp_path` with zero `data/` reads or repo `artifacts/` writes) verifying shapes/dtypes/non-crossing, strict causality under Test-split perturbations, CLI end-to-end artifacts, `_load_model_folds` + `stitch_calibrated_oos_folds` + `audit_stitched_oos_model` compatibility, `load_run_summary` (`status_label == "OK"`), and `FAILED` / `OOM` summary emission.

## Grounding
- `Articles/text/Диплом_v2.md` | Section 5.1.3 Table 5.1 (QR-Ridge, GJR-GARCH(1,1) Skew-t, CAViaR-AS)
- `Articles/models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf` | p. 9, 33 | Eq. 5
- `.agent/skills/05-remote-experiments/references/metrics-contract.md` | Minimal Envelope Schema

## Verification
All checks executed with `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv`:
- `ruff check src/training/econometric_runner.py scripts/run_stage1_econometric.py tests/test_econometric_runner_smoke.py`: `All checks passed!`
- `mypy --ignore-missing-imports src/training/econometric_runner.py scripts/run_stage1_econometric.py`: `Success: no issues found in 2 source files`
- `pytest -o "markers=smoke" -m smoke tests/test_econometric_runner_smoke.py -q --tb=short`: `8 passed in 45.16s`
- `pytest -q --tb=short`: `166 passed, 39 warnings in 57.77s` (followed by `rm -rf artifacts/` cleanup)
