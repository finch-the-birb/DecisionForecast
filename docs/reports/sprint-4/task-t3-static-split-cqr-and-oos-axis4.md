# Sprint 4 Task Report: `t3-static-split-cqr-and-oos-axis4`

- **Branch:** `sprint-4/t3-static-split-cqr-and-oos-axis4`
- **Task ID:** `t3-static-split-cqr-and-oos-axis4`
- **Allowed Paths:**
  - `src/evaluation/asymmetric_cqr_aci.py`
  - `src/evaluation/oos_pipeline.py`
  - `scripts/run_stage1_oos_eval.py`
  - `tests/test_axis4_calibration_modes_smoke.py`
  - `docs/reports/sprint-4/task-t3-static-split-cqr-and-oos-axis4.md`

## Summary of Changes

1. **Axis 4 Calibration Modes (`src/evaluation/asymmetric_cqr_aci.py`):**
   - Added `CALIBRATION_MODES = frozenset({"raw", "static_split_cqr", "asymmetric_cqr_aci"})`.
   - Added `calibrate_panel_raw_passthrough(...)` (Axis 4 `C0` / `Cal-0 Raw QR`): returns zero conformal shifts (`eta_left == 0`, `eta_right == 0`, `lower_cal == q_low`, `upper_cal == q_high`, `es_cal == es_raw`, `quantiles_cal == test_preds`, `alpha_left_traj == alpha/2`, `alpha_right_traj == alpha/2`) in the `AsymmetricCQRACIResult` contract.
   - Added `calibrate_panel_static_split_cqr(...)` (Axis 4 `C1` / `Cal-1 Static Split-CQR`): computes static `finite_sample_conformal_quantile` at level `alpha / 2` on `Val-2` left (`q_low - y`) and right (`y - q_high`) residuals per ticker `k` and horizon `h` independently (zero cross-ticker pooling, zero Test leakage, zero online ACI adaptation), broadcasts constant `eta_left`/`eta_right` across all Test dates `t`, updates `quantiles_cal` tail levels (`<= alpha/2` and `>= 1 - alpha/2`), and sets `es_cal = es_raw + eta_left`.
   - Extracted shared panel validation and tail-shift/summary helpers (`_validate_test_panel_inputs`, `_validate_cal_panel_inputs`, `_finalize_panel_result`) shared across `C0`, `C1`, and `C2` (`calibrate_panel_asymmetric_cqr_aci`), keeping `C2` behavior unchanged.

2. **OOS Pipeline Dispatch (`src/evaluation/oos_pipeline.py`):**
   - Extended `stitch_calibrated_oos_folds(...)` with backward-compatible keyword argument `calibration_mode: Literal["raw", "static_split_cqr", "asymmetric_cqr_aci"] = "asymmetric_cqr_aci"`, validating against `CALIBRATION_MODES` and dispatching per fold to `calibrate_panel_raw_passthrough` (`C0`), `calibrate_panel_static_split_cqr` (`C1`), or `calibrate_panel_asymmetric_cqr_aci` (`C2`).

3. **OOS CLI Runner (`scripts/run_stage1_oos_eval.py`):**
   - Added `--calibration-mode {raw,static_split_cqr,asymmetric_cqr_aci}` (default `asymmetric_cqr_aci`) and forwarded it to `stitch_calibrated_oos_folds(...)`.

4. **Smoke Tests (`tests/test_axis4_calibration_modes_smoke.py`):**
   - Marked `@pytest.mark.smoke` and isolated to `tmp_path` with zero writes to repo `artifacts/`.
   - Verifies `CALIBRATION_MODES`, `C0` zero-shift identities, `C1` constant `eta_left`/`eta_right` over Test time axis `t`, exact parity against `finite_sample_conformal_quantile` on `Val-2`, zero Test leakage under arbitrary `test_targets` perturbation, strict ticker isolation, `all-masked Val-2` fallback, `stitch_calibrated_oos_folds` mode dispatch and fold-isolated `C1` invariance, and end-to-end `scripts/run_stage1_oos_eval.py` execution with `--calibration-mode raw` and `--calibration-mode static_split_cqr`.

## Grounding

- `Articles/text/Диплом_v2.md` | Section 5.2.2 Table 5.2 (Axis 4: `C0` Raw, `C1` Static Split-CQR, `C2` Asymmetric CQR+ACI) & Section 5.3.1 Table 5.3 (`Cal-0`, `Cal-1`)
- `Articles/models/TSmodels/Romano_2019_CQR.pdf` | p. 4-5, 18 | Eq. (9)-(11), Lemma 2
- `docs/sprint-plan.json` | Task `t3-static-split-cqr-and-oos-axis4` interface contract & invariants

## Verification

1. **Ruff check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/evaluation/asymmetric_cqr_aci.py src/evaluation/oos_pipeline.py scripts/run_stage1_oos_eval.py tests/test_axis4_calibration_modes_smoke.py | head -n 60
   ```
   Output: `All checks passed!` (exit code `0`)

2. **Mypy type check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/evaluation/asymmetric_cqr_aci.py src/evaluation/oos_pipeline.py scripts/run_stage1_oos_eval.py | head -n 60
   ```
   Output: `Success: no issues found in 3 source files` (exit code `0`)

3. **Smoke tests:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_axis4_calibration_modes_smoke.py tests/test_asymmetric_cqr_aci_smoke.py tests/test_stage1_oos_eval_smoke.py -q --tb=short
   ```
   Output: `18 passed in 7.49s` (exit code `0`)

4. **Full test suite:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short
   ```
   Output: `164 passed, 39 warnings in 17.81s` (exit code `0`)
