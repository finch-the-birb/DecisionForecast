# Sprint 2 Task Report: `t1-asymmetric-cqr-aci`

## Summary of Changes
- **`src/evaluation/asymmetric_cqr_aci.py`**:
  - Implemented `finite_sample_conformal_quantile(scores, alpha_tail)` computing the non-parametric finite-sample empirical order statistic at level `min(1.0, ceil((1 - alpha_tail) * (M + 1)) / M)` over finite 1D residual buffers (`np.partition`, zero `norm.ppf` / `scipy.stats`).
  - Defined frozen dataclass `AsymmetricCQRACIResult` with fields `lower_cal`, `upper_cal`, `eta_left`, `eta_right`, `alpha_left_traj`, `alpha_right_traj`, `es_cal`, `quantiles_cal`, and `summary`.
  - Implemented `calibrate_series_asymmetric_cqr_aci(...)` using strictly `h`-lagged rolling calibration windows `I_cal^(t,h) = {t - h - M + 1, ..., t - h}`, separate left/right CQR residuals (`q_low - y`, `y - q_high`), independent left/right `h`-lagged Online ACI updates (`gamma=0.0` for static Split/Rolling-CQR, `gamma>0.0` for Online ACI), optional `valid_cal`/`valid_test` masking, and `es_cal = es_raw_test + eta_left`.
  - Implemented `calibrate_panel_asymmetric_cqr_aci(...)` running `calibrate_series_asymmetric_cqr_aci` independently per ticker `k in 0..N-1` and per horizon `h in 1..H` (zero cross-ticker residual or `alpha_t` pooling), translating `eta_left` onto all embedded left-tail quantiles `tau_j <= alpha / 2` (and `eta_right` onto `tau_j >= 1 - alpha / 2`), and computing `es_cal` via composite trapezoidal rule + `eta_left`.
- **`tests/test_asymmetric_cqr_aci_smoke.py`**:
  - Added 7 `@pytest.mark.smoke` unit/invariant tests covering exact finite-sample quantiles, AST/source check for zero `norm.ppf`/`scipy`, zero lookahead across horizons `h in {1, 5, 10}` when perturbing `y_test[>= t - h + 1]`, `gamma=0.0` vs asymmetric `gamma>0.0` ACI adaptation, strict panel ticker isolation, and exact `es_cal == es_raw + eta_left` & `MPIW_cal == MPIW_raw + mean(eta_left) + mean(eta_right)` identities.

## Literature Grounding
- `[models/TSmodels/Romano_2019_CQR.pdf | page 4-5, 18 | Eq. (9)-(11), Lemma 2]`: CQR conformity residuals and finite-sample inflated empirical quantile `ceil((1 - alpha_tail) * (M + 1)) / M`.
- `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | page 3 | Eq. (2)]`: Online ACI adaptive miscoverage recursion `alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), alpha_min, alpha_max)`.
- `[Articles/text/Драфт_отчета_v6.md | Section 3.1, 4.1-4.2]`: Composite trapezoidal Expected Shortfall on `STAGE1_QUANTILES`, per-ticker fold-isolated `h`-lagged asymmetric CQR+ACI (`M=250`), `ES_cal = ES_raw + eta_left`, and `MPIW_cal = MPIW_raw + mean(eta_left) + mean(eta_right)`.

## Verification Outputs
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/evaluation/asymmetric_cqr_aci.py tests/test_asymmetric_cqr_aci_smoke.py | head -n 60`
  - `All checks passed!`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/evaluation/asymmetric_cqr_aci.py | head -n 60`
  - `Success: no issues found in 1 source file`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_asymmetric_cqr_aci_smoke.py -q --tb=short`
  - `7 passed in 0.94s`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest tests/test_conformal_aci.py tests/test_asymmetric_cqr_aci_smoke.py -q --tb=short`
  - `10 passed, 5 warnings in 1.35s` (`PytestUnknownMarkWarning` on `smoke` because `pyproject.toml` is forbidden to edit).
