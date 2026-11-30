# Task Report: `t2-stage1-scoring-and-backtesting`

- **Branch:** `sprint-2/t2-stage1-scoring-and-backtesting`
- **Task ID:** `t2-stage1-scoring-and-backtesting`
- **Status:** Complete (all verification gates green)

## Changes Implemented

1. [`src/evaluation/stage1_scoring.py`](../../../src/evaluation/stage1_scoring.py)
   - `trapezoidal_es`: composite trapezoidal Expected Shortfall magnitude over all $\tau_j \le \beta$.
   - `trapezoidal_crps`: composite trapezoidal CRPS over arbitrary sorted quantile grids with piecewise-constant end segments $[0, \tau_1]$ and $[\tau_Q, 1]$.
   - `mean_pinball` & `weighted_quantile_loss`: masked pinball loss and standard normalized WQL.
   - `winkler_interval_score`: asymmetric $(1 - \alpha)$ interval score with $2/\alpha$ exceedance penalties.
   - `patton_fz0_loss`: Patton, Ziegel & Chen (2019) Eq. (6) zero-homogeneous joint $(\text{VaR}, \text{ES})$ scoring rule $\mathcal{L}_{\text{FZ0}}$ with $e = \min(\text{neg\_es}, -\epsilon) < 0$.
   - `evaluate_stage1_scores`: panel summary returning overall and per-anchor-horizon (`h in {1, 5, 10}`) metrics (`wql`, `mean_pinball`, `crps`, `winkler`, `fz0`, `es`, `coverage`, `left_tail_rate`, `right_tail_rate`, `mpiw`).

2. [`src/evaluation/econometric_tests.py`](../../../src/evaluation/econometric_tests.py)
   - `kupiec_lr_uc`, `christoffersen_lr_cc`, and `dynamic_quantile_oos_test` (Engle & Manganelli, 2004, Eq. 7–11).
   - `wilson_hmp` and `non_overlapping_hmp_test`: stride-$h$ non-overlapping subsample backtests using exact Binomial enumeration for `uc` and vectorized i.i.d. $\text{Bernoulli}(\beta)$ Monte-Carlo null distributions for `cc`/`dq`, aggregated via Wilson Harmonic Mean P-value.
   - `acerbi_szekely_z2`: strictly one-sided left-tail Expected Shortfall test ($H_1: Z_2 < 0$) with Newey-West HAC standard error (`lags = h - 1`).
   - `newey_west_hac_var`, `panel_diebold_mariano`, and `panel_giacomini_white`: cross-sectional daily mean differential $\bar{d}_{t+h}$ tests with Bartlett-kernel HAC (`lags = h - 1`).
   - `holm_bonferroni`: step-down FWER p-value adjustment.
   - `model_confidence_set`: Hansen, Lunde & Nason (2011) MCS with circular block bootstrap (`block_len = max(h, 10)`).

3. [`tests/test_stage1_eval_smoke.py`](../../../tests/test_stage1_eval_smoke.py)
   - `@pytest.mark.smoke` tests covering zero-degree homogeneity of $\mathcal{L}_{\text{FZ0}}$ loss differences, exactness and non-negativity of `trapezoidal_crps` / `trapezoidal_es` / `winkler_interval_score`, left-tail sensitivity of `acerbi_szekely_z2`, `non_overlapping_hmp_test` across $h \in \{1, 5, 10\}$, `panel_diebold_mariano`, `panel_giacomini_white`, `holm_bonferroni`, and `model_confidence_set`.

## Literature Grounding

- `Patton_Ziegel_Chen_2019_FZ0_ES.pdf` (pp. 5–6, Eq. (4)–(6)): zero-degree homogeneous $\mathcal{L}_{\text{FZ0}}$ loss.
- `Fissler_Ziegel_2016_Elicitability.pdf` (pp. 2 & 30, Cor. 5.5): joint elicitability of $(\text{VaR}, \text{ES})$.
- `Engle_Manganelli_2004_CAViaR_correct.pdf` (pp. 11–12 & 25–26, Eq. (7)–(11)): Dynamic Quantile regression test $\text{DQ}_{\text{OOS}}$.
- `Articles/text/Драфт_отчета_v6.md` (Sections 3.1, 4.3, 4.4): Stage 1 scoring rules, non-overlapping HMP protocol, left-tail $Z_2$, panel DM/GW with Newey-West HAC, Holm-Bonferroni, and Hansen MCS (`b = max(h, 10)`).

## Verification Outputs

- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/evaluation/stage1_scoring.py src/evaluation/econometric_tests.py tests/test_stage1_eval_smoke.py | head -n 60` -> `All checks passed!`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/evaluation/stage1_scoring.py src/evaluation/econometric_tests.py | head -n 60` -> `Success: no issues found in 2 source files`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_stage1_eval_smoke.py -q --tb=short` -> `5 passed in 1.31s`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest tests/test_metrics.py tests/test_stage1_eval_smoke.py -q --tb=short` -> `10 passed, 5 warnings in 1.29s`
