# ADR-008: Stage 1 Bugfixes, Asymmetric GJR-EWMA Volatility, Horizon Scale Head, and De-Stationary Conditioning

- **Date:** 2026-12-04
- **Status:** Accepted
- **Sprint:** Sprint 4.7 (Out-of-Band Bugfixes + Volatility-Regime & Horizon-Scale Upgrade)

## Context
A 5-seed audit of Stage 1 runs after Sprint 4.6 (`zero_drift_denorm=true`, `ewma_20`) showed `timexer_m3` closing most of the previous CRPS gap (`0.02300` vs `0.02288` for `gjr_garch`), yet no neural model beat `gjr_garch` or `gjr_garch_frozen` across 5 seeds:
1. **`gjr_garch_frozen` outperformed `timexer_m3` across all 5 seeds:** Lower `cal_crps` (`0.02294` vs `0.02305`), lower `cal_wql` (`0.36864` vs `0.37447`, Holm DM & GW `p < 0.05` on `5/5` seeds across `h=1,5,10`), better left tails (`cal_fz0 = -2.3970` vs `-2.3601`, `cal_winkler = 0.19693` vs `0.19980`, `dq_h1 = 0.833` vs `0.521`), and `0/5` `CAL MCS` survival for `timexer_m3` on `wQL` (`h=1,5,10`). Even `dlinear_qr` (`29k` params) achieved better calibrated tails (`cal_fz0 = -2.4160`, `cal_winkler = 0.19651`, `dq_h1 = 0.875`).
2. **Text branch `M3` added zero value over unimodal `M1`:** `timexer_m1` (`cal_crps = 0.02303`, `cal_wql = 0.37390`, `cal_fz0 = -2.3625`) matched `timexer_m3`, while `timexer_m3_textprobe`'s `text_gate` stayed near zero (`0.033–0.054`). Primary neural engineering in Sprint 4.7 therefore targets the unimodal numerical backbone `timexer_m1`.
3. **Four prerequisite engineering bugs (`TUNE_OR_FIX`):**
   - `C1_static_cqr` suffered an `FZ0` blow-up (`cal_fz0 = +5332.76`) due to disabled `rearrange_quantiles` and missing `_guard_negative_eta_left`, plus an edge case in `_guard_negative_eta_left` when `es_raw <= 0` or `q_low_raw >= 0`.
   - `PatchTSTQR` exhibited `BatchNorm1d` non-i.i.d. running-statistic drift (`cal_fz0 = +28.20` on `s42` Fold 1), and `timexer_d1` suffered recursive 10-step rollout `NaN` failures on `9/15` folds.
   - Fixed `lambda_cross = 1.0` without normalizing by quantile spacing $\Delta\tau$ over-stiffened the dense left tail (`0.005..0.05`), raising Winkler width and degrading `dq_h1`.
   - Unscaled additive CQR+ACI treated `0.6σ` calm regimes and `3σ` crisis regimes identically, inflating average interval width.

## Decision
Implemented four disjoint DAG tasks across two waves on `feat/phase2-timexer`:

1. **Part A Calibration, `PatchTSTQR` & Crossing-Loss Fixes (`t1-calibration-patchtst-and-loss-fixes`):**
   - `src/evaluation/asymmetric_cqr_aci.py`, `src/evaluation/oos_pipeline.py`, `scripts/run_stage1_oos_eval.py`: Enabled `rearrange_quantiles=True`, `_guard_negative_eta_left`, and `lower_cal <= upper_cal` clamping in `calibrate_panel_static_split_cqr`; hardened `_guard_negative_eta_left` when `es_raw <= 0` or `q_low_raw >= 0`; added score-scale-normalized CQR+ACI (`score_scale_mode` `"spread"` default / `"sigma"` / `"none"`, plus `"vol_scaled_cqr_aci"` in `CALIBRATION_MODES`).
   - `src/models/baselines_neural.py`: Replaced `nn.BatchNorm1d` inside `PatchTSTQR` encoder layers with `nn.LayerNorm(self.d_model)` to eliminate non-i.i.d. train/eval running-statistic drift.
   - `src/models/quantile_losses.py`: Added `scale_cross_by_delta_tau: bool = True` scaling non-crossing penalties by normalized $\Delta\tau$, paired with lowering Stage 1 default `lambda_cross` to `0.05`.

2. **Causal Asymmetric GJR-EWMA Volatility & Train-Frozen Regime Baseline (`t2-asymmetric-gjr-ewma-and-regime-data`):**
   - `src/data/selective_norm.py`: Added causal asymmetric `GJR-EWMA` volatility filter (`vol_mode="gjr_ewma"` with GJR recursion $\sigma_t^2 = (1 - \alpha - \gamma/2 - \beta)(\bar{\sigma}_i^{\text{train}})^2 + (\alpha + \gamma \mathbb{1}_{r_{t-1}<0}) r_{t-1}^2 + \beta \sigma_{t-1}^2$), strictly `Train`-only per-ticker baseline fitting (`fit_train_gjr_ewma_baselines`), mean-reverting multi-horizon cumulative variance term structure $\sigma_{i,t}^{\text{GJR, cum}}(h)$, and stationary regime vector `regime_stats` ($[\ln\sigma_{i,t}, \ln(\sigma_{i,t}/\bar{\sigma}_i^{\text{train}}), r_{i,t}/\sigma_{i,t-1}]$).
   - `src/data/panel_dataset.py`: Forwarded `gjr_baselines`, `gjr_params`, `horizon_scale` ($\sigma_{i,t}^{\text{GJR, cum}}(h)$), and `regime_stats` per sample without lookahead leakage.

3. **TimeXer Horizon Scale Head, De-Stationary Conditioning & Bounded `D1` Rollout (`t3-timexer-horizon-scale-and-destat`):**
   - `src/models/timexer_qr.py`: Added zero-initialized `HorizonScaleHead` outputting $\hat{\sigma}_{i,t,h} = \sigma_{i,t}^{\text{GJR, cum}}(h)\exp(\phi_\theta(\cdot))$ directly in `M1`/`M3`, zero-initialized `DeStationaryConditioning` (`use_destat_conditioning`) injecting learned $(\tau_{i,t}, \boldsymbol{\Delta}_{i,t})$ attention bias and global-token FiLM modulation from stationary regime stats, and bounded recursive `D1` step predictions with `rollout_step_clip = 6.0` plus residual `NaN`/`Inf` sanitization.

4. **End-to-End Wiring, Stage 1 Matrix Ablations & CLI Compatibility (`t4-wiring-configs-and-smoke-integration`):**
   - Updated `configs/data/fnspid_stage1.yaml` (`revin_vol_mode: gjr_ewma`, `fit_gjr_params: true`, `gjr_alpha: 0.05`, `gjr_gamma: 0.08`, `gjr_beta: 0.90`), `configs/train/default.yaml` (`calibration.score_scale_mode: spread`), and all 9 `configs/model/*.yaml` files (`lambda_cross: 0.05`, `scale_cross_by_delta_tau: true`, `use_horizon_scale_head: true`, `use_destat_conditioning: true`, `rollout_step_clip: 6.0`).
   - Wired `gjr_baselines`, `regime_stats`, `horizon_scale`, and `score_scale_mode` in `src/training/train.py`, plus a Python `>= 3.14` `hydra.initialize_config_dir` + `hydra.compose` CLI fallback in `if __name__ == "__main__":` (bypassing Hydra 1.3 `argparse` `LazyCompletionHelp` incompatibility on Python 3.14 while keeping `@hydra.main` unchanged on Python `< 3.14`).
   - Registered 4 Sprint 4.7 `M1` ablations in `scripts/run_stage1_matrix.py`: `timexer_m1_no_scalehead`, `timexer_m1_no_destat`, `timexer_m1_ewma20`, and `timexer_m1_unscaled_cqr`.

## Grounding
- Paper(s):
  - `[models/nonstationarity/Role_of_RevIN_Berthelier_2026.pdf | p. 4-5, 9 | Table 1, Eq. (6), App. B]` (non-i.i.d. BatchNorm drift motivating `LayerNorm` in `PatchTSTQR`, plus causal trend/scale separation)
  - `[models/nonstationarity/GAS_Norm_Urettini_2024.pdf | p. 4-5 | Eqs. (3)-(4)]` (Train-frozen score-driven variance filter and mean-reverting multi-step variance projection)
  - `[models/nonstationarity/Dish_TS_Fan_2023.pdf | p. 4 | Eqs. (5)-(6), (9)]` (dual input vs horizon scale normalization)
  - `[models/nonstationarity/NonStationary_Transformers_Liu_2022.pdf | p. 4-5 | Sec. 3.2, Eqs. (5)-(6)]` (De-stationary Attention scaling factors $\tau$ and $\boldsymbol{\Delta}$)
  - `[models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | p. 6 | Prop. 1, Eq. (6)]` (strict $e \le v < 0$ domain constraint for `L_FZ0`)
  - `[models/TSmodels/Romano_2019_CQR.pdf | p. 4-5, 18]` (scale-normalized conformity scores and split CQR interval non-inversion)

## Rejected Alternatives
- **Training `HorizonScaleHead` and `DeStationaryConditioning` with unconstrained Kaiming/Xavier output weights:** Rejected because random initial scale exponents perturb calibrated `timexer_m1` trajectories before converging; zero initialization ensures step-0 identity behavior ($\exp(0) = 1$, $\tau = 1$, $\boldsymbol{\Delta} = 0$, FiLM $\gamma=0, \beta=0$) and smooth residual refinement.
- **Unnormalized additive CQR across GJR volatility regimes:** Rejected as the sole calibration scheme because homoscedastic interval shifts under-cover crises and over-cover calm regimes; retained only as `timexer_m1_unscaled_cqr` for ablation attribution.
- **Focusing Sprint 4.7 ablations on `M3` text fusion before fixing `M1`:** Rejected because `M1` carries 100% of the unimodal numerical bottleneck against `gjr_garch_frozen`; `M3` remains verified and runnable via existing `timexer_m3` specs once `M1` is validated.

## Verification Results
- `ruff`: `uv run --with ruff ruff check` across all 19 Sprint 4.7 source, script, and test files (and `src/training/train.py`) -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports` across all 10 Sprint 4.7 source/script files -> `Success: no issues found`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `216 passed, 74 deselected in 125.69s` (plus `5 passed in 6.54s` on `tests/test_sprint47_wiring_and_capped_run_smoke.py` after the `train.py` CLI fallback edit)
- `full-pytest`: `uv run pytest -q --tb=short` -> `290 passed, 56 warnings in 126.76s`
- `capped-cli-smoke`: `uv run python -m src.training.train data=fnspid_stage1 model=timexer_qr model.mode=M1 data.fold=1 ... train.max_train_windows=64 train.epochs=1` -> `status=ok`, `nan_detected=False`, `cal_fz0=-2.6072`, `cal_fz0_clipped_rate=0.0`

## Consequences
- Stage 1 (`feat/phase2-timexer`) is ready for a gated two-step Runpod validation (`seed=42`, folds `1–3` Fast Diagnostic Gate centered on `timexer_m1`, its 4 regime/scale ablations, and fixed `timexer_c1`/`patchtst_qr`/`timexer_d1` specs vs `gjr_garch_frozen`/`gjr_garch`) before re-running the full 5-seed `Table 5.1` & `Table 5.2` matrix and advancing to Sprint 5 (`Stage 2 SOCP + LoRA`).
