# ADR-003: Stage 1 Asymmetric Calibration, Scoring, Econometric Tests, Baselines, and Training Wiring

- **Date:** 2026-12-01
- **Status:** Accepted
- **Sprint:** Sprint 2

## Context
Sprint 1 delivered the Stage 1 core (`SynchronizedPanelDataset`, 4-group orthogonal basis + `SPY`/`VIX` outside `Selective RevIN`, `16:00 America/New_York` Next-Session Binding + `GatedAttentionMILTextEncoder`, `TimeXerQR`, and `Stage1QuantileHuberLoss`). However, Stage 1 remained uncalibrated (`src/evaluation/conformal.py` used symmetric `norm.ppf` scaling, lag-1 updates, and cross-ticker pooling), lacked proper distributional/tail scoring (`CRPS`, `ES`, `WQL`, `L_FZ0`) and econometric backtests, lacked the Stage 1 model pool (`QR-Ridge`, `GJR-GARCH Skew-t`, `CAViaR-AS`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `Time-MMD` Late Fusion, `TimeXer-Late`), and had `src/training/train.py` un-wired with legacy P0 bugs.

## Decision
Implemented and integrated the complete Stage 1 calibration, evaluation, baseline, and training pipeline across two DAG waves:
1. **Per-Ticker $h$-Lagged Asymmetric CQR + Online ACI (`t1-asymmetric-cqr-aci`, `src/evaluation/asymmetric_cqr_aci.py`):**
   - Replaced Gaussian `norm.ppf` scaling with non-parametric finite-sample empirical quantiles `finite_sample_conformal_quantile` at level $\min(1, \lceil (1 - \alpha_{\text{tail}})(M + 1) \rceil / M)$ ($M = 250$ on fold-isolated `Val-2`).
   - Enforced strict $h$-lagged calibration windows $\mathcal{I}_{\text{cal}}^{(t,h)} = \{t - h - M + 1, \dots, t - h\}$ and $h$-lagged $\text{err}_{t|t-h}^{(h,s)}$ separately per tail ($E^{\text{left}}, E^{\text{right}}$) and independently per ticker $k$ and horizon $h$ (`calibrate_panel_asymmetric_cqr_aci`), with $\widehat{\text{ES}}_{\alpha/2}^{\text{cal}} = \widehat{\text{ES}}_{\alpha/2}^{\text{raw}} + \hat{\eta}^{\text{left}}$.
2. **Stage 1 Scoring & Econometric Backtests (`t2-stage1-scoring-and-backtesting`, `src/evaluation/stage1_scoring.py`, `src/evaluation/econometric_tests.py`):**
   - `stage1_scoring.py`: `trapezoidal_es`, `trapezoidal_crps`, `weighted_quantile_loss`, `winkler_interval_score`, `patton_fz0_loss` (Eq. (6) zero-degree homogeneous loss), and `evaluate_stage1_scores` across anchor horizons $h \in \{1, 5, 10\}$.
   - `econometric_tests.py`: `kupiec_lr_uc`, `christoffersen_lr_cc`, `dynamic_quantile_oos_test`, `non_overlapping_hmp_test` (exact/Monte-Carlo Bernoulli null p-values on stride-$h$ subsamples aggregated via `wilson_hmp`), one-sided left-tail `acerbi_szekely_z2`, cross-sectional panel `panel_diebold_mariano` & `panel_giacomini_white` with `newey_west_hac_var` ($L_{\text{HAC}} = h - 1$), `holm_bonferroni`, and `model_confidence_set` (circular block bootstrap $b = \max(h, 10)$).
3. **Stage 1 Econometric & Neural Baselines (`t3-stage1-baselines`, `src/models/baselines_econometric.py`, `src/models/baselines_neural.py`):**
   - Econometric (`H=10, Q=15`): `QRRidgeBaseline`, `GJRGARCHSkewTBaseline` (`skewt` + fallback), `CAViaRASBaseline` (Asymmetric Slope).
   - Neural (`TimeXerQR`-compatible `forward` / `forward_panel`, diffusion denormalization, eval-only Chernozhukov `torch.sort`): `DLinearQR`, `PatchTSTQR`, `iTransformerQR`, and `TimeMMDLateFusionWrapper` (supporting `DLinear-QR + Time-MMD`, `PatchTST-QR + Time-MMD`, and `TimeXer-Late`).
4. **Stage 1 Training & Hydra Wiring (`t4-stage1-training-wiring`, `src/training/train.py`, `configs/model/*.yaml`, `configs/train/default.yaml`):**
   - Fixed P0 bugs (`model_variant` `NameError` and missing `quantiles` passthrough), wired `build_model`, `build_text_encoder`, `build_stage1_loss`, `train_stage1_epoch`, `evaluate_stage1_panel`, and `run_stage1_training` (`Val-1` selection + `Val-2 -> Test` asymmetric `CQR + ACI`), and added Hydra configs for all 6 baseline variants.

## Grounding
- Spec: `Articles/text/Драфт_отчета_v6.md` (§2, §3.1–3.3, §4.1–4.4, §5.1); `Articles/text/Диплом_v2.md` (§5.1.1–5.1.3); `AUDIT_REPORT_2026-11-21.md` (§R2.4).
- Papers (`pdf-rag`): `[models/TSmodels/Romano_2019_CQR.pdf | p. 4–5 | Eq. (9)–(11)]`, `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | p. 3 | Eq. (2)]`, `[models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | p. 5–6 | Eq. (4)–(6)]`, `[models/TSmodels/Fissler_Ziegel_2016_Elicitability.pdf | p. 2, 30 | Cor. 5.5]`, `[models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf | p. 9, 11, 25–26 | Eq. 5, (7)–(9)]`, `[models/TSmodels/Linear.pdf | p. 3–4 | §3]`, `[models/TSmodels/PatchTST.pdf | p. 4 | Fig. 1]`, `[models/TSmodels/iTransformer.pdf | p. 4 | Eq. (1)]`, `[models/multimodal/Time-MMD.pdf | p. 6–7 | §3.1–3.2, Fig. 5]`.

## Rejected Alternatives
- **Symmetric CQR / Gaussian `norm.ppf` scaling (`src/evaluation/conformal.py`):** Rejected because symmetric residuals mask left-vs-right tail skewness (`8%` vs `2%`) and Gaussian scaling violates distribution-free finite-sample coverage.
- **Chi-square asymptotic p-values on overlapping or short `h=10` subsamples:** Rejected because stride-10 annual splits have ~25 observations (~1.25 expected hits), breaking $\chi^2$ asymptotics; replaced by exact/MC Bernoulli null p-values aggregated via Wilson HMP.
- **Double-sorting inside `TimeMMDLateFusionWrapper`:** Rejected so raw standardized predictions fuse linearly before a single inference-only Chernozhukov `torch.sort`.

## Verification Results
- `ruff`: `uv run --with ruff ruff check ...` across all Sprint 2 modules, `__init__.py`, and smoke tests -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports ...` across 8 Sprint 2 source/init files -> `Success: no issues found in 8 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `62 passed, 74 deselected in 7.61s`
- `full-pytest`: `uv run pytest -q --tb=short` -> `136 passed, 34 warnings in 10.95s`

## Consequences
- The entire Stage 1 research matrix (`QR-Ridge`, `GJR-GARCH Skew-t`, `CAViaR-AS`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `TimeXer-QR M0/M1/M3`, `TimeXer-Late`, `Time-MMD` Late Fusion), asymmetric `CQR + ACI`, and econometric backtesting suite are ready for remote GPU execution and Stage 2 (`SOCP` + `LoRA`) integration in Sprint 3.
