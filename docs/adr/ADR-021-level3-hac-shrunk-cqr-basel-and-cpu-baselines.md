# ADR-021: Level 3 Statistical Hardening (`auto_nw94` + HLN), Panel-Shrunk `σ-CQR`, Basel III Audit, and Equal-Info CPU Baselines

- **Date:** 2026-12-15
- **Status:** Accepted
- **Sprint:** Sprint R3 (Track 1 Work Package 1B — `SPEC-LEVEL3-EVAL-CQR-AND-BASELINES.md`)

## Context
Peer review of Stage 1 (`W1.1`–`W1.6`, `W2.6`) identified six CPU-side statistical, calibration, and baseline asymmetries prior to launching Level 3 GPU ablations: (1) `lags = max(horizon - 1, 0)` set Newey–West bandwidth $L_{\mathrm{HAC}} = 0$ at $h = 1$ in `panel_diebold_mariano`, `panel_giacomini_white`, and `acerbi_szekely_z2`, while pairwise DM used only one reference model without per-fold (`2021`/`2022`/`2023`) regime breakdowns; (2) neural vs econometric models used asymmetric conformal scale normalizers, single-ticker `Val-2` buffers ($n_{\mathrm{eff}} \approx 10\text{–}25$ at $h = 10$) caused `TSLA` tail blow-ups in May 2022, and `endpoint_only` shifts pinched `0.005..0.035` left-tail quantiles and `ES`; (3) no Basel III / FRTB regulatory traffic-light audit existed; (4) `GJR-GARCH` lacked intraday Parkinson/GK & `VIX` conditioning (`GARCH-X`), rolling `GJR-GARCH` lacked fallback telemetry, and no non-linear tabular quantile baseline (`LightGBM-QR`) existed; and (5) FNSPID zero-news density $P(M_{t,k}=0)$ and `2021–2023` delisting survivorship sensitivity lacked a reproducible diagnostic CLI.

## Decision
1. **Automatic Newey–West (1994) `L_HAC`, HLN (1997) Scaling, Multi-Reference DM/GW, Per-Fold Breakdown, & Basel III Audit (`src/evaluation/econometric_tests.py`, `src/evaluation/oos_pipeline.py`, `scripts/run_stage1_oos_eval.py`):**
   - Implemented `select_newey_west_1994_lags` (`hac_mode="auto_nw94"` default: Bartlett plug-in bandwidth $1.1447 ((\hat s^{(1)}/\hat s^{(0)})^2)^{1/3} T^{1/3}$ clipped to `[max(h-1, 5), min(25, T//4)]` for $T \ge 20$, preserving `"horizon_minus_1"` strictly for regression diffing) and Harvey–Leybourne–Newbold (1997) finite-sample scaling $\sqrt{(T + 1 - 2h + h(h-1)/T)/T}$ against Student-$t_{T-1}$.
   - Added `--reference-models` (`pairwise_by_reference` / `holm_by_reference`), `compute_per_fold_oos_breakdown` (`fold_1_2021`, `fold_2_2022`, `fold_3_2023` `CAL` & `RAW` metrics + `dq_h1_pass_rate`), and `compute_basel_traffic_light_audit` (250-day rolling `1%`-VaR Green `0–4` `k=3.0`, Amber `5–9` `k=3.40..3.85`, Red `>=10` `k=4.0` zone shares, implied `k * |VaR_0.01|` capital, and `2.5%` ES).
2. **Unified Scale, Panel-Shrunk `σ-CQR`, `left_tail_smooth`, & `ACI` `γ`-Grid (`src/evaluation/asymmetric_cqr_aci.py`):**
   - Added `compute_shared_ewma_calibration_scale` (`unified_cal_scale="ewma_shared"` applying identical causal $\sqrt{h}\,\sigma_{t,k}^{\mathrm{EWMA}}$ across all model families).
   - Added causal cross-sectional panel shrinkage $\tilde\eta_{t,k,\mathrm{shrunk}}^{(h,s)} = (1 - \lambda_{\mathrm{pool}})\tilde\eta_{t,k}^{(h,s)} + \lambda_{\mathrm{pool}}\tilde\eta_{t,\mathrm{panel}}^{(h,s)}$ strictly over settled origins $\{i : i + h \le g\}$ (`lag = g - h`, zero cross-time leakage) + `non_overlapping_blocks` stride-$h$ thinning.
   - Added `tail_mode="left_tail_smooth"` tapering shifts smoothly across all $\tau_j \le \alpha/2$ (`w(\alpha/2) = 1.0`, eliminating extreme left-tail plateau pinching), 50% central IQR diagnostics, and `evaluate_aci_gamma_grid`.
3. **Equal-Information CPU Baselines & Rolling GJR Telemetry (`src/models/baselines_econometric.py`, `src/models/baselines_tabular.py`, `src/training/econometric_runner.py`):**
   - Added `GJRGARCHTelemetry` (`total_fits`, `convergence_failures`, `stationarity_clips`, `fallback_sqrt_h_rate`) and causal `GJRGARCHXSkewTBaseline` ($h_t = \omega + (\alpha + \gamma \mathbb{I}_{r_{t-1}<0})(r_{t-1}-\mu)^2 + \beta h_{t-1} + \delta_1 x_{1,t-1} + \delta_2 x_{2,t-1}$ via bounded QML on Fold Train with Train-fit AR(1) multi-step exogenous projection and Hansen Skew-$t$ innovations).
   - Added horizon-pooled `LightGBMQRBaseline` (`lgbm_qr_volmacro` and `lgbm_qr_multimodal` with Fold-Train-only centered 16D SVD text compression and `HistGradientBoostingRegressor` fallback) exporting standard `val_2`/`test` `.pt` bundles and `summary.json`.
4. **FNSPID Survivorship & Reproducibility Tables CLI (`scripts/export_dataset_stats.py`):**
   - Added streaming descriptive stats ($P(M_{t,k}=0)$ overall/per-fold, daily article quantiles, sector breakdown), Fold-1 point-in-time (`<= 2019-12-31`) vs `2021–2023` delisting survivorship sensitivity audit, and 15-combo `Stage1Forecaster` parameter/latency benchmarking.

## Grounding
- Papers:
  - `[models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | pp. 4-7, 34 | Sec. 2, Eqs. (6)-(8)]`
  - `[models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | p. 4 | Eq. (9)]`
  - `[models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5 | Sec. 3]`, `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]`
  - `[models/probabilistic_finance/Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)]`
  - `[models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | pp. 4-6 | Eqs. (2.1)-(2.2)]`, `[data/fnspid.pdf | pp. 3-5 | Sec. 3]`

## Rejected Alternatives
- **Per-Horizon-Quantile `10 × 15 = 150` Separate GBDTs:** Rejected in favor of horizon-conditioned `Q = 15` pooled quantile boosters (`h/H`, $\sqrt{h}$ features) over standardized targets $y_{t+h}/(\sqrt{h}\sigma_{t,\mathrm{EWMA}})$, cutting CPU fit latency by ~10x (`< 3s` on synthetic panels) while sharing monotone cross-horizon structure.
- **Cross-Sectional Panel CQR Without Causal Lag Cutoff:** Rejected; pooling conformal scores without enforcing `lag = g - h` would leak overlapping $h$-day future returns across tickers.

## Verification Results
- `LOC`: `src/ = 10,238` (`<= 10,500`), `configs/ = 340` (`<= 450`), `tests/ = 2,399` (`<= 3,800`), `scripts/ = 4,348` tracked (`4,787` incl. untracked local scripts), **total = `17,325` tracked / `17,764` on-disk (`<= 18,000`)**.
- `ruff`: `0` errors across all `src/`, `tests/`, `configs/`, and non-pod `scripts/`.
- `mypy`: `uv run mypy src/ tests/` — `0` errors across all 66 source files.
- `pytest`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -q --tb=short` — **`81 passed` (`100%` pass, `0` failures, `0` warnings)**, including 35-combo `< 1e-6` golden parity and `tests/test_15_level3_eval_and_baselines.py`.

## Consequences
- All Track 1 engineering work packages (`1A` + `1B`) are complete on `refactor/stage1-framework` and ready for independent `/audit-state` **`GATE-1`** verification before merging `refactor/stage1-framework` into `main` (`v1.1-stage1-framework`) and starting Track 2 (`Level 3 Scientific Validation`).
