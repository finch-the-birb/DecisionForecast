# Project State — DecisionForecast

**Updated:** 2026-12-01  
**Scope:** Multimodal distributional financial forecasting (Stage 1: `L=96`, `P=16`, `S=8`, `H=10`, `Q=15`, `N=61` NYSE tickers; Stage 2: conformal portfolio SOCP, Sprint 3+) on FNSPID (`uv`, Python >= 3.11, PyTorch, Hydra, MLflow).  
**Active ADRs:** `docs/adr/ADR-000-pipeline-setup.md`, `docs/adr/ADR-002-stage1-core-and-legacy-cleanup.md`, `docs/adr/ADR-003-stage1-calibration-scoring-baselines-wiring.md`

## 1. Infrastructure & Tooling Status
- **Agentic Pipeline:** Active (`.agentignore`, `.agents/skills/{sprint-orchestrator,worker-task}`, `.agent/skills/{00..04}`, `docs/sprint-plan.json`).
- **Literature Grounding MCP:** `scripts/pdf_rag_mcp.py` active and connected (`104` indexed PDFs in `Articles/`).
- **Static Checks & Tests:** `pytest` in `.venv` (`136 passed`, including `62` `@pytest.mark.smoke` tests after Sprint 2); `ruff` and `mypy` invoked via `uv run --with ruff` / `uv run --with mypy --ignore-missing-imports`.

## 2. Module Inventory (`src/` & `configs/`)
- **`configs/`:** `config.yaml` (defaults: `fnspid_stage1`, `timexer_qr`, `default`), `train/default.yaml` (`val_metric: wql`, `calibration: {alpha: 0.10, gamma: 0.005, window_size: 250}`), `data/{fnspid_stage1,fnspid_dual_ts}.yaml`, `model/{timexer_qr,timexer_late,dlinear_qr,patchtst_qr,itransformer_qr,dlinear_qr_timemmd,patchtst_qr_timemmd}.yaml`.
- **`src/features/`:** `orthogonal_basis.py` (`compute_orthogonal_basis` -> `endo [T, 3]`, `exo_tech [T, 12]`; `compute_macro_exogenous` -> `exo_macro [T, 7]` for `SPY`/`VIX`; zero `TreeSHAP`/`rFFT`), `technical.py`.
- **`src/data/`:** `panel_dataset.py` (`SynchronizedPanelDataset`), `selective_norm.py` (`RobustExoScaler`, `selective_revin_stage1`), `walk_forward.py` (`stage1_walk_forward_splits` 4-stage `purge=9, embargo=14`), `news_binding.py` & `text_series.py` (`16:00 America/New_York` Next-Session Binding, `_fold{f}` cache isolation), `dataset.py`, `collate.py`, `embeddings.py`, `text_compact.py`, `paths.py`.
- **`src/models/`:**
  - `timexer_qr.py` (`TimeXerQR` `M0`/`M1`/`M3`, `forward_panel`, diffusion denormalization, eval-only Chernozhukov sort).
  - `text_mil.py` (`FinBERTLayerMixer`, `GatedAttentionMILTextEncoder` -> `[B, L, 17]`, `s_empty = 0`).
  - `quantile_losses.py` (`STAGE1_QUANTILES` `Q=15`, `quantile_huber_loss` `delta=1e-3`, `non_crossing_penalty_general`, `Stage1QuantileHuberLoss`).
  - `baselines_econometric.py` (`QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, `CAViaRASBaseline`).
  - `baselines_neural.py` (`DLinearQR`, `PatchTSTQR`, `iTransformerQR`, `TimeMMDLateFusionWrapper`).
  - `heads.py`, `outputs.py`, `fusion.py`, `ablate.py`.
- **`src/evaluation/`:**
  - `asymmetric_cqr_aci.py` (per-ticker, fold-isolated, $h$-lagged asymmetric `CQR + ACI`, $M=250$, `es_cal = es_raw + eta_left`, zero `norm.ppf`).
  - `stage1_scoring.py` (`trapezoidal_es`, `trapezoidal_crps`, `weighted_quantile_loss`, `winkler_interval_score`, `patton_fz0_loss`, `evaluate_stage1_scores`).
  - `econometric_tests.py` (`kupiec_lr_uc`, `christoffersen_lr_cc`, `dynamic_quantile_oos_test`, `wilson_hmp`, `non_overlapping_hmp_test`, `acerbi_szekely_z2`, `newey_west_hac_var`, `panel_diebold_mariano`, `panel_giacomini_white`, `holm_bonferroni`, `model_confidence_set`).
  - `metrics.py`, `conformal.py`, `garch_baseline.py`, `plot_inference.py`.
- **`src/training/`:** `train.py` (`build_model`, `build_text_encoder`, `build_stage1_loss`, `train_stage1_epoch`, `evaluate_stage1_panel`, `run_stage1_training`).
- **`archive/`:** `legacy_candidates_2026-11-21/` (109 Group A items) and `legacy_sprint1/` (35 Group B & coupled legacy items).
- **`tests/`:** `136` tests total (`62` `@pytest.mark.smoke` tests across 8 Stage 1 smoke suites).

## 3. Verified Invariants (Sprint 1 + Sprint 2)
- Zero `TreeSHAP` and zero `rFFT`; `SPY`/`VIX` excluded from per-window `Selective RevIN`.
- Strict causality: future perturbations do not alter features, `Selective RevIN`, news bags (`16:00 ET`), or $h$-lagged `CQR + ACI` calibration; strict ticker isolation in `CQR + ACI` (zero cross-ticker pooling, zero `norm.ppf`).
- Eval-only Chernozhukov sorting across `TimeXerQR` and all neural baselines (`lambda_cross` keeps gradients in `train()`).
- Patton $\mathcal{L}_{\text{FZ0}}$ loss differences verified zero-degree homogeneous; $Z_2$ strictly one-sided on left tail; `train.py` P0 bugs eliminated.
- No full training locally; all verification runs on synthetic 1-batch inputs via `uv run`.

## 4. Backlog (Sprint 3+)
- [ ] **Sprint 3 — Data Cache Preparation & Remote Runner Handoff:** Panel cache builder / CLI for FNSPID OHLCV + `SPY`/`VIX` + fold-isolated FinBERT hidden-state caches (`_fold{f}`) + Stage 1 experiment matrix scripts for Runner.
- [ ] **Sprint 3/4 — Stage 2 Conformal Portfolio SOCP & LoRA:** Differentiable `SOCP` portfolio layer, Trajectory Funnel, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$) on `Val-2`, Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtest.
