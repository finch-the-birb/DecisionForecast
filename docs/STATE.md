# Project State — DecisionForecast

**Updated:** 2026-12-01  
**Scope:** Multimodal distributional financial forecasting (Stage 1: `L=96`, `P=16`, `S=8`, `H=10`, `Q=15`, `N=61` NYSE tickers; Stage 2: conformal portfolio SOCP, out of Sprint 1 scope) on FNSPID (`uv`, Python >= 3.11, PyTorch, Hydra, MLflow).  
**Active ADRs:** `docs/adr/ADR-000-pipeline-setup.md`, `docs/adr/ADR-002-stage1-core-and-legacy-cleanup.md`

## 1. Infrastructure & Tooling Status
- **Agentic Pipeline:** Active (`.agentignore`, `.agents/skills/{sprint-orchestrator,worker-task}`, `.agent/skills/{00..04}`, `docs/sprint-plan.json`).
- **Literature Grounding MCP:** `scripts/pdf_rag_mcp.py` active and connected (`104` indexed PDFs in `Articles/`).
- **Static Checks & Tests:** `pytest` in `.venv` (`96 passed` after Sprint 1); `ruff` and `mypy` invoked via `uv run --with ruff` / `uv run --with mypy --ignore-missing-imports`.

## 2. Module Inventory (`src/` & `configs/`)
- **`configs/`:** `config.yaml` (defaults: `fnspid_stage1`, `timexer_qr`, `default`), `data/fnspid_stage1.yaml`, `data/fnspid_dual_ts.yaml` (P0 stub fixed), `model/timexer_qr.yaml`.
- **`src/features/`:** `orthogonal_basis.py` (`compute_orthogonal_basis` -> `endo [T, 3]`, `exo_tech [T, 12]` with `downside_semivar_20d` & `neg_ret_ewma_vol`; `compute_macro_exogenous` -> `exo_macro [T, 7]` for `SPY`/`VIX`; zero `TreeSHAP`/`rFFT`), `technical.py`.
- **`src/data/`:**
  - `panel_dataset.py` (`SynchronizedPanelDataset` -> `[B_dates, N, L, 3]`, `[B_dates, N, L, 19]`, `y [B_dates, N, H]`, `is_tradable [B_dates, N]`, `revin_mu/sigma`).
  - `selective_norm.py` (`RobustExoScaler`, `selective_revin_stage1` keeping `SPY`/`VIX`/oscillators outside per-window RevIN).
  - `walk_forward.py` (`stage1_walk_forward_splits` -> 4-stage `Train / Val-1 / Val-2 / Test`, `purge=9`, `embargo=14`).
  - `news_binding.py` & `text_series.py` (DST-aware `16:00 America/New_York` Next-Session Binding `(Close(t-1), Close(t)]`, `_fold{f}` cache isolation, `pack_daily_news_bags`).
  - `dataset.py`, `collate.py`, `embeddings.py`, `text_compact.py`, `paths.py`.
- **`src/models/`:**
  - `text_mil.py` (`FinBERTLayerMixer`, `GatedAttentionMILTextEncoder` -> `[B, L, 17]` with exact `s_empty = 0`).
  - `timexer_qr.py` (`TimeXerQR` supporting `M0`/`M1`/`M3`, `forward_panel`, diffusion denormalization `h*mu + sqrt(h)*sigma*q_tilde`, Chernozhukov `torch.sort` strictly under `if not self.training:`).
  - `quantile_losses.py` (`STAGE1_QUANTILES` `Q=15`, `quantile_huber_loss` `delta=1e-3`, `non_crossing_penalty_general`, `Stage1QuantileHuberLoss`).
  - `heads.py`, `outputs.py`, `fusion.py`, `ablate.py`.
- **`src/evaluation/`:** `metrics.py`, `conformal.py`, `garch_baseline.py`, `plot_inference.py` *(pending Sprint 2 Stage 1 upgrade)*.
- **`src/training/`:** `train.py` *(decoupled from `src.explain` & legacy models; pending Sprint 2 full Stage 1 panel wiring)*.
- **`archive/`:** `legacy_candidates_2026-11-21/` (109 Group A items) and `legacy_sprint1/` (35 Group B & tightly coupled legacy items).
- **`tests/`:** `96` tests total (`22` `@pytest.mark.smoke` tests across `test_stage1_configs_smoke.py`, `test_panel_basis_revin_smoke.py`, `test_text_mil_smoke.py`, `test_timexer_qr_smoke.py`).

## 3. Verified Invariants (Sprint 1)
- Zero `TreeSHAP` and zero `rFFT` in Stage 1 feature pipeline; `SPY`/`VIX` excluded from per-window `Selective RevIN`.
- Strict causality: future perturbations (`t' > t`) do not alter features, scalers, or news bags at `<= t`; `purge=9, embargo=14` across all 4-stage boundaries.
- Empty news days yield exact zero `s_empty = 0 in R^16` and `log1p(0) = 0` with zero `NaN` in forward/backward.
- Chernozhukov sorting runs strictly in `eval()` (`if not self.training:`), keeping `lambda_cross` gradients active in `train()`.
- No full training locally; all checks run via `uv run` on synthetic 1-batch inputs (`batch_size=2`, `num_workers=0`).

## 4. Backlog (Sprint 2+)
- [ ] **Sprint 2 — Asymmetric Conformal Calibration:** $h$-lagged asymmetric `CQR + ACI` ($M=250$, fold-isolated `Val-2` warmup, per-ticker state, no `norm.ppf`) + $\hat{\eta}^{\text{left}}$ translation to `ES`.
- [ ] **Sprint 2 — Stage 1 Scoring & Econometric Tests:** Trapezoidal `CRPS`/`ES`, `WQL`, `Winkler`, $\mathcal{L}_{\text{FZ0}}$, `LR_uc`, `LR_cc`, `DQ_OOS`, `Z2`, `DM`/`GW HAC`, `Wilson HMP`, `Holm-Bonferroni`, `MCS`.
- [ ] **Sprint 2 — Stage 1 Baselines & Training Wiring:** `QR-Ridge`, `GJR-GARCH(1,1) Skew-t`, `CAViaR-AS`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `Time-MMD` Late Fusion, `TimeXer-Late`, and full `src/training/train.py` Stage 1 panel wiring.
- [ ] **Sprint 3 — Stage 2 Portfolio SOCP & LoRA:** Differentiable SOCP layer, Trajectory Funnel, `LoRA` adapters on `Val-2`, and economic backtesting.
