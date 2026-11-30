# Next Step — Sprint 2 Handoff

**Updated:** 2026-12-01  
**Completed Sprint:** Sprint 1 (Stage 1 Core & Group B Legacy Cleanup)  
**Related ADR:** `docs/adr/ADR-002-stage1-core-and-legacy-cleanup.md`

## 1. Completed in Sprint 1
- `t1-legacy-cleanup-and-configs`: Archived 35 Group B / coupled legacy files to `archive/legacy_sprint1/`, decoupled `__init__.py`/`outputs.py`/`train.py`, fixed `configs/data/fnspid_dual_ts.yaml` P0 stub, and created Stage 1 configs (`configs/data/fnspid_stage1.yaml`, `configs/model/timexer_qr.yaml`, `configs/config.yaml`, `tests/test_stage1_configs_smoke.py`).
- `t2-panel-data-basis-revin`: Implemented `src/features/orthogonal_basis.py` (`compute_orthogonal_basis`, `compute_macro_exogenous`), `RobustExoScaler` & `selective_revin_stage1` in `src/data/selective_norm.py`, 4-stage `stage1_walk_forward_splits` (`purge=9, embargo=14`) in `src/data/walk_forward.py`, and `SynchronizedPanelDataset` (`[B_dates, N, L, C]`, `is_tradable`) in `src/data/panel_dataset.py`.
- `t3-text-branch-gated-mil`: Implemented DST-aware `16:00 America/New_York` Next-Session Binding and `_fold{f}` cache isolation (`src/data/news_binding.py`, `src/data/text_series.py`), plus `FinBERTLayerMixer` (`layer11`/`scalar_mix`) and `GatedAttentionMILTextEncoder` (`src/models/text_mil.py`, `16D + ln(1 + MsgVol)` with exact `s_empty = 0`).
- `t4-timexer-qr-and-quantile-loss`: Implemented `STAGE1_QUANTILES` (`Q=15`), `quantile_huber_loss` (`delta=1e-3`), `non_crossing_penalty_general`, `Stage1QuantileHuberLoss` (`src/models/quantile_losses.py`), and `TimeXerQR` (`M0`/`M1`/`M3`, diffusion denormalization, eval-only Chernozhukov sorting) (`src/models/timexer_qr.py`).
- **Verification:** `ruff: pass | mypy: pass (11 files) | smoke-test: 22 passed | full pytest: 96 passed | e2e 1-batch M3 integration: pass (non-zero finite grads across TimeXerQR & GatedAttentionMILTextEncoder)`

## 2. Remaining Backlog (Delta for Sprint 2)
- [ ] **Asymmetric Conformal Calibration (`CQR + ACI`):** Implement $h$-lagged per-ticker asymmetric `CQR + ACI` ($M=250$ fold-isolated warmup on `Val-2`, no `norm.ppf`, no cross-ticker pooling) and $\hat{\eta}^{\text{left}}$ translation to $\widehat{\text{ES}}_{\alpha/2}^{\text{cal}}$ per `Articles/text/Драфт_отчета_v6.md` §4.1.
- [ ] **Stage 1 Scoring & Econometric Backtesting:** Implement trapezoidal `CRPS`/`ES`, `WQL`, `Winkler`, $\mathcal{L}_{\text{FZ0}}$, `LR_uc`, `LR_cc`, `DQ_OOS`, `Acerbi-Székely Z_2`, `DM`/`Giacomini-White` (`Newey-West HAC`), `Wilson HMP`, `Holm-Bonferroni`, and `MCS` per §4.3–4.4.
- [ ] **Stage 1 Baselines & Training Pipeline Wiring:** Implement `QR-Ridge`, `GJR-GARCH(1,1) Skew-t`, `CAViaR-AS`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `Time-MMD` Late Fusion wrapper, `TimeXer-Late`, and wire `SynchronizedPanelDataset` + `GatedAttentionMILTextEncoder` + `TimeXerQR` + `Stage1QuantileHuberLoss` cleanly in `src/training/train.py`.

## 3. Ready-to-Use Prompt for Next Iteration

> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 2**.
> 1. Read `docs/STATE.md`, `docs/NEXT_STEP.md`, and `docs/adr/ADR-002-stage1-core-and-legacy-cleanup.md`.
> 2. Run the baseline audit (`uv run --with ruff ruff check src/ tests/ | head -n 60`, `uv run --with mypy mypy --ignore-missing-imports src/ | head -n 60`, `uv run pytest -o "markers=smoke" -m smoke -q --tb=short`, and `uv run pytest -q --tb=short`).
> 3. Ground Stage 1 calibration (`CQR + ACI`), scoring rules (`CRPS`, `ES`, `WQL`, `Winkler`, `L_FZ0`), econometric backtesting (`LR_uc`, `LR_cc`, `DQ_OOS`, `Z_2`, `DM/GW HAC`, `HMP`, `Holm`, `MCS`), and Stage 1 baselines (`QR-Ridge`, `GJR-GARCH Skew-t`, `CAViaR-AS`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `Time-MMD` Late Fusion, `TimeXer-Late`) in `Articles/text/Драфт_отчета_v6.md` (§4–5) and `pdf-rag` MCP (`Romano_2019_CQR.pdf`, `Gibbs_Candes_2021_ACI.pdf`, `Fissler_Ziegel_2016_Elicitability.pdf`, `Patton_Ziegel_Chen_2019_FZ0_ES.pdf`, `Engle_Manganelli_2004_CAViaR_correct.pdf`, `PatchTST.pdf`, `iTransformer.pdf`, `Time-MMD.pdf`).
> 4. Slice the work into 3–4 disjoint tasks in `docs/sprint-plan.json` (excluding Stage 2 SOCP/backtesting) with strict `allowed_paths`, `forbidden_paths`, and exact `interface_contract`s, then execute or output Neon worker launch prompts.
