# Handoff Report — Explorer 1 (Survey: Repo Structure, Git History, Rules, Configs, Features & Legacy Classification)

**Handoff Type:** Hard  
**Author:** Explorer 1 (`teamwork_explorer_survey_1`)  
**Target Parent:** `b5dd7985-b580-4a49-b905-fa365eaa146a`  
**Date:** 2026-11-21T18:05:00Z  
**Full Report:** `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_1\analysis.md`

---

## 1. Observation

1. **Git State & History (`git status`, `git branch -a`, `git log -n 40 --stat --date=iso`):**
   - Branch `* feat/phase2-timexer` at `3a78ead710eeac0f315898d77c91e52138ff613b` (`2026-10-13 23:09:30 +0000`, `docs(handoff): add walk-forward, GARCH baseline, ACI, and economic evaluation reports`). Other branches: `main` (`6fd16de`) and `feat/phase1-data` (`32d9ef4`). Only `.agents/` is untracked; no repo files modified.
   - Commit timeline separates into: Phase 1–3 (`2026-09-01`–`2026-09-12`: `A/B/C0/C1`, `FinLang` 768D, MSE/MAE); Phase 4 (`2026-10-05`–`2026-10-10`: `text_compact.py`, `technical.py`, `selection.py`, `walk_forward.py`, `c1_dual`, `c1_hierarchical`, Becker features, `delta` target); Distributional Quantile Phase (`2026-10-11`: `3ca9d86`, `296b093`, `1ccdebf` adding `QuantileHead`, `pinball_loss`, `non_crossing_penalty`, `c1_hierarchical_mlp_quantile.yaml`); Walk-Forward + GARCH + ACI + Economic Eval (`2026-10-13`–`2026-10-14`: `16b121b`, `872868a`, `19d853e`, `2cf2999`, `3a78ead`).
   - `Articles/` files were updated later (`2026-11-07`–`2026-11-13`), led by `Articles/text/Драфт_отчета_v5.md` (`2026-11-13 23:28`).

2. **Configs & Entrypoints (`configs/`, `src/training/train.py`, `scripts/`):**
   - Only one model config activates quantile forecasting: `configs/model/c1_hierarchical_mlp_quantile.yaml:3-46` (`variant: timexer_hierarchical_mlp`, `target_mode: delta`, `train.val_metric: pinball`, `train.patience: 7`, `n_ts_features: 30`, `text_dim: 15`, `fft_mode: bridge`, `head.type: quantile`, `head.quantiles: [0.1, 0.5, 0.9]`, `loss.kind: pinball`, `lambda_cross: 1.0`).
   - `configs/data/fnspid.yaml:8-28` sets `lookback_T: 60`, `patch_len: 12`, `horizon: 7`, `fold: 3`, `split: 2015-01-01..2021-12-31 / 2022 / 2023`, `tickers.paper` (61 tickers). `configs/data/fnspid_selective.yaml:9-10` sets `normalize: selective`, `patch_stride: 6`. `configs/data/fnspid_dual_ts.yaml:11` sets `signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}`.
   - Local inspection of `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json` (1,105 bytes, `2026-10-10`) shows a stub of `close` + `log_ret_k1..k20` lags/deltas, whereas `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json` (37.7–38.6 KB, `2026-10-11`–`10-13`) contain real 31-column (`close` + 30 Top-K) TreeSHAP `volatility` signatures (`label_date_max` = `2019-12-10`, `2020-12-10`, `2021-12-10`).
   - `configs/train/default.yaml:1-12` sets `seed: 42`, `batch_size: 32`, `epochs: 20`, `lr: 0.001`, `weight_decay: 0.0001`, `patience: 5`, `grad_clip: 1.0`.
   - CLI entrypoints verified: `src/training/train.py` (`src/train.py`), `scripts/prepare_selected_data.py`, `scripts/eval_saved_predictions.py`, `scripts/paper_economic_eval.py`, `src/evaluation/garch_baseline.py`, `src/evaluation/plot_inference.py`, `src/evaluation/ablation_table.py`, `src/explain/run.py`.

3. **Features, Selection, Normalization, Exogenous Indices & Alignment (`src/features/`, `src/data/`):**
   - `src/features/technical.py:107-493` generates 7 feature blocks (`_block_returns`, `_block_volatility`, `_block_momentum`, `_block_volume`, `_block_becker`, `_block_fft`, `_block_calendar`) = 106 base series × 5 (base + `lag1..3` + `delta`) = 530 columns (outdated docstring at line 17 still says 68 × 5 = 340).
   - `src/features/selection.py:57-208` fits LightGBM (`huber` / `volatility` / `quantile`) + `pred_contrib=True` (TreeSHAP) + greedy Spearman filter (`CORR_THRESHOLD = 0.85`, `TOP_K = 30`).
   - `src/data/selective_norm.py:66-132` + `src/data/dataset.py:171-182, 356-363, 405-410, 795-803` implement `selective` normalization: per-window RevIN for `LEVEL_COLUMNS` (`close, open, high, low, vwap`), static bounds for `rsi`/`bb_pctb`/`mrd`/`cgo`/`cfi`/`calendar`, and train-only (`dates <= train_end`) median/IQR for `stationary`. `revin_window` / `revin_causal_rows` in `technical.py:148-205` are unused in training.
   - Workspace search across `src/`, `configs/`, `scripts/`, `data/` found **0 occurrences** of `SPY`, `^GSPC`, `VIX`, `New_York`, `16:00`, `market_close`, `after_hour`.
   - `src/data/text_series.py:50, 62-74` and `src/data/selected_pipeline.py:72-100, 378-386` normalize article timestamps via `.tz_convert(None).normalize()` (UTC midnight truncation) and assign `[day[i-1], day[i])` -> `day[i]`.
   - `scripts/prepare_selected_data.py:214-225` and `src/data/selected_pipeline.py:39` write `cache/text_compact/{ticker}.parquet` without a `fold_id` suffix.

4. **Outdated Guardrail (`C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:1-16`):**
   - Lines 3–5 verbatim:
     `1. **Strict Separation of Concerns:**`
     `   - Scope is LTSF regression (MSE/MAE on horizon H=7) on the FNSPID dataset.`
     `   - Do NOT implement downstream trading execution, order backtesting, or Strategic agent logic in src/.`
   - Also `agents/SYSTEM.md:45` and `agents/REPO_MAP.md:16` state MSE/MAE-only scope.

---

## 2. Logic Chain

1. From git history and `src/models/__init__.py` / `src/training/train.py:44-352`, only `TimeXerHierarchicalMLP` (`configs/model/c1_hierarchical_mlp_quantile.yaml`) routes through `heads.build_head(..., head_type="quantile")` and `pinball_loss`. All other 12 models (`DLinear`, `TimeXerPlain`, `TimeXLModelA`, `TimeXerB`, `TimeXerC0`, `TimeXerC1`, `TimeXerC1Compact`, `TimeXerSelected`, `TimeXerDual`, `TimeXerHierarchical`, `TimeXerFactored`, `TimeXerInverted`, `TimeXerLateFusion`) and 31 model YAMLs are **Legacy point-forecast artifacts**, leaving `Драфт_отчета_v5.md` §5.1 quantile baselines (`DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `QR-Ridge`) unimplemented.
2. From `Articles/notes/03_experiments_and_audit/Сводная_таблица_экспериментов.md`, sections `1` (`B1..P11.1`), `1.3`, and `3` report MSE/MAE/Huber point-forecast runs (Sept–Oct 10), whereas only `P12.1–P13.1`, Section `1.1` (Walk-Forward GARCH vs TimeXer Raw vs ACI), and Section `1.2` (`paper_economic_eval.py`) correspond to the actual quantile/conformal/economic pipeline.
3. From `src/features/technical.py`, `src/features/selection.py`, and the zero-hit search for `SPY`/`^GSPC`/`VIX`, feature engineering still follows the TreeSHAP-from-530-pool paradigm rather than the theoretical 4-group orthogonal basis + `SPY`/`VIX` covariates (`Диплом.md:407,445,835`, `Tasks.md:20`), and running `data=fnspid_dual_ts` without explicitly overriding `data.signature_path` risks silently loading the 1,105-byte `paper_fold1_signature_30ts.json` stub.
4. From `src/data/selective_norm.py` and `src/data/selected_pipeline.py`, per-window RevIN, train-only IQR/median, and TreeSHAP purge+embargo (`H-1 + 14` bars) prevent temporal label leakage within a fold, **but** (a) `cache/text_compact/{ticker}.parquet` is not fold-scoped (`selected_pipeline.py:39`), creating a cross-fold leakage risk if `prepare_selected_data.py` is run for fold 2/3 without `--only-signature`, and (b) news alignment (`text_series.py:50`) strips UTC time-of-day via `.normalize()` without explicit `16:00 America/New_York` close-time handling.
5. Comparing `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5` against `c1_hierarchical_mlp_quantile.yaml`, `conformal.py`, and `scripts/paper_economic_eval.py` confirms the global plugin guardrail is an obsolete Phase 1–3 rule.

---

## 3. Caveats

- **Static audit only:** No training, data pipeline execution, or `pytest` runs were executed (all claims verified by reading source files, YAML/JSON configs, git history, and file metadata).
- **Large binary caches inside `data/FNSPID/cache/{technical,text_compact,text_series,embeddings}`** were not opened as DataFrames; only JSON signature metadata (`data/signatures/*.json`, `data/FNSPID/cache/selected_signatures/paper_fold1_signature.json`) and directory timestamps were inspected.
- **Downstream R2 Nodes 3–5 & R3 Theory Deep-Dive** (FinBERT/MIL vs `text_compact`, `QuantileHead`/Patton/WQL, CQR/ACI/Kupiec/Christoffersen/DM/MCS, ETO→LoRA readiness) are delegated to peer Explorers, though initial sightings (e.g., `TimeXerHierarchicalMLP.compute_loss` inheriting `TimeXerHierarchical.compute_loss` without passing `quantiles=self.quantiles`, symmetric ACI in `conformal.py`, absence of `Kupiec`/`Christoffersen`/`Diebold`/`MCS`/`Patton`/`WQL` in `src/`) are documented in `analysis.md` for synthesis.

---

## 4. Conclusion

- **Actual core pipeline:** `configs/data/fnspid_dual_ts.yaml` (with explicit `data.signature_path=data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json`) + `configs/model/c1_hierarchical_mlp_quantile.yaml` + `src/training/train.py` + `src/models/{timexer_hierarchical_mlp,timexer_hierarchical,timexer_dual,heads,losses,outputs}.py` + `src/data/{dataset,walk_forward,selective_norm,text_compact,text_series,selected_pipeline,collate,paths}.py` + `src/evaluation/{conformal,garch_baseline,metrics,plot_inference}.py` + `scripts/{prepare_selected_data,eval_saved_predictions,paper_economic_eval,generate_corridor_comparison_plots}.py`.
- **Legacy candidates for archiving (listed in `analysis.md` §1.4, NOT deleted):** 14 legacy point-forecast/prototype modules in `src/models/`, `src/explain/*`, `src/evaluation/ablation*.py`, 29 legacy model configs + `fnspid_selected.yaml` + `configs/README.md`, 7 legacy/diagram scripts + `notebooks/fnspid_streaming.ipynb`, the `paper_fold1_signature{,_30ts}.json` stub, and 35 legacy `agent-handoff/` folders (`__phase01-smoke` through `2026-10-11_0200_*`).
- **Immediate technical debt surfaced in Survey:** (1) Outdated guardrail in `decisionforecast-ops/rules/AGENTS.md:3-5`; (2) stale default `signature_path` in `configs/data/fnspid_dual_ts.yaml:11`; (3) fold-agnostic `cache/text_compact/{ticker}.parquet` overwrite hazard; (4) UTC `.normalize()` news bucketing lacking `16:00 America/New_York` close-time logic; (5) missing `SPY`/`VIX` and 4-group orthogonal indicators (still using LightGBM + TreeSHAP); (6) quantile grid (`[0.1, 0.5, 0.9]` vs 15/5 quantiles) and lookback (`60` vs `96`) mismatch with `Драфт_отчета_v5.md`.

---

## 5. Verification Method

All findings can be independently verified read-only via:
1. `git branch -a; git log -n 40 --stat --date=iso`
2. Inspecting files cited above:
   - `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md` (lines 1–16)
   - `configs/config.yaml`, `configs/train/default.yaml`, `configs/data/fnspid.yaml`, `configs/data/fnspid_selective.yaml`, `configs/data/fnspid_dual_ts.yaml`, `configs/model/c1_hierarchical_mlp_quantile.yaml`
   - `data/signatures/paper_fold1_signature_volatility_30ts.json` vs `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json`
   - `src/training/train.py`, `src/data/dataset.py`, `src/data/walk_forward.py`, `src/data/selective_norm.py`, `src/data/text_series.py`, `src/data/selected_pipeline.py`, `src/features/technical.py`, `src/features/selection.py`, `scripts/prepare_selected_data.py`, `scripts/paper_economic_eval.py`
3. Read-only search check: `Select-String -Path 'src\**\*.py','configs\**\*','scripts\*.py' -Pattern 'SPY|GSPC|VIX|New_York|16:00'` (returns 0 matches).
4. **Invalidation conditions:** Any new commits on `feat/phase2-timexer` after `3a78ead` or edits to `configs/` / `src/` / `decisionforecast-ops/rules/AGENTS.md` invalidate the corresponding sections.
