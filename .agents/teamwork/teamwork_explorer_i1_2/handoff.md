# Handoff Report — Iteration-1 Explorer 2 (Code Snippets, Walk-Forward Reconciliation & Artifact Verification)

## Summary
- **Walk-Forward Reconciliation:** `src/data/walk_forward.py`, `src/data/dataset.py`, `src/evaluation/garch_baseline.py`, `src/training/train.py`, and `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json` all execute **full-year Val/Test splits** (`2020/2021`, `2021/2022`, `2022/2023`); the `21H1/21H2` (`22H1/22H2`, `23H1/23H2`) labels in `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/request.md`, `report.md`, and `Сводная_таблица_экспериментов.md` are mislabeled documentation headers from `request.md`.
- **R2 Nodes 1–5:** Exact configs, model classes, heads, losses, training loop bugs (`model_variant` `NameError` at `train.py:611`, omitted `quantiles` at `train.py:682-694`), ACI calibration (`conformal.py`), and economic eval bugs (`paper_economic_eval.py:440-446` `step_days` union-calendar bug) are extracted and verified verbatim in `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_2\analysis.md`.
- **`Articles/notes/` Listing:** All 16 files across `01_forecasting_and_risk/` (8 files), `02_conformal_portfolio/` (4 files), and `03_experiments_and_audit/` (4 files) are cataloged with exact `LastWriteTime` timestamps, byte sizes, and verified 1-line roles.

---

## 1. Observation
1. **Walk-Forward Code & Signatures:**
   - `src/data/walk_forward.py:52-65` defines `DEFAULT_FOLDS`:
     - Fold 1: `("2015-01-01", "2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01", "2021-12-31")`
     - Fold 2: `("2015-01-01", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31")`
     - Fold 3: `("2015-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31")`
   - `src/data/dataset.py:856-868` loads `wf_fold = DEFAULT_FOLDS[fold_id - 1]` whenever `cfg.data.fold in (1, 2, 3)`.
   - `data/signatures/paper_fold1_signature_volatility_30ts.json:5-8` has `"fold_id": 1, "train_start": "2015-01-01", "train_end": "2019-12-31", "val_start": "2020-01-01"`; Fold 2 (`lines 5-8`) has `"train_end": "2020-12-31", "val_start": "2021-01-01"`; Fold 3 (`lines 5-8`) has `"train_end": "2021-12-31", "val_start": "2022-01-01"`.
   - `src/evaluation/garch_baseline.py:272-278` passes `data.fold={args.fold}` into `build_datasets(cfg)`.
   - `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/request.md:15-17` states `Fold 1: Train 2015–2020 | Val 2021-01–2021-06 | Test 2021-07–2021-12` (and similarly 22H1/22H2, 23H1/23H2), and `report.md:6, 31, 106, 112-115` states `tested_ref: feat/phase2-timexer@16b121b71150e4d6ad9ef12d2b4a359a45553179`, runs `garch_baseline --fold $f` and `src.training.train ... data.fold=$f data.signature_path=data/signatures/paper_fold${f}_signature_volatility_30ts.json`, yet labels the table columns `Fold 1 (2021 H2, Bull)`, `Fold 2 (2022 H2, Bear)`, `Fold 3 (2023 H2, Recovery)`.
   - `git log -n 5 --oneline -- src/data/walk_forward.py src/data/dataset.py` confirms `16b121b` is the commit that added `src/data/walk_forward.py`, and neither file changed after `16b121b`.
2. **Configs & R2 Nodes 1–5:**
   - `configs/model/c1_hierarchical_mlp_quantile.yaml:1-46` sets `variant: timexer_hierarchical_mlp`, `target_mode: delta`, `train.val_metric: pinball`, `e_layers: 3`, `d_model: 64`, `n_ts_features: 30`, `fft_mode: bridge`, `head: {type: quantile, hidden: 128, dropout: 0.1, quantiles: [0.1, 0.5, 0.9]}`, `loss: {kind: pinball, lambda_cross: 1.0}`.
   - `configs/data/fnspid_dual_ts.yaml:4-12` inherits `fnspid_selective` -> `fnspid_compact` -> `fnspid`, sets `signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}`. The local file `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json` (1,105 bytes, 55 lines) lists only `close` + 30 `log_ret_k*` columns.
   - `src/models/timexer_hierarchical_mlp.py:18-86` subclasses `TimeXerHierarchical` (`src/models/timexer_hierarchical.py:157-413`) and builds `self.head = build_head(...)` (`src/models/heads.py:108-143`). `QuantileHead.forward` (`src/models/heads.py:79-84`) enforces monotonicity via `torch.sort(out, dim=-1)`.
   - `src/models/losses.py:51-106` defines `pinball_loss`, `non_crossing_penalty` (hardcoded to indices `0, 1, 2`), and `compute_task_loss`.
   - `src/training/train.py:611` references undefined `model_variant` (defined only inside `build_model` as `variant` at line 189). `src/training/train.py:682-694` calls `model.compute_loss(...)` without `quantiles=...`, so `compute_pred_loss` (`src/models/outputs.py:32, 45`) and `compute_task_loss` default to `(0.1, 0.5, 0.9)`. `src/training/train.py:835-853` invokes `apply_adaptive_conformal_inference(test_preds, test_targets, alpha=0.20, gamma=0.005)` only when `test_preds.shape[-1] == 3`.
   - `src/evaluation/conformal.py:22-127` requires `n_q == 3`, loops sequentially over `N` concatenated multi-ticker windows updating a single `alpha_t` vector (`H`) with zero horizon lag (`y_t` used immediately at step `t`), and rescales half-widths by Gaussian `norm.ppf(1 - alpha_t / 2) / norm.ppf(1 - alpha / 2)`.
   - `scripts/paper_economic_eval.py:121-263, 403-465` computes `compute_quantile_snr_signal`, simulates Top-K LS/LO/B&H with 10 bps turnover costs, and at lines `440-446` computes `step_days = d_next_idx - d_curr_idx` on the union calendar `sorted_dates` and adds it to the per-ticker price index `end_idx - 1`.
3. **`Articles/notes/` Listing:**
   - Verified via `Get-ChildItem ... -Recurse -File` and `read_file` on all 16 files (8 in `01_forecasting_and_risk/`, 4 in `02_conformal_portfolio/`, 4 in `03_experiments_and_audit/`).

---

## 2. Logic Chain
1. Because `garch_baseline.py:272` and `train.py` (invoked by `report.md:106, 112-115`) both call `build_datasets(cfg)` with `data.fold in {1, 2, 3}`, and `build_datasets` (`dataset.py:857-868`) reads `DEFAULT_FOLDS` from `src/data/walk_forward.py:52-65`, and the volatility signature JSONs (`data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json:5-8`) themselves have `train_end` on Dec 31 of 2019/2020/2021, the actual runs in `report.md` used **full-year Val/Test splits (`2020/2021`, `2021/2022`, `2022/2023`)** rather than `H1/H2`. The `2021 H2 / 2022 H2 / 2023 H2` column headers in `report.md` were copied from the mismatched specification in `request.md:15-17`.
2. In `src/training/train.py:611`, `model_variant` is unbound in `run_training`, so any run where `cfg.model.name` does not satisfy `in {"c1_dual", "c1_hierarchical", "c1_hierarchical_mlp"}` or contain `"c1_hierarchical"` / `"c1_dual"` fails the short-circuit and raises `NameError` at batch 0. Meanwhile, omitting `quantiles` in `model.compute_loss(...)` (`train.py:682-694`) locks Pinball loss training to 3 quantiles `(0.1, 0.5, 0.9)`.
3. In `scripts/paper_economic_eval.py:440-446`, indexing `prices[end_idx - 1 + step_days]` using a union-calendar `step_days` offset causes date misalignment whenever a ticker's local trading calendar differs from the union calendar.

---

## 3. Caveats
- No code, tests, or training pipelines were executed (strictly static audit per dispatch constraints).
- The `outputs/2026-10-13/*` run directories referenced in `report.md:89-97` are from RunPod (`file:///workspace/DecisionForecast/...`) and were not inspected locally (and per `AGENTS.md`, `outputs/` is not committed to Git).
- All 16 `Articles/notes/` files were inspected for existence, `LastWriteTime`, byte size, and role (via first 35 lines of each `.md` and full 6-page read of the `.pdf`), not line-by-line body proofreading beyond scope.

---

## 4. Conclusion
1. **Walk-Forward Reconciliation:** Explorer 1's finding (`Val 2020/Test 2021`, `Val 2021/Test 2022`, `Val 2022/Test 2023`) reflects the actual executed code (`src/data/walk_forward.py`, `src/data/dataset.py`, `data/signatures/paper_fold*_signature_volatility_30ts.json`). The `21H1/21H2`, `22H1/22H2`, `23H1/23H2` dates in `request.md`, `report.md`, and `Сводная_таблица_экспериментов.md` are documentation label drift and should be flagged as a discrepancy in the final audit report.
2. **R2 Nodes 1–5 & Bugs:** Every requested config, class, function, line range, and bug (`train.py:611` `NameError`, `train.py:682-694` missing `quantiles`, `fnspid_dual_ts.yaml:11` 1,105-byte `log_ret` stub signature, `conformal.py` multi-ticker bleed & 0-lag update, `paper_economic_eval.py:440-446` `step_days` bug) is verified verbatim in `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_2\analysis.md`.
3. **`Articles/notes/` Catalog:** Complete 16-file table with ISO-8601 timestamps, sizes, and 1-line roles is ready in `analysis.md` Section 3.

---

## 5. Verification Method
- Re-read the verified source files directly:
  - `src/data/walk_forward.py:52-65`, `src/data/dataset.py:856-868`, `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json:1-15`
  - `configs/model/c1_hierarchical_mlp_quantile.yaml`, `configs/data/fnspid*.yaml`, `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json`
  - `src/models/timexer_hierarchical_mlp.py`, `src/models/heads.py`, `src/models/losses.py`, `src/models/outputs.py`
  - `src/training/train.py:607-612, 682-694, 835-853`, `src/evaluation/conformal.py:1-127`, `scripts/paper_economic_eval.py:121-263, 403-465`
- Re-run read-only git/file inspection commands:
  - `git log -n 5 --oneline -- src/data/walk_forward.py src/data/dataset.py`
  - `Get-ChildItem -Path "Articles/notes/01_forecasting_and_risk", "Articles/notes/02_conformal_portfolio", "Articles/notes/03_experiments_and_audit" -Recurse -File`
- Invalidation condition: any commit modifying `src/data/walk_forward.py`, `src/training/train.py`, `src/evaluation/conformal.py`, or `scripts/paper_economic_eval.py` after `3a78ead` would invalidate the line numbers above.
