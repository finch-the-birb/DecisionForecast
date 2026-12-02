# ADR-006: Stage 1 Calibration Hardening, Dual Raw/Cal Statistical Audit, and Zero-Init Text Gate

- **Date:** 2026-12-03
- **Status:** Accepted
- **Sprint:** Sprint 4.5 (Out-of-Band Remediation)

## Context
An adversarial audit of the 7 `artifacts/runs/stage1_*/summary.json` runs from the first Stage 1 `M3 vs M0` (`seed=42`, folds `1–3`) Runpod run surfaced four P0/P1 defects requiring remediation before running the full 5-seed Stage 1 matrix and advancing to Sprint 5 (`Stage 2`):
1. **`cal_fz0` explosion & interval inversion:** Negative conformal shifts ($\eta_{\text{left}} < 0$) under `Val-2` over-coverage shifted outer-tail quantiles without rearrangement or `lower_cal <= upper_cal` / Patton $e \le v < 0$ domain guards, producing `lower_cal > upper_cal` on `0.22%` of Fold 1 `h=10` points and driving `es_cal <= 0` where `patton_fz0_loss` clipped to `-1e-6` and amplified hit errors by $\sim 2 \times 10^7$.
2. **`Asymmetric CQR + ACI` interval inflation (`+31.5% MPIW`):** At `h=10`, consecutive overlapping misses slammed $\alpha_{\text{left}}$ to the `0.001` floor, locking onto the rolling `M=250` maximum.
3. **Incomplete OOS audit & degenerate Giacomini–White test:** `test_predictions.pt` omitted `msg_vol` and `sigma` (making `GW` intercept-only), DM/GW/MCS ran only on `cal_preds` with `n_boot=300`, `summary.json` omitted pairwise Holm/non-ref MCS p-values, and `summary.json` reported `n_tickers=61.0` without flagging that only `48` tickers were active in `2021–2023`.
4. **Un-gated text branch & empty-news noise (`M3` eliminated by `M0` at `h=1`):** `TimeXerQR` (`M3`) injected 17 constant bias tokens (`bias=True`) on empty-news windows, mixed unnormalized `log1p(MsgVol)` with `s_text`, trained without warmup/cosine LR or higher bottleneck weight decay, and selected checkpoints on left-tail-skewed `val1_wql`.

## Decision
Implemented four targeted fixes across two DAG waves on `feat/phase2-timexer`:
1. **CQR/ACI & FZ0 Hardening (`t1-cqr-aci-fz0-hardening`, `src/evaluation/asymmetric_cqr_aci.py`, `src/evaluation/stage1_scoring.py`):**
   - Added `scale_gamma_by_horizon: bool = True` ($\gamma_{\text{eff}} = \gamma / h$) to dampen overlapping multi-horizon miss bursts while remaining exact at $h=1$.
   - Guarded `lower_all[g] <= upper_all[g]` online before future `err_left`/`err_right` checks and guarded extreme negative $\eta_{\text{left}}$ (`_guard_negative_eta_left`) when raw $v < 0$ and $\text{ES}_{\text{raw}} > 0$ so calibrated tail outputs remain inside Patton Eq. (6)'s $e \le v < 0$ domain.
   - Applied post-shift monotone rearrangement `np.sort(quantiles_cal, axis=-1)` for `C2`, synchronized `lower_cal`/`upper_cal`, recomputed `es_cal` via composite trapezoidal rule, and added `inversion_rate_pre_fix`, `neg_es_rate`, `frac_alpha_at_floor`, and `fz0_clipped_rate` diagnostics.
2. **Dual Raw/Cal OOS Audit & Full Statistics (`t2-oos-audit-raw-and-full-stats`, `src/evaluation/oos_pipeline.py`, `src/evaluation/econometric_tests.py`, `scripts/run_stage1_oos_eval.py`):**
   - Ran pairwise DM/GW (Holm-Bonferroni) and Hansen MCS (`n_boot=1000`) separately on both `cal_preds` and `raw_preds` (`pairwise_raw`, `holm_raw`, `mcs_raw`).
   - Added `n_active_tickers`, `left_z2_mean` / `left_z2_mean_h{h}`, `gw_has_instruments`, `cal_mcs_*` / `raw_mcs_*`, `best_comp_{cal,raw}_mcs_p_*`, and `{cal,raw}_{dm,gw}_p_holm_*` to `summary.json`.
   - Hardened `panel_giacomini_white` (eigen-projection via `eigh`) and `model_confidence_set` (finite row filtering and zero-variance `t_i` guard).
3. **Zero-Init Text Gate & Empty-News Masking (`t3-timexer-text-gate-and-masking`, `src/models/timexer_qr.py`, `src/models/text_mil.py`, `configs/model/timexer_qr.yaml`):**
   - Split `TimeXerQR` `M3` exogenous text encoding into `text_embed` (`bias=False`) + `msg_vol_embed` (`bias=False`), separated numeric cross-attention (`cross_attn` + `norm2`) from gated pre-norm text cross-attention (`norm_text` + `text_cross_attn` + `tanh(text_gate) * text_has_news`, `text_gate_init=0.0`), zeroed empty-news windows, and added `get_text_gate_values()`.
   - Added `self.out_norm = nn.LayerNorm(d_out)` to `GatedAttentionMILTextEncoder` and `NaiveMeanTextEncoder` before zero-masking empty days.
4. **Training Optimization, GW Export & Cache Coverage Diagnostics (`t4-train-opt-gw-instruments-and-cache-diag`, `src/training/train.py`, `configs/train/default.yaml`, `scripts/prepare_stage1_cache.py`):**
   - Exported date-aligned cross-sectional `sigma` and `msg_vol` (multimodal only) into both `val2_predictions.pt` and `test_predictions.pt`.
   - Added `AdamW` parameter-group separation for `text_encoder` (`text_lr_mult=0.5`, `text_weight_decay=0.01`), warmup + `CosineAnnealingLR` (`warmup_epochs=2`, `min_lr_ratio=0.05`), switched default `val_metric: crps`, forwarded `text_gate_init` and `scale_gamma_by_horizon`, and logged `text_gate_*` and `n_active_tickers`.
   - Added `diagnose_panel_tradable_coverage` and `--diagnose-only` in `scripts/prepare_stage1_cache.py` to pinpoint inactive tickers per fold.

## Grounding
- `[models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | p. 5–6 | Prop. 1, Eq. (6)]` ($e \le v < 0$ strict domain for zero-homogeneity).
- `[models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | p. 1, 3]` (monotone rearrangement after shifts).
- `[models/TSmodels/Romano_2019_CQR.pdf | p. 4–5, 10]` (asymmetric CQR and elimination of interval crossing).
- `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | p. 3–7 | Eqs. (2)–(3), Prop. 4.1]` & `[models/TSmodels/Zaffran_2022_Adaptive_Conformal_TS.pdf | p. 4 | Thms. 3.1–3.2]` ($\gamma$-sensitivity and overlapping residual dependence).
- `[models/TSmodels/TimeXer.pdf | p. 4–6 | Eqs. (5)–(6)]` (variate-to-global cross-attention).

## Rejected Alternatives
- **Hard-clipping `patton_fz0_loss` inside the metric function only:** Rejected because downstream users of `calibrated_predictions.pt` (`es_cal`, `lower_cal`, `upper_cal`) would still consume inverted intervals and non-positive Expected Shortfall; hardening belongs in `asymmetric_cqr_aci.py` while `stage1_scoring.py` surfaces `fz0_clipped_rate` transparently.
- **Initialized non-zero text gate in `M3`:** Rejected because starting with exact `M3 == M1` equivalence (`text_gate_init=0.0`) guarantees news cannot degrade unimodal `M1` baselines unless gradient signal proves informative.

## Verification Results
- `ruff`: `uv run --with ruff ruff check ...` across all Sprint 4.5 source & test files -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports ...` across all 9 Sprint 4.5 source files -> `Success: no issues found in 9 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `150 passed, 74 deselected in 85.44s (0:01:25)`
- `full-pytest`: `uv run pytest -q --tb=short` -> `224 passed, 46 warnings in 83.92s (0:01:23)`

## Consequences
- Stage 1 calibration, tail scoring, conditional GW testing, and gated multimodal training are hardened and ready for a **Fast Gate** (`seed=42`, folds `1–3`, `M0 -> M1 -> M3` + inactive-ticker diagnosis) before launching the full 5-seed Stage 1 matrix and Sprint 5 (`Stage 2 SOCP + LoRA`).
