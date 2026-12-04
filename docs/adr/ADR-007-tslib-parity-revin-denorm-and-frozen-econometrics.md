# ADR-007: TSLib Architecture Parity, RevIN Denorm Fix, Frozen Econometric Control, and Universe/News Diagnostics

- **Date:** 2026-12-03
- **Status:** Accepted
- **Sprint:** Sprint 4.6 (Out-of-Band Architecture & Protocol Remediation)

## Context
Post-Sprint-4.5 Runpod Table 5.1 experiments (`ITERATION EXP`) surfaced four structural discrepancies prior to running Stage 1 ablations (`Table 5.2`) and advancing to Sprint 5 (`Stage 2`):
1. **Broken `DLinearQR` (`cal_crps = 0.02832`, `raw_fz0 = +5,471`, `cal_fz0 = +18.07 ± 23.33`, up to `+146.5`):** Instead of TSLib's temporal `nn.Linear(seq_len, ...)` decomposition, `src/models/baselines_neural.py` instantiated dense `nn.Linear(96 * 22, 10 * 15)` (`633,900` parameters) with Kaiming init, severely overfitting and violating Patton Eq. (6)'s `ES_raw < 0` domain.
2. **NaN failures in `PatchTSTQR` & `PatchTSTQR-TimeMMD` (`6/30` runs, `5/6` on Fold 1):** `baselines_neural.py` lacked per-channel Instance Norm on `x_exo`, used Post-LN `TransformerEncoderLayer` without `BatchNorm1d`, and `RobustExoScaler` lacked outlier clipping for unclipped 2020 COVID variance spikes.
3. **`-3.2%` CRPS gap vs econometrics (`gjr_garch 0.02293` vs `timexer_m3 0.02366`, `0/5` survival in CAL MCS at `h=5, 10`):**
   - `selective_revin_stage1` returned 96-day sample `mu` for `h * revin_mu + sqrt(h) * revin_sigma * q_tilde` denormalization (injecting ~`1.02σ` drift noise at `h=10`) and used a sluggish flat 96-day `window_std` `revin_sigma`.
   - Protocol asymmetry: `gjr_garch` and `caviar_as` in `econometric_runner.py` refit online every 20 bars (`--refit-every=20`), whereas neural models and `qr_ridge` stay frozen at the end of `Train`.
4. **Universe truncation & news sparsity (`M3 == M1` at `0.02358`, `48/61` active tickers):** `--diagnose-only` did not automatically classify raw CSV cutoff causes vs news sparsity across splits (`train`, `val1`, `val2`, `test`), and `TimeXerQR` lacked optional TSLib-style exogenous normalization (`use_exo_instance_norm`) and final encoder `LayerNorm`.

## Decision
Implemented four disjoint tasks across two DAG waves on `feat/phase2-timexer`:
1. **TSLib Baselines Parity (`t1-tslib-baselines-parity`, `src/models/baselines_neural.py`, `configs/model/{dlinear,patchtst,itransformer}_qr.yaml`):**
   - `DLinearQR`: replaced dense `nn.Linear(L * C, H * Q)` with temporal `linear_seasonal` / `linear_trend` along `seq_len` initialized to `1 / seq_len` (zero bias), supporting `individual: bool = False` and `channel_agg: nn.Linear(C, 1)` initialized to `1 / C` (`29,123` params for `individual=False`).
   - `PatchTSTQR`: added detached `_channel_instance_norm` (`use_instance_norm: bool = True`) before patching, `norm_first=True`, and `nn.Sequential(_Transpose(1, 2), nn.BatchNorm1d(d_model), _Transpose(1, 2))` (`enable_nested_tensor=False`).
   - `iTransformerQR`: added `_channel_instance_norm` (`use_instance_norm: bool = True`) prior to `variate_embed`, `norm_first=True`, and final `nn.LayerNorm(d_model)`.
2. **RevIN Denorm, Exo Clipping & `TimeXerQR` Parity (`t2-revin-denorm-and-exo-clipping`, `src/data/selective_norm.py`, `src/models/timexer_qr.py`, `configs/model/timexer_qr.yaml`):**
   - `RobustExoScaler`: added `clip_value: float | None = 10.0` clipping scaled stationary/macro features to `[-clip_value, clip_value]`.
   - `selective_revin_stage1`: added causal RiskMetrics `vol_mode: Literal["window_std", "ewma"] = "window_std"` (`ewma_span: int = 20`) and `zero_drift_denorm: bool = False` (returns `denorm_mu = 0.0` while keeping input standardization `(r - mu) / sigma` intact).
   - `TimeXerQR`: added `use_exo_instance_norm: bool = False`, `self.final_norm = nn.LayerNorm(d_model)` after encoder layers, and `_forward_raw()` for `TimeMMDLateFusionWrapper`, preserving `M3 == M1` equivalence at `text_gate_init = 0.0`.
3. **Frozen Econometric Control & `sigma` Export (`t3-econometric-protocol-parity`, `src/training/econometric_runner.py`, `scripts/run_stage1_econometric.py`):**
   - Added `--fit-mode {rolling,frozen}` (`default="rolling"`). In `frozen` mode, `gjr_garch` fits once on tradable `[:train_end]` and filters forward causally via `arch_model(...).fix(params)` on `[:end_idx]`; `caviar_as` fits `(b0, b1, b2, b3)` once per quantile on `[:train_end]` and filters `CAViaRASBaseline._caviar_as_recursion` forward without refitting.
   - Exported date-aligned cross-sectional `sigma` (`[T_split]`, `float32`) into `val2_predictions.pt` and `test_predictions.pt` for all econometric runs.
4. **End-to-End Wiring, Diagnostics & Matrix Specs (`t4-wiring-universe-and-news-diag`, `src/data/panel_dataset.py`, `src/training/train.py`, `configs/data/fnspid_stage1.yaml`, `configs/train/default.yaml`, `scripts/prepare_stage1_cache.py`, `scripts/run_stage1_matrix.py`):**
   - Enabled Stage 1 defaults in `configs/data/fnspid_stage1.yaml`: `exo_clip: 10.0`, `revin_vol_mode: ewma`, `revin_ewma_span: 20`, `zero_drift_denorm: true`.
   - Wired `individual`, `use_instance_norm`, `use_exo_instance_norm`, and RevIN/clip params into `build_model` / `build_stage1_panel_loaders` / `SynchronizedPanelDataset`.
   - Extended `prepare_stage1_cache.py --diagnose-only` with `diagnose_inactive_ticker_causes` and lazy `diagnose_text_bag_coverage` (reporting per-split non-empty news density without decompressing `bag_embs`), and added `gjr_garch_frozen` & `caviar_as_frozen` specs to `scripts/run_stage1_matrix.py`.

## Grounding
- Paper(s):
  - `[models/TSmodels/Linear.pdf | p. 3 | Fig. 2]` (temporal linear decomposition without channel-time flattening)
  - `[models/TSmodels/PatchTST.pdf | p. 4 | Fig. 1]` (per-channel Instance Norm + patching)
  - `[models/TSmodels/iTransformer.pdf | p. 4 | Fig. 4, Eq. (1)]` (per-window variate normalization prior to variate embedding)
  - `[models/TSmodels/TimeXer.pdf | p. 4–6 | Fig. 2, Eqs. (5)–(6)]` (exogenous normalization + encoder architecture)
  - `[models/TSmodels/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | p. 6 | Prop. 1, Eq. (6)]` (strict `e <= v < 0` domain for `L_FZ0`)
  - `[models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf | p. 9, 33 | Eq. 5]` (`CAViaR-AS` recursion)
- Reference Repo(s): `https://github.com/thuml/Time-Series-Library` (`models/DLinear.py`, `models/PatchTST.py`, `models/iTransformer.py`, `models/TimeXer.py`)

## Rejected Alternatives
- **Using a single `am.fix(params).forecast(start=...)` call on very short series (< 75 train bars):** Rejected for small sample histories because `arch`'s exponentially weighted backcast can vary slightly with series tail length if `T < 75`; causal prefix slicing guarantees exact zero future leakage on any length.
- **Disabling `track_running_stats` on `PatchTSTQR`'s `BatchNorm1d`:** Rejected because `eval()` batch statistics across shuffled/grouped dates would leak across dates inside the evaluation batch.

## Verification Results
- `ruff`: `uv run --with ruff ruff check` across all 16 Sprint 4.6 source and test files -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports` across all 9 Sprint 4.6 source files -> `Success: no issues found in 9 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `181 passed, 74 deselected in 112.72s (0:01:52)`
- `full-pytest`: `uv run pytest -q --tb=short` -> `255 passed, 52 warnings in 115.35s (0:01:55)`

## Consequences
- Stage 1 is ready for a two-step Runpod **Fast Diagnostic Gate (`seed=42`, folds `1–3`)** validating `DLinearQR`/`PatchTSTQR` fixes, `zero_drift_denorm + ewma_20` vs `gjr_garch_frozen`, inactive-ticker/news-density causes, and an un-suppressed `M3` probe before re-running the 5-seed matrix (`Table 5.1` & `Table 5.2`) and starting Sprint 5 (`Stage 2 SOCP + LoRA`).
