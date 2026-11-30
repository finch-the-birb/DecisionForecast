# Sprint 1 Task Report: `t2-panel-data-basis-revin`

- **Task ID:** `t2-panel-data-basis-revin`
- **Branch:** `sprint-1/t2-panel-data-basis-revin`
- **Scope:** Synchronized NYSE-calendar panel dataset (`L=96, H=10`), 4-group causal orthogonal feature basis + SPY/VIX macro exogenous channels (no TreeSHAP, no rFFT), Stage 1 Selective RevIN + `RobustExoScaler`, and 4-stage walk-forward splits (`Train / Val-1 / Val-2 / Test` with `purge=9, embargo=14`).

## Changes Made

1. **`src/features/orthogonal_basis.py`**
   - `compute_orthogonal_basis(ohlcv, *, eps=1e-8) -> (endo_df [T, 3], exo_tech_df [T, 12])`:
     - Endogenous `[T, 3]`: `log_ret_1d`, `parkinson_vol`, `gk_vol`.
     - 4-group causal orthogonal exogenous basis `[T, 12]`: Group 1 (`log_ret_5d`, `log_ret_21d`, `macd_hist_norm`), Group 2 (`parkinson_20d`, `gk_20d`, `downside_semivar_20d`, `neg_ret_ewma_vol`), Group 3 (`rel_volume_20d`, `obv_z_20d`), Group 4 (`rsi_14`, `bb_width_20d`, `bb_pctb_20d`).
   - `compute_macro_exogenous(spy_ohlcv, vix_series, calendar, *, eps=1e-8) -> exo_macro_df [T, 7]`:
     - Causally forward-filled onto `calendar` (`spy_log_ret_1d`, `spy_log_ret_5d`, `spy_log_ret_21d`, `spy_rv_20d`, `vix_log_level`, `vix_log_delta`, `vix_sma20_ratio`).
   - Zero `TreeSHAP` and zero `rFFT`.

2. **`src/data/selective_norm.py`**
   - Preserved all existing functions (`feature_role`, `feature_roles`, `apply_static_and_robust`, `selective_window`, `_normalize_column`) for 100% backward compatibility.
   - Added `RobustExoScaler` (`.fit(values, names, train_mask)`, `.transform(values)`): affine scaling for bounded oscillators (`rsi` -> `(x - 50) / 50`, `bb_pctb` -> `(x - 0.5) * 2`) and train-only `median/IQR` scaling for stationary channels and `vix_log_level`.
   - Added `selective_revin_stage1(x_endo, x_exo, *, endo_ret_idx=0, std_floor=1e-6)`: computes `(mu, sigma)` exclusively on `x_endo[:, endo_ret_idx]`, standardizes the return channel `(r - mu) / sigma`, scales remaining endogenous volatility channels by `sigma` without centering, and passes `x_exo` completely untouched.

3. **`src/data/walk_forward.py`**
   - Preserved `walk_forward_splits` and `FoldWindows` for backward compatibility.
   - Added `FourStageFoldWindows` and `stage1_walk_forward_splits(dates, *, horizon=10, embargo=14, lookback=96, val1_fraction=0.5, folds=DEFAULT_FOLDS)` enforcing `purge = horizon - 1 = 9` and `embargo = 14` across `Train -> Val-1`, `Val-1 -> Val-2`, and `Val-2 -> Test`.

4. **`src/data/panel_dataset.py`**
   - Added `SynchronizedPanelDataset` yielding per-date panel items that collate to `x_endo [B_dates, N, L, 3]`, `x_exo [B_dates, N, L, 19]`, `y [B_dates, N, H]` (`ln(P_{t+h,k}/P_{t,k})`), `revin_mu [B_dates, N]`, `revin_sigma [B_dates, N]`, `is_tradable [B_dates, N]`, and `date_idx [B_dates]`.

5. **`tests/test_panel_basis_revin_smoke.py`**
   - Synthetic `@pytest.mark.smoke` suite verifying zero TreeSHAP/rFFT, strict causality (`t' > t` perturbation invariance), `RobustExoScaler` train-only fitting, `SPY`/`VIX` invariance under `selective_revin_stage1`, 4-stage `purge=9`/`embargo=14` boundaries, exact `DataLoader(batch_size=2, num_workers=0)` shapes/targets, and finite non-zero gradients on `backward()`.

## Literature & Spec Grounding

- `Articles/text/Драфт_отчета_v6.md` (Sections 3.1, 3.3): Target `y_{t+h,k}`, 4-group orthogonal basis with downside semivariance, `SPY`/`VIX` excluded from per-window Selective RevIN.
- `Articles/text/Диплом_v2.md` (Sections 3.1, 5.1.1–5.1.2): Synchronized panel `[B_dates, 61, L, C]`, `is_tradable[t, k]`, 4-stage `Train / Val-1 / Val-2 / Test` split with `purge=9`, `embargo=14`.
- `pdf-rag` `2308.04791v2.pdf` (page 5, Section 3.4): Per-window RevIN instance normalization.
- `pdf-rag` `fnspid.pdf` (page 5, Table 2): FNSPID OHLCV schema.

## Verification

1. `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/features/orthogonal_basis.py src/data/selective_norm.py src/data/walk_forward.py src/data/panel_dataset.py tests/test_panel_basis_revin_smoke.py | head -n 60`
   - Output: `All checks passed!`
2. `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/features/orthogonal_basis.py src/data/selective_norm.py src/data/walk_forward.py src/data/panel_dataset.py | head -n 60`
   - Output: `Success: no issues found in 4 source files`
3. `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_panel_basis_revin_smoke.py -q --tb=short`
   - Output: `4 passed in 1.87s`
4. `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest tests/test_selective_norm.py tests/test_walk_forward.py tests/test_panel_basis_revin_smoke.py -q --tb=short`
   - Output: `11 passed, 1 warning in 1.87s`
