# Task Report: `t3-stage1-baselines`

## Summary of Changes

Implemented the Stage 1 econometric and neural baseline suite on the unified `H=10`, `Q=15` (`STAGE1_QUANTILES`) protocol:

1. **`src/models/baselines_econometric.py`**:
   - `QRRidgeBaseline(horizon=10, quantiles=STAGE1_QUANTILES, l2_alpha=1e-2, delta=1e-3, max_iter=100)`: Flattened-window linear quantile regression with unpenalized intercept and L2-regularized weights trained via `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` on smooth Quantile Huber Loss, with monotone rearrangement (`np.sort`) at inference.
   - `GJRGARCHSkewTBaseline(horizon=10, quantiles=STAGE1_QUANTILES, min_history=120)`: Fits `arch_model(..., mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")` on `returns_1d * 100`, computes cumulative conditional mean and `sqrt(cumsum(variance))` with Skew-t `ppf` quantiles, and falls back safely to empirical/normal `sqrt(h)` quantiles on short, flat, or non-convergent series.
   - `CAViaRASBaseline(horizon=10, quantiles=STAGE1_QUANTILES)`: Implements Engle & Manganelli (2004) Asymmetric Slope recursion $q_t = b_0 + b_1 q_{t-1} + b_2 \max(r_{t-1}, 0) + b_3 \max(-r_{t-1}, 0)$ per quantile via multi-start L-BFGS-B (smooth Huber) + bounded Nelder-Mead (pinball) optimization, projecting `h=1..H` with `sqrt(h)` scaling and monotone sorting.

2. **`src/models/baselines_neural.py`**:
   - `DLinearQR`: Moving-average trend/seasonal decomposition (`_SeriesDecomp`, `kernel_size=25` with edge-replicated padding) + separate linear projections summed across components.
   - `PatchTSTQR`: End-padded channel-independent patching (`patch_len=16, patch_stride=8`, `n_patches=12` for `L=96`), shared Transformer encoder across channels, and channel-aggregated linear quantile head.
   - `iTransformerQR`: Inverted variate tokenization `Linear(L, d_model)` without positional embeddings, cross-variate Transformer encoder, and projection from the endogenous return variate token.
   - `TimeMMDLateFusionWrapper`: Model-agnostic Late Fusion wrapper combining standardized numerical predictions (using `_forward_raw` on Stage 1 neural baselines and raw forward on `TimeXerQR(mode="M1")` for `TimeXer-Late` to avoid double-sorting in `eval()`) with a temporal-pooled text projection via learnable linear weights (`weight_num`, `weight_text`).
   - All neural models expose `TimeXerQR`-compatible `forward(...) -> [B, H, Q]` and `forward_panel(...) -> [B_dates, N, H, Q]`, apply diffusion denormalization `h*mu + sqrt(h)*sigma*q_tilde`, and execute `torch.sort(q_hat, dim=-1)` strictly under `if not self.training:`.

3. **`tests/test_stage1_baselines_smoke.py`**:
   - Added `@pytest.mark.smoke` tests covering `QRRidgeBaseline`, `GJRGARCHSkewTBaseline` (normal + short/flat/empty fallbacks), `CAViaRASBaseline` (normal + short/constant fallbacks), `DLinearQR`, `PatchTSTQR`, `iTransformerQR`, and `TimeMMDLateFusionWrapper` (wrapping `DLinearQR`, `PatchTSTQR`, and `TimeXerQR(mode="M1")` as `TimeXer-Late`) for output shapes, finite non-zero gradients, panel wrappers, exact diffusion denormalization, and Chernozhukov `train()` vs `eval()` sorting invariants.

## Literature Grounding

- `Articles/models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf` (p. 9 Eq. 5, p. 33): Asymmetric Slope specification and empirical VaR initialization.
- `Articles/models/TSmodels/Linear.pdf` (p. 3–4, Sec. 3): DLinear moving-average decomposition and dual linear projections.
- `Articles/models/TSmodels/PatchTST.pdf` (p. 4–5, Fig. 1 & Sec. 3): Channel-independent end-padded patching and shared Transformer encoder.
- `Articles/models/TSmodels/iTransformer.pdf` (p. 4–5, Eq. 1 & Fig. 4): Inverted variate tokenization `Linear(L, D)` and cross-variate attention.
- `Articles/models/multimodal/Time-MMD.pdf` (p. 6–7, 26, Sec. 3.1–3.2 & Fig. 5): Model-agnostic Late Fusion with text pooling/projection and learnable linear weighting.
- `Articles/models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf` (p. 5, Eq. 2.1–2.2) & `Articles/text/Драфт_отчета_v6.md` (Sec. 2, 3.1–3.3, 5.1).

## Verification Results

All commands run with `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv`:

- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/models/baselines_econometric.py src/models/baselines_neural.py tests/test_stage1_baselines_smoke.py | head -n 60`
  - Output: `All checks passed!` (exit 0)
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/models/baselines_econometric.py src/models/baselines_neural.py | head -n 60`
  - Output: `Success: no issues found in 2 source files` (exit 0)
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_stage1_baselines_smoke.py -q --tb=short`
  - Output: `12 passed in 2.75s` (exit 0)
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest tests/test_garch_baseline.py tests/test_stage1_baselines_smoke.py -q --tb=short`
  - Output: `15 passed, 6 warnings in 2.85s` (exit 0; `PytestUnknownMarkWarning` on `smoke` because `pyproject.toml` is forbidden)
