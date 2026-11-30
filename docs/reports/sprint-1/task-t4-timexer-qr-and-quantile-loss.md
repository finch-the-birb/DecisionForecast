# Sprint 1 Task Report: `t4-timexer-qr-and-quantile-loss`

## Summary of Changes
- **`src/models/quantile_losses.py`**:
  - Defined `STAGE1_QUANTILES` (`Q = 15` left-skewed grid from `0.005` to `0.99`).
  - Implemented `quantile_huber_loss` (`delta=1e-3`, optional `weights`, optional `valid_mask`, supporting `[..., H, Q]` and `[..., H]` predictions).
  - Implemented `non_crossing_penalty_general` summing `ReLU(q_m - q_{m+1})` over all `Q - 1` adjacent quantile pairs and averaging over valid leading dims and `H`.
  - Implemented `Stage1QuantileHuberLoss` returning `(l_total, {'l_total', 'l_huber', 'l_cross', 'crossing_rate'})`.
- **`src/models/timexer_qr.py`**:
  - Implemented flat `TimeXerQR` supporting `mode in ('M0', 'M1', 'M3')`.
  - Endogenous patching (`L=96, P=16, S=8 -> N_p=11`) with sinusoidal positional encoding and learnable global token `g_0`.
  - Self-Attention over `[E_patch; g]` and Variate-to-Global Cross-Attention updating only `g` from variate tokens `V_exo` (`x_exo` in `M1`; `x_exo` + `x_text` in `M3`; skipped cleanly in `M0`).
  - Direct multi-horizon linear quantile projection (`H=10, Q=15`), `forward` (`[B, H, Q]`) and `forward_panel` (`[B_dates, N, H, Q]`).
  - Diffusion denormalization `q_hat[:, h-1, :] = h * mu + sqrt(h) * sigma * q_tilde[:, h-1, :]` and Chernozhukov rearrangement `torch.sort(q_hat, dim=-1)` executed strictly under `if not self.training:`.
- **`tests/test_timexer_qr_smoke.py`**:
  - Added 8 `@pytest.mark.smoke` tests covering exact Quantile Huber values, `[..., H]` and `[..., H, Q]` shapes, `valid_mask`, `non_crossing_penalty_general`, `Stage1QuantileHuberLoss`, `M0`/`M1`/`M3` forward+backward gradient flow (`batch_size=2`), `forward_panel`, diffusion denormalization, and train-vs-eval Chernozhukov sorting invariant.

## Literature Grounding
- `[models/TSmodels/TimeXer.pdf | page 4-6 | Eq. (2)-(8) & Fig. 2]`: Endogenous patching + global token, variate-level exogenous embedding, self-attention on `[P; G]`, variate-to-global cross-attention, FFN, and linear projection.
- `[models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | page 5 | Eq. (2.1)-(2.2)]`: Monotone rearrangement sorting operator applied strictly at inference (`if not self.training:`).
- `[models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | page 5 & 8]`: Smooth Huber pinball loss formulation.
- `[Articles/text/Драфт_отчета_v6.md | Section 3.1-3.3]`: `Q=15` grid, `H=10`, `delta=1e-3`, generalized non-crossing penalty `lambda_cross`, and diffusion denormalization `h*mu + sqrt(h)*sigma*q_tilde`.

## Verification Outputs
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/models/quantile_losses.py src/models/timexer_qr.py tests/test_timexer_qr_smoke.py | head -n 60`
  - `All checks passed!`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/models/quantile_losses.py src/models/timexer_qr.py | head -n 60`
  - `Success: no issues found in 2 source files`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_timexer_qr_smoke.py -q --tb=short`
  - `8 passed in 1.06s`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest tests/test_timexer_qr_smoke.py -q --tb=short`
  - `8 passed, 6 warnings in 1.06s` (`PytestUnknownMarkWarning` on `smoke` because `pyproject.toml` is forbidden to edit).
