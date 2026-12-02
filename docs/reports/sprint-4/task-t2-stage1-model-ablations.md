# Sprint 4 Task Report: `t2-stage1-model-ablations`

## Scope
Implemented Stage 1 model-side ablations across Axes 1–4 while keeping all existing `TimeXerQR` (`M3`, `chernozhukov`, `direct`) and `GatedAttentionMILTextEncoder` behavior intact:

- **Axis 1 (`M2` Early Concatenation)** in `src/models/timexer_qr.py`:
  - Extended `TimeXerQR.__init__` with `mode: Literal["M0", "M1", "M2", "M3"] = "M3"`.
  - In `M2`, `x_text` (`[B, L, d_text]`) is concatenated with `x_endo` (`[B, L, d_endo]`) before `patch_proj` (`(d_endo + d_text) * patch_len -> d_model`), while `x_exo` uses `exo_embed` + Cross-Attention (`text_embed` is `None`, no text variate tokens in Cross-Attention).
- **Axis 2 (`T1` Naive Daily Mean Pooling)** in `src/models/text_mil.py`:
  - Added `NaiveMeanTextEncoder(nn.Module)` (`raw_dim=768, d_bot=64, d_out=16, dropout=0.4, layer_mode="layer11"`).
  - Computes uniform masked arithmetic mean over valid articles in each day's bag (`bag_mask & has_news`, no Gated Attention MIL), passes through `bottleneck` (`Linear -> LayerNorm -> GELU -> Dropout`) and `proj` (`Linear(d_bot, d_out, bias=False)`), zeroes empty days (`s_empty = 0`), and appends `ln(1 + MsgVol)` to emit `[B, L, d_out + 1]` float32 (plus optional uniform weights when `return_weights=True`).
- **Axis 3 (`N0/N1/N2/N3` Quantile Monotonicity)** in `src/models/timexer_qr.py`:
  - Added `pava_isotonic_projection(q: torch.Tensor) -> torch.Tensor` computing the exact L2 Pool Adjacent Violators Algorithm (PAVA) projection along the last dimension via the min-max block-mean representation, preserving dtype and device and producing flat averaged blocks on violated segments.
  - Extended `TimeXerQR.__init__` with `monotonicity_mode: Literal["none", "softplus", "pava", "chernozhukov"] = "chernozhukov"`:
    - `none` (`N0`): no post-hoc sorting.
    - `softplus` (`N1`): `q_tilde[..., 0] = raw[..., 0]`, `q_tilde[..., 1:] = cumsum(softplus(raw[..., 1:])) + q_tilde[..., :1]` (monotone in `train()` and `eval()`).
    - `pava` (`N2`): raw in `train()`, `pava_isotonic_projection(q_hat)` in `eval()`.
    - `chernozhukov` (`N3`, default): raw in `train()`, `torch.sort(q_hat, dim=-1).values` in `eval()`.
- **Axis 4 (`D1` Recursive Decoding)** in `src/models/timexer_qr.py`:
  - Extended `TimeXerQR.__init__` with `decoding_mode: Literal["direct", "recursive"] = "direct"` (and optional `endo_ret_idx: int = 0`).
  - In `recursive` (`D1`), uses a 1-step linear head (`[B, 1, Q]`) rolled iteratively `h=1..H`, feeding the predicted 1-step standardized median into `endo_ret_idx` while sliding the lookback by 1 bar and carrying non-return endo/exo/text causally, accumulating cumulative standardized quantiles before diffusion denormalization.
- **Hydra Model Configs**:
  - Created `configs/model/timexer_qr_m2.yaml` (`name: timexer_qr_m2`, `variant: timexer_qr`, `mode: M2`, `monotonicity_mode: chernozhukov`, `decoding_mode: direct`).
  - Created `configs/model/timexer_qr_d1.yaml` (`name: timexer_qr_d1`, `variant: timexer_qr`, `mode: M3`, `monotonicity_mode: chernozhukov`, `decoding_mode: recursive`).
- **Smoke Tests**:
  - Created `tests/test_stage1_ablations_models_smoke.py` covering PAVA exactness/flat-plateaus vs Chernozhukov, `M2` early concat, `N0/N1/N2/N3` monotonicity invariants, `D1` recursive rollout (`batch_size=2, L=96, H=10, Q=15`), `NaiveMeanTextEncoder` (`T1`, `layer11` & `scalar_mix`), and Hydra config composition for `timexer_qr_m2` and `timexer_qr_d1`.

## Verification Results
All verification checks ran under `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv`:

- `ruff check src/models/timexer_qr.py src/models/text_mil.py tests/test_stage1_ablations_models_smoke.py`: `All checks passed!` (exit 0).
- `mypy --ignore-missing-imports src/models/timexer_qr.py src/models/text_mil.py`: `Success: no issues found in 2 source files` (exit 0).
- `pytest -o "markers=smoke" -m smoke tests/test_stage1_ablations_models_smoke.py tests/test_timexer_qr_smoke.py tests/test_text_mil_smoke.py -q --tb=short`: `27 passed in 2.14s` (exit 0).
- `pytest -q --tb=short`: `171 passed, 39 warnings in 17.73s` (exit 0).

## Grounding
- `Articles/text/Диплом_v2.md` — Section 5.2.2 Table 5.2 (Axes 1–4: `M2`, `T1`, `N0–N3`, `D1` vs `D2`)
- `Articles/text/Драфт_отчета_v6.md` — Section 3.2 (Softplus increments, PAVA flat segments) & Section 5.2 (`T1` Naive Daily Mean Pooling, `M2` Early Concat)
- `Articles/models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf` — pp. 3, 19, 21 (Isotonization PAVA vs Rearrangement)
