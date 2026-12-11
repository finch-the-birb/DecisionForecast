# ADR-012: `timexer_m1_1` (`timexer_m1.1`) Direct-Head vs Residual-Head Parity Under Unified Sprint 4.10 Conditions

- **Date:** 2026-12-05
- **Status:** Accepted
- **Sprint:** Sprint 4.11 (`timexer_m1_1` Controlled Direct vs Residual Head Parity)

## Context
At `HEAD = f0d02c1` (end of Sprint 4.10, ADR-011), legacy `timexer_m1` (`configs/model/timexer_qr.yaml`) differed from `timexer_m1_lowrank_L60` (`configs/model/timexer_qr_lowrank.yaml`) along five axes simultaneously: `exo_embed_mode` (`linear` vs `tide_gate` with `variate_id_emb`), lookback/patching (`L=96, P=16, S=8` vs `L=60, P=10, S=5`), training loss & early-stopping metric (`quantile_huber` / `crps` vs `crps_norm`), de-stationary scaling (`use_horizon_scale_head=true` vs `false`), and `har_features` visibility (`ignored` vs `use_har_features=true`).

Running only `timexer_m1` vs `timexer_m1_lowrank_L60` therefore conflated the head family (unanchored direct linear quantile head vs GJR-anchored `LowRankResidualMoEHead`) with the non-residual Sprint 4.9/4.10 upgrades. Additionally, unconditional `allow_epoch0_checkpoint=True` allowed an unanchored randomly initialized linear head to freeze at Epoch 0 if Epoch 1 drifted, whereas anchor-initialized residual heads (`htqf_residual`, `iqf_resmoe`, `lowrank_resmoe`) rely on Epoch 0 representing `q_anchor`.

## Decision
Implemented three file-isolated DAG tasks across two waves on `feat/phase2-timexer` while keeping `configs/model/timexer_qr.yaml` completely untouched:

1. **Direct-Head HAR Parity & Head-Type Default (`t1-direct-head-har-parity`, `src/models/timexer_qr.py`, `tests/test_sprint411_timexer_m1_1_head_smoke.py`):**
   - Changed `TimeXerQR.__init__` signature from `use_har_features: bool = True` to `use_har_features: bool | None = None`, resolving `(head_type != "linear")` when `None` (`False` for `"linear"`, `True` for `"htqf_residual"`, `"iqf_resmoe"`, `"lowrank_resmoe"`). Existing `TimeXerQR(mode="M1", head_type="linear")` callers preserve bit-identical architecture and exact parameter counts (`258,390` default kwargs; `264,404` Sprint 4.7 config at `L=96`).
   - Added optional compact zero-bias HAR residual projection `self.linear_har_proj` (`Linear(d_har, 32, bias=False) -> GELU -> Linear(32, head_horizon * n_quantiles, bias=False)`, final weight `normal_(0.0, 1e-3)`) created strictly when `head_type == "linear"` and `use_har_features=True`, with `_prepare_linear_har_input` sanitization (`nan_to_num` + `clamp(-10, 10)` and zero tensor fallback when `har_features is None`), wired for both `direct` (`timexer_m1_1_har`: `267,469` params vs `timexer_m1_1`: `262,157` params) and `recursive` decoding.

2. **Model Config & Matrix Registration (`t2-m1-1-config-and-matrix-specs`, `configs/model/timexer_qr_m1_1.yaml`, `scripts/run_stage1_matrix.py`, `tests/test_indexed_text_and_matrix_smoke.py`):**
   - Created `configs/model/timexer_qr_m1_1.yaml` matching `timexer_qr_lowrank.yaml` across backbone, exogenous encoder (`exo_embed_mode: tide_gate`, `use_market_gate: true`, `exo_use_variate_emb: true`, `tide_rank: 8`, `macro_exo_dim: 7`, `market_gate_temp: 1.0`), `use_destat_conditioning: true`, `use_horizon_scale_head: false`, and `crps_norm` loss (`delta: 0.001`, `lambda_cross: 0.05`, `scale_cross_by_delta_tau: true`, `tail_weight: 0.0`, `sigma_floor: 1.0e-4`, `use_huber: true`), paired with direct linear quantile head (`head_type: linear`, `decoding_mode: direct`, `monotonicity_mode: chernozhukov`, `chernozhukov_sort_eval_only: true`, `use_har_features: false`).
   - Registered `timexer_m1_1` and `timexer_m1_1_har` under `suite="ablations"` (`25` ablation specs total; `25 * 3 * 5 = 375` ablation matrix jobs) at unified `L=60, P=10, S=5`, `train.val_metric=crps_norm`, `train.calibration.score_scale_mode=sigma`, `train.calibration.tail_mode=proportional`, plus aliases `MODEL_ALIASES["timexer_m1.1"] = "timexer_m1_1"`, `MODEL_ALIASES["timexer_m1.1_har"] = "timexer_m1_1_har"`, and `MODEL_ALIASES["timexer_qr_m1_1"] = "timexer_m1_1"`.

3. **Training Wiring & Smart Epoch-0 Checkpoint Guard (`t3-epoch0-guard-wiring-and-smoke`, `src/training/train.py`, `tests/test_sprint411_wiring_and_capped_run_smoke.py`):**
   - Recognized `"timexer_qr_m1_1"` in `_resolve_model_spec` and passed tri-state `use_har_features: bool | None` in `build_model` so omitted config keys defer to `TimeXerQR.__init__`'s head-type default.
   - Restricted the automatic `allow_epoch0_checkpoint` default in `run_stage1_training` (`when cfg.train.allow_epoch0_checkpoint` is omitted) to anchor-initialized residual heads (`isinstance(model, TimeXerQR) and model.head_type in ("htqf_residual", "iqf_resmoe", "lowrank_resmoe")`), defaulting to `False` for direct/linear heads and baselines (`timexer_m1_1`, `itransformer_qr`, `patchtst_qr`, `dlinear_qr`) while always logging `epoch_0_val1_crps` and `epoch_0_val1_crps_norm` telemetry and honoring explicit overrides.

## Grounding
- `[models/TSmodels/TimeXer.pdf | pp. 4-6 | Eqs. (2)-(3), (8)]`: Patch-level + global token TimeXer encoder and direct linear quantile projection.
- `[models/evaluation/Chernozhukov_2010_Noncrossing_correct.pdf | pp. 1, 3]`: Eval-only monotone rearrangement preserving non-crossing penalties (`lambda_cross=0.05`) during training.
- `[ADR-011 | docs/adr/ADR-011-unblock-stage1-gradients-lowrank-head-and-sigma-cqr.md]`: Parity baseline (`LowRankResidualMoEHead`, `crps_norm`, stationary 16D HAR log-ratios, TiDE+MASTER exogenous encoder, `sigma`-scaled proportional CQR).

## Rejected Alternatives
- **Modifying `configs/model/timexer_qr.yaml` directly:** Rejected to preserve `timexer_m1` / `timexer_m3` / `Table 5.1` / `Table 5.2` legacy controls for a clean 4-way ablation.
- **Keeping `use_har_features: bool = True` default in `TimeXerQR.__init__`:** Rejected because instantiating `TimeXerQR(head_type="linear")` in existing legacy callers/tests would allocate extra `linear_har_proj` parameters and fail unused-parameter checks when `har_features` is omitted.
- **Allowing automatic Epoch-0 checkpointing on unanchored linear heads:** Rejected because an untrained random Epoch-0 linear projection has no meaningful economic prior and must train (`best_epoch >= 1`) unless explicitly overridden.

## Verification Results
- `ruff`: `uv run ruff check src/models/timexer_qr.py src/training/train.py scripts/run_stage1_matrix.py tests/test_sprint411_timexer_m1_1_head_smoke.py tests/test_sprint411_wiring_and_capped_run_smoke.py tests/test_indexed_text_and_matrix_smoke.py` -> `All checks passed!`
- `mypy`: `uv run mypy --ignore-missing-imports src/models/timexer_qr.py src/training/train.py scripts/run_stage1_matrix.py` -> `Success: no issues found in 3 source files`
- `full-pytest`: `uv run pytest -q --tb=short` -> `373 passed, 76 warnings in 183.61s` (`+8` new Sprint 4.11 unit & synthetic capped-run tests, `0` failures)
- `capped-cli-smoke`: `uv run python -m src.training.train data=fnspid_stage1 model=timexer_qr_m1_1 model.mode=M1 data.lookback_T=60 data.patch_len=10 data.patch_stride=5 model.patch_len=10 model.patch_stride=5 train.val_metric=crps_norm train.calibration.score_scale_mode=sigma train.calibration.tail_mode=proportional train.epochs=2 train.max_train_windows=64 ...` on synthetic panel cache -> `status="ok"`, `best_epoch=1.0`, `nan_detected=False`, `epoch_0_val1_crps=0.02868`, `epoch_0_val1_crps_norm=0.79072`, `grad_norm_backbone_step0=0.78143`, `cal_crps=0.01981`, `cal_wql=0.35040`, `cal_fz0=-2.59712`, `cal_fz0_clipped_rate=0.0`, `test_raw_crossing_rate=0.0`.

## Consequences
- Stage 1 Fast 1-Seed Gate (`seed=42`, folds `1-3`) now supports an exact 4-way **Direct vs Residual Comparison Matrix** on unified `L=60`, `crps_norm`, `TiDE+MASTER exo`, and `sigma`-scaled proportional CQR conditions:
  1. `timexer_m1_1` vs `timexer_m1_lowrank_L60_no_har` (pure head effect without HAR)
  2. `timexer_m1_1_har` vs `timexer_m1_lowrank_L60` (pure head effect with stationary HAR)
  3. `timexer_m1` vs `timexer_m1_1` (net effect of Sprint 4.9/4.10 non-residual upgrades on direct head)
  4. All neural models vs `gjr_garch_frozen` & rolling `gjr_garch`
