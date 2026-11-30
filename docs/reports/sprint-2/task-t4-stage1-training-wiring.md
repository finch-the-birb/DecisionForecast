# Sprint 2 Task `t4-stage1-training-wiring` Report

## Changes Made
1. **Stage 1 Training & Evaluation Wiring (`src/training/train.py`):**
   - Implemented `build_model(cfg)` supporting all 7 Stage 1 neural configs: `timexer_qr` (`M0`/`M1`/`M3`), `timexer_late`, `dlinear_qr`, `patchtst_qr`, `itransformer_qr`, `dlinear_qr_timemmd`, and `patchtst_qr_timemmd`, forwarding `cfg.model.quantiles`, `seq_len=cfg.data.lookback_T`, and `horizon=cfg.data.horizon`.
   - Implemented `build_text_encoder(cfg)` returning `GatedAttentionMILTextEncoder` for text-enabled multimodal models (`M3`, `timexer_late`, `*_timemmd`) when `cfg.data.text.enabled` is true, and `None` for unimodal models (`M0`, `M1`, `dlinear_qr`, `patchtst_qr`, `itransformer_qr`).
   - Implemented `build_stage1_loss(cfg)` forwarding `cfg.model.quantiles`, `loss.delta`, and `loss.lambda_cross` to `Stage1QuantileHuberLoss`, eliminating legacy P0 bugs (`model_variant` `NameError` and missing `quantiles` passthrough).
   - Implemented `train_stage1_epoch(...)` and `evaluate_stage1_panel(...)` consuming `SynchronizedPanelDataset` batches (`[B_dates, N, L, C]`, `is_tradable`) with optional `bag_embs`/`bag_mask`/`msg_count` or precomputed `x_text`, jointly training `text_encoder` + `model` with `valid_mask=is_tradable`, evaluating `WQL`/`CRPS`/`Winkler`/`L_FZ0` via `evaluate_stage1_scores` on Val-1, and wiring `calibrate_panel_asymmetric_cqr_aci` for Val-2 -> Test calibration in `run_stage1_training` / `run_training` / `main`.
2. **Hydra Configs:**
   - Added `configs/model/dlinear_qr.yaml`, `configs/model/patchtst_qr.yaml`, `configs/model/itransformer_qr.yaml`, `configs/model/timexer_late.yaml`, `configs/model/dlinear_qr_timemmd.yaml`, and `configs/model/patchtst_qr_timemmd.yaml` aligned with `configs/model/timexer_qr.yaml` (`horizon: 10`, `Q=15` quantiles, `quantile_huber`, `chernozhukov_sort_eval_only: true`).
   - Updated `configs/train/default.yaml` for Stage 1 (`val_metric: wql`, removed `proto:` block, added `calibration: {alpha: 0.10, gamma: 0.005, window_size: 250}`).
3. **Smoke Tests (`tests/test_stage1_train_wiring_smoke.py`):**
   - Verified Hydra composition of all 7 Stage 1 neural model configs with `data=fnspid_stage1`, `build_model`, `build_text_encoder`, `build_stage1_loss`, `timexer_qr` mode/quantile overrides, precomputed `x_text` path, and synthetic 1-epoch / 2-batch (`batch_size=2, N=4, L=96, H=10, Q=15`, `num_workers=0`) `train_stage1_epoch -> evaluate_stage1_panel (Val-1) -> calibrate_panel_asymmetric_cqr_aci (Val-2 -> Test)` end-to-end with zero `NaN/Inf`.

## Grounding Citations
- `AUDIT_REPORT_2026-11-21.md | Section R2 Node 4` (P0 `train.py` `model_variant` `NameError` and `quantiles` passthrough fix)
- `Articles/text/Драфт_отчета_v6.md | Section 3.3, 4.1, 4.3, 5.1` (Direct `H=10, Q=15` training, Val-1 selection, Val-2 calibration warmup, Test OOS evaluation)
- `Articles/text/Диплом_v2.md | Section 5.1.1-5.1.3` (4-stage split protocol and Stage 1 model matrix)

## Verification Commands & Exact Outputs
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/training/train.py tests/test_stage1_train_wiring_smoke.py | head -n 60` -> `All checks passed!`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/training/train.py | head -n 60` -> `Success: no issues found in 1 source file`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_stage1_train_wiring_smoke.py -q --tb=short` -> `16 passed in 5.53s`
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short` -> `136 passed, 34 warnings in 10.87s`
