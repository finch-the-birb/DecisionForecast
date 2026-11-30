# Project State — DecisionForecast

**Updated:** 2026-11-30  
**Scope:** Multimodal financial long-term time-series forecasting (LTSF, horizon `H=7`) on FNSPID (`uv`, Python >= 3.11, PyTorch, Hydra, MLflow).  
**Active ADR:** `docs/adr/ADR-000-pipeline-setup.md`

## 1. Infrastructure & Tooling Status
- **Agentic Pipeline:** Initialized (`.agentignore`, `.agent/rules/core-constraints.md`, `.agent/workflows/`, `.agent/skills/00..04`).
- **Literature Grounding MCP:** `scripts/pdf_rag_mcp.py` (PyMuPDF + SQLite FTS5 over `Articles/`). Pending Antigravity `mcp_config.json` registration and initial `--reindex`.
- **Static Checks & Tests:** `pytest` installed in `.venv`; `ruff` / `mypy` run via `uv run --with` or added when explicitly approved.

## 2. Module Inventory (`src/`)
- `src/data/`: `dataset.py`, `collate.py`, `walk_forward.py`, `selective_norm.py`, `selected_pipeline.py`, `embeddings.py`, `text_series.py`, `text_compact.py`, `paths.py`.
- `src/features/`: `technical.py`, `selection.py`.
- `src/models/`: `timexer_backbone.py`, `timexer_plain.py`, `timexer_c0.py`, `timexer_c1.py`, `timexer_c1_compact.py`, `timexer_dual.py`, `timexer_hierarchical.py`, `timexer_hierarchical_mlp.py`, `timexer_factored.py`, `timexer_inverted.py`, `timexer_late_fusion.py`, `timexer_selected.py`, `timexer_b.py`, `timexl_a.py`, `timexl_integration.py`, `dlinear.py`, `fft_patch.py`, `fusion.py`, `head.py`, `heads.py`, `losses.py`, `outputs.py`, `prototypes.py`, `ablate.py`.
- `src/training/`: `train.py` (entry point also in `src/train.py`).
- `src/evaluation/`: `metrics.py`, `conformal.py`, `garch_baseline.py`, `ablation.py`, `plot_inference.py`.
- `src/explain/`: `bank.py`, `faithfulness.py`, `h3.py`, `projection.py`.
- `src/utils/`: `device.py`, `seed.py`, `mlflow_helpers.py`.
- `tests/`: 19 test modules covering causal features, conformal ACI, dataset protocol, metrics, normalization, text pipelines, and walk-forward splits.

## 3. Hard Guardrails
- No full training locally; local checks use unit tests or 1-batch synthetic smoke tests (`batch_size=2`, `num_workers=0`).
- Never read PDFs, `data/`, `*.parquet`, `*.csv`, or checkpoints directly; use `pdf-rag` MCP.
- Keep `docs/STATE.md` strictly `<= 150` lines.

## 4. Backlog
- [ ] Connect `pdf-rag` in `~/.gemini/config/mcp_config.json` and build initial `.cache/papers_fts.db` via `--reindex`.
- [ ] Run Sprint 1 `/sprint-orchestrator` (Mode A) to audit target modeling/evaluation objectives and slice tasks.
