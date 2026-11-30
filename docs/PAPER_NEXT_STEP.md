# Paper Next Step — Paper Sprint 1 Handoff

**Updated:** 2026-12-01  
**Completed Sprint:** Paper Sprint 0 (Isolated Writing Contour Setup)  
**Related ADR:** `docs/adr/ADR-001-paper-pipeline-setup.md`

## 1. Completed in Paper Sprint 0
- `.agent/workflows/paper-orchestrator.md` and `.agent/workflows/paper-section.md`.
- `.agent/skills/10..14-*` lazy-loaded writing skill tree with isolated `references/` (section DAG, claim matrix, citation & MLflow evidence grounding, Anti-LLM filter per `arXiv:2604.03136`, notation sync, figures/math parity, and Reviewer #2 gate).
- `docs/PAPER_STATE.md`, `docs/PAPER_NEXT_STEP.md`, and `docs/adr/ADR-001-paper-pipeline-setup.md`.

## 2. Remaining Backlog (Delta)
- [ ] Confirm target manuscript format (`paper/sections/*.tex` or `.md`) and venue template.
- [ ] Freeze initial `notation_table` (from `src/models/`) and `claim_matrix` (from `outputs/mlruns` / eval artifacts).
- [ ] Slice Paper Sprint 1 into 2–4 parallel section tasks in `docs/paper-plan.json`.

## 3. Ready-to-Use Prompt for Paper Sprint 1

> Run `/paper-orchestrator` in **Mode A (Plan & Split)** for **Paper Sprint 1**.
> 1. Read `docs/PAPER_STATE.md` and `docs/PAPER_NEXT_STEP.md`.
> 2. Inspect available evaluation metrics (`outputs/mlruns` / saved results) and `src/models/` signatures to freeze `notation_table` and `claim_matrix` in `docs/paper-plan.json`.
> 3. Verify key baseline papers via `pdf-rag` MCP (`list_papers`, `search_papers`, `read_paper_page`).
> 4. Slice the initial manuscript sections into 2–4 disjoint `/paper-section` tasks with strict `allowed_paths` and `forbidden_paths` (locking `src/`, `tests/`, `configs/`, `docs/STATE.md`), then output Neon worker launch prompts.
