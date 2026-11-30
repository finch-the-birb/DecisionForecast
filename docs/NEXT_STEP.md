# Next Step — Sprint 1 Handoff

**Updated:** 2026-11-30  
**Completed Sprint:** Sprint 0 (Agentic Pipeline Infrastructure Setup)  
**Related ADR:** `docs/adr/ADR-000-pipeline-setup.md`

## 1. Completed in Sprint 0
- `.agentignore` and `.agent/rules/core-constraints.md` (context hygiene, no direct heavy-file reads, Karpathy summary, lazy skill loading).
- `.agent/workflows/`: `/sprint-orchestrator` (Plan & Split / Merge & Handoff) and `/worker-task`.
- `.agent/skills/`: 5 hierarchical lazy-loaded nodes (`00-orchestration` through `04-governance-adr`) with isolated `references/`.
- `scripts/pdf_rag_mcp.py`: standalone PEP 723 SQLite FTS5 + PyMuPDF MCP stdio server.
- `docs/`: initialized `STATE.md`, `NEXT_STEP.md`, `adr/ADR-000-pipeline-setup.md`, and `reports/`.

## 2. Remaining Backlog (Delta)
- [ ] Register `pdf-rag` in `~/.gemini/config/mcp_config.json` and run `uv run scripts/pdf_rag_mcp.py --reindex`.
- [ ] Define Sprint 1 scientific/engineering goal via `/sprint-orchestrator` (Mode A) and generate `docs/sprint-plan.json`.

## 3. Ready-to-Use Prompt for Next Iteration

> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 1**.
> 1. Read `docs/STATE.md` and `docs/NEXT_STEP.md`.
> 2. Run the baseline audit (`ruff`, `mypy`, and `uv run pytest -q --tb=short` or smoke subset).
> 3. Clarify Sprint 1 modeling/engineering requirements and ground equations against `Articles/` using the `pdf-rag` MCP server (`list_papers`, `search_papers`, `read_paper_page`).
> 4. Slice the work into 2–4 disjoint tasks in `docs/sprint-plan.json` with strict `allowed_paths`, `forbidden_paths`, and tensor `interface_contract`s, then output ready-to-launch Neon worker prompts.
