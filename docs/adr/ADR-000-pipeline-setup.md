# ADR-000: Agentic Development Pipeline Setup (Antigravity + Neon)

- **Date:** 2026-11-30
- **Status:** Accepted
- **Sprint:** Sprint 0

## Context
`DecisionForecast` is an active PyTorch LTSF research repository with a large local PDF library (`Articles/`), FNSPID datasets, and multiple model variants in `src/models/`. Loading raw PDFs, datasets, verbose test logs, or monolithic agent instructions directly into context exhausts harness memory and risks hallucinated equations or cross-worker file conflicts.

## Decision
Deploy a lightweight, progressive-disclosure development infrastructure per `PIPELINE_SPEC.md`:
1. **Memory & Context Protection:** Added `.agentignore` (anchoring `/data/` so `src/data/` remains indexed) and `.agent/rules/core-constraints.md` enforcing MCP-only paper access, truncated CLI output, synthetic 1-batch dry runs, and lazy skill loading.
2. **Hierarchical Skill Tree (`.agent/skills/`):** Created 5 domain nodes (`00-orchestration`, `01-literature-grounding`, `02-ml-architecture`, `03-verification-gate`, `04-governance-adr`) with YAML frontmatter and isolated `references/` files.
3. **Neon Workflows (`.agent/workflows/`):** Added `/sprint-orchestrator` (Plan & Split / Merge & Handoff) and `/worker-task` (5-step isolated execution).
4. **Local PDF RAG MCP (`scripts/pdf_rag_mcp.py`):** Built a PEP 723 standalone stdio MCP server using `PyMuPDF` + `SQLite FTS5` (BM25) with a ~1500-token (`6000`-char) search output cap, avoiding in-RAM vector DBs or neural embedders.
5. **Governance (`docs/`):** Initialized `docs/STATE.md`, `docs/NEXT_STEP.md`, `docs/adr/`, and `docs/reports/`.

## Grounding
- Specification: `PIPELINE_SPEC.md` (sections 1–8).
- Existing workspace rules preserved untouched: `.agent/rules/quota-guardrails.md`.

## Rejected Alternatives
- **In-memory dense vector RAG (FAISS / sentence-transformers):** Rejected because loading neural embedding models in RAM alongside IDE/PyTorch workflows wastes memory and adds startup latency.
- **Monolithic single-file agent prompt:** Rejected because preloading all architecture, git, and testing specs consumes context window on every turn.

## Verification Results
- Existing `src/`, `tests/`, `configs/`, `pyproject.toml`, and `.agent/rules/quota-guardrails.md` left completely unmodified.
- All `SKILL.md` YAML frontmatter validated; `scripts/pdf_rag_mcp.py` linted with `ruff`.

## Consequences
- Every future sprint coordinates parallel Neon workers cleanly via `docs/sprint-plan.json` and closes with a grounded ADR and self-contained `docs/NEXT_STEP.md` handoff.
- The user must add the `pdf-rag` entry to `~/.gemini/config/mcp_config.json` and optionally pre-build `.cache/papers_fts.db` with `uv run scripts/pdf_rag_mcp.py --reindex`.
