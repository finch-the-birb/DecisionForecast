# ADR-001: Isolated Scientific Writing Pipeline Setup

- **Date:** 2026-12-01
- **Status:** Accepted
- **Sprint:** Paper Sprint 0

## Context
Authoring the `DecisionForecast` scientific manuscript in the same workflow/state space as `src/` development risks polluting code context, mixing code ADRs with draft feedback, and introducing ungrounded metrics or LLM-style prose clichés (`arXiv:2604.03136`).

## Decision
Deploy a strictly isolated writing contour following `docs/PAPER_PIPELINE_SPEC.md`:
1. **Separate Workflows & State:** `/paper-orchestrator` and `/paper-section` manage `docs/PAPER_STATE.md`, `docs/paper-plan.json`, `docs/PAPER_NEXT_STEP.md`, and `docs/reports/paper-sprint-<N>/` without touching `src/`, `tests/`, `configs/`, or `docs/STATE.md`.
2. **Lazy-Loaded Writing Skills (`10..14`):** Deployed `10-paper-orchestration`, `11-evidence-grounding`, `12-scientific-prose` (including an Anti-LLM Discourse Filter and `src/` notation table), `13-figures-and-math`, and `14-reviewer-gate`.
3. **Provenance Enforcement:** Every metric and claim must trace via `claim_matrix` and `% [source: ...]` comments to real `outputs/mlruns`/eval artifacts or `pdf-rag` MCP citations.

## Grounding
- Specification: `docs/PAPER_PIPELINE_SPEC.md`.
- Discourse analysis: `arXiv:2604.03136` (*StoryScope: Investigating idiosyncrasies in AI fiction*).

## Rejected Alternatives
- **Merging writing skills into `00..04`:** Rejected because code workers do not need LaTeX/prose rules in context, and paper workers must be hard-blocked from editing `src/`.

## Verification Results
- All 10 `.agent/skills/*/SKILL.md` files (`00..04` and `10..14`) passed YAML frontmatter validation (`name`, `description`).
- Zero changes to existing `src/`, `tests/`, `configs/`, `pyproject.toml`, or `docs/STATE.md`.

## Consequences
- Code sprints (`/sprint-orchestrator`) and manuscript sprints (`/paper-orchestrator`) can run independently in parallel or sequentially without context or file interference.
