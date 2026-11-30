# Paper State — DecisionForecast Manuscript

**Updated:** 2026-12-01  
**Scope:** Scientific manuscript authoring contour (isolated from `src/` coding contour `docs/STATE.md`).  
**Specification:** `docs/PAPER_PIPELINE_SPEC.md` | **ADR:** `docs/adr/ADR-001-paper-pipeline-setup.md`

## 1. Writing Infrastructure Status
- **Workflows:** `/paper-orchestrator` and `/paper-section` active in `.agent/workflows/`.
- **Skills:** `.agent/skills/10-paper-orchestration` through `14-reviewer-gate` deployed with lazy-loaded `references/`.
- **Evidence Sources:**
  - Literature: local `Articles/` indexed in `.cache/papers_fts.db` via `pdf-rag` MCP (104 papers).
  - Code parity: `src/models/`, `src/data/`, `src/evaluation/`, `src/explain/`.
  - Empirical metrics: `outputs/mlruns` and saved evaluation artifacts.

## 2. Manuscript & Supervisor Deliverables Status
- `Articles/text/Отчет_для_научного_руководителя_абляции_и_библиография.md`: Synced to Linux workspace & audited via `14-reviewer-gate` (2026-12-01) — compact supervisor brief covering v1 vs v2 status, Stage 1/2 problem framing, novelty-to-ablation map, dry ablation matrices, and 26 verified refs.
- `Articles/text/Выводы_теорем_Stage2_математическое_обоснование.md`: Synced to Linux workspace & audited via `14-reviewer-gate` (2026-12-01) — compact Stage 2 mathematical proofs (Theorems 1–2, Charbonnier Lemma, Corollaries 1–3).
- Audit Report: `docs/reports/supervisor-report-audit-2026-12-01.md`.
- `paper/main.tex`, `paper/sections/`, `paper/refs.bib`: Not initialized yet (pending Paper Sprint 1 outline & format confirmation).
- `paper/figures/`: Existing reference diagrams available in `Articles/figures/` (do not modify directly).

## 3. Hard Guardrails
- Never edit `src/`, `tests/`, `configs/`, `pyproject.toml`, or `docs/STATE.md` inside `/paper-section`.
- Never invent metrics or citations; tag every table/number with `% [source: ...]`.
- Apply the Anti-LLM Discourse Filter (`12-scientific-prose/references/anti-ai-slop.md`) and 5-point `14-reviewer-gate`.
- Keep `docs/PAPER_STATE.md` strictly `<= 150` lines.

## 4. Backlog
- [ ] Run Paper Sprint 1 (`/paper-orchestrator` Mode A) to confirm target venue/format (LaTeX vs Markdown), freeze `notation_table` + `claim_matrix` in `docs/paper-plan.json`, and slice initial sections.
