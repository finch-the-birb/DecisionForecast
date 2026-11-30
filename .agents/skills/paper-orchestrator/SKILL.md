---
name: paper-orchestrator
description: Manage a scientific paper writing sprint in Plan & Split or Merge & Reviewer Gate mode for Neon parallel workers.
---

# `/paper-orchestrator`

Load `.agent/skills/10-paper-orchestration/SKILL.md` first. Select **Mode A** (start of paper sprint) or **Mode B** (end of paper sprint) based on the user's request and `docs/PAPER_STATE.md` / `docs/paper-plan.json`.

---

## Mode A: Plan & Split (Writing Sprint Start)

1. **Audit:**
   - Read `docs/PAPER_STATE.md` and `docs/PAPER_NEXT_STEP.md`.
   - Verify available evidence sources (saved evaluation JSONs, `outputs/mlruns` summaries, `src/models/` signatures, and `pdf-rag` MCP availability). Never read raw PDFs or datasets directly.

2. **Freeze Contracts (`docs/paper-plan.json`):**
   - Load `.agent/skills/10-paper-orchestration/references/section-dag.md` and `references/claim-matrix.md`.
   - Freeze `notation_table` (synchronized with `src/models/`) and `claim_matrix` (mapping each quantitative/scientific claim to a verified source and target section).
   - Slice the sprint into **2–4 independent section tasks** (e.g., `01_intro`, `02_related_work`, `03_methodology`, `04_experiments`, `05_discussion`).
   - Enforce disjoint `allowed_paths` (one section file per worker, e.g., `paper/sections/03_methodology.tex` or `.md`) and strict `forbidden_paths` (always include `src/`, `tests/`, `configs/`, `pyproject.toml`, `docs/STATE.md`, `docs/PAPER_STATE.md`, and other workers' section files).

3. **Dispatch Section Workers (In-Chat Subagents):**
   - For section tasks with no unmet `depends_on` in `docs/paper-plan.json`, launch parallel subagents directly in this conversation using `invoke_subagent`:
     - `TypeName`: `"self"` (so workers inherit write, terminal, and `pdf-rag` MCP tools).
     - `Workspace`: `"share"` (isolated working copy sharing git storage, or `"branch"` if full clone isolation is needed).
     - `Role`: concise role name including `section_id` (e.g., `Paper Worker <section_id>`).
     - `Prompt`: self-contained task prompt instructing the worker to follow `.agents/skills/paper-section/SKILL.md` for its `section_id`, respect `allowed_paths`/`forbidden_paths`, run the self-audit (`14-reviewer-gate`), and report back its branch/commit and provenance summary.
   - Stop calling tools after launching a batch and wait for subagent notifications; when a dependency finishes, launch the next unblocked sections.
   - *(Fallback: only output copy-paste prompts for external sessions if the user explicitly asks for manual dispatch.)*

---

## Mode B: Merge & Reviewer Gate (Writing Sprint End)

1. **Collect & Cross-Check Sections:**
   - Collect worker branches/drafts and reports from `docs/reports/paper-sprint-<N>/`.
   - Confirm zero edits inside `forbidden_paths` (`src/`, `tests/`, `configs/`, `docs/STATE.md`).

2. **Adversarial Reviewer Gate (`14-reviewer-gate`):**
   - Load `.agent/skills/14-reviewer-gate/SKILL.md` and `references/reviewer-checklist.md`.
   - Audit every changed section across all 5 gates: Claim→Number traceability, BibTeX/`pdf-rag` citation accuracy, Notation parity with `src/models/`, LaTeX/Markdown build cleanliness, and Anti-LLM Discourse Filter (`12-scientific-prose`).

3. **Update Writing State & Handoff:**
   - Update `docs/PAPER_STATE.md` (strictly `<= 150` lines).
   - Optionally log major manuscript structure/claim decisions in `docs/adr/`.
   - Generate `docs/PAPER_NEXT_STEP.md` and echo its final handoff block (done, remaining sections/experiments delta, and ready-to-copy prompt for Paper Sprint `N+1`).
