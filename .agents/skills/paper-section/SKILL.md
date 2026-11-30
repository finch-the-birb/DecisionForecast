---
name: paper-section
description: Draft or revise one isolated scientific paper section under strict evidence grounding, notation parity, and anti-AI-slop rules.
---

# `/paper-section`

Follow these 5 steps sequentially for your assigned `section_id` in `docs/paper-plan.json`:

1. **Scope & Contract Check:**
   - Read only your task entry, `notation_table`, and your section's slice of `claim_matrix` from `docs/paper-plan.json`.
   - Never read the entire manuscript if other sections are outside your scope.
   - Never edit files outside `allowed_paths` or inside `forbidden_paths` (`src/`, `tests/`, `configs/`, `pyproject.toml`, `docs/STATE.md`, `docs/PAPER_STATE.md`).

2. **Evidence Grounding (`11-evidence-grounding`):**
   - Load `.agent/skills/11-evidence-grounding/SKILL.md`.
   - Verify all literature citations and page/equation details via `pdf-rag` MCP (`search_papers`, `read_paper_page`).
   - Verify all experimental numbers, baselines, and ablations from actual eval outputs / MLflow runs; never invent or round metrics by memory.

3. **Drafting (`12-scientific-prose` + `13-figures-and-math`):**
   - Load `.agent/skills/12-scientific-prose/SKILL.md` (apply the Anti-LLM Discourse Filter and `notation_table` strictly).
   - Load `.agent/skills/13-figures-and-math/SKILL.md` when authoring equations, tables, or diagram specifications.

4. **Local Self-Audit (`14-reviewer-gate`):**
   - Load `.agent/skills/14-reviewer-gate/SKILL.md` and run the 5-point `reviewer-checklist.md` against your section draft. Fix every ungrounded claim, symbol mismatch, or AI-prose cliché before finishing.

5. **Report & Atomic Commit:**
   - Write your concise report to `docs/reports/paper-sprint-<N>/section-<section_id>.md` (claims covered, `% [source: ...]` provenance list, self-audit result).
   - Create an atomic Conventional Commit (`docs(paper): ...`) following `.agent/skills/04-governance-adr/references/git-protocol.md`.
