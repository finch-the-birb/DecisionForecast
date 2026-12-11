"""Smoke tests verifying Sprint 4.17 README.md overhaul and report sync links."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"


@pytest.mark.smoke
def test_readme_contains_required_figures_report_link_and_metrics() -> None:
    """Verify README.md has updated embeds, report link, 5-seed metrics, and no stale text."""
    assert README_PATH.exists(), f"Missing README.md at {README_PATH}"
    content = README_PATH.read_text(encoding="utf-8")

    required_snippets = [
        "docs/report/figures/fig1_framework_architecture.png",
        "docs/report/figures/fig2_benchmark_5seed_c300.png",
        "[Подробный отчёт и полные таблицы результатов → docs/report/Отчет_QR.md](docs/report/Отчет_QR.md)",
        "0.024727",
        "0.21225",
        "-2.31146",
    ]
    for snippet in required_snippets:
        assert snippet in content, f"Expected snippet missing from README.md: {snippet!r}"

    forbidden_stale_phrases = [
        "N = 61",
        "L = 96",
        "202 passing",
        "Quantile Huber Loss",
    ]
    for phrase in forbidden_stale_phrases:
        assert phrase not in content, f"Stale legacy phrase found in README.md: {phrase!r}"

    if "fnspid_stage1_clean300_ewma_full" in content:
        assert "+data.fold=" not in content, (
            "Use `data.fold=` (not `+data.fold=`) with `fnspid_stage1_clean300_ewma_full` "
            "because `fold` is already defined in that Hydra config."
        )
