"""Pytest configuration registering the Stage 1 smoke contract marker."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "smoke: fast synthetic Stage 1 contract and smoke tests")
