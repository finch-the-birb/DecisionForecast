"""Smoke tests for src.utils.run_summary and scripts.compare_runs compatibility."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.compare_runs import build_markdown_table, load_run_summary
from src.utils.run_summary import (
    VALID_STATUSES,
    classify_exception_status,
    resolve_git_sha,
    sanitize_flat_metrics,
    write_run_summary,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_json_non_finite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")


def test_valid_statuses_constant() -> None:
    assert VALID_STATUSES == frozenset({"ok", "failed", "oom"})


def test_resolve_git_sha_repo_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sha = resolve_git_sha(REPO_ROOT)
    assert re.fullmatch(r"[0-9a-f]{12,}", sha) is not None

    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    assert resolve_git_sha(non_git) == "unknown"
    assert resolve_git_sha(tmp_path / "does_not_exist") == "unknown"

    def _raise_os_error(*args: object, **kwargs: object) -> object:
        raise OSError("git missing")

    monkeypatch.setattr(subprocess, "run", _raise_os_error)
    assert resolve_git_sha(REPO_ROOT) == "unknown"


def test_sanitize_flat_metrics_coerces_scalars_and_flags_non_finite() -> None:
    raw = {
        "loss": torch.tensor(0.25, dtype=torch.float32, requires_grad=True),
        "step": torch.tensor(10, dtype=torch.int64),
        "flag_torch": torch.tensor(True),
        "np_scalar": np.float64(1.5),
        "np_0d": np.array(2.5),
        "np_int": np.int64(4),
        "np_bool": np.bool_(False),
        "py_none": None,
        "nan_val": torch.tensor(float("nan")),
        "inf_val": np.float32("inf"),
        "ninf_val": float("-inf"),
    }
    clean, has_non_finite = sanitize_flat_metrics(raw)

    assert has_non_finite is True
    assert type(clean["loss"]) is float and clean["loss"] == pytest.approx(0.25)
    assert type(clean["step"]) is int and clean["step"] == 10
    assert type(clean["flag_torch"]) is bool and clean["flag_torch"] is True
    assert type(clean["np_scalar"]) is float and clean["np_scalar"] == pytest.approx(1.5)
    assert type(clean["np_0d"]) is float and clean["np_0d"] == pytest.approx(2.5)
    assert type(clean["np_int"]) is int and clean["np_int"] == 4
    assert type(clean["np_bool"]) is bool and clean["np_bool"] is False
    assert clean["py_none"] is None
    assert clean["nan_val"] is None
    assert clean["inf_val"] is None
    assert clean["ninf_val"] is None

    serialized = json.dumps(clean, allow_nan=False)
    assert json.loads(serialized, parse_constant=_reject_json_non_finite) == clean

    with pytest.raises(ValueError, match="0D scalar"):
        sanitize_flat_metrics({"bad": torch.tensor([1.0, 2.0])})
    with pytest.raises(ValueError, match="0D scalar"):
        sanitize_flat_metrics({"bad": np.array([1.0, 2.0])})
    with pytest.raises(TypeError, match="unsupported non-scalar"):
        sanitize_flat_metrics({"bad": "not_a_number"})


def test_classify_exception_status() -> None:
    assert classify_exception_status(MemoryError("host ram exhausted")) == "oom"
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None:
        assert classify_exception_status(cuda_oom("CUDA out of memory")) == "oom"
    assert classify_exception_status(RuntimeError("CUDA error: Out Of Memory")) == "oom"
    assert classify_exception_status(RuntimeError("shape mismatch")) == "failed"
    assert classify_exception_status(ValueError("invalid arg")) == "failed"


def test_write_run_summary_and_compare_runs_integration(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"

    ok_path = write_run_summary(
        "run_01_ok",
        {"mse": torch.tensor(0.123), "mae": np.float32(0.456), "epochs": np.int64(2)},
        status="ok",
        git_sha="abc123def456",
        runs_dir=runs_dir,
    )
    nan_explicit_path = write_run_summary(
        "run_02_nan_flag",
        {"mse": 0.25},
        status="ok",
        nan_detected=True,
        git_sha="abc123def456",
        runs_dir=runs_dir,
    )
    nan_metric_path = write_run_summary(
        "run_03_nan_metric",
        {"mse": float("nan"), "mae": float("inf")},
        status="ok",
        nan_detected=False,
        git_sha="abc123def456",
        runs_dir=runs_dir,
    )
    oom_path = write_run_summary(
        "run_04_oom",
        {},
        status="oom",
        git_sha="abc123def456",
        runs_dir=runs_dir,
    )
    failed_path = write_run_summary(
        "run_05_failed",
        {"epochs": 1},
        status="failed",
        git_sha="abc123def456",
        runs_dir=runs_dir,
    )

    for path in (ok_path, nan_explicit_path, nan_metric_path, oom_path, failed_path):
        assert path.is_file()
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_non_finite)
        assert set(payload.keys()) == {"run_id", "git_sha", "status", "nan_detected", "metrics"}
        assert list(path.parent.glob("*.tmp")) == []

    # Overwrite cleanly without leftover temp files
    write_run_summary(
        "run_01_ok",
        {"mse": 0.111, "mae": 0.444, "epochs": 3},
        status="ok",
        git_sha="abc123def456",
        runs_dir=runs_dir,
    )
    assert list(ok_path.parent.glob("*.tmp")) == []

    s_ok = load_run_summary(ok_path)
    s_nan_flag = load_run_summary(nan_explicit_path)
    s_nan_metric = load_run_summary(nan_metric_path)
    s_oom = load_run_summary(oom_path)
    s_failed = load_run_summary(failed_path)

    assert s_ok.status_label == "OK"
    assert s_ok.metrics["mse"] == pytest.approx(0.111)
    assert s_nan_flag.status_label == "INVALID (nan)"
    assert s_nan_metric.status_label == "INVALID (nan)"
    assert s_oom.status_label == "OOM"
    assert s_failed.status_label == "FAILED"

    table = build_markdown_table([s_ok, s_nan_flag, s_nan_metric, s_oom, s_failed])
    assert "| run_id | git_sha | status | epochs | mae | mse |" in table
    assert "| run_01_ok | abc123def456 | OK | 3 | 0.444 | 0.111 |" in table
    assert "| run_02_nan_flag | abc123def456 | INVALID (nan) | — | — | 0.25 |" in table
    assert "| run_03_nan_metric | abc123def456 | INVALID (nan) | — | — | — |" in table
    assert "| run_04_oom | abc123def456 | OOM | — | — | — |" in table
    assert "| run_05_failed | abc123def456 | FAILED | 1 | — | — |" in table


def test_write_run_summary_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_id"):
        write_run_summary("", {}, runs_dir=tmp_path)
    with pytest.raises(ValueError, match="run_id"):
        write_run_summary("  ", {}, runs_dir=tmp_path)
    with pytest.raises(ValueError, match="run_id"):
        write_run_summary("a/b", {}, runs_dir=tmp_path)
    with pytest.raises(ValueError, match="status"):
        write_run_summary("valid_run", {}, status="running", runs_dir=tmp_path)
