"""Deterministic summary.json envelope writer for remote and local runs."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

VALID_STATUSES: frozenset[str] = frozenset({"ok", "failed", "oom"})
ScalarMetric = float | int | bool | None


def resolve_git_sha(repo_root: Path | None = None) -> str:
    """Return 12-char HEAD git commit SHA, or ``'unknown'`` if git is unavailable."""
    cwd = Path(repo_root) if repo_root is not None else None
    if cwd is not None and not cwd.exists():
        return "unknown"
    try:
        res = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=cwd, capture_output=True, text=True, check=False, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = res.stdout.strip()
    return sha if (res.returncode == 0 and sha) else "unknown"


def _coerce_scalar_metric(key: str, raw_value: Any) -> ScalarMetric:
    if isinstance(raw_value, torch.Tensor):
        if raw_value.ndim != 0:
            raise ValueError(f"Metric {key!r} must be a 0D scalar tensor, got shape {tuple(raw_value.shape)}")
        val: Any = raw_value.detach().cpu().item()
    elif isinstance(raw_value, np.ndarray):
        if raw_value.ndim != 0:
            raise ValueError(f"Metric {key!r} must be a 0D scalar array, got shape {raw_value.shape}")
        val = raw_value.item()
    elif isinstance(raw_value, np.generic):
        val = raw_value.item()
    else:
        val = raw_value
    if val is None or isinstance(val, bool):
        return val if val is None else bool(val)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return float(val)
    raise TypeError(f"Metric {key!r} has unsupported non-scalar type {type(raw_value).__name__}")


def sanitize_flat_metrics(metrics: Mapping[str, Any]) -> tuple[dict[str, ScalarMetric], bool]:
    """Coerce 0D torch/numpy scalars to RFC-8259 JSON primitives and flag NaN/Inf."""
    clean: dict[str, ScalarMetric] = {}
    has_non_finite = False
    for raw_key in sorted(metrics.keys(), key=str):
        key = str(raw_key)
        coerced = _coerce_scalar_metric(key, metrics[raw_key])
        if isinstance(coerced, float) and not math.isfinite(coerced):
            has_non_finite, clean[key] = True, None
        else:
            clean[key] = coerced
    return clean, has_non_finite


def classify_exception_status(exc: BaseException) -> str:
    """Classify an exception into ``'oom'`` or ``'failed'`` for run summaries."""
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        return "oom"
    for owner in (torch.cuda, torch):
        if (oom_cls := getattr(owner, "OutOfMemoryError", None)) is not None and isinstance(exc, oom_cls):
            return "oom"
    return "failed"


def write_run_summary(
    run_id: str, metrics: Mapping[str, Any], *, status: str = "ok", nan_detected: bool = False,
    git_sha: str | None = None, runs_dir: Path | str = Path("artifacts/runs"),
    extra_fields: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write ``runs_dir / run_id / 'summary.json'``."""
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a string")
    clean_id = run_id.strip()
    if not clean_id or "/" in clean_id or "\\" in clean_id or clean_id in {".", ".."}:
        raise ValueError(f"Invalid run_id {run_id!r}")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {sorted(VALID_STATUSES)}")
    resolved_sha = git_sha.strip() if (isinstance(git_sha, str) and git_sha.strip()) else resolve_git_sha()
    clean_metrics, has_nf = sanitize_flat_metrics(metrics)
    payload: dict[str, Any] = {
        "run_id": clean_id,
        "git_sha": resolved_sha,
        "status": status,
        "nan_detected": bool(nan_detected or has_nf),
        "metrics": clean_metrics,
    }
    if extra_fields:
        for k, v in extra_fields.items():
            payload[str(k)] = v
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"

    run_dir = Path(runs_dir) / clean_id
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "summary.json"
    fd, tmp_name = tempfile.mkstemp(prefix=".summary-", suffix=".tmp", dir=run_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
