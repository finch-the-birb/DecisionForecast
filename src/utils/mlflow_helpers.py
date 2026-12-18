from __future__ import annotations

from typing import Any

import mlflow  # type: ignore[import-untyped]
from omegaconf import DictConfig, OmegaConf


def _flatten(prefix: str, obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out.update(_flatten(f"{prefix}.{k}" if prefix else str(k), v))
        return out
    return {prefix: ",".join(str(v) for v in obj) if isinstance(obj, list) else obj}


def flatten_cfg(cfg: DictConfig) -> dict[str, Any]:
    container = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(container, dict)
    return _flatten("", container)


def log_cfg_params(cfg: DictConfig) -> None:
    for k, v in flatten_cfg(cfg).items():
        mlflow.log_param(k, v)
