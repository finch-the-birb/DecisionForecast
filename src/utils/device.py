from __future__ import annotations

import logging

import torch

log = logging.getLogger(__name__)


def resolve_device(device_cfg: str) -> torch.device:
    requested = str(device_cfg).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("train.device=cuda but torch.cuda.is_available() is False")
    return device


def log_torch_device(device: torch.device, *, role: str = "train") -> None:
    log.info("%s device: %s (cuda=%s)", role, device, torch.cuda.is_available())
    if device.type != "cuda":
        log.warning("%s is on CPU — embeddings/train will not use the GPU", role)
        return
    idx = device.index if device.index is not None else 0
    cap = torch.cuda.get_device_capability(idx)
    log.info("GPU: %s (CUDA %s.%s)", torch.cuda.get_device_name(idx), cap[0], cap[1])


def log_cuda_memory(tag: str) -> None:
    if not torch.cuda.is_available():
        return
    alloc, res = torch.cuda.memory_allocated() / (1024**2), torch.cuda.memory_reserved() / (1024**2)
    log.info("%s CUDA mem allocated=%.1f MiB reserved=%.1f MiB", tag, alloc, res)
