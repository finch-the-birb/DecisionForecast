"""Composable Hydra CLI entrypoint for Stage 1 training and synthetic dry-run verification."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from src.training.builder import build_stage1_forecaster
from src.training.engine import (
    build_stage1_dataloaders,
    fit_stage1_forecaster,
    run_synthetic_dry_run,
)
from src.utils.seed import set_seed

log = logging.getLogger(__name__)
_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def execute_from_config(cfg: DictConfig) -> dict[str, float]:
    """Dispatch ``cfg`` to either synthetic 1-batch dry-run or full panel cache training."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    if bool(cfg.train.get("dry_run", False)):
        log.info("Running Stage 1 synthetic 1-batch dry-run: %s", cfg.experiment.name)
        return run_synthetic_dry_run(cfg)
    log.info("Running Stage 1 walk-forward fold training: %s", cfg.experiment.name)
    set_seed(int(cfg.train.get("seed", 42)))
    train_l, val1_l, val2_l, test_l, text_store, cache_meta = build_stage1_dataloaders(cfg)
    forecaster = build_stage1_forecaster(cfg, cache_meta=cache_meta)
    return fit_stage1_forecaster(cfg, forecaster, train_l, val1_l, val2_l, test_l, text_bag_store=text_store)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def _hydra_entry(cfg: DictConfig) -> None:
    execute_from_config(cfg)


def _compose_and_run_py314(argv: Sequence[str]) -> dict[str, float] | None:
    args = [str(a) for a in argv]
    if any(flag in ("-h", "--help", "--hydra-help") for flag in args):
        print("Usage: python -m src.training.cli [backbone=...] [fusion=...] [train.dry_run=true]")
        return None
    with hydra.initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        full_cfg = hydra.compose(config_name="config", overrides=args, return_hydra_config=True)
        with open_dict(full_cfg):
            full_cfg.hydra.runtime.output_dir = str(full_cfg.hydra.run.dir)
        HydraConfig.instance().set_config(full_cfg)
        with open_dict(full_cfg):
            del full_cfg["hydra"]
        return execute_from_config(full_cfg)


def main(cfg: DictConfig | None = None, argv: Sequence[str] | None = None) -> dict[str, float] | None:
    """Hydra entrypoint supporting direct ``DictConfig``, ``argv``, and Python 3.11-3.14 CLI."""
    if cfg is not None:
        return execute_from_config(cfg)
    if argv is not None or sys.version_info >= (3, 14):
        return _compose_and_run_py314(sys.argv[1:] if argv is None else argv)
    _hydra_entry()
    return None


if __name__ == "__main__":
    main()
