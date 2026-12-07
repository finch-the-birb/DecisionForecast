"""CLI runner for Stage 1 causal econometric baselines (QR-Ridge, GJR-GARCH, CAViaR-AS)."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from src.training.econometric_runner import (
    ECONOMETRIC_MODELS,
    EconometricFitMode,
    EconometricModelName,
    run_stage1_econometric_fold,
)

log = logging.getLogger("run_stage1_econometric")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 econometric baseline on a fold-isolated panel cache."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(ECONOMETRIC_MODELS),
        help="Econometric baseline name.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("FNSPID_ROOT", "Data/FNSPID")),
        help="Root directory containing cache/stage1_panel_{ticker_set}_fold{fold}.npz.",
    )
    parser.add_argument(
        "--ticker-set",
        choices=("dev", "paper", "paper_clean", "paper_clean_300"),
        default="paper",
        help="Ticker universe cache key (default: paper).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Walk-forward fold ID in {1, 2, 3} (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for prediction .pt bundles and metrics.json.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier for <runs_dir>/<run_id>/summary.json.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("artifacts/runs"),
        help="Root directory for summary.json artifacts (default: artifacts/runs).",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=96,
        help="Lookback window length L (default: 96).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=10,
        help="Forecast horizon H (default: 10).",
    )
    parser.add_argument(
        "--embargo-bars",
        type=int,
        default=14,
        help="Embargo gap in trading bars between splits (default: 14).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Two-sided interval miscoverage level (default: 0.10).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.005,
        help="Online ACI step size (default: 0.005).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=250,
        help="Rolling conformal calibration window M (default: 250).",
    )
    parser.add_argument(
        "--l2-alpha",
        type=float,
        default=1e-2,
        help="L2 regularization strength for qr_ridge (default: 1e-2).",
    )
    parser.add_argument(
        "--qr-max-iter",
        type=int,
        default=100,
        help="Maximum L-BFGS-B iterations for qr_ridge (default: 100).",
    )
    parser.add_argument(
        "--min-history",
        type=int,
        default=120,
        help="Minimum history length before gjr_garch uses fallback (default: 120).",
    )
    parser.add_argument(
        "--max-history",
        type=int,
        default=None,
        help="Optional trailing history cap for gjr_garch/caviar_as (default: uncapped).",
    )
    parser.add_argument(
        "--refit-every",
        type=int,
        default=1,
        help="Refit cadence in evaluation steps for gjr_garch/caviar_as (default: 1).",
    )
    parser.add_argument(
        "--fit-mode",
        choices=("rolling", "frozen"),
        default="rolling",
        help="Parameter estimation protocol: rolling refit or frozen Train-only fit with causal filtering (default: rolling).",
    )
    parser.add_argument(
        "--max-train-windows",
        type=int,
        default=None,
        help="Optional cap on training windows for smoke testing.",
    )
    parser.add_argument(
        "--max-eval-windows",
        type=int,
        default=None,
        help="Optional cap on Val-2 and Test windows for smoke testing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    run_id = (
        str(args.run_id)
        if args.run_id is not None
        else f"{args.model}_{args.ticker_set}_fold{args.fold}"
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("outputs") / run_id
    )

    try:
        metrics = run_stage1_econometric_fold(
            cast(EconometricModelName, args.model),
            data_root=args.data_root,
            output_dir=output_dir,
            run_id=run_id,
            runs_dir=args.runs_dir,
            ticker_set=args.ticker_set,
            fold_id=int(args.fold),
            lookback=int(args.lookback),
            horizon=int(args.horizon),
            embargo_bars=int(args.embargo_bars),
            alpha=float(args.alpha),
            gamma=float(args.gamma),
            window_size=int(args.window_size),
            l2_alpha=float(l2_alpha_val) if (l2_alpha_val := args.l2_alpha) is not None else 1e-2,
            qr_max_iter=int(args.qr_max_iter),
            min_history=int(args.min_history),
            max_history=int(args.max_history) if args.max_history is not None else None,
            refit_every=int(args.refit_every),
            max_train_windows=(
                int(args.max_train_windows) if args.max_train_windows is not None else None
            ),
            max_eval_windows=(
                int(args.max_eval_windows) if args.max_eval_windows is not None else None
            ),
            fit_mode=cast(EconometricFitMode, args.fit_mode),
        )
        log.info(
            "Econometric fold complete: model=%s fold=%d cal_wql=%.5f cal_fz0=%.5f cal_coverage=%.4f",
            args.model,
            int(args.fold),
            metrics["cal_wql"],
            metrics["cal_fz0"],
            metrics["cal_coverage"],
        )
        return 0
    except Exception:
        log.exception("Stage 1 econometric run failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
