"""Resume-safe Stage 1 experiment matrix generator and CLI driver.

Builds deterministic ``Stage1Job`` specs for all Table 5.1 models (econometric,
Level 1 unimodal, Level 2 multimodal) and all Table 5.2 4-axis ablations
(Axes 1-4: M0-M3, T0-T2, N0-N3, D1/D2 x C0/C1/C2) across folds 1-3 and seeds
(42, 123, 456, 789, 2024), automatically skipping runs whose
``runs_dir/<run_id>/summary.json`` already records ``status == "ok"`` and
``nan_detected == False``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.utils.run_summary import resolve_git_sha

log = logging.getLogger("run_stage1_matrix")

DEFAULT_FOLDS: tuple[int, ...] = (1, 2, 3)
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2024)
REPO_ROOT = Path(__file__).resolve().parents[1]
ECONOMETRIC_SCRIPT = Path("scripts/run_stage1_econometric.py")


@dataclass(frozen=True)
class Stage1ModelSpec:
    """Declarative specification for one Stage 1 model or ablation cell."""

    name: str
    suite: Literal["core", "ablations", "econometric"]
    runner: Literal["neural", "econometric"]
    overrides: tuple[str, ...] = ()
    description: str = ""
    econometric_model: str | None = None


@dataclass(frozen=True)
class Stage1Job:
    """Concrete deterministic execution unit for one (spec, fold[, seed])."""

    run_id: str
    spec_name: str
    runner: Literal["neural", "econometric"]
    suite: Literal["core", "ablations", "econometric"]
    fold: int
    seed: int | None
    ticker_set: str
    command: tuple[str, ...]
    output_dir: Path
    summary_path: Path


_S414_DIRECT_COMMON_OVERRIDES: tuple[str, ...] = (
    "data.revin_vol_mode=ewma",
    "data.use_frozen_gjr_anchor=false",
    "train.lr=0.0002",
    "train.head_lr_mult=0.5",
    "train.val_metric=crps_norm",
    "train.calibration.score_scale_mode=sigma",
    "train.calibration.tail_mode=endpoint_only",
    "train.calibration.gamma=0.0",
)

_S414_GATE_B_TEXT_OVERRIDES: tuple[str, ...] = (
    "train.text_lr_mult=1.0",
    "data.text.use_temporal_decay=true",
    "data.text.alpha_age_init=-1.5",
)


STAGE1_MATRIX_SPECS: tuple[Stage1ModelSpec, ...] = (
    # Table 5.1 — Econometric baselines (deterministic per fold)
    Stage1ModelSpec(
        name="qr_ridge",
        suite="econometric",
        runner="econometric",
        description="Table 5.1 Level 1: linear quantile regression with L2 penalty",
    ),
    Stage1ModelSpec(
        name="gjr_garch",
        suite="econometric",
        runner="econometric",
        description="Table 5.1 Level 1: GJR-GARCH(1,1) Skew-t parametric baseline",
    ),
    Stage1ModelSpec(
        name="caviar_as",
        suite="econometric",
        runner="econometric",
        description="Table 5.1 Level 1: CAViaR Asymmetric Slope semiparametric baseline",
    ),
    Stage1ModelSpec(
        name="gjr_garch_frozen",
        suite="econometric",
        runner="econometric",
        econometric_model="gjr_garch",
        overrides=("--fit-mode", "frozen"),
        description="Table 5.1 Level 1: GJR-GARCH(1,1) Skew-t frozen Train-only fit + causal filter",
    ),
    Stage1ModelSpec(
        name="caviar_as_frozen",
        suite="econometric",
        runner="econometric",
        econometric_model="caviar_as",
        overrides=("--fit-mode", "frozen"),
        description="Table 5.1 Level 1: CAViaR Asymmetric Slope frozen Train-only fit + causal recursion",
    ),
    # Table 5.1 — Level 1 Unimodal neural baselines
    Stage1ModelSpec(
        name="dlinear_qr",
        suite="core",
        runner="neural",
        overrides=("model=dlinear_qr",),
        description="Table 5.1 Level 1: DLinear-QR unimodal baseline",
    ),
    Stage1ModelSpec(
        name="patchtst_qr",
        suite="core",
        runner="neural",
        overrides=("model=patchtst_qr",),
        description="Table 5.1 Level 1: PatchTST-QR unimodal baseline",
    ),
    Stage1ModelSpec(
        name="itransformer_qr",
        suite="core",
        runner="neural",
        overrides=("model=itransformer_qr",),
        description="Table 5.1 Level 1: iTransformer-QR unimodal baseline",
    ),
    Stage1ModelSpec(
        name="timexer_m1",
        suite="core",
        runner="neural",
        overrides=("model=timexer_qr", "model.mode=M1"),
        description="Table 5.1 Level 1 / Table 5.2 T0: TimeXer-QR (M1) numerical cross-attention",
    ),
    # Table 5.1 — Level 2 Multimodal models
    Stage1ModelSpec(
        name="dlinear_qr_timemmd",
        suite="core",
        runner="neural",
        overrides=("model=dlinear_qr_timemmd",),
        description="Table 5.1 Level 2: DLinear-QR + Time-MMD late fusion",
    ),
    Stage1ModelSpec(
        name="patchtst_qr_timemmd",
        suite="core",
        runner="neural",
        overrides=("model=patchtst_qr_timemmd",),
        description="Table 5.1 Level 2: PatchTST-QR + Time-MMD late fusion",
    ),
    Stage1ModelSpec(
        name="timexer_late",
        suite="core",
        runner="neural",
        overrides=("model=timexer_late",),
        description="Table 5.1 Level 2: TimeXer-QR(M1) + Time-MMD late fusion control",
    ),
    Stage1ModelSpec(
        name="timexer_m3",
        suite="core",
        runner="neural",
        overrides=("model=timexer_qr", "model.mode=M3"),
        description="Table 5.1 Level 2 target: TimeXer-QR (M3 + T2 + N3 + D2 + C2)",
    ),
    # Table 5.2 — 4-axis ablations beyond M1/M3
    Stage1ModelSpec(
        name="timexer_m0",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr", "model.mode=M0"),
        description="Axis 1 M0: TimeXer-QR price-only endogenous patches",
    ),
    Stage1ModelSpec(
        name="timexer_m2",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr_m2",),
        description="Axis 1 M2: TimeXer-QR early text concatenation into patches",
    ),
    Stage1ModelSpec(
        name="timexer_t1",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr", "model.mode=M3", "data.text.aggregation=naive_mean"),
        description="Axis 2 T1: Naive daily mean FinBERT pooling without Gated MIL",
    ),
    Stage1ModelSpec(
        name="timexer_n0",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M3",
            "+model.monotonicity_mode=none",
            "model.loss.lambda_cross=0.0",
        ),
        description="Axis 3 N0: Unconstrained quantile regression (no penalty, no eval sort)",
    ),
    Stage1ModelSpec(
        name="timexer_n1",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M3",
            "+model.monotonicity_mode=softplus",
            "model.loss.lambda_cross=0.0",
        ),
        description="Axis 3 N1: Cumulative Softplus increments anchored at tau_1",
    ),
    Stage1ModelSpec(
        name="timexer_n2",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr", "model.mode=M3", "+model.monotonicity_mode=pava"),
        description="Axis 3 N2: Isotonic PAVA projection at evaluation",
    ),
    Stage1ModelSpec(
        name="timexer_d1",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr_d1",),
        description="Axis 4 D1: Recursive 1-step rollout across H=10",
    ),
    Stage1ModelSpec(
        name="timexer_c0",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr", "model.mode=M3", "+train.calibration.mode=raw"),
        description="Axis 4 C0: Raw uncalibrated QR passthrough (Cal-0)",
    ),
    Stage1ModelSpec(
        name="timexer_c1",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M3",
            "+train.calibration.mode=static_split_cqr",
        ),
        description="Axis 4 C1: Static Split-CQR fitted once on Val-2 (Cal-1)",
    ),
    # Sprint 4.7 — M1 unimodal regime/scale/calibration ablations
    Stage1ModelSpec(
        name="timexer_m1_no_scalehead",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M1",
            "model.use_horizon_scale_head=false",
        ),
        description="Sprint 4.7 ablation: M1 without HorizonScaleHead",
    ),
    Stage1ModelSpec(
        name="timexer_m1_no_destat",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M1",
            "model.use_destat_conditioning=false",
        ),
        description="Sprint 4.7 ablation: M1 without DeStationaryConditioning",
    ),
    Stage1ModelSpec(
        name="timexer_m1_ewma20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M1",
            "data.revin_vol_mode=ewma",
            "model.use_horizon_scale_head=false",
            "model.use_destat_conditioning=false",
        ),
        description="Sprint 4.7 ablation: M1 with legacy EWMA-20 RevIN and no regime heads",
    ),
    Stage1ModelSpec(
        name="timexer_m1_unscaled_cqr",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr",
            "model.mode=M1",
            "train.calibration.score_scale_mode=none",
        ),
        description="Sprint 4.7 ablation: M1 with unscaled CQR+ACI conformity scores",
    ),
    # Sprint 4.8 — M1 HTQF + Sparse Cross-Sectional + CRPS_norm ablations
    Stage1ModelSpec(
        name="timexer_m1_htqf",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr_htqf", "model.mode=M1"),
        description="Sprint 4.8 ablation: M1 with HTQF residual head, HAR features, sparse CS attention, and crps_norm",
    ),
    Stage1ModelSpec(
        name="timexer_m1_htqf_no_cs",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_htqf",
            "model.mode=M1",
            "model.use_cross_sectional_attn=false",
        ),
        description="Sprint 4.8 ablation: M1 HTQF without SparseCrossSectionalBlock",
    ),
    Stage1ModelSpec(
        name="timexer_m1_htqf_no_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_htqf",
            "model.mode=M1",
            "model.use_har_features=false",
        ),
        description="Sprint 4.8 ablation: M1 HTQF without causal HAR features",
    ),
    Stage1ModelSpec(
        name="timexer_m1_htqf_pinball",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_htqf",
            "model.mode=M1",
            "model.loss.kind=quantile_huber",
        ),
        description="Sprint 4.8 ablation: M1 HTQF trained with Quantile Huber pinball loss",
    ),
    # Sprint 4.9 — M1 IQF-ResMoE + Exact Skew-t Anchor + TiDE+MASTER Exo ablations
    Stage1ModelSpec(
        name="timexer_m1_iqf_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_iqf",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
        ),
        description="Sprint 4.9 ablation: M1 IQF-ResMoE + TiDE+MASTER exo at weekly-aligned L=60 (P=10, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_iqf_L96",
        suite="ablations",
        runner="neural",
        overrides=("model=timexer_qr_iqf", "model.mode=M1"),
        description="Sprint 4.9 ablation: M1 IQF-ResMoE + TiDE+MASTER exo at default L=96 (P=16, S=8)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_iqf_L60_no_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_iqf",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=false",
        ),
        description="Sprint 4.9 ablation: M1 IQF-ResMoE L=60 without causal HAR router features",
    ),
    # Sprint 4.10 — M1 LowRank-ResMoE + Stationary HAR + crps_norm + Proportional Sigma-CQR
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.10 ablation: M1 LowRank-ResMoE + TiDE+MASTER exo at weekly-aligned L=60 (P=10, S=5) with crps_norm & proportional sigma-CQR",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L96",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.10 ablation: M1 LowRank-ResMoE + TiDE+MASTER exo at default L=96 (P=16, S=8) with crps_norm & proportional sigma-CQR",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L60_no_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.10 ablation: M1 LowRank-ResMoE L=60 without stationary HAR router features",
    ),
    # Sprint 4.11 — M1.1 Direct Linear Head + TiDE+MASTER Exo + crps_norm + Proportional Sigma-CQR
    Stage1ModelSpec(
        name="timexer_m1_1",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.11 ablation: M1.1 direct linear quantile head + TiDE+MASTER exo at weekly-aligned L=60 (P=10, S=5) with crps_norm & proportional sigma-CQR",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=true",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.11 ablation: M1.1 direct linear quantile head + TiDE+MASTER exo + stationary HAR features at weekly-aligned L=60 (P=10, S=5) with crps_norm & proportional sigma-CQR",
    ),
    # Sprint 4.12 — Rehabilitated Direct Linear ScaleHead, Weekly-Aligned L∈{20,60,120} Grid, Hawkes M3, and Walk-Forward Mitigation
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "model.use_horizon_scale_head=true",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.lr=0.0002",
            "train.head_lr_mult=0.1",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 ablation: M1.1 direct linear head with HorizonScaleHead + calibrated crps_norm step size (lr=2e-4, head_lr_mult=0.1) at L=60 (P=10, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "model.use_horizon_scale_head=true",
            "model.use_har_features=true",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.lr=0.0002",
            "train.head_lr_mult=0.1",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 ablation: M1.1 direct linear head with HorizonScaleHead + stationary HAR + calibrated step size at L=60 (P=10, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L20_no_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 lookback grid: M1 LowRank-ResMoE without HAR at weekly-aligned L=20 (P=5, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L120_no_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=120",
            "data.patch_len=20",
            "data.patch_stride=10",
            "model.patch_len=20",
            "model.patch_stride=10",
            "model.use_har_features=false",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 lookback grid: M1 LowRank-ResMoE without HAR at weekly-aligned L=120 (P=20, S=10)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "model.use_horizon_scale_head=true",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "train.lr=0.0002",
            "train.head_lr_mult=0.1",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 lookback grid: M1.1 ScaleHead direct linear head at weekly-aligned L=20 (P=5, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_L120",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "model.use_horizon_scale_head=true",
            "data.lookback_T=120",
            "data.patch_len=20",
            "data.patch_stride=10",
            "model.patch_len=20",
            "model.patch_stride=10",
            "train.lr=0.0002",
            "train.head_lr_mult=0.1",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 lookback grid: M1.1 ScaleHead direct linear head at weekly-aligned L=120 (P=20, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_qr_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_qr",
            "data.lookback_T=60",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 lookback parity: iTransformer-QR at L=60 with crps_norm Val-1 & proportional sigma-CQR",
    ),
    Stage1ModelSpec(
        name="itransformer_qr_L120",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_qr",
            "data.lookback_T=120",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 lookback parity: iTransformer-QR at L=120 with crps_norm Val-1 & proportional sigma-CQR",
    ),
    Stage1ModelSpec(
        name="timexer_m3_lowrank_L60_hawkes",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M3",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "data.text.use_temporal_decay=true",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 multimodal: M3 LowRank-ResMoE L=60 with Hawkes temporal-decay Gated Attention MIL",
    ),
    Stage1ModelSpec(
        name="timexer_m3_lowrank_L60_no_decay",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M3",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "data.text.use_temporal_decay=false",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 multimodal ablation: M3 LowRank-ResMoE L=60 with non-decay Gated Attention MIL",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L60_recency252",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.recency_halflife_days=252",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 regime-shift mitigation: M1 LowRank-ResMoE L=60 with 252-day causal Train recency halflife",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L60_swa3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.swa_last_k=3",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.12 regime-shift mitigation: M1 LowRank-ResMoE L=60 with top-3 Val-1 checkpoint SWA",
    ),
    # Sprint 4.13 — Multi-Scale [20, 60, 120] Regime-Routed MoE, ScaleHead e30, Alpha-Res Grid, and Weekend-Carryover Hawkes M3
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_L20_e30",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "model.use_horizon_scale_head=true",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "train.epochs=30",
            "train.lr=0.0003",
            "train.head_lr_mult=0.25",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 ablation: M1.1 ScaleHead direct linear head at L=20 (P=5, S=5) with 30 epochs, lr=3e-4, head_lr_mult=0.25",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_har_e30",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1",
            "model.mode=M1",
            "model.use_horizon_scale_head=true",
            "model.use_har_features=true",
            "data.lookback_T=60",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.epochs=30",
            "train.lr=0.0003",
            "train.head_lr_mult=0.25",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 ablation: M1.1 ScaleHead + stationary HAR at L=60 (P=10, S=5) with 30 epochs, lr=3e-4, head_lr_mult=0.25",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_ms",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1_ms",
            "model.mode=M1",
            "data.lookback_T=120",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.epochs=30",
            "train.lr=0.0003",
            "train.head_lr_mult=0.25",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 ablation: M1.1 Multi-Scale [20, 60, 120] regime-routed direct linear ScaleHead at L=120 (P=10, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_1_scalehead_ms_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_m1_1_ms",
            "model.mode=M1",
            "model.use_har_features=true",
            "data.lookback_T=120",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "train.epochs=30",
            "train.lr=0.0003",
            "train.head_lr_mult=0.25",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 ablation: M1.1 Multi-Scale [20, 60, 120] direct linear ScaleHead + stationary HAR at L=120 (P=10, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_ms_no_har",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank_ms",
            "model.mode=M1",
            "data.lookback_T=120",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 ablation: M1 Multi-Scale [20, 60, 120] LowRank-ResMoE without HAR at L=120 (P=10, S=5)",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_ms_recency252",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank_ms",
            "model.mode=M1",
            "data.lookback_T=120",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "train.recency_halflife_days=252",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 ablation: M1 Multi-Scale [20, 60, 120] LowRank-ResMoE without HAR + 252-day causal Train recency halflife",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L20_a10",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "model.alpha_res=0.10",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 shrinkage grid: M1 LowRank-ResMoE without HAR at L=20 (P=5, S=5) with alpha_res=0.10",
    ),
    Stage1ModelSpec(
        name="timexer_m1_lowrank_L20_a50",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M1",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "model.alpha_res=0.50",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 shrinkage grid: M1 LowRank-ResMoE without HAR at L=20 (P=5, S=5) with alpha_res=0.50",
    ),
    Stage1ModelSpec(
        name="timexer_m3_lowrank_L20_hawkes",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M3",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "data.text.use_temporal_decay=true",
            "data.text.alpha_age_init=-1.5",
            "train.text_lr_mult=1.0",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 multimodal: M3 LowRank-ResMoE L=20 (P=5, S=5) without HAR + weekend-carryover Hawkes MIL (alpha_age_init=-1.5, text_lr_mult=1.0)",
    ),
    Stage1ModelSpec(
        name="timexer_m3_lowrank_L20_no_decay",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank",
            "model.mode=M3",
            "data.lookback_T=20",
            "data.patch_len=5",
            "data.patch_stride=5",
            "model.patch_len=5",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "data.text.use_temporal_decay=false",
            "train.text_lr_mult=1.0",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 multimodal ablation: M3 LowRank-ResMoE L=20 (P=5, S=5) without HAR + non-decay Gated Attention MIL (text_lr_mult=1.0)",
    ),
    Stage1ModelSpec(
        name="timexer_m3_lowrank_ms_hawkes",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_qr_lowrank_ms",
            "model.mode=M3",
            "data.lookback_T=120",
            "data.patch_len=10",
            "data.patch_stride=5",
            "model.patch_len=10",
            "model.patch_stride=5",
            "model.use_har_features=false",
            "data.text.use_temporal_decay=true",
            "data.text.alpha_age_init=-1.5",
            "train.text_lr_mult=1.0",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ),
        description="Sprint 4.13 multimodal: M3 Multi-Scale [20, 60, 120] LowRank-ResMoE L=120 (P=10, S=5) + weekend-carryover Hawkes MIL",
    ),
    # Sprint 4.14 — TSLib 4-Backbone Direct Parity (Gate A), Direct Head / Loss / Norm Ablations, and Model-Agnostic Fusion (Gate B)
    Stage1ModelSpec(
        name="itransformer_qr_timemmd",
        suite="ablations",
        runner="neural",
        overrides=("model=itransformer_qr_timemmd",),
        description="Table 5.1 Level 2 parity: iTransformer-QR + Time-MMD late fusion",
    ),
    Stage1ModelSpec(
        name="dlinear_tslib_direct_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_tslib_direct",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib DLinear Direct (target-only, DirectIQFHead, NeuralHorizonScaleHead, qwcrps_es) at L=20",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_direct_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_direct",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib PatchTST Direct (ReplicationPad1d, instance norm, target-only, DirectIQFHead, qwcrps_es) at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_direct_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_direct",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib iTransformer Direct (instance norm, DirectIQFHead, qwcrps_es) at L=20",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_direct_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_direct",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib TimeXer Direct (M1 target-only patches, linear exo, DirectIQFHead, qwcrps_es) at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="dlinear_tslib_direct_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_tslib_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib DLinear Direct (target-only, DirectIQFHead, NeuralHorizonScaleHead, qwcrps_es) at L=60",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_direct_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "model.patch_len=12",
            "model.patch_stride=12",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib PatchTST Direct (ReplicationPad1d, instance norm, target-only, DirectIQFHead, qwcrps_es) at L=60 (P=12, S=12)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_direct_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib iTransformer Direct (instance norm, DirectIQFHead, qwcrps_es) at L=60",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_direct_L60",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "model.patch_len=12",
            "model.patch_stride=12",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A: TSLib TimeXer Direct (M1 target-only patches, linear exo, DirectIQFHead, qwcrps_es) at L=60 (P=12, S=12)",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_direct_htqf_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_direct",
            "model.head_type=direct_htqf",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A ablation: TSLib TimeXer Direct with parsimonious 4-param DirectHTQFHead at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_direct_htqf_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_direct",
            "model.head_type=direct_htqf",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A ablation: TSLib PatchTST Direct with parsimonious 4-param DirectHTQFHead at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_direct_crps_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_direct",
            "model.loss.kind=crps_norm",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A ablation: TSLib TimeXer Direct trained with crps_norm instead of qwcrps_es at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_direct_huber_es_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_direct",
            "model.loss.es_kind=huber_es",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A ablation: TSLib TimeXer Direct with Huberized orthogonal ES (es_kind=huber_es) at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_direct_nontarget_norm_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_direct",
            "model.norm_scope=non_target_only",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A ablation: TSLib PatchTST Direct with norm_scope=non_target_only at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_direct_nontarget_norm_L20",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_direct",
            "model.norm_scope=non_target_only",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate A ablation: TSLib iTransformer Direct with norm_scope=non_target_only at L=20",
    ),
    Stage1ModelSpec(
        name="dlinear_tslib_timemmd_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib DLinear + Time-MMD late fusion + T2 Gated MIL at L=20",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_timemmd_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib PatchTST + Time-MMD late fusion + T2 Gated MIL at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_timemmd_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib iTransformer + Time-MMD late fusion + T2 Gated MIL at L=20",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_timemmd_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib TimeXer + Time-MMD late fusion + T2 Gated MIL at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="dlinear_tslib_timemmd_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib DLinear + Time-MMD late fusion + T3 SetTransformer (dedup=0.9) at L=20",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_timemmd_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib PatchTST + Time-MMD late fusion + T3 SetTransformer (dedup=0.9) at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_timemmd_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib iTransformer + Time-MMD late fusion + T3 SetTransformer (dedup=0.9) at L=20",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_timemmd_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_timemmd",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib TimeXer + Time-MMD late fusion + T3 SetTransformer (dedup=0.9) at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="dlinear_tslib_msgca_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib DLinear + MSGCA gated cross-attention + T2 Gated MIL at L=20",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_msgca_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib PatchTST + MSGCA gated cross-attention + T2 Gated MIL at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_msgca_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib iTransformer + MSGCA gated cross-attention + T2 Gated MIL at L=20",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_msgca_L20_t2",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=gated_mil",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib TimeXer + MSGCA gated cross-attention + T2 Gated MIL at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="dlinear_tslib_msgca_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib DLinear + MSGCA gated cross-attention + T3 SetTransformer (dedup=0.9) at L=20",
    ),
    Stage1ModelSpec(
        name="patchtst_tslib_msgca_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib PatchTST + MSGCA gated cross-attention + T3 SetTransformer (dedup=0.9) at L=20 (P=10, S=10)",
    ),
    Stage1ModelSpec(
        name="itransformer_tslib_msgca_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib iTransformer + MSGCA gated cross-attention + T3 SetTransformer (dedup=0.9) at L=20",
    ),
    Stage1ModelSpec(
        name="timexer_tslib_msgca_L20_t3",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_tslib_msgca",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "model.patch_len=10",
            "model.patch_stride=10",
            "data.text.aggregation=set_transformer",
            "data.text.dedup_intra_bag_cos_threshold=0.9",
            *_S414_GATE_B_TEXT_OVERRIDES,
            *_S414_DIRECT_COMMON_OVERRIDES,
        ),
        description="Sprint 4.14 Gate B: TSLib TimeXer + MSGCA gated cross-attention + T3 SetTransformer (dedup=0.9) at L=20 (P=10, S=10)",
    ),
)

_S415_COMMON_OVERRIDES: tuple[str, ...] = (
    "data.use_frozen_gjr_anchor=false",
    "train.lr=0.0003",
    "train.head_lr_mult=1.0",
    "train.patience=7",
    "train.epochs=25",
    "train.val_metric=loss_total",
    "train.calibration.score_scale_mode=sigma",
    "train.calibration.tail_mode=endpoint_only",
    "train.calibration.gamma=0.0",
)

_S415_GATE_B_MULTIMODAL_OVERRIDES: tuple[str, ...] = (
    "data.revin_vol_mode=ewma_full",
    "train.text_lr_mult=1.0",
    "train.lambda_text_aux=0.15",
    "train.ogm_alpha=0.5",
)

_S415_SPECS: tuple[Stage1ModelSpec, ...] = (
    # --- Sprint 4.15 Gate A: Pure-TS Scale, Loss & Variate Screening ---
    Stage1ModelSpec(
        name="patchtst_s415_L20_ewma_full",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s415_direct",
            "data.lookback_T=20",
            "data.patch_len=10",
            "data.patch_stride=10",
            "data.revin_vol_mode=ewma_full",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: PatchTST direct at L=20 (P=10, S=10) with ewma_full",
    ),
    Stage1ModelSpec(
        name="patchtst_s415_L60_ewma_full",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: PatchTST direct at L=60 (P=12, S=12) with ewma_full",
    ),
    Stage1ModelSpec(
        name="patchtst_s415_L60_pdv_asym",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=pdv_asym",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: PatchTST direct at L=60 (P=12, S=12) with pdv_asym",
    ),
    Stage1ModelSpec(
        name="patchtst_s415_L60_crps_only",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            *_S415_COMMON_OVERRIDES,
            "model.loss.kind=crps_norm",
            "train.val_metric=crps_norm",
        ),
        description="Sprint 4.15 Gate A: PatchTST direct at L=60 with pure crps_norm loss",
    ),
    Stage1ModelSpec(
        name="patchtst_s415_L60_winkler10",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            *_S415_COMMON_OVERRIDES,
            "model.loss.lambda_winkler=0.10",
        ),
        description="Sprint 4.15 Gate A: PatchTST direct at L=60 with lambda_winkler=0.10",
    ),
    Stage1ModelSpec(
        name="patchtst_s415_L60_symtail25",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            *_S415_COMMON_OVERRIDES,
            "model.loss.lambda_sym_tail=0.25",
        ),
        description="Sprint 4.15 Gate A: PatchTST direct at L=60 with lambda_sym_tail=0.25",
    ),
    Stage1ModelSpec(
        name="dlinear_s415_L60_ewma_full",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: DLinear direct at L=60 with ewma_full",
    ),
    Stage1ModelSpec(
        name="dlinear_s415_L60_pdv_asym",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=dlinear_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=pdv_asym",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: DLinear direct at L=60 with pdv_asym",
    ),
    Stage1ModelSpec(
        name="timexer_s415_L60_volmacro",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "model.patch_len=12",
            "model.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            "model.exo_subset=vol_macro",
            "model.variate_dropout=0.15",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: TimeXer direct at L=60 with vol_macro + variate_dropout=0.15",
    ),
    Stage1ModelSpec(
        name="timexer_s415_L60_all",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "model.patch_len=12",
            "model.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            "model.exo_subset=all",
            "model.variate_dropout=0.0",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: TimeXer direct at L=60 with all exogenous channels",
    ),
    Stage1ModelSpec(
        name="itransformer_s415_L60_volmacro",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            "model.exo_subset=vol_macro",
            "model.variate_dropout=0.15",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: iTransformer direct at L=60 with vol_macro + variate_dropout=0.15",
    ),
    Stage1ModelSpec(
        name="itransformer_s415_L60_vargate",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_s415_direct",
            "data.lookback_T=60",
            "data.patch_len=12",
            "data.patch_stride=12",
            "data.revin_vol_mode=ewma_full",
            "model.exo_subset=vol_macro",
            "model.variate_dropout=0.15",
            "model.use_var_gate=true",
            *_S415_COMMON_OVERRIDES,
        ),
        description="Sprint 4.15 Gate A: iTransformer direct at L=60 with vol_macro + variate_dropout=0.15 + var_gate",
    ),
    # --- Sprint 4.15 Gate B: Multimodal L=60 (TimeMMD & MSGCA x T2/T3) ---
    *(
        Stage1ModelSpec(
            name=f"{backbone}_s415_{fusion}_L60_{text_tag}",
            suite="ablations",
            runner="neural",
            overrides=(
                f"model={backbone}_s415_{fusion}",
                "data.lookback_T=60",
                "data.patch_len=12",
                "data.patch_stride=12",
                *(
                    ("model.patch_len=12", "model.patch_stride=12")
                    if backbone in ("patchtst", "timexer")
                    else ()
                ),
                *(
                    ("data.text.aggregation=gated_mil",)
                    if text_tag == "t2"
                    else (
                        "data.text.aggregation=set_transformer",
                        "data.text.dedup_intra_bag_cos_threshold=0.9",
                    )
                ),
                *_S415_GATE_B_MULTIMODAL_OVERRIDES,
                *_S415_COMMON_OVERRIDES,
            ),
            description=(
                f"Sprint 4.15 Gate B: {backbone} + {fusion} + {text_tag.upper()} at L=60 (P=12, S=12)"
            ),
        )
        for fusion in ("timemmd", "msgca")
        for backbone in ("patchtst", "dlinear", "timexer", "itransformer")
        for text_tag in ("t2", "t3")
    ),
)

STAGE1_MATRIX_SPECS = (*STAGE1_MATRIX_SPECS, *_S415_SPECS)

S415_GATE_A_MODELS: tuple[str, ...] = tuple(spec.name for spec in _S415_SPECS[:12])
S415_GATE_B_MODELS: tuple[str, ...] = tuple(spec.name for spec in _S415_SPECS[12:])
S415_GATE_A_CORE_MODELS: tuple[str, ...] = (
    "patchtst_s415_L60_ewma_full",
    "patchtst_s415_L60_pdv_asym",
    "dlinear_s415_L60_ewma_full",
    "dlinear_s415_L60_pdv_asym",
    "timexer_s415_L60_volmacro",
    "itransformer_s415_L60_volmacro",
)
S415_GATE_B_TOP2_MODELS: tuple[str, ...] = (
    "patchtst_s415_timemmd_L60_t3",
    "dlinear_s415_timemmd_L60_t3",
    "patchtst_s415_msgca_L60_t3",
    "dlinear_s415_msgca_L60_t3",
)
S415_MATRIX_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "s415_gateA_c100": ("paper_clean", S415_GATE_A_MODELS),
    "s415_gateA_c300": ("paper_clean_300", S415_GATE_A_MODELS),
    "s415_gateA_core_c300": ("paper_clean_300", S415_GATE_A_CORE_MODELS),
    "s415_gateB_c100": ("paper_clean", S415_GATE_B_MODELS),
    "s415_gateB_c300": ("paper_clean_300", S415_GATE_B_MODELS),
    "s415_gateB_top2_c100": ("paper_clean", S415_GATE_B_TOP2_MODELS),
    "s415_gateB_top2_c300": ("paper_clean_300", S415_GATE_B_TOP2_MODELS),
}

_S416_COMMON_OVERRIDES: tuple[str, ...] = (
    "data.lookback_T=60",
    "data.patch_len=12",
    "data.patch_stride=12",
    "data.revin_vol_mode=ewma_full",
    "data.use_frozen_gjr_anchor=false",
    "train.batch_size=16",
    "train.head_lr_mult=1.0",
    "train.patience=7",
    "train.epochs=25",
    "train.val_metric=loss_total",
    "train.calibration.score_scale_mode=sigma",
    "train.calibration.tail_mode=endpoint_only",
    "train.calibration.gamma=0.0",
)

_S416_MULTIMODAL_T3_OVERRIDES: tuple[str, ...] = (
    "data.text.aggregation=set_transformer",
    "data.text.dedup_intra_bag_cos_threshold=0.9",
    "data.text.use_temporal_decay=true",
    "data.text.alpha_age_init=-1.5",
    "train.text_lr_mult=1.0",
    "train.text_weight_decay=0.02",
)

_S416_SPECS: tuple[Stage1ModelSpec, ...] = (
    Stage1ModelSpec(
        name="itransformer_s416_L60_no_exonorm",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_s416_direct",
            "train.lr=0.0005",
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: iTransformer direct at L=60 without exo instance norm (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="itransformer_s416_L60_target_norm",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_s416_direct",
            "model.use_instance_norm=true",
            "model.norm_scope=target_only",
            "train.lr=0.0005",
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: iTransformer direct at L=60 with target_only instance norm (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timexer_s416_L60_no_exonorm",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_s416_direct",
            "model.patch_len=12",
            "model.patch_stride=12",
            "train.lr=0.0005",
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeXer direct at L=60 without exo instance norm + replication_pad + mean_last (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="patchtst_s416_L60_meanlast_direct",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s416_direct",
            "model.patch_len=12",
            "model.patch_stride=12",
            "train.lr=0.0005",
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: PatchTST direct at L=60 with mean_last pooling (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="patchtst_s416_L60_meanlast_timemmd",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s416_timemmd",
            "model.patch_len=12",
            "model.patch_stride=12",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: PatchTST + TimeMMD + T3 SetTransformer at L=60 with mean_last pooling (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="patchtst_s416_L60_meanlast_msgca",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=patchtst_s416_msgca",
            "model.patch_len=12",
            "model.patch_stride=12",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: PatchTST + MSGCA + T3 SetTransformer at L=60 with mean_last pooling (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="itransformer_s416_L60_timemmd",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_s416_timemmd",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: iTransformer + TimeMMD + T3 SetTransformer at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="itransformer_s416_L60_msgca",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=itransformer_s416_msgca",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: iTransformer + MSGCA + T3 SetTransformer at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timexer_s416_L60_timemmd",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_s416_timemmd",
            "model.patch_len=12",
            "model.patch_stride=12",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeXer + TimeMMD + T3 SetTransformer at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timexer_s416_L60_msgca",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timexer_s416_msgca",
            "model.patch_len=12",
            "model.patch_stride=12",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeXer + MSGCA + T3 SetTransformer at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timemixer_s416_L60_direct",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timemixer_s416_direct",
            "train.lr=0.0005",
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeMixer-QR CI direct at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timemixer_s416_L60_multivar_direct",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timemixer_s416_direct",
            "model.channel_independence=false",
            "model.exo_subset=vol_macro",
            "train.lr=0.0005",
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeMixer-QR multivariate direct (vol_macro) at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timemixer_s416_L60_timemmd",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timemixer_s416_timemmd",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeMixer-QR + TimeMMD + T3 SetTransformer at L=60 (batch_size=16)",
    ),
    Stage1ModelSpec(
        name="timemixer_s416_L60_msgca",
        suite="ablations",
        runner="neural",
        overrides=(
            "model=timemixer_s416_msgca",
            "train.lr=0.0005",
            *_S416_MULTIMODAL_T3_OVERRIDES,
            *_S416_COMMON_OVERRIDES,
        ),
        description="Sprint 4.16: TimeMixer-QR + MSGCA + T3 SetTransformer at L=60 (batch_size=16)",
    ),
)

STAGE1_MATRIX_SPECS = (*STAGE1_MATRIX_SPECS, *_S416_SPECS)

S416_FOCUSED_GATE_MODELS: tuple[str, ...] = (
    "itransformer_s416_L60_no_exonorm",
    "timexer_s416_L60_no_exonorm",
    "patchtst_s416_L60_meanlast_msgca",
    "timemixer_s416_L60_direct",
    "timemixer_s416_L60_timemmd",
    "timemixer_s416_L60_msgca",
)
S416_ALL_MODELS: tuple[str, ...] = tuple(spec.name for spec in _S416_SPECS)
S416_MATRIX_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "s416_gate_c300": ("paper_clean_300", S416_FOCUSED_GATE_MODELS),
    "s416_gate_c100": ("paper_clean", S416_FOCUSED_GATE_MODELS),
    "s416_full_c300": ("paper_clean_300", S416_ALL_MODELS),
    "s416_full_c100": ("paper_clean", S416_ALL_MODELS),
}
STAGE1_MATRIX_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    **S415_MATRIX_GROUPS,
    **S416_MATRIX_GROUPS,
}

SPECS_BY_NAME: dict[str, Stage1ModelSpec] = {spec.name: spec for spec in STAGE1_MATRIX_SPECS}
_SPECS_BY_LOWER: dict[str, str] = {spec.name.lower(): spec.name for spec in STAGE1_MATRIX_SPECS}

MODEL_ALIASES: dict[str, str] = {
    "timexer_qr": "timexer_m3",
    "timexer_qr_m3": "timexer_m3",
    "timexer_qr_m2": "timexer_m2",
    "timexer_qr_m1": "timexer_m1",
    "timexer_qr_m0": "timexer_m0",
    "timexer_qr_d1": "timexer_d1",
    "timexer_qr_iqf": "timexer_m1_iqf_L60",
    "timexer_qr_lowrank": "timexer_m1_lowrank_L60",
    "timexer_m1.1": "timexer_m1_1",
    "timexer_m1.1_har": "timexer_m1_1_har",
    "timexer_qr_m1_1": "timexer_m1_1",
    "timexer_m1.1_scalehead": "timexer_m1_1_scalehead",
    "timexer_m1.1_scalehead_har": "timexer_m1_1_scalehead_har",
    "timexer_m1_1_scalehead_L60": "timexer_m1_1_scalehead",
    "timexer_m3_hawkes": "timexer_m3_lowrank_L60_hawkes",
    "timexer_m3_no_decay": "timexer_m3_lowrank_L60_no_decay",
    "timexer_qr_lowrank_ms": "timexer_m1_lowrank_ms_no_har",
    "timexer_qr_m1_1_ms": "timexer_m1_1_scalehead_ms",
    "timexer_m1.1_scalehead_ms": "timexer_m1_1_scalehead_ms",
    "timexer_m1.1_scalehead_ms_har": "timexer_m1_1_scalehead_ms_har",
    "timexer_m3_L20_hawkes": "timexer_m3_lowrank_L20_hawkes",
    "timexer_m3_ms_hawkes": "timexer_m3_lowrank_ms_hawkes",
    "dlinear_tslib_direct": "dlinear_tslib_direct_L20",
    "patchtst_tslib_direct": "patchtst_tslib_direct_L20",
    "itransformer_tslib_direct": "itransformer_tslib_direct_L20",
    "timexer_tslib_direct": "timexer_tslib_direct_L20",
    "dlinear_tslib_timemmd": "dlinear_tslib_timemmd_L20_t2",
    "patchtst_tslib_timemmd": "patchtst_tslib_timemmd_L20_t2",
    "itransformer_tslib_timemmd": "itransformer_tslib_timemmd_L20_t2",
    "timexer_tslib_timemmd": "timexer_tslib_timemmd_L20_t2",
    "dlinear_tslib_msgca": "dlinear_tslib_msgca_L20_t2",
    "patchtst_tslib_msgca": "patchtst_tslib_msgca_L20_t2",
    "itransformer_tslib_msgca": "itransformer_tslib_msgca_L20_t2",
    "timexer_tslib_msgca": "timexer_tslib_msgca_L20_t2",
}
_ALIASES_BY_LOWER: dict[str, str] = {k.lower(): v for k, v in MODEL_ALIASES.items()}


def _read_git_head_pure_python(repo_root: Path) -> str | None:
    """Resolve 12-char HEAD git SHA directly from ``.git`` without spawning subprocesses."""
    cur = repo_root.resolve()
    dot_git: Path | None = None
    for candidate_dir in (cur, *cur.parents):
        cand = candidate_dir / ".git"
        if cand.exists():
            dot_git = cand
            break
    if dot_git is None:
        return None

    try:
        if dot_git.is_file():
            raw_ptr = dot_git.read_text(encoding="utf-8").strip()
            if not raw_ptr.lower().startswith("gitdir:"):
                return None
            git_dir = (dot_git.parent / raw_ptr.split(":", 1)[1].strip()).resolve()
        elif dot_git.is_dir():
            git_dir = dot_git.resolve()
        else:
            return None

        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.is_file():
            rel_common = commondir_file.read_text(encoding="utf-8").strip()
            if rel_common:
                common_dir = (git_dir / rel_common).resolve()

        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return None
        head_val = head_file.read_text(encoding="utf-8").strip()
        if not head_val:
            return None
        if not head_val.startswith("ref:"):
            return head_val[:12]

        ref_rel = head_val.split(":", 1)[1].strip()
        for base_dir in (git_dir, common_dir):
            ref_file = base_dir / ref_rel
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8").strip()
                if sha:
                    return sha[:12]

        packed = common_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                clean = line.strip()
                if not clean or clean.startswith(("#", "^")):
                    continue
                parts = clean.split()
                if len(parts) >= 2 and parts[1] == ref_rel:
                    return parts[0][:12]
    except OSError:
        return None
    return None


def get_git_sha(repo_root: Path = REPO_ROOT) -> str:
    """Return current HEAD git SHA for SHA-purity verification."""
    pure_sha = _read_git_head_pure_python(Path(repo_root))
    if pure_sha:
        return pure_sha
    return resolve_git_sha(repo_root)


def _git_shas_match(actual_sha: str, expected_sha: str) -> bool:
    actual = actual_sha.strip().lower()
    expected = expected_sha.strip().lower()
    if not actual or not expected or actual == "unknown" or expected == "unknown":
        return False
    return (
        actual == expected
        or actual.startswith(expected)
        or expected.startswith(actual)
    )


def is_run_completed(
    summary_path: Path,
    *,
    expected_git_sha: str | None = None,
    allow_mixed_sha: bool = False,
) -> bool:
    """Return True only if ``summary.json`` exists with ``status=='ok'``, ``nan_detected==False``, and matching ``git_sha``."""
    if not summary_path.is_file():
        return False
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    status = str(payload.get("status", "")).strip().lower()
    if status != "ok":
        return False
    if payload.get("nan_detected") is not False:
        return False
    if expected_git_sha is not None and not allow_mixed_sha:
        actual_sha = str(payload.get("git_sha", "")).strip()
        if not _git_shas_match(actual_sha, expected_git_sha):
            return False
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        for val in metrics.values():
            if isinstance(val, float) and not math.isfinite(val):
                return False
    return True


def _resolve_selected_specs(
    suite: Literal["core", "ablations", "econometric", "all"],
    models: Sequence[str] | None,
) -> list[Stage1ModelSpec]:
    if suite == "all":
        suite_specs = list(STAGE1_MATRIX_SPECS)
    else:
        suite_specs = [spec for spec in STAGE1_MATRIX_SPECS if spec.suite == suite]

    if not models:
        return suite_specs

    suite_by_name = {spec.name: spec for spec in suite_specs}
    selected: list[Stage1ModelSpec] = []
    seen: set[str] = set()
    for raw in models:
        key = raw.strip().lower()
        canonical = _ALIASES_BY_LOWER.get(
            key, MODEL_ALIASES.get(raw.strip(), _SPECS_BY_LOWER.get(key, raw.strip()))
        )
        if canonical not in SPECS_BY_NAME:
            available = ", ".join(SPECS_BY_NAME.keys())
            raise ValueError(f"Unknown Stage 1 model {raw!r}; available specs: {available}")
        if canonical not in suite_by_name:
            raise ValueError(
                f"Model {canonical!r} belongs to suite {SPECS_BY_NAME[canonical].suite!r}, "
                f"not --suite {suite!r}"
            )
        if canonical not in seen:
            seen.add(canonical)
            selected.append(suite_by_name[canonical])
    return selected


def build_stage1_matrix_jobs(
    *,
    suite: Literal["core", "ablations", "econometric", "all"] = "all",
    models: Sequence[str] | None = None,
    group: str | None = None,
    folds: Sequence[int] = DEFAULT_FOLDS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    ticker_set: str | None = None,
    data_root: Path | str = Path("Data/FNSPID"),
    runs_dir: Path | str = Path("artifacts/runs"),
    outputs_root: Path | str = Path("outputs/stage1_matrix"),
    python_executable: str = sys.executable,
    extra_hydra_overrides: Sequence[str] = (),
    extra_econometric_args: Sequence[str] = (),
) -> list[Stage1Job]:
    """Generate deterministic ``Stage1Job`` specs for the requested Stage 1 matrix slice."""
    if group is not None:
        if group not in STAGE1_MATRIX_GROUPS:
            raise ValueError(
                f"Unsupported group {group!r}; expected one of {tuple(STAGE1_MATRIX_GROUPS.keys())}"
            )
        group_ticker_set, group_models = STAGE1_MATRIX_GROUPS[group]
        if models is None:
            models = group_models
            suite = "all"
        if ticker_set is None:
            ticker_set = group_ticker_set
    if ticker_set is None:
        ticker_set = "paper"

    if suite not in ("core", "ablations", "econometric", "all"):
        raise ValueError(f"Unsupported suite {suite!r}")
    if ticker_set not in ("dev", "paper", "paper_clean", "paper_clean_300"):
        raise ValueError(
            f"Unsupported ticker_set {ticker_set!r}; "
            "expected 'dev', 'paper', 'paper_clean', or 'paper_clean_300'"
        )

    fold_list = [int(f) for f in folds]
    if not fold_list or any(f not in (1, 2, 3) for f in fold_list):
        raise ValueError(f"folds must be a non-empty subset of (1, 2, 3), got {fold_list}")

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    data_root_path = Path(data_root)
    runs_dir_path = Path(runs_dir)
    outputs_root_path = Path(outputs_root)
    specs = _resolve_selected_specs(suite, models)

    jobs: list[Stage1Job] = []
    for spec in specs:
        for fold in fold_list:
            if spec.runner == "econometric":
                run_id = f"{spec.name}_{ticker_set}_fold{fold}"
                out_dir = outputs_root_path / run_id
                summary_path = runs_dir_path / run_id / "summary.json"
                cmd = (
                    python_executable,
                    str(ECONOMETRIC_SCRIPT),
                    "--model",
                    spec.econometric_model or spec.name,
                    *(str(arg) for arg in spec.overrides),
                    "--data-root",
                    str(data_root_path),
                    "--ticker-set",
                    ticker_set,
                    "--fold",
                    str(fold),
                    "--output-dir",
                    str(out_dir),
                    "--run-id",
                    run_id,
                    "--runs-dir",
                    str(runs_dir_path),
                    *(str(arg) for arg in extra_econometric_args),
                )
                jobs.append(
                    Stage1Job(
                        run_id=run_id,
                        spec_name=spec.name,
                        runner="econometric",
                        suite=spec.suite,
                        fold=fold,
                        seed=None,
                        ticker_set=ticker_set,
                        command=cmd,
                        output_dir=out_dir,
                        summary_path=summary_path,
                    )
                )
            else:
                data_cfg = (
                    "data=fnspid_stage1_clean300"
                    if ticker_set == "paper_clean_300"
                    else "data=fnspid_stage1"
                )
                for seed in seed_list:
                    run_id = f"{spec.name}_{ticker_set}_fold{fold}_s{seed}"
                    out_dir = outputs_root_path / run_id
                    ckpt_dir = out_dir / "checkpoints"
                    summary_path = runs_dir_path / run_id / "summary.json"
                    cmd = (
                        python_executable,
                        "-m",
                        "src.training.train",
                        data_cfg,
                        *spec.overrides,
                        f"data.root={data_root_path}",
                        f"data.fold={fold}",
                        "+data.text.indexed=true",
                        f"train.ticker_set={ticker_set}",
                        f"train.seed={seed}",
                        f"paths.output_dir={out_dir}",
                        f"paths.checkpoint_dir={ckpt_dir}",
                        f"+paths.runs_dir={runs_dir_path}",
                        f"+experiment.run_id={run_id}",
                        *(str(ov) for ov in extra_hydra_overrides),
                    )
                    jobs.append(
                        Stage1Job(
                            run_id=run_id,
                            spec_name=spec.name,
                            runner="neural",
                            suite=spec.suite,
                            fold=fold,
                            seed=seed,
                            ticker_set=ticker_set,
                            command=cmd,
                            output_dir=out_dir,
                            summary_path=summary_path,
                        )
                    )
    return jobs


def partition_resume_jobs(
    jobs: Sequence[Stage1Job],
    *,
    expected_git_sha: str | None = None,
    allow_mixed_sha: bool = False,
) -> tuple[list[Stage1Job], list[Stage1Job]]:
    """Split jobs into ``(pending, skipped)`` based on completed ``summary.json`` files."""
    pending: list[Stage1Job] = []
    skipped: list[Stage1Job] = []
    for job in jobs:
        if is_run_completed(
            job.summary_path,
            expected_git_sha=expected_git_sha,
            allow_mixed_sha=allow_mixed_sha,
        ):
            skipped.append(job)
        else:
            pending.append(job)
    return pending, skipped


def _parse_str_tokens(raw_tokens: Sequence[str] | None) -> list[str] | None:
    if not raw_tokens:
        return None
    out: list[str] = []
    for token in raw_tokens:
        for part in str(token).split(","):
            clean = part.strip()
            if clean:
                out.append(clean)
    return out or None


def _parse_int_tokens(raw_tokens: Sequence[str] | None, default: Sequence[int]) -> tuple[int, ...]:
    parsed = _parse_str_tokens(raw_tokens)
    if not parsed:
        return tuple(int(x) for x in default)
    return tuple(int(x) for x in parsed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resume-safe Stage 1 matrix generator and runner for Table 5.1 & Table 5.2."
    )
    parser.add_argument(
        "--suite",
        choices=("core", "ablations", "econometric", "all"),
        default="all",
        help="Matrix subset to generate (default: all).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model/ablation spec names (comma- or space-separated).",
    )
    parser.add_argument(
        "--group",
        choices=tuple(STAGE1_MATRIX_GROUPS.keys()),
        default=None,
        help="Named Sprint 4.15 / 4.16 matrix group (auto-sets models and default ticker_set).",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=None,
        help="Walk-forward fold IDs (default: 1 2 3).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Random seeds for neural specs (default: 42 123 456 789 2024).",
    )
    parser.add_argument(
        "--ticker-set",
        choices=("dev", "paper", "paper_clean", "paper_clean_300"),
        default=None,
        help="Ticker universe cache key (default: paper, or group default when --group is set).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("FNSPID_ROOT", "Data/FNSPID")),
        help="FNSPID root directory containing cache/stage1_*.npz.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("artifacts/runs"),
        help="Summary root directory for <runs_dir>/<run_id>/summary.json.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("outputs/stage1_matrix"),
        help="Output root directory for per-run checkpoints/predictions/metrics.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned/skipped jobs without executing subprocesses (default if --execute omitted).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute pending jobs sequentially via subprocess.",
    )
    parser.add_argument(
        "--extra-hydra-override",
        action="append",
        default=[],
        help="Extra Hydra override appended to neural training commands (repeatable).",
    )
    parser.add_argument(
        "--extra-econometric-arg",
        action="append",
        default=[],
        help="Extra CLI arg appended to econometric commands (repeatable).",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop executing remaining jobs after the first non-zero exit code.",
    )
    parser.add_argument(
        "--allow-mixed-sha",
        action="store_true",
        default=False,
        help="Allow resume-skipping completed runs whose summary.json git_sha differs from HEAD.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.dry_run and args.execute:
        parser.error("Cannot specify both --dry-run and --execute")

    models = _parse_str_tokens(args.models)
    folds = _parse_int_tokens(args.folds, DEFAULT_FOLDS)
    seeds = _parse_int_tokens(args.seeds, DEFAULT_SEEDS)

    jobs = build_stage1_matrix_jobs(
        suite=args.suite,
        models=models,
        group=args.group,
        folds=folds,
        seeds=seeds,
        ticker_set=args.ticker_set,
        data_root=args.data_root,
        runs_dir=args.runs_dir,
        outputs_root=args.outputs_root,
        extra_hydra_overrides=args.extra_hydra_override,
        extra_econometric_args=args.extra_econometric_arg,
    )
    expected_git_sha = None if args.allow_mixed_sha else get_git_sha()
    pending, skipped = partition_resume_jobs(
        jobs,
        expected_git_sha=expected_git_sha,
        allow_mixed_sha=bool(args.allow_mixed_sha),
    )

    for job in skipped:
        print(f"SKIP {job.run_id} ({job.summary_path})")
    for job in pending:
        print(f"RUN  {job.run_id} :: {shlex.join(job.command)}")

    log.info(
        "Stage 1 matrix plan: total=%d pending=%d skipped=%d execute=%s",
        len(jobs),
        len(pending),
        len(skipped),
        bool(args.execute and not args.dry_run),
    )

    if not args.execute or args.dry_run:
        return 0

    failures = 0
    succeeded = 0
    for idx, job in enumerate(pending, start=1):
        log.info("[%d/%d] Running %s", idx, len(pending), job.run_id)
        result = subprocess.run(list(job.command), cwd=REPO_ROOT, check=False)
        if result.returncode != 0:
            failures += 1
            log.error("Job %s exited with returncode=%d", job.run_id, result.returncode)
            if args.stop_on_error:
                break
        else:
            succeeded += 1

    log.info(
        "Stage 1 matrix execution complete: succeeded=%d failed=%d skipped=%d",
        succeeded,
        failures,
        len(skipped),
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
