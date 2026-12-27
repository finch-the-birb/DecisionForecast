"""Stage 2 Conformal Ellipsoidal SOCP contracts, configuration, and output dataclasses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, cast

import numpy as np

STAGE2_DEFAULT_QUANTILES: tuple[float, ...] = (
    0.005,
    0.01,
    0.015,
    0.025,
    0.035,
    0.05,
    0.075,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
    0.99,
)

CalibrationLevel = Literal["Cal-0", "Cal-1", "Cal-2", "Cal-3", "Cal-4", "Cal-5"]
PortfolioLevel = Literal["Port-0", "Port-1", "Port-2", "Port-3", "Port-4", "Port-5"]
ClassicalBaselineName = Literal[
    "equal_weight_1_n",
    "ledoit_wolf_min_var",
    "ledoit_wolf_min_var_capped",
    "gjr_garch_risk_parity",
    "ewma20_risk_parity",
    "hist_min_cvar",
    "hist_min_cvar_capped",
]
MeanMode = Literal["risk_only", "shrunk_mu"]
RadiusMode = Literal["projected_1d", "joint"]
RiskScaleSource = Literal[
    "quantile_spread",
    "sigma_h",
    "sigma_panel",
    "downside_es",
    "asymmetric_downside_blend",
]
ScaleFilterMode = Literal["ewma", "event_gated_ewma"]
LoraFitSplit = Literal["val1", "val2"]

CALIBRATION_LEVELS: tuple[CalibrationLevel, ...] = (
    "Cal-0",
    "Cal-1",
    "Cal-2",
    "Cal-3",
    "Cal-4",
    "Cal-5",
)
PORTFOLIO_LEVELS: tuple[PortfolioLevel, ...] = (
    "Port-0",
    "Port-1",
    "Port-2",
    "Port-3",
    "Port-4",
    "Port-5",
)
CLASSICAL_BASELINES: tuple[ClassicalBaselineName, ...] = (
    "equal_weight_1_n",
    "ledoit_wolf_min_var",
    "ledoit_wolf_min_var_capped",
    "gjr_garch_risk_parity",
    "ewma20_risk_parity",
    "hist_min_cvar",
    "hist_min_cvar_capped",
)
MEAN_MODES: tuple[MeanMode, ...] = ("risk_only", "shrunk_mu")
RADIUS_MODES: tuple[RadiusMode, ...] = ("projected_1d", "joint")
RISK_SCALE_SOURCES: tuple[RiskScaleSource, ...] = (
    "quantile_spread",
    "sigma_h",
    "sigma_panel",
    "downside_es",
    "asymmetric_downside_blend",
)
SCALE_FILTER_MODES: tuple[ScaleFilterMode, ...] = ("ewma", "event_gated_ewma")
LORA_FIT_SPLITS: tuple[LoraFitSplit, ...] = ("val1", "val2")
_LEGACY_IGNORED_KEYS: frozenset[str] = frozenset({"stage1_gamma", "unified_cal_scale", "tail_mode"})
_VALID_SOLVER_BACKENDS: frozenset[str] = frozenset({"auto", "native", "cvxpy"})


@dataclass(frozen=True)
class Stage2Config:
    """Immutable Stage 2 hyperparameters with GATE-2 locked defaults."""

    purge_bars: int = 9
    embargo_bars: int = 14
    cal_window: int = 250
    min_cov_samples: int = 30
    min_score_burnin: int = 60
    alpha: float = 0.10
    alpha_min: float = 1e-3
    alpha_max: float = 0.50
    pool_shrink_lambda: float = 0.75
    hac_mode: str = "auto_nw94"
    hln_adjust: bool = True
    aci_gamma: float = 0.005
    exo_aci_kappa: float = 0.15
    exo_aci_vol_weight: float = 0.5
    exo_aci_news_weight: float = 0.5
    horizon: int = 10
    rebalance_every: int = 5
    funnel_beta: float = 0.85
    mean_mode: MeanMode = "risk_only"
    risk_scale_source: RiskScaleSource = "quantile_spread"
    downside_es_eta: float = 0.5
    downside_es_alpha: float = 0.05
    scale_filter_mode: ScaleFilterMode = "ewma"
    scale_ewma_lambda: float = 0.0
    jump_gate_lambda_max: float = 0.90
    jump_gate_lambda_min: float = 0.15
    jump_gate_kappa: float = 3.0
    jump_gate_delta0: float = 0.25
    jump_gate_news_boost: float = 0.50
    mu_shrink_c: float = 0.25
    n_factors: int = 10
    psi_floor: float = 1e-4
    sigma_floor: float = 1e-4
    cov_shrinkage: float = 0.05
    adaptive_cov_shrinkage: bool = True
    eps_w: float = 1e-8
    eps_tc: float = 1e-4
    lambda_tc: float = 5e-4
    lambda_div: float = 1e-2
    w_max: float = 0.05
    markowitz_risk_aversion: float = 5.0
    tau_risk: float = 0.035
    radius_mode: RadiusMode = "projected_1d"
    projected_tau_risk: float = 0.035
    c_min: float = 0.0
    risk_free_annual: float = 0.0
    solver_backend: str = "auto"
    solver_tol: float = 1e-9
    solver_max_iter: int = 400
    cost_bps_grid: tuple[float, ...] = (0.0, 5.0, 10.0)
    bootstrap_reps: int = 5000
    bootstrap_block_len: int = 10
    seed: int = 42
    execution_lag_bars: int = 0
    use_ito_drift: bool = False
    enable_port5_lora: bool = False
    lora_fit_split: LoraFitSplit = "val2"
    lora_lambda_real: float = 0.0
    lora_rank: int = 4
    lora_alpha: float = 4.0
    lora_trust_rho: float = 0.25
    lora_lr: float = 5e-3
    lora_epochs: int = 15
    lora_val2_frac: float = 0.65
    use_radius_pid: bool = False
    radius_pid_lr: float = 0.05
    delisting_haircut: float = 0.0
    align_proj_rebalance_cadence: bool = True
    decouple_shrunk_mu_radius: bool = True
    include_port4_decomp: bool = False
    enable_lora_all_cals: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.cost_bps_grid, (str, bytes)) or not isinstance(self.cost_bps_grid, Sequence):
            raise TypeError(f"cost_bps_grid must be a sequence of floats, got {self.cost_bps_grid!r}")
        grid_tuple = tuple(float(x) for x in self.cost_bps_grid)
        object.__setattr__(self, "cost_bps_grid", grid_tuple)

        if self.purge_bars < 0 or self.embargo_bars < 0:
            raise ValueError(f"purge_bars and embargo_bars must be >= 0, got ({self.purge_bars}, {self.embargo_bars})")
        if self.cal_window < 2 or self.min_cov_samples < 2:
            raise ValueError(
                f"cal_window and min_cov_samples must be >= 2, got ({self.cal_window}, {self.min_cov_samples})"
            )
        if self.min_score_burnin < 1:
            raise ValueError(f"min_score_burnin must be >= 1, got {self.min_score_burnin}")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha}")
        if not (0.0 < self.alpha_min <= self.alpha_max < 1.0):
            raise ValueError(
                f"Require 0 < alpha_min <= alpha_max < 1, got ({self.alpha_min}, {self.alpha_max})"
            )
        if not (0.0 <= self.pool_shrink_lambda <= 1.0):
            raise ValueError(f"pool_shrink_lambda must lie in [0, 1], got {self.pool_shrink_lambda}")
        if self.aci_gamma < 0.0 or self.exo_aci_kappa < 0.0:
            raise ValueError(
                f"aci_gamma and exo_aci_kappa must be >= 0, got ({self.aci_gamma}, {self.exo_aci_kappa})"
            )
        if self.exo_aci_vol_weight < 0.0 or self.exo_aci_news_weight < 0.0:
            raise ValueError(
                "exo_aci_vol_weight and exo_aci_news_weight must be >= 0, "
                f"got ({self.exo_aci_vol_weight}, {self.exo_aci_news_weight})"
            )
        if self.horizon < 1 or self.rebalance_every < 1:
            raise ValueError(
                f"horizon and rebalance_every must be >= 1, got ({self.horizon}, {self.rebalance_every})"
            )
        if not (0.0 < self.funnel_beta <= 1.0):
            raise ValueError(f"funnel_beta must lie in (0, 1], got {self.funnel_beta}")
        if self.mean_mode not in MEAN_MODES:
            raise ValueError(f"mean_mode must be one of {MEAN_MODES}, got {self.mean_mode!r}")
        if self.risk_scale_source not in RISK_SCALE_SOURCES:
            raise ValueError(
                f"risk_scale_source must be one of {RISK_SCALE_SOURCES}, got {self.risk_scale_source!r}"
            )
        if (
            isinstance(self.downside_es_eta, bool)
            or not math.isfinite(self.downside_es_eta)
            or not (0.0 <= self.downside_es_eta <= 1.0)
        ):
            raise ValueError(
                f"downside_es_eta must be finite and lie in [0, 1], got {self.downside_es_eta!r}"
            )
        if (
            isinstance(self.downside_es_alpha, bool)
            or not math.isfinite(self.downside_es_alpha)
            or not (0.0 < self.downside_es_alpha < 0.5)
        ):
            raise ValueError(
                f"downside_es_alpha must be finite and lie in (0, 0.5), got {self.downside_es_alpha!r}"
            )
        if self.scale_filter_mode not in SCALE_FILTER_MODES:
            raise ValueError(
                f"scale_filter_mode must be one of {SCALE_FILTER_MODES}, got {self.scale_filter_mode!r}"
            )
        if (
            isinstance(self.scale_ewma_lambda, bool)
            or not math.isfinite(self.scale_ewma_lambda)
            or not (0.0 <= self.scale_ewma_lambda < 1.0)
        ):
            raise ValueError(
                f"scale_ewma_lambda must be finite and lie in [0, 1), got {self.scale_ewma_lambda!r}"
            )
        if (
            isinstance(self.jump_gate_lambda_max, bool)
            or not math.isfinite(self.jump_gate_lambda_max)
            or not (0.0 <= self.jump_gate_lambda_max < 1.0)
        ):
            raise ValueError(
                f"jump_gate_lambda_max must be finite and lie in [0, 1), got {self.jump_gate_lambda_max!r}"
            )
        if (
            isinstance(self.jump_gate_lambda_min, bool)
            or not math.isfinite(self.jump_gate_lambda_min)
            or not (0.0 <= self.jump_gate_lambda_min < 1.0)
        ):
            raise ValueError(
                f"jump_gate_lambda_min must be finite and lie in [0, 1), got {self.jump_gate_lambda_min!r}"
            )
        if self.jump_gate_lambda_min > self.jump_gate_lambda_max:
            raise ValueError(
                f"Require jump_gate_lambda_min <= jump_gate_lambda_max, "
                f"got ({self.jump_gate_lambda_min}, {self.jump_gate_lambda_max})"
            )
        if (
            isinstance(self.jump_gate_kappa, bool)
            or not math.isfinite(self.jump_gate_kappa)
            or self.jump_gate_kappa < 0.0
        ):
            raise ValueError(f"jump_gate_kappa must be finite and >= 0, got {self.jump_gate_kappa!r}")
        if (
            isinstance(self.jump_gate_delta0, bool)
            or not math.isfinite(self.jump_gate_delta0)
            or self.jump_gate_delta0 < 0.0
        ):
            raise ValueError(f"jump_gate_delta0 must be finite and >= 0, got {self.jump_gate_delta0!r}")
        if (
            isinstance(self.jump_gate_news_boost, bool)
            or not math.isfinite(self.jump_gate_news_boost)
            or self.jump_gate_news_boost < 0.0
        ):
            raise ValueError(
                f"jump_gate_news_boost must be finite and >= 0, got {self.jump_gate_news_boost!r}"
            )
        if not math.isfinite(self.mu_shrink_c) or self.mu_shrink_c < 0.0:
            raise ValueError(f"mu_shrink_c must be finite and >= 0, got {self.mu_shrink_c}")
        if self.n_factors < 1:
            raise ValueError(f"n_factors must be >= 1, got {self.n_factors}")
        if self.psi_floor <= 0.0 or self.sigma_floor <= 0.0:
            raise ValueError(f"psi_floor and sigma_floor must be > 0, got ({self.psi_floor}, {self.sigma_floor})")
        if not (0.0 <= self.cov_shrinkage < 1.0):
            raise ValueError(f"cov_shrinkage must lie in [0, 1), got {self.cov_shrinkage}")
        if self.eps_w <= 0.0 or self.eps_tc <= 0.0:
            raise ValueError(f"eps_w and eps_tc must be > 0, got ({self.eps_w}, {self.eps_tc})")
        if self.lambda_tc < 0.0 or self.lambda_div < 0.0:
            raise ValueError(f"lambda_tc and lambda_div must be >= 0, got ({self.lambda_tc}, {self.lambda_div})")
        if not math.isfinite(self.w_max) or not (0.0 < self.w_max <= 1.0):
            raise ValueError(f"w_max must be finite and lie in (0, 1], got {self.w_max}")
        if self.markowitz_risk_aversion <= 0.0:
            raise ValueError(f"markowitz_risk_aversion must be > 0, got {self.markowitz_risk_aversion}")
        if self.tau_risk <= 0.0 or not (0.0 <= self.c_min <= 1.0):
            raise ValueError(f"Require tau_risk > 0 and c_min in [0, 1], got ({self.tau_risk}, {self.c_min})")
        if self.radius_mode not in RADIUS_MODES:
            raise ValueError(f"radius_mode must be one of {RADIUS_MODES}, got {self.radius_mode!r}")
        if not math.isfinite(self.projected_tau_risk) or self.projected_tau_risk <= 0.0:
            raise ValueError(f"projected_tau_risk must be finite and > 0, got {self.projected_tau_risk}")
        if not math.isfinite(self.risk_free_annual):
            raise ValueError(f"risk_free_annual must be finite, got {self.risk_free_annual}")
        if self.solver_backend not in _VALID_SOLVER_BACKENDS:
            raise ValueError(
                f"solver_backend must be one of {sorted(_VALID_SOLVER_BACKENDS)}, got {self.solver_backend!r}"
            )
        if self.solver_tol <= 0.0 or self.solver_max_iter < 1:
            raise ValueError(
                f"Require solver_tol > 0 and solver_max_iter >= 1, got ({self.solver_tol}, {self.solver_max_iter})"
            )
        if not grid_tuple or any((not math.isfinite(c)) or c < 0.0 for c in grid_tuple):
            raise ValueError(f"cost_bps_grid must contain finite non-negative values, got {grid_tuple}")
        if self.bootstrap_reps < 1 or self.bootstrap_block_len < 1:
            raise ValueError(
                "bootstrap_reps and bootstrap_block_len must be >= 1, "
                f"got ({self.bootstrap_reps}, {self.bootstrap_block_len})"
            )
        if self.lora_rank not in (2, 4, 8):
            raise ValueError(f"lora_rank must be in (2, 4, 8), got {self.lora_rank}")
        if self.lora_alpha <= 0.0 or self.lora_trust_rho <= 0.0 or self.lora_lr <= 0.0:
            raise ValueError(
                "lora_alpha, lora_trust_rho, and lora_lr must be > 0, "
                f"got ({self.lora_alpha}, {self.lora_trust_rho}, {self.lora_lr})"
            )
        if self.lora_epochs < 1 or not (0.0 < self.lora_val2_frac < 1.0):
            raise ValueError(
                f"Require lora_epochs >= 1 and 0 < lora_val2_frac < 1, got ({self.lora_epochs}, {self.lora_val2_frac})"
            )
        if not isinstance(self.include_port4_decomp, bool):
            raise TypeError(f"include_port4_decomp must be a bool, got {self.include_port4_decomp!r}")
        if not isinstance(self.enable_lora_all_cals, bool):
            raise TypeError(f"enable_lora_all_cals must be a bool, got {self.enable_lora_all_cals!r}")
        if isinstance(self.execution_lag_bars, bool) or self.execution_lag_bars not in (0, 1):
            raise ValueError(f"execution_lag_bars must be 0 or 1, got {self.execution_lag_bars!r}")
        if not isinstance(self.use_ito_drift, bool):
            raise TypeError(f"use_ito_drift must be a bool, got {self.use_ito_drift!r}")
        if self.lora_fit_split not in LORA_FIT_SPLITS:
            raise ValueError(f"lora_fit_split must be one of {LORA_FIT_SPLITS}, got {self.lora_fit_split!r}")
        if (
            isinstance(self.lora_lambda_real, bool)
            or not math.isfinite(self.lora_lambda_real)
            or not (0.0 <= self.lora_lambda_real <= 1.0)
        ):
            raise ValueError(
                f"lora_lambda_real must be finite and lie in [0, 1], got {self.lora_lambda_real!r}"
            )
        if not isinstance(self.use_radius_pid, bool):
            raise TypeError(f"use_radius_pid must be a bool, got {self.use_radius_pid!r}")
        if (
            isinstance(self.radius_pid_lr, bool)
            or not math.isfinite(self.radius_pid_lr)
            or self.radius_pid_lr <= 0.0
        ):
            raise ValueError(f"radius_pid_lr must be finite and > 0, got {self.radius_pid_lr!r}")
        if (
            isinstance(self.delisting_haircut, bool)
            or not math.isfinite(self.delisting_haircut)
            or not (-1.0 <= self.delisting_haircut <= 0.0)
        ):
            raise ValueError(
                f"delisting_haircut must be finite and lie in [-1, 0], got {self.delisting_haircut!r}"
            )
        if not isinstance(self.align_proj_rebalance_cadence, bool):
            raise TypeError(
                f"align_proj_rebalance_cadence must be a bool, got {self.align_proj_rebalance_cadence!r}"
            )
        if not isinstance(self.decouple_shrunk_mu_radius, bool):
            raise TypeError(f"decouple_shrunk_mu_radius must be a bool, got {self.decouple_shrunk_mu_radius!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration into a JSON/YAML-friendly dictionary."""
        raw = asdict(self)
        raw["cost_bps_grid"] = [float(x) for x in self.cost_bps_grid]
        return raw

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> Stage2Config:
        """Build ``Stage2Config`` from flat mapping keys or a nested ``cfg['stage2']`` mapping."""
        if not isinstance(cfg, Mapping):
            raise TypeError(f"Expected Mapping for Stage2Config.from_mapping, got {type(cfg).__name__}")
        nested = cfg.get("stage2")
        source: Mapping[str, Any] = nested if isinstance(nested, Mapping) else cfg

        source_filtered = {k: v for k, v in source.items() if k not in _LEGACY_IGNORED_KEYS}
        valid_fields = {f.name: f for f in fields(cls)}
        unknown = set(source_filtered.keys()) - set(valid_fields.keys())
        if unknown:
            raise ValueError(f"Unknown Stage2Config fields: {sorted(unknown)}")

        int_fields = {
            "purge_bars",
            "embargo_bars",
            "cal_window",
            "min_cov_samples",
            "min_score_burnin",
            "horizon",
            "rebalance_every",
            "n_factors",
            "solver_max_iter",
            "bootstrap_reps",
            "bootstrap_block_len",
            "seed",
            "execution_lag_bars",
            "lora_rank",
            "lora_epochs",
        }
        bool_fields = {
            "hln_adjust",
            "adaptive_cov_shrinkage",
            "use_ito_drift",
            "enable_port5_lora",
            "use_radius_pid",
            "align_proj_rebalance_cadence",
            "decouple_shrunk_mu_radius",
            "include_port4_decomp",
            "enable_lora_all_cals",
        }
        str_fields = {
            "hac_mode",
            "mean_mode",
            "radius_mode",
            "risk_scale_source",
            "scale_filter_mode",
            "solver_backend",
            "lora_fit_split",
        }

        kwargs: dict[str, Any] = {}
        for key, val in source_filtered.items():
            if key == "cost_bps_grid":
                if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
                    raise TypeError(f"cost_bps_grid must be a sequence, got {val!r}")
                kwargs[key] = tuple(float(v) for v in val)
            elif key in bool_fields:
                if not isinstance(val, bool):
                    raise TypeError(f"Field {key!r} must be a bool, got {val!r}")
                kwargs[key] = bool(val)
            elif key in int_fields:
                if isinstance(val, bool) or not isinstance(val, int):
                    raise TypeError(f"Field {key!r} must be an int, got {val!r}")
                kwargs[key] = int(val)
            elif key in str_fields:
                if not isinstance(val, str):
                    raise TypeError(f"Field {key!r} must be a str, got {val!r}")
                if key == "mean_mode":
                    if val not in MEAN_MODES:
                        raise ValueError(f"mean_mode must be one of {MEAN_MODES}, got {val!r}")
                    kwargs[key] = cast(MeanMode, val)
                elif key == "radius_mode":
                    if val not in RADIUS_MODES:
                        raise ValueError(f"radius_mode must be one of {RADIUS_MODES}, got {val!r}")
                    kwargs[key] = cast(RadiusMode, val)
                elif key == "risk_scale_source":
                    if val not in RISK_SCALE_SOURCES:
                        raise ValueError(
                            f"risk_scale_source must be one of {RISK_SCALE_SOURCES}, got {val!r}"
                        )
                    kwargs[key] = cast(RiskScaleSource, val)
                elif key == "scale_filter_mode":
                    if val not in SCALE_FILTER_MODES:
                        raise ValueError(
                            f"scale_filter_mode must be one of {SCALE_FILTER_MODES}, got {val!r}"
                        )
                    kwargs[key] = cast(ScaleFilterMode, val)
                elif key == "lora_fit_split":
                    if val not in LORA_FIT_SPLITS:
                        raise ValueError(
                            f"lora_fit_split must be one of {LORA_FIT_SPLITS}, got {val!r}"
                        )
                    kwargs[key] = cast(LoraFitSplit, val)
                else:
                    kwargs[key] = str(val)
            else:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise TypeError(f"Field {key!r} must be numeric, got {val!r}")
                kwargs[key] = float(val)

        return cls(**kwargs)


@dataclass(frozen=True)
class PortfolioStepOutput:
    """Per-rebalance Stage 2 portfolio solution and diagnostics."""

    step_idx: int
    weights_simplex: np.ndarray
    leverage_c: float
    weights_risky: np.ndarray
    cash_weight: float
    radius: float
    alpha_t: float
    expected_return: float
    ellipsoid_sigma: float
    worst_case_loss: float
    one_way_turnover: float
    n_eff: float
    solver_ms: float
    covered_joint: bool | None = None
    covered_portfolio_bound: bool | None = None


@dataclass(frozen=True)
class Stage2BacktestSummary:
    """Aggregated economic, risk, and calibration summary for one Stage 2 backtest configuration."""

    strategy_name: str
    cal_level: str
    cost_bps: float
    rebalance_every: int
    mean_mode: str
    net_annual_return: float
    net_annual_vol: float
    net_sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var_5pct: float
    cvar_5pct: float
    avg_one_way_turnover: float
    avg_n_eff: float
    avg_leverage_c: float
    joint_coverage: float
    portfolio_bound_coverage: float
    avg_radius: float
    avg_solver_ms: float
    lw_pval_vs_ew: float
    lw_pval_vs_lw_minvar: float
    n_days: int
    n_rebalances: int
    lw_pval_vs_lw_minvar_capped: float = 1.0
    n_alpha_saturations: int = 0
    min_alpha_t: float = 0.0
    max_alpha_t: float = 0.0
    mean_proj_radius: float = 0.0
    mean_joint_radius: float = 0.0
    paired_lw_pvalues: dict[str, float] = field(default_factory=dict)
    rw_stepdown_pvalues: dict[str, float] = field(default_factory=dict)
    dsr: float | None = None
    mintrl: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics into plain JSON-compatible primitives."""
        return {
            "strategy_name": str(self.strategy_name),
            "cal_level": str(self.cal_level),
            "cost_bps": float(self.cost_bps),
            "rebalance_every": int(self.rebalance_every),
            "mean_mode": str(self.mean_mode),
            "net_annual_return": float(self.net_annual_return),
            "net_annual_vol": float(self.net_annual_vol),
            "net_sharpe": float(self.net_sharpe),
            "sortino": float(self.sortino),
            "max_drawdown": float(self.max_drawdown),
            "calmar": float(self.calmar),
            "var_5pct": float(self.var_5pct),
            "cvar_5pct": float(self.cvar_5pct),
            "avg_one_way_turnover": float(self.avg_one_way_turnover),
            "avg_n_eff": float(self.avg_n_eff),
            "avg_leverage_c": float(self.avg_leverage_c),
            "joint_coverage": float(self.joint_coverage),
            "portfolio_bound_coverage": float(self.portfolio_bound_coverage),
            "avg_radius": float(self.avg_radius),
            "avg_solver_ms": float(self.avg_solver_ms),
            "lw_pval_vs_ew": float(self.lw_pval_vs_ew),
            "lw_pval_vs_lw_minvar": float(self.lw_pval_vs_lw_minvar),
            "lw_pval_vs_lw_minvar_capped": float(self.lw_pval_vs_lw_minvar_capped),
            "n_days": int(self.n_days),
            "n_rebalances": int(self.n_rebalances),
            "n_alpha_saturations": int(self.n_alpha_saturations),
            "min_alpha_t": float(self.min_alpha_t),
            "max_alpha_t": float(self.max_alpha_t),
            "mean_proj_radius": float(self.mean_proj_radius),
            "mean_joint_radius": float(self.mean_joint_radius),
            "paired_lw_pvalues": {str(k): float(v) for k, v in self.paired_lw_pvalues.items()},
            "rw_stepdown_pvalues": {str(k): float(v) for k, v in self.rw_stepdown_pvalues.items()},
            "dsr": None if self.dsr is None else float(self.dsr),
            "mintrl": None if self.mintrl is None else float(self.mintrl),
        }


__all__ = [
    "CALIBRATION_LEVELS",
    "CLASSICAL_BASELINES",
    "LORA_FIT_SPLITS",
    "MEAN_MODES",
    "PORTFOLIO_LEVELS",
    "RADIUS_MODES",
    "RISK_SCALE_SOURCES",
    "SCALE_FILTER_MODES",
    "STAGE2_DEFAULT_QUANTILES",
    "CalibrationLevel",
    "ClassicalBaselineName",
    "LoraFitSplit",
    "MeanMode",
    "PortfolioLevel",
    "PortfolioStepOutput",
    "RadiusMode",
    "RiskScaleSource",
    "ScaleFilterMode",
    "Stage2BacktestSummary",
    "Stage2Config",
]
