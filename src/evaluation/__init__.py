"""Stage 1 scoring, asymmetric conformal calibration, and econometric backtesting."""

from src.evaluation.asymmetric_cqr_aci import (
    AsymmetricCQRACIResult,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_series_asymmetric_cqr_aci,
    finite_sample_conformal_quantile,
)
from src.evaluation.econometric_tests import (
    acerbi_szekely_z2,
    christoffersen_lr_cc,
    dynamic_quantile_oos_test,
    holm_bonferroni,
    kupiec_lr_uc,
    model_confidence_set,
    newey_west_hac_var,
    non_overlapping_hmp_test,
    panel_diebold_mariano,
    panel_giacomini_white,
    wilson_hmp,
)
from src.evaluation.metrics import (
    compute_delta_metrics,
    compute_metrics,
    directional_accuracy,
    mae,
    mse,
)
from src.evaluation.stage1_scoring import (
    evaluate_stage1_scores,
    mean_pinball,
    patton_fz0_loss,
    trapezoidal_crps,
    trapezoidal_es,
    weighted_quantile_loss,
    winkler_interval_score,
)

__all__ = [
    "AsymmetricCQRACIResult",
    "acerbi_szekely_z2",
    "calibrate_panel_asymmetric_cqr_aci",
    "calibrate_series_asymmetric_cqr_aci",
    "christoffersen_lr_cc",
    "compute_delta_metrics",
    "compute_metrics",
    "directional_accuracy",
    "dynamic_quantile_oos_test",
    "evaluate_stage1_scores",
    "finite_sample_conformal_quantile",
    "holm_bonferroni",
    "kupiec_lr_uc",
    "mae",
    "mean_pinball",
    "model_confidence_set",
    "mse",
    "newey_west_hac_var",
    "non_overlapping_hmp_test",
    "panel_diebold_mariano",
    "panel_giacomini_white",
    "patton_fz0_loss",
    "trapezoidal_crps",
    "trapezoidal_es",
    "weighted_quantile_loss",
    "wilson_hmp",
    "winkler_interval_score",
]
