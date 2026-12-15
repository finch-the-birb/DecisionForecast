"""Stage 1 scoring, asymmetric conformal calibration, and econometric backtesting."""

from src.evaluation.asymmetric_cqr_aci import (
    CALIBRATION_MODES,
    UNIFIED_CAL_SCALE_MODES,
    AsymmetricCQRACIResult,
    ScoreScaleMode,
    TailShiftMode,
    UnifiedCalScaleMode,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_raw_passthrough,
    calibrate_panel_static_split_cqr,
    calibrate_series_asymmetric_cqr_aci,
    compute_shared_ewma_calibration_scale,
    evaluate_aci_gamma_grid,
    finite_sample_conformal_quantile,
)
from src.evaluation.econometric_tests import (
    VALID_HAC_MODES,
    HACMode,
    acerbi_szekely_z2,
    christoffersen_lr_cc,
    dynamic_quantile_oos_test,
    engle_manganelli_dq,
    holm_bonferroni,
    kupiec_lr_uc,
    model_confidence_set,
    newey_west_hac_var,
    non_overlapping_hmp_test,
    panel_diebold_mariano,
    panel_giacomini_white,
    select_newey_west_1994_lags,
    wilson_hmp,
)
from src.evaluation.oos_pipeline import (
    FoldPredictions,
    audit_stitched_oos_model,
    compare_stitched_oos_models,
    compute_basel_traffic_light_audit,
    compute_per_fold_oos_breakdown,
    run_oos_evaluation_and_emit_summary,
    stitch_calibrated_oos_folds,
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
    "CALIBRATION_MODES", "UNIFIED_CAL_SCALE_MODES", "VALID_HAC_MODES", "AsymmetricCQRACIResult", "FoldPredictions",
    "HACMode", "ScoreScaleMode", "TailShiftMode", "UnifiedCalScaleMode", "acerbi_szekely_z2", "audit_stitched_oos_model",
    "calibrate_panel_asymmetric_cqr_aci", "calibrate_panel_raw_passthrough", "calibrate_panel_static_split_cqr",
    "calibrate_series_asymmetric_cqr_aci", "christoffersen_lr_cc", "compare_stitched_oos_models",
    "compute_basel_traffic_light_audit", "compute_per_fold_oos_breakdown", "compute_shared_ewma_calibration_scale",
    "dynamic_quantile_oos_test", "engle_manganelli_dq", "evaluate_aci_gamma_grid", "evaluate_stage1_scores",
    "finite_sample_conformal_quantile", "holm_bonferroni", "kupiec_lr_uc", "mean_pinball", "model_confidence_set",
    "newey_west_hac_var", "non_overlapping_hmp_test", "panel_diebold_mariano", "panel_giacomini_white", "patton_fz0_loss",
    "run_oos_evaluation_and_emit_summary", "select_newey_west_1994_lags", "stitch_calibrated_oos_folds",
    "trapezoidal_crps", "trapezoidal_es", "weighted_quantile_loss", "wilson_hmp", "winkler_interval_score",
]
