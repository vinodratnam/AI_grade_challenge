"""
Prediction service module -- PaperGrade AI.

Provides a clean, reusable interface for loading trained models and
making predictions from a feature row.  This module is designed to be
imported by the Streamlit dashboard and FastAPI layer.

Phase 3 (Hybrid Ensemble):
- load_models() now attempts to load the trained hybrid ensemble from disk.
  If the ensemble exists, it returns EnsembleClassifier/RegressorWrapper
  objects that implement the same sklearn interface (predict_proba / predict).
  If the ensemble is NOT yet trained, it falls back transparently to the
  original RandomForest models so existing functionality is never broken.
- predict_state() is UNCHANGED in signature and return structure.
  New field: 'ensemble_info' is appended to the result dict when ensemble
  is active (model names, weights, threshold).
- All downstream consumers (API, dashboard, recommendation engine, SHAP)
  continue to call predict_state(row, clf, reg, feature_cols) identically.

Phase 2.1 fixes retained:
- predicted_deviation_pct uses FUTURE setpoint when available.
- Added forecast_consistency field and operator_message.

Usage:
    from ml.predictor import load_models, predict_state
    clf, reg, feature_cols = load_models()
    result = predict_state(feature_row_dict, clf, reg, feature_cols)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    CLASSIFIER_PATH,
    ENSEMBLE_CLF_PATH,
    ENSEMBLE_REG_PATH,
    FEATURE_COLS_PATH,
    OFFSPEC_THRESHOLD_PCT,
    REGRESSOR_PATH,
    RISK_SAFE_MAX,
    RISK_WARNING_MAX,
)


# ---------------------------------------------------------------------------
# Risk level labels
# ---------------------------------------------------------------------------
RISK_SAFE = "SAFE"
RISK_WARNING = "WARNING"
RISK_HIGH = "HIGH RISK"

# Forecast consistency values
CONSISTENT_RISK = "CONSISTENT_RISK"
CONSISTENT_SAFE = "CONSISTENT_SAFE"
MODEL_DISAGREEMENT = "MODEL_DISAGREEMENT"


def risk_level_from_probability(prob: float) -> str:
    """Convert a risk probability [0, 1] to a labelled risk level."""
    if prob < RISK_SAFE_MAX:
        return RISK_SAFE
    if prob < RISK_WARNING_MAX:
        return RISK_WARNING
    return RISK_HIGH


def _forecast_consistency(risk_prob: float, predicted_dev_pct: float) -> tuple[str, str]:
    """
    Evaluate whether the classifier risk signal and the regression point
    forecast agree on whether a violation is expected.

    Returns:
        (consistency_label, operator_message)

    Rules:
        CONSISTENT_RISK      -- classifier >= WARNING threshold AND regression
                                predicts deviation > offspec threshold
        CONSISTENT_SAFE      -- classifier < WARNING threshold AND regression
                                predicts deviation within spec
        MODEL_DISAGREEMENT   -- classifier and regression point in opposite
                                directions (communicated honestly to operator)
    """
    classifier_risky = risk_prob >= RISK_WARNING_MAX          # >= 70%
    regression_offspec = abs(predicted_dev_pct) > OFFSPEC_THRESHOLD_PCT

    if classifier_risky and regression_offspec:
        return (
            CONSISTENT_RISK,
            (
                f"Both models agree: Basis Weight is likely to exceed the "
                f"specification limit within approximately 3 minutes. "
                f"Predicted deviation: {predicted_dev_pct:+.2f}%."
            ),
        )
    elif not classifier_risky and not regression_offspec:
        return (
            CONSISTENT_SAFE,
            (
                f"Both models indicate safe operation ahead. "
                f"Predicted deviation in 3 minutes: {predicted_dev_pct:+.2f}%."
            ),
        )
    elif classifier_risky and not regression_offspec:
        return (
            MODEL_DISAGREEMENT,
            (
                f"Elevated off-spec risk detected from process dynamics "
                f"({risk_prob*100:.0f}% risk probability), although the "
                f"point forecast remains within specification "
                f"({predicted_dev_pct:+.2f}% predicted deviation). "
                f"This may indicate a borderline case or that the violation "
                f"occurs in the t+1 or t+2 window rather than exactly at t+3. "
                f"Monitor closely and consider pre-emptive adjustment."
            ),
        )
    else:
        # regression_offspec but classifier not risky -- unusual but possible
        return (
            MODEL_DISAGREEMENT,
            (
                f"Point forecast indicates a potential deviation "
                f"({predicted_dev_pct:+.2f}%) but overall risk probability "
                f"is moderate ({risk_prob*100:.0f}%). Monitor closely."
            ),
        )


# ---------------------------------------------------------------------------
# Model loading — ensemble-aware with RF fallback
# ---------------------------------------------------------------------------

def load_models() -> tuple:
    """
    Load trained models and return (clf_wrapper, reg_wrapper, feature_cols).

    Priority:
      1. Hybrid ensemble (ensemble_classifier.joblib + ensemble_regressor.joblib)
         → Returns EnsembleClassifierWrapper / EnsembleRegressorWrapper objects
           that have identical predict_proba() / predict() interfaces to sklearn.
      2. Fallback: original RandomForest models (risk_classifier.joblib +
         basis_weight_regressor.joblib) if ensemble not yet trained.

    Returns:
        clf           : classifier (ensemble wrapper or RandomForestClassifier)
        reg           : regressor  (ensemble wrapper or RandomForestRegressor)
        feature_cols  : list[str] of feature column names
    """
    feature_cols = joblib.load(FEATURE_COLS_PATH) if FEATURE_COLS_PATH.exists() else None

    # --- Try ensemble first ---
    if ENSEMBLE_CLF_PATH.exists() and ENSEMBLE_REG_PATH.exists():
        try:
            clf_payload = joblib.load(ENSEMBLE_CLF_PATH)
            reg_payload = joblib.load(ENSEMBLE_REG_PATH)

            # Import wrapper classes from ensemble_trainer
            from ml.ensemble_trainer import (
                EnsembleClassifierWrapper,
                EnsembleRegressorWrapper,
            )

            clf = EnsembleClassifierWrapper(
                model1=clf_payload["model1"],
                model2=clf_payload["model2"],
                w1=clf_payload["w1"],
                w2=clf_payload["w2"],
                threshold=clf_payload["threshold"],
                model1_name=clf_payload.get("model1_name", "model1"),
                model2_name=clf_payload.get("model2_name", "model2"),
                feature_names=clf_payload.get("feature_names", feature_cols or []),
            )
            reg = EnsembleRegressorWrapper(
                model1=reg_payload["model1"],
                model2=reg_payload["model2"],
                w1=reg_payload["w1"],
                w2=reg_payload["w2"],
                model1_name=reg_payload.get("model1_name", "model1"),
                model2_name=reg_payload.get("model2_name", "model2"),
                feature_names=reg_payload.get("feature_names", feature_cols or []),
            )
            feat_cols = clf_payload.get("feature_names", feature_cols)
            return clf, reg, feat_cols

        except Exception as e:
            print(f"[predictor] Warning: ensemble load failed ({e}). Falling back to RF.")

    # --- Fallback: original RF models ---
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found at {CLASSIFIER_PATH}. "
            "Run: python -m ml.ensemble_trainer"
        )
    if not REGRESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Regressor not found at {REGRESSOR_PATH}. "
            "Run: python -m ml.ensemble_trainer"
        )

    clf = joblib.load(CLASSIFIER_PATH)
    reg = joblib.load(REGRESSOR_PATH)
    feature_cols = joblib.load(FEATURE_COLS_PATH)
    return clf, reg, feature_cols


# ---------------------------------------------------------------------------
# Core prediction function — UNCHANGED SIGNATURE
# ---------------------------------------------------------------------------

def predict_state(
    feature_row: dict[str, Any] | pd.Series,
    clf,
    reg,
    feature_cols: list[str],
) -> dict[str, Any]:
    """
    Make a prediction for a single process state.

    Args:
        feature_row  : dict or pd.Series containing at minimum all feature_cols
                       plus metadata fields: basis_weight, basis_weight_setpoint,
                       future_bw_setpoint (optional -- used for correct deviation
                       display when available).
        clf          : trained risk classifier (ensemble wrapper or RF)
        reg          : trained BW regressor (ensemble wrapper or RF)
        feature_cols : ordered list of feature column names

    Returns:
        dict with prediction results, risk assessment, and forecast consistency.
        When ensemble is active, 'ensemble_info' field is included.

    KEY PRESERVED (Phase 2.1):
        predicted_deviation_pct is computed against the FUTURE setpoint
        (future_bw_setpoint at t+3) when available, NOT the current setpoint.
        This aligns the regression display with what the classifier was trained
        to detect.

    Phase 3 note:
        Final predictions come from the real trained hybrid ensemble.
        SHAP explains the primary model; the docstring / output makes clear
        that the final prediction is ensemble-weighted.
    """
    if isinstance(feature_row, pd.Series):
        row = feature_row.to_dict()
    else:
        row = dict(feature_row)

    # Build feature vector
    X = np.array([[row[c] for c in feature_cols]])

    risk_prob = float(clf.predict_proba(X)[0, 1])
    predicted_bw = float(reg.predict(X)[0])

    # Current state
    current_bw = float(row.get("basis_weight", np.nan))
    current_setpoint = float(row.get("basis_weight_setpoint", np.nan))

    # FUTURE setpoint: use future_bw_setpoint if available (from ml_features.csv).
    # Falls back to current setpoint when running in real-time without
    # a pre-computed ramp estimate.
    future_setpoint_raw = row.get("future_bw_setpoint", None)
    if future_setpoint_raw is not None and not np.isnan(float(future_setpoint_raw)):
        future_setpoint = float(future_setpoint_raw)
        setpoint_used = "future"
    else:
        future_setpoint = current_setpoint
        setpoint_used = "current"  # fallback -- less accurate

    # Predicted deviation against the correct (future) setpoint
    if not np.isnan(future_setpoint) and future_setpoint != 0:
        predicted_dev_pct = (predicted_bw - future_setpoint) / future_setpoint * 100.0
    else:
        predicted_dev_pct = np.nan

    # Current spec limits based on CURRENT setpoint
    current_upper_spec = current_setpoint * (1 + OFFSPEC_THRESHOLD_PCT / 100) if not np.isnan(current_setpoint) else np.nan
    current_lower_spec = current_setpoint * (1 - OFFSPEC_THRESHOLD_PCT / 100) if not np.isnan(current_setpoint) else np.nan

    # Spec limits based on FUTURE setpoint
    upper_spec = future_setpoint * (1 + OFFSPEC_THRESHOLD_PCT / 100) if not np.isnan(future_setpoint) else np.nan
    lower_spec = future_setpoint * (1 - OFFSPEC_THRESHOLD_PCT / 100) if not np.isnan(future_setpoint) else np.nan

    # Current deviation against current setpoint (for display)
    if not np.isnan(current_setpoint) and current_setpoint != 0:
        current_dev_pct = (current_bw - current_setpoint) / current_setpoint * 100.0
    else:
        current_dev_pct = np.nan

    # Forecast consistency check
    if not np.isnan(predicted_dev_pct):
        consistency, operator_message = _forecast_consistency(risk_prob, predicted_dev_pct)
    else:
        consistency = "UNKNOWN"
        operator_message = "Insufficient data to assess forecast consistency."

    # Ensemble metadata (included when ensemble wrapper is active)
    ensemble_info = None
    if hasattr(clf, "model1_name"):
        ensemble_info = {
            "clf_model1": clf.model1_name,
            "clf_model2": clf.model2_name,
            "clf_w1": clf.w1,
            "clf_w2": clf.w2,
            "clf_threshold": clf.threshold,
            "shap_note": (
                "SHAP explains the primary ensemble model. "
                "Final prediction is ensemble-weighted."
            ),
        }
    if hasattr(reg, "model1_name") and ensemble_info is not None:
        ensemble_info["reg_model1"] = reg.model1_name
        ensemble_info["reg_model2"] = reg.model2_name
        ensemble_info["reg_w1"] = reg.w1
        ensemble_info["reg_w2"] = reg.w2

    result = {
        # Current state
        "current_basis_weight": round(current_bw, 3),
        "current_setpoint": round(current_setpoint, 3),
        "current_deviation_pct": round(current_dev_pct, 3) if not np.isnan(current_dev_pct) else None,
        "current_lower_spec_limit": round(current_lower_spec, 3),
        "current_upper_spec_limit": round(current_upper_spec, 3),
        # Future spec limits (based on future setpoint)
        "future_setpoint": round(future_setpoint, 3),
        "future_lower_spec_limit": round(lower_spec, 3),
        "future_upper_spec_limit": round(upper_spec, 3),
        "upper_spec_limit": round(upper_spec, 3),
        "lower_spec_limit": round(lower_spec, 3),
        "setpoint_used": setpoint_used,
        # Predictions — from REAL trained hybrid ensemble (Phase 3)
        "predicted_basis_weight_3m": round(predicted_bw, 3),
        "predicted_deviation_pct": round(predicted_dev_pct, 4) if not np.isnan(predicted_dev_pct) else None,
        "risk_probability": round(risk_prob, 4),
        "risk_level": risk_level_from_probability(risk_prob),
        # Consistency assessment
        "forecast_consistency": consistency,
        "operator_message": operator_message,
        # Metadata (if available)
        "minute": row.get("minute"),
        "from_grade": row.get("from_grade"),
        "to_grade": row.get("to_grade"),
        "transition_id": row.get("transition_id"),
    }

    if ensemble_info is not None:
        result["ensemble_info"] = ensemble_info

    return result


def predict_batch(
    feature_df: pd.DataFrame,
    clf,
    reg,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Make predictions for a DataFrame of feature rows.
    Returns a copy with added prediction columns.
    Uses future_bw_setpoint when available for correct deviation display.
    Works with both ensemble wrappers and plain sklearn models.
    """
    X = feature_df[feature_cols].values
    risk_prob = clf.predict_proba(X)[:, 1]
    predicted_bw = reg.predict(X)

    result = feature_df.copy()
    result["risk_probability"] = risk_prob
    result["risk_level"] = [risk_level_from_probability(p) for p in risk_prob]
    result["predicted_basis_weight_3m"] = predicted_bw

    # Use future setpoint when available, else current setpoint
    if "future_bw_setpoint" in result.columns:
        denom = result["future_bw_setpoint"].replace(0, np.nan)
    else:
        denom = result["basis_weight_setpoint"].replace(0, np.nan)

    result["predicted_deviation_pct"] = (predicted_bw - denom) / denom * 100.0
    return result
