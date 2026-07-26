"""
SHAP-based model explainability module -- PaperGrade AI.

Provides model-specific explanations using SHAP (SHapley Additive exPlanations)
for tree-based classifiers.

Phase 3 update (Hybrid Ensemble):
  - build_shap_explainer() now accepts either a plain sklearn model OR an
    EnsembleClassifierWrapper.  When an ensemble wrapper is passed, SHAP is
    computed on the PRIMARY model (model1) inside the ensemble.
  - All outputs are clearly labelled: SHAP explains the primary ensemble model;
    the FINAL prediction probability comes from the ensemble-weighted combination.
  - No other callers need to change — shap_explainer accepts clf directly.

Distinguishes between:
  1. Global SHAP: Mean |SHAP value| calculated across unseen test data.
  2. Local SHAP: Feature contributions for a single event / timestamp.
  3. Actionable (Controllable) vs Context (Quality/Process) features.

Design:
  - Uses shap.TreeExplainer on the primary tree-based model.
  - Class 1 (future_offspec = 1) SHAP values are extracted.
  - SHAP value > 0 means the feature pushes prediction toward HIGH RISK.
  - SHAP value < 0 means the feature pushes prediction toward SAFE.

IMPORTANT: SHAP explains the PRIMARY MODEL's prediction contribution.
  It is DISTINCT from Pearson correlation (historical statistical association).
  Final predictions are ensemble-weighted; SHAP shows the primary model only.
  Both SHAP and correlation may appear in the dashboard but must be labelled
  separately.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import CLASSIFIER_PATH, MODELS_DIR, OUTPUTS_DIR
from ml.prepare_features import FEATURE_LABELS

SHAP_EXPLAINER_PATH = MODELS_DIR / "shap_explainer.joblib"
SHAP_GLOBAL_PATH = OUTPUTS_DIR / "shap_global.json"

# Controllable setpoints/variables that operators can adjust directly
CONTROLLABLE_FEATURES = {
    "stock_flow", "filler_flow", "steam_pressure", "machine_speed",
    "stock_flow_error", "stock_flow_error_pct", "stock_flow_range_pos", "stock_flow_trend_1m", "stock_flow_trend_3m",
    "filler_flow_error", "filler_flow_error_pct", "filler_flow_range_pos", "filler_flow_trend_3m",
    "steam_pressure_error", "steam_pressure_error_pct", "steam_pressure_range_pos", "steam_pressure_trend_3m",
    "machine_speed_error", "machine_speed_error_pct", "machine_speed_range_pos", "machine_speed_trend_1m", "machine_speed_trend_3m",
}


def get_feature_category(feat: str) -> str:
    """Categorise feature as CONTROLLABLE (actionable knob) or CONTEXT (quality/state)."""
    return "CONTROLLABLE" if feat in CONTROLLABLE_FEATURES else "CONTEXT"


# ---------------------------------------------------------------------------
# SHAP explainer factory
# ---------------------------------------------------------------------------

def _extract_primary_model(clf):
    """
    Extract the underlying sklearn/xgb model for SHAP computation.

    If clf is an EnsembleClassifierWrapper (Phase 3), returns clf.model1
    (the primary model).  Otherwise, returns clf unchanged.

    This ensures backward compatibility: callers that pass a plain
    RandomForestClassifier still work without modification.
    """
    if hasattr(clf, "get_primary_model"):
        return clf.get_primary_model()
    return clf


def build_shap_explainer(clf) -> shap.TreeExplainer:
    """
    Build a shap.TreeExplainer for the given tree-based classifier.

    Phase 3: if clf is an EnsembleClassifierWrapper, SHAP is computed on
    the PRIMARY model (model1).  The caller should make clear that:
      - SHAP explains the primary ensemble model.
      - Final predictions come from the weighted ensemble.

    Prefers check_additivity=False to avoid slowdown on large forests.
    Compatible with shap >= 0.40 (handles both old list-based and new
    Explanation-object SHAP APIs).

    Args:
        clf : fitted classifier OR EnsembleClassifierWrapper

    Returns:
        shap.TreeExplainer instance (built on primary model)
    """
    primary = _extract_primary_model(clf)
    return shap.TreeExplainer(primary)


def _extract_class1_shap(shap_vals, n_samples: int, n_features: int) -> np.ndarray:
    """
    Robustly extract class-1 (risk=1) SHAP values regardless of shap version.

    shap >= 0.41 may return an Explanation object; older versions return a list
    of arrays or a 3-D array. This function normalises all cases.

    Returns:
        np.ndarray of shape (n_samples, n_features)
    """
    # Modern shap: Explanation object (has .values attribute)
    if hasattr(shap_vals, "values"):
        vals = shap_vals.values
        # Binary classifier: vals is (n_samples, n_features, 2) or (n_samples, n_features)
        if vals.ndim == 3:
            return vals[:, :, 1]
        return vals

    # Legacy list: [class_0_array, class_1_array]
    if isinstance(shap_vals, list):
        return np.array(shap_vals[1])

    # 3-D numpy array
    if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        return shap_vals[:, :, 1]

    # 2-D numpy array (single output or already class-1 slice)
    return np.array(shap_vals)


# ---------------------------------------------------------------------------
# Global SHAP calculation
# ---------------------------------------------------------------------------

def compute_global_shap(
    clf,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    max_samples: int = 500,
) -> pd.DataFrame:
    """
    Compute mean |SHAP value| on a subset of unseen test data.

    Global SHAP = mean(|SHAP|) across test rows. This represents the average
    feature contribution magnitude to the model's output (NOT Pearson correlation).

    Args:
        clf          : fitted RandomForestClassifier
        test_df      : unseen test DataFrame (never seen during training)
        feature_cols : ordered list of feature column names
        max_samples  : cap to keep computation fast

    Returns:
        DataFrame sorted by mean_abs_shap descending, with columns:
          feature, label, mean_abs_shap, category, rank
    """
    explainer = build_shap_explainer(clf)
    sample_df = test_df[feature_cols].dropna()
    if len(sample_df) > max_samples:
        sample_df = sample_df.sample(max_samples, random_state=42)

    X_sample = sample_df.values
    n_samples, n_features = X_sample.shape

    shap_vals = explainer.shap_values(X_sample)
    vals_class1 = _extract_class1_shap(shap_vals, n_samples, n_features)

    mean_abs = np.mean(np.abs(vals_class1), axis=0)

    records = []
    for col, score in zip(feature_cols, mean_abs):
        records.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col.replace("_", " ").title()),
            "mean_abs_shap": float(score),
            "category": get_feature_category(col),
        })

    res_df = pd.DataFrame(records).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    res_df["rank"] = res_df.index + 1

    # Save to disk as reusable artifact
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SHAP_GLOBAL_PATH, "w") as f:
        json.dump(res_df.to_dict(orient="records"), f, indent=2)

    return res_df


def load_global_shap() -> pd.DataFrame:
    """Load cached global SHAP dataframe from JSON artifact."""
    if SHAP_GLOBAL_PATH.exists():
        try:
            with open(SHAP_GLOBAL_PATH) as f:
                data = json.load(f)
            return pd.DataFrame(data)
        except Exception:
            pass
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Local / Event-Level SHAP
# ---------------------------------------------------------------------------

def get_local_shap_explanation(
    feature_row: dict[str, Any] | pd.Series,
    clf,
    feature_cols: list[str],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """
    Compute local SHAP feature contributions for a single process state.

    LOCAL SHAP: How much each feature pushed THIS specific prediction toward
    HIGH RISK (positive) or SAFE (negative). This is model-specific and
    should NOT be described as correlation.

    Returns a list of dicts ordered by |SHAP value| descending, with:
      - feature: raw name
      - label: human-readable name
      - current_value: numerical value in feature_row
      - shap_value: signed contribution to risk (+ = risk up, - = safe down)
      - abs_shap: magnitude |shap_value|
      - direction: "RISK_UP" if shap_value > 0 else "RISK_DOWN"
      - impact_tier: "HIGH" (top 3), "MEDIUM" (next 3), "LOW" (rest)
      - category: "CONTROLLABLE" vs "CONTEXT"
    """
    if isinstance(feature_row, pd.Series):
        row_dict = feature_row.to_dict()
    else:
        row_dict = dict(feature_row)

    X = np.array([[row_dict[c] for c in feature_cols]])
    explainer = build_shap_explainer(clf)
    shap_vals = explainer.shap_values(X)
    vals_class1 = _extract_class1_shap(shap_vals, 1, len(feature_cols))

    # vals_class1 is (1, n_features)
    if vals_class1.ndim == 2:
        class1_row = vals_class1[0]
    else:
        class1_row = vals_class1

    entries = []
    for col, s_val in zip(feature_cols, class1_row):
        s_float = float(s_val)
        entries.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col.replace("_", " ").title()),
            "current_value": float(row_dict.get(col, 0.0)),
            "shap_value": round(s_float, 5),
            "abs_shap": round(abs(s_float), 5),
            "direction": "RISK_UP" if s_float > 0 else "RISK_DOWN",
            "category": get_feature_category(col),
        })

    # Sort by magnitude
    entries.sort(key=lambda x: x["abs_shap"], reverse=True)

    # Assign tiers
    for idx, item in enumerate(entries[:top_n]):
        if idx < 3:
            item["impact_tier"] = "HIGH"
        elif idx < 6:
            item["impact_tier"] = "MEDIUM"
        else:
            item["impact_tier"] = "LOW"

    return entries[:top_n]
