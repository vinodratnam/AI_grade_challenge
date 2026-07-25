"""
Recommendation engine -- PaperGrade AI.

Strategy: Historical Successful Transition Retrieval + Recipe Safety + ML Validation.

For a given risky operating state, the engine:
  1. Retrieves the most similar SUCCESSFUL historical transitions (training-only).
  2. Computes candidate setpoints as a similarity-weighted average of their
     controllable parameter values.
  3. Clamps candidates to recipe limits and limits maximum change size.
  4. Builds a what-if feature vector reflecting the proposed adjustments.
  5. Runs the ML models on the what-if vector to estimate risk after.
  6. Accepts the recommendation ONLY if risk improves.
  7. Returns structured output with source tags and evidence.

Controllable parameters: stock_flow, filler_flow, steam_pressure, machine_speed.
Quality measurements (basis_weight, moisture, ash, caliper) are NOT directly
recommended -- they are outcomes, not operator-controlled setpoints.

Change limit rule:
  Maximum single recommendation change = MAX_CHANGE_FRACTION * (recipe_max - recipe_min).
  Default = 0.12 (12% of recipe operating range).
  This prevents unrealistic step changes extracted from historical data.

All outputs are labeled as model-estimated what-if simulations.
Positive improvement is required; fabricated improvements are never returned.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import OFFSPEC_THRESHOLD_PCT, RISK_WARNING_MAX
from ml.predictor import predict_state, risk_level_from_probability
from ml.prepare_features import FEATURE_COLS

# ---------------------------------------------------------------------------
# Controllable parameter configuration
# ---------------------------------------------------------------------------
CONTROLLABLE_PARAMS = ["stock_flow", "filler_flow", "steam_pressure", "machine_speed"]

# Maximum allowable single-step change as fraction of the full recipe range.
# 0.12 = 12% of (recipe_max - recipe_min). Keeps recommendations realistic.
MAX_CHANGE_FRACTION = 0.12

# Minimum risk improvement required to accept a recommendation.
MIN_RISK_IMPROVEMENT = 0.05  # at least 5 percentage points better

# Minimum successful historical transitions needed to generate a recommendation.
MIN_SUCCESS_SAMPLES = 1


# ---------------------------------------------------------------------------
# Safety / clamping utilities
# ---------------------------------------------------------------------------

def clamp_to_recipe(value: float, lo: float, hi: float) -> float:
    """Clamp a value to [lo, hi] recipe limits."""
    return float(np.clip(value, lo, hi))


def limit_change(
    recommended: float,
    current: float,
    lo: float,
    hi: float,
    max_fraction: float = MAX_CHANGE_FRACTION,
) -> float:
    """
    Ensure the recommended value does not change by more than
    max_fraction * (hi - lo) from the current operating value.
    The result is always clamped to [lo, hi].
    """
    span = hi - lo
    if span <= 0:
        return clamp_to_recipe(recommended, lo, hi)
    max_delta = max_fraction * span
    delta = recommended - current
    if abs(delta) > max_delta:
        recommended = current + np.sign(delta) * max_delta
    return clamp_to_recipe(recommended, lo, hi)


def within_recipe_limits(value: float, lo: float, hi: float, tol: float = 1e-6) -> bool:
    """Return True if value is within [lo, hi] within tolerance."""
    return (lo - tol) <= value <= (hi + tol)


# ---------------------------------------------------------------------------
# What-if feature vector construction
# ---------------------------------------------------------------------------

def build_whatif_row(
    current_row: dict[str, Any],
    recommended_values: dict[str, float],
) -> dict[str, Any]:
    """
    Build a modified feature row reflecting the recommended controllable values.

    Features that change:
      - Direct values: stock_flow, filler_flow, steam_pressure, machine_speed
      - Error features: {var}_error, {var}_error_pct
      - Limit proximity: {var}_range_pos

    Features that do NOT change (backward-looking, cannot alter the past):
      - All *_trend_3m, basis_weight_delta_1m (historical process trajectory)
      - basis_weight, moisture, ash, caliper (quality measurements)
      - minute, progress, from_grade, to_grade, transition_id
      - future_* columns (targets, not features)
    """
    whatif = dict(current_row)
    for param, new_val in recommended_values.items():
        lo = float(current_row.get(f"{param}_min", 0))
        hi = float(current_row.get(f"{param}_max", 1))
        target_midpoint = (lo + hi) / 2.0

        whatif[param] = new_val
        error = new_val - target_midpoint
        whatif[f"{param}_error"] = error
        if target_midpoint != 0:
            whatif[f"{param}_error_pct"] = error / target_midpoint * 100.0
        else:
            whatif[f"{param}_error_pct"] = 0.0
        span = hi - lo
        if span > 0:
            whatif[f"{param}_range_pos"] = float(np.clip((new_val - lo) / span, 0.0, 1.0))
        else:
            whatif[f"{param}_range_pos"] = 0.5

    return whatif


# ---------------------------------------------------------------------------
# Core recommendation engine
# ---------------------------------------------------------------------------

def generate_recommendation(
    current_row: dict[str, Any] | pd.Series,
    clf,
    reg,
    feature_cols: list[str],
    retriever,
    train_df: pd.DataFrame,
    n_candidates: int = 10,
) -> dict[str, Any] | None:
    """
    Generate a corrective setpoint recommendation for a risky operating state.

    Args:
        current_row   : current process state (must include all FEATURE_COLS +
                        recipe limit columns + metadata)
        clf           : trained risk classifier
        reg           : trained BW regressor
        feature_cols  : ordered list of feature column names
        retriever     : fitted HistoricalRetriever
        train_df      : training data pool (used for context only; retriever
                        already enforces training-only retrieval)
        n_candidates  : number of historical candidates to retrieve

    Returns:
        dict with recommendation details, or None if no validated improvement
        could be found.
    """
    if isinstance(current_row, pd.Series):
        current_row = current_row.to_dict()
    else:
        current_row = dict(current_row)

    transition_id = current_row.get("transition_id")

    # ------------------------------------------------------------------ #
    # 1. Baseline prediction (before)                                     #
    # ------------------------------------------------------------------ #
    pred_before = predict_state(current_row, clf, reg, feature_cols)
    risk_before = pred_before["risk_probability"]
    bw_before = pred_before["predicted_basis_weight_3m"]

    # Only recommend when risk is elevated
    if risk_before < 0.35:
        return {
            "status": "no_action_needed",
            "message": "No corrective action currently recommended. Risk level is acceptable.",
            "risk_before": risk_before,
            "risk_level_before": pred_before["risk_level"],
        }

    # ------------------------------------------------------------------ #
    # 2. Retrieve similar historical states (training-only, unique IDs)   #
    # ------------------------------------------------------------------ #
    similar = retriever.retrieve(
        current_row,
        current_transition_id=transition_id,
        prefer_successful=False,
        n=n_candidates,
    )

    # Filter to successful transitions
    if "transition_success" in similar.columns:
        successful = similar[similar["transition_success"] == True].copy()
    else:
        successful = similar.copy()

    if len(successful) < MIN_SUCCESS_SAMPLES:
        return {
            "status": "insufficient_evidence",
            "message": (
                "No validated corrective recommendation found for the current state. "
                "Insufficient successful historical matches."
            ),
            "risk_before": risk_before,
            "risk_level_before": pred_before["risk_level"],
        }

    # Use top 5 unique successful transitions for recommendation
    top_successful = successful.head(5)

    # ------------------------------------------------------------------ #
    # 3. Generate candidate setpoints                                      #
    # ------------------------------------------------------------------ #
    # Strategy: similarity-weighted average of successful states'
    # controllable parameter values. This grounds recommendations in
    # actual historical evidence.
    candidate_values: dict[str, float] = {}
    recommendation_entries = []
    all_within_limits = True

    weights = top_successful["similarity_score"].values
    if weights.sum() == 0:
        weights = np.ones(len(weights)) / len(weights)
    else:
        weights = weights / weights.sum()

    for param in CONTROLLABLE_PARAMS:
        if param not in top_successful.columns:
            continue
        param_values = top_successful[param].values
        if np.all(np.isnan(param_values)):
            continue

        weighted_target = float(np.nansum(param_values * weights[:len(param_values)]))

        lo = float(current_row.get(f"{param}_min", weighted_target * 0.8))
        hi = float(current_row.get(f"{param}_max", weighted_target * 1.2))
        current_val = float(current_row.get(param, weighted_target))

        # Apply change limit then recipe clamp
        recommended_val = limit_change(weighted_target, current_val, lo, hi, MAX_CHANGE_FRACTION)
        candidate_values[param] = recommended_val

        change = recommended_val - current_val
        within = within_recipe_limits(recommended_val, lo, hi)
        if not within:
            all_within_limits = False

        # Get local SHAP drivers for attribution
        try:
            from intelligence.shap_explainer import get_local_shap_explanation
            shap_local = get_local_shap_explanation(current_row, clf, feature_cols, top_n=10)
            shap_drivers = {
                item["feature"]: item for item in shap_local
                if item["direction"] == "RISK_UP" and item["impact_tier"] in ("HIGH", "MEDIUM")
            }
        except Exception:
            shap_drivers = {}

        is_shap_driver = any(param in feat for feat in shap_drivers)

        # Get impact from classifier feature importances
        from intelligence.impact_analysis import get_feature_importances
        fi = get_feature_importances(clf)
        param_features = fi[fi["feature"].str.startswith(param)]["impact"]
        impact = param_features.iloc[0] if not param_features.empty else "MEDIUM"

        sources = []
        if is_shap_driver:
            sources.append("SHAP DRIVER")
        sources.extend([
            "HISTORICAL EVIDENCE",
            "RECIPE SAFE",
            "WHAT-IF VALIDATED",
        ])

        # Only include if there's a meaningful change
        if abs(change) > 0.01:
            recommendation_entries.append({
                "parameter": param,
                "parameter_label": param.replace("_", " ").title(),
                "current": round(current_val, 3),
                "recommended": round(recommended_val, 3),
                "change": round(change, 3),
                "change_pct": round(change / current_val * 100, 2) if current_val != 0 else 0.0,
                "recipe_min": round(lo, 3),
                "recipe_max": round(hi, 3),
                "impact": str(impact),
                "within_recipe_limits": within,
                "is_shap_driver": is_shap_driver,
                "source": sources,
            })

    if not recommendation_entries:
        return {
            "status": "no_change_needed",
            "message": (
                "No validated corrective recommendation found. "
                "Current values are already close to successful historical states."
            ),
            "risk_before": risk_before,
            "risk_level_before": pred_before["risk_level"],
        }

    # ------------------------------------------------------------------ #
    # 4. What-if validation                                                #
    # ------------------------------------------------------------------ #
    whatif_row = build_whatif_row(current_row, candidate_values)
    pred_after = predict_state(whatif_row, clf, reg, feature_cols)
    risk_after = pred_after["risk_probability"]
    bw_after = pred_after["predicted_basis_weight_3m"]

    risk_reduction = risk_before - risk_after
    risk_level_after = pred_after["risk_level"]

    # ------------------------------------------------------------------ #
    # 5. Fallback: if no improvement, try more aggressive approach         #
    # ------------------------------------------------------------------ #
    if risk_reduction < MIN_RISK_IMPROVEMENT:
        # Try: use only the single best successful match
        if len(top_successful) > 0:
            best = top_successful.iloc[0]
            candidate_values_v2: dict[str, float] = {}
            entries_v2 = []
            for param in CONTROLLABLE_PARAMS:
                if param not in best.index:
                    continue
                lo = float(current_row.get(f"{param}_min", float(best[param]) * 0.8))
                hi = float(current_row.get(f"{param}_max", float(best[param]) * 1.2))
                current_val = float(current_row.get(param, 0))
                recommended_val = limit_change(float(best[param]), current_val, lo, hi, MAX_CHANGE_FRACTION)
                candidate_values_v2[param] = recommended_val
                change = recommended_val - current_val
                if abs(change) > 0.01:
                    entries_v2.append({
                        "parameter": param,
                        "parameter_label": param.replace("_", " ").title(),
                        "current": round(current_val, 3),
                        "recommended": round(recommended_val, 3),
                        "change": round(change, 3),
                        "change_pct": round(change / current_val * 100, 2) if current_val != 0 else 0.0,
                        "recipe_min": round(lo, 3),
                        "recipe_max": round(hi, 3),
                        "impact": "HIGH",
                        "within_recipe_limits": within_recipe_limits(recommended_val, lo, hi),
                        "source": [
                            "Best Successful Historical Match",
                            "Recipe Limits",
                            "ML Prediction",
                            "What-if Model",
                        ],
                    })

            if entries_v2:
                whatif_v2 = build_whatif_row(current_row, candidate_values_v2)
                pred_v2 = predict_state(whatif_v2, clf, reg, feature_cols)
                risk_v2 = pred_v2["risk_probability"]
                if risk_before - risk_v2 >= MIN_RISK_IMPROVEMENT:
                    # Fallback worked
                    candidate_values = candidate_values_v2
                    recommendation_entries = entries_v2
                    pred_after = pred_v2
                    risk_after = risk_v2
                    bw_after = pred_v2["predicted_basis_weight_3m"]
                    risk_reduction = risk_before - risk_after
                    risk_level_after = pred_v2["risk_level"]
                    all_within_limits = all(e["within_recipe_limits"] for e in entries_v2)
                else:
                    # No validated improvement found
                    return {
                        "status": "no_improvement",
                        "message": (
                            "No validated corrective recommendation found for the current state. "
                            "No candidate setpoints reduced model-estimated risk by a meaningful amount."
                        ),
                        "risk_before": round(risk_before, 4),
                        "risk_level_before": pred_before["risk_level"],
                        "risk_after_best_attempt": round(risk_v2, 4),
                        "note": "What-if model did not confirm sufficient risk reduction.",
                    }
            else:
                return {
                    "status": "no_improvement",
                    "message": "No validated corrective recommendation found.",
                    "risk_before": round(risk_before, 4),
                    "risk_level_before": pred_before["risk_level"],
                }
        else:
            return {
                "status": "no_improvement",
                "message": "No validated corrective recommendation found.",
                "risk_before": round(risk_before, 4),
                "risk_level_before": pred_before["risk_level"],
            }

    # ------------------------------------------------------------------ #
    # 6. Build final output                                                #
    # ------------------------------------------------------------------ #
    evidence_tids = [int(r) for r in top_successful["transition_id"].tolist()]

    # Build evidence summary for display
    evidence_rows = []
    for _, erow in top_successful.iterrows():
        evidence_rows.append({
            "transition_id": int(erow["transition_id"]),
            "from_grade": str(erow.get("from_grade", "")),
            "to_grade": str(erow.get("to_grade", "")),
            "similarity_pct": round(float(erow["similarity_score"]) * 100, 1),
            "transition_success": bool(erow.get("transition_success", True)),
            "stabilization_time": (
                int(erow["stabilization_time"])
                if pd.notna(erow.get("stabilization_time"))
                else None
            ),
            "basis_weight_deviation_pct": round(float(erow.get("basis_weight_deviation_pct", 0)), 2),
        })

    all_within = all(e["within_recipe_limits"] for e in recommendation_entries)

    return {
        "status": "recommendation_available",
        # Risk before
        "risk_before": round(risk_before, 4),
        "risk_level_before": pred_before["risk_level"],
        "predicted_bw_before": round(bw_before, 3),
        "predicted_deviation_before": pred_before.get("predicted_deviation_pct"),
        # Risk after (what-if estimate)
        "risk_after": round(risk_after, 4),
        "risk_level_after": risk_level_after,
        "predicted_bw_after": round(bw_after, 3),
        "predicted_deviation_after": pred_after.get("predicted_deviation_pct"),
        # Improvement
        "risk_reduction": round(risk_reduction, 4),
        "expected_risk_reduction_pct": round(risk_reduction * 100, 1),
        # Recommendations
        "recommendations": recommendation_entries,
        "recommended_params": candidate_values,
        # Evidence
        "evidence_transition_ids": evidence_tids,
        "evidence_details": evidence_rows,
        # Validation
        "within_recipe_limits": all_within,
        "what_if_label": "Model-estimated what-if outcome",
        "sources": [
            "Historical Successful Transitions",
            "Recipe Limits",
            "Parameter Impact Analysis",
            "Correlation Analysis",
            "What-if Model",
            "ML Prediction",
        ],
    }
