"""
Parameter impact analysis — PaperGrade AI.

Uses Random Forest feature importance to identify which process parameters
are most associated with the risk prediction.  Converts raw feature names
into operator-friendly labels and assigns HIGH / MEDIUM / LOW impact tiers.

This module provides the "Why is this risky?" evidence for the dashboard.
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

from ml.prepare_features import FEATURE_COLS, FEATURE_LABELS


# ---------------------------------------------------------------------------
# Impact tier thresholds (fraction of total importance)
# ---------------------------------------------------------------------------
HIGH_IMPACT_THRESHOLD = 0.08    # feature importance >= 8% of total
MEDIUM_IMPACT_THRESHOLD = 0.04  # feature importance >= 4% of total


def _impact_tier(importance: float) -> str:
    """Assign HIGH / MEDIUM / LOW impact label from importance fraction."""
    if importance >= HIGH_IMPACT_THRESHOLD:
        return "HIGH"
    if importance >= MEDIUM_IMPACT_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def get_feature_importances(clf) -> pd.DataFrame:
    """
    Extract feature importances from the trained classifier and return
    as a sorted DataFrame with human-readable labels and impact tiers.

    Args:
        clf : trained RandomForestClassifier (or any sklearn model
              with feature_importances_ attribute)

    Returns:
        DataFrame: feature, label, importance, importance_pct, impact
    """
    importances = clf.feature_importances_
    rows = []
    for feat, imp in zip(FEATURE_COLS, importances):
        rows.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "importance": float(imp),
            "importance_pct": round(float(imp) * 100, 2),
            "impact": _impact_tier(float(imp)),
        })

    df = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def analyze_current_state(
    feature_row: dict[str, Any] | pd.Series,
    clf,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """
    For a given process state, return the top N most impactful features
    along with their current values and impact assessment.

    Args:
        feature_row : dict or pd.Series of feature values
        clf         : trained RandomForestClassifier
        top_n       : how many top features to return

    Returns:
        list of dicts, each containing: feature, label, importance,
        impact, current_value, unit_hint
    """
    if isinstance(feature_row, pd.Series):
        row = feature_row.to_dict()
    else:
        row = dict(feature_row)

    fi = get_feature_importances(clf).head(top_n)

    result = []
    for _, r in fi.iterrows():
        feat = r["feature"]
        val = row.get(feat, np.nan)

        # Determine direction hint from feature name
        direction = _infer_direction(feat, val)

        result.append({
            "feature": feat,
            "label": r["label"],
            "importance": round(r["importance"], 4),
            "importance_pct": r["importance_pct"],
            "impact": r["impact"],
            "current_value": round(float(val), 3) if not np.isnan(float(val)) else None,
            "direction": direction,
        })
    return result


def _infer_direction(feature: str, value: float) -> str:
    """
    Provide a plain-language direction hint for a feature value.
    Returns 'elevated', 'reduced', or 'normal'.
    """
    if np.isnan(float(value)):
        return "unknown"
    if "error_pct" in feature or "error" in feature:
        if value > 2:
            return "elevated above target"
        if value < -2:
            return "below target"
        return "near target"
    if "trend" in feature or "delta" in feature:
        if value > 0.5:
            return "increasing"
        if value < -0.5:
            return "decreasing"
        return "stable"
    if "range_pos" in feature:
        if value > 0.75:
            return "near upper limit"
        if value < 0.25:
            return "near lower limit"
        return "within normal range"
    return "nominal"


def print_impact_report(clf, feature_row: dict[str, Any] | None = None) -> None:
    """Console output for impact analysis."""
    print("\n" + "=" * 60)
    print("PARAMETER IMPACT ANALYSIS")
    print("=" * 60)

    fi = get_feature_importances(clf)
    print("\n--- Overall Feature Importance (top 10) ---")
    for _, row in fi.head(10).iterrows():
        bar = "#" * int(row["importance_pct"] / 2)
        print(f"  [{row['impact']:6s}]  {row['label']:35s}  {row['importance_pct']:5.1f}%  {bar}")

    if feature_row is not None:
        print("\n--- Current State Analysis ---")
        impacts = analyze_current_state(feature_row, clf, top_n=5)
        for i, item in enumerate(impacts, 1):
            print(
                f"  {i}. {item['label']:35s}  "
                f"{item['impact']:6s}  "
                f"val={item['current_value']}  "
                f"({item['direction']})"
            )
    print("=" * 60)
