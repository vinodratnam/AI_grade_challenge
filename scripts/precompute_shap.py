"""
Precompute and cache Global SHAP importance after ML training.

Run from project root after training models:
    python -m scripts.precompute_shap

This speeds up dashboard startup by avoiding SHAP computation at render time.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from app.config import CLASSIFIER_PATH, ML_FEATURES_PATH
from intelligence.shap_explainer import compute_global_shap, SHAP_GLOBAL_PATH
from ml.prepare_features import FEATURE_COLS, split_by_transition


def main():
    print("PaperGrade AI -- Pre-computing Global SHAP")
    print("=" * 55)

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(f"Classifier not found: {CLASSIFIER_PATH}")
    if not ML_FEATURES_PATH.exists():
        raise FileNotFoundError(f"ML features not found: {ML_FEATURES_PATH}")

    clf = joblib.load(CLASSIFIER_PATH)
    df = pd.read_csv(ML_FEATURES_PATH)
    _, test_df = split_by_transition(df)

    print(f"  Classifier loaded: {CLASSIFIER_PATH.name}")
    print(f"  Test data: {len(test_df):,} rows ({test_df['transition_id'].nunique()} transitions)")
    print("  Computing Global SHAP (max_samples=400)...")

    global_shap_df = compute_global_shap(clf, test_df, FEATURE_COLS, max_samples=400)

    print(f"\n  Top 10 most important features (by mean |SHAP|):")
    for _, row in global_shap_df.head(10).iterrows():
        cat_marker = "[C]" if row["category"] == "CONTROLLABLE" else "[X]"
        print(f"    {int(row['rank']):2d}. {cat_marker} {row['label']:<40} mean|SHAP|={row['mean_abs_shap']:.6f}")

    print(f"\n  Saved to: {SHAP_GLOBAL_PATH}")
    print("=" * 55)


if __name__ == "__main__":
    main()
