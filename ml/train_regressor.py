"""
Train the Basis Weight forecast regressor — Model B.

Predicts: the actual Basis Weight value 3 minutes into the future.

Run from project root:
    python -m ml.train_regressor
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    MODEL_METRICS_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    REGRESSOR_PATH,
)
from ml.prepare_features import (
    FEATURE_COLS,
    REG_TARGET,
    split_by_transition,
)
from ml.train_classifier import load_or_build_features


def train_regressor(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[RandomForestRegressor, dict]:
    """Train and evaluate the Basis Weight forecast regressor."""

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[REG_TARGET].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df[REG_TARGET].values

    print(f"\nTraining regressor on {len(X_train):,} rows...")

    reg = RandomForestRegressor(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    reg.fit(X_train, y_train)

    y_pred = reg.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }

    print("\n" + "=" * 60)
    print("BASIS WEIGHT REGRESSOR — EVALUATION RESULTS")
    print("=" * 60)
    print(f"  MAE:   {mae:.4f} GSM")
    print(f"  RMSE:  {rmse:.4f} GSM")
    print(f"  R²:    {r2:.4f}")
    print(f"\n  Context: ±2.5% spec = ±{0.025 * y_test.mean():.2f} GSM at mean BW {y_test.mean():.1f} GSM")

    # Feature importance top 10
    importances = pd.Series(reg.feature_importances_, index=FEATURE_COLS)
    top10 = importances.nlargest(10)
    print("\nTop 10 feature importances (regressor):")
    for feat, imp in top10.items():
        print(f"  {feat:35s}  {imp:.4f}")
    print("=" * 60)

    return reg, metrics


def main() -> None:
    print("PaperGrade AI — Basis Weight Regressor Training")
    print("=" * 60)

    train_df, test_df = load_or_build_features()

    reg, metrics = train_regressor(train_df, test_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg, REGRESSOR_PATH)
    print(f"\nModel saved: {REGRESSOR_PATH}")

    # Save/update metrics JSON
    MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if MODEL_METRICS_PATH.exists():
        with open(MODEL_METRICS_PATH) as f:
            existing = json.load(f)
    existing["regressor"] = metrics
    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Metrics saved: {MODEL_METRICS_PATH}")


if __name__ == "__main__":
    main()
