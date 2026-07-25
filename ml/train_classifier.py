"""
Train the future risk classifier — Model A.

Predicts: will Basis Weight exceed ±2.5% of its setpoint
          within the next 3 minutes? (binary: 0=safe, 1=risky)

Run from project root:
    python -m ml.train_classifier
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    CLASSIFIER_PATH,
    FEATURE_COLS_PATH,
    ML_FEATURES_PATH,
    MODEL_METRICS_PATH,
    MODELS_DIR,
    OFFSPEC_THRESHOLD_PCT,
    RANDOM_SEED,
    TRAIN_RATIO,
)
from ml.prepare_features import (
    CLF_TARGET,
    FEATURE_COLS,
    build_features,
    print_class_balance,
    split_by_transition,
)


def load_or_build_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ML features, building them if the processed file is missing."""
    if ML_FEATURES_PATH.exists():
        df = pd.read_csv(ML_FEATURES_PATH)
        print(f"Loaded ML features: {df.shape[0]:,} rows")
    else:
        from app.config import RAW_DATASET_PATH
        print("ML features not found — running feature engineering...")
        raw = pd.read_csv(RAW_DATASET_PATH)
        df = build_features(raw)
        ML_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(ML_FEATURES_PATH, index=False)
        print(f"Built and saved ML features: {df.shape[0]:,} rows")

    train_df, test_df = split_by_transition(df)
    return train_df, test_df


def train_classifier(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[RandomForestClassifier, dict]:
    """Train and evaluate the risk classifier."""

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[CLF_TARGET].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df[CLF_TARGET].values

    print(f"\nTraining classifier on {len(X_train):,} rows...")
    print(f"Class weight: balanced (handles imbalance automatically)")

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    # Metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc, 4),
        "confusion_matrix": cm,
    }

    # Print report
    print("\n" + "=" * 60)
    print("RISK CLASSIFIER — EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy:   {acc:.4f}")
    print(f"  Precision:  {prec:.4f}")
    print(f"  Recall:     {rec:.4f}  <-- key metric: catch risky events")
    print(f"  F1 Score:   {f1:.4f}")
    print(f"  ROC-AUC:    {roc:.4f}")
    print(f"\nConfusion Matrix (rows=actual, cols=predicted):")
    print(f"  TN={cm[0][0]:5d}  FP={cm[0][1]:5d}")
    print(f"  FN={cm[1][0]:5d}  TP={cm[1][1]:5d}")
    print(f"\nDetailed report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Risky"]))
    print("=" * 60)

    # Feature importance (top 10)
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS)
    top10 = importances.nlargest(10)
    print("\nTop 10 feature importances:")
    for feat, imp in top10.items():
        print(f"  {feat:35s}  {imp:.4f}")

    return clf, metrics


def main() -> None:
    print("PaperGrade AI — Risk Classifier Training")
    print("=" * 60)

    train_df, test_df = load_or_build_features()
    print_class_balance(train_df, test_df)

    clf, metrics = train_classifier(train_df, test_df)

    # Save model + feature column list
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, CLASSIFIER_PATH)
    joblib.dump(FEATURE_COLS, FEATURE_COLS_PATH)
    print(f"\nModel saved: {CLASSIFIER_PATH}")
    print(f"Feature cols saved: {FEATURE_COLS_PATH}")

    # Save/update metrics JSON
    MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if MODEL_METRICS_PATH.exists():
        with open(MODEL_METRICS_PATH) as f:
            existing = json.load(f)
    existing["classifier"] = metrics
    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Metrics saved: {MODEL_METRICS_PATH}")


if __name__ == "__main__":
    main()
