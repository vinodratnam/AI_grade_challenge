"""
Combined model evaluation for PaperGrade AI -- Phase 2 / 2.1.

Provides:
- Row-level metric summary for both models
- Transition-level analysis for the classifier
- Corrected warning lead time calculation

Phase 2.1 fix for lead time:
  WRONG (old): used future_offspec == 1 as the "first violation minute".
    future_offspec is a FUTURE LABEL -- at minute T, future_offspec=1 means
    BW will be off-spec in the NEXT 1-3 minutes.  Using this as the
    violation time confused the label window with the actual violation.

  CORRECT (new): find the first minute where basis_weight_deviation_pct
    ACTUALLY exceeds +-2.5% (the real violation moment from the raw data).
    Then find the first HIGH RISK prediction occurring BEFORE that moment.
    Lead time = first_actual_offspec_minute - first_high_risk_prediction_minute.
    Positive = advance warning (good). Negative = late detection.

Run from project root:
    python -m ml.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    CLASSIFIER_PATH,
    ML_FEATURES_PATH,
    MODEL_METRICS_PATH,
    OFFSPEC_THRESHOLD_PCT,
    RANDOM_SEED,
    REGRESSOR_PATH,
    RISK_SAFE_MAX,
    RISK_WARNING_MAX,
)
from ml.prepare_features import (
    CLF_TARGET,
    FEATURE_COLS,
    REG_TARGET,
    split_by_transition,
)


def load_test_data() -> pd.DataFrame:
    """Load features and return only the test split."""
    df = pd.read_csv(ML_FEATURES_PATH)
    _, test_df = split_by_transition(df)
    return test_df


def evaluate_classifier(clf, test_df: pd.DataFrame) -> dict:
    """Row-level classifier metrics on test transitions."""
    X = test_df[FEATURE_COLS].values
    y = test_df[CLF_TARGET].values

    y_pred = clf.predict(X)
    y_prob = clf.predict_proba(X)[:, 1]

    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }


def evaluate_regressor(reg, test_df: pd.DataFrame) -> dict:
    """Row-level regressor metrics on test transitions."""
    X = test_df[FEATURE_COLS].values
    y = test_df[REG_TARGET].values
    y_pred = reg.predict(X)

    mae = float(mean_absolute_error(y, y_pred))
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    r2 = float(r2_score(y, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def estimate_warning_lead_time(clf, test_df: pd.DataFrame) -> dict:
    """
    For each risky test transition, estimate how many minutes BEFORE the
    first actual off-spec event the classifier first raises HIGH RISK.

    CORRECTED IMPLEMENTATION (Phase 2.1):
    - 'first actual off-spec minute' = first minute where
      basis_weight_deviation_pct ACTUALLY exceeds +-2.5% (real violation).
    - 'first HIGH RISK minute' = first minute where risk_probability >= 0.70
      that occurs STRICTLY BEFORE the first actual off-spec minute.
    - Lead time = first_offspec_minute - first_high_risk_minute
      Positive = advance warning (desirable).
      Negative = late warning (model detected AFTER violation started).

    Categories:
      advance_detection   -- HIGH RISK raised before actual violation
      late_detection      -- HIGH RISK raised but only at or after violation
      missed              -- HIGH RISK never raised for this transition
      no_offspec          -- no actual violation occurred in this transition
    """
    test_df = test_df.copy()
    test_df["y_prob"] = clf.predict_proba(test_df[FEATURE_COLS].values)[:, 1]

    advance_lead_times: list[float] = []
    late_lead_times: list[float] = []
    advance_detected: int = 0
    late_detected: int = 0
    missed: int = 0
    total_risky: int = 0

    for tid, grp in test_df.groupby("transition_id"):
        grp = grp.sort_values("minute").reset_index(drop=True)

        # Find first ACTUAL off-spec minute (real BW deviation exceeding spec)
        actual_offspec = grp[grp["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        if actual_offspec.empty:
            continue  # this transition never actually went off-spec

        total_risky += 1
        first_offspec_minute = int(actual_offspec["minute"].min())

        # Find any HIGH RISK prediction in this transition
        high_risk_rows = grp[grp["y_prob"] >= RISK_WARNING_MAX]
        if high_risk_rows.empty:
            missed += 1
            continue

        first_hr_minute = int(high_risk_rows["minute"].min())
        lead_time = first_offspec_minute - first_hr_minute

        if lead_time > 0:
            # HIGH RISK raised BEFORE the violation -- genuine advance warning
            advance_detected += 1
            advance_lead_times.append(lead_time)
        else:
            # HIGH RISK raised at or after violation -- late detection
            late_detected += 1
            late_lead_times.append(lead_time)

    all_lead_times = advance_lead_times + late_lead_times

    result = {
        "total_risky_transitions": total_risky,
        "advance_detected": advance_detected,
        "late_detected": late_detected,
        "missed": missed,
        "advance_detection_rate_pct": round(
            100 * advance_detected / max(total_risky, 1), 1
        ),
        "any_detection_rate_pct": round(
            100 * (advance_detected + late_detected) / max(total_risky, 1), 1
        ),
        "mean_advance_lead_time_minutes": (
            round(float(np.mean(advance_lead_times)), 2) if advance_lead_times else None
        ),
        "median_advance_lead_time_minutes": (
            round(float(np.median(advance_lead_times)), 2) if advance_lead_times else None
        ),
        "mean_late_lead_time_minutes": (
            round(float(np.mean(late_lead_times)), 2) if late_lead_times else None
        ),
    }
    return result


def main() -> None:
    print("PaperGrade AI -- Model Evaluation Summary (Phase 2.1)")
    print("=" * 60)

    if not CLASSIFIER_PATH.exists() or not REGRESSOR_PATH.exists():
        raise FileNotFoundError(
            "Trained models not found. Run train_classifier and train_regressor first."
        )
    clf = joblib.load(CLASSIFIER_PATH)
    reg = joblib.load(REGRESSOR_PATH)

    test_df = load_test_data()
    print(f"Test set: {test_df['transition_id'].nunique()} transitions | {len(test_df):,} rows")

    # Classifier
    clf_metrics = evaluate_classifier(clf, test_df)
    print("\n--- RISK CLASSIFIER ---")
    print(f"  Accuracy:   {clf_metrics['accuracy']:.4f}")
    print(f"  Precision:  {clf_metrics['precision']:.4f}")
    print(f"  Recall:     {clf_metrics['recall']:.4f}  <-- key metric")
    print(f"  F1 Score:   {clf_metrics['f1']:.4f}")
    print(f"  ROC-AUC:    {clf_metrics['roc_auc']:.4f}")
    cm = clf_metrics["confusion_matrix"]
    print(f"  Confusion Matrix:  TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")

    # Regressor
    reg_metrics = evaluate_regressor(reg, test_df)
    print("\n--- BASIS WEIGHT REGRESSOR ---")
    print(f"  MAE:   {reg_metrics['mae']:.4f} GSM")
    print(f"  RMSE:  {reg_metrics['rmse']:.4f} GSM")
    print(f"  R2:    {reg_metrics['r2']:.4f}")

    # Lead time (corrected)
    print("\n--- WARNING LEAD TIME ANALYSIS (Phase 2.1 corrected) ---")
    print("  (lead time = first_actual_offspec_minute - first_HIGH_RISK_minute)")
    lead = estimate_warning_lead_time(clf, test_df)
    print(f"  Risky transitions (actual offspec occurred):  {lead['total_risky_transitions']}")
    print(f"  Advance detections (HIGH RISK before viola.): {lead['advance_detected']}")
    print(f"  Late detections    (HIGH RISK after viola.):  {lead['late_detected']}")
    print(f"  Missed             (no HIGH RISK raised):     {lead['missed']}")
    print(f"  Advance detection rate:                       {lead['advance_detection_rate_pct']}%")
    print(f"  Any detection rate:                           {lead['any_detection_rate_pct']}%")
    if lead["mean_advance_lead_time_minutes"] is not None:
        print(f"  Mean advance lead time:   {lead['mean_advance_lead_time_minutes']} min")
        print(f"  Median advance lead time: {lead['median_advance_lead_time_minutes']} min")
    else:
        print("  No advance detections recorded.")
    if lead["mean_late_lead_time_minutes"] is not None:
        print(f"  Mean late time (negative): {lead['mean_late_lead_time_minutes']} min")

    # Save updated metrics
    all_metrics = {
        "classifier": clf_metrics,
        "regressor": reg_metrics,
        "warning_lead_time": lead,
    }
    MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nFull metrics saved: {MODEL_METRICS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
