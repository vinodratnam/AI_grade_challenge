"""
Combined model evaluation for PaperGrade AI -- Phase 3.

Provides:
- Row-level metric summary for ensemble (and individual models)
- PR-AUC metric (average_precision_score)
- SAFE → UNSAFE in 3-minute event analysis
- Full comparison table: RF vs Model1 vs Model2 vs Hybrid Ensemble
- Transition-level warning lead time analysis (corrected Phase 2.1 method)

Phase 3 additions:
  - evaluate_ensemble_comparison(): tabular comparison of all models on test.
  - evaluate_safe_to_unsafe(): dedicated SAFE→UNSAFE event-level analysis.
  - evaluate_classifier() and evaluate_regressor() now accept any compatible
    model (ensemble wrapper or RF).

Phase 2.1 fix for lead time retained:
  CORRECT: find first minute where basis_weight_deviation_pct ACTUALLY
  exceeds +-2.5%; find first HIGH RISK prediction BEFORE that moment.
  Lead time = first_actual_offspec_minute - first_high_risk_minute.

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
    average_precision_score,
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
    ENSEMBLE_CLF_PATH,
    ENSEMBLE_CONFIG_PATH,
    ENSEMBLE_REG_PATH,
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


def evaluate_classifier(clf, test_df: pd.DataFrame, threshold: float = 0.5) -> dict:
    """
    Row-level classifier metrics on test transitions.
    Accepts ensemble wrapper or plain sklearn classifier.
    threshold is applied to predicted probabilities.
    """
    X = test_df[FEATURE_COLS].values
    y = test_df[CLF_TARGET].values

    y_prob = clf.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "accuracy":  round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y, y_prob)), 4),
        "pr_auc":    round(float(average_precision_score(y, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }


def evaluate_regressor(reg, test_df: pd.DataFrame) -> dict:
    """
    Row-level regressor metrics on test transitions.
    Accepts ensemble wrapper or plain sklearn regressor.
    """
    X = test_df[FEATURE_COLS].values
    y = test_df[REG_TARGET].values
    y_pred = reg.predict(X)

    mae  = float(mean_absolute_error(y, y_pred))
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    r2   = float(r2_score(y, y_pred))
    return {
        "mae":  round(mae, 4),
        "rmse": round(rmse, 4),
        "r2":   round(r2, 4),
    }


def evaluate_safe_to_unsafe(
    clf,
    test_df: pd.DataFrame,
    threshold: float = 0.5,
) -> dict:
    """
    SAFE → UNSAFE in 3-minute event detection analysis.

    For each test transition:
      - Identify if the transition ever actually went off-spec
        (basis_weight_deviation_pct exceeds +-2.5%).
      - Find first minute ensemble predicts HIGH RISK (prob >= threshold).
      - Classify: advance_detected / late_detected / missed / false_warning.

    Returns:
        Summary dict with counts and lead times.
    """
    df = test_df.copy()
    X = df[FEATURE_COLS].values
    y_prob = clf.predict_proba(X)[:, 1]
    df["_prob"] = y_prob

    advance_detected = 0
    late_detected = 0
    missed = 0
    false_warnings = 0
    total_risky = 0
    advance_lead_times: list[float] = []
    late_lead_times: list[float] = []

    for tid, grp in df.groupby("transition_id"):
        grp = grp.sort_values("minute").reset_index(drop=True)

        actual_offspec = grp[grp["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        has_actual_offspec = not actual_offspec.empty

        high_risk_rows = grp[grp["_prob"] >= threshold]
        has_high_risk = not high_risk_rows.empty

        if not has_actual_offspec:
            if has_high_risk:
                false_warnings += 1
            continue

        total_risky += 1
        first_offspec_min = int(actual_offspec["minute"].min())

        if not has_high_risk:
            missed += 1
            continue

        first_hr_min = int(high_risk_rows["minute"].min())
        lead_time = first_offspec_min - first_hr_min

        if lead_time > 0:
            advance_detected += 1
            advance_lead_times.append(lead_time)
        else:
            late_detected += 1
            late_lead_times.append(lead_time)

    return {
        "total_risky_transitions": total_risky,
        "advance_detected": advance_detected,
        "late_detected": late_detected,
        "missed": missed,
        "false_warnings": false_warnings,
        "advance_detection_rate_pct": round(100 * advance_detected / max(total_risky, 1), 1),
        "any_detection_rate_pct": round(100 * (advance_detected + late_detected) / max(total_risky, 1), 1),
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


def estimate_warning_lead_time(clf, test_df: pd.DataFrame, threshold: float = None) -> dict:
    """
    For each risky test transition, estimate how many minutes BEFORE the
    first actual off-spec event the classifier first raises HIGH RISK.

    CORRECTED IMPLEMENTATION (Phase 2.1 retained):
    - 'first actual off-spec minute' = first minute where
      basis_weight_deviation_pct ACTUALLY exceeds +-2.5% (real violation).
    - 'first HIGH RISK minute' = first minute where risk_probability >= threshold.
    - Lead time = first_offspec_minute - first_high_risk_minute.
      Positive = advance warning (desirable).
      Negative = late warning.

    threshold defaults to the ensemble threshold if clf is a wrapper,
    else to RISK_WARNING_MAX.
    """
    if threshold is None:
        threshold = getattr(clf, "threshold", RISK_WARNING_MAX)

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

        # Find first ACTUAL off-spec minute
        actual_offspec = grp[grp["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        if actual_offspec.empty:
            continue

        total_risky += 1
        first_offspec_minute = int(actual_offspec["minute"].min())

        high_risk_rows = grp[grp["y_prob"] >= threshold]
        if high_risk_rows.empty:
            missed += 1
            continue

        first_hr_minute = int(high_risk_rows["minute"].min())
        lead_time = first_offspec_minute - first_hr_minute

        if lead_time > 0:
            advance_detected += 1
            advance_lead_times.append(lead_time)
        else:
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


def evaluate_ensemble_comparison(
    clf_ensemble,
    reg_ensemble,
    test_df: pd.DataFrame,
    threshold: float,
) -> dict:
    """
    Print a full comparison table on test set:
    RF baseline vs Individual models vs Hybrid Ensemble.

    Returns the comparison dicts.
    """
    from ml.ensemble_trainer import EnsembleClassifierWrapper, EnsembleRegressorWrapper

    X_test = test_df[FEATURE_COLS].values
    y_clf = test_df[CLF_TARGET].values
    y_reg = test_df[REG_TARGET].values

    clf_results = {}
    reg_results = {}

    print("\n" + "=" * 80)
    print("CLASSIFICATION COMPARISON — TEST SET (Phase 3 Ensemble Evaluation)")
    print(f"{'Model':48s}  {'ROC-AUC':>8}  {'PR-AUC':>8}  {'F1':>8}  {'Recall':>8}")
    print("-" * 80)

    def _eval_clf(model, name, thr=0.5):
        try:
            p = model.predict_proba(X_test)[:, 1]
            yp = (p >= thr).astype(int)
            return {
                "accuracy":  round(float(accuracy_score(y_clf, yp)), 4),
                "precision": round(float(precision_score(y_clf, yp, zero_division=0)), 4),
                "recall":    round(float(recall_score(y_clf, yp, zero_division=0)), 4),
                "f1":        round(float(f1_score(y_clf, yp, zero_division=0)), 4),
                "roc_auc":   round(float(roc_auc_score(y_clf, p)), 4),
                "pr_auc":    round(float(average_precision_score(y_clf, p)), 4),
                "confusion_matrix": confusion_matrix(y_clf, yp).tolist(),
            }
        except Exception as e:
            print(f"  {name}: ERROR {e}")
            return {}

    def _print_clf_row(name, m, star=""):
        print(
            f"  {star}{name:46s}  "
            f"{m.get('roc_auc', 0):8.4f}  {m.get('pr_auc', 0):8.4f}  "
            f"{m.get('f1', 0):8.4f}  {m.get('recall', 0):8.4f}"
        )

    # Individual models inside ensemble
    if isinstance(clf_ensemble, EnsembleClassifierWrapper):
        for mname, model in [
            (clf_ensemble.model1_name, clf_ensemble.model1),
            (clf_ensemble.model2_name, clf_ensemble.model2),
        ]:
            m = _eval_clf(model, mname, thr=0.5)
            clf_results[mname] = m
            _print_clf_row(mname, m)

    # Ensemble (tuned threshold)
    m_ens_clf = _eval_clf(clf_ensemble, "Hybrid_Ensemble", thr=threshold)
    clf_results["Hybrid_Ensemble"] = m_ens_clf
    print("-" * 80)
    _print_clf_row("Hybrid Ensemble (tuned threshold)", m_ens_clf, star="★ ")
    cm = m_ens_clf.get("confusion_matrix", [[0,0],[0,0]])
    print(f"\n  Ensemble CM:  TN={cm[0][0]}  FP={cm[0][1]}  FN={cm[1][0]}  TP={cm[1][1]}")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("REGRESSION COMPARISON — TEST SET (Phase 3 Ensemble Evaluation)")
    print(f"{'Model':48s}  {'MAE':>8}  {'RMSE':>8}  {'R²':>8}")
    print("-" * 80)

    def _eval_reg(model, name):
        try:
            yp = model.predict(X_test)
            mae  = float(mean_absolute_error(y_reg, yp))
            rmse = float(np.sqrt(np.mean((y_reg - yp) ** 2)))
            r2   = float(r2_score(y_reg, yp))
            return {"mae": round(mae,4), "rmse": round(rmse,4), "r2": round(r2,4)}
        except Exception as e:
            print(f"  {name}: ERROR {e}")
            return {}

    def _print_reg_row(name, m, star=""):
        print(
            f"  {star}{name:46s}  "
            f"{m.get('mae', 0):8.4f}  {m.get('rmse', 0):8.4f}  {m.get('r2', 0):8.4f}"
        )

    if isinstance(reg_ensemble, EnsembleRegressorWrapper):
        for mname, model in [
            (reg_ensemble.model1_name, reg_ensemble.model1),
            (reg_ensemble.model2_name, reg_ensemble.model2),
        ]:
            m = _eval_reg(model, mname)
            reg_results[mname] = m
            _print_reg_row(mname, m)

    m_ens_reg = _eval_reg(reg_ensemble, "Hybrid_Ensemble")
    reg_results["Hybrid_Ensemble"] = m_ens_reg
    print("-" * 80)
    _print_reg_row("Hybrid Ensemble", m_ens_reg, star="★ ")
    print("=" * 80)

    return {"classification": clf_results, "regression": reg_results}


def main() -> None:
    print("PaperGrade AI -- Model Evaluation Summary (Phase 3 — Hybrid Ensemble)")
    print("=" * 80)

    test_df = load_test_data()
    print(f"Test set: {test_df['transition_id'].nunique()} transitions | {len(test_df):,} rows")

    # Load ensemble (or RF fallback)
    from ml.predictor import load_models
    clf, reg, feature_cols = load_models()

    # Determine threshold
    threshold = getattr(clf, "threshold", RISK_WARNING_MAX)
    is_ensemble = hasattr(clf, "model1_name")

    if is_ensemble:
        print(f"\nEnsemble active:")
        print(f"  Classifier: {clf.model1_name} (w={clf.w1}) + {clf.model2_name} (w={clf.w2})")
        print(f"  Regressor:  {reg.model1_name} (w={reg.w1}) + {reg.model2_name} (w={reg.w2})")
        print(f"  Classification threshold: {threshold:.2f}")
    else:
        print("\nRunning with RandomForest (ensemble not yet trained).")

    # Classifier
    clf_metrics_result = evaluate_classifier(clf, test_df, threshold=threshold)
    print("\n--- RISK CLASSIFIER ---")
    print(f"  Accuracy:   {clf_metrics_result['accuracy']:.4f}")
    print(f"  Precision:  {clf_metrics_result['precision']:.4f}")
    print(f"  Recall:     {clf_metrics_result['recall']:.4f}  <-- key metric: catch risky events")
    print(f"  F1 Score:   {clf_metrics_result['f1']:.4f}")
    print(f"  ROC-AUC:    {clf_metrics_result['roc_auc']:.4f}")
    print(f"  PR-AUC:     {clf_metrics_result['pr_auc']:.4f}")
    cm = clf_metrics_result["confusion_matrix"]
    print(f"  Confusion Matrix:  TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")

    # Regressor
    reg_metrics_result = evaluate_regressor(reg, test_df)
    print("\n--- BASIS WEIGHT REGRESSOR ---")
    print(f"  MAE:   {reg_metrics_result['mae']:.4f} GSM")
    print(f"  RMSE:  {reg_metrics_result['rmse']:.4f} GSM")
    print(f"  R2:    {reg_metrics_result['r2']:.4f}")

    # SAFE → UNSAFE event analysis
    print("\n--- SAFE → UNSAFE IN 3 MINUTES EVENT ANALYSIS ---")
    stu = evaluate_safe_to_unsafe(clf, test_df, threshold=threshold)
    print(f"  Risky transitions (actual offspec):     {stu['total_risky_transitions']}")
    print(f"  Advance detections (before violation):  {stu['advance_detected']}")
    print(f"  Late detections    (at/after violation):{stu['late_detected']}")
    print(f"  Missed             (no alert raised):   {stu['missed']}")
    print(f"  False warnings     (no actual offspec): {stu['false_warnings']}")
    print(f"  Advance detection rate:                 {stu['advance_detection_rate_pct']}%")
    print(f"  Any detection rate:                     {stu['any_detection_rate_pct']}%")

    # Lead time (corrected method from Phase 2.1)
    print("\n--- WARNING LEAD TIME ANALYSIS (corrected Phase 2.1 method) ---")
    print("  (lead time = first_actual_offspec_minute - first_HIGH_RISK_minute)")
    lead = estimate_warning_lead_time(clf, test_df, threshold=threshold)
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

    # Full comparison (if ensemble is loaded)
    if is_ensemble:
        comparison = evaluate_ensemble_comparison(clf, reg, test_df, threshold=threshold)

    # Save updated metrics
    all_metrics = {
        "classifier": clf_metrics_result,
        "regressor": reg_metrics_result,
        "warning_lead_time": lead,
        "safe_to_unsafe": stu,
    }
    MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nFull metrics saved: {MODEL_METRICS_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()
