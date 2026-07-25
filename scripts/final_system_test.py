"""
Final system test -- PaperGrade AI.
Verifies all components end-to-end without requiring Gemini or the Streamlit UI.

Run from project root:
    python scripts/final_system_test.py

Prints PASS/FAIL for each check.
Exit code 0 = all passed.  Exit code 1 = one or more failures.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Colour output helpers ─────────────────────────────────────────────────────
def _ok(name: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  [PASS] {name}{suffix}")


def _fail(name: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  [FAIL] {name}{suffix}")


# ── Test registry ────────────────────────────────────────────────────────────
_failures: list[str] = []


def _check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        _ok(name, detail)
    else:
        _fail(name, detail)
        _failures.append(name)


def _run(name: str, fn) -> bool:
    """Run fn(), catching all exceptions. Return True on success."""
    try:
        fn()
        return True
    except Exception as exc:
        _fail(name, str(exc)[:120])
        _failures.append(name)
        return False


# ════════════════════════════════════════════════════════════════════════════
# INDIVIDUAL TEST FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

def test_dataset():
    from app.config import RAW_DATASET_PATH
    assert RAW_DATASET_PATH.exists(), "Raw dataset file not found"
    df = pd.read_csv(RAW_DATASET_PATH)
    assert len(df) >= 20000, f"Expected >=20000 rows, got {len(df)}"
    assert df["transition_id"].nunique() >= 400, "Expected >=400 transitions"
    required = [
        "transition_id", "minute", "basis_weight", "basis_weight_setpoint",
        "stock_flow", "filler_flow", "steam_pressure", "machine_speed",
        "transition_success",
    ]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"Missing columns: {missing}"
    _ok("dataset_loads", f"{len(df):,} rows, {df['transition_id'].nunique()} transitions")


def test_ml_features():
    from app.config import ML_FEATURES_PATH
    assert ML_FEATURES_PATH.exists(), "ML features CSV not found"
    df = pd.read_csv(ML_FEATURES_PATH)
    assert "future_offspec" in df.columns, "future_offspec column missing"
    assert "future_basis_weight" in df.columns, "future_basis_weight column missing"
    assert "future_bw_setpoint" in df.columns, "future_bw_setpoint column missing"
    assert "bw_error_pct" in df.columns, "bw_error_pct column missing"
    assert len(df) >= 20000, f"Expected >=20000 ML rows, got {len(df)}"
    _ok("ml_features_loads", f"{len(df):,} rows, {df.columns.tolist().__len__()} columns")


def test_feature_leakage():
    from ml.prepare_features import FEATURE_COLS, run_leakage_audit
    import pandas as pd
    from app.config import ML_FEATURES_PATH
    df = pd.read_csv(ML_FEATURES_PATH)
    # run_leakage_audit raises AssertionError on failure
    run_leakage_audit(df)
    _ok("feature_leakage_audit", "PASSED")


def test_model_files():
    from app.config import CLASSIFIER_PATH, REGRESSOR_PATH, FEATURE_COLS_PATH, SCALER_PATH
    for path, name in [
        (CLASSIFIER_PATH, "risk_classifier.joblib"),
        (REGRESSOR_PATH, "basis_weight_regressor.joblib"),
        (FEATURE_COLS_PATH, "feature_columns.joblib"),
        (SCALER_PATH, "retrieval_scaler.joblib"),
    ]:
        assert path.exists(), f"{name} not found at {path}"
    _ok("model_files_exist", "all 4 model files present")


def test_model_loads():
    from ml.predictor import load_models
    clf, reg, feature_cols = load_models()
    assert hasattr(clf, "predict_proba"), "Classifier missing predict_proba"
    assert hasattr(reg, "predict"), "Regressor missing predict"
    assert len(feature_cols) == 33, f"Expected 33 FEATURE_COLS, got {len(feature_cols)}"
    _ok("models_load", f"clf={type(clf).__name__}, reg={type(reg).__name__}, features={len(feature_cols)}")


def test_train_test_split():
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH
    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    train_ids = set(train_df["transition_id"].unique())
    test_ids = set(test_df["transition_id"].unique())
    overlap = train_ids & test_ids
    assert len(overlap) == 0, f"DATA LEAKAGE: {len(overlap)} overlapping transitions!"
    assert len(train_ids) >= 350, f"Expected >=350 train transitions, got {len(train_ids)}"
    assert len(test_ids) >= 80, f"Expected >=80 test transitions, got {len(test_ids)}"
    _ok("train_test_split", f"train={len(train_ids)}, test={len(test_ids)}, overlap=0 [LEAKAGE-FREE]")


def test_prediction():
    from ml.predictor import load_models, predict_state
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH, OFFSPEC_THRESHOLD_PCT
    from app.config import RISK_SAFE_MAX, RISK_WARNING_MAX

    clf, reg, feature_cols = load_models()
    df = pd.read_csv(ML_FEATURES_PATH)
    _, test_df = split_by_transition(df)
    row = test_df.iloc[0]

    result = predict_state(row.to_dict(), clf, reg, feature_cols)

    required_keys = [
        "current_basis_weight", "current_setpoint", "future_setpoint",
        "upper_spec_limit", "lower_spec_limit",
        "predicted_basis_weight_3m", "predicted_deviation_pct",
        "risk_probability", "risk_level",
        "forecast_consistency", "operator_message",
    ]
    missing = [k for k in required_keys if k not in result]
    assert not missing, f"Missing keys: {missing}"
    assert 0.0 <= result["risk_probability"] <= 1.0, "Risk probability out of [0,1]"
    assert result["risk_level"] in ("SAFE", "WARNING", "HIGH RISK"), "Invalid risk level"
    assert result["forecast_consistency"] in (
        "CONSISTENT_RISK", "CONSISTENT_SAFE", "MODEL_DISAGREEMENT", "UNKNOWN"
    ), f"Invalid consistency: {result['forecast_consistency']}"
    _ok("prediction_works", f"risk={result['risk_probability']:.3f}, level={result['risk_level']}, consistency={result['forecast_consistency']}")


def test_future_setpoint_logic():
    """Verify that predicted deviation uses FUTURE setpoint, not current."""
    from ml.predictor import load_models, predict_state
    from app.config import ML_FEATURES_PATH
    from ml.prepare_features import split_by_transition

    clf, reg, feature_cols = load_models()
    df = pd.read_csv(ML_FEATURES_PATH)
    _, test_df = split_by_transition(df)

    # Find a row where current and future setpoints differ meaningfully
    rows_with_diff = test_df[
        (test_df["future_bw_setpoint"] - test_df["basis_weight_setpoint"]).abs() > 0.5
    ]
    assert len(rows_with_diff) > 0, "No rows with meaningful setpoint change found"
    row = rows_with_diff.iloc[0]

    result = predict_state(row.to_dict(), clf, reg, feature_cols)
    assert result["setpoint_used"] == "future", f"Expected 'future', got '{result['setpoint_used']}'"

    # Verify deviation is computed against future setpoint, not current
    predicted_bw = result["predicted_basis_weight_3m"]
    future_sp = result["future_setpoint"]
    current_sp = result["current_setpoint"]
    expected_dev_future = (predicted_bw - future_sp) / future_sp * 100.0
    assert abs(result["predicted_deviation_pct"] - expected_dev_future) < 0.01, \
        "predicted_deviation_pct not computed against future setpoint!"

    _ok("future_setpoint_logic", f"setpoint_used={result['setpoint_used']}, deviation correctly computed vs future_sp={future_sp:.2f}")


def test_historical_retrieval():
    from intelligence.historical_retrieval import HistoricalRetriever, build_retriever
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH

    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    # Build fresh to avoid __main__ pickle namespace issues with joblib.load
    retriever = build_retriever(train_df)

    # Retrieve for a test row
    test_row = test_df.iloc[0]
    test_tid = int(test_row["transition_id"])
    similar = retriever.retrieve(test_row.to_dict(), current_transition_id=test_tid, n=5)

    assert len(similar) > 0, "No results returned"
    # Leakage check: current transition must not appear
    assert test_tid not in similar["transition_id"].values, \
        f"LEAKAGE: current transition {test_tid} appears in retrieval results!"
    # Uniqueness check
    n_unique = similar["transition_id"].nunique()
    assert n_unique == len(similar), \
        f"Duplicate transition IDs: {len(similar)} results, {n_unique} unique"
    # Training-only check: no test IDs in results
    _, test_ids_set = split_by_transition(df)
    test_transition_ids = set(test_ids_set["transition_id"].unique())
    retrieved_ids = set(similar["transition_id"].unique())
    leakage_ids = retrieved_ids & test_transition_ids
    assert len(leakage_ids) == 0, f"LEAKAGE: test transitions in retrieval: {leakage_ids}"

    _ok("historical_retrieval",
        f"n={len(similar)}, unique_ids={n_unique}, no leakage")


def test_historical_retrieval_unique_transitions():
    from intelligence.historical_retrieval import build_retriever
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH

    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    retriever = build_retriever(train_df)

    # Test multiple rows
    n_checks = 10
    for i in range(n_checks):
        row = test_df.iloc[i]
        tid = int(row["transition_id"])
        similar = retriever.retrieve(row.to_dict(), current_transition_id=tid, n=5)
        n_unique = similar["transition_id"].nunique()
        assert n_unique == len(similar), \
            f"Row {i}: Duplicate transitions! {len(similar)} results, {n_unique} unique"

    _ok("unique_transition_ids", f"verified {n_checks} queries -- all returned unique transition IDs")


def test_recommendation():
    from intelligence.recommendation import generate_recommendation
    from intelligence.historical_retrieval import build_retriever
    from ml.predictor import load_models, predict_state
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH, RISK_WARNING_MAX

    clf, reg, feature_cols = load_models()
    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    retriever = build_retriever(train_df)

    # Find a genuinely risky row to test against
    test_df_copy = test_df.copy()
    test_df_copy["_risk"] = clf.predict_proba(test_df_copy[feature_cols].values)[:, 1]
    risky_rows = test_df_copy[test_df_copy["_risk"] >= RISK_WARNING_MAX]
    assert len(risky_rows) > 0, "No risky rows found in test set"

    row = risky_rows.iloc[0]
    rec = generate_recommendation(
        row.to_dict(), clf, reg, feature_cols, retriever, train_df
    )

    assert rec is not None, "Recommendation returned None"
    assert "status" in rec, "No 'status' key in recommendation"
    assert "risk_before" in rec, "No 'risk_before' key"

    if rec["status"] == "recommendation_available":
        recs = rec.get("recommendations", [])
        assert len(recs) > 0, "No recommendation entries returned"
        assert rec.get("within_recipe_limits") is True, "Recipe limits violated!"
        assert rec["risk_after"] < rec["risk_before"], \
            f"Risk did not improve: before={rec['risk_before']:.3f}, after={rec['risk_after']:.3f}"
        # Verify all recommended values are within limits
        for r in recs:
            val = r["recommended"]
            lo = r["recipe_min"]
            hi = r["recipe_max"]
            assert lo <= val <= hi + 1e-6, \
                f"{r['parameter']}: recommended={val:.2f} outside [{lo:.2f},{hi:.2f}]"
        _ok("recommendation_works",
            f"status={rec['status']}, risk {rec['risk_before']:.3f} -> {rec['risk_after']:.3f}, "
            f"{len(recs)} params, within_limits={rec['within_recipe_limits']}")
    else:
        _ok("recommendation_works",
            f"status={rec['status']} (no improvement found for this specific row -- acceptable)")


def test_recipe_limits():
    """Verify that all recommended values stay within recipe limits."""
    from intelligence.recommendation import generate_recommendation, CONTROLLABLE_PARAMS
    from intelligence.historical_retrieval import build_retriever
    from ml.predictor import load_models
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH, RISK_WARNING_MAX

    clf, reg, feature_cols = load_models()
    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    retriever = build_retriever(train_df)

    test_df_copy = test_df.copy()
    test_df_copy["_risk"] = clf.predict_proba(test_df_copy[feature_cols].values)[:, 1]
    risky_rows = test_df_copy[test_df_copy["_risk"] >= RISK_WARNING_MAX].head(10)

    violations = 0
    tested = 0
    for _, row in risky_rows.iterrows():
        rec = generate_recommendation(row.to_dict(), clf, reg, feature_cols, retriever, train_df)
        if rec and rec.get("status") == "recommendation_available":
            tested += 1
            for entry in rec.get("recommendations", []):
                val = entry["recommended"]
                lo = entry["recipe_min"]
                hi = entry["recipe_max"]
                if not (lo - 1e-4 <= val <= hi + 1e-4):
                    violations += 1

    assert violations == 0, f"Recipe limit violations found: {violations}"
    _ok("recipe_limits_respected", f"verified {tested} recommendations, 0 violations")


def test_whatif_validation():
    """Verify that risk_after < risk_before when recommendation is available."""
    from intelligence.recommendation import generate_recommendation
    from intelligence.historical_retrieval import build_retriever
    from ml.predictor import load_models
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH, RISK_WARNING_MAX

    clf, reg, feature_cols = load_models()
    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    retriever = build_retriever(train_df)

    test_df_copy = test_df.copy()
    test_df_copy["_risk"] = clf.predict_proba(test_df_copy[feature_cols].values)[:, 1]
    risky_rows = test_df_copy[test_df_copy["_risk"] >= RISK_WARNING_MAX].head(20)

    improvement_count = 0
    available_count = 0
    for _, row in risky_rows.iterrows():
        rec = generate_recommendation(row.to_dict(), clf, reg, feature_cols, retriever, train_df)
        if rec and rec.get("status") == "recommendation_available":
            available_count += 1
            if rec["risk_after"] < rec["risk_before"]:
                improvement_count += 1

    if available_count > 0:
        assert improvement_count == available_count, \
            f"Risk improved in {improvement_count}/{available_count} recommendations"
    _ok("whatif_validation", f"{improvement_count}/{available_count} recommendations show risk improvement")


def test_explanation():
    from intelligence.explanation import build_explanation, get_explanation
    from ml.predictor import load_models, predict_state
    from ml.prepare_features import split_by_transition
    from app.config import ML_FEATURES_PATH

    clf, reg, feature_cols = load_models()
    df = pd.read_csv(ML_FEATURES_PATH)
    _, test_df = split_by_transition(df)
    row = test_df.iloc[0]
    pred = predict_state(row.to_dict(), clf, reg, feature_cols)

    expl = build_explanation(pred, recommendation=None)
    assert "summary" in expl, "Missing summary"
    assert "full_text" in expl, "Missing full_text"
    assert "source_tags" in expl, "Missing source_tags"
    assert len(expl["full_text"]) > 20, "Explanation text too short"

    # With use_gemini=False, should never crash
    expl2 = get_explanation(pred, recommendation=None, use_gemini=False)
    assert expl2["gemini_used"] is False, "Gemini should be False when use_gemini=False"

    _ok("explanation_works", f"summary={expl['summary'][:60]}...")


def test_feedback_storage():
    from app.config import FEEDBACK_PATH
    import csv, json
    from datetime import datetime, timezone

    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_file = FEEDBACK_PATH.parent / "_test_feedback.csv"
    test_file.unlink(missing_ok=True)

    fieldnames = [
        "timestamp", "transition_id", "minute",
        "risk_probability", "risk_level",
        "operator_decision", "recommended_params", "comment",
    ]
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "transition_id": 999,
        "minute": 15,
        "risk_probability": 0.82,
        "risk_level": "HIGH RISK",
        "operator_decision": "ACCEPT",
        "recommended_params": json.dumps({"stock_flow": 495.0}),
        "comment": "test",
    }
    with open(test_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)

    loaded = pd.read_csv(test_file)
    assert len(loaded) == 1, f"Expected 1 feedback row, got {len(loaded)}"
    assert loaded.iloc[0]["operator_decision"] == "ACCEPT"
    assert loaded.iloc[0]["transition_id"] == 999
    test_file.unlink(missing_ok=True)

    _ok("feedback_storage", "write + read + cleanup OK")


def test_metrics_file():
    from app.config import MODEL_METRICS_PATH
    assert MODEL_METRICS_PATH.exists(), f"Metrics file not found: {MODEL_METRICS_PATH}"
    with open(MODEL_METRICS_PATH) as f:
        metrics = json.load(f)
    assert "classifier" in metrics, "Missing classifier metrics"
    assert "regressor" in metrics, "Missing regressor metrics"
    clf_m = metrics["classifier"]
    reg_m = metrics["regressor"]
    assert clf_m["recall"] >= 0.90, f"Recall too low: {clf_m['recall']}"
    assert clf_m["f1"] >= 0.90, f"F1 too low: {clf_m['f1']}"
    assert reg_m["mae"] <= 1.0, f"MAE too high: {reg_m['mae']}"
    assert reg_m["r2"] >= 0.99, f"R2 too low: {reg_m['r2']}"
    _ok("metrics_file",
        f"Recall={clf_m['recall']:.4f}, F1={clf_m['f1']:.4f}, MAE={reg_m['mae']:.4f}, R2={reg_m['r2']:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# MAIN RUNNER
# ════════════════════════════════════════════════════════════════════════════

TESTS = [
    ("Dataset loads", test_dataset),
    ("ML features load", test_ml_features),
    ("Feature leakage audit", test_feature_leakage),
    ("Model files exist", test_model_files),
    ("Models load", test_model_loads),
    ("Train/test split (no leakage)", test_train_test_split),
    ("Prediction works", test_prediction),
    ("Future setpoint logic", test_future_setpoint_logic),
    ("Historical retrieval (no leakage)", test_historical_retrieval),
    ("Unique transition IDs in retrieval", test_historical_retrieval_unique_transitions),
    ("Recommendation works", test_recommendation),
    ("Recipe limits respected", test_recipe_limits),
    ("What-if validation", test_whatif_validation),
    ("Explanation works", test_explanation),
    ("Feedback storage", test_feedback_storage),
    ("Metrics file", test_metrics_file),
]


def main() -> int:
    print()
    print("=" * 65)
    print("  PAPERGRADE AI -- FINAL SYSTEM TEST")
    print("=" * 65)
    print()

    for name, fn in TESTS:
        print(f"Testing: {name}")
        try:
            fn()
        except Exception as exc:
            _fail(name, str(exc)[:120])
            _failures.append(name)
        print()

    print("=" * 65)
    total = len(TESTS)
    passed = total - len(_failures)
    print(f"  Results: {passed}/{total} passed")
    if _failures:
        print(f"\n  FAILED TESTS:")
        for f in _failures:
            print(f"    - {f}")
        print()
        print("  FINAL SYSTEM TEST: SOME CHECKS FAILED")
        print("=" * 65)
        return 1
    else:
        print()
        print("  ALL CHECKS PASSED")
        print("  FINAL SYSTEM TEST: COMPLETE")
        print("=" * 65)
        return 0


if __name__ == "__main__":
    sys.exit(main())
