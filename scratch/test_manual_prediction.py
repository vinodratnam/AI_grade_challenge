"""
Test manual input prediction using PaperGrade AI predictor.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.predictor import load_models, predict_state
from ml.prepare_features import FEATURE_COLS

def test_manual():
    print("Loading models via load_models()...")
    clf, reg, feature_cols = load_models()
    print(f"Classifier loaded: {type(clf).__name__}")
    print(f"Regressor loaded:  {type(reg).__name__}")

    # Construct a manual feature input dictionary for testing
    manual_sample = {
        "minute": 12,
        "progress": 0.20,
        "basis_weight": 83.2,
        "basis_weight_setpoint": 80.0,
        "future_bw_setpoint": 80.0,
        "stock_flow": 465.0,
        "filler_flow": 32.0,
        "steam_pressure": 3.6,
        "machine_speed": 595.0,
        "moisture": 6.8,
        "ash": 12.5,
        "caliper": 112.0,
        "bw_error": 3.2,
        "bw_error_pct": 4.0,
        "absolute_bw_error": 3.2,
        "setpoint_change_1min": 0.0,
        "setpoint_change_3min": 0.0,
        "stock_flow_error": 15.0,
        "stock_flow_error_pct": 3.3,
        "filler_flow_error": 2.0,
        "filler_flow_error_pct": 6.6,
        "steam_pressure_error": 0.3,
        "steam_pressure_error_pct": 9.0,
        "machine_speed_error": -5.0,
        "machine_speed_error_pct": -0.8,
        "stock_flow_range_pos": 0.70,
        "filler_flow_range_pos": 0.60,
        "steam_pressure_range_pos": 0.65,
        "machine_speed_range_pos": 0.48,
        "basis_weight_trend_1m": 0.5,
        "basis_weight_delta_1m": 0.5,
        "basis_weight_trend_3m": 1.4,
        "stock_flow_trend_1m": 3.0,
        "stock_flow_trend_3m": 8.0,
        "machine_speed_trend_1m": -1.0,
        "machine_speed_trend_3m": -3.0,
        "filler_flow_trend_3m": 0.8,
        "steam_pressure_trend_3m": 0.2,
        "moisture_trend_3m": 0.1,
        "ash_trend_3m": 0.3,
        "caliper_trend_3m": 0.6,
        "transition_id": 999,
        "from_grade": "Grade_A",
        "to_grade": "Grade_B",
    }

    print("\nRunning predict_state() with manual input...")
    result = predict_state(manual_sample, clf, reg, feature_cols)

    print("\n" + "=" * 60)
    print("PREDICTION RESULT FOR MANUAL INPUT")
    print("=" * 60)
    print(f"Current Basis Weight:           {result['current_basis_weight']} GSM")
    print(f"Current Setpoint:               {result['current_setpoint']} GSM")
    print(f"Current Spec Limits:            [{result['current_lower_spec_limit']}, {result['current_upper_spec_limit']}] GSM")
    print(f"Predicted Basis Weight (3m):    {result['predicted_basis_weight_3m']} GSM")
    print(f"Predicted Deviation %:          {result['predicted_deviation_pct']:+.2f}%")
    print(f"Risk Probability:               {result['risk_probability'] * 100:.1f}%")
    print(f"Risk Level:                     {result['risk_level']}")
    print(f"Forecast Consistency:           {result['forecast_consistency']}")
    print(f"Operator Message:\n  {result['operator_message']}")
    if "ensemble_info" in result:
        print(f"\nEnsemble Information:")
        for k, v in result["ensemble_info"].items():
            print(f"  {k}: {v}")
    print("=" * 60)

if __name__ == "__main__":
    test_manual()
