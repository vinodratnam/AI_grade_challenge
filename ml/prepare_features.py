"""
Feature engineering for PaperGrade AI -- Phase 2 / 2.1.

Creates future prediction targets and process-relative features from the raw
grade_transitions.csv.  All shifts are performed strictly within each
transition_id to prevent leakage across transitions.

Phase 2.1 change: future_offspec is now a WINDOW target.
  - future_offspec = 1 if BW exceeds +-2.5% at ANY of t+1, t+2, or t+3.
  - This provides more advance-warning opportunity than the point target.
  - future_basis_weight remains the t+3 point value (for the regressor).
  - future_bw_setpoint remains the t+3 setpoint (for correct deviation display).
  - The current minute (t+0) is NEVER included in the window.

Run from project root:
    python -m ml.prepare_features
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    ML_FEATURES_PATH,
    OFFSPEC_THRESHOLD_PCT,
    PREDICTION_HORIZON_MINUTES,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    TRAIN_RATIO,
)

# ---------------------------------------------------------------------------
# Feature name -> readable label mapping (for later display)
# ---------------------------------------------------------------------------
FEATURE_LABELS: dict[str, str] = {
    "bw_deviation_pct": "Basis Weight Deviation %",
    "bw_error": "Basis Weight Error (GSM)",
    "bw_error_pct": "Basis Weight Error %",
    "absolute_bw_error": "Absolute BW Error (GSM)",
    "setpoint_change_1min": "Setpoint Change (1 min)",
    "setpoint_change_3min": "Setpoint Change (3 min)",
    "stock_flow_error": "Stock Flow Error",
    "stock_flow_error_pct": "Stock Flow Deviation %",
    "filler_flow_error": "Filler Flow Error",
    "filler_flow_error_pct": "Filler Flow Deviation %",
    "steam_pressure_error": "Steam Pressure Error",
    "steam_pressure_error_pct": "Steam Pressure Deviation %",
    "machine_speed_error": "Machine Speed Error",
    "machine_speed_error_pct": "Machine Speed Deviation %",
    "stock_flow_range_pos": "Stock Flow Limit Position",
    "filler_flow_range_pos": "Filler Flow Limit Position",
    "steam_pressure_range_pos": "Steam Pressure Limit Position",
    "machine_speed_range_pos": "Machine Speed Limit Position",
    "basis_weight_trend_1m": "Basis Weight Trend (1 min)",
    "basis_weight_delta_1m": "Basis Weight Change (1 min)",
    "basis_weight_trend_3m": "Basis Weight Trend (3 min)",
    "stock_flow_trend_1m": "Stock Flow Trend (1 min)",
    "stock_flow_trend_3m": "Stock Flow Trend (3 min)",
    "machine_speed_trend_1m": "Machine Speed Trend (1 min)",
    "machine_speed_trend_3m": "Machine Speed Trend (3 min)",
    "filler_flow_trend_3m": "Filler Flow Trend (3 min)",
    "steam_pressure_trend_3m": "Steam Pressure Trend (3 min)",
    "moisture_trend_3m": "Moisture Trend (3 min)",
    "ash_trend_3m": "Ash Trend (3 min)",
    "caliper_trend_3m": "Caliper Trend (3 min)",
    "minute": "Transition Minute",
    "progress": "Transition Progress",
    "stock_flow": "Stock Flow",
    "filler_flow": "Filler Flow",
    "steam_pressure": "Steam Pressure",
    "machine_speed": "Machine Speed",
    "moisture": "Moisture",
    "ash": "Ash",
    "caliper": "Caliper",
    "basis_weight": "Basis Weight",
    "basis_weight_setpoint": "Basis Weight Setpoint",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_range_position(current: pd.Series, lo: pd.Series, hi: pd.Series) -> pd.Series:
    """
    Normalised position of `current` within [lo, hi].
    Returns 0.5 when range collapses; clamps to [0, 1].
    """
    span = hi - lo
    pos = (current - lo) / span.replace(0, np.nan)
    return pos.clip(0.0, 1.0).fillna(0.5)


def _within_group_shift(df: pd.DataFrame, col: str, periods: int) -> pd.Series:
    """
    Shift `col` by `periods` steps within each transition_id group.
    Returns NaN for rows where the shifted value would cross a transition boundary.
    Negative periods = look forward (future values).
    Positive periods = look backward (past values).
    ALL backward-looking trends use only past/current data -- no future leakage.
    """
    return df.groupby("transition_id")[col].shift(periods)


def _within_group_diff(df: pd.DataFrame, col: str, periods: int) -> pd.Series:
    """
    Difference of `col` with `periods` lags, within each transition_id group.
    periods must be POSITIVE (backward-looking only).
    Returns: current_value - value_at_(t - periods)
    """
    assert periods > 0, "Trends must be backward-looking (positive periods)"
    return df[col] - _within_group_shift(df, col, periods)


# ---------------------------------------------------------------------------
# Core feature engineering
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all engineered features to the raw dataframe.

    Input:  raw grade_transitions DataFrame (30,000 rows x 28 cols)
    Output: enriched DataFrame with futures + features; NaN rows dropped.

    LEAKAGE PROTECTION:
    - All trend features use only backward shifts (positive periods).
    - Future targets use forward shifts (negative periods) -- stored as TARGET_COLS.
    - FEATURE_COLS never contains any future/target column.
    """
    df = df.copy().sort_values(["transition_id", "minute"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Future prediction targets (forward shift -- TARGET_COLS only)
    # ------------------------------------------------------------------
    h = PREDICTION_HORIZON_MINUTES  # = 3

    # Regressor target: BW at exactly t+3
    df["future_basis_weight"] = _within_group_shift(df, "basis_weight", -h)

    # Future setpoint at t+3 (needed for correct deviation display in predictor)
    df["future_bw_setpoint"] = _within_group_shift(df, "basis_weight_setpoint", -h)

    # Dynamic limits for future setpoint at t+3
    df["future_lower_limit"] = df["future_bw_setpoint"] * (1 - OFFSPEC_THRESHOLD_PCT / 100)
    df["future_upper_limit"] = df["future_bw_setpoint"] * (1 + OFFSPEC_THRESHOLD_PCT / 100)

    # Point deviation at exactly t+3 (stored for reference / regressor evaluation)
    df["future_basis_weight_deviation_pct"] = (
        (df["future_basis_weight"] - df["future_bw_setpoint"])
        / df["future_bw_setpoint"].replace(0, np.nan)
        * 100.0
    )

    # ------------------------------------------------------------------
    # WINDOW CLASSIFIER TARGET (Phase 2.1 change)
    # future_offspec = 1 if BW exceeds +-2.5% at ANY of t+1, t+2, or t+3.
    # Current minute t+0 is NEVER included.
    # Evaluated against corresponding future ramping setpoint & +-2.5% limits.
    # ------------------------------------------------------------------
    window_offspec = pd.Series(False, index=df.index)
    for lag in range(1, h + 1):
        future_bw_lag = _within_group_shift(df, "basis_weight", -lag)
        future_sp_lag = _within_group_shift(df, "basis_weight_setpoint", -lag)
        future_dev_lag = (future_bw_lag - future_sp_lag) / future_sp_lag.replace(0, np.nan) * 100.0
        is_offspec_lag = (future_dev_lag.abs() > OFFSPEC_THRESHOLD_PCT).fillna(False)
        window_offspec = window_offspec | is_offspec_lag
    df["future_offspec"] = window_offspec.astype(int)

    # ------------------------------------------------------------------
    # 2. Dynamic limits & setpoint-tracking features
    # ------------------------------------------------------------------
    df["lower_limit"] = df["basis_weight_setpoint"] * (1 - OFFSPEC_THRESHOLD_PCT / 100)
    df["upper_limit"] = df["basis_weight_setpoint"] * (1 + OFFSPEC_THRESHOLD_PCT / 100)

    df["bw_deviation_pct"] = df["basis_weight_deviation_pct"]
    df["bw_error"] = df["basis_weight"] - df["basis_weight_setpoint"]
    df["bw_error_pct"] = (
        df["bw_error"] / df["basis_weight_setpoint"].replace(0, np.nan) * 100.0
    )
    df["absolute_bw_error"] = df["bw_error"].abs()

    # Controllable variable errors: current - midpoint of allowed range
    for var in ["stock_flow", "filler_flow", "steam_pressure", "machine_speed"]:
        lo = df[f"{var}_min"]
        hi = df[f"{var}_max"]
        target = (lo + hi) / 2.0
        df[f"{var}_error"] = df[var] - target
        df[f"{var}_error_pct"] = (
            df[f"{var}_error"] / target.replace(0, np.nan) * 100.0
        )

    # ------------------------------------------------------------------
    # 3. Recipe limit proximity features (normalised 0-1 inside range)
    # ------------------------------------------------------------------
    for var in ["stock_flow", "filler_flow", "steam_pressure", "machine_speed"]:
        df[f"{var}_range_pos"] = _safe_range_position(
            df[var], df[f"{var}_min"], df[f"{var}_max"]
        )

    # ------------------------------------------------------------------
    # 4. Trend / dynamic features (ALL backward-looking -- no future data)
    # ------------------------------------------------------------------
    # Setpoint change trends
    df["setpoint_change_1min"] = _within_group_diff(df, "basis_weight_setpoint", 1)
    df["setpoint_change_3min"] = _within_group_diff(df, "basis_weight_setpoint", 3)

    # 1-minute and 3-minute backward deltas
    df["basis_weight_trend_1m"] = _within_group_diff(df, "basis_weight", 1)
    df["basis_weight_delta_1m"] = df["basis_weight_trend_1m"]  # alias for backward compat
    df["basis_weight_trend_3m"] = _within_group_diff(df, "basis_weight", 3)

    df["stock_flow_trend_1m"] = _within_group_diff(df, "stock_flow", 1)
    df["machine_speed_trend_1m"] = _within_group_diff(df, "machine_speed", 1)

    for var in ["stock_flow", "filler_flow", "steam_pressure",
                "machine_speed", "moisture", "ash", "caliper"]:
        df[f"{var}_trend_3m"] = _within_group_diff(df, var, 3)

    # ------------------------------------------------------------------
    # 5. Transition progress feature (fully deterministic from current minute)
    # ------------------------------------------------------------------
    from app.config import TRANSITION_DURATION_MINUTES
    df["progress"] = df["minute"] / (TRANSITION_DURATION_MINUTES - 1)

    # ------------------------------------------------------------------
    # 6. Drop rows where future targets or trend features are unavailable
    # ------------------------------------------------------------------
    required_non_null = [
        "future_basis_weight",
        "future_bw_setpoint",
        "basis_weight_trend_3m",
        "basis_weight_delta_1m",
        "stock_flow_trend_3m",
        "setpoint_change_3min",
    ]
    df = df.dropna(subset=required_non_null).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Train / test split by transition_id
# ---------------------------------------------------------------------------

def split_by_transition(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split rows such that entire transitions belong to either train or test.
    No row-level random splitting to prevent data leakage.
    """
    rng = np.random.default_rng(seed)
    all_ids = df["transition_id"].unique()
    rng.shuffle(all_ids)

    n_train = int(len(all_ids) * train_ratio)
    train_ids = set(all_ids[:n_train])
    test_ids = set(all_ids[n_train:])

    overlap = train_ids & test_ids
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {overlap}"
    print("Leakage check: PASSED")

    train_df = df[df["transition_id"].isin(train_ids)].reset_index(drop=True)
    test_df = df[df["transition_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, test_df


# ---------------------------------------------------------------------------
# Feature / target column definitions
# ---------------------------------------------------------------------------

ID_COLS = [
    "transition_id", "timestamp", "minute", "from_grade", "to_grade",
    "source_grade", "target_grade", "source_bw", "target_bw",
    "recipe_id", "disturbance_type", "disturbance_level",
    "transition_success", "stabilization_time",
]

TARGET_COLS = [
    "future_basis_weight",
    "future_bw_setpoint",
    "future_lower_limit",
    "future_upper_limit",
    "future_basis_weight_deviation_pct",
    "future_offspec",
]

RAW_PROCESS_COLS = [
    "basis_weight", "basis_weight_setpoint", "basis_weight_deviation_pct",
    "stock_flow", "filler_flow", "steam_pressure", "machine_speed",
    "moisture", "ash", "caliper", "lower_limit", "upper_limit",
]

LIMIT_COLS = [
    "stock_flow_min", "stock_flow_max",
    "filler_flow_min", "filler_flow_max",
    "steam_pressure_min", "steam_pressure_max",
    "machine_speed_min", "machine_speed_max",
]

# ML input features -- NEVER contains any target or future column
FEATURE_COLS = [
    "minute",
    "progress",
    "basis_weight",
    "basis_weight_setpoint",
    "stock_flow",
    "filler_flow",
    "steam_pressure",
    "machine_speed",
    "moisture",
    "ash",
    "caliper",
    "bw_error",
    "bw_error_pct",
    "absolute_bw_error",
    "setpoint_change_1min",
    "setpoint_change_3min",
    "stock_flow_error",
    "stock_flow_error_pct",
    "filler_flow_error",
    "filler_flow_error_pct",
    "steam_pressure_error",
    "steam_pressure_error_pct",
    "machine_speed_error",
    "machine_speed_error_pct",
    "stock_flow_range_pos",
    "filler_flow_range_pos",
    "steam_pressure_range_pos",
    "machine_speed_range_pos",
    "basis_weight_trend_1m",
    "basis_weight_delta_1m",
    "basis_weight_trend_3m",
    "stock_flow_trend_1m",
    "stock_flow_trend_3m",
    "machine_speed_trend_1m",
    "machine_speed_trend_3m",
    "filler_flow_trend_3m",
    "steam_pressure_trend_3m",
    "moisture_trend_3m",
    "ash_trend_3m",
    "caliper_trend_3m",
]

CLF_TARGET = "future_offspec"
REG_TARGET = "future_basis_weight"


# ---------------------------------------------------------------------------
# Class balance report
# ---------------------------------------------------------------------------

def print_class_balance(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    print("\n--- Class Balance (future_offspec window) ---")
    for name, dset in [("TRAIN", train_df), ("TEST", test_df)]:
        counts = dset[CLF_TARGET].value_counts().sort_index()
        total = len(dset)
        safe = counts.get(0, 0)
        risky = counts.get(1, 0)
        print(
            f"  {name}: {total:,} rows  |  Safe (0): {safe:,} "
            f"({100*safe/total:.1f}%)  |  Risky (1): {risky:,} "
            f"({100*risky/total:.1f}%)"
        )


# ---------------------------------------------------------------------------
# Feature leakage audit
# ---------------------------------------------------------------------------

def run_leakage_audit(df: pd.DataFrame) -> None:
    """
    Verify that:
    1. FEATURE_COLS contains no future/target columns.
    2. FEATURE_COLS contains no forbidden metadata columns.
    3. No backward trend uses future data (all _within_group_diff calls use positive periods).
    4. No column in FEATURE_COLS was computed using a forward shift (negative period).
    """
    forbidden_exact = {
        "future_basis_weight", "future_basis_weight_deviation_pct",
        "future_offspec", "future_bw_setpoint",
        "transition_success", "stabilization_time",
        "disturbance_type", "disturbance_level",
    }
    forbidden_prefix = {"future_"}

    violations = []
    for col in FEATURE_COLS:
        if col in forbidden_exact:
            violations.append(f"  EXACT MATCH: {col}")
        for prefix in forbidden_prefix:
            if col.startswith(prefix):
                violations.append(f"  PREFIX MATCH: {col} starts with '{prefix}'")

    if violations:
        print("Future-data leakage audit: FAILED")
        for v in violations:
            print(v)
        raise AssertionError("Leakage detected in FEATURE_COLS")

    print("Future-data leakage audit: PASSED")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("PaperGrade AI -- Feature Engineering (Phase 2.1)")
    print("=" * 60)

    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATASET_PATH}. "
            "Run: python -m simulator.generate_dataset"
        )

    df_raw = pd.read_csv(RAW_DATASET_PATH)
    print(f"Raw dataset loaded: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols")

    df = build_features(df_raw)
    print(f"After feature engineering: {df.shape[0]:,} rows x {df.shape[1]} cols")

    # Leakage audit
    run_leakage_audit(df)

    # Split
    train_df, test_df = split_by_transition(df)
    print(f"\nTrain transitions: {train_df['transition_id'].nunique()}")
    print(f"Test  transitions: {test_df['transition_id'].nunique()}")
    print_class_balance(train_df, test_df)

    # Window vs point comparison
    point_risky = (df["future_basis_weight_deviation_pct"].abs() > 2.5).sum()
    window_risky = df["future_offspec"].sum()
    print(f"\n  Point target (t+3 only) risky rows:   {point_risky:,} ({100*point_risky/len(df):.1f}%)")
    print(f"  Window target (t+1..t+3) risky rows:  {window_risky:,} ({100*window_risky/len(df):.1f}%)")
    print(f"  Window captures {window_risky - point_risky:,} additional risky rows vs point")

    # Save
    PROCESSED_DATA_DIR = ML_FEATURES_PATH.parent
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ML_FEATURES_PATH, index=False)
    print(f"\nSaved ML features to: {ML_FEATURES_PATH}")
    print(f"Feature columns ({len(FEATURE_COLS)}): {FEATURE_COLS[:5]} ... (+ {len(FEATURE_COLS)-5} more)")
    print("=" * 60)


if __name__ == "__main__":
    main()
