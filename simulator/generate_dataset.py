"""
Generate the synthetic grade transition dataset and validate it.

Run from project root:
    python -m simulator.generate_dataset
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on path when run as script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    NUM_TRANSITIONS,
    OFFSPEC_THRESHOLD_PCT,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    TARGET_SUCCESS_RATE,
    TRANSITION_DURATION_MINUTES,
)
from simulator.paper_simulator import DISTURBANCE_TYPES, GRADE_RECIPES, simulate_transition, list_grades

REQUIRED_COLUMNS = [
    "transition_id",
    "timestamp",
    "minute",
    "from_grade",
    "to_grade",
    "recipe_id",
    "basis_weight_setpoint",
    "basis_weight",
    "basis_weight_deviation_pct",
    "stock_flow",
    "filler_flow",
    "steam_pressure",
    "machine_speed",
    "moisture",
    "ash",
    "caliper",
    "stock_flow_min",
    "stock_flow_max",
    "filler_flow_min",
    "filler_flow_max",
    "steam_pressure_min",
    "steam_pressure_max",
    "machine_speed_min",
    "machine_speed_max",
    "disturbance_type",
    "disturbance_level",
    "transition_success",
    "stabilization_time",
]


def _choose_disturbance(rng: np.random.Generator, force_disturbed: bool) -> tuple[str, float]:
    """Pick disturbance type and intensity for a transition."""
    if not force_disturbed:
        return "NONE", 0.0

    disturbed_types = [d for d in DISTURBANCE_TYPES if d != "NONE"]
    dtype = rng.choice(disturbed_types)
    level = float(rng.uniform(0.35, 1.0))
    return dtype, level


def generate_dataset(
    num_transitions: int = NUM_TRANSITIONS,
    duration_minutes: int = TRANSITION_DURATION_MINUTES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate all transitions and combine into one DataFrame."""
    rng = np.random.default_rng(seed)
    grades = list_grades()
    all_frames: list[pd.DataFrame] = []

    # Pre-assign which transitions get disturbances (~30% disturbed)
    num_success_target = int(num_transitions * TARGET_SUCCESS_RATE)
    success_flags = np.array([True] * num_success_target + [False] * (num_transitions - num_success_target))
    rng.shuffle(success_flags)

    for tid in range(1, num_transitions + 1):
        from_grade = rng.choice(grades)
        to_grade = rng.choice([g for g in grades if g != from_grade])

        # Intended outcome guides disturbance selection (not a perfect mapping)
        intended_success = bool(success_flags[tid - 1])
        if intended_success:
            if rng.random() < 0.88:
                disturbance_type, disturbance_level = "NONE", 0.0
            else:
                disturbance_type, disturbance_level = _choose_disturbance(rng, force_disturbed=True)
                disturbance_level *= rng.uniform(0.15, 0.40)
        else:
            disturbance_type, disturbance_level = _choose_disturbance(rng, force_disturbed=True)
            disturbance_level = max(disturbance_level, rng.uniform(0.45, 1.0))

        result = simulate_transition(
            transition_id=tid,
            from_grade=from_grade,
            to_grade=to_grade,
            disturbance_type=disturbance_type,
            disturbance_level=disturbance_level,
            duration_minutes=duration_minutes,
            rng=np.random.default_rng(seed + tid * 997),
        )
        all_frames.append(result.rows)

    return pd.concat(all_frames, ignore_index=True)


def validate_dataset(df: pd.DataFrame, expected_steps: int = TRANSITION_DURATION_MINUTES) -> dict:
    """Run validation checks and return a summary dict."""
    summary: dict = {}

    summary["num_rows"] = len(df)
    summary["num_columns"] = len(df.columns)
    summary["num_transitions"] = df["transition_id"].nunique()

    transition_meta = df.groupby("transition_id")["transition_success"].first()
    summary["successful_transitions"] = int(transition_meta.sum())
    summary["failed_transitions"] = int((~transition_meta).sum())
    summary["pct_successful"] = round(100 * summary["successful_transitions"] / summary["num_transitions"], 2)
    summary["pct_failed"] = round(100 * summary["failed_transitions"] / summary["num_transitions"], 2)

    offspec = df["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT
    summary["offspec_rows"] = int(offspec.sum())
    summary["pct_offspec_rows"] = round(100 * summary["offspec_rows"] / len(df), 2)
    summary["max_positive_deviation"] = round(df["basis_weight_deviation_pct"].max(), 4)
    summary["max_negative_deviation"] = round(df["basis_weight_deviation_pct"].min(), 4)

    summary["missing_values"] = int(df.isnull().sum().sum())
    summary["duplicate_rows"] = int(df.duplicated().sum())

    # Per-transition step count
    steps_per_transition = df.groupby("transition_id").size()
    wrong_steps = steps_per_transition[steps_per_transition != expected_steps]
    summary["transitions_wrong_step_count"] = len(wrong_steps)

    # Recipe limit validity
    limit_checks = (
        (df["stock_flow_min"] <= df["stock_flow_max"]).all()
        and (df["filler_flow_min"] <= df["filler_flow_max"]).all()
        and (df["steam_pressure_min"] <= df["steam_pressure_max"]).all()
        and (df["machine_speed_min"] <= df["machine_speed_max"]).all()
    )
    summary["recipe_limits_valid"] = bool(limit_checks)

    # Non-negative process values
    numeric_cols = [
        "basis_weight", "stock_flow", "filler_flow", "steam_pressure",
        "machine_speed", "moisture", "ash", "caliper",
    ]
    summary["non_negative_values"] = bool((df[numeric_cols] >= 0).all().all())

    # Variation check
    summary["basis_weight_std"] = round(df["basis_weight"].std(), 3)
    summary["unique_from_to_pairs"] = df.groupby("transition_id")[["from_grade", "to_grade"]].first().drop_duplicates().shape[0]

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    summary["missing_required_columns"] = missing_cols

    return summary


def print_validation_report(summary: dict) -> None:
    """Print human-readable validation output."""
    print("\n" + "=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Number of rows:              {summary['num_rows']:,}")
    print(f"Number of columns:           {summary['num_columns']}")
    print(f"Number of transitions:       {summary['num_transitions']}")
    print(f"Successful transitions:      {summary['successful_transitions']}")
    print(f"Failed transitions:          {summary['failed_transitions']}")
    print(f"Percentage successful:       {summary['pct_successful']}%")
    print(f"Percentage failed:           {summary['pct_failed']}%")
    print(f"Off-spec rows:               {summary['offspec_rows']:,}")
    print(f"Percentage off-spec rows:    {summary['pct_offspec_rows']}%")
    print(f"Max positive BW deviation:   {summary['max_positive_deviation']}%")
    print(f"Max negative BW deviation:   {summary['max_negative_deviation']}%")
    print(f"Missing values:              {summary['missing_values']}")
    print(f"Duplicate rows:              {summary['duplicate_rows']}")
    print(f"Wrong step-count transitions:{summary['transitions_wrong_step_count']}")
    print(f"Recipe limits valid:         {summary['recipe_limits_valid']}")
    print(f"Non-negative process values: {summary['non_negative_values']}")
    print(f"Basis Weight std dev:        {summary['basis_weight_std']}")
    print(f"Unique grade-change pairs:   {summary['unique_from_to_pairs']}")

    if summary["missing_required_columns"]:
        print(f"MISSING COLUMNS:             {summary['missing_required_columns']}")
    else:
        print("All required columns present: YES")
    print("=" * 60 + "\n")


def main() -> None:
    print("PaperGrade AI — Synthetic Dataset Generator")
    print(f"Seed: {RANDOM_SEED} | Transitions: {NUM_TRANSITIONS} | Minutes/transition: {TRANSITION_DURATION_MINUTES}")
    print(f"Grades: {', '.join(GRADE_RECIPES.keys())}\n")

    df = generate_dataset()
    RAW_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATASET_PATH, index=False)
    print(f"Saved dataset to: {RAW_DATASET_PATH}")

    summary = validate_dataset(df)
    print_validation_report(summary)


if __name__ == "__main__":
    main()
