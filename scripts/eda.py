"""
Basic exploratory data analysis for the synthetic grade transition dataset.

Run from project root:
    python scripts/eda.py

Outputs Plotly HTML charts to outputs/eda/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import EDA_OUTPUT_DIR, OFFSPEC_THRESHOLD_PCT, RAW_DATASET_PATH


PROCESS_VARS = [
    "stock_flow",
    "filler_flow",
    "steam_pressure",
    "machine_speed",
    "moisture",
    "ash",
    "caliper",
]


def load_data() -> pd.DataFrame:
    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_DATASET_PATH}. "
            "Run: python -m simulator.generate_dataset"
        )
    return pd.read_csv(RAW_DATASET_PATH)


def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    print("Columns:")
    for col in df.columns:
        print(f"  - {col}")

    print("\n--- Descriptive Statistics (key variables) ---")
    key_cols = ["basis_weight", "basis_weight_deviation_pct"] + PROCESS_VARS
    print(df[key_cols].describe().round(3).to_string())

    meta = df.groupby("transition_id")["transition_success"].first()
    print("\n--- Success / Failure ---")
    print(f"Successful transitions: {meta.sum()} ({100 * meta.mean():.1f}%)")
    print(f"Failed transitions:     {(~meta).sum()} ({100 * (1 - meta.mean()):.1f}%)")

    print("\n--- Disturbance Distribution ---")
    dist = df.groupby("transition_id")["disturbance_type"].first().value_counts()
    print(dist.to_string())

    print("\n--- Correlation with basis_weight_deviation_pct ---")
    corr = df[PROCESS_VARS + ["basis_weight_deviation_pct"]].corr()["basis_weight_deviation_pct"].drop("basis_weight_deviation_pct")
    corr_sorted = corr.abs().sort_values(ascending=False)
    for var, val in corr_sorted.items():
        sign = corr[var]
        print(f"  {var:20s}  r = {sign:+.4f}  (|r| = {val:.4f})")
    print("=" * 60 + "\n")


def _pick_example_transition(df: pd.DataFrame, success: bool) -> int:
    """Pick a representative transition ID for plotting."""
    meta = df.groupby("transition_id").agg(
        transition_success=("transition_success", "first"),
        max_dev=("basis_weight_deviation_pct", lambda x: x.abs().max()),
    )
    subset = meta[meta["transition_success"] == success]
    if subset.empty:
        raise ValueError(f"No {'successful' if success else 'failed'} transitions found.")
    # Pick one with interesting deviation magnitude
    if success:
        return int(subset.nsmallest(5, "max_dev").index[0])
    return int(subset.nlargest(5, "max_dev").index[0])


def plot_successful_trajectory(df: pd.DataFrame, out_dir: Path) -> None:
    tid = _pick_example_transition(df, success=True)
    sub = df[df["transition_id"] == tid].sort_values("minute")
    info = sub.iloc[0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["basis_weight"], name="Basis Weight", line=dict(color="#2563eb", width=2)))
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["basis_weight_setpoint"], name="Setpoint", line=dict(color="#16a34a", dash="dash")))
    upper = sub["basis_weight_setpoint"] * (1 + OFFSPEC_THRESHOLD_PCT / 100)
    lower = sub["basis_weight_setpoint"] * (1 - OFFSPEC_THRESHOLD_PCT / 100)
    fig.add_trace(go.Scatter(x=sub["minute"], y=upper, name=f"Upper spec (+{OFFSPEC_THRESHOLD_PCT}%)", line=dict(color="#dc2626", dash="dot")))
    fig.add_trace(go.Scatter(x=sub["minute"], y=lower, name=f"Lower spec (-{OFFSPEC_THRESHOLD_PCT}%)", line=dict(color="#dc2626", dash="dot")))

    fig.update_layout(
        title=f"Successful Transition — {info['from_grade']} → {info['to_grade']} (ID {tid})",
        xaxis_title="Minute",
        yaxis_title="Basis Weight (GSM)",
        template="plotly_white",
        height=450,
    )
    fig.write_html(out_dir / "01_successful_basis_weight_trajectory.html")


def plot_failed_trajectory(df: pd.DataFrame, out_dir: Path) -> None:
    tid = _pick_example_transition(df, success=False)
    sub = df[df["transition_id"] == tid].sort_values("minute")
    info = sub.iloc[0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["basis_weight"], name="Basis Weight", line=dict(color="#dc2626", width=2)))
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["basis_weight_setpoint"], name="Setpoint", line=dict(color="#16a34a", dash="dash")))
    upper = sub["basis_weight_setpoint"] * (1 + OFFSPEC_THRESHOLD_PCT / 100)
    lower = sub["basis_weight_setpoint"] * (1 - OFFSPEC_THRESHOLD_PCT / 100)
    fig.add_trace(go.Scatter(x=sub["minute"], y=upper, name="Upper spec", line=dict(color="#991b1b", dash="dot")))
    fig.add_trace(go.Scatter(x=sub["minute"], y=lower, name="Lower spec", line=dict(color="#991b1b", dash="dot")))

    fig.update_layout(
        title=f"Failed Transition — {info['from_grade']} → {info['to_grade']} | {info['disturbance_type']} (ID {tid})",
        xaxis_title="Minute",
        yaxis_title="Basis Weight (GSM)",
        template="plotly_white",
        height=450,
    )
    fig.write_html(out_dir / "02_failed_basis_weight_trajectory.html")


def plot_failed_process_params(df: pd.DataFrame, out_dir: Path) -> None:
    tid = _pick_example_transition(df, success=False)
    sub = df[df["transition_id"] == tid].sort_values("minute")
    info = sub.iloc[0]

    fig = make_subplots(rows=2, cols=2, subplot_titles=("Stock Flow", "Machine Speed", "Steam Pressure", "Filler Flow"))
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["stock_flow"], line=dict(color="#2563eb")), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["machine_speed"], line=dict(color="#7c3aed")), row=1, col=2)
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["steam_pressure"], line=dict(color="#ea580c")), row=2, col=1)
    fig.add_trace(go.Scatter(x=sub["minute"], y=sub["filler_flow"], line=dict(color="#0891b2")), row=2, col=2)

    fig.update_layout(
        title=f"Process Parameters — Failed Transition (ID {tid}, {info['disturbance_type']})",
        template="plotly_white",
        height=550,
        showlegend=False,
    )
    fig.write_html(out_dir / "03_failed_process_parameters.html")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    cols = PROCESS_VARS + ["basis_weight_deviation_pct"]
    corr = df[cols].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap — Process Variables vs Basis Weight Deviation",
    )
    fig.update_layout(height=550, template="plotly_white")
    fig.write_html(out_dir / "04_correlation_heatmap.html")


def plot_success_failure_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    meta = df.groupby("transition_id").agg(
        transition_success=("transition_success", "first"),
        disturbance_type=("disturbance_type", "first"),
    ).reset_index()
    meta["outcome"] = meta["transition_success"].map({True: "Successful", False: "Failed"})

    fig = px.histogram(
        meta,
        x="disturbance_type",
        color="outcome",
        barmode="group",
        title="Success vs Failure by Disturbance Type",
        color_discrete_map={"Successful": "#16a34a", "Failed": "#dc2626"},
    )
    fig.update_layout(template="plotly_white", height=450, xaxis_title="Disturbance Type", yaxis_title="Transition Count")
    fig.write_html(out_dir / "05_success_failure_distribution.html")


def main() -> None:
    df = load_data()
    print_summary(df)

    EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_successful_trajectory(df, EDA_OUTPUT_DIR)
    plot_failed_trajectory(df, EDA_OUTPUT_DIR)
    plot_failed_process_params(df, EDA_OUTPUT_DIR)
    plot_correlation_heatmap(df, EDA_OUTPUT_DIR)
    plot_success_failure_distribution(df, EDA_OUTPUT_DIR)

    print(f"EDA charts saved to: {EDA_OUTPUT_DIR}")
    for f in sorted(EDA_OUTPUT_DIR.glob("*.html")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
