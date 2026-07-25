"""
Correlation intelligence module — PaperGrade AI.

Calculates Pearson and Spearman correlations between process variables
and Basis Weight deviation (current and future).  Satisfies the hackathon
requirement: "Find correlations in various loops/system parameters and new
correlations which may impact the process."

Results are returned as a clean DataFrame for the dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Variables to correlate with BW deviation
# ---------------------------------------------------------------------------

RAW_VARS = [
    "stock_flow",
    "filler_flow",
    "steam_pressure",
    "machine_speed",
    "moisture",
    "ash",
    "caliper",
]

ERROR_VARS = [
    "bw_error_pct",
    "stock_flow_error_pct",
    "filler_flow_error_pct",
    "steam_pressure_error_pct",
    "machine_speed_error_pct",
]

TREND_VARS = [
    "basis_weight_trend_3m",
    "stock_flow_trend_3m",
    "filler_flow_trend_3m",
    "steam_pressure_trend_3m",
    "machine_speed_trend_3m",
    "moisture_trend_3m",
    "ash_trend_3m",
    "caliper_trend_3m",
]

# Human-readable labels
VAR_LABELS: dict[str, str] = {
    "stock_flow": "Stock Flow",
    "filler_flow": "Filler Flow",
    "steam_pressure": "Steam Pressure",
    "machine_speed": "Machine Speed",
    "moisture": "Moisture",
    "ash": "Ash",
    "caliper": "Caliper",
    "bw_error_pct": "BW Error %",
    "stock_flow_error_pct": "Stock Flow Deviation %",
    "filler_flow_error_pct": "Filler Flow Deviation %",
    "steam_pressure_error_pct": "Steam Pressure Deviation %",
    "machine_speed_error_pct": "Machine Speed Deviation %",
    "basis_weight_trend_3m": "BW Trend (3 min)",
    "stock_flow_trend_3m": "Stock Flow Trend (3 min)",
    "filler_flow_trend_3m": "Filler Flow Trend (3 min)",
    "steam_pressure_trend_3m": "Steam Pressure Trend (3 min)",
    "machine_speed_trend_3m": "Machine Speed Trend (3 min)",
    "moisture_trend_3m": "Moisture Trend (3 min)",
    "ash_trend_3m": "Ash Trend (3 min)",
    "caliper_trend_3m": "Caliper Trend (3 min)",
}


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Return Spearman r, or NaN if computation fails."""
    try:
        r, _ = stats.spearmanr(x, y)
        return float(r)
    except Exception:
        return np.nan


def compute_correlations(
    df: pd.DataFrame,
    target: str = "basis_weight_deviation_pct",
    variables: list[str] | None = None,
    method: Literal["both", "pearson", "spearman"] = "both",
) -> pd.DataFrame:
    """
    Compute Pearson and/or Spearman correlations between `target`
    and each variable in `variables`.

    Args:
        df         : feature DataFrame (usually training set)
        target     : column to correlate against
        variables  : list of predictor column names; defaults to RAW_VARS + ERROR_VARS + TREND_VARS
        method     : "both", "pearson", or "spearman"

    Returns:
        DataFrame with columns: variable, label, pearson_r, spearman_r,
        abs_pearson, abs_spearman, direction, strength
    """
    if variables is None:
        variables = [v for v in (RAW_VARS + ERROR_VARS + TREND_VARS) if v in df.columns]

    y = df[target].dropna().values
    rows = []

    for var in variables:
        if var not in df.columns:
            continue
        x_raw = df[var]
        valid = df[[var, target]].dropna()
        if len(valid) < 30:
            continue
        x = valid[var].values
        y_v = valid[target].values

        pearson_r = float(valid.corr().loc[var, target])
        spearman_r = _safe_spearman(x, y_v)

        rows.append({
            "variable": var,
            "label": VAR_LABELS.get(var, var),
            "pearson_r": round(pearson_r, 4),
            "spearman_r": round(spearman_r, 4),
            "abs_pearson": round(abs(pearson_r), 4),
            "abs_spearman": round(abs(spearman_r), 4),
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Add direction and strength labels
    result["direction"] = result["pearson_r"].apply(
        lambda r: "positive" if r > 0.02 else ("negative" if r < -0.02 else "neutral")
    )
    result["strength"] = result["abs_pearson"].apply(
        lambda v: "STRONG" if v >= 0.4 else ("MODERATE" if v >= 0.2 else "WEAK")
    )
    result = result.sort_values("abs_pearson", ascending=False).reset_index(drop=True)
    return result


def top_correlations(
    df: pd.DataFrame,
    target: str = "basis_weight_deviation_pct",
    n: int = 8,
) -> pd.DataFrame:
    """Return the n strongest correlates with the given target."""
    corr = compute_correlations(df, target=target)
    return corr.head(n)


def correlations_with_future_target(df: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """
    Correlations with the FUTURE deviation — more directly relevant
    for understanding what drives upcoming off-spec events.
    """
    if "future_basis_weight_deviation_pct" not in df.columns:
        return pd.DataFrame()
    return compute_correlations(
        df,
        target="future_basis_weight_deviation_pct",
        variables=[v for v in (ERROR_VARS + TREND_VARS) if v in df.columns],
    ).head(n)


def print_correlation_report(df: pd.DataFrame) -> None:
    """Console output for correlation analysis."""
    print("\n" + "=" * 60)
    print("CORRELATION INTELLIGENCE REPORT")
    print("=" * 60)

    print("\n--- Top correlates with CURRENT BW deviation ---")
    top = top_correlations(df, target="basis_weight_deviation_pct")
    for _, row in top.iterrows():
        print(
            f"  {row['label']:35s}  r={row['pearson_r']:+.4f}  "
            f"ρ={row['spearman_r']:+.4f}  {row['strength']}"
        )

    print("\n--- Top correlates with FUTURE BW deviation (3-min ahead) ---")
    fut = correlations_with_future_target(df)
    for _, row in fut.iterrows():
        print(
            f"  {row['label']:35s}  r={row['pearson_r']:+.4f}  "
            f"ρ={row['spearman_r']:+.4f}  {row['strength']}"
        )
    print("=" * 60)
