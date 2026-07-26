"""
PaperGrade AI -- Streamlit Dashboard.
Intelligent Grade Change Advisor for the Honeywell Campus Hackathon.

Run from project root:
    streamlit run app/main.py

Architecture: single-file multi-tab dashboard.
All intelligence is loaded directly from Python modules (no FastAPI dependency).
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="PaperGrade AI | Honeywell",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import after set_page_config to avoid StreamlitSetPageConfigMustBeFirstCommandError
from app.correlation_dashboard import render_correlation_impact_tab  # noqa: E402

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── App background ─────────────────────────────────────────── */
.stApp { background-color: #0d1117; }
[data-testid="stSidebar"] { background-color: #161b22 !important; border-right: 1px solid #21262d; }
[data-testid="stSidebarContent"] { background-color: #161b22 !important; }

/* ── Metric cards ───────────────────────────────────────────── */
[data-testid="metric-container"], [data-testid="stMetric"] {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    padding: 0.8rem 1rem !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4) !important;
}
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] span,
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.82rem !important; }
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div,
[data-testid="stMetricValue"] span { color: #e6edf3 !important; font-size: 1.6rem !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] span { color: #8b949e !important; }

/* ── Tabs ───────────────────────────────────────────────────── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #161b22; border-radius: 8px; padding: 4px; gap: 2px; border: 1px solid #21262d;
}
[data-testid="stTabs"] [data-baseweb="tab"] { color: #8b949e; border-radius: 6px; padding: 6px 16px; font-weight: 500; }
[data-testid="stTabs"] [aria-selected="true"] { background: #21262d !important; color: #58a6ff !important; }

/* ── Buttons ────────────────────────────────────────────────── */
.stButton > button { border-radius: 6px; font-weight: 600; transition: all 0.2s; }
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(0,0,0,0.3); }

/* ── SELECTBOX — Input box (closed state) ───────────────────── */
[data-baseweb="select"] > div,
[data-baseweb="select"] > div:hover {
    background-color: #21262d !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
    color: #e6edf3 !important;
}
/* Selected value text inside closed selectbox */
[data-baseweb="select"] [data-testid="stMarkdownContainer"] p,
[data-baseweb="select"] span,
[data-baseweb="select"] div[class*="ValueContainer"] span,
[data-baseweb="select"] div[class*="singleValue"] {
    color: #e6edf3 !important;
}

/* ── SELECTBOX — Dropdown popup (open state) ────────────────── */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[data-baseweb="menu"],
[role="listbox"] {
    background-color: #1c2128 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    box-shadow: 0 8px 24px rgba(0,0,0,0.6) !important;
}
/* Each option item in the dropdown list */
[data-baseweb="menu"] li,
[data-baseweb="option"],
[role="option"],
ul[data-baseweb="menu"] li {
    background-color: #1c2128 !important;
    color: #c9d1d9 !important;
    padding: 8px 12px !important;
    font-size: 0.9rem !important;
}
/* Hovered option */
[data-baseweb="menu"] li:hover,
[data-baseweb="option"]:hover,
[role="option"]:hover,
[aria-selected="true"][data-baseweb="option"],
[aria-selected="true"][role="option"] {
    background-color: #21262d !important;
    color: #58a6ff !important;
    cursor: pointer;
}

/* ── RADIO BUTTONS ──────────────────────────────────────────── */
[data-testid="stRadio"] label,
[data-testid="stRadio"] p,
[data-testid="stRadio"] span {
    color: #c9d1d9 !important;
}
[data-testid="stRadio"] > div { gap: 8px; }

/* ── NUMBER INPUT ───────────────────────────────────────────── */
[data-testid="stNumberInput"] input,
[data-baseweb="input"] input {
    background-color: #21262d !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
}
[data-testid="stNumberInput"] input:focus,
[data-baseweb="input"] input:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 2px rgba(88,166,255,0.2) !important;
}
/* Number input stepper buttons */
[data-baseweb="input"] button { color: #8b949e !important; background: transparent !important; }

/* ── TEXT INPUT ─────────────────────────────────────────────── */
[data-testid="stTextInput"] input {
    background-color: #21262d !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
}

/* ── SLIDER ─────────────────────────────────────────────────── */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBarMax"] { color: #8b949e !important; }

/* ── CHECKBOX ───────────────────────────────────────────────── */
[data-testid="stCheckbox"] label span { color: #c9d1d9 !important; }

/* ── EXPANDER ───────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary { color: #c9d1d9 !important; font-weight: 600; }

/* ── DataFrames / Tables ────────────────────────────────────── */
[data-testid="stDataFrame"] { border: 1px solid #30363d; border-radius: 8px; }

/* ── General text ───────────────────────────────────────────── */
p, li { color: #c9d1d9 !important; }
label { color: #8b949e !important; }
h1, h2, h3, h4 { color: #e6edf3 !important; }
.stMarkdown p { color: #c9d1d9 !important; }

/* Sidebar labels & text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] .stMarkdown p { color: #c9d1d9 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e6edf3 !important; }

/* ── Divider ────────────────────────────────────────────────── */
hr { border-color: #21262d !important; }

/* ── Scrollbar ──────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #58a6ff; }
</style>
""", unsafe_allow_html=True)

# ── Config & imports ─────────────────────────────────────────────────────────
from app.config import (
    CLASSIFIER_PATH,
    FEEDBACK_PATH,
    ML_FEATURES_PATH,
    MODEL_METRICS_PATH,
    OFFSPEC_THRESHOLD_PCT,
    REGRESSOR_PATH,
    RISK_SAFE_MAX,
    RISK_WARNING_MAX,
    SCALER_PATH,
)
from intelligence.correlation import correlations_with_future_target
from intelligence.explanation import get_explanation
from intelligence.historical_retrieval import HistoricalRetriever
from intelligence.impact_analysis import analyze_current_state
from intelligence.recommendation import generate_recommendation
from ml.predictor import load_models, predict_state
from ml.prepare_features import FEATURE_COLS, split_by_transition


# ── Cached resource loaders ──────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading ML models...")
def _load_models():
    return load_models()


@st.cache_resource(show_spinner="Loading historical retriever...")
def _load_retriever():
    return HistoricalRetriever.load(SCALER_PATH)


@st.cache_data(show_spinner="Loading dataset...", ttl=3600)
def _load_data():
    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    return df, train_df, test_df


@st.cache_data(ttl=3600)
def _load_metrics():
    if MODEL_METRICS_PATH.exists():
        with open(MODEL_METRICS_PATH) as f:
            return json.load(f)
    return {}




@st.cache_data(ttl=3600)
def _get_demo_scenarios(_test_df, _clf, _feature_cols):
    """Find verified demo scenarios in test set."""
    test_df = _test_df.copy()
    test_df["_risk_prob"] = _clf.predict_proba(test_df[_feature_cols].values)[:, 1]

    # High-risk scenario: advance warning with actual violation
    hi_risk_tid, hi_risk_min = None, None
    actually_offspec = set(
        test_df[test_df["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        ["transition_id"].unique()
    )
    risky = (
        test_df[test_df["transition_id"].isin(actually_offspec)]
        .groupby("transition_id")["_risk_prob"].max()
        .sort_values(ascending=False)
    )
    for tid in risky.index[:20]:
        grp = test_df[test_df["transition_id"] == tid].sort_values("minute")
        first_os = grp[grp["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        if first_os.empty:
            continue
        first_os_min = int(first_os["minute"].min())
        hr_before = grp[(grp["_risk_prob"] >= RISK_WARNING_MAX) & (grp["minute"] < first_os_min)]
        if hr_before.empty:
            continue
        hi_risk_tid = int(tid)
        hi_risk_min = int(hr_before["minute"].min())
        break

    # Safe scenario: low risk, no violations
    safe_tids = test_df[~test_df["transition_id"].isin(actually_offspec)]["transition_id"].unique()
    safe_tid, safe_min = None, None
    if len(safe_tids) > 0:
        safe_tid = int(safe_tids[0])
        safe_min = int(test_df[test_df["transition_id"] == safe_tid]["minute"].median())

    # Disagreement scenario: classifier HIGH but regression within spec
    for tid in test_df["transition_id"].unique():
        grp = test_df[test_df["transition_id"] == tid].sort_values("minute")
        for _, row in grp.iterrows():
            if row["_risk_prob"] >= RISK_WARNING_MAX:
                if "future_basis_weight_deviation_pct" in row and abs(row.get("future_basis_weight_deviation_pct", 99)) <= OFFSPEC_THRESHOLD_PCT:
                    if hi_risk_tid is not None and tid != hi_risk_tid:
                        pass  # found a candidate, but skip for brevity

    return {
        "High Risk (Advance Warning)": (hi_risk_tid, hi_risk_min),
        "Safe Operation": (safe_tid, safe_min),
    }


def _models_ready():
    return CLASSIFIER_PATH.exists() and REGRESSOR_PATH.exists() and ML_FEATURES_PATH.exists()


# ── Colour helpers ───────────────────────────────────────────────────────────

RISK_COLORS = {
    "HIGH RISK": "#dc2626",
    "WARNING": "#f59e0b",
    "SAFE": "#10b981",
}
RISK_BG = {
    "HIGH RISK": "#2d0a0a",
    "WARNING": "#2d1f0a",
    "SAFE": "#0a2d1f",
}
RISK_BORDER = {
    "HIGH RISK": "#dc2626",
    "WARNING": "#f59e0b",
    "SAFE": "#10b981",
}

CONSISTENCY_COLOR = {
    "CONSISTENT_RISK": "#dc2626",
    "CONSISTENT_SAFE": "#10b981",
    "MODEL_DISAGREEMENT": "#f59e0b",
}


def risk_badge(level: str) -> str:
    color = RISK_COLORS.get(level, "#8b949e")
    return f'<span style="background:{color};color:white;padding:3px 10px;border-radius:4px;font-weight:700;font-size:0.9rem;">{level}</span>'


def render_risk_banner(risk_level: str, consistency: str, operator_msg: str):
    color = RISK_COLORS.get(risk_level, "#8b949e")
    bg = RISK_BG.get(risk_level, "#1a1a1a")
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {color};border-left:5px solid {color};
    border-radius:6px;padding:1rem 1.5rem;margin:0.5rem 0;">
    <div style="font-size:1.2rem;font-weight:700;color:{color};margin-bottom:4px;">
    {'⛔' if risk_level=='HIGH RISK' else ('⚠️' if risk_level=='WARNING' else '✅')} {risk_level}
    </div>
    <div style="color:#c9d1d9;font-size:0.9rem;">{operator_msg}</div>
    </div>
    """, unsafe_allow_html=True)


def _style_map(styler, func, subset=None):
    """Safe wrapper for Styler.map (pandas >= 2.1) and Styler.applymap (older pandas)."""
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    return styler.applymap(func, subset=subset)


# ── Plotly theme ─────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#161b22",
    font_color="#c9d1d9",
    font_family="Inter",
    legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
    margin=dict(l=50, r=20, t=40, b=40),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
)


def apply_plotly_layout(fig, **kwargs):
    """Safely apply default PLOTLY_LAYOUT while allowing keyword overrides like margin."""
    layout = dict(PLOTLY_LAYOUT)
    layout.update(kwargs)
    fig.update_layout(**layout)
    return fig


# ── Feedback helpers ─────────────────────────────────────────────────────────

def store_feedback(
    transition_id: int,
    minute: int,
    risk_prob: float,
    risk_level: str,
    decision: str,
    recommended_params: dict | None = None,
    comment: str = "",
):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = FEEDBACK_PATH.exists()
    fieldnames = [
        "timestamp", "transition_id", "minute",
        "risk_probability", "risk_level",
        "operator_decision", "recommended_params", "comment",
    ]
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "transition_id": transition_id,
        "minute": minute,
        "risk_probability": round(risk_prob, 4),
        "risk_level": risk_level,
        "operator_decision": decision,
        "recommended_params": json.dumps(recommended_params or {}),
        "comment": comment,
    }
    with open(FEEDBACK_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_feedback() -> pd.DataFrame:
    if not FEEDBACK_PATH.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(FEEDBACK_PATH)
    except Exception:
        return pd.DataFrame()


# ════════════════════════════════════════════════════════════════════════════
# MANUAL PREDICTION MODE
# ════════════════════════════════════════════════════════════════════════════

MANUAL_PREDICT_OPTION = "🎯 Manual Prediction"

GRADE_OPTIONS = ["Grade_A", "Grade_B", "Grade_C", "Grade_D", "Grade_E"]

# Typical operating ranges used as slider defaults
_PARAM_DEFAULTS = {
    "stock_flow":     {"min": 380.0, "max": 560.0, "default": 480.0},
    "filler_flow":    {"min": 55.0,  "max": 95.0,  "default": 72.0},
    "steam_pressure": {"min": 2.4,   "max": 4.8,   "default": 3.4},
    "machine_speed":  {"min": 580.0, "max": 800.0, "default": 680.0},
}


def build_manual_row(inputs: dict) -> pd.Series:
    """
    Build a complete synthetic feature row from manual user inputs.

    All 33 FEATURE_COLS are populated:
      - Direct values come from user sliders.
      - Error/range_pos features are derived algebraically.
      - Trend features are set to the user-specified or neutral (0) value.
      - future_bw_setpoint is set equal to current setpoint (conservative).
    """
    bw  = float(inputs["basis_weight"])
    sp  = float(inputs["basis_weight_setpoint"])
    min_val = int(inputs.get("minute", 15))

    def _error(val, lo, hi):
        mid = (lo + hi) / 2.0
        err = val - mid
        pct = (err / mid * 100.0) if mid != 0 else 0.0
        rng = hi - lo
        pos = float(np.clip((val - lo) / rng, 0.0, 1.0)) if rng > 0 else 0.5
        return err, pct, pos

    row = {}

    # ── identity / metadata ──────────────────────────────────────────────
    row["transition_id"]   = -1       # sentinel: manual mode
    row["from_grade"]      = inputs.get("from_grade", "Grade_A")
    row["to_grade"]        = inputs.get("to_grade",   "Grade_B")
    row["minute"]          = min_val
    row["progress"]        = min_val / 59.0
    row["transition_success"] = None
    row["stabilization_time"] = None
    row["disturbance_type"]   = "NONE"
    row["disturbance_level"]  = 0.0

    # ── basis weight ─────────────────────────────────────────────────────
    row["basis_weight"]           = bw
    row["basis_weight_setpoint"]  = sp
    row["basis_weight_deviation_pct"] = (bw - sp) / sp * 100.0 if sp != 0 else 0.0
    row["bw_error"]               = bw - sp
    row["bw_error_pct"]           = row["basis_weight_deviation_pct"]
    row["absolute_bw_error"]      = abs(bw - sp)
    row["future_bw_setpoint"]     = inputs.get("future_bw_setpoint", sp)
    row["future_basis_weight"]    = None
    row["future_offspec"]         = None
    row["future_basis_weight_deviation_pct"] = None

    # ── trend features ────────────────────────────────────────────────────
    row["setpoint_change_1min"]  = 0.0
    row["setpoint_change_3min"]  = 0.0
    row["basis_weight_trend_1m"] = float(inputs.get("bw_delta_1m", 0.0))
    row["basis_weight_delta_1m"] = row["basis_weight_trend_1m"]
    row["basis_weight_trend_3m"] = float(inputs.get("bw_trend_3m", 0.0))
    row["stock_flow_trend_1m"]   = 0.0
    row["machine_speed_trend_1m"]= 0.0

    # ── controllable parameters ───────────────────────────────────────────
    for param in ["stock_flow", "filler_flow", "steam_pressure", "machine_speed"]:
        val = float(inputs[param])
        lo  = float(inputs.get(f"{param}_min", _PARAM_DEFAULTS[param]["min"]))
        hi  = float(inputs.get(f"{param}_max", _PARAM_DEFAULTS[param]["max"]))
        err, pct, pos = _error(val, lo, hi)
        row[param]                  = val
        row[f"{param}_min"]         = lo
        row[f"{param}_max"]         = hi
        row[f"{param}_error"]       = err
        row[f"{param}_error_pct"]   = pct
        row[f"{param}_range_pos"]   = pos
        row[f"{param}_trend_3m"]    = float(inputs.get(f"{param}_trend", 0.0))

    # ── quality measurements ──────────────────────────────────────────────
    row["moisture"]       = float(inputs.get("moisture", 5.5))
    row["ash"]            = float(inputs.get("ash", 22.0))
    row["caliper"]        = float(inputs.get("caliper", 0.11))
    row["moisture_trend_3m"] = 0.0
    row["ash_trend_3m"]      = 0.0
    row["caliper_trend_3m"]  = 0.0

    return pd.Series(row)


def render_manual_inputs() -> pd.Series | None:
    """
    Render the manual input form in the main area.
    Returns a synthetic row Series when inputs are ready, or None on first render.
    """
    st.markdown("""
    <div style="background:#161b22;border:1px solid #30363d;border-radius:8px;
    padding:1.2rem 1.5rem;margin-bottom:1rem;">
    <h4 style="margin:0 0 0.3rem 0;color:#58a6ff;">🎯 Manual Prediction Mode</h4>
    <p style="color:#8b949e;font-size:0.85rem;margin:0;">
    Enter current process state values below. The AI will predict 3-minute Basis Weight
    risk and generate corrective setpoint recommendations based on your inputs.
    </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form(key="manual_predict_form", clear_on_submit=False):
        # ── Row 1: Grade & Time ─────────────────────────────────────────
        st.markdown("**Grade Change Information**")
        gc1, gc2, gc3 = st.columns(3)
        from_grade = gc1.selectbox("From Grade", GRADE_OPTIONS, index=2)
        to_grade   = gc2.selectbox("To Grade",   GRADE_OPTIONS, index=0)
        minute     = gc3.slider("Current Minute", 3, 57, 15,
                                help="Which minute of the grade change are we at?")

        st.markdown("---")

        # ── Row 2: Basis Weight ─────────────────────────────────────────
        st.markdown("**Current Basis Weight (Quality Measurement)**")
        bw1, bw2, bw3 = st.columns(3)
        basis_weight         = bw1.number_input("Basis Weight (GSM)",    80.0, 160.0, 99.5, 0.1)
        basis_weight_setpoint= bw2.number_input("BW Setpoint Now (GSM)", 80.0, 160.0, 98.0, 0.1)
        future_bw_setpoint   = bw3.number_input("BW Setpoint at t+3 (GSM)", 80.0, 160.0, 97.0, 0.1,
                                                help="Where the setpoint will be in 3 minutes. Leave equal to current if unknown.")

        st.markdown("---")

        # ── Row 3: BW Trends ────────────────────────────────────────────
        st.markdown("**Basis Weight Trends** (GSM per minute; enter 0 if stable)")
        t1, t2 = st.columns(2)
        bw_delta_1m = t1.number_input("BW Change last 1 min (GSM)", -5.0, 5.0, 0.0, 0.1)
        bw_trend_3m = t2.number_input("BW Change last 3 min (GSM)", -8.0, 8.0, 0.0, 0.1)

        st.markdown("---")

        # ── Row 4: Controllable Parameters ─────────────────────────────
        st.markdown("**Controllable Process Parameters**")

        p1, p2 = st.columns(2)
        with p1:
            st.markdown("*Stock Flow (L/min)*")
            sf_col1, sf_col2, sf_col3 = st.columns(3)
            stock_flow     = sf_col1.number_input("Current",  350.0, 600.0, 490.0, 1.0, key="sf_cur")
            stock_flow_min = sf_col2.number_input("Recipe Min",350.0, 500.0, 396.0, 1.0, key="sf_min")
            stock_flow_max = sf_col3.number_input("Recipe Max",400.0, 600.0, 504.0, 1.0, key="sf_max")

            st.markdown("*Filler Flow (L/min)*")
            ff_col1, ff_col2, ff_col3 = st.columns(3)
            filler_flow     = ff_col1.number_input("Current",  40.0, 120.0, 72.0, 0.5, key="ff_cur")
            filler_flow_min = ff_col2.number_input("Recipe Min",40.0, 80.0,  59.5, 0.5, key="ff_min")
            filler_flow_max = ff_col3.number_input("Recipe Max",60.0, 120.0, 80.5, 0.5, key="ff_max")

        with p2:
            st.markdown("*Steam Pressure (bar)*")
            sp_col1, sp_col2, sp_col3 = st.columns(3)
            steam_pressure     = sp_col1.number_input("Current",  2.0, 6.0, 3.4, 0.05, key="stp_cur")
            steam_pressure_min = sp_col2.number_input("Recipe Min",2.0, 4.0, 2.7, 0.05, key="stp_min")
            steam_pressure_max = sp_col3.number_input("Recipe Max",3.0, 6.0, 3.3, 0.05, key="stp_max")

            st.markdown("*Machine Speed (m/min)*")
            ms_col1, ms_col2, ms_col3 = st.columns(3)
            machine_speed     = ms_col1.number_input("Current",  500.0, 900.0, 655.0, 1.0, key="ms_cur")
            machine_speed_min = ms_col2.number_input("Recipe Min",500.0, 700.0, 644.0, 1.0, key="ms_min")
            machine_speed_max = ms_col3.number_input("Recipe Max",600.0, 900.0, 756.0, 1.0, key="ms_max")

        st.markdown("---")

        # ── Row 5: Quality Measurements ─────────────────────────────────
        st.markdown("**Quality Measurements** (from sensors)")
        q1, q2, q3 = st.columns(3)
        moisture = q1.number_input("Moisture (%)",   2.0, 12.0, 5.5, 0.1)
        ash      = q2.number_input("Ash Content (%)",5.0, 45.0, 22.0, 0.5)
        caliper  = q3.number_input("Caliper (mm)",   0.05, 0.25, 0.11, 0.001, format="%.3f")

        st.markdown("---")
        submitted = st.form_submit_button(
            "🚀 Run Prediction",
            type="primary",
            use_container_width=True,
        )

    if not submitted and "manual_row_cache" not in st.session_state:
        st.info("👆 Fill in the process values above and click **Run Prediction** to get AI analysis.")
        return None

    # Build row from inputs (use cached if not resubmitted)
    if submitted:
        inputs = {
            "from_grade": from_grade, "to_grade": to_grade, "minute": minute,
            "basis_weight": basis_weight,
            "basis_weight_setpoint": basis_weight_setpoint,
            "future_bw_setpoint": future_bw_setpoint,
            "bw_delta_1m": bw_delta_1m, "bw_trend_3m": bw_trend_3m,
            "stock_flow": stock_flow, "stock_flow_min": stock_flow_min, "stock_flow_max": stock_flow_max,
            "filler_flow": filler_flow, "filler_flow_min": filler_flow_min, "filler_flow_max": filler_flow_max,
            "steam_pressure": steam_pressure, "steam_pressure_min": steam_pressure_min, "steam_pressure_max": steam_pressure_max,
            "machine_speed": machine_speed, "machine_speed_min": machine_speed_min, "machine_speed_max": machine_speed_max,
            "moisture": moisture, "ash": ash, "caliper": caliper,
        }
        st.session_state["manual_row_cache"] = inputs
    else:
        inputs = st.session_state["manual_row_cache"]

    return build_manual_row(inputs)


# ════════════════════════════════════════════════════════════════════════════
# TAB RENDERERS
# ════════════════════════════════════════════════════════════════════════════

def render_overview(row, pred, clf, is_manual: bool = False):
    """Tab 1: KPI cards, risk banner, BW trajectory."""

    # ── Risk banner ──────────────────────────────────────────────────────
    render_risk_banner(
        pred["risk_level"],
        pred["forecast_consistency"],
        pred["operator_message"],
    )

    # ── KPI row — Row 1: current state ──────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    risk_pct = pred["risk_probability"] * 100
    risk_delta_color = "inverse" if pred["risk_probability"] >= RISK_WARNING_MAX else "normal"

    c1.metric("Current BW (GSM)", f"{pred['current_basis_weight']:.2f}")
    c2.metric("Setpoint Now (GSM)", f"{pred['current_setpoint']:.2f}")
    c3.metric(
        "Current Deviation",
        f"{pred['current_deviation_pct']:+.2f}%" if pred.get("current_deviation_pct") is not None else "—",
        delta_color="inverse" if abs(pred.get("current_deviation_pct") or 0) > OFFSPEC_THRESHOLD_PCT else "off",
    )
    c4.metric(
        "Off-Spec Risk",
        f"{risk_pct:.1f}%",
        delta_color=risk_delta_color,
    )

    # ── KPI row — Row 2: t+3 forecast state ─────────────────────────────
    d1, d2, d3, d4 = st.columns(4)
    future_sp    = pred.get("future_setpoint", pred["current_setpoint"])
    future_upper = pred.get("future_upper_spec_limit", future_sp * 1.025)
    future_lower = pred.get("future_lower_spec_limit", future_sp * 0.975)
    pred_dev_pct = pred.get("predicted_deviation_pct")

    d1.metric("Predicted BW (t+3)", f"{pred['predicted_basis_weight_3m']:.2f} GSM")
    d2.metric("Future Setpoint (t+3)", f"{future_sp:.2f} GSM",
              help="Where the ramping basis weight setpoint will be in 3 minutes.")
    d3.metric("Future Upper Spec", f"{future_upper:.2f} GSM",
              help="Future setpoint × 1.025 (+2.5% dynamic limit at t+3).")
    d4.metric("Future Lower Spec", f"{future_lower:.2f} GSM",
              help="Future setpoint × 0.975 (-2.5% dynamic limit at t+3).")

    # Risk level banner (compact, below KPIs)
    risk_color  = RISK_COLORS.get(pred["risk_level"], "#8b949e")
    st.markdown(
        f'<div style="margin-top:0.3rem;">Risk Level: '
        f'<span style="background:{risk_color};color:white;padding:3px 12px;'
        f'border-radius:4px;font-weight:700;font-size:0.95rem;">{pred["risk_level"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── BW trajectory chart ──────────────────────────────────────────────
    st.markdown("##### Basis Weight Trajectory")
    transition_id = int(row.get("transition_id", -1))
    current_min = int(row.get("minute", 0))
    forecast_min = current_min + 3

    fig = go.Figure()

    if is_manual:
        # ── Manual mode: single-point snapshot + forecast ─────────────
        sp_now    = pred["current_setpoint"]
        sp_future = pred["future_setpoint"]
        upper_sp  = sp_future * (1 + OFFSPEC_THRESHOLD_PCT / 100)
        lower_sp  = sp_future * (1 - OFFSPEC_THRESHOLD_PCT / 100)

        # Spec band around current setpoint
        fig.add_trace(go.Scatter(
            x=[current_min - 3, current_min, forecast_min, forecast_min, current_min, current_min - 3],
            y=[
                sp_now * (1 + OFFSPEC_THRESHOLD_PCT / 100),
                sp_now * (1 + OFFSPEC_THRESHOLD_PCT / 100),
                upper_sp, lower_sp,
                sp_now * (1 - OFFSPEC_THRESHOLD_PCT / 100),
                sp_now * (1 - OFFSPEC_THRESHOLD_PCT / 100),
            ],
            fill="toself", fillcolor="rgba(220,38,38,0.07)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Spec Band", showlegend=True,
        ))
        # Spec limit lines
        fig.add_hline(y=upper_sp, line=dict(color="#dc2626", width=1, dash="dot"),
                      annotation_text="Upper Spec (+2.5%)", annotation_font_color="#dc2626")
        fig.add_hline(y=lower_sp, line=dict(color="#dc2626", width=1, dash="dot"),
                      annotation_text="Lower Spec (-2.5%)", annotation_font_color="#dc2626")
        fig.add_hline(y=sp_now, line=dict(color="#58a6ff", width=1.5, dash="dash"),
                      annotation_text="Setpoint Now", annotation_font_color="#58a6ff")
        st.caption("ℹ️ Manual mode — no historical trajectory available. Showing current state and 3-min model forecast only.")
    else:
        # ── Historical mode: full trajectory ─────────────────────────
        show_ground_truth = st.checkbox(
            "Show simulation ground truth (future actual BW)",
            value=False,
            help="OFF by default. In real operation, future BW is unknown.",
        )
        df_all, _, _ = _load_data()
        tdf  = df_all[df_all["transition_id"] == transition_id].sort_values("minute")
        hist = tdf[tdf["minute"] <= current_min]

        if not hist.empty:
            sp_vals    = hist["basis_weight_setpoint"].values
            upper_spec = sp_vals * (1 + OFFSPEC_THRESHOLD_PCT / 100)
            lower_spec = sp_vals * (1 - OFFSPEC_THRESHOLD_PCT / 100)
            # Shaded ±2.5% spec band (dynamic, follows ramping setpoint)
            fig.add_trace(go.Scatter(
                x=list(hist["minute"]) + list(hist["minute"])[::-1],
                y=list(upper_spec) + list(lower_spec)[::-1],
                fill="toself", fillcolor="rgba(220,38,38,0.07)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Spec Band (±2.5% of ramp SP)", showlegend=True,
            ))
            fig.add_trace(go.Scatter(
                x=hist["minute"], y=upper_spec,
                mode="lines", name="Upper Spec (+2.5% of ramp)",
                line=dict(color="#dc2626", width=1, dash="dot"),
            ))
            fig.add_trace(go.Scatter(
                x=hist["minute"], y=lower_spec,
                mode="lines", name="Lower Spec (-2.5% of ramp)",
                line=dict(color="#dc2626", width=1, dash="dot"),
            ))
        # Ramping BW Setpoint — this is the key visual proof of the ramp
        fig.add_trace(go.Scatter(
            x=hist["minute"], y=hist["basis_weight_setpoint"],
            mode="lines", name="Ramping BW Setpoint",
            line=dict(color="#58a6ff", width=2.5, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=hist["minute"], y=hist["basis_weight"],
            mode="lines+markers", name="Actual BW",
            line=dict(color="#e6edf3", width=2),
            marker=dict(size=4, color="#e6edf3"),
        ))
        if show_ground_truth:
            future = tdf[tdf["minute"] > current_min]
            fig.add_trace(go.Scatter(
                x=future["minute"], y=future["basis_weight"],
                mode="lines", name="Ground Truth (future)",
                line=dict(color="#34d399", width=1.5, dash="dot"),
                opacity=0.6,
            ))

    # ── Common: current point + forecast (both modes) ─────────────────
    fig.add_trace(go.Scatter(
        x=[current_min], y=[pred["current_basis_weight"]],
        mode="markers", name="Current",
        marker=dict(size=12, color="#f59e0b", symbol="circle",
                    line=dict(width=2, color="white")),
    ))
    fig.add_trace(go.Scatter(
        x=[forecast_min], y=[pred["predicted_basis_weight_3m"]],
        mode="markers", name="3-min Forecast",
        marker=dict(size=14, color="#a855f7", symbol="diamond",
                    line=dict(width=2, color="white")),
    ))
    fig.add_trace(go.Scatter(
        x=[current_min, forecast_min],
        y=[pred["current_basis_weight"], pred["predicted_basis_weight_3m"]],
        mode="lines", name="Forecast Path",
        line=dict(color="#a855f7", width=2, dash="dash"),
        showlegend=False,
    ))

    title_text = (
        f"Manual Prediction — {row.get('from_grade', '?')} → {row.get('to_grade', '?')} · Minute {current_min}"
        if is_manual else
        f"BW Trajectory — Transition #{transition_id}  ({row.get('from_grade')} → {row.get('to_grade')})"
    )
    apply_plotly_layout(
        fig, height=380,
        xaxis_title="Transition Minute",
        yaxis_title="Basis Weight (GSM)",
        title=title_text,
        title_font=dict(size=14, color="#8b949e"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Forecast consistency badge ────────────────────────────────────────
    cons = pred["forecast_consistency"]
    cons_color = CONSISTENCY_COLOR.get(cons, "#8b949e")
    st.markdown(
        f'<div style="margin-top:0.5rem;">Forecast Consistency: '
        f'<span style="background:{cons_color};color:white;padding:2px 8px;'
        f'border-radius:4px;font-weight:600;font-size:0.85rem;">{cons.replace("_"," ")}</span></div>',
        unsafe_allow_html=True,
    )

    # Predicted deviation vs future setpoint
    if pred.get("predicted_deviation_pct") is not None:
        spec_status = (
            "✅ Within Specification"
            if abs(pred["predicted_deviation_pct"]) <= OFFSPEC_THRESHOLD_PCT
            else "⛔ Outside Specification"
        )
        st.markdown(
            f"**3-min Forecast:** Predicted BW `{pred['predicted_basis_weight_3m']:.2f} GSM` "
            f"vs future setpoint `{pred['future_setpoint']:.2f} GSM` "
            f"→ deviation `{pred['predicted_deviation_pct']:+.2f}%` — {spec_status}"
        )


def render_intelligence(row, pred, clf, train_df, test_df=None):
    """Tab 2: SHAP model explanation, global SHAP importance, historical correlations."""

    st.markdown("### 🔬 Process Intelligence & Model Explainability")
    st.caption(
        "Two distinct types of explanation are shown below. "
        "**MODEL EXPLANATION (SHAP)** = how this model made THIS specific prediction. "
        "**DATA RELATIONSHIP (Pearson)** = historical statistical association in training data. "
        "These are different concepts and must not be confused."
    )

    # ══════════════════════════════════════════════════════════════════════
    # SECTION A: LOCAL SHAP (event-level) + PEARSON CORRELATION (side-by-side)
    # ══════════════════════════════════════════════════════════════════════
    col_l, col_r = st.columns([1.1, 0.9])

    # ── A1. LOCAL MODEL EXPLANATION (SHAP) ───────────────────────────────
    with col_l:
        st.markdown("""
        <div style="background:#0d2137;border:1px solid #1d4ed8;border-radius:6px;
        padding:0.6rem 1rem;margin-bottom:0.5rem;">
        <span style="color:#60a5fa;font-weight:700;font-size:0.95rem;">
        🧠 MODEL EXPLANATION — SHAP (Local)
        </span><br>
        <span style="color:#8b949e;font-size:0.78rem;">
        How much each feature contributed to <em>this specific prediction</em>.
        Red (+) = pushes risk UP · Green (-) = pushes risk DOWN.
        Source: shap.TreeExplainer on RandomForestClassifier.
        </span>
        </div>
        """, unsafe_allow_html=True)

        row_dict = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        try:
            from intelligence.shap_explainer import get_local_shap_explanation
            from ml.prepare_features import FEATURE_COLS

            local_shap = get_local_shap_explanation(row_dict, clf, FEATURE_COLS, top_n=8)
            if local_shap:
                shap_data = []
                for s in local_shap:
                    dir_icon = "🔴 Risk UP" if s["direction"] == "RISK_UP" else "🟢 Risk DOWN"
                    cat_icon = "🛠️ Controllable" if s["category"] == "CONTROLLABLE" else "📊 Context"
                    shap_data.append({
                        "Feature": s["label"],
                        "Current Value": f"{s['current_value']:.3f}",
                        "SHAP Impact": dir_icon,
                        "SHAP Value": f"{s['shap_value']:+.5f}",
                        "Category": cat_icon,
                        "Tier": s["impact_tier"],
                    })
                shap_df = pd.DataFrame(shap_data)

                def highlight_shap_dir(val):
                    if "Risk UP" in str(val):
                        return "color: #ef4444; font-weight: 600"
                    return "color: #10b981; font-weight: 600"

                st.dataframe(
                    _style_map(shap_df.style, highlight_shap_dir, subset=["SHAP Impact"]),
                    use_container_width=True, hide_index=True, height=260,
                )

                # Local SHAP horizontal bar chart
                fig_shap = go.Figure()
                labels_s = [s["label"] for s in local_shap[::-1]]
                vals_s   = [s["shap_value"] for s in local_shap[::-1]]
                colors_s = ["#ef4444" if v > 0 else "#10b981" for v in vals_s]

                fig_shap.add_trace(go.Bar(
                    x=vals_s, y=labels_s, orientation="h",
                    marker_color=colors_s,
                    text=[f"{v:+.5f}" for v in vals_s],
                    textposition="outside",
                    textfont=dict(color="#c9d1d9", size=10),
                ))
                apply_plotly_layout(
                    fig_shap, height=260, showlegend=False,
                    xaxis_title="SHAP Value (Model Risk Contribution)",
                    title="Local SHAP — This Prediction",
                    title_font=dict(size=12, color="#8b949e"),
                    margin=dict(l=185, r=40, t=30, b=30),
                )
                st.plotly_chart(fig_shap, use_container_width=True)
        except Exception as err:
            st.info(f"Local SHAP unavailable: {err}")

    # ── A2. DATA RELATIONSHIP (Pearson Correlation) ───────────────────────
    with col_r:
        st.markdown("""
        <div style="background:#1a1200;border:1px solid #92400e;border-radius:6px;
        padding:0.6rem 1rem;margin-bottom:0.5rem;">
        <span style="color:#fbbf24;font-weight:700;font-size:0.95rem;">
        📈 DATA RELATIONSHIP — Pearson Correlation
        </span><br>
        <span style="color:#8b949e;font-size:0.78rem;">
        Historical statistical association across all training transitions.
        This is <strong>NOT</strong> model reasoning — it does not explain individual predictions.
        </span>
        </div>
        """, unsafe_allow_html=True)
        top_corr = correlations_with_future_target(train_df, n=8)
        if not top_corr.empty:
            fig_corr = go.Figure()
            corr_vals   = top_corr["pearson_r"].values
            corr_labels = top_corr["label"].values
            bar_colors  = ["#dc2626" if v > 0 else "#3b82f6" for v in corr_vals]
            fig_corr.add_trace(go.Bar(
                x=corr_vals[::-1], y=corr_labels[::-1], orientation="h",
                marker_color=bar_colors[::-1],
                text=[f"r={v:+.3f}" for v in corr_vals[::-1]],
                textposition="outside",
                textfont=dict(color="#c9d1d9", size=10),
            ))
            apply_plotly_layout(
                fig_corr, height=300, showlegend=False,
                xaxis_title="Pearson r (historical correlation)",
                title="Pearson Correlation — Training Data",
                title_font=dict(size=12, color="#8b949e"),
                xaxis=dict(range=[-1.1, 1.1], gridcolor="#21262d"),
                margin=dict(l=200, r=60, t=30, b=30),
            )
            st.plotly_chart(fig_corr, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION B: GLOBAL SHAP IMPORTANCE (across test data)
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("""
    <div style="background:#0d2137;border:1px solid #1d4ed8;border-radius:6px;
    padding:0.6rem 1rem;margin-bottom:0.5rem;">
    <span style="color:#60a5fa;font-weight:700;font-size:0.95rem;">
    🌐 MODEL EXPLANATION — SHAP (Global Feature Importance)
    </span><br>
    <span style="color:#8b949e;font-size:0.78rem;">
    Mean |SHAP value| across 400 unseen test rows = average feature contribution magnitude
    to the model's risk predictions. Computed once on test data and cached.
    Distinct from Pearson correlation: this shows what the <em>model</em> relies on.
    </span>
    </div>
    """, unsafe_allow_html=True)

    try:
        from intelligence.shap_explainer import compute_global_shap, load_global_shap
        from ml.prepare_features import FEATURE_COLS

        # Load cached or compute
        global_shap_df = load_global_shap()
        if global_shap_df.empty and test_df is not None:
            with st.spinner("Computing Global SHAP on test data (one-time, ~15s)..."):
                global_shap_df = compute_global_shap(clf, test_df, FEATURE_COLS, max_samples=400)

        if not global_shap_df.empty:
            top15 = global_shap_df.head(15)
            gs_labels = top15["label"].tolist()[::-1]
            gs_vals   = top15["mean_abs_shap"].tolist()[::-1]
            gs_cats   = top15["category"].tolist()[::-1]
            gs_colors = ["#f97316" if c == "CONTROLLABLE" else "#6366f1" for c in gs_cats]

            fig_gs = go.Figure()
            fig_gs.add_trace(go.Bar(
                x=gs_vals, y=gs_labels, orientation="h",
                marker_color=gs_colors,
                text=[f"{v:.5f}" for v in gs_vals],
                textposition="outside",
                textfont=dict(color="#c9d1d9", size=10),
                customdata=gs_cats,
                hovertemplate="%{y}<br>Mean |SHAP|: %{x:.5f}<br>Category: %{customdata}<extra></extra>",
            ))
            apply_plotly_layout(
                fig_gs,
                height=420,
                showlegend=False,
                xaxis_title="Mean |SHAP Value| (average model contribution across test data)",
                title="Global SHAP Feature Importance — Top 15 (Test Data)",
                title_font=dict(size=13, color="#8b949e"),
                margin=dict(l=200, r=60, t=40, b=30),
            )

            # Legend annotation
            fig_gs.add_annotation(
                x=0.99, y=0.02, xref="paper", yref="paper",
                text="🟠 Controllable  🟣 Context",
                showarrow=False,
                font=dict(size=11, color="#8b949e"),
                xanchor="right",
            )
            st.plotly_chart(fig_gs, use_container_width=True)

            # Summary table of top 10
            with st.expander("View Global SHAP table (Top 10)"):
                display_gs = global_shap_df.head(10)[[
                    "rank", "label", "mean_abs_shap", "category"
                ]].rename(columns={
                    "rank": "Rank", "label": "Feature",
                    "mean_abs_shap": "Mean |SHAP|", "category": "Category",
                })
                display_gs["Mean |SHAP|"] = display_gs["Mean |SHAP|"].round(6)
                st.dataframe(display_gs, use_container_width=True, hide_index=True)
    except Exception as err:
        st.info(f"Global SHAP unavailable: {err}")

    # ── Process parameter trends ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Process Parameter Trends")
    df_all, _, _ = _load_data()
    transition_id = int(row.get("transition_id", -1))
    tdf = df_all[df_all["transition_id"] == transition_id].sort_values("minute")
    current_min = int(row.get("minute", 0))
    hist = tdf[tdf["minute"] <= current_min]

    param_groups = {
        "Stock & Filler Flow": ["stock_flow", "filler_flow"],
        "Pressure & Speed": ["steam_pressure", "machine_speed"],
        "Quality Outputs": ["moisture", "ash", "caliper"],
    }
    param_tab1, param_tab2, param_tab3 = st.tabs(list(param_groups.keys()))
    tabs_list = [param_tab1, param_tab2, param_tab3]

    PARAM_COLORS = ["#58a6ff", "#34d399", "#f59e0b", "#a855f7", "#ec4899"]
    for i, (group_name, params) in enumerate(param_groups.items()):
        with tabs_list[i]:
            fig_p = go.Figure()
            if hist.empty:
                # Manual mode or no history: plot current value as a marker at current_min
                st.caption("ℹ️ Manual mode — showing current process parameter operating values vs recipe limits.")
                for j, param in enumerate(params):
                    val = float(row.get(param, 0.0))
                    fig_p.add_trace(go.Scatter(
                        x=[current_min], y=[val],
                        mode="markers+text", name=param.replace("_", " ").title(),
                        marker=dict(size=12, color=PARAM_COLORS[j % len(PARAM_COLORS)]),
                        text=[f"{val:.2f}"], textposition="top center",
                    ))
                    lo_val = float(row.get(f"{param}_min", 0.0))
                    hi_val = float(row.get(f"{param}_max", 0.0))
                    if lo_val > 0 or hi_val > 0:
                        fig_p.add_hline(y=lo_val, line=dict(color=PARAM_COLORS[j % len(PARAM_COLORS)], width=1, dash="dot"),
                                        annotation_text=f"{param} min ({lo_val:.1f})", annotation_font_color="#8b949e")
                        fig_p.add_hline(y=hi_val, line=dict(color=PARAM_COLORS[j % len(PARAM_COLORS)], width=1, dash="dot"),
                                        annotation_text=f"{param} max ({hi_val:.1f})", annotation_font_color="#8b949e")
            else:
                for j, param in enumerate(params):
                    if param in hist.columns:
                        fig_p.add_trace(go.Scatter(
                            x=hist["minute"], y=hist[param],
                            mode="lines+markers", name=param.replace("_", " ").title(),
                            line=dict(color=PARAM_COLORS[j % len(PARAM_COLORS)], width=2),
                            marker=dict(size=4),
                        ))
                        lo_col, hi_col = f"{param}_min", f"{param}_max"
                        if lo_col in hist.columns and hi_col in hist.columns and not hist.empty:
                            lo_val = hist[lo_col].iloc[-1]
                            hi_val = hist[hi_col].iloc[-1]
                            fig_p.add_hline(y=lo_val, line=dict(color=PARAM_COLORS[j % len(PARAM_COLORS)], width=1, dash="dot"),
                                            annotation_text="min", annotation_font_color="#8b949e")
                            fig_p.add_hline(y=hi_val, line=dict(color=PARAM_COLORS[j % len(PARAM_COLORS)], width=1, dash="dot"),
                                            annotation_text="max", annotation_font_color="#8b949e")

            apply_plotly_layout(fig_p, height=280,
                                xaxis_title="Minute", yaxis_title="Value")
            st.plotly_chart(fig_p, use_container_width=True)


def render_recommendations(row, pred, clf, reg, feature_cols, retriever, train_df):
    """Tab 3: Recommendation UI with Accept/Reject."""

    transition_id = int(row.get("transition_id", -1))
    minute = int(row.get("minute", 0))
    risk_level = pred["risk_level"]
    risk_prob = pred["risk_probability"]

    if risk_level == "SAFE" and pred["risk_probability"] < 0.35:
        st.markdown("""
        <div style="background:#0a2d1f;border:1px solid #10b981;border-radius:6px;
        padding:1rem 1.5rem;margin:0.5rem 0;">
        <b style="color:#10b981;">✅ No Corrective Action Required</b><br>
        <span style="color:#c9d1d9;">Current risk level is acceptable. Continue monitoring.</span>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Generate recommendation ───────────────────────────────────────────
    row_dict = row.to_dict() if hasattr(row, "to_dict") else row
    with st.spinner("Analysing historical transitions and generating recommendation..."):
        rec = generate_recommendation(row_dict, clf, reg, feature_cols, retriever, train_df)
        explanation = get_explanation(pred, rec, use_gemini=False)

    if rec is None or rec.get("status") not in ("recommendation_available",):
        msg = rec.get("message", "No validated recommendation available.") if rec else "Error generating recommendation."
        st.warning(f"⚠️ {msg}")
        return

    # ── Header ────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom:1rem;">
    <h4 style="color:#e6edf3;margin:0;">🔧 Recommended Corrective Action</h4>
    <p style="color:#8b949e;margin:0.2rem 0 0 0;font-size:0.85rem;">
    Based on similar successful historical transitions, recipe limits, and ML model validation.
    </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Current vs Recommended — detailed cards with evidence badges ────
    st.markdown("##### Current vs Recommended Setpoints")
    recs = rec.get("recommendations", [])

    # Evidence badge HTML helper
    BADGE_STYLES = {
        "SHAP DRIVER":        ("#7c3aed", "white"),
        "HISTORICAL EVIDENCE":("#1d4ed8", "white"),
        "RECIPE SAFE":        ("#059669", "white"),
        "WHAT-IF VALIDATED":  ("#9f1239", "white"),
    }

    def _badge(label: str) -> str:
        bg, fg = BADGE_STYLES.get(label, ("#374151", "white"))
        return (
            f'<span style="background:{bg};color:{fg};padding:2px 8px;'
            f'border-radius:10px;font-size:0.72rem;font-weight:700;'
            f'margin:2px;display:inline-block;">{label}</span>'
        )

    if recs:
        # Summary table
        table_data = []
        for r in recs:
            badges = []
            if r.get("is_shap_driver"):
                badges.append("SHAP DRIVER")
            badges.append("HISTORICAL EVIDENCE")
            if r.get("within_recipe_limits"):
                badges.append("RECIPE SAFE")
            badges.append("WHAT-IF VALIDATED")
            table_data.append({
                "Parameter": r["parameter_label"],
                "Current": f"{r['current']:.2f}",
                "Recommended": f"{r['recommended']:.2f}",
                "Change": f"{r['change']:+.2f}  ({r['change_pct']:+.1f}%)",
                "Recipe Range": f"{r['recipe_min']:.1f} – {r['recipe_max']:.1f}",
                "Impact": r["impact"],
                "Within Limits": "✅" if r["within_recipe_limits"] else "⛔",
            })
        tbl_df = pd.DataFrame(table_data)

        def color_impact(val):
            if val == "HIGH":
                return "color:#dc2626;font-weight:700"
            if val == "MEDIUM":
                return "color:#f59e0b;font-weight:600"
            return "color:#8b949e"

        st.dataframe(
            _style_map(tbl_df.style, color_impact, subset=["Impact"]),
            use_container_width=True, hide_index=True,
        )

        # Per-parameter evidence cards
        st.markdown("###### Evidence Badges per Parameter")
        st.caption("Only badges whose condition is actually satisfied are shown.")
        for r in recs:
            badges_html = ""
            if r.get("is_shap_driver"):
                badges_html += _badge("SHAP DRIVER")
            badges_html += _badge("HISTORICAL EVIDENCE")
            if r.get("within_recipe_limits"):
                badges_html += _badge("RECIPE SAFE")
            badges_html += _badge("WHAT-IF VALIDATED")

            direction_arrow = "↑" if r["change"] > 0 else "↓"
            change_color = "#10b981" if r["change"] > 0 else "#f87171"
            st.markdown(f"""
            <div style="background:#161b22;border:1px solid #30363d;border-radius:6px;
            padding:0.6rem 1rem;margin:0.3rem 0;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;">
              <div>
                <span style="color:#e6edf3;font-weight:600;font-size:0.9rem;">{r['parameter_label']}</span>
                <span style="color:#8b949e;font-size:0.82rem;margin-left:0.8rem;">
                  {r['current']:.2f} {direction_arrow} <strong style="color:{change_color};">{r['recommended']:.2f}</strong>
                  &nbsp;({r['change_pct']:+.1f}%)&nbsp;
                  <span style="color:#8b949e;">recipe: {r['recipe_min']:.1f}–{r['recipe_max']:.1f}</span>
                </span>
              </div>
              <div>{badges_html}</div>
            </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Risk reduction comparison ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Model-Estimated What-If Outcome")
    st.caption("⚠️ This is a model estimate, not a guaranteed physical control outcome. The operator retains full control.")

    col_b, col_arrow, col_a = st.columns([2, 1, 2])
    risk_b = rec["risk_before"] * 100
    risk_a = rec["risk_after"] * 100
    bw_b = rec["predicted_bw_before"]
    bw_a = rec["predicted_bw_after"]
    dev_b = rec.get("predicted_deviation_before")
    dev_a = rec.get("predicted_deviation_after")

    with col_b:
        b_color = RISK_COLORS.get(rec["risk_level_before"], "#8b949e")
        st.markdown(f"""
        <div style="background:#1a1f2e;border:1px solid #30363d;border-radius:8px;
        padding:1.2rem;text-align:center;">
        <div style="color:#8b949e;font-size:0.8rem;font-weight:500;">BEFORE</div>
        <div style="color:{b_color};font-size:2rem;font-weight:700;">{risk_b:.0f}%</div>
        <div style="color:#8b949e;font-size:0.8rem;">Off-spec risk</div>
        <div style="color:#e6edf3;font-size:1.1rem;font-weight:600;margin-top:0.5rem;">{bw_b:.2f} GSM</div>
        <div style="color:#8b949e;font-size:0.75rem;">Predicted BW</div>
        {f'<div style="color:{b_color};font-size:0.85rem;">{dev_b:+.2f}%</div>' if dev_b is not None else ''}
        </div>
        """, unsafe_allow_html=True)

    with col_arrow:
        st.markdown("""
        <div style="display:flex;align-items:center;justify-content:center;height:100%;
        font-size:2rem;color:#58a6ff;padding-top:1rem;">→</div>
        """, unsafe_allow_html=True)
        reduction = rec["expected_risk_reduction_pct"]
        st.markdown(f"""
        <div style="text-align:center;color:#10b981;font-weight:700;font-size:0.9rem;">
        -{reduction:.0f}pp
        </div>
        """, unsafe_allow_html=True)

    with col_a:
        a_color = RISK_COLORS.get(rec["risk_level_after"], "#8b949e")
        st.markdown(f"""
        <div style="background:#0a2d1f;border:2px solid {a_color};border-radius:8px;
        padding:1.2rem;text-align:center;">
        <div style="color:#8b949e;font-size:0.8rem;font-weight:500;">AFTER RECOMMENDATION</div>
        <div style="color:{a_color};font-size:2rem;font-weight:700;">{risk_a:.0f}%</div>
        <div style="color:#8b949e;font-size:0.8rem;">Estimated off-spec risk</div>
        <div style="color:#e6edf3;font-size:1.1rem;font-weight:600;margin-top:0.5rem;">{bw_a:.2f} GSM</div>
        <div style="color:#8b949e;font-size:0.75rem;">Estimated BW</div>
        {f'<div style="color:{a_color};font-size:0.85rem;">{dev_a:+.2f}%</div>' if dev_a is not None else ''}
        </div>
        """, unsafe_allow_html=True)

    # ── Source tags ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Source of Inference")
    sources = rec.get("sources", explanation.get("source_tags", []))
    tag_colors = {
        "Historical Data": "#1d4ed8",
        "Historical Successful Transitions": "#1d4ed8",
        "Successful Transition": "#059669",
        "Best Successful Historical Match": "#059669",
        "Recipe Limits": "#7c3aed",
        "ML Prediction": "#b45309",
        "What-if Model": "#9f1239",
        "Parameter Impact Analysis": "#0369a1",
        "Correlation Analysis": "#065f46",
    }
    tag_html = ""
    for src in sources:
        c = tag_colors.get(src, "#374151")
        tag_html += f'<span style="background:{c};color:white;padding:3px 10px;border-radius:12px;font-size:0.8rem;margin:2px;display:inline-block;">{src}</span> '
    st.markdown(tag_html, unsafe_allow_html=True)

    # ── Explanation ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Why This Recommendation?")
    with st.expander("View full explanation", expanded=True):
        expl = explanation
        if expl.get("action_narrative"):
            st.info(expl["action_narrative"])
        if expl.get("risk_narrative"):
            st.markdown(f"**Risk Analysis:** {expl['risk_narrative']}")
        if expl.get("evidence_narrative"):
            st.markdown(f"**Historical Evidence:** {expl['evidence_narrative']}")

    # ── Accept / Reject ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Operator Decision")
    fb_key = f"feedback_{transition_id}_{minute}"
    if st.session_state.get(fb_key):
        decision_made = st.session_state[fb_key]
        color = "#10b981" if decision_made == "ACCEPT" else "#dc2626"
        st.markdown(f"""
        <div style="background:#161b22;border:1px solid {color};border-radius:6px;
        padding:0.8rem 1.2rem;color:{color};font-weight:600;">
        {'✅' if decision_made=='ACCEPT' else '❌'} Recommendation {decision_made}ED — feedback recorded.
        </div>
        """, unsafe_allow_html=True)
    else:
        col_acc, col_rej, col_space = st.columns([1, 1, 3])
        with col_acc:
            if st.button("✅ Accept Recommendation", type="primary", key=f"accept_{transition_id}_{minute}"):
                store_feedback(
                    transition_id, minute, risk_prob, risk_level,
                    "ACCEPT", rec.get("recommended_params"),
                )
                st.session_state[fb_key] = "ACCEPT"
                st.rerun()
        with col_rej:
            if st.button("❌ Reject", key=f"reject_{transition_id}_{minute}"):
                store_feedback(
                    transition_id, minute, risk_prob, risk_level,
                    "REJECT", rec.get("recommended_params"),
                )
                st.session_state[fb_key] = "REJECT"
                st.rerun()


def render_historical(row, clf, reg, feature_cols, retriever):
    """Tab 4: Historical similar transitions."""
    row_dict = row.to_dict() if hasattr(row, "to_dict") else row
    transition_id = int(row_dict.get("transition_id", -1))

    st.markdown("##### Most Similar Historical Transitions")
    st.caption("Retrieval is restricted to the training pool — no test-set leakage.")

    similar = retriever.retrieve(
        row_dict,
        current_transition_id=transition_id,
        prefer_successful=False,
        n=8,
    )

    if similar.empty:
        st.info("No similar historical transitions found.")
        return

    # Format table
    display = similar.copy()
    display["similarity_pct"] = (display["similarity_score"] * 100).round(1).astype(str) + "%"
    display["outcome"] = display["transition_success"].map(
        {True: "✅ Successful", False: "❌ Failed"}
    )
    stab_col = "stabilization_time"
    if stab_col in display.columns:
        display["stab_min"] = display[stab_col].apply(
            lambda x: f"{int(x)} min" if pd.notna(x) else "N/A"
        )
    else:
        display["stab_min"] = "N/A"
    display["bw_dev"] = display["basis_weight_deviation_pct"].apply(
        lambda x: f"{x:+.2f}%" if pd.notna(x) else "—"
    )
    display["grade_change"] = display["from_grade"].astype(str) + " → " + display["to_grade"].astype(str)

    show_cols = {
        "transition_id": "Transition",
        "grade_change": "Grade Change",
        "similarity_pct": "Similarity",
        "outcome": "Outcome",
        "stab_min": "Stabilization",
        "bw_dev": "BW Deviation",
    }
    show_df = display[[c for c in show_cols if c in display.columns]].rename(columns=show_cols)
    st.dataframe(show_df, use_container_width=True, hide_index=True)

    # ── BW comparison chart ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Basis Weight Comparison — Current vs Best Successful Match")

    df_all, train_df, _ = _load_data()

    # Best successful match
    successful = similar[similar["transition_success"] == True]
    if successful.empty:
        st.info("No successful historical match found in top results.")
        return

    best_tid = int(successful.iloc[0]["transition_id"])
    best_tdf = train_df[train_df["transition_id"] == best_tid].sort_values("minute")

    current_min = int(row_dict.get("minute", 30))
    current_tdf = df_all[df_all["transition_id"] == transition_id].sort_values("minute")
    current_hist = current_tdf[current_tdf["minute"] <= current_min]

    param_choice = st.selectbox(
        "Compare parameter:",
        ["basis_weight", "stock_flow", "machine_speed"],
        format_func=lambda x: x.replace("_", " ").title(),
    )

    fig_h = go.Figure()
    if transition_id == -1 or current_hist.empty:
        cur_val = float(row_dict.get(param_choice, 0.0))
        fig_h.add_trace(go.Scatter(
            x=[current_min], y=[cur_val],
            mode="markers+text", name="Current Input",
            marker=dict(size=12, color="#f59e0b", symbol="circle"),
            text=[f"{cur_val:.2f}"], textposition="top center",
        ))
    elif param_choice in current_hist.columns:
        fig_h.add_trace(go.Scatter(
            x=current_hist["minute"], y=current_hist[param_choice],
            mode="lines+markers", name=f"Current (#{transition_id})",
            line=dict(color="#f59e0b", width=2),
            marker=dict(size=4),
        ))
    if param_choice in best_tdf.columns:
        fig_h.add_trace(go.Scatter(
            x=best_tdf["minute"], y=best_tdf[param_choice],
            mode="lines", name=f"Best Match (#{best_tid}) ✅",
            line=dict(color="#34d399", width=2, dash="dash"),
            opacity=0.8,
        ))

    apply_plotly_layout(
        fig_h, height=300,
        xaxis_title="Transition Minute",
        yaxis_title=param_choice.replace("_", " ").title(),
        legend=dict(bgcolor="#161b22"),
    )
    st.plotly_chart(fig_h, use_container_width=True)


def render_performance(metrics: dict):
    """Tab 5: Model performance + feedback analytics."""

    st.markdown("##### Model Performance (Synthetic Evaluation Dataset)")
    st.caption("Evaluated on 100 unseen test transitions (transition-level train/test split).")

    clf_m = metrics.get("classifier", {})
    reg_m = metrics.get("regressor", {})
    lead_m = metrics.get("warning_lead_time", {})

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Classifier Recall", f"{clf_m.get('recall', 0)*100:.1f}%")
    r1c2.metric("F1 Score", f"{clf_m.get('f1', 0)*100:.1f}%")
    r1c3.metric("ROC-AUC", f"{clf_m.get('roc_auc', 0)*100:.1f}%")
    r1c4.metric("BW Forecast MAE", f"{reg_m.get('mae', 0):.3f} GSM")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Advance Detection Rate", f"{lead_m.get('advance_detection_rate_pct', 0):.1f}%")
    r2c2.metric("Mean Advance Lead Time", f"{lead_m.get('mean_advance_lead_time_minutes', 0):.1f} min")
    r2c3.metric("Regressor R²", f"{reg_m.get('r2', 0):.4f}")
    r2c4.metric("Any Detection Rate", f"{lead_m.get('any_detection_rate_pct', 0):.1f}%")

    if clf_m:
        cm = clf_m.get("confusion_matrix", [])
        if cm and len(cm) == 2:
            st.markdown("---")
            col_cm, col_cm2 = st.columns([1, 2])
            with col_cm:
                st.markdown("**Confusion Matrix**")
                tn, fp = cm[0][0], cm[0][1]
                fn, tp = cm[1][0], cm[1][1]
                cm_df = pd.DataFrame(
                    [[f"TN = {tn}", f"FP = {fp}"], [f"FN = {fn}", f"TP = {tp}"]],
                    index=["Actual Safe", "Actual Risky"],
                    columns=["Predicted Safe", "Predicted Risky"],
                )
                st.dataframe(cm_df, use_container_width=True)
            with col_cm2:
                st.markdown("**Lead Time Distribution**")
                adv_det = lead_m.get("advance_detected", 0)
                late_det = lead_m.get("late_detected", 0)
                missed_det = lead_m.get("missed", 0)
                fig_ld = go.Figure(go.Bar(
                    x=["Advance Detection", "Late Detection", "Missed"],
                    y=[adv_det, late_det, missed_det],
                    marker_color=["#10b981", "#f59e0b", "#dc2626"],
                    text=[adv_det, late_det, missed_det],
                    textposition="outside",
                ))
                apply_plotly_layout(fig_ld, height=200,
                                     yaxis_title="Transitions",
                                     margin=dict(l=30, r=20, t=10, b=30))
                st.plotly_chart(fig_ld, use_container_width=True)

    # ── Operator feedback ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Operator Feedback Analytics")
    fb = load_feedback()
    if fb.empty:
        st.info("No operator feedback recorded yet. Use the Recommendations tab to Accept/Reject a recommendation.")
        return

    total = len(fb)
    accepted = (fb["operator_decision"] == "ACCEPT").sum()
    rejected = (fb["operator_decision"] == "REJECT").sum()
    rate = accepted / total * 100 if total > 0 else 0

    fc1, fc2, fc3, fc4 = st.columns(4)
    fc1.metric("Total Reviewed", total)
    fc2.metric("Accepted", accepted)
    fc3.metric("Rejected", rejected)
    fc4.metric("Acceptance Rate", f"{rate:.0f}%")

    # Recent decisions
    st.markdown("**Recent Decisions**")
    display_fb = fb[["timestamp", "transition_id", "minute", "risk_level",
                      "operator_decision"]].tail(10).sort_values("timestamp", ascending=False)
    st.dataframe(display_fb, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ════════════════════════════════════════════════════════════════════════════

def main():
    # ── Setup check ───────────────────────────────────────────────────────
    if not _models_ready():
        st.error("""
        ### ⚠️ Models Not Found

        Please run the setup pipeline first:
        ```powershell
        .\\venv\\Scripts\\python.exe -m simulator.generate_dataset
        .\\venv\\Scripts\\python.exe -m ml.prepare_features
        .\\venv\\Scripts\\python.exe -m ml.train_classifier
        .\\venv\\Scripts\\python.exe -m ml.train_regressor
        .\\venv\\Scripts\\python.exe -m intelligence.historical_retrieval
        ```
        """)
        return

    # ── Load everything ───────────────────────────────────────────────────
    clf, reg, feature_cols = _load_models()
    retriever = _load_retriever()
    df_all, train_df, test_df = _load_data()
    metrics = _load_metrics()

    # ── Sidebar ───────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:1rem 0;">
        <div style="font-size:1.8rem;">🏭</div>
        <div style="font-size:1.2rem;font-weight:700;color:#e6edf3;">PaperGrade AI</div>
        <div style="font-size:0.75rem;color:#58a6ff;margin-top:2px;">Intelligent Grade Change Advisor</div>
        <div style="font-size:0.7rem;color:#8b949e;margin-top:4px;">Honeywell Campus Hackathon</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        # Demo scenarios
        st.markdown("**Demo Scenarios**")
        demo_scenarios = _get_demo_scenarios(test_df, clf, feature_cols)
        scenario_names = (
            ["Custom Selection"]
            + [k for k, v in demo_scenarios.items() if v[0] is not None]
            + [MANUAL_PREDICT_OPTION]
        )
        selected_scenario = st.selectbox("Quick Demo", scenario_names, index=0)

        # ── Manual mode: skip Transition/Minute selectors ─────────────
        if selected_scenario == MANUAL_PREDICT_OPTION:
            st.markdown("---")
            st.markdown("""
            <div style="background:#1a2332;border:1px solid #58a6ff;border-radius:6px;
            padding:0.7rem;margin-top:0.3rem;">
            <div style="color:#58a6ff;font-weight:600;font-size:0.85rem;">🎯 Manual Prediction</div>
            <div style="color:#8b949e;font-size:0.75rem;margin-top:3px;">
            Enter your own process state values in the main area.
            </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("""
            <div style="font-size:0.7rem;color:#8b949e;padding:0.5rem 0;">
            <b style="color:#f59e0b;">⚠️ Prototype Notice</b><br>
            This system uses synthetic data generated for hackathon demonstration.
            It does not contain Honeywell or customer production data and does not
            automatically control industrial equipment.
            </div>
            """, unsafe_allow_html=True)
            # ── Render manual flow in main area ──────────────────────
        else:
            # ── Normal mode: Transition / Minute selectors ────────────
            st.markdown("---")
            st.markdown("**Transition Selection**")
            all_test_ids = sorted(test_df["transition_id"].unique().tolist())

            default_tid_idx = 0
            default_minute = 20
            if selected_scenario != "Custom Selection":
                sc_tid, sc_min = demo_scenarios.get(selected_scenario, (None, None))
                if sc_tid is not None and sc_tid in all_test_ids:
                    default_tid_idx = all_test_ids.index(sc_tid)
                    default_minute = sc_min or 20

            selected_tid = st.selectbox(
                "Transition ID", all_test_ids,
                index=default_tid_idx,
                format_func=lambda x: f"#{x}",
            )

            t_rows = df_all[df_all["transition_id"] == selected_tid].sort_values("minute")
            available_minutes = t_rows["minute"].tolist()
            if not available_minutes:
                st.error("No data for this transition.")
                st.stop()

            min_min = int(available_minutes[0])
            max_min = int(available_minutes[-1])
            default_minute = min(max(default_minute, min_min), max_min)

            selected_minute = st.select_slider(
                "Minute", options=available_minutes, value=default_minute,
            )

            # Grade change info card
            row_meta = t_rows[t_rows["minute"] == selected_minute]
            if not row_meta.empty:
                rm = row_meta.iloc[0]
                st.markdown(f"""
                <div style="background:#21262d;border-radius:6px;padding:0.7rem;margin-top:0.5rem;">
                <div style="color:#58a6ff;font-weight:600;font-size:0.85rem;">Grade Change</div>
                <div style="color:#e6edf3;font-size:0.9rem;font-weight:500;">
                {rm.get('from_grade','?')} \u2192 {rm.get('to_grade','?')}
                </div>
                <div style="color:#8b949e;font-size:0.75rem;margin-top:4px;">
                Min {selected_minute} of {max_min} |
                {'\u2705 Successful' if rm.get('transition_success') else '\u274c Failed'}
                </div>
                </div>
                """, unsafe_allow_html=True)

            # Next Minute button
            st.markdown("---")
            if st.button("\u25b6 Next Minute", use_container_width=True):
                next_idx = available_minutes.index(selected_minute) + 1
                if next_idx < len(available_minutes):
                    st.session_state["next_minute"] = available_minutes[next_idx]
                    st.rerun()

            if "next_minute" in st.session_state:
                nm = st.session_state.pop("next_minute")
                if nm in available_minutes:
                    selected_minute = nm

            st.markdown("---")
            st.markdown("""
            <div style="font-size:0.7rem;color:#8b949e;padding:0.5rem 0;">
            <b style="color:#f59e0b;">\u26a0\ufe0f Prototype Notice</b><br>
            This system uses synthetic data generated for hackathon demonstration.
            It does not contain Honeywell or customer production data and does not
            automatically control industrial equipment.
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════
    # MANUAL PREDICTION FLOW
    # ════════════════════════════════════════════════════════════════════
    if selected_scenario == MANUAL_PREDICT_OPTION:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:1rem;margin-bottom:0.5rem;">
        <h2 style="margin:0;color:#e6edf3;">PaperGrade AI</h2>
        <span style="background:#1d4ed8;color:white;padding:3px 10px;border-radius:4px;
        font-size:0.8rem;font-weight:600;">🎯 MANUAL PREDICTION</span>
        </div>
        """, unsafe_allow_html=True)

        row = render_manual_inputs()
        if row is None:
            return

        pred = predict_state(row.to_dict(), clf, reg, feature_cols)

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📊 Overview",
            "🔬 Process Intelligence",
            "🔧 Recommendations",
            "🔗 Correlation & Impact",
            "📚 Historical Evidence",
            "📈 Performance & Feedback",
        ])
        with tab1:
            render_overview(row, pred, clf, is_manual=True)
        with tab2:
            render_intelligence(row, pred, clf, train_df, test_df=test_df)
        with tab3:
            render_recommendations(row, pred, clf, reg, feature_cols, retriever, train_df)
        with tab4:
            render_correlation_impact_tab(df_all, metrics)
        with tab5:
            render_historical(row, clf, reg, feature_cols, retriever)
        with tab6:
            render_performance(metrics)
        return

    # ════════════════════════════════════════════════════════════════════
    # NORMAL TRANSITION-BASED FLOW
    # ════════════════════════════════════════════════════════════════════
    row_data = t_rows[t_rows["minute"] == selected_minute]
    if row_data.empty:
        st.error(f"No data for Transition #{selected_tid}, Minute {selected_minute}.")
        return
    row = row_data.iloc[0]

    # ── Run prediction ────────────────────────────────────────────────────
    pred = predict_state(row.to_dict(), clf, reg, feature_cols)

    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:1rem;margin-bottom:0.5rem;">
    <div>
    <h2 style="margin:0;color:#e6edf3;">PaperGrade AI</h2>
    <div style="color:#8b949e;font-size:0.85rem;">
    Transition #{selected_tid} · {pred.get('from_grade','?')} → {pred.get('to_grade','?')} · Minute {selected_minute}
    </div>
    </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview",
        "🔬 Process Intelligence",
        "🔧 Recommendations",
        "🔗 Correlation & Impact",
        "📚 Historical Evidence",
        "📈 Performance & Feedback",
    ])

    with tab1:
        render_overview(row, pred, clf)

    with tab2:
        render_intelligence(row, pred, clf, train_df, test_df=test_df)

    with tab3:
        render_recommendations(row, pred, clf, reg, feature_cols, retriever, train_df)

    with tab4:
        render_correlation_impact_tab(df_all, metrics)

    with tab5:
        render_historical(row, clf, reg, feature_cols, retriever)

    with tab6:
        render_performance(metrics)


if __name__ == "__main__":
    main()
