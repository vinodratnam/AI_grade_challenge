"""
PaperGrade AI -- FastAPI service.

Run:
    uvicorn api.main:app --reload
"""
from __future__ import annotations

import csv
import json
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.schemas import (
    FeedbackRequest, HealthResponse, PredictRequest,
    RecommendRequest, TransitionMeta,
)
from app.config import (
    CLASSIFIER_PATH, FEEDBACK_PATH, ML_FEATURES_PATH,
    REGRESSOR_PATH, SCALER_PATH,
)
from intelligence.explanation import build_explanation
from intelligence.historical_retrieval import HistoricalRetriever
from intelligence.recommendation import generate_recommendation
from ml.predictor import load_models, predict_state
from ml.prepare_features import FEATURE_COLS, split_by_transition

app_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and data on startup."""
    try:
        clf, reg, feature_cols = load_models()
        retriever = HistoricalRetriever.load(SCALER_PATH)
        df = pd.read_csv(ML_FEATURES_PATH)
        train_df, test_df = split_by_transition(df)
        app_state["clf"] = clf
        app_state["reg"] = reg
        app_state["feature_cols"] = feature_cols
        app_state["retriever"] = retriever
        app_state["df"] = df
        app_state["train_df"] = train_df
        app_state["test_df"] = test_df
        app_state["models_loaded"] = True
    except Exception as e:
        app_state["models_loaded"] = False
        app_state["load_error"] = str(e)
    yield


app = FastAPI(
    title="PaperGrade AI",
    description="Intelligent Grade Change Advisor -- Honeywell Hackathon",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_row(transition_id: int, minute: int) -> pd.Series:
    """Get a specific row from the full dataset."""
    df = app_state.get("df")
    if df is None:
        raise HTTPException(500, "Data not loaded")
    rows = df[(df["transition_id"] == transition_id) & (df["minute"] == minute)]
    if rows.empty:
        raise HTTPException(404, f"Transition {transition_id} minute {minute} not found")
    return rows.iloc[0]


@app.get("/health", response_model=HealthResponse)
def health():
    df = app_state.get("df")
    n_trans = int(df["transition_id"].nunique()) if df is not None else 0
    return HealthResponse(
        status="ok",
        project="PaperGrade AI",
        models_loaded=app_state.get("models_loaded", False),
        transitions_available=n_trans,
    )


@app.get("/transitions")
def list_transitions():
    df = app_state.get("df")
    if df is None:
        raise HTTPException(500, "Data not loaded")
    meta = (
        df.groupby("transition_id")
        .agg(
            from_grade=("from_grade", "first"),
            to_grade=("to_grade", "first"),
            minutes_available=("minute", "count"),
            transition_success=("transition_success", "first"),
            stabilization_time=("stabilization_time", "first"),
            disturbance_type=("disturbance_type", "first"),
        )
        .reset_index()
    )
    return meta.to_dict(orient="records")


@app.get("/transition/{transition_id}")
def get_transition(transition_id: int):
    df = app_state.get("df")
    if df is None:
        raise HTTPException(500, "Data not loaded")
    rows = df[df["transition_id"] == transition_id]
    if rows.empty:
        raise HTTPException(404, f"Transition {transition_id} not found")
    cols = [
        "minute", "basis_weight", "basis_weight_setpoint",
        "basis_weight_deviation_pct", "stock_flow", "filler_flow",
        "steam_pressure", "machine_speed", "moisture", "ash",
        "from_grade", "to_grade", "transition_success",
    ]
    available = [c for c in cols if c in rows.columns]
    return rows[available].to_dict(orient="records")


@app.post("/predict")
def predict(req: PredictRequest):
    if not app_state.get("models_loaded"):
        raise HTTPException(503, "Models not loaded")
    row = _get_row(req.transition_id, req.minute)
    clf = app_state["clf"]
    reg = app_state["reg"]
    feature_cols = app_state["feature_cols"]
    result = predict_state(row.to_dict(), clf, reg, feature_cols)
    # Impact analysis
    from intelligence.impact_analysis import analyze_current_state
    impacts = analyze_current_state(row.to_dict(), clf, top_n=5)
    result["top_contributors"] = impacts
    return result


@app.post("/recommend")
def recommend(req: RecommendRequest):
    if not app_state.get("models_loaded"):
        raise HTTPException(503, "Models not loaded")
    row = _get_row(req.transition_id, req.minute)
    clf = app_state["clf"]
    reg = app_state["reg"]
    feature_cols = app_state["feature_cols"]
    retriever = app_state["retriever"]
    train_df = app_state["train_df"]
    pred = predict_state(row.to_dict(), clf, reg, feature_cols)
    rec = generate_recommendation(
        row.to_dict(), clf, reg, feature_cols, retriever, train_df
    )
    if rec:
        explanation = build_explanation(pred, rec)
        rec["explanation"] = explanation
    return {"prediction": pred, "recommendation": rec}


@app.post("/feedback")
def store_feedback(req: FeedbackRequest):
    if req.operator_decision not in ("ACCEPT", "REJECT"):
        raise HTTPException(400, "operator_decision must be ACCEPT or REJECT")
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = FEEDBACK_PATH.exists()
    fieldnames = [
        "timestamp", "transition_id", "minute",
        "risk_probability", "risk_level",
        "operator_decision", "recommended_params", "comment",
    ]
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "transition_id": req.transition_id,
        "minute": req.minute,
        "risk_probability": req.risk_probability,
        "risk_level": req.risk_level,
        "operator_decision": req.operator_decision,
        "recommended_params": json.dumps(req.recommended_params or {}),
        "comment": req.comment or "",
    }
    with open(FEEDBACK_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return {"status": "recorded", "decision": req.operator_decision}
