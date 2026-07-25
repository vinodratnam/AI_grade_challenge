"""
Pydantic schemas for PaperGrade AI FastAPI.
"""
from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel


class PredictRequest(BaseModel):
    transition_id: int
    minute: int


class RecommendRequest(BaseModel):
    transition_id: int
    minute: int


class FeedbackRequest(BaseModel):
    transition_id: int
    minute: int
    risk_probability: float
    risk_level: str
    operator_decision: str  # ACCEPT or REJECT
    recommended_params: Optional[dict] = None
    comment: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    project: str
    models_loaded: bool
    transitions_available: int


class TransitionMeta(BaseModel):
    transition_id: int
    from_grade: str
    to_grade: str
    minutes_available: int
    transition_success: bool
    stabilization_time: Optional[float] = None
    disturbance_type: str
