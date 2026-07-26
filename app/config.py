"""
Central configuration for PaperGrade AI.

All paths use pathlib for correct Windows/Linux handling.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEEDBACK_DATA_DIR = DATA_DIR / "feedback"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_OUTPUT_DIR = OUTPUTS_DIR / "eda"

RAW_DATASET_PATH = RAW_DATA_DIR / "grade_transitions.csv"
ML_FEATURES_PATH = PROCESSED_DATA_DIR / "ml_features.csv"
FEEDBACK_PATH = FEEDBACK_DATA_DIR / "operator_feedback.csv"
MODEL_METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"

# Model save paths
CLASSIFIER_PATH = MODELS_DIR / "risk_classifier.joblib"
REGRESSOR_PATH = MODELS_DIR / "basis_weight_regressor.joblib"
FEATURE_COLS_PATH = MODELS_DIR / "feature_columns.joblib"
SCALER_PATH = MODELS_DIR / "retrieval_scaler.joblib"

# Ensemble model paths (Phase 3 -- Hybrid upgrade)
ENSEMBLE_CLF_PATH = MODELS_DIR / "ensemble_classifier.joblib"
ENSEMBLE_REG_PATH = MODELS_DIR / "ensemble_regressor.joblib"
ENSEMBLE_CONFIG_PATH = MODELS_DIR / "ensemble_config.json"
CLF_THRESHOLD_PATH = MODELS_DIR / "clf_threshold.json"

# ---------------------------------------------------------------------------
# Reproducibility & simulation
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
NUM_TRANSITIONS = 500
TRANSITION_DURATION_MINUTES = 60

# ---------------------------------------------------------------------------
# Prediction & specification (used in later phases; defined here for consistency)
# ---------------------------------------------------------------------------
PREDICTION_HORIZON_MINUTES = 3
OFFSPEC_THRESHOLD_PCT = 2.5

# ---------------------------------------------------------------------------
# Risk level thresholds (used in later dashboard phases)
# ---------------------------------------------------------------------------
RISK_SAFE_MAX = 0.40
RISK_WARNING_MAX = 0.70

# ---------------------------------------------------------------------------
# Stabilization rule (historical labeling in simulator)
# ---------------------------------------------------------------------------
STABILIZATION_BAND_PCT = 1.0
STABILIZATION_CONSECUTIVE_MINUTES = 5

# ---------------------------------------------------------------------------
# Disturbance mix (approximate proportions for failed/risky transitions)
# ---------------------------------------------------------------------------
DISTURBANCE_TYPES = [
    "NONE",
    "EXCESS_STOCK_FLOW",
    "SPEED_DROP",
    "STEAM_DISTURBANCE",
    "FILLER_OVERSHOOT",
    "COMBINED_DISTURBANCE",
]

# Target ~70% successful, ~30% with meaningful disturbances
TARGET_SUCCESS_RATE = 0.70

# ---------------------------------------------------------------------------
# Train/test split ratio
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.80

# ---------------------------------------------------------------------------
# Historical retrieval
# ---------------------------------------------------------------------------
RETRIEVAL_N_NEIGHBORS = 5
RETRIEVAL_N_CANDIDATES = 10  # search a larger pool, return best N
