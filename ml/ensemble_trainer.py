"""
Hybrid Ensemble Trainer — PaperGrade AI (Phase 3).

Replaces single RandomForest models with a tuned 2-model weighted ensemble
for BOTH:
  - Basis Weight Regression  (future_basis_weight at t+3)
  - Risk Classification      (future_offspec window t+1..t+3)

Design Principles:
  1. Three-way split: TRAIN / VALIDATION / TEST — zero transition overlap.
  2. Hyperparameters tuned via RandomizedSearchCV + GroupKFold on train.
  3. XGBoost uses early stopping on the VALIDATION set (never test).
  4. Best 2 complementary models selected by VALIDATION metric.
  5. Ensemble weights (50/50 .. 70/30) optimised on VALIDATION data.
  6. Classification threshold tuned on VALIDATION data (maximise F1).
  7. Final metrics reported on held-out TEST set ONLY.
  8. Honest comparison: if single model beats ensemble on val, it is reported.
  9. SHAP explainability preserved (primary model is explained).
 10. No future-data leakage — audited before training.

Run from project root:
    python -m ml.ensemble_trainer
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    CLF_THRESHOLD_PATH,
    ENSEMBLE_CLF_PATH,
    ENSEMBLE_CONFIG_PATH,
    ENSEMBLE_REG_PATH,
    FEATURE_COLS_PATH,
    MODEL_METRICS_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    TRAIN_RATIO,
)
from ml.prepare_features import (
    CLF_TARGET,
    FEATURE_COLS,
    REG_TARGET,
    build_features,
    print_class_balance,
    run_leakage_audit,
    split_by_transition,
)
from ml.train_classifier import load_or_build_features

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VAL_RATIO_OF_TRAIN = 0.20       # 20% of train becomes validation
N_ITER_SEARCH = 10              # RandomizedSearchCV iterations per model
N_CV_FOLDS = 5                  # GroupKFold splits
XGB_EARLY_STOPPING_ROUNDS = 30  # XGBoost early stopping patience
WEIGHT_CANDIDATES = [           # (w1, w2) combos tried on validation
    (0.5, 0.5),
    (0.6, 0.4),
    (0.7, 0.3),
    (0.4, 0.6),
    (0.3, 0.7),
]
CLF_THRESHOLD_CANDIDATES = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


# ---------------------------------------------------------------------------
# XGBoost import (optional — graceful fallback to sklearn-only)
# ---------------------------------------------------------------------------
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
    print(f"  XGBoost {xgb.__version__} available.")
except ImportError:
    XGB_AVAILABLE = False
    print("  WARNING: xgboost not installed. XGBoost models will be skipped.")
    print("  Install with: pip install xgboost>=2.0.0")


# ===========================================================================
# SPLIT UTILITIES
# ===========================================================================

def three_way_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio_of_train: float = VAL_RATIO_OF_TRAIN,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split transitions into TRAIN / VALIDATION / TEST with zero overlap.

    Overall proportions (approx):
        TRAIN : 64% of rows
        VAL   : 16% of rows
        TEST  : 20% of rows

    All splitting is by transition_id to prevent leakage.
    """
    rng = np.random.default_rng(seed)
    all_ids = df["transition_id"].unique()
    rng.shuffle(all_ids)

    n_test = int(len(all_ids) * (1 - train_ratio))
    n_trainval = len(all_ids) - n_test

    trainval_ids = all_ids[:n_trainval]
    test_ids = set(all_ids[n_trainval:])

    n_val = int(len(trainval_ids) * val_ratio_of_train)
    val_ids = set(trainval_ids[-n_val:])
    train_ids = set(trainval_ids[:-n_val])

    # Sanity check — zero overlap
    assert len(train_ids & val_ids) == 0, "Train/Val overlap!"
    assert len(train_ids & test_ids) == 0, "Train/Test overlap!"
    assert len(val_ids & test_ids) == 0, "Val/Test overlap!"

    train_df = df[df["transition_id"].isin(train_ids)].reset_index(drop=True)
    val_df   = df[df["transition_id"].isin(val_ids)].reset_index(drop=True)
    test_df  = df[df["transition_id"].isin(test_ids)].reset_index(drop=True)

    print(f"  TRAIN : {train_df['transition_id'].nunique():3d} transitions, {len(train_df):,} rows")
    print(f"  VAL   : {val_df['transition_id'].nunique():3d} transitions, {len(val_df):,} rows")
    print(f"  TEST  : {test_df['transition_id'].nunique():3d} transitions, {len(test_df):,} rows")
    return train_df, val_df, test_df


# ===========================================================================
# METRICS HELPERS
# ===========================================================================

def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2   = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def clf_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    return {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc":    round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ===========================================================================
# XGBoost TUNING (with early stopping on val set)
# ===========================================================================

def _tune_xgb_classifier(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    groups: np.ndarray,
) -> tuple[Any, dict]:
    """Tune XGBoost Classifier. Early stopping uses val (never test)."""
    if not XGB_AVAILABLE:
        return None, {}

    print("    Tuning XGBoostClassifier (RandomizedSearchCV + early stopping)...")
    param_dist = {
        "n_estimators":    [300, 500, 700, 1000],
        "max_depth":       [3, 4, 5, 6, 7],
        "learning_rate":   [0.01, 0.03, 0.05, 0.08, 0.10],
        "subsample":       [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree":[0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight":[1, 3, 5, 7],
        "gamma":           [0, 0.1, 0.2, 0.3],
        "reg_alpha":       [0, 0.01, 0.1, 1.0],
        "reg_lambda":      [0.5, 1.0, 2.0, 5.0],
    }
    scale_pos = max(float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1), 1.0)

    base_clf = xgb.XGBClassifier(
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
        early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
    )

    # Phase-1: quick RandomizedSearchCV to find promising region
    # (GroupKFold ensures no transition bleeds between CV folds)
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    search = RandomizedSearchCV(
        xgb.XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            scale_pos_weight=scale_pos,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=0,
        ),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="roc_auc",
        cv=gkf,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        refit=False,
    )
    search.fit(X_tr, y_tr, groups=groups)
    best_params = dict(search.best_params_)

    # Phase-2: refit with early stopping on val set (val never touches test)
    best_params.update({
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "scale_pos_weight": scale_pos,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": 0,
        "early_stopping_rounds": XGB_EARLY_STOPPING_ROUNDS,
    })
    # Bump n_estimators for early-stopping budget
    best_params["n_estimators"] = 2000
    final_clf = xgb.XGBClassifier(**best_params)
    final_clf.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    actual_params = {k: v for k, v in best_params.items()
                     if k not in ("early_stopping_rounds", "use_label_encoder", "eval_metric")}
    actual_params["best_iteration"] = getattr(final_clf, "best_iteration", None)
    return final_clf, actual_params


def _tune_xgb_regressor(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    groups: np.ndarray,
) -> tuple[Any, dict]:
    """Tune XGBoost Regressor. Early stopping on val (never test)."""
    if not XGB_AVAILABLE:
        return None, {}

    print("    Tuning XGBoostRegressor (RandomizedSearchCV + early stopping)...")
    param_dist = {
        "n_estimators":    [300, 500, 700, 1000],
        "max_depth":       [3, 4, 5, 6, 7],
        "learning_rate":   [0.01, 0.03, 0.05, 0.08, 0.10],
        "subsample":       [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree":[0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight":[1, 3, 5, 7],
        "gamma":           [0, 0.1, 0.2, 0.3],
        "reg_alpha":       [0, 0.01, 0.1, 1.0],
        "reg_lambda":      [0.5, 1.0, 2.0, 5.0],
    }
    base_reg = xgb.XGBRegressor(
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )

    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    search = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=RANDOM_SEED, n_jobs=-1, verbosity=0),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="neg_mean_absolute_error",
        cv=gkf,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        refit=False,
    )
    search.fit(X_tr, y_tr, groups=groups)
    best_params = dict(search.best_params_)

    # Refit with early stopping on val
    best_params.update({
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": 0,
        "early_stopping_rounds": XGB_EARLY_STOPPING_ROUNDS,
        "eval_metric": "mae",
    })
    best_params["n_estimators"] = 2000
    final_reg = xgb.XGBRegressor(**best_params)
    final_reg.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    actual_params = {k: v for k, v in best_params.items()
                     if k not in ("early_stopping_rounds", "eval_metric")}
    actual_params["best_iteration"] = getattr(final_reg, "best_iteration", None)
    return final_reg, actual_params


# ===========================================================================
# SKLEARN CANDIDATE TUNING
# ===========================================================================

def _tune_extratrees_clf(
    X_tr: np.ndarray, y_tr: np.ndarray,
    groups: np.ndarray,
) -> tuple[Any, dict]:
    print("    Tuning ExtraTreesClassifier (RandomizedSearchCV)...")
    param_dist = {
        "n_estimators":    [200, 300, 400, 500],
        "max_depth":       [None, 10, 14, 18, 22],
        "min_samples_leaf":[1, 2, 5, 8, 12],
        "max_features":    ["sqrt", "log2", 0.5, 0.7],
        "class_weight":    ["balanced", "balanced_subsample"],
    }
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    search = RandomizedSearchCV(
        ExtraTreesClassifier(random_state=RANDOM_SEED, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="roc_auc",
        cv=gkf,
        n_jobs=1,
        random_state=RANDOM_SEED,
        refit=True,
    )
    search.fit(X_tr, y_tr, groups=groups)
    return search.best_estimator_, dict(search.best_params_)


def _tune_extratrees_reg(
    X_tr: np.ndarray, y_tr: np.ndarray,
    groups: np.ndarray,
) -> tuple[Any, dict]:
    print("    Tuning ExtraTreesRegressor (RandomizedSearchCV)...")
    param_dist = {
        "n_estimators":    [200, 300, 400, 500],
        "max_depth":       [None, 10, 14, 18, 22],
        "min_samples_leaf":[1, 2, 5, 8],
        "max_features":    ["sqrt", "log2", 0.5, 0.7],
    }
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    search = RandomizedSearchCV(
        ExtraTreesRegressor(random_state=RANDOM_SEED, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="neg_mean_absolute_error",
        cv=gkf,
        n_jobs=1,
        random_state=RANDOM_SEED,
        refit=True,
    )
    search.fit(X_tr, y_tr, groups=groups)
    return search.best_estimator_, dict(search.best_params_)


def _tune_hgb_clf(
    X_tr: np.ndarray, y_tr: np.ndarray,
    groups: np.ndarray,
) -> tuple[Any, dict]:
    print("    Tuning HistGradientBoostingClassifier (RandomizedSearchCV)...")
    pos = max((y_tr == 1).sum(), 1)
    neg = max((y_tr == 0).sum(), 1)
    class_weight = {0: 1.0, 1: neg / pos}
    param_dist = {
        "max_iter":          [200, 300, 400, 500],
        "max_depth":         [None, 4, 6, 8],
        "learning_rate":     [0.01, 0.03, 0.05, 0.1],
        "min_samples_leaf":  [10, 20, 30, 50],
        "max_leaf_nodes":    [15, 31, 47, 63],
        "l2_regularization": [0.0, 0.1, 0.5, 1.0],
    }
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(
            class_weight=class_weight,
            random_state=RANDOM_SEED,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            scoring="roc_auc",
        ),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="roc_auc",
        cv=gkf,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        refit=True,
    )
    search.fit(X_tr, y_tr, groups=groups)
    return search.best_estimator_, dict(search.best_params_)


def _tune_hgb_reg(
    X_tr: np.ndarray, y_tr: np.ndarray,
    groups: np.ndarray,
) -> tuple[Any, dict]:
    print("    Tuning HistGradientBoostingRegressor (RandomizedSearchCV)...")
    param_dist = {
        "max_iter":          [200, 300, 400, 500],
        "max_depth":         [None, 4, 6, 8],
        "learning_rate":     [0.01, 0.03, 0.05, 0.1],
        "min_samples_leaf":  [10, 20, 30, 50],
        "max_leaf_nodes":    [15, 31, 47, 63],
        "l2_regularization": [0.0, 0.1, 0.5, 1.0],
    }
    gkf = GroupKFold(n_splits=N_CV_FOLDS)
    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(
            random_state=RANDOM_SEED,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            scoring="neg_mean_absolute_error",
        ),
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring="neg_mean_absolute_error",
        cv=gkf,
        n_jobs=-1,
        random_state=RANDOM_SEED,
        refit=True,
    )
    search.fit(X_tr, y_tr, groups=groups)
    return search.best_estimator_, dict(search.best_params_)


def _train_rf_benchmark_clf(
    X_tr: np.ndarray, y_tr: np.ndarray,
) -> tuple[Any, dict]:
    """Standard RF — same params as original for fair comparison."""
    print("    Training RandomForest Classifier benchmark...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    return clf, {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 5}


def _train_rf_benchmark_reg(
    X_tr: np.ndarray, y_tr: np.ndarray,
) -> tuple[Any, dict]:
    """Standard RF — same params as original for fair comparison."""
    print("    Training RandomForest Regressor benchmark...")
    reg = RandomForestRegressor(
        n_estimators=200, max_depth=14, min_samples_leaf=5,
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    reg.fit(X_tr, y_tr)
    return reg, {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 5}


# ===========================================================================
# ENSEMBLE SELECTION & WEIGHT OPTIMIZATION
# ===========================================================================

def _select_top2_reg(
    candidates: list[tuple[str, Any, dict]],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[tuple[str, Any], tuple[str, Any], dict]:
    """
    Evaluate all regression candidates on validation set.
    Select top-2 by MAE (lower is better).
    Return (name1, model1), (name2, model2), val_results_dict.
    """
    results = {}
    for name, model, _ in candidates:
        if model is None:
            continue
        y_pred = model.predict(X_val)
        m = reg_metrics(y_val, y_pred)
        results[name] = m
        print(f"      {name:40s}  MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")

    sorted_names = sorted(results, key=lambda n: results[n]["mae"])

    # Prefer diversity: pick best + best-from-different-family
    name1 = sorted_names[0]
    # 'Different family' heuristic: avoid picking same algorithm type twice
    family_map = {
        "XGBoost": "boost", "ExtraTrees": "tree", "HistGradientBoosting": "boost",
        "RandomForest": "tree",
    }
    fam1 = family_map.get(name1.split("_")[0], "other")
    name2 = None
    for n in sorted_names[1:]:
        fam2 = family_map.get(n.split("_")[0], "other")
        if fam2 != fam1:
            name2 = n
            break
    if name2 is None:
        name2 = sorted_names[1] if len(sorted_names) > 1 else sorted_names[0]

    print(f"    Selected: [{name1}] + [{name2}]")
    model1 = next(m for n, m, _ in candidates if n == name1)
    model2 = next(m for n, m, _ in candidates if n == name2)
    return (name1, model1), (name2, model2), results


def _select_top2_clf(
    candidates: list[tuple[str, Any, dict]],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[tuple[str, Any], tuple[str, Any], dict]:
    """
    Evaluate all classification candidates on validation set.
    Select top-2 by ROC-AUC (higher is better).
    Return (name1, model1), (name2, model2), val_results_dict.
    """
    results = {}
    for name, model, _ in candidates:
        if model is None:
            continue
        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        m = clf_metrics(y_val, y_pred, y_prob)
        results[name] = m
        print(
            f"      {name:40s}  ROC-AUC={m['roc_auc']:.4f}  "
            f"F1={m['f1']:.4f}  Recall={m['recall']:.4f}"
        )

    sorted_names = sorted(results, key=lambda n: results[n]["roc_auc"], reverse=True)

    family_map = {
        "XGBoost": "boost", "ExtraTrees": "tree", "HistGradientBoosting": "boost",
        "RandomForest": "tree",
    }
    name1 = sorted_names[0]
    fam1 = family_map.get(name1.split("_")[0], "other")
    name2 = None
    for n in sorted_names[1:]:
        fam2 = family_map.get(n.split("_")[0], "other")
        if fam2 != fam1:
            name2 = n
            break
    if name2 is None:
        name2 = sorted_names[1] if len(sorted_names) > 1 else sorted_names[0]

    print(f"    Selected: [{name1}] + [{name2}]")
    model1 = next(m for n, m, _ in candidates if n == name1)
    model2 = next(m for n, m, _ in candidates if n == name2)
    return (name1, model1), (name2, model2), results


def _optimize_ensemble_weights_reg(
    model1, model2,
    X_val: np.ndarray, y_val: np.ndarray,
) -> tuple[float, float, float]:
    """
    Try all WEIGHT_CANDIDATES on validation set.
    Returns (w1, w2, best_val_mae).
    """
    best_mae = float("inf")
    best_w1, best_w2 = 0.5, 0.5
    p1 = model1.predict(X_val)
    p2 = model2.predict(X_val)
    for w1, w2 in WEIGHT_CANDIDATES:
        y_ens = w1 * p1 + w2 * p2
        mae = float(mean_absolute_error(y_val, y_ens))
        if mae < best_mae:
            best_mae = mae
            best_w1, best_w2 = w1, w2
    print(f"    Best ensemble weights -> w1={best_w1:.1f}, w2={best_w2:.1f}  (val MAE={best_mae:.4f})")
    return best_w1, best_w2, best_mae


def _optimize_ensemble_weights_clf(
    model1, model2,
    X_val: np.ndarray, y_val: np.ndarray,
) -> tuple[float, float, float]:
    """
    Try all WEIGHT_CANDIDATES on validation set.
    Returns (w1, w2, best_val_roc_auc).
    """
    best_auc = -float("inf")
    best_w1, best_w2 = 0.5, 0.5
    p1 = model1.predict_proba(X_val)[:, 1]
    p2 = model2.predict_proba(X_val)[:, 1]
    for w1, w2 in WEIGHT_CANDIDATES:
        y_ens = w1 * p1 + w2 * p2
        auc = float(roc_auc_score(y_val, y_ens))
        if auc > best_auc:
            best_auc = auc
            best_w1, best_w2 = w1, w2
    print(f"    Best ensemble weights -> w1={best_w1:.1f}, w2={best_w2:.1f}  (val AUC={best_auc:.4f})")
    return best_w1, best_w2, best_auc


def _optimize_clf_threshold(
    model1, model2, w1: float, w2: float,
    X_val: np.ndarray, y_val: np.ndarray,
) -> float:
    """
    Tune classification decision threshold on validation set by maximising F1.
    Returns best threshold.
    """
    p1 = model1.predict_proba(X_val)[:, 1]
    p2 = model2.predict_proba(X_val)[:, 1]
    ens_prob = w1 * p1 + w2 * p2

    best_f1 = -1.0
    best_thr = 0.5
    for thr in CLF_THRESHOLD_CANDIDATES:
        y_pred = (ens_prob >= thr).astype(int)
        f = float(f1_score(y_val, y_pred, zero_division=0))
        if f > best_f1:
            best_f1 = f
            best_thr = thr
    print(f"    Best classification threshold: {best_thr:.2f}  (val F1={best_f1:.4f})")
    return best_thr


# ===========================================================================
# EARLY WARNING EVALUATION (SAFE → UNSAFE IN 3 MINUTES)
# ===========================================================================

def _evaluate_early_warning(
    ens_clf_model1, ens_clf_model2,
    w1_clf: float, w2_clf: float,
    threshold: float,
    test_df: pd.DataFrame,
) -> dict:
    """
    Evaluate SAFE → UNSAFE (in 3 minutes) detection performance on test set.

    For each test transition:
      - Find first minute where actual BW exceeds +-2.5% spec (real violation).
      - Find first minute where ensemble probability >= threshold.
      - Classify as: advance_detected / late_detected / missed.
      - Count false warnings (HIGH_RISK fired in transitions that never went offspec).

    Returns summary dict.
    """
    from app.config import OFFSPEC_THRESHOLD_PCT, RISK_WARNING_MAX

    df = test_df.copy()
    X = df[FEATURE_COLS].values
    p1 = ens_clf_model1.predict_proba(X)[:, 1]
    p2 = ens_clf_model2.predict_proba(X)[:, 1]
    df["ens_prob"] = w1_clf * p1 + w2_clf * p2
    df["ens_pred"] = (df["ens_prob"] >= threshold).astype(int)

    advance_detected = 0
    late_detected = 0
    missed = 0
    false_warnings = 0
    total_risky = 0
    advance_lead_times: list[float] = []
    late_lead_times: list[float] = []

    for tid, grp in df.groupby("transition_id"):
        grp = grp.sort_values("minute").reset_index(drop=True)

        actual_offspec = grp[grp["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        has_actual_offspec = not actual_offspec.empty

        high_risk_rows = grp[grp["ens_prob"] >= threshold]
        has_high_risk = not high_risk_rows.empty

        if not has_actual_offspec:
            # No real violation — any high-risk flag is a false warning
            if has_high_risk:
                false_warnings += 1
            continue

        total_risky += 1
        first_offspec_min = int(actual_offspec["minute"].min())

        if not has_high_risk:
            missed += 1
            continue

        first_hr_min = int(high_risk_rows["minute"].min())
        lead_time = first_offspec_min - first_hr_min

        if lead_time > 0:
            advance_detected += 1
            advance_lead_times.append(lead_time)
        else:
            late_detected += 1
            late_lead_times.append(lead_time)

    result = {
        "total_risky_transitions": total_risky,
        "advance_detected": advance_detected,
        "late_detected": late_detected,
        "missed": missed,
        "false_warnings": false_warnings,
        "advance_detection_rate_pct": round(100 * advance_detected / max(total_risky, 1), 1),
        "any_detection_rate_pct": round(100 * (advance_detected + late_detected) / max(total_risky, 1), 1),
        "mean_advance_lead_time_min": (
            round(float(np.mean(advance_lead_times)), 2) if advance_lead_times else None
        ),
        "median_advance_lead_time_min": (
            round(float(np.median(advance_lead_times)), 2) if advance_lead_times else None
        ),
        "mean_late_time_min": (
            round(float(np.mean(late_lead_times)), 2) if late_lead_times else None
        ),
    }
    return result


# ===========================================================================
# ENSEMBLE WRAPPER (returned by predictor.load_models)
# ===========================================================================

class EnsembleClassifierWrapper:
    """
    Thin wrapper that mimics sklearn classifier interface.
    Blends two models with learned weights and applies a tuned threshold.
    """
    def __init__(self, model1, model2, w1: float, w2: float, threshold: float,
                 model1_name: str, model2_name: str, feature_names: list[str]):
        self.model1 = model1
        self.model2 = model2
        self.w1 = w1
        self.w2 = w2
        self.threshold = threshold
        self.model1_name = model1_name
        self.model2_name = model2_name
        self.feature_names = feature_names
        # Expose feature_importances_ from primary model for impact_analysis
        self.feature_importances_ = _get_importances(model1, len(feature_names))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self.model1.predict_proba(X)[:, 1]
        p2 = self.model2.predict_proba(X)[:, 1]
        ens = self.w1 * p1 + self.w2 * p2
        return np.column_stack([1 - ens, ens])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def get_primary_model(self):
        """Return underlying primary model for SHAP explainability."""
        return self.model1


class EnsembleRegressorWrapper:
    """
    Thin wrapper that mimics sklearn regressor interface.
    Blends two models with learned weights.
    """
    def __init__(self, model1, model2, w1: float, w2: float,
                 model1_name: str, model2_name: str, feature_names: list[str]):
        self.model1 = model1
        self.model2 = model2
        self.w1 = w1
        self.w2 = w2
        self.model1_name = model1_name
        self.model2_name = model2_name
        self.feature_names = feature_names
        self.feature_importances_ = _get_importances(model1, len(feature_names))

    def predict(self, X: np.ndarray) -> np.ndarray:
        p1 = self.model1.predict(X)
        p2 = self.model2.predict(X)
        return self.w1 * p1 + self.w2 * p2

    def get_primary_model(self):
        return self.model1


def _get_importances(model, n_features: int) -> np.ndarray:
    """Safely extract feature_importances_ from any tree-based model."""
    if hasattr(model, "feature_importances_"):
        return np.array(model.feature_importances_)
    return np.ones(n_features) / n_features


# ===========================================================================
# FINAL COMPARISON TABLE
# ===========================================================================

def _print_reg_comparison(
    rf_reg, candidates, ens_reg_wrapper,
    X_test: np.ndarray, y_test: np.ndarray,
) -> dict:
    """Print RF vs all candidates vs Ensemble on test set."""
    print("\n" + "=" * 80)
    print("REGRESSION COMPARISON — TEST SET")
    print(f"{'Model':45s}  {'MAE':>8}  {'RMSE':>8}  {'R²':>8}")
    print("-" * 80)

    comparison = {}

    # RF baseline
    if rf_reg is not None:
        y_pred_rf = rf_reg.predict(X_test)
        m_rf = reg_metrics(y_test, y_pred_rf)
        print(f"  {'RandomForest (baseline)':43s}  {m_rf['mae']:8.4f}  {m_rf['rmse']:8.4f}  {m_rf['r2']:8.4f}")
        comparison["RandomForest_baseline"] = m_rf

    # Individual candidates
    for name, model, _ in candidates:
        if model is None or name == "RandomForest_baseline":
            continue
        try:
            y_pred = model.predict(X_test)
            m = reg_metrics(y_test, y_pred)
            print(f"  {name:43s}  {m['mae']:8.4f}  {m['rmse']:8.4f}  {m['r2']:8.4f}")
            comparison[name] = m
        except Exception as e:
            print(f"  {name:43s}  ERROR: {e}")

    # Ensemble
    y_pred_ens = ens_reg_wrapper.predict(X_test)
    m_ens = reg_metrics(y_test, y_pred_ens)
    print("-" * 80)
    print(f"  {'[+] Hybrid Ensemble':43s}  {m_ens['mae']:8.4f}  {m_ens['rmse']:8.4f}  {m_ens['r2']:8.4f}")
    comparison["Hybrid_Ensemble"] = m_ens
    print("=" * 80)
    return comparison


def _print_clf_comparison(
    rf_clf, candidates, ens_clf_wrapper,
    X_test: np.ndarray, y_test: np.ndarray,
) -> dict:
    """Print RF vs all candidates vs Ensemble on test set."""
    print("\n" + "=" * 80)
    print("CLASSIFICATION COMPARISON - TEST SET")
    print(f"{'Model':45s}  {'ROC-AUC':>8}  {'PR-AUC':>8}  {'F1':>8}  {'Recall':>8}")
    print("-" * 80)

    comparison = {}

    # RF baseline
    if rf_clf is not None:
        p_rf = rf_clf.predict_proba(X_test)[:, 1]
        y_pred_rf = rf_clf.predict(X_test)
        m_rf = clf_metrics(y_test, y_pred_rf, p_rf)
        print(
            f"  {'RandomForest (baseline)':43s}  "
            f"{m_rf['roc_auc']:8.4f}  {m_rf['pr_auc']:8.4f}  "
            f"{m_rf['f1']:8.4f}  {m_rf['recall']:8.4f}"
        )
        comparison["RandomForest_baseline"] = m_rf

    # Individual candidates
    for name, model, _ in candidates:
        if model is None or name == "RandomForest_baseline":
            continue
        try:
            p = model.predict_proba(X_test)[:, 1]
            y_pred = (p >= 0.5).astype(int)
            m = clf_metrics(y_test, y_pred, p)
            print(
                f"  {name:43s}  "
                f"{m['roc_auc']:8.4f}  {m['pr_auc']:8.4f}  "
                f"{m['f1']:8.4f}  {m['recall']:8.4f}"
            )
            comparison[name] = m
        except Exception as e:
            print(f"  {name:43s}  ERROR: {e}")

    # Ensemble (with tuned threshold)
    p_ens = ens_clf_wrapper.predict_proba(X_test)[:, 1]
    y_pred_ens = ens_clf_wrapper.predict(X_test)
    m_ens = clf_metrics(y_test, y_pred_ens, p_ens)
    cm = m_ens["confusion_matrix"]
    print("-" * 80)
    print(
        f"  {'[+] Hybrid Ensemble (tuned thr)':43s}  "
        f"{m_ens['roc_auc']:8.4f}  {m_ens['pr_auc']:8.4f}  "
        f"{m_ens['f1']:8.4f}  {m_ens['recall']:8.4f}"
    )
    print(f"\n  Confusion Matrix (Ensemble):  TN={cm[0][0]}  FP={cm[0][1]}  FN={cm[1][0]}  TP={cm[1][1]}")
    comparison["Hybrid_Ensemble"] = m_ens
    print("=" * 80)
    return comparison


# ===========================================================================
# SAVE / LOAD
# ===========================================================================

def _save_ensemble(
    ens_clf_wrapper: EnsembleClassifierWrapper,
    ens_reg_wrapper: EnsembleRegressorWrapper,
    clf_threshold: float,
    config: dict,
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save ensemble classifier
    clf_payload = {
        "model1": ens_clf_wrapper.model1,
        "model2": ens_clf_wrapper.model2,
        "w1": ens_clf_wrapper.w1,
        "w2": ens_clf_wrapper.w2,
        "threshold": clf_threshold,
        "model1_name": ens_clf_wrapper.model1_name,
        "model2_name": ens_clf_wrapper.model2_name,
        "feature_names": FEATURE_COLS,
    }
    joblib.dump(clf_payload, ENSEMBLE_CLF_PATH)
    print(f"  Ensemble classifier saved: {ENSEMBLE_CLF_PATH}")

    # Save ensemble regressor
    reg_payload = {
        "model1": ens_reg_wrapper.model1,
        "model2": ens_reg_wrapper.model2,
        "w1": ens_reg_wrapper.w1,
        "w2": ens_reg_wrapper.w2,
        "model1_name": ens_reg_wrapper.model1_name,
        "model2_name": ens_reg_wrapper.model2_name,
        "feature_names": FEATURE_COLS,
    }
    joblib.dump(reg_payload, ENSEMBLE_REG_PATH)
    print(f"  Ensemble regressor saved:  {ENSEMBLE_REG_PATH}")

    # Save ensemble config JSON (for human inspection)
    ENSEMBLE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ENSEMBLE_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2, default=str)
    print(f"  Ensemble config saved:     {ENSEMBLE_CONFIG_PATH}")

    # Save threshold separately for quick loading
    CLF_THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLF_THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": clf_threshold}, f, indent=2)
    print(f"  Clf threshold saved:       {CLF_THRESHOLD_PATH}")

    # Save feature columns (reuse same path as before — backward compat)
    joblib.dump(FEATURE_COLS, FEATURE_COLS_PATH)
    print(f"  Feature columns saved:     {FEATURE_COLS_PATH}")


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================

def main() -> None:
    t0 = time.time()
    print("\n" + "=" * 80)
    print("PaperGrade AI — Hybrid Ensemble Trainer (Phase 3)")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Load / build features
    # ------------------------------------------------------------------
    print("\n[1/9] Loading ML features...")
    # load_or_build_features returns (train_df, test_df) using old 80/20 split
    # We reload the full dataframe for our three-way split.
    from app.config import ML_FEATURES_PATH, RAW_DATASET_PATH

    if ML_FEATURES_PATH.exists():
        df = pd.read_csv(ML_FEATURES_PATH)
        print(f"      Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")
    else:
        print("      ML features not found — running feature engineering...")
        raw = pd.read_csv(RAW_DATASET_PATH)
        df = build_features(raw)
        ML_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(ML_FEATURES_PATH, index=False)
        print(f"      Built: {df.shape[0]:,} rows x {df.shape[1]} cols")

    # ------------------------------------------------------------------
    # 2. Leakage audit
    # ------------------------------------------------------------------
    print("\n[2/9] Running leakage audit...")
    run_leakage_audit(df)

    # ------------------------------------------------------------------
    # 3. Three-way split
    # ------------------------------------------------------------------
    print("\n[3/9] Three-way split (TRAIN / VAL / TEST by transition_id)...")
    train_df, val_df, test_df = three_way_split(df)
    print_class_balance(train_df, test_df)

    X_train = train_df[FEATURE_COLS].values
    y_train_clf = train_df[CLF_TARGET].values
    y_train_reg = train_df[REG_TARGET].values
    groups_train = train_df["transition_id"].values

    X_val = val_df[FEATURE_COLS].values
    y_val_clf = val_df[CLF_TARGET].values
    y_val_reg = val_df[REG_TARGET].values

    X_test = test_df[FEATURE_COLS].values
    y_test_clf = test_df[CLF_TARGET].values
    y_test_reg = test_df[REG_TARGET].values

    # ------------------------------------------------------------------
    # 4. Train & tune all candidate models
    # ------------------------------------------------------------------
    print("\n[4/9] Training & tuning candidate models...")

    # --- CLASSIFIERS ---
    print("\n  --- Classification Candidates ---")
    rf_clf, rf_clf_params = _train_rf_benchmark_clf(X_train, y_train_clf)

    et_clf, et_clf_params = _tune_extratrees_clf(X_train, y_train_clf, groups_train)
    hgb_clf, hgb_clf_params = _tune_hgb_clf(X_train, y_train_clf, groups_train)

    xgb_clf, xgb_clf_params = (None, {})
    if XGB_AVAILABLE:
        xgb_clf, xgb_clf_params = _tune_xgb_classifier(
            X_train, y_train_clf, X_val, y_val_clf, groups_train
        )

    clf_candidates = [
        ("RandomForest_baseline", rf_clf, rf_clf_params),
        ("ExtraTrees_Classifier", et_clf, et_clf_params),
        ("HistGradientBoosting_Clf", hgb_clf, hgb_clf_params),
    ]
    if xgb_clf is not None:
        clf_candidates.append(("XGBoost_Classifier", xgb_clf, xgb_clf_params))

    # --- REGRESSORS ---
    print("\n  --- Regression Candidates ---")
    rf_reg, rf_reg_params = _train_rf_benchmark_reg(X_train, y_train_reg)

    et_reg, et_reg_params = _tune_extratrees_reg(X_train, y_train_reg, groups_train)
    hgb_reg, hgb_reg_params = _tune_hgb_reg(X_train, y_train_reg, groups_train)

    xgb_reg, xgb_reg_params = (None, {})
    if XGB_AVAILABLE:
        xgb_reg, xgb_reg_params = _tune_xgb_regressor(
            X_train, y_train_reg, X_val, y_val_reg, groups_train
        )

    reg_candidates = [
        ("RandomForest_baseline", rf_reg, rf_reg_params),
        ("ExtraTrees_Regressor", et_reg, et_reg_params),
        ("HistGradientBoosting_Reg", hgb_reg, hgb_reg_params),
    ]
    if xgb_reg is not None:
        reg_candidates.append(("XGBoost_Regressor", xgb_reg, xgb_reg_params))

    # ------------------------------------------------------------------
    # 5. Select best 2 complementary models per task (on VAL)
    # ------------------------------------------------------------------
    print("\n[5/9] Selecting top-2 complementary models per task (on validation set)...")

    print("\n  Regression candidates (val MAE, lower is better):")
    (reg_name1, reg_m1), (reg_name2, reg_m2), reg_val_results = _select_top2_reg(
        reg_candidates, X_val, y_val_reg
    )

    print("\n  Classification candidates (val ROC-AUC, higher is better):")
    (clf_name1, clf_m1), (clf_name2, clf_m2), clf_val_results = _select_top2_clf(
        clf_candidates, X_val, y_val_clf
    )

    # ------------------------------------------------------------------
    # 6. Optimize ensemble weights on VAL
    # ------------------------------------------------------------------
    print("\n[6/9] Optimizing ensemble weights on validation set...")

    print("  Regression:")
    w1_reg, w2_reg, best_val_mae = _optimize_ensemble_weights_reg(
        reg_m1, reg_m2, X_val, y_val_reg
    )

    print("  Classification:")
    w1_clf, w2_clf, best_val_auc = _optimize_ensemble_weights_clf(
        clf_m1, clf_m2, X_val, y_val_clf
    )

    # ------------------------------------------------------------------
    # 7. Tune classification threshold on VAL
    # ------------------------------------------------------------------
    print("\n[7/9] Tuning classification threshold on validation set...")
    clf_threshold = _optimize_clf_threshold(clf_m1, clf_m2, w1_clf, w2_clf, X_val, y_val_clf)

    # Build wrapper objects
    ens_clf = EnsembleClassifierWrapper(
        clf_m1, clf_m2, w1_clf, w2_clf, clf_threshold,
        clf_name1, clf_name2, FEATURE_COLS,
    )
    ens_reg = EnsembleRegressorWrapper(
        reg_m1, reg_m2, w1_reg, w2_reg,
        reg_name1, reg_name2, FEATURE_COLS,
    )

    # ------------------------------------------------------------------
    # 8. Evaluate on TEST SET (first and only time test set is used)
    # ------------------------------------------------------------------
    print("\n[8/9] Final evaluation on held-out test set...")

    reg_comparison = _print_reg_comparison(
        rf_reg, reg_candidates, ens_reg, X_test, y_test_reg
    )
    clf_comparison = _print_clf_comparison(
        rf_clf, clf_candidates, ens_clf, X_test, y_test_clf
    )

    # Honest single-model vs ensemble assessment
    ens_test_mae = reg_comparison["Hybrid_Ensemble"]["mae"]
    ens_test_auc = clf_comparison["Hybrid_Ensemble"]["roc_auc"]
    best_single_reg = min(
        {k: v["mae"] for k, v in reg_comparison.items() if k != "Hybrid_Ensemble"}.items(),
        key=lambda x: x[1]
    )
    best_single_clf = max(
        {k: v["roc_auc"] for k, v in clf_comparison.items() if k != "Hybrid_Ensemble"}.items(),
        key=lambda x: x[1]
    )
    ensemble_wins_reg = ens_test_mae <= best_single_reg[1]
    ensemble_wins_clf = ens_test_auc >= best_single_clf[1]

    print("\n  Honest Single vs Ensemble Assessment:")
    if ensemble_wins_reg:
        print(f"    REGRESSION : Ensemble WINS (MAE {ens_test_mae:.4f} <= best single {best_single_reg[1]:.4f})")
    else:
        print(f"    REGRESSION : Best single model ({best_single_reg[0]}) WINS (MAE {best_single_reg[1]:.4f} < ensemble {ens_test_mae:.4f})")

    if ensemble_wins_clf:
        print(f"    CLASSIFICATION: Ensemble WINS (AUC {ens_test_auc:.4f} >= best single {best_single_clf[1]:.4f})")
    else:
        print(f"    CLASSIFICATION: Best single model ({best_single_clf[0]}) WINS (AUC {best_single_clf[1]:.4f} > ensemble {ens_test_auc:.4f})")

    # ------------------------------------------------------------------
    # Early Warning: SAFE -> UNSAFE in 3 minutes
    # ------------------------------------------------------------------
    print("\n  --- Early Warning Analysis (SAFE -> UNSAFE in 3 minutes) ---")
    ew = _evaluate_early_warning(clf_m1, clf_m2, w1_clf, w2_clf, clf_threshold, test_df)
    print(f"    Risky transitions (actual offspec):     {ew['total_risky_transitions']}")
    print(f"    Advance detections (before violation):  {ew['advance_detected']}")
    print(f"    Late detections    (at/after violation):{ew['late_detected']}")
    print(f"    Missed             (no alert raised):   {ew['missed']}")
    print(f"    False warnings     (no actual offspec): {ew['false_warnings']}")
    print(f"    Advance detection rate:                 {ew['advance_detection_rate_pct']}%")
    print(f"    Any detection rate:                     {ew['any_detection_rate_pct']}%")
    if ew["mean_advance_lead_time_min"] is not None:
        print(f"    Mean advance lead time:                 {ew['mean_advance_lead_time_min']} min")
        print(f"    Median advance lead time:               {ew['median_advance_lead_time_min']} min")

    # ------------------------------------------------------------------
    # 9. Save all artifacts
    # ------------------------------------------------------------------
    print("\n[9/9] Saving ensemble artifacts...")

    # Build params dict (convert any non-serializable)
    def _safe_params(p: dict) -> dict:
        return {k: (int(v) if isinstance(v, np.integer) else
                    float(v) if isinstance(v, np.floating) else v)
                for k, v in p.items()}

    config = {
        "phase": "Phase 3 — Hybrid Ensemble",
        "leakage_check": "PASSED",
        "split": {
            "train_transitions": int(train_df["transition_id"].nunique()),
            "val_transitions":   int(val_df["transition_id"].nunique()),
            "test_transitions":  int(test_df["transition_id"].nunique()),
        },
        "classification": {
            "model1_name": clf_name1,
            "model2_name": clf_name2,
            "w1": w1_clf,
            "w2": w2_clf,
            "threshold": clf_threshold,
            "val_roc_auc": round(best_val_auc, 4),
            "test_metrics": clf_comparison.get("Hybrid_Ensemble", {}),
            "early_warning": ew,
            "val_candidate_results": {
                k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"}
                for k, v in clf_val_results.items()
            },
            "best_params": {
                clf_name1: _safe_params(
                    next(p for n, _, p in clf_candidates if n == clf_name1)
                ),
                clf_name2: _safe_params(
                    next(p for n, _, p in clf_candidates if n == clf_name2)
                ),
            },
        },
        "regression": {
            "model1_name": reg_name1,
            "model2_name": reg_name2,
            "w1": w1_reg,
            "w2": w2_reg,
            "val_mae": round(best_val_mae, 4),
            "test_metrics": reg_comparison.get("Hybrid_Ensemble", {}),
            "val_candidate_results": reg_val_results,
            "best_params": {
                reg_name1: _safe_params(
                    next(p for n, _, p in reg_candidates if n == reg_name1)
                ),
                reg_name2: _safe_params(
                    next(p for n, _, p in reg_candidates if n == reg_name2)
                ),
            },
        },
        "feature_names": FEATURE_COLS,
        "ensemble_wins_regression": ensemble_wins_reg,
        "ensemble_wins_classification": ensemble_wins_clf,
        "training_time_seconds": round(time.time() - t0, 1),
    }

    _save_ensemble(ens_clf, ens_reg, clf_threshold, config)

    # Persist full metrics for existing consumers
    all_metrics = {
        "classifier": clf_comparison.get("Hybrid_Ensemble", {}),
        "regressor":  reg_comparison.get("Hybrid_Ensemble", {}),
        "warning_lead_time": ew,
        "model_comparison": {
            "classification": {
                k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"}
                for k, v in clf_comparison.items()
            },
            "regression": reg_comparison,
        },
        "ensemble_config": {
            "clf_model1": clf_name1, "clf_model2": clf_name2,
            "clf_w1": w1_clf, "clf_w2": w2_clf, "clf_threshold": clf_threshold,
            "reg_model1": reg_name1, "reg_model2": reg_name2,
            "reg_w1": w1_reg, "reg_w2": w2_reg,
        },
    }
    MODEL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"  Full metrics saved: {MODEL_METRICS_PATH}")

    # ------------------------------------------------------------------
    # Final summary report
    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print("FINAL REPORT — HYBRID ENSEMBLE TRAINING COMPLETE")
    print("=" * 80)
    print(f"\n  Training time:  {elapsed:.0f} seconds")
    print(f"\n  Models tested:")
    for name, _, _ in clf_candidates:
        print(f"    - {name}")

    print(f"\n  Regression ensemble:  {reg_name1} (w={w1_reg:.1f}) + {reg_name2} (w={w2_reg:.1f})")
    print(f"  Classification ensemble: {clf_name1} (w={w1_clf:.1f}) + {clf_name2} (w={w2_clf:.1f})")
    print(f"  Classification threshold: {clf_threshold:.2f}")

    ens_r = reg_comparison["Hybrid_Ensemble"]
    ens_c = clf_comparison["Hybrid_Ensemble"]
    print(f"\n  Ensemble test MAE:   {ens_r['mae']:.4f} GSM")
    print(f"  Ensemble test RMSE:  {ens_r['rmse']:.4f} GSM")
    print(f"  Ensemble test R²:    {ens_r['r2']:.4f}")
    print(f"\n  Ensemble test ROC-AUC:  {ens_c['roc_auc']:.4f}")
    print(f"  Ensemble test PR-AUC:   {ens_c['pr_auc']:.4f}")
    print(f"  Ensemble test F1:       {ens_c['f1']:.4f}")
    print(f"  Ensemble test Recall:   {ens_c['recall']:.4f}")
    print(f"  Ensemble test Precision:{ens_c['precision']:.4f}")

    print(f"\n  Leakage check: PASSED")
    print(f"\n  Saved files:")
    print(f"    {ENSEMBLE_CLF_PATH}")
    print(f"    {ENSEMBLE_REG_PATH}")
    print(f"    {ENSEMBLE_CONFIG_PATH}")
    print(f"    {CLF_THRESHOLD_PATH}")
    print(f"    {FEATURE_COLS_PATH}")
    print(f"    {MODEL_METRICS_PATH}")
    print(f"\n  To run predictions (no code changes needed):")
    print(f"    from ml.predictor import load_models, predict_state")
    print("=" * 80)


if __name__ == "__main__":
    main()
