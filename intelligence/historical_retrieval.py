"""
Historical transition retrieval — PaperGrade AI.

Given a current process state, finds similar historical operating states
using NearestNeighbors on scaled features.  Searches ONLY the training
(historical) pool — never the current transition or test transitions.

Key design decisions:
- StandardScaler on a curated set of search features
- NearestNeighbors with Euclidean distance (sklearn, no vector DB)
- Explicit leakage guards: current transition_id is always excluded
- Similarity score: 1 / (1 + distance), so 1.0 = identical
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import (
    ML_FEATURES_PATH,
    RANDOM_SEED,
    RETRIEVAL_N_NEIGHBORS,
    SCALER_PATH,
)
from ml.prepare_features import FEATURE_COLS, split_by_transition


# ---------------------------------------------------------------------------
# Feature subset for retrieval similarity
# We use a curated subset focused on controllable process state rather than
# all 33 features, so similarity is human-interpretable.
# ---------------------------------------------------------------------------

RETRIEVAL_FEATURES = [
    # Current process state
    "basis_weight",
    "basis_weight_setpoint",
    "bw_error_pct",
    "stock_flow",
    "filler_flow",
    "steam_pressure",
    "machine_speed",
    "moisture",
    # Error-relative (expose deviations from target)
    "stock_flow_error_pct",
    "filler_flow_error_pct",
    "steam_pressure_error_pct",
    "machine_speed_error_pct",
    # Trends (dynamics matter for similarity)
    "basis_weight_trend_3m",
    "stock_flow_trend_3m",
    "machine_speed_trend_3m",
    # Transition progress
    "minute",
    "progress",
]


class HistoricalRetriever:
    """
    Nearest-neighbor retrieval over the historical (training) transition pool.
    Fit once on training data; query at inference time.
    """

    def __init__(self, n_neighbors: int = RETRIEVAL_N_NEIGHBORS):
        self.n_neighbors = n_neighbors
        self.scaler = StandardScaler()
        self.nn = NearestNeighbors(metric="euclidean", algorithm="ball_tree")
        self._train_df: pd.DataFrame | None = None
        self._retrieval_cols: list[str] = []
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "HistoricalRetriever":
        """Fit the scaler and NearestNeighbors on the training data."""
        # Use only retrieval features that exist in the dataframe
        cols = [c for c in RETRIEVAL_FEATURES if c in train_df.columns]
        self._retrieval_cols = cols
        self._train_df = train_df.reset_index(drop=True)

        X = train_df[cols].values
        X_scaled = self.scaler.fit_transform(X)
        self.nn.fit(X_scaled)
        self._fitted = True
        return self

    def retrieve(
        self,
        query_row: dict[str, Any] | pd.Series,
        current_transition_id: int | None = None,
        prefer_successful: bool = False,
        n: int | None = None,
    ) -> pd.DataFrame:
        """
        Find the n most similar historical states to the query row.

        Args:
            query_row              : current process state dict or Series
            current_transition_id  : exclude this transition from results
            prefer_successful      : if True, filter candidates to prefer
                                     successful transitions (for recommendations)
            n                      : override default n_neighbors

        Returns:
            DataFrame of top-n similar historical rows with similarity scores
        """
        if not self._fitted:
            raise RuntimeError("HistoricalRetriever.fit() must be called first.")

        n = n or self.n_neighbors
        if isinstance(query_row, pd.Series):
            q = query_row.to_dict()
        else:
            q = dict(query_row)

        q_vec = np.array([[q.get(c, 0.0) for c in self._retrieval_cols]])
        q_scaled = self.scaler.transform(q_vec)

        # Request more neighbors to allow filtering
        k_request = min(max(n * 6, 30), len(self._train_df))
        distances, indices = self.nn.kneighbors(q_scaled, n_neighbors=k_request)
        distances = distances[0]
        indices = indices[0]

        candidates = self._train_df.iloc[indices].copy()
        candidates["_distance"] = distances
        candidates["similarity_score"] = 1.0 / (1.0 + distances)

        # Leakage guard: exclude the current transition
        if current_transition_id is not None:
            candidates = candidates[
                candidates["transition_id"] != current_transition_id
            ]

        # ------------------------------------------------------------------
        # Deduplicate: keep ONE representative row per unique transition_id.
        # This prevents the same historical transition from dominating the
        # top-N results (e.g., showing Transition #470 three times).
        # Keep the row with the highest similarity score for each transition.
        # ------------------------------------------------------------------
        candidates = (
            candidates
            .sort_values("similarity_score", ascending=False)
            .drop_duplicates(subset=["transition_id"], keep="first")
        )

        if prefer_successful and "transition_success" in candidates.columns:
            success_candidates = candidates[candidates["transition_success"] == True]
            if len(success_candidates) >= n:
                candidates = success_candidates

        result = candidates.head(n)

        # Return useful output columns
        output_cols = [
            "transition_id", "from_grade", "to_grade", "minute",
            "similarity_score",
            "transition_success", "stabilization_time",
            "basis_weight", "basis_weight_deviation_pct",
            "basis_weight_setpoint",
            "stock_flow", "filler_flow", "steam_pressure", "machine_speed",
        ]
        available = [c for c in output_cols if c in result.columns]
        return result[available].reset_index(drop=True)


    def save(self, path: Path) -> None:
        """Persist the fitted retriever to disk."""
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "HistoricalRetriever":
        """Load a persisted retriever from disk with robust unpickling fallback."""
        import sys
        main_mod = sys.modules.get("__main__")
        if main_mod and not hasattr(main_mod, "HistoricalRetriever"):
            setattr(main_mod, "HistoricalRetriever", HistoricalRetriever)
        try:
            return joblib.load(path)
        except Exception:
            # Re-fit and save if legacy pickle unpickling fails
            from app.config import ML_FEATURES_PATH, RETRIEVAL_N_NEIGHBORS
            from ml.prepare_features import split_by_transition
            df = pd.read_csv(ML_FEATURES_PATH)
            train_df, _ = split_by_transition(df)
            retriever = HistoricalRetriever(n_neighbors=RETRIEVAL_N_NEIGHBORS)
            retriever.fit(train_df)
            retriever.save(path)
            return retriever


# ---------------------------------------------------------------------------
# Convenience build function
# ---------------------------------------------------------------------------

def build_retriever(train_df: pd.DataFrame) -> HistoricalRetriever:
    """Fit and return a HistoricalRetriever on training data."""
    retriever = HistoricalRetriever(n_neighbors=RETRIEVAL_N_NEIGHBORS)
    retriever.fit(train_df)
    return retriever


def run_leakage_check(
    retriever: HistoricalRetriever,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    n_samples: int = 20,
) -> bool:
    """
    Verify that retrieved historical rows do NOT belong to the same
    transition as the query.

    Samples `n_samples` rows from the test set and checks that all
    retrieved results come from training transition IDs only.
    """
    sample_rows = test_df.sample(min(n_samples, len(test_df)), random_state=RANDOM_SEED)
    train_tids = set(train_df["transition_id"].unique())
    violation_found = False

    for _, row in sample_rows.iterrows():
        tid = int(row["transition_id"])
        results = retriever.retrieve(row, current_transition_id=tid)
        retrieved_tids = set(results["transition_id"].unique())
        # Check: all retrieved must be from training set
        if not retrieved_tids.issubset(train_tids):
            violation_found = True
            print(f"  LEAKAGE VIOLATION: query tid={tid}, retrieved={retrieved_tids - train_tids}")
        # Check: retrieved must not include the query's own transition
        if tid in retrieved_tids:
            violation_found = True
            print(f"  SELF-LEAKAGE: query tid={tid} found in results!")

    if not violation_found:
        print("Historical retrieval leakage check: PASSED")
    return not violation_found


# ---------------------------------------------------------------------------
# Main (build and save retriever)
# ---------------------------------------------------------------------------

def main() -> None:
    print("PaperGrade AI — Historical Retrieval Setup")
    print("=" * 60)

    if not ML_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"ML features not found at {ML_FEATURES_PATH}. "
            "Run: python -m ml.prepare_features"
        )

    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)
    print(f"Training pool: {train_df['transition_id'].nunique()} transitions | {len(train_df):,} rows")

    retriever = build_retriever(train_df)
    print(f"HistoricalRetriever fitted on {len(retriever._train_df):,} rows")
    print(f"Retrieval features ({len(retriever._retrieval_cols)}): {retriever._retrieval_cols[:5]} ...")

    # Leakage check
    print("\nRunning leakage check on test samples...")
    passed = run_leakage_check(retriever, test_df, train_df)

    # Save retriever
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    retriever.save(SCALER_PATH)
    print(f"\nRetriever saved: {SCALER_PATH}")

    # Demo query
    print("\n--- Sample Retrieval (first row of test set) ---")
    sample = test_df.iloc[0]
    results = retriever.retrieve(
        sample,
        current_transition_id=int(sample["transition_id"]),
    )
    print(results[["transition_id", "from_grade", "to_grade", "similarity_score",
                   "transition_success", "stabilization_time",
                   "basis_weight", "basis_weight_deviation_pct"]].to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
