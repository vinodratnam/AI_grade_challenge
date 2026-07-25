"""
PaperGrade AI -- Intelligence Demo Script (Phase 2.1).

Automatically selects a test transition that contains a meaningful HIGH RISK
event, then runs the full intelligence pipeline and prints a console report.

Phase 2.1 changes:
- Shows forecast_consistency and operator_message.
- Predicted deviation now correctly compared against FUTURE setpoint.
- Historical results show unique transitions (no duplicates).

ALL output values come from the trained models and real data.
Nothing is hardcoded.

Run from project root:
    python scripts/demo_intelligence.py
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
    CLASSIFIER_PATH,
    FEATURE_COLS_PATH,
    ML_FEATURES_PATH,
    OFFSPEC_THRESHOLD_PCT,
    REGRESSOR_PATH,
    RISK_WARNING_MAX,
    SCALER_PATH,
)
from ml.prepare_features import FEATURE_COLS, split_by_transition
from ml.predictor import load_models, predict_state
from intelligence.correlation import correlations_with_future_target
from intelligence.impact_analysis import analyze_current_state
from intelligence.historical_retrieval import HistoricalRetriever, build_retriever


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEP = "=" * 58
DIV = "-" * 58


def _find_demo_transition(test_df: pd.DataFrame, clf) -> tuple[int, int]:
    """
    Select a test transition with a meaningful HIGH RISK event.
    Returns: (transition_id, demo_minute)
    Prefers transitions with actual off-spec (basis_weight_deviation_pct > 2.5%)
    and a HIGH RISK warning preceding it.
    """
    test_df = test_df.copy()
    test_df["risk_prob"] = clf.predict_proba(test_df[FEATURE_COLS].values)[:, 1]

    # Focus on transitions with actual violations
    actually_offspec_tids = set(
        test_df[test_df["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        ["transition_id"].unique()
    )

    risky = (
        test_df[test_df["transition_id"].isin(actually_offspec_tids)]
        .groupby("transition_id")["risk_prob"]
        .max()
        .sort_values(ascending=False)
    )

    for tid in risky.index[:15]:
        grp = test_df[test_df["transition_id"] == tid].sort_values("minute")
        # Find first actual off-spec minute
        actual_os = grp[grp["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
        if actual_os.empty:
            continue
        first_os_min = int(actual_os["minute"].min())
        # Find first HIGH RISK warning before the violation
        high_risk_before = grp[
            (grp["risk_prob"] >= RISK_WARNING_MAX) & (grp["minute"] < first_os_min)
        ]
        if high_risk_before.empty:
            continue
        # Demo at the first HIGH RISK minute (showing the advance warning)
        demo_minute = int(high_risk_before["minute"].min())
        return int(tid), demo_minute

    # Fallback: any transition with highest risk
    if len(risky) > 0:
        tid = int(risky.index[0])
        grp = test_df[test_df["transition_id"] == tid].sort_values("minute")
        best_min = int(grp.loc[grp["risk_prob"].idxmax(), "minute"])
        return tid, best_min

    # Last resort
    tid = int(test_df["transition_id"].iloc[0])
    return tid, 20


def _sim_pct(score: float) -> str:
    return f"{score * 100:.0f}%"


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def main() -> None:
    # ------------------------------------------------------------------ #
    # 0. Load models                                                       #
    # ------------------------------------------------------------------ #
    if not CLASSIFIER_PATH.exists():
        print("ERROR: Models not trained. Run:")
        print("  python -m ml.train_classifier")
        print("  python -m ml.train_regressor")
        sys.exit(1)

    clf, reg, feature_cols = load_models()

    if not ML_FEATURES_PATH.exists():
        print("ERROR: ML features not found. Run: python -m ml.prepare_features")
        sys.exit(1)

    df = pd.read_csv(ML_FEATURES_PATH)
    train_df, test_df = split_by_transition(df)

    # ------------------------------------------------------------------ #
    # 1. Build (or load) the historical retriever                          #
    # ------------------------------------------------------------------ #
    if SCALER_PATH.exists():
        retriever = HistoricalRetriever.load(SCALER_PATH)
    else:
        retriever = build_retriever(train_df)
        retriever.save(SCALER_PATH)

    # ------------------------------------------------------------------ #
    # 2. Select demo transition                                            #
    # ------------------------------------------------------------------ #
    demo_tid, demo_minute = _find_demo_transition(test_df, clf)
    grp = test_df[
        (test_df["transition_id"] == demo_tid) & (test_df["minute"] == demo_minute)
    ]
    if grp.empty:
        grp = test_df[test_df["transition_id"] == demo_tid].sort_values("minute")
        demo_minute = int(grp.iloc[len(grp) // 2]["minute"])
        grp = grp[grp["minute"] == demo_minute]

    row = grp.iloc[0]

    # Find actual first offspec minute for this transition (for display)
    grp_all = test_df[test_df["transition_id"] == demo_tid].sort_values("minute")
    actual_os = grp_all[grp_all["basis_weight_deviation_pct"].abs() > OFFSPEC_THRESHOLD_PCT]
    first_offspec_min = int(actual_os["minute"].min()) if not actual_os.empty else None
    advance_minutes = (first_offspec_min - demo_minute) if first_offspec_min is not None else None

    # ------------------------------------------------------------------ #
    # 3. Run predictions                                                   #
    # ------------------------------------------------------------------ #
    pred = predict_state(row.to_dict(), clf, reg, feature_cols)

    # ------------------------------------------------------------------ #
    # 4. Impact analysis                                                   #
    # ------------------------------------------------------------------ #
    impacts = analyze_current_state(row.to_dict(), clf, top_n=5)

    # ------------------------------------------------------------------ #
    # 5. Historical retrieval (unique transitions)                          #
    # ------------------------------------------------------------------ #
    similar = retriever.retrieve(
        row.to_dict(),
        current_transition_id=demo_tid,
        prefer_successful=False,
        n=5,
    )
    best_success = similar[similar["transition_success"] == True]
    best_match = best_success.iloc[0] if not best_success.empty else similar.iloc[0]

    # Verify unique transition IDs in results
    unique_tids = similar["transition_id"].nunique()

    # ------------------------------------------------------------------ #
    # 6. Correlations (using training data)                                #
    # ------------------------------------------------------------------ #
    top_future_corr = correlations_with_future_target(train_df, n=5)

    # ------------------------------------------------------------------ #
    # 7. Print demo report                                                 #
    # ------------------------------------------------------------------ #
    print()
    print(SEP)
    print("  PAPERGRADE AI -- INTELLIGENCE DEMO  (Phase 2.1)")
    print(SEP)

    print()
    print(f"  Transition ID :  #{demo_tid}")
    print(f"  Grade change  :  {pred['from_grade']}  -->  {pred['to_grade']}")
    print(f"  Current minute:  {demo_minute}")
    print(f"  Disturbance   :  {row.get('disturbance_type', 'N/A')}")
    outcome = "Successful" if row.get("transition_success") else "Failed"
    print(f"  Actual outcome:  {outcome} (historical label)")
    if first_offspec_min is not None:
        print(f"  First actual off-spec: minute {first_offspec_min}")
        if advance_minutes is not None and advance_minutes > 0:
            print(f"  [ADVANCE WARNING: {advance_minutes} min before violation]")

    print()
    print(DIV)
    print("  CURRENT STATE")
    print(DIV)
    print(f"  Basis Weight  :  {pred['current_basis_weight']:.2f} GSM")
    print(f"  Setpoint now  :  {pred['current_setpoint']:.2f} GSM")
    dev_now = pred.get("current_deviation_pct", 0) or 0
    print(f"  Current dev   :  {dev_now:+.2f}%")

    print()
    print(DIV)
    print("  3-MINUTE FORECAST")
    print(DIV)
    print(f"  Future setpoint : {pred['future_setpoint']:.2f} GSM  (at minute {demo_minute + 3})")
    print(f"  Spec limits     : {pred['lower_spec_limit']:.2f} -- {pred['upper_spec_limit']:.2f} GSM")
    print(f"  Predicted BW    : {pred['predicted_basis_weight_3m']:.2f} GSM")
    pred_dev = pred["predicted_deviation_pct"]
    pred_dev_str = f"{pred_dev:+.2f}%" if pred_dev is not None else "N/A"
    spec_ok = pred_dev is not None and abs(pred_dev) <= OFFSPEC_THRESHOLD_PCT
    spec_note = "[within spec]" if spec_ok else "[OUTSIDE SPEC]"
    print(f"  Predicted dev   : {pred_dev_str}  {spec_note}")
    print(f"  Risk prob       : {pred['risk_probability']*100:.1f}%")
    print(f"  Risk level      : *** {pred['risk_level']} ***")

    print()
    print(DIV)
    print("  FORECAST CONSISTENCY")
    print(DIV)
    print(f"  Status:   {pred['forecast_consistency']}")
    # Word-wrap the operator message
    msg = pred["operator_message"]
    while len(msg) > 55:
        idx = msg.rfind(" ", 0, 55)
        if idx < 0:
            idx = 55
        print(f"  {msg[:idx]}")
        msg = msg[idx+1:]
    print(f"  {msg}")

    print()
    print(DIV)
    print("  TOP RISK CONTRIBUTORS")
    print(DIV)
    for i, item in enumerate(impacts, 1):
        val_str = f"{item['current_value']:.3f}" if item["current_value"] is not None else "N/A"
        print(
            f"  {i}. {item['label']:<35s}  [{item['impact']:<6s}]  "
            f"val={val_str}  ({item['direction']})"
        )

    print()
    print(DIV)
    print(f"  HISTORICAL EVIDENCE  (top {len(similar)} UNIQUE similar transitions)")
    print(DIV)
    print(f"  Unique transition IDs in results: {unique_tids}")
    for _, r in similar.iterrows():
        s_lbl = "[OK]" if r.get("transition_success") else "[!!]"
        stab = r.get("stabilization_time", -1)
        stab_str = f"{int(stab)} min" if stab is not None and int(stab) >= 0 else "N/A"
        print(
            f"  Transition #{int(r['transition_id']):3d}  "
            f"({r['from_grade']} --> {r['to_grade']})  "
            f"Sim: {_sim_pct(r['similarity_score'])}  "
            f"{s_lbl}  Stab: {stab_str}  "
            f"dev: {r['basis_weight_deviation_pct']:+.2f}%"
        )

    print()
    print("  Best successful match:")
    if not best_success.empty:
        bm = best_match
        stab_bm = int(bm["stabilization_time"])
        stab_bm_str = f"min {stab_bm}" if stab_bm >= 0 else "N/A"
        print(
            f"    Transition #{int(bm['transition_id'])}  "
            f"({bm['from_grade']} --> {bm['to_grade']})  "
            f"Similarity: {_sim_pct(bm['similarity_score'])}  "
            f"Stabilized: {stab_bm_str}"
        )
    else:
        print("    No successful match found in top results.")

    print()
    print(DIV)
    print("  CORRELATION INTELLIGENCE (training set)")
    print(DIV)
    print("  Variables most associated with future BW deviation:")
    for _, cr in top_future_corr.head(4).iterrows():
        print(
            f"    {cr['label']:<35s}  "
            f"r={cr['pearson_r']:+.3f}  [{cr['strength']}]"
        )

    print()
    print(SEP)
    print("  END -- all values from real trained models, no hardcoding")
    print(SEP)
    print()


if __name__ == "__main__":
    main()
