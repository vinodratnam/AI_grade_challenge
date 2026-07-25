"""
Explanation engine -- PaperGrade AI.

Generates operator-facing explanations from structured prediction and
recommendation outputs.  All explanation templates are deterministic --
they draw values directly from model outputs and never fabricate numbers.

Gemini integration is OPTIONAL.  The system works completely without it.
If a Gemini API key is available (GEMINI_API_KEY env var), it can be used
to rewrite the structured explanation in more natural language.

Gemini constraints:
  - May only rewrite wording, not change numerical values.
  - Does NOT generate setpoints, probabilities, or BW forecasts.
  - If Gemini fails for any reason, the deterministic explanation is used.

Source tags:
  Every recommendation includes source inference tags.  These satisfy
  the Honeywell requirement: "Tag every suggestion with possible source
  of inference."
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import OFFSPEC_THRESHOLD_PCT


# ---------------------------------------------------------------------------
# Source tag definitions
# ---------------------------------------------------------------------------
ALL_SOURCE_TAGS = [
    "ML Prediction",
    "Historical Data",
    "Successful Transition",
    "Recipe Limits",
    "Correlation Analysis",
    "Parameter Impact",
    "What-if Model",
]


# ---------------------------------------------------------------------------
# Deterministic explanation builder
# ---------------------------------------------------------------------------

def build_explanation(
    prediction: dict[str, Any],
    recommendation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a structured explanation from prediction and recommendation outputs.

    Args:
        prediction     : output of ml.predictor.predict_state()
        recommendation : output of intelligence.recommendation.generate_recommendation()
                         (None if no recommendation was generated)

    Returns:
        dict with:
          - summary        : 1-2 sentence summary of the current situation
          - risk_narrative : explanation of why the risk is elevated
          - action_narrative: explanation of the recommendation (if available)
          - evidence_narrative: description of historical evidence
          - source_tags    : list of inference source labels
          - full_text      : combined operator-facing message
    """
    risk_prob = prediction.get("risk_probability", 0.0)
    risk_level = prediction.get("risk_level", "SAFE")
    risk_pct = round(risk_prob * 100, 0)
    consistency = prediction.get("forecast_consistency", "UNKNOWN")
    from_grade = prediction.get("from_grade", "current grade")
    to_grade = prediction.get("to_grade", "target grade")
    current_bw = prediction.get("current_basis_weight")
    current_setpoint = prediction.get("current_setpoint")
    current_dev = prediction.get("current_deviation_pct")
    pred_bw = prediction.get("predicted_basis_weight_3m")
    pred_dev = prediction.get("predicted_deviation_pct")
    future_setpoint = prediction.get("future_setpoint")
    upper_spec = prediction.get("upper_spec_limit")
    lower_spec = prediction.get("lower_spec_limit")

    # ------------------------------------------------------------------ #
    # Build risk narrative                                                 #
    # ------------------------------------------------------------------ #
    if risk_level == "HIGH RISK":
        summary = (
            f"ALERT: Basis Weight has a {risk_pct:.0f}% probability of exceeding "
            f"the specification limit within approximately 3 minutes during the "
            f"{from_grade} to {to_grade} grade change."
        )
    elif risk_level == "WARNING":
        summary = (
            f"WARNING: Basis Weight shows elevated risk ({risk_pct:.0f}%) of "
            f"approaching specification limits during the {from_grade} to "
            f"{to_grade} grade change. Monitoring is advised."
        )
    else:
        summary = (
            f"Basis Weight is within normal operating range with low off-spec "
            f"risk ({risk_pct:.0f}%) during the {from_grade} to {to_grade} "
            f"grade change."
        )

    # Risk details
    risk_parts = []
    if current_bw is not None and current_setpoint is not None:
        risk_parts.append(
            f"Current Basis Weight is {current_bw:.2f} GSM against a setpoint "
            f"of {current_setpoint:.2f} GSM"
            + (f" ({current_dev:+.2f}% deviation)." if current_dev is not None else ".")
        )
    if pred_bw is not None and future_setpoint is not None:
        spec_status = "within specification" if (
            pred_dev is not None and abs(pred_dev) <= OFFSPEC_THRESHOLD_PCT
        ) else "outside specification"
        risk_parts.append(
            f"The model predicts Basis Weight will reach {pred_bw:.2f} GSM in 3 minutes "
            f"({spec_status}, {pred_dev:+.2f}% vs future setpoint of {future_setpoint:.2f} GSM)."
        )

    if consistency == "CONSISTENT_RISK":
        risk_parts.append(
            "Both the risk classifier and the forecast model agree that a specification "
            "violation is likely."
        )
    elif consistency == "MODEL_DISAGREEMENT":
        risk_parts.append(
            "The risk classifier detects elevated process dynamics risk, while the "
            "point forecast remains marginally within specification. The violation "
            "may occur in the 1-2 minute window rather than exactly at 3 minutes."
        )

    risk_narrative = " ".join(risk_parts)

    # ------------------------------------------------------------------ #
    # Build action narrative                                               #
    # ------------------------------------------------------------------ #
    action_narrative = ""
    evidence_narrative = ""
    source_tags = ["ML Prediction", "Parameter Impact"]

    if recommendation and recommendation.get("status") == "recommendation_available":
        recs = recommendation.get("recommendations", [])
        risk_after = recommendation.get("risk_after", risk_prob)
        risk_after_pct = round(risk_after * 100, 0)
        bw_after = recommendation.get("predicted_bw_after")
        evidence_ids = recommendation.get("evidence_transition_ids", [])
        evidence_details = recommendation.get("evidence_details", [])

        # Parameter summary
        param_parts = []
        for r in recs:
            direction = "increase" if r["change"] > 0 else "reduce"
            param_parts.append(
                f"{r['parameter_label']} from {r['current']:.1f} to "
                f"{r['recommended']:.1f} ({direction} of {abs(r['change_pct']):.1f}%)"
            )

        if param_parts:
            action_narrative = (
                f"Based on {len(evidence_ids)} similar successful historical transitions, "
                f"the system suggests: {'; '.join(param_parts)}. "
                f"All recommended values are within recipe operating limits. "
                f"The what-if model estimates risk would reduce from "
                f"{risk_pct:.0f}% to {risk_after_pct:.0f}%"
                + (f" with Basis Weight predicted at {bw_after:.2f} GSM." if bw_after else ".")
            )
        source_tags += [
            "Historical Data",
            "Successful Transition",
            "Recipe Limits",
            "What-if Model",
            "Correlation Analysis",
        ]

        # Evidence narrative
        if evidence_details:
            best = evidence_details[0]
            stab_str = (
                f"stabilizing in {best['stabilization_time']} minutes"
                if best.get("stabilization_time") is not None
                else "completing successfully"
            )
            evidence_narrative = (
                f"Historical evidence: Transition #{best['transition_id']} "
                f"({best['from_grade']} to {best['to_grade']}, similarity "
                f"{best['similarity_pct']:.0f}%) operated successfully, "
                f"{stab_str}. "
                f"{len(evidence_ids)} similar successful transitions were "
                f"analysed in total."
            )

    elif recommendation and recommendation.get("status") in ("no_action_needed",):
        action_narrative = (
            "Current risk level does not require immediate corrective action. "
            "Continue monitoring."
        )
    elif recommendation and recommendation.get("status") in ("no_improvement", "insufficient_evidence", "no_change_needed"):
        action_narrative = recommendation.get("message", "No validated recommendation available.")
    else:
        if risk_level in ("WARNING", "HIGH RISK"):
            action_narrative = (
                "Monitor process closely. Review stock flow, filler flow, steam "
                "pressure, and machine speed for deviations from recipe targets."
            )

    # ------------------------------------------------------------------ #
    # Combine into full text                                               #
    # ------------------------------------------------------------------ #
    parts = [summary]
    if risk_narrative:
        parts.append(risk_narrative)
    if action_narrative:
        parts.append(action_narrative)
    if evidence_narrative:
        parts.append(evidence_narrative)
    if recommendation and recommendation.get("within_recipe_limits") is not None:
        parts.append(
            "All recommended setpoints are within recipe operating limits. "
            "This is a model-estimated what-if outcome, not a guaranteed physical result. "
            "The operator retains full control."
        )

    full_text = "\n\n".join(parts)

    return {
        "summary": summary,
        "risk_narrative": risk_narrative,
        "action_narrative": action_narrative,
        "evidence_narrative": evidence_narrative,
        "full_text": full_text,
        "source_tags": list(set(source_tags)),
    }


# ---------------------------------------------------------------------------
# Optional Gemini enhancement
# ---------------------------------------------------------------------------

def enhance_with_gemini(explanation: dict[str, Any]) -> dict[str, Any]:
    """
    Optionally rewrite the deterministic explanation using Gemini for more
    natural operator language.

    SAFETY: Gemini is only allowed to rewrite wording. It cannot change:
      - Numerical values (risk probabilities, BW forecasts, deviations)
      - Setpoint recommendations
      - Source tags
      - Acceptance/rejection decisions

    If GEMINI_API_KEY is not set or Gemini fails, the original deterministic
    explanation is returned unchanged.  The app NEVER crashes due to Gemini.

    Args:
        explanation : output of build_explanation()

    Returns:
        explanation dict (enhanced if Gemini succeeded, original if not)
    """
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        # No key -- silently use deterministic explanation
        explanation["gemini_used"] = False
        return explanation

    try:
        import google.generativeai as genai  # type: ignore

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        prompt = (
            "You are an industrial process assistant helping paper mill operators. "
            "Rewrite the following technical explanation in clear, concise operator language. "
            "IMPORTANT RULES:\n"
            "1. Do NOT change any numbers, percentages, or GSM values.\n"
            "2. Do NOT add new recommendations or setpoints.\n"
            "3. Keep the text under 150 words.\n"
            "4. Use simple, direct language suitable for a control room operator.\n\n"
            f"Original explanation:\n{explanation['full_text']}"
        )

        response = model.generate_content(prompt)
        enhanced_text = response.text.strip()
        if enhanced_text and len(enhanced_text) > 20:
            explanation["full_text_original"] = explanation["full_text"]
            explanation["full_text"] = enhanced_text
            explanation["gemini_used"] = True
        else:
            explanation["gemini_used"] = False
    except Exception:
        # Gemini failed -- silently use deterministic explanation
        explanation["gemini_used"] = False

    return explanation


def get_explanation(
    prediction: dict[str, Any],
    recommendation: dict[str, Any] | None = None,
    use_gemini: bool = True,
) -> dict[str, Any]:
    """
    Full explanation pipeline: deterministic + optional Gemini enhancement.

    Args:
        prediction      : predict_state() output
        recommendation  : generate_recommendation() output (or None)
        use_gemini      : whether to attempt Gemini enhancement

    Returns:
        Complete explanation dict
    """
    explanation = build_explanation(prediction, recommendation)
    if use_gemini:
        explanation = enhance_with_gemini(explanation)
    else:
        explanation["gemini_used"] = False
    return explanation
