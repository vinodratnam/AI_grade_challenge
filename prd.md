# PaperGrade AI

## Intelligent Grade Change Intelligence for Paper Manufacturing

**Hackathon:** Honeywell Campus Hackathon
**Challenge:** Grade Change Intelligence in Paper Making Process
**Project Type:** AI/ML Decision-Support Prototype
**Version:** 1.0

---

# 1. Product Overview

PaperGrade AI is an intelligent decision-support system designed to assist operators during automatic grade changes in paper manufacturing.

During a grade transition, several process variables change simultaneously, including:

* Stock Flow
* Filler Flow
* Dryer Steam Pressure
* Machine Speed
* Moisture
* Ash
* Caliper
* Basis Weight

These variables interact dynamically and may cause the main quality variable, **Basis Weight**, to deviate from its target.

The system should predict whether Basis Weight is likely to exceed the allowed specification limit of **±2.5% from its setpoint before the deviation occurs**.

When risk is detected, the system should:

1. Predict the upcoming deviation.
2. Identify the parameters contributing most strongly to the risk.
3. Find relevant correlations between process variables.
4. Compare the current transition with historical successful and failed grade changes.
5. Recommend safer operating setpoints.
6. Estimate the future trajectory if no corrective action is taken.
7. Explain why the recommendation was generated.
8. Allow the operator to Accept or Reject the recommendation.
9. Record operator feedback.

The project is a hackathon prototype and NOT a replacement for Honeywell QCS, DCS, or MD-MPC.

It acts as an **intelligence/advisory layer above the existing control system**.

---

# 2. Problem Statement

Paper grade changes are high-loss events.

Even when automatic grade-change control is available, process variables can temporarily move outside ideal operating conditions while the machine transitions from one recipe to another.

This can cause:

* Off-spec paper
* Broke/cull material
* Longer stabilization time
* Production losses
* Increased operator workload

Existing automation executes predefined targets and trajectories effectively, but historical process knowledge can be further utilized to provide predictive and context-aware guidance.

PaperGrade AI addresses this gap.

---

# 3. Primary Objective

Predict whether Basis Weight will deviate by more than:

**±2.5% from the Basis Weight setpoint**

during a paper grade transition.

The system should attempt to detect this risk several minutes before the actual violation.

Example:

Current Basis Weight Setpoint:

100 GSM

Allowed range:

97.5 – 102.5 GSM

If the model predicts:

103.1 GSM in approximately 3 minutes

the system should raise:

HIGH RISK — BASIS WEIGHT MAY EXCEED SPECIFICATION

The system must then explain the likely contributors and recommend corrective setpoints.

---

# 4. Core User

Primary user:

Paper Machine Operator / Process Engineer

The user should not need ML knowledge.

The dashboard must convert model outputs into understandable operational guidance.

Instead of showing:

"Model output = 0.87"

show:

"87% risk of Basis Weight exceeding the upper specification limit within approximately 3 minutes."

---

# 5. Core Product Workflow

Historical Grade Change Data
↓
Data Validation & Preprocessing
↓
Feature Engineering
↓
Risk Prediction
↓
Future Basis Weight Prediction
↓
Correlation / Impact Analysis
↓
Historical Transition Retrieval
↓
Corrective Setpoint Recommendation
↓
Recommendation Explanation
↓
Streamlit Operator Dashboard
↓
Accept / Reject Feedback
↓
Feedback Storage

---

# 6. MVP Scope

The hackathon MVP must demonstrate the complete intelligence loop rather than industrial-scale control integration.

The MVP should include:

### Module 1 — Synthetic Historical Dataset

Create realistic simulated historical paper grade-change records.

The dataset should contain both:

* Successful transitions
* Failed / off-spec transitions

The synthetic data must contain meaningful relationships between process parameters so that ML models can learn useful patterns.

---

### Module 2 — Risk Prediction

Predict whether Basis Weight is likely to exceed ±2.5% of its setpoint within a future prediction horizon.

Initial prediction horizon:

**3 minutes**

Classification:

* SAFE
* WARNING
* HIGH RISK

---

### Module 3 — Future Basis Weight Forecast

Estimate the expected Basis Weight after the prediction horizon.

Example:

Current: 101.2 GSM

Predicted in 3 minutes:

102.8 GSM

Specification maximum:

102.5 GSM

Therefore:

HIGH RISK

---

### Module 4 — Correlation Discovery

Analyze relationships between Basis Weight deviation and variables such as:

* Stock Flow
* Filler Flow
* Steam Pressure
* Machine Speed
* Moisture
* Ash
* Caliper

Use simple, explainable techniques such as:

* Pearson correlation
* Spearman correlation
* Feature importance

The dashboard should highlight the strongest relationships found from historical data.

---

### Module 5 — Parameter Impact / Root Cause

For a risky prediction, identify the parameters having the greatest influence.

Example:

Top contributing parameters:

1. Stock Flow
2. Machine Speed
3. Steam Pressure

The output must be understandable by an operator.

---

### Module 6 — Historical Transition Retrieval

Compare the current grade transition with similar historical transitions.

Retrieve examples where:

* Similar starting conditions existed
* Similar grade changes occurred
* Operators successfully stabilized the process

Use a simple similarity method such as normalized Euclidean distance or nearest-neighbor retrieval.

This historical evidence will support recommendations.

---

### Module 7 — Setpoint Recommendation

Recommend safer values for controllable parameters.

Initial controllable parameters:

* Stock Flow
* Filler Flow
* Steam Pressure
* Machine Speed

Recommendations must:

* Respect recipe limits
* Stay within safe operating ranges
* Prefer values associated with historically successful transitions

Example:

Current Stock Flow:
510 L/min

Recommended:
495 L/min

Reason:
Similar successful historical transitions stabilized Basis Weight faster near this operating range.

---

### Module 8 — Recommendation Source

Every recommendation must include its inference source.

Possible sources:

* Historical successful transition
* Recipe operating limit
* Model prediction
* Correlation analysis
* Combined evidence

Example:

Recommended Machine Speed: 620 m/min

Source:
Historical successful transitions + recipe limits

---

### Module 9 — Explainability

Every risk prediction should provide a short rationale.

Example:

"Basis Weight is predicted to exceed the upper specification limit within approximately 3 minutes. Increasing stock flow combined with decreasing machine speed is strongly associated with higher Basis Weight in similar historical transitions."

For the MVP, explanations should primarily be generated from deterministic templates and model outputs.

Gemini API may optionally be used to rewrite structured model evidence into more natural operator-friendly language.

The application must still work without Gemini.

---

### Module 10 — Operator Feedback

Every recommendation must provide:

ACCEPT

REJECT

When clicked, store:

* Timestamp
* Transition ID
* Predicted risk
* Recommendation
* Recommended values
* Operator decision
* Model confidence

Store feedback locally in CSV or JSON for the MVP.

---

# 7. Dataset Requirements

Because real Honeywell/customer process data is unavailable, the project will use a synthetic dataset.

The simulator should create approximately:

**300–500 grade transitions**

Each transition should contain approximately:

**40–60 time steps**

Target:

Approximately 20,000–30,000 rows.

The dataset should be reproducible using a fixed random seed.

---

# 8. Dataset Columns

Required columns:

transition_id

timestamp

minute

from_grade

to_grade

basis_weight_setpoint

basis_weight

basis_weight_deviation_pct

stock_flow

filler_flow

steam_pressure

machine_speed

moisture

ash

caliper

stock_flow_min

stock_flow_max

filler_flow_min

filler_flow_max

steam_pressure_min

steam_pressure_max

machine_speed_min

machine_speed_max

transition_success

stabilization_time

Optional useful fields:

disturbance_level

operator_action

recipe_id

---

# 9. Synthetic Data Relationships

The synthetic dataset must NOT be purely random.

It should contain understandable process relationships.

Simplified relationships for prototype purposes:

### Basis Weight

Basis Weight generally tends to:

Increase when:

* Stock flow increases
* Machine speed decreases

Decrease when:

* Stock flow decreases
* Machine speed increases

Simplified conceptual relationship:

Basis Weight ∝ Stock Flow / Machine Speed

Do not treat this equation as an exact industrial paper-machine model.

---

### Moisture

Moisture should have a relationship with:

* Steam pressure
* Machine speed

Higher steam pressure should generally reduce final moisture.

Higher machine speed may reduce drying residence time and therefore increase moisture.

---

### Ash

Ash should generally respond to:

* Filler flow

Higher filler flow should generally increase ash content.

---

### Caliper

Caliper may be influenced by:

* Basis Weight
* Moisture
* Grade recipe

---

### Transition Failures

Some transitions should intentionally contain disturbances such as:

* Excess stock flow
* Sudden speed reduction
* Incorrect filler adjustment
* Steam pressure disturbance
* Combined disturbances

These should create realistic off-spec events.

---

# 10. ML Strategy

Keep ML intentionally simple and explainable.

Preferred libraries:

* pandas
* numpy
* scikit-learn
* joblib

Optional:

* xgboost
* shap

However, avoid unnecessary dependencies if scikit-learn provides sufficient performance.

---

# 11. Models

Two model outputs are preferred.

### Model A — Risk Classifier

Predict:

Will Basis Weight exceed ±2.5% within the next 3 minutes?

Target:

future_offspec

Values:

0 = Safe

1 = Off-spec risk

Possible algorithms:

RandomForestClassifier

or

GradientBoostingClassifier

---

### Model B — Basis Weight Forecast

Predict Basis Weight approximately 3 minutes into the future.

Possible algorithm:

RandomForestRegressor

or

GradientBoostingRegressor

The exact model should be selected based on validation performance and simplicity.

---

# 12. Prevent Data Leakage

This is important.

Rows belonging to the same transition must NOT be split between training and testing randomly.

Split data using:

transition_id

so entire transitions belong either to:

* Training
* Validation/Test

This better represents prediction on unseen grade transitions.

---

# 13. Evaluation Metrics

Classification:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Because missing an upcoming off-spec event is important, emphasize:

**Recall for the off-spec class**

Regression:

* MAE
* RMSE

Also calculate:

* Average warning lead time if possible
* Number of correctly detected risky transitions

---

# 14. Recommendation Strategy

Do NOT build a complex reinforcement-learning controller.

Use an explainable historical recommendation system.

Process:

1. Detect risky current state.
2. Normalize important process variables.
3. Search historical successful transitions.
4. Find similar historical operating states.
5. Examine values associated with successful stabilization.
6. Generate candidate setpoints.
7. Clamp recommendations to recipe min/max limits.
8. Estimate whether the recommendation reduces predicted risk.
9. Present the recommendation.

This provides an understandable answer to:

"Why are you recommending this?"

Because:

"Similar historical successful transitions stabilized using these operating conditions."

---

# 15. Recommendation Safety

The application is a prototype decision-support system.

Recommendations must never be presented as automatically controlling equipment.

Use language such as:

"Suggested Setpoint"

"Recommended Operator Action"

"Decision Support Recommendation"

The dashboard must state:

"Prototype decision-support system. Recommendations require operator approval and are not automatically applied to equipment."

---

# 16. Dashboard

Framework:

**Streamlit**

The UI should look like an industrial analytics dashboard rather than a basic Streamlit tutorial.

Use:

* Wide layout
* Clean cards
* Clear typography
* Consistent spacing
* Plotly interactive charts
* Tabs where useful
* Status badges
* Minimal unnecessary text

Do not overuse animations.

---

# 17. Dashboard Pages

Use Streamlit multipage architecture.

### Page 1 — Overview

Show:

* Current transition
* From Grade → To Grade
* Current Basis Weight
* Setpoint
* Allowed ±2.5% range
* Predicted Basis Weight
* Risk probability
* SAFE / WARNING / HIGH RISK
* Estimated stabilization time

Main Basis Weight trajectory chart:

* Historical/current trajectory
* Setpoint
* Upper specification limit
* Lower specification limit
* Predicted future trajectory

---

### Page 2 — Intelligence

Show:

* Correlation matrix
* Top correlated parameters
* Feature importance
* Parameters contributing to current risk
* Parameter trend charts

Example:

Stock Flow — HIGH IMPACT

Machine Speed — HIGH IMPACT

Steam Pressure — MEDIUM IMPACT

---

### Page 3 — Recommendations

Show:

Current vs Recommended values.

Example table:

Parameter | Current | Recommended | Recipe Range | Impact

Stock Flow

Filler Flow

Steam Pressure

Machine Speed

Also show:

* Expected Basis Weight after action
* Expected risk reduction
* Historical evidence
* Recommendation rationale
* Source tags

Buttons:

ACCEPT

REJECT

---

### Page 4 — Historical Evidence

Show similar historical transitions.

Include:

* Transition ID
* Similarity score
* From/To grade
* Success/failure
* Stabilization time
* Basis Weight trajectory

Allow comparison between:

Current Transition

and

Historical Successful Transition

---

### Page 5 — Feedback

Show:

* Accepted recommendations
* Rejected recommendations
* Acceptance rate
* Feedback history

---

# 18. Risk Levels

Suggested thresholds:

SAFE:
Risk probability < 40%

WARNING:
40%–70%

HIGH RISK:

> 70%

These thresholds should be configurable rather than hardcoded throughout the project.

---

# 19. FastAPI

FastAPI will provide a lightweight service layer.

Initial endpoints:

GET /health

GET /transitions

GET /transition/{id}

POST /predict

POST /recommend

POST /feedback

For early development, ML modules should also remain callable directly from Python so Streamlit development does not depend entirely on the API being available.

---

# 20. Gemini Integration

Gemini is OPTIONAL.

Do NOT use Gemini for numerical prediction.

ML models should perform prediction.

Gemini may only convert structured evidence such as:

Risk probability

Top contributing variables

Historical matches

Recommended values

into a concise human-readable explanation.

The system must provide a deterministic fallback explanation if:

* No API key exists
* Gemini fails
* Internet is unavailable

---

# 21. Technology Stack

Frontend / Dashboard:

Streamlit

Visualization:

Plotly

Backend:

FastAPI

Language:

Python

Data:

Pandas + NumPy

Machine Learning:

Scikit-learn

Model persistence:

Joblib

Local Storage:

CSV / JSON

Optional explanation layer:

Gemini API

---

# 22. Proposed Project Structure

papergrade-ai/

```
PRD.md
README.md
requirements.txt
.env.example
.gitignore

app/
    __init__.py
    main.py
    config.py

    pages/
        1_overview.py
        2_intelligence.py
        3_recommendations.py
        4_historical_evidence.py
        5_feedback.py

    components/
        __init__.py
        cards.py
        charts.py
        styles.py

api/
    __init__.py
    main.py
    schemas.py

data/
    raw/
        grade_transitions.csv

    processed/

    feedback/
        operator_feedback.csv

simulator/
    __init__.py
    paper_simulator.py
    generate_dataset.py

ml/
    __init__.py
    prepare_features.py
    train_classifier.py
    train_regressor.py
    evaluate.py
    predictor.py

intelligence/
    __init__.py
    correlation.py
    impact_analysis.py
    historical_retrieval.py
    recommendation.py
    explanation.py

models/

scripts/
    setup_project.py

tests/

docs/
    architecture.md
    dataset.md
```

---

# 23. Development Phases

## Phase 1 — Foundation + Synthetic Dataset

Build:

* Project structure
* Configuration
* Requirements
* Synthetic paper-machine simulator
* Dataset generator
* Dataset validation
* Basic EDA
* Documentation

Expected result:

A realistic reproducible dataset ready for ML development.

---

## Phase 2 — Feature Engineering

Build:

* Data cleaning
* Future prediction targets
* Future off-spec labels
* Train/test split by transition
* Feature preparation

---

## Phase 3 — ML Prediction

Build:

* Risk classifier
* Basis Weight forecasting model
* Evaluation
* Model persistence
* Prediction service

---

## Phase 4 — Correlation & Impact Intelligence

Build:

* Correlation analysis
* Feature importance
* Parameter impact ranking
* Current-risk explanation evidence

---

## Phase 5 — Historical Transition Intelligence

Build:

* Transition similarity
* Historical successful-transition retrieval
* Comparison logic

---

## Phase 6 — Recommendation Engine

Build:

* Suggested setpoints
* Recipe limit enforcement
* Risk-before vs risk-after estimation
* Recommendation evidence

---

## Phase 7 — FastAPI

Build required API endpoints and schemas.

---

## Phase 8 — Streamlit Dashboard

Build polished multi-page operator dashboard.

---

## Phase 9 — Explainability + Gemini

Build deterministic explanations first.

Add optional Gemini explanation enhancement.

---

## Phase 10 — Feedback System

Implement Accept/Reject and feedback analytics.

---

## Phase 11 — Demo Scenario

Create at least:

1. Safe transition
2. Warning transition
3. High-risk transition

The high-risk demo should clearly demonstrate:

Detection → Root Cause → Recommendation → Expected Improvement → Explanation → Operator Decision

---

## Phase 12 — Submission Preparation

Prepare:

* README
* Architecture diagram
* Screenshots
* Results
* Demo flow
* Presentation content
* Final ZIP/PDF submission material

---

# 24. Hackathon Demo Story

The final demonstration should tell a simple story.

### Step 1

A grade transition begins.

Grade A → Grade B

### Step 2

Process parameters begin changing.

### Step 3

PaperGrade AI detects:

"82% probability of Basis Weight exceeding its upper specification limit within approximately 3 minutes."

### Step 4

The system identifies:

Stock Flow ↑

Machine Speed ↓

as major contributors.

### Step 5

Historical intelligence finds similar successful transitions.

### Step 6

System recommends:

Stock Flow:
510 → 496 L/min

Machine Speed:
610 → 622 m/min

### Step 7

Dashboard displays:

Expected risk:

82% → 24%

Expected Basis Weight:

103.1 → 101.8 GSM

### Step 8

Explanation:

"Similar historical transitions show that reducing stock flow while maintaining machine speed within this range improves Basis Weight stabilization."

Sources:

Historical Data

Recipe Limits

ML Prediction

### Step 9

Operator selects:

ACCEPT

The decision is recorded.

---

# 25. Success Criteria

The prototype is successful if it demonstrates that it can:

* Predict upcoming Basis Weight off-spec risk.
* Provide warning before the violation.
* Show future Basis Weight trajectory.
* Identify influential parameters.
* Discover historical correlations.
* Retrieve similar successful transitions.
* Recommend safer setpoints.
* Respect recipe limits.
* Explain recommendations.
* Show inference sources.
* Allow Accept/Reject.
* Record operator feedback.
* Present everything through a polished dashboard.

---

# 26. Important Development Principles

1. Keep the architecture simple.

2. Prefer understandable ML over complicated deep learning.

3. Do not fabricate model results in the dashboard.

4. Dashboard values must originate from the dataset/model/intelligence modules.

5. Avoid hardcoding demo predictions directly into UI code.

6. Use deterministic random seeds for reproducibility.

7. Keep modules separated and readable.

8. Add comments explaining important ML/process logic.

9. Never claim the synthetic dataset represents actual Honeywell/customer data.

10. Clearly label the dataset as simulated/synthetic.

11. Do not imply the prototype automatically controls industrial equipment.

12. Every recommendation should have an explainable source.

13. Focus development on the requirements of the Honeywell challenge rather than adding unrelated AI features.

---

# 27. Final Product Vision

PaperGrade AI should demonstrate:

**Predict → Understand → Recommend → Explain → Decide → Learn**

The project should show how historical process data can be transformed into actionable operator guidance during paper-machine grade changes while keeping the existing QCS/MD control system as the underlying control backbone.
