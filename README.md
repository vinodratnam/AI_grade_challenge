# PaperGrade AI

**Intelligent Grade Change Advisor** — Honeywell Campus Hackathon

---

## Problem

During paper grade changes, dozens of process variables shift simultaneously
while the paper machine continues to run at full speed.  Basis Weight — the
primary quality variable — can drift outside its ±2.5% specification window
before operators detect the deviation visually or from lagging quality sensors.

By the time a violation is confirmed, several minutes of off-specification
production may have been generated, reducing yield and requiring rework.

**The challenge**: predict and prevent Basis Weight specification violations
*before* they occur, and give operators explainable, actionable guidance.

---

## Solution

PaperGrade AI is a decision-support system that:

1. **Predicts** whether Basis Weight will exceed ±2.5% of its (ramping) setpoint
   within the next 3 minutes, with ~96% F1 on unseen transitions.
2. **Forecasts** the expected Basis Weight value at t+3, accounting for the
   moving grade-change setpoint.
3. **Identifies** which process parameters (stock flow, filler flow, steam
   pressure, machine speed) contribute most to the predicted risk.
4. **Retrieves** similar historical grade transitions from a training archive
   and identifies the most successful operating strategies.
5. **Recommends** corrective setpoints validated against recipe limits and a
   model-based what-if simulation.
6. **Explains** the recommendation with source-tagged inference evidence.
7. **Records** operator Accept/Reject decisions for future evaluation.

---

## Architecture

```
Synthetic Process Simulator (500 grade transitions × 60 min)
            ↓
  Feature Engineering (error-relative, trends, limit proximity)
            ↓
  Risk Classifier (RandomForest, window target t+1..t+3)
  BW Forecast Regressor (RandomForest, point target t+3)
            ↓
  Correlation Analysis · Parameter Impact Analysis
  Historical Similarity Retrieval (NearestNeighbors)
            ↓
  Recommendation Engine (weighted historical average + recipe clamp + ML validation)
  Explanation Engine (deterministic templates + optional Gemini)
            ↓
  FastAPI REST Service   |   Streamlit Dashboard
            ↓
  Operator Accept / Reject → Feedback Storage
```

---

## Features

| Feature | Detail |
|---------|--------|
| 3-min risk prediction | RandomForest classifier, window target (t+1..t+3) |
| BW forecast | RandomForest regressor, MAE = 0.28 GSM |
| Future setpoint | Correctly compares predicted BW vs moving grade-change setpoint |
| Forecast consistency | CONSISTENT_RISK / CONSISTENT_SAFE / MODEL_DISAGREEMENT |
| Parameter impact | Feature importance with HIGH/MEDIUM/LOW tiers |
| Correlations | Pearson/Spearman vs future BW deviation |
| Historical retrieval | NearestNeighbors, training-only, unique transitions |
| Recommendation | Weighted historical average + recipe clamping + what-if ML check |
| What-if validation | Risk after guaranteed < risk before (or no recommendation issued) |
| Source tags | Every recommendation tagged: ML Prediction, Historical Data, etc. |
| Explanation | Deterministic templates; optional Gemini rewrite |
| Accept/Reject | Streamlit buttons, CSV feedback storage |
| FastAPI | `/health`, `/transitions`, `/predict`, `/recommend`, `/feedback` |
| Leakage prevention | Transition-level train/test split, verified zero overlap |

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Language | Python 3.10+ |
| ML | scikit-learn (RandomForest) |
| Data | pandas, numpy |
| Charts | Plotly |
| Dashboard | Streamlit |
| API | FastAPI + Uvicorn |
| Serialisation | joblib |
| Stats | scipy |

No cloud services, Docker, or databases required.

---

## Dataset

- **500 synthetic grade transitions × 60 minutes = 30,000 rows**
- 27,000 ML rows after feature engineering (removes rows without 3-min future target)
- 5 grade types (A–D), multiple grade-change directions
- Disturbance types: NONE, EXCESS_STOCK_FLOW, SPEED_DROP, STEAM_DISTURBANCE, etc.
- Train/test split: **400 / 100 transitions** (transition-level, zero overlap)
- **Not real Honeywell production data.** Generated for hackathon demonstration only.

---

## ML Models

### Risk Classifier

| Metric | Value |
|--------|-------|
| Accuracy | 96.9% |
| **Recall** | **95.4%** |
| F1 Score | 96.1% |
| ROC-AUC | 99.5% |
| Advance detection rate | 71.2% |
| Mean advance lead time | **+2.46 minutes** |

Target: `future_offspec` = 1 if BW exceeds ±2.5% at **any** of t+1, t+2, or t+3 (window target).

### BW Forecast Regressor

| Metric | Value |
|--------|-------|
| MAE | 0.28 GSM |
| RMSE | 0.42 GSM |
| R² | 0.9986 |

Target: `future_basis_weight` = actual BW at exactly t+3.

### Key Design Decisions

- **Window target** (not point): catches violations beginning at t+1 or t+2
- **Future setpoint**: predicted deviation compared vs setpoint at t+3, not current
- **Transition-level split**: no row from a test transition ever appears in training
- **Leakage audit**: `FEATURE_COLS` programmatically verified against all forbidden columns

---

## Recommendation Engine

Strategy: **Historical Successful Transition Retrieval + Recipe Safety + ML Validation**

1. Retrieve top-10 similar training transitions (NearestNeighbors, unique IDs).
2. Filter to successful ones.
3. Compute similarity-weighted average of their controllable parameter values.
4. Apply change limit: max 12% of recipe operating range per parameter.
5. Clamp to recipe `[min, max]` limits.
6. Build what-if feature vector with new parameter values.
7. Run ML prediction on what-if vector.
8. Accept only if risk improves by ≥ 5 percentage points.
9. If not, try best single successful match.
10. If still no improvement, return honest "no validated recommendation" message.

---

## Dashboard

```
streamlit run app/main.py
```

Five tabs:

| Tab | Content |
|-----|---------|
| Overview | Risk banner, KPI cards, BW trajectory chart, forecast consistency |
| Process Intelligence | Parameter impact, correlations, parameter trend charts |
| Recommendations | Current vs recommended table, risk before/after, source tags, explanation, Accept/Reject |
| Historical Evidence | Similar transition table, BW comparison chart |
| Performance & Feedback | Model metrics, confusion matrix, lead time, feedback analytics |

**Demo Scenarios** in sidebar automatically locate real high-risk and safe test transitions.

**Next Minute** button advances the selected minute for live demo storytelling.

---

## How to Run

### Prerequisites

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 1 — Generate Synthetic Dataset

```powershell
.\venv\Scripts\python.exe -m simulator.generate_dataset
```

### Step 2 — Feature Engineering + Training

```powershell
.\venv\Scripts\python.exe -m ml.prepare_features
.\venv\Scripts\python.exe -m ml.train_classifier
.\venv\Scripts\python.exe -m ml.train_regressor
.\venv\Scripts\python.exe -m intelligence.historical_retrieval
```

### Step 3 — Run System Test

```powershell
.\venv\Scripts\python.exe scripts/final_system_test.py
```

### Step 4 — Launch Dashboard

```powershell
streamlit run app/main.py
```

### Optional — Launch FastAPI

```powershell
uvicorn api.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

---

## Demo Flow (Hackathon Presentation)

1. Open dashboard → select "High Risk (Advance Warning)" demo scenario.
2. Point to KPI cards: BW within spec, risk probability HIGH.
3. Show BW trajectory: current position vs setpoint and spec limits.
4. Show 3-min forecast point: predicted BW OUTSIDE spec (correct future setpoint used).
5. Show CONSISTENT_RISK badge and operator message.
6. Switch to **Process Intelligence**: top contributors (BW Error %, trend).
7. Switch to **Recommendations**: table of parameter changes, what-if risk drop.
8. Show source tags: Historical Data, Successful Transition, Recipe Limits, ML Prediction.
9. Read explanation narrative.
10. Click **Accept Recommendation** → feedback recorded.
11. Switch to **Performance & Feedback** → acceptance rate shown.
12. Use **Next Minute** to advance through the transition and show how risk evolves.

---

## Model Performance (Test Set)

| Metric | Value |
|--------|-------|
| Classifier Recall | 95.4% |
| F1 Score | 96.1% |
| ROC-AUC | 99.5% |
| BW Regressor MAE | 0.28 GSM |
| BW Regressor R² | 0.9986 |
| Advance Detection Rate | 71.2% |
| Mean Advance Lead Time | +2.46 min |
| Any Detection Rate | 97.3% |
| Missed Risky Transitions | 2 / 73 |

---

## Known Limitations

1. **Synthetic data only**: all results are from simulated transitions. Performance on real paper machine data is unknown.
2. **Simplified physics**: the simulator models one paper machine configuration; real machines have more complex dynamics.
3. **No temporal cross-validation**: evaluation uses a single fixed random split rather than rolling-window CV.
4. **Recommendation is advisory**: the what-if model estimates probability changes but does not simulate full process physics.
5. **Real-time deployment not implemented**: the dashboard reads from pre-computed features; a production system would require live DCS/QCS integration.
6. **Regressor R² is high (0.9986)**: because current BW is the dominant predictor of near-future BW in slow first-order dynamics; the model is physically correct, not overfit.

---

## Safety / Prototype Notice

> **This prototype uses synthetic process data generated for hackathon demonstration purposes only.**
> It does not contain Honeywell or any customer production data.
> It does not automatically control industrial equipment.
> All recommendations require explicit operator review and approval.
> The operator retains full control at all times.

---

## Project Structure

```
HNWL_Project/
├── app/
│   ├── config.py           Central configuration
│   └── main.py             Streamlit dashboard
├── simulator/
│   ├── paper_simulator.py  Process physics model
│   └── generate_dataset.py Synthetic dataset generator
├── ml/
│   ├── prepare_features.py Feature engineering (window target)
│   ├── train_classifier.py Risk classifier training
│   ├── train_regressor.py  BW forecast regressor training
│   ├── predictor.py        Inference service (future setpoint fix)
│   └── evaluate.py         Model evaluation (corrected lead time)
├── intelligence/
│   ├── correlation.py      Pearson/Spearman correlation analysis
│   ├── impact_analysis.py  Feature importance impact analysis
│   ├── historical_retrieval.py NearestNeighbors retrieval
│   ├── recommendation.py   Recommendation engine
│   └── explanation.py      Explanation + optional Gemini
├── api/
│   ├── main.py             FastAPI service
│   └── schemas.py          Pydantic schemas
├── scripts/
│   ├── eda.py              Exploratory data analysis
│   ├── demo_intelligence.py Console intelligence demo
│   └── final_system_test.py System verification test
├── data/
│   ├── raw/                grade_transitions.csv
│   ├── processed/          ml_features.csv
│   └── feedback/           operator_feedback.csv
├── models/                 Trained joblib model files
├── outputs/                model_metrics.json, EDA charts
├── docs/                   architecture.md, ml_model.md, dataset.md
├── prd.md                  Product requirements
└── requirements.txt
```
