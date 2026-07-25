# PaperGrade AI — Architecture

## Project Purpose

PaperGrade AI is a hackathon prototype decision-support system for **paper machine grade changes**. It sits above existing QCS/DCS control as an advisory intelligence layer — it does not directly control equipment.

---

## Phase 1 + Phase 2 Architecture (Current)

```
+---------------------------+
|  Paper Machine Simulator  |   simulator/paper_simulator.py
|  (synthetic process model)|
+------------+--------------+
             |
             v
+---------------------------+
|   Dataset Generator       |   simulator/generate_dataset.py
|   500 x 60 min rows       |
+------------+--------------+
             |
             v
+---------------------------+
|  grade_transitions.csv    |   data/raw/
+---+-------------------+---+
    |                   |
    v                   v
+------------------+  +------------------+
|  Validation       |  |  EDA Script      |   scripts/eda.py
|  (generate step)  |  |  Plotly HTML     |
+------------------+  +--------+---------+
                                |
                                v
                         outputs/eda/*.html

             |
             v
+---------------------------+
|  Feature Engineering      |   ml/prepare_features.py
|  - Future targets (3-min) |
|  - Error-relative features|
|  - Trend/dynamic features |
|  - Limit proximity feat.  |
|  - Transition-based split |
+------------+--------------+
             |
             v
+---------------------------+
|  ml_features.csv          |   data/processed/
+---+-----------+-----------+
    |           |
    v           v
+----------+ +----------+
| Risk      | | BW Fore- |
| Classifier| | cast Reg.|   ml/train_classifier.py
| (RF)      | | (RF)     |   ml/train_regressor.py
+----+------+ +----+-----+
     |              |
     v              v
+---------------------------+
|  Model Evaluation         |   ml/evaluate.py
|  + Lead Time Analysis     |
+---------------------------+
             |
             v
+---------------------------+   intelligence/
|  Correlation Analysis     |   correlation.py
|  Impact Analysis          |   impact_analysis.py
|  Historical Retrieval     |   historical_retrieval.py
+---------------------------+
             |
             v
+---------------------------+
|  Demo Intelligence Script |   scripts/demo_intelligence.py
+---------------------------+
```

### Configuration

Central constants live in `app/config.py`:

- Random seed, transition count, duration
- Off-spec threshold (±2.5%)
- Prediction horizon (3 min)
- Stabilization labeling rules
- Model save paths, train ratio, retrieval settings

---

## Planned Future Pipeline (Not Yet Implemented)

```
Phase 6  - Recommendation Engine     intelligence/recommendation.py
Phase 7  - FastAPI Service            api/main.py
Phase 8  - Streamlit Dashboard        app/pages/
Phase 9  - Explainability + Gemini    intelligence/explanation.py
Phase 10 - Operator Feedback          data/feedback/
Phase 11 - Demo Scenarios
Phase 12 - Submission Preparation
```

---

## Module Layout

| Folder | Phase | Purpose |
|--------|-------|---------|
| `app/` | 1, 8 | Config + Streamlit dashboard |
| `simulator/` | 1 | Synthetic data generation |
| `ml/` | 2–3 | Feature prep, training, prediction |
| `intelligence/` | 2, 4–6 | Correlation, impact, retrieval, recommendations |
| `api/` | 7 | REST endpoints |
| `data/` | 1+ | Raw, processed, feedback storage |
| `models/` | 2+ | Saved sklearn/joblib models |
| `scripts/` | 1+ | Utility scripts (EDA, demo) |
| `docs/` | 1+ | Documentation |

---

## Design Principles

1. **Simple, explainable ML** — scikit-learn, no deep learning required.
2. **No data leakage** — train/test splits by `transition_id`.
3. **No feature leakage** — future targets never appear in FEATURE_COLS.
4. **Advisory only** — recommendations require operator approval.
5. **Synthetic data** — never presented as real Honeywell data.
6. **Reproducibility** — fixed random seed throughout.
7. **Modular** — each phase adds a layer without breaking prior work.

---

## Technology Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.10+ |
| Data | Pandas, NumPy |
| ML | Scikit-learn, Joblib |
| Charts | Plotly |
| Dashboard | Streamlit (Phase 8) |
| API | FastAPI (Phase 7) |
| Storage | CSV / JSON |

No Docker, cloud databases, or message queues in the MVP scope.
