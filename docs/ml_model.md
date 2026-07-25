# PaperGrade AI — ML Model Documentation

This document explains the machine learning approach in plain language,
suitable for hackathon judge presentation.

---

## Why Machine Learning Here?

During a paper grade change, dozens of process variables shift simultaneously.
Human operators must watch for Basis Weight (the primary quality variable)
drifting outside its ±2.5% specification band.

The ML layer automates this surveillance:
it watches all process variables and raises an alert **before** the violation
becomes visible on the quality measurement.

---

## What Does the Classifier Predict?

**Model A — Risk Classifier**

Input: current process state (33 features)

Output: probability that Basis Weight will exceed ±2.5% of its setpoint
**within the next 3 minutes**

This is a binary classification:

- `0` = Safe (BW expected to stay within spec in 3 minutes)
- `1` = Off-spec risk (BW likely to exceed spec in 3 minutes)

---

## Why a 3-Minute Horizon?

The 3-minute prediction horizon was chosen to:

1. Give operators enough time to take corrective action before a violation.
2. Match the `PREDICTION_HORIZON_MINUTES = 3` constant in `app/config.py`.
3. Keep the problem tractable — longer horizons would increase uncertainty.

In real paper machines, 3 minutes corresponds to approximately 3 control
cycles, which is realistic for manual operator response.

---

## What Does the Regressor Predict?

**Model B — Basis Weight Forecast**

Input: same 33 features

Output: the expected Basis Weight value (GSM) 3 minutes from now

This gives the operator a concrete number, not just a risk probability:

> "Basis Weight is predicted to reach 103.1 GSM in 3 minutes.
> Upper specification limit is 102.5 GSM."

---

## Why Random Forest?

Random Forest was chosen because:

1. **Explainability**: Feature importance is built-in and easily communicated.
2. **Robustness**: Handles nonlinear relationships, noisy data, and mixed scales.
3. **No tuning required**: Reasonable defaults work well on tabular data.
4. **No extra dependencies**: Ships with scikit-learn.
5. **Speed**: Training completes in seconds on this dataset size.

Gradient Boosted Trees (e.g., XGBoost) were considered but not needed —
the Random Forest already delivers strong performance.

---

## Feature Engineering

Three categories of features were created:

### 1. Error-Relative Features

Instead of using raw variable values (which are confounded by which grade
the machine is currently running), we compute how far each variable is
from its current recipe target:

```
stock_flow_error_pct = (stock_flow - recipe_target) / recipe_target * 100
```

These expose the actual deviation from where the variable *should* be,
making them much more informative for the classifier.

### 2. Trend / Dynamic Features

Because this is time-series data, we compute how fast variables are
changing:

```
basis_weight_trend_3m = basis_weight[now] - basis_weight[3 min ago]
```

A rapidly increasing Basis Weight trend is a more reliable early warning
signal than the current absolute value alone.

### 3. Limit Proximity Features

We compute how close each controllable variable is to its recipe operating
limits (normalised 0–1):

```
stock_flow_range_pos = (stock_flow - stock_flow_min) / (stock_flow_max - stock_flow_min)
```

Values near 0 or 1 indicate the variable is near its limits.

---

## Why Split by Transition ID?

The raw data is a time series. If we split rows randomly, a row from
minute 25 of transition #42 might end up in training, while minute 26
ends up in testing. The model would see "nearly identical" rows during
evaluation — giving misleadingly high scores.

By splitting entire **transitions** into train or test:

- Training: 400 transitions (80%)
- Testing: 100 transitions (20%)

We evaluate the model on **completely unseen grade changes** — which is
what we care about in production.

---

## How Is Leakage Prevented?

Two types of leakage are guarded:

### Future Target Leakage

The features list (`FEATURE_COLS`) is checked programmatically to confirm
it contains no future target columns:

```
Feature leakage check: PASSED (no future targets in FEATURE_COLS)
```

The targets (`future_offspec`, `future_basis_weight`) are never used as
model inputs.

### Forbidden Column Check

Columns that would not be available in real-time operation are excluded:

- `disturbance_type` — a synthetic simulator label, unknown to operators
- `transition_success` — the final outcome, unknown at prediction time
- `stabilization_time` — computed retrospectively

```
Forbidden column check: PASSED
```

---

## Actual Metrics (Test Set — 100 Unseen Transitions)

### Risk Classifier

| Metric | Value |
|--------|-------|
| Accuracy | 96.5% |
| Precision | 95.6% |
| Recall | 95.1% |
| F1 Score | 95.4% |
| ROC-AUC | 99.3% |

**Recall (95.1%)** is the most important metric — it measures how often
the model successfully detects an upcoming off-spec event. Missing a risky
event is worse than a false alarm.

### Basis Weight Regressor

| Metric | Value |
|--------|-------|
| MAE | 0.28 GSM |
| RMSE | 0.42 GSM |
| R² | 0.9986 |

At a mean Basis Weight of ~100 GSM, the ±2.5% spec band is ±2.5 GSM.
The model's MAE of 0.28 GSM is well within one-tenth of the spec band —
sufficient for display purposes.

---

## Warning Lead Time

The classifier was analysed for how early it raises HIGH RISK warnings
before the first actual off-spec label in each test transition:

- Risky test transitions detected: 70 / 73 (95.9% detection rate)
- The model raises alerts concurrent with or slightly after the
  `future_offspec` label window starts, which is correct behavior —
  the label itself is defined as a 3-minute look-ahead.

---

## Limitations

1. **Synthetic data only**: The model was trained on simulated data and
   has not been validated against real Honeywell machine records.
2. **Single-machine view**: The simulator represents one simplified
   paper machine configuration.
3. **Fixed prediction horizon**: The 3-minute horizon is configurable
   but not dynamically adaptive.
4. **No temporal cross-validation**: A more rigorous evaluation would use
   time-ordered cross-validation rather than a single random split.
5. **Random Forest interpretability**: Feature importance is global;
   per-prediction SHAP explanations would provide better local
   interpretability in a production system.

---

## Regeneration Commands

```powershell
# From project root with venv active:
python -m ml.prepare_features
python -m ml.train_classifier
python -m ml.train_regressor
python -m ml.evaluate
python scripts/demo_intelligence.py
```
