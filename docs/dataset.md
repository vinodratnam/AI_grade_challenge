# PaperGrade AI — Dataset Documentation

## Why Synthetic Data?

This hackathon prototype does **not** have access to real Honeywell or customer production data. Instead, we generate a **synthetic historical dataset** that mimics simplified paper-machine grade change behavior.

The synthetic data is clearly labeled and must **never** be described as actual Honeywell machine data. It exists to demonstrate the intelligence workflow: predict risk, explain contributors, recommend setpoints, and capture operator feedback.

---

## Dataset Overview

| Property | Value |
|----------|-------|
| File | `data/raw/grade_transitions.csv` |
| Transitions | 500 |
| Minutes per transition | 60 |
| Approximate rows | 30,000 |
| Random seed | 42 (reproducible) |

---

## Column Definitions

| Column | Description |
|--------|-------------|
| `transition_id` | Unique ID for one grade change event (1–500) |
| `timestamp` | Simulated datetime for each minute |
| `minute` | Minute index within the transition (0–59) |
| `from_grade` | Starting paper grade (e.g. Grade_A) |
| `to_grade` | Target paper grade |
| `recipe_id` | Combined label, e.g. `Grade_A_to_Grade_B` |
| `basis_weight_setpoint` | Time-varying target Basis Weight (GSM) during ramp |
| `basis_weight` | Simulated actual Basis Weight (GSM) |
| `basis_weight_deviation_pct` | `(basis_weight - setpoint) / setpoint × 100` |
| `stock_flow` | Stock flow (L/min) |
| `filler_flow` | Filler flow (L/min) |
| `steam_pressure` | Dryer steam pressure (bar) |
| `machine_speed` | Machine speed (m/min) |
| `moisture` | Sheet moisture (%) |
| `ash` | Ash content (%) |
| `caliper` | Sheet caliper (mm) |
| `*_min`, `*_max` | Recipe operating limits for controllable variables (TO grade) |
| `disturbance_type` | Simulated disturbance category |
| `disturbance_level` | Disturbance intensity (0–1) |
| `transition_success` | Whether the transition stabilized successfully |
| `stabilization_time` | Minute when stabilization rule first met (-1 if never) |

---

## Simplified Process Relationships

These relationships are **conceptual**, not exact industrial models.

### Basis Weight

- Tends to **increase** when stock flow increases or machine speed decreases.
- Conceptually related to the ratio of stock flow to machine speed, with lag and noise.
- Also influenced secondarily by filler flow and steam pressure.

### Moisture

- Higher steam pressure → generally lower moisture (more drying).
- Higher machine speed → generally higher moisture (shorter drying residence).

### Ash

- Follows filler flow with lag; higher filler flow → higher ash.

### Caliper

- Influenced by basis weight, moisture, and grade target caliper.

---

## Grade Change Dynamics

At minute 0, the process starts near the **FROM** grade recipe. Over 60 minutes, setpoints ramp smoothly toward the **TO** grade using a cosine ramp profile. Each process variable tracks its target with **first-order lag** (different speeds per variable). Basis Weight responds more slowly than flow or speed changes.

---

## Disturbance Simulation

Disturbance types:

| Type | Effect |
|------|--------|
| `NONE` | No intentional disturbance |
| `EXCESS_STOCK_FLOW` | Temporary stock flow spike |
| `SPEED_DROP` | Temporary machine speed reduction |
| `STEAM_DISTURBANCE` | Steam pressure deviation |
| `FILLER_OVERSHOOT` | Filler flow overshoot |
| `COMBINED_DISTURBANCE` | Multiple simultaneous effects |

Disturbances occur during the transition window with bell-shaped intensity. Not every disturbance guarantees failure — some transitions recover.

---

## Off-Spec Definition

A row is **off-spec** when:

```
ABS(basis_weight_deviation_pct) > 2.5
```

This matches the ±2.5% specification band used for risk prediction in later phases.

---

## Successful Transition

A transition is labeled **successful** when:

1. Basis Weight **stabilizes** (see below), and
2. It does not show severe or prolonged off-spec deviation.

Some mildly disturbed transitions may still succeed if the process recovers.

---

## Stabilization Time

Stabilization is detected when Basis Weight stays within **±1%** of its setpoint for **5 consecutive minutes**. The first minute of that window is recorded as `stabilization_time`. If never achieved, `stabilization_time = -1`.

---

## Limitations

- Simplified physics; not calibrated to any real machine.
- Single-machine, single-line view.
- Disturbance catalog is limited to hackathon scope.
- Success/failure labels are simulator rules, not operator ground truth.
- No sensor noise model beyond basic Gaussian noise.

---

## Regeneration

```powershell
python -m simulator.generate_dataset
```

This overwrites `data/raw/grade_transitions.csv` with a reproducible dataset (seed = 42).
