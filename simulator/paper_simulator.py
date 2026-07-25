"""
Simplified synthetic paper-machine grade transition simulator.

IMPORTANT: This is hackathon demonstration data only.
It does NOT represent actual Honeywell or customer machine configurations.
Process relationships are simplified for ML prototyping.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.config import (
    OFFSPEC_THRESHOLD_PCT,
    RANDOM_SEED,
    STABILIZATION_BAND_PCT,
    STABILIZATION_CONSECUTIVE_MINUTES,
    TRANSITION_DURATION_MINUTES,
)


# ---------------------------------------------------------------------------
# Simulated paper grades (internally consistent recipe targets)
# Values are plausible for demonstration, not exact industrial specs.
# ---------------------------------------------------------------------------
GRADE_RECIPES: dict[str, dict[str, float]] = {
    "Grade_A": {
        "basis_weight": 80.0,
        "moisture": 6.5,
        "ash": 12.0,
        "caliper": 0.095,
        "stock_flow": 420.0,
        "filler_flow": 85.0,
        "steam_pressure": 3.2,
        "machine_speed": 680.0,
    },
    "Grade_B": {
        "basis_weight": 100.0,
        "moisture": 5.8,
        "ash": 15.0,
        "caliper": 0.110,
        "stock_flow": 480.0,
        "filler_flow": 110.0,
        "steam_pressure": 3.5,
        "machine_speed": 650.0,
    },
    "Grade_C": {
        "basis_weight": 120.0,
        "moisture": 5.2,
        "ash": 18.0,
        "caliper": 0.125,
        "stock_flow": 540.0,
        "filler_flow": 135.0,
        "steam_pressure": 3.8,
        "machine_speed": 620.0,
    },
    "Grade_D": {
        "basis_weight": 90.0,
        "moisture": 6.0,
        "ash": 10.0,
        "caliper": 0.100,
        "stock_flow": 450.0,
        "filler_flow": 70.0,
        "steam_pressure": 3.0,
        "machine_speed": 700.0,
    },
    "Grade_E": {
        "basis_weight": 110.0,
        "moisture": 5.5,
        "ash": 20.0,
        "caliper": 0.118,
        "stock_flow": 510.0,
        "filler_flow": 150.0,
        "steam_pressure": 3.6,
        "machine_speed": 630.0,
    },
}

# Operating limits as fractions around recipe setpoints (controllable variables)
LIMIT_MARGIN = {
    "stock_flow": 0.12,
    "filler_flow": 0.15,
    "steam_pressure": 0.10,
    "machine_speed": 0.08,
}

# First-order response speeds (higher = faster tracking of setpoint)
RESPONSE_ALPHA = {
    "stock_flow": 0.18,
    "filler_flow": 0.15,
    "steam_pressure": 0.12,
    "machine_speed": 0.14,
    "moisture": 0.10,
    "ash": 0.08,
    "caliper": 0.07,
    "basis_weight": 0.06,
}

DISTURBANCE_TYPES = [
    "NONE",
    "EXCESS_STOCK_FLOW",
    "SPEED_DROP",
    "STEAM_DISTURBANCE",
    "FILLER_OVERSHOOT",
    "COMBINED_DISTURBANCE",
]


@dataclass
class TransitionResult:
    """One complete grade transition time series plus metadata."""

    rows: pd.DataFrame
    transition_success: bool
    stabilization_time: int | None
    disturbance_type: str
    disturbance_level: float


def _recipe_limits(recipe: dict[str, float]) -> dict[str, float]:
    """Compute min/max operating limits for controllable parameters."""
    limits: dict[str, float] = {}
    for param in LIMIT_MARGIN:
        center = recipe[param]
        margin = LIMIT_MARGIN[param]
        limits[f"{param}_min"] = round(center * (1 - margin), 2)
        limits[f"{param}_max"] = round(center * (1 + margin), 2)
    return limits


def _first_order_step(current: float, target: float, alpha: float, noise_std: float, rng: np.random.Generator) -> float:
    """Single-step first-order lag with Gaussian noise."""
    updated = current + alpha * (target - current) + rng.normal(0, noise_std)
    return updated


def _compute_stabilization_minute(deviations_pct: np.ndarray, start_minute: int = 25) -> int | None:
    """
    Stabilization rule: Basis Weight within ±STABILIZATION_BAND_PCT of setpoint
    for STABILIZATION_CONSECUTIVE_MINUTES consecutive samples.

    Evaluation starts after `start_minute` so the moving setpoint ramp does not
    falsely prevent stabilization detection.

    Returns the minute index where stabilization first occurs, or None.
    """
    band = STABILIZATION_BAND_PCT
    needed = STABILIZATION_CONSECUTIVE_MINUTES
    consecutive = 0

    for minute in range(start_minute, len(deviations_pct)):
        if abs(deviations_pct[minute]) <= band:
            consecutive += 1
            if consecutive >= needed:
                return minute - needed + 1
        else:
            consecutive = 0
    return None


def _apply_disturbance(
    disturbance_type: str,
    disturbance_level: float,
    minute: int,
    duration: int,
    stock_flow: float,
    filler_flow: float,
    steam_pressure: float,
    machine_speed: float,
    stock_max: float,
    filler_max: float,
    steam_min: float,
    steam_max: float,
    speed_min: float,
) -> tuple[float, float, float, float]:
    """
    Apply a transient disturbance to process variables at a given minute.
    Disturbance level is 0–1 (intensity scaler).
    """
    if disturbance_type == "NONE" or minute < 8:
        return stock_flow, filler_flow, steam_pressure, machine_speed

    # Disturbances active in a window after minute 8 during transition
    window_start = 10 + int(disturbance_level * 15)
    window_end = window_start + 12 + int(disturbance_level * 8)

    if minute < window_start or minute > window_end:
        return stock_flow, filler_flow, steam_pressure, machine_speed

    # Bell-shaped intensity within the disturbance window
    mid = (window_start + window_end) / 2
    width = max((window_end - window_start) / 2, 1)
    intensity = np.exp(-0.5 * ((minute - mid) / width) ** 2) * disturbance_level

    if disturbance_type == "EXCESS_STOCK_FLOW":
        stock_flow += intensity * (stock_max - stock_flow) * 0.55

    elif disturbance_type == "SPEED_DROP":
        machine_speed -= intensity * (machine_speed - speed_min) * 0.35

    elif disturbance_type == "STEAM_DISTURBANCE":
        # Random direction: under/over pressure
        direction = 1 if (minute + int(disturbance_level * 10)) % 2 == 0 else -1
        steam_pressure += direction * intensity * (steam_max - steam_min) * 0.25

    elif disturbance_type == "FILLER_OVERSHOOT":
        filler_flow += intensity * (filler_max - filler_flow) * 0.45

    elif disturbance_type == "COMBINED_DISTURBANCE":
        stock_flow += intensity * (stock_max - stock_flow) * 0.30
        machine_speed -= intensity * (machine_speed - speed_min) * 0.22
        filler_flow += intensity * (filler_max - filler_flow) * 0.20
        steam_pressure -= intensity * (steam_max - steam_min) * 0.15

    return stock_flow, filler_flow, steam_pressure, machine_speed


def simulate_transition(
    transition_id: int,
    from_grade: str,
    to_grade: str,
    disturbance_type: str = "NONE",
    disturbance_level: float = 0.0,
    duration_minutes: int = TRANSITION_DURATION_MINUTES,
    start_timestamp: datetime | None = None,
    rng: np.random.Generator | None = None,
) -> TransitionResult:
    """
    Simulate one grade change from from_grade to to_grade.

    Process variables ramp from source recipe toward target recipe using
    first-order dynamics. Basis Weight responds with lag to stock flow
    and machine speed. Disturbances can create off-spec events.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED + transition_id)

    if from_grade not in GRADE_RECIPES or to_grade not in GRADE_RECIPES:
        raise ValueError(f"Unknown grade: {from_grade} or {to_grade}")

    from_recipe = GRADE_RECIPES[from_grade]
    to_recipe = GRADE_RECIPES[to_grade]
    to_limits = _recipe_limits(to_recipe)

    if start_timestamp is None:
        start_timestamp = datetime(2024, 1, 1) + timedelta(hours=transition_id)

    # Initial state near FROM grade (small random offset)
    stock_flow = from_recipe["stock_flow"] + rng.normal(0, 3)
    filler_flow = from_recipe["filler_flow"] + rng.normal(0, 2)
    steam_pressure = from_recipe["steam_pressure"] + rng.normal(0, 0.05)
    machine_speed = from_recipe["machine_speed"] + rng.normal(0, 5)
    moisture = from_recipe["moisture"] + rng.normal(0, 0.1)
    ash = from_recipe["ash"] + rng.normal(0, 0.15)
    caliper = from_recipe["caliper"] + rng.normal(0, 0.002)
    basis_weight = from_recipe["basis_weight"] + rng.normal(0, 0.3)

    # Hidden state: smoothed stock/speed ratio driving basis weight dynamics
    stock_speed_ratio = stock_flow / max(machine_speed, 1.0)

    records: list[dict[str, Any]] = []
    basis_weight_setpoints: list[float] = []
    deviations: list[float] = []

    for minute in range(duration_minutes):
        # Interpolate recipe targets over the transition (smooth S-curve ramp)
        progress = minute / max(duration_minutes - 1, 1)
        ramp = 0.5 * (1 - np.cos(np.pi * min(progress * 1.4, 1.0)))

        # Time-varying setpoints blend from source to target grade
        bw_setpoint = from_recipe["basis_weight"] + ramp * (to_recipe["basis_weight"] - from_recipe["basis_weight"])
        target_stock = from_recipe["stock_flow"] + ramp * (to_recipe["stock_flow"] - from_recipe["stock_flow"])
        target_filler = from_recipe["filler_flow"] + ramp * (to_recipe["filler_flow"] - from_recipe["filler_flow"])
        target_steam = from_recipe["steam_pressure"] + ramp * (to_recipe["steam_pressure"] - from_recipe["steam_pressure"])
        target_speed = from_recipe["machine_speed"] + ramp * (to_recipe["machine_speed"] - from_recipe["machine_speed"])

        # First-order approach to ramped targets
        stock_flow = _first_order_step(stock_flow, target_stock, RESPONSE_ALPHA["stock_flow"], 2.5, rng)
        filler_flow = _first_order_step(filler_flow, target_filler, RESPONSE_ALPHA["filler_flow"], 1.8, rng)
        steam_pressure = _first_order_step(steam_pressure, target_steam, RESPONSE_ALPHA["steam_pressure"], 0.04, rng)
        machine_speed = _first_order_step(machine_speed, target_speed, RESPONSE_ALPHA["machine_speed"], 4.0, rng)

        # Apply optional disturbance
        stock_flow, filler_flow, steam_pressure, machine_speed = _apply_disturbance(
            disturbance_type,
            disturbance_level,
            minute,
            duration_minutes,
            stock_flow,
            filler_flow,
            steam_pressure,
            machine_speed,
            to_limits["stock_flow_max"],
            to_limits["filler_flow_max"],
            to_limits["steam_pressure_min"],
            to_limits["steam_pressure_max"],
            to_limits["machine_speed_min"],
        )

        # Clamp controllable variables to recipe limits (TO grade limits during transition)
        stock_flow = float(np.clip(stock_flow, to_limits["stock_flow_min"], to_limits["stock_flow_max"] * 1.08))
        filler_flow = float(np.clip(filler_flow, to_limits["filler_flow_min"], to_limits["filler_flow_max"] * 1.08))
        steam_pressure = float(np.clip(steam_pressure, to_limits["steam_pressure_min"], to_limits["steam_pressure_max"] * 1.05))
        machine_speed = float(np.clip(machine_speed, to_limits["machine_speed_min"], to_limits["machine_speed_max"] * 1.03))

        # Moisture: lower with higher steam pressure, higher with higher speed
        target_moisture = (
            to_recipe["moisture"]
            + 0.35 * (to_recipe["steam_pressure"] - steam_pressure)
            + 0.008 * (machine_speed - to_recipe["machine_speed"])
            + rng.normal(0, 0.05)
        )
        moisture = _first_order_step(moisture, target_moisture, RESPONSE_ALPHA["moisture"], 0.04, rng)
        moisture = float(np.clip(moisture, 3.5, 9.0))

        # Ash follows filler flow with lag
        target_ash = to_recipe["ash"] + 0.04 * (filler_flow - to_recipe["filler_flow"])
        ash = _first_order_step(ash, target_ash, RESPONSE_ALPHA["ash"], 0.08, rng)
        ash = float(np.clip(ash, 5.0, 28.0))

        # Basis Weight: tracks setpoint; deviates when flows/speed miss ramp targets.
        # Higher stock vs target → higher BW; lower speed vs target → higher BW.
        stock_error = (stock_flow - target_stock) / max(target_stock, 1.0)
        speed_error = (target_speed - machine_speed) / max(target_speed, 1.0)

        flow_effect = 0.42 * stock_error + 0.38 * speed_error
        flow_effect += 0.10 * (filler_flow - target_filler) / max(target_filler, 1.0)
        flow_effect -= 0.06 * (steam_pressure - target_steam) / max(target_steam, 0.1)

        # Undisturbed transitions track setpoint closely; disturbances amplify effect
        if disturbance_type == "NONE" or disturbance_level < 0.15:
            effect_scale = 0.38
            bw_alpha = 0.18
            bw_noise = 0.08
        elif disturbance_level < 0.45:
            effect_scale = 0.62
            bw_alpha = 0.11
            bw_noise = 0.18
        else:
            effect_scale = 0.95 + 0.40 * disturbance_level
            bw_alpha = 0.07
            bw_noise = 0.32

        equilibrium_bw = bw_setpoint * (1 + effect_scale * flow_effect)
        basis_weight = _first_order_step(basis_weight, equilibrium_bw, bw_alpha, bw_noise, rng)
        basis_weight = float(max(basis_weight, 50.0))

        # Keep hidden ratio state for potential diagnostics (updated but not primary driver)
        stock_speed_ratio = stock_flow / max(machine_speed, 1.0)

        # Caliper influenced by basis weight, moisture, and grade target
        target_caliper = (
            to_recipe["caliper"]
            + 0.00025 * (basis_weight - bw_setpoint)
            + 0.002 * (moisture - to_recipe["moisture"])
        )
        caliper = _first_order_step(caliper, target_caliper, RESPONSE_ALPHA["caliper"], 0.001, rng)
        caliper = float(np.clip(caliper, 0.06, 0.18))

        deviation_pct = ((basis_weight - bw_setpoint) / bw_setpoint) * 100.0
        basis_weight_setpoints.append(bw_setpoint)
        deviations.append(deviation_pct)

        timestamp = start_timestamp + timedelta(minutes=minute)
        recipe_id = f"{from_grade}_to_{to_grade}"

        records.append(
            {
                "transition_id": transition_id,
                "timestamp": timestamp.isoformat(sep=" "),
                "minute": minute,
                "from_grade": from_grade,
                "to_grade": to_grade,
                "source_grade": from_grade,
                "target_grade": to_grade,
                "source_bw": round(from_recipe["basis_weight"], 3),
                "target_bw": round(to_recipe["basis_weight"], 3),
                "recipe_id": recipe_id,
                "basis_weight_setpoint": round(bw_setpoint, 3),
                "basis_weight": round(basis_weight, 3),
                "basis_weight_deviation_pct": round(deviation_pct, 4),
                "stock_flow": round(stock_flow, 2),
                "filler_flow": round(filler_flow, 2),
                "steam_pressure": round(steam_pressure, 3),
                "machine_speed": round(machine_speed, 2),
                "moisture": round(moisture, 3),
                "ash": round(ash, 3),
                "caliper": round(caliper, 4),
                "stock_flow_min": to_limits["stock_flow_min"],
                "stock_flow_max": to_limits["stock_flow_max"],
                "filler_flow_min": to_limits["filler_flow_min"],
                "filler_flow_max": to_limits["filler_flow_max"],
                "steam_pressure_min": to_limits["steam_pressure_min"],
                "steam_pressure_max": to_limits["steam_pressure_max"],
                "machine_speed_min": to_limits["machine_speed_min"],
                "machine_speed_max": to_limits["machine_speed_max"],
                "disturbance_type": disturbance_type,
                "disturbance_level": round(disturbance_level, 3),
            }
        )

    df = pd.DataFrame(records)
    dev_array = np.array(deviations)

    stab_minute = _compute_stabilization_minute(dev_array, start_minute=20)
    offspec_mask = np.abs(dev_array) > OFFSPEC_THRESHOLD_PCT

    late_dev = dev_array[30:]
    late_offspec = np.abs(late_dev) > OFFSPEC_THRESHOLD_PCT
    severe_offspec = np.any(np.abs(dev_array) > OFFSPEC_THRESHOLD_PCT * 1.5)

    if disturbance_type == "NONE" and disturbance_level < 0.05:
        transition_success = (
            stab_minute is not None
            and int(np.sum(late_offspec)) <= 14
            and float(np.mean(np.abs(late_dev))) < OFFSPEC_THRESHOLD_PCT * 0.95
        )
    elif disturbance_level < 0.45:
        transition_success = (
            stab_minute is not None
            and not severe_offspec
            and int(np.sum(late_offspec)) <= 8
            and float(np.mean(np.abs(late_dev[-12:]))) < OFFSPEC_THRESHOLD_PCT * 0.8
        )
    else:
        transition_success = (
            stab_minute is not None
            and not severe_offspec
            and int(np.sum(late_offspec)) <= 5
            and float(np.mean(np.abs(late_dev[-12:]))) < OFFSPEC_THRESHOLD_PCT * 0.65
        )

    # Some moderately disturbed transitions recover
    if disturbance_type != "NONE" and not transition_success:
        if stab_minute is not None and not severe_offspec:
            if float(np.mean(np.abs(late_dev[-8:]))) < 1.6 and rng.random() < 0.30 * (1 - disturbance_level):
                transition_success = True

    df["transition_success"] = transition_success
    df["stabilization_time"] = stab_minute if stab_minute is not None else -1

    return TransitionResult(
        rows=df,
        transition_success=transition_success,
        stabilization_time=stab_minute,
        disturbance_type=disturbance_type,
        disturbance_level=disturbance_level,
    )


def list_grades() -> list[str]:
    """Return available simulated grade names."""
    return list(GRADE_RECIPES.keys())
