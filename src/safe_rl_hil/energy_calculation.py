"""Energy and electricity-cost calculations for the Digital Twin simulation."""
from __future__ import annotations


def step_energy_wh(power_w: float, dt_s: float) -> float:
    """Convert instantaneous electrical power (W) over dt_s seconds to Wh."""
    return float(power_w) * float(dt_s) / 3600.0


def step_cost_rs(energy_wh: float, tariff_rs_per_kwh: float) -> float:
    """Compute electricity cost in INR (Rs) from Wh and ToD tariff (Rs/kWh)."""
    return float(energy_wh) / 1000.0 * float(tariff_rs_per_kwh)


def wh_per_unit(energy_wh: float, units: float) -> float:
    """Specific energy consumption in Wh per produced unit."""
    return float(energy_wh) / max(float(units), 1e-9)


def cost_per_unit_paise(cost_rs: float, units: float) -> float:
    """Specific electricity cost in paise (1 Rs = 100 paise) per produced unit."""
    return 100.0 * float(cost_rs) / max(float(units), 1e-9)


def cost_reduction_pct(cost_paise: float, baseline_paise: float) -> float:
    """Percentage cost reduction relative to a baseline (positive = cheaper)."""
    if baseline_paise <= 0.0:
        return 0.0
    return 100.0 * (float(baseline_paise) - float(cost_paise)) / float(baseline_paise)


def reference_cost_per_unit_rs(wh_per_unit_full: float, base_tariff_rs_kwh: float) -> float:
    """Reference cost per unit at full speed and base tariff (used for reward scaling)."""
    return float(wh_per_unit_full) / 1000.0 * float(base_tariff_rs_kwh)
