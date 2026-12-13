"""Electricity tariff, production-demand and disturbance profiles for one operating day.

Tariff structure follows the Time-of-Day (ToD) idea in India's Electricity (Rights of
Consumers) Amendment Rules, 2023: cheaper "solar hours", costlier peak hours. The exact
windows and multipliers below are ILLUSTRATIVE ASSUMPTIONS; real values must be taken from
the applicable State Electricity Regulatory Commission tariff order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DEFAULT_CONFIG, DemandProfileConfig, TariffConfig

WINDOW_START_H = DEFAULT_CONFIG.tariff.window_start_h      # operating window 06:00 - 22:00
WINDOW_END_H = DEFAULT_CONFIG.tariff.window_end_h
VALID_MODES = DEFAULT_CONFIG.demand.valid_modes
MODE_LABELS = {
    "eco": "Eco-Saver",
    "normal": "Normal",
    "turbo": "Turbo-Urgent",
}

# (start_hour, end_hour, multiplier on the normal energy charge)
TOD_BLOCKS = DEFAULT_CONFIG.tariff.tod_blocks


def tod_multiplier(hour: float, tariff_cfg: TariffConfig = DEFAULT_CONFIG.tariff) -> float:
    for start, end, mult in tariff_cfg.tod_blocks:
        if start <= hour < end:
            return mult
    return 1.0


@dataclass
class DayScenario:
    """Everything that is random about one simulated operating day."""
    mode: str                     # "eco" (Eco-Saver), "normal" (Normal), or "turbo" (Turbo-Urgent)
    demand_frac: float            # demand as a fraction of max window production at nominal load
    base_tariff: float            # Rs/kWh normal-hours energy charge
    ambient_mean_c: float         # daily mean ambient temperature
    load_factor: float            # product/conveyor load relative to nominal
    jam: tuple | None = None      # (start_h, duration_h, load multiplier)
    sag: tuple | None = None      # (start_h, duration_h, bus voltage)
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def tariff(self, hour: float) -> float:
        return self.base_tariff * tod_multiplier(hour)

    def ambient(self, hour: float, cfg: DemandProfileConfig = DEFAULT_CONFIG.demand) -> float:
        # warmer afternoons: +/- diurnal sinusoid peaking at ambient_peak_hour
        return self.ambient_mean_c + cfg.ambient_diurnal_amp_c * np.cos(
            (hour - cfg.ambient_peak_hour) / 24.0 * 2.0 * np.pi)

    def load(self, hour: float) -> float:
        lf = self.load_factor
        if self.jam and self.jam[0] <= hour < self.jam[0] + self.jam[1]:
            lf *= self.jam[2]
        return lf

    def v_bus(self, hour: float, nominal: float = 24.0) -> float:
        if self.sag and self.sag[0] <= hour < self.sag[0] + self.sag[1]:
            return self.sag[2]
        return nominal


def sample_scenario(rng: np.random.Generator, mode: str | None = None,
                    hot: bool = False,
                    demand_cfg: DemandProfileConfig = DEFAULT_CONFIG.demand,
                    tariff_cfg: TariffConfig = DEFAULT_CONFIG.tariff) -> DayScenario:
    if mode is None:
        mode = str(rng.choice(demand_cfg.valid_modes, p=demand_cfg.mode_sample_probs))
    demand_ranges = {
        "eco": demand_cfg.demand_frac_eco,
        "normal": demand_cfg.demand_frac_normal,
        "turbo": demand_cfg.demand_frac_turbo,
    }
    if mode not in demand_ranges:
        raise ValueError(f"Unknown operating mode: {mode!r}")
    demand = rng.uniform(*demand_ranges[mode])
    ambient = rng.uniform(*(demand_cfg.ambient_hot_c if hot else demand_cfg.ambient_normal_c))
    load = rng.uniform(*(demand_cfg.load_hot_range if hot else demand_cfg.load_normal_range))
    jam = None
    jam_prob = demand_cfg.jam_prob_hot if hot else demand_cfg.jam_prob_normal
    if rng.random() < jam_prob:
        jam = (rng.uniform(*demand_cfg.jam_hour_range),
               rng.uniform(*demand_cfg.jam_dur_min_range) / 60.0,
               demand_cfg.jam_load_mult)
    sag = None
    if rng.random() < demand_cfg.sag_prob:
        sag = (rng.uniform(*demand_cfg.sag_hour_range),
               rng.uniform(*demand_cfg.sag_dur_min_range) / 60.0,
               demand_cfg.sag_v_bus)
    return DayScenario(mode=mode, demand_frac=float(demand),
                       base_tariff=float(rng.uniform(tariff_cfg.base_tariff_min_rs_kwh,
                                                     tariff_cfg.base_tariff_max_rs_kwh)),
                       ambient_mean_c=float(ambient), load_factor=float(load),
                       jam=jam, sag=sag, seed=int(rng.integers(1 << 30)))
