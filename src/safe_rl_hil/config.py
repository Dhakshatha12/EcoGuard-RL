"""Centralized configuration for Safe-RL Industrial Energy & Throughput Simulation.

All tunable parameters, thresholds, tariff/demand profiles, and random seeds live here
with explicit units in comments. All values are ASSUMED simulation placeholders unless
calibrated against hardware (see docs/CALIBRATION_PLAN.md).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class GuardrailConfig:
    """Safety Guardrail thresholds and limits (reference for ESP32-S3 firmware)."""
    duty_max: float = 1.0                   # [0..1] maximum allowed PWM duty
    duty_min_run: float = 0.12              # [0..1] requests below this map to 0 (stall region)
    ramp_per_s: float = 0.02                # [1/s] max PWM duty increase rate (soft start)
    temp_soft_c: float = 70.0               # [deg C] thermal derating starts
    temp_trip_c: float = 78.0               # [deg C] thermal trip: PWM -> 0 (2 K margin below limit)
    temp_limit_c: float = 80.0              # [deg C] declared thermal limit; >80 C forces cooling_duty
    cooling_duty: float = 0.10              # [0..1] safe cooling PWM level above temp_limit_c (10 %)
    temp_resume_c: float = 65.0             # [deg C] restart allowed after trip once cooled to this
    derate_floor: float = 0.30              # [0..1] duty ceiling reached at temp_trip_c
    fan_on_c: float = 55.0                  # [deg C] cooling fan turn-on threshold
    fan_off_c: float = 50.0                 # [deg C] cooling fan turn-off threshold (hysteresis)
    i_overload_a: float = 7.0               # [A] sustained overload -> step duty down 20 %
    i_stall_a: float = 12.0                 # [A] stall / jam -> immediate cut-off + lockout
    stall_lockout_s: float = 60.0           # [s] lockout duration after stall cut-off
    v_min: float = 20.0                     # [V] under-voltage cut-off
    v_max: float = 27.0                     # [V] over-voltage cut-off
    watchdog_s: float = 750.0               # [s] command watchdog timeout (2.5 x 300 s)
    temp_valid_range: tuple = (-20.0, 150.0)  # [deg C] plausible sensor range
    temp_max_rate_c_per_s: float = 2.0      # [deg C/s] max plausible temperature slew rate
    residual_limit_c: float = 15.0          # [deg C] |measured - observer estimate| alarm limit
    residual_time_s: float = 60.0           # [s] duration of residual breach before fault
    sensor_fault_duty: float = 0.30         # [0..1] limp-home ceiling on temperature sensor fault
    # Guardrail's own first-order thermal observer parameters (nominal motor values)
    obs_r_arm: float = 0.60                 # [ohm] nominal armature resistance at 25 C
    obs_c_th: float = 320.0                 # [J/K] lumped thermal capacitance
    obs_r_th: float = 2.6                   # [K/W] thermal resistance, fan off
    obs_r_th_fan: float = 1.5               # [K/W] thermal resistance, fan on
    obs_visc_heat: float = 4.5e-5           # [W/(rad/s)^2] viscous friction heat coefficient


@dataclass
class RewardConfig:
    """PPO reward weights across Eco-Saver, Normal, and Turbo-Urgent modes."""
    k_prod: float = 1.0                     # [-] credit per needed unit (normalised by demand)
    w_cost_eco: float = 1.0                 # [-] energy cost weight in Eco-Saver mode
    w_cost_normal: float = 0.65             # [-] energy cost weight in Normal mode
    w_cost_turbo: float = 0.30              # [-] energy cost weight in Turbo-Urgent mode
    k_short_eco: float = 3.0                # [-] end-of-day unmet-demand penalty (Eco-Saver)
    k_short_normal: float = 4.0             # [-] end-of-day unmet-demand penalty (Normal)
    k_short_turbo: float = 5.0              # [-] end-of-day unmet-demand penalty (Turbo-Urgent)
    w_intervention: float = 0.02            # [-] penalty per step with guardrail intervention
    w_hot: float = 0.02                     # [-] penalty per 10 K above temp_soft_c

    def cost_weight(self, mode: str) -> float:
        weights = {"eco": self.w_cost_eco, "normal": self.w_cost_normal, "turbo": self.w_cost_turbo}
        if mode not in weights:
            raise ValueError(f"Unknown operating mode: {mode!r}")
        return weights[mode]

    def shortage_penalty(self, mode: str) -> float:
        penalties = {"eco": self.k_short_eco, "normal": self.k_short_normal, "turbo": self.k_short_turbo}
        if mode not in penalties:
            raise ValueError(f"Unknown operating mode: {mode!r}")
        return penalties[mode]


@dataclass
class TariffConfig:
    """Illustrative Time-of-Day (ToD) electricity tariff parameters."""
    window_start_h: float = 6.0             # [h] operating day start (06:00)
    window_end_h: float = 22.0              # [h] operating day end (22:00)
    base_tariff_min_rs_kwh: float = 7.0     # [Rs/kWh] min sampled base tariff
    base_tariff_max_rs_kwh: float = 9.0     # [Rs/kWh] max sampled base tariff
    # (start_h, end_h, multiplier on base_tariff)
    tod_blocks: tuple = (
        (6.0, 9.0, 1.00),                   # morning normal
        (9.0, 17.0, 0.80),                  # solar hours: 20 % cheaper (assumed)
        (17.0, 18.0, 1.00),                 # transition normal
        (18.0, 22.0, 1.20),                 # evening peak: 20 % costlier (assumed)
    )


@dataclass
class DemandProfileConfig:
    """Daily demand, ambient temperature, load, and disturbance sampling parameters."""
    valid_modes: tuple = ("eco", "normal", "turbo")
    mode_sample_probs: tuple = (0.4, 0.3, 0.3)
    demand_frac_eco: tuple = (0.25, 0.60)   # [frac] Eco-Saver daily demand fraction
    demand_frac_normal: tuple = (0.45, 0.75)  # [frac] Normal daily demand fraction
    demand_frac_turbo: tuple = (0.60, 0.85)   # [frac] Turbo-Urgent daily demand fraction
    ambient_normal_c: tuple = (24.0, 38.0)  # [deg C] normal-day mean ambient range
    ambient_hot_c: tuple = (38.0, 42.0)     # [deg C] hot-day mean ambient range
    ambient_diurnal_amp_c: float = 3.0      # [deg C] +/- sinusoidal afternoon swing
    ambient_peak_hour: float = 15.0         # [h] hour of peak ambient temperature
    load_normal_range: tuple = (0.85, 1.25) # [x] nominal load multiplier range
    load_hot_range: tuple = (1.15, 1.35)    # [x] hot-day load multiplier range
    jam_prob_normal: float = 0.15           # [-] probability of jam on normal day
    jam_prob_hot: float = 0.50              # [-] probability of jam on hot day
    jam_hour_range: tuple = (7.0, 20.0)     # [h] jam start hour window
    jam_dur_min_range: tuple = (2.0, 10.0)  # [min] jam duration range
    jam_load_mult: float = 8.0              # [x] jam load multiplier
    sag_prob: float = 0.10                  # [-] probability of supply voltage sag
    sag_hour_range: tuple = (7.0, 20.0)     # [h] sag start hour window
    sag_dur_min_range: tuple = (5.0, 15.0)  # [min] sag duration range
    sag_v_bus: float = 19.0                 # [V] sagged bus voltage


@dataclass
class EnvTimingConfig:
    """Environment decision and inner-loop timing."""
    control_dt_s: float = 300.0             # [s] RL decision interval (5 min)
    substeps: int = 30                      # [-] inner loop steps per decision (10 s)
    micro_steps: int = 50                   # [-] micro-steps during faults (0.2 s)


@dataclass
class SeedConfig:
    """Random seeds for reproducible training, evaluation, SHAP, and bootstrap."""
    train_seed: int = 7
    test_seed: int = 2026
    stress_seed: int = 2027
    shap_seed: int = 99
    bootstrap_seed: int = 0


@dataclass
class AppConfig:
    """Top-level bundle of all simulation configurations."""
    guardrail: GuardrailConfig = field(default_factory=GuardrailConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    tariff: TariffConfig = field(default_factory=TariffConfig)
    demand: DemandProfileConfig = field(default_factory=DemandProfileConfig)
    env_timing: EnvTimingConfig = field(default_factory=EnvTimingConfig)
    seeds: SeedConfig = field(default_factory=SeedConfig)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG = AppConfig()
