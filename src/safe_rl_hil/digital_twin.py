"""Digital Twin of the proposed bench-scale motor load.

Represents the planned Hardware-in-the-Loop rig: a 24 V geared DC motor (stand-in for an
industrial drive such as a conveyor) driven by a BTS7960 H-bridge from an ESP32-S3.

IMPORTANT: every parameter below is an ASSUMED placeholder for a 24 V, ~100 W class motor.
No physical motor has been measured yet. Before any simulation result is treated as
representative, these values must be replaced with figures from the selected motor's
datasheet and from bench system identification (see docs/CALIBRATION_PLAN.md).

Model (per sub-step, inputs held constant):
  electrical  V_a = d * V_bus,      I = (V_a - k_e * w) / R(T)          (L neglected: tau_e ~ 2 ms)
  mechanical  k_t * I = lf * T_c + b * w                                (quasi-static: tau_m ~ 40 ms)
  thermal     C_th dT/dt = P_heat - (T - T_amb) / R_th(fan)             (exact first-order update)
  energy      P_in = V_a * I + I^2 * R_drv + P_aux (+ P_fan)
  throughput  units = output-shaft revolutions / revs_per_unit
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

from .energy_calculation import step_energy_wh


@dataclass
class MotorParams:
    v_bus_nominal: float = 24.0   # V, DC supply
    r_arm_25c: float = 0.60       # ohm, armature resistance at 25 C
    alpha_cu: float = 0.00393     # 1/K, copper temperature coefficient
    r_driver: float = 0.03        # ohm, BTS7960 conduction path (approx.)
    k_e: float = 0.055            # V*s/rad (equal to k_t in N*m/A), motor side
    gear_ratio: float = 20.0      # motor revolutions per output revolution
    t_coulomb: float = 0.12       # N*m, nominal load torque at motor shaft (lf = 1)
    b_visc: float = 3.0e-4        # N*m*s/rad, viscous friction (motor + gearbox)
    p_aux: float = 2.5            # W, ESP32-S3 + sensors + driver quiescent while enabled
    p_fan: float = 1.2            # W, cooling fan
    c_th: float = 320.0           # J/K, lumped thermal capacitance
    r_th: float = 2.6             # K/W, motor-to-ambient, fan off
    r_th_fan: float = 1.5         # K/W, motor-to-ambient, fan on
    heat_frac_visc: float = 0.15  # share of viscous loss that heats the motor body
    revs_per_unit: float = 50.0   # output revolutions per produced unit (conveyor analogy)
    i_rated: float = 5.0          # A, assumed continuous rating (for normalisation)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TwinState:
    temp_c: float = 30.0          # motor body / winding temperature (lumped)
    omega: float = 0.0            # rad/s, motor shaft speed
    current_a: float = 0.0        # A, armature current
    v_bus: float = 24.0           # V, measured bus voltage
    energy_wh: float = 0.0        # cumulative electrical energy drawn
    units: float = 0.0            # cumulative units produced


class MotorDigitalTwin:
    """Lumped-parameter DC-motor twin with exact first-order thermal update."""

    def __init__(self, params: MotorParams | None = None):
        self.p = params or MotorParams()
        self.state = TwinState()

    # ------------------------------------------------------------------ helpers
    def resistance(self, temp_c: float) -> float:
        return self.p.r_arm_25c * (1.0 + self.p.alpha_cu * (temp_c - 25.0))

    def steady_operating_point(self, duty: float, v_bus: float, load_factor: float,
                               temp_c: float) -> tuple[float, float]:
        """Return (omega, current) for a held duty cycle (quasi-static mechanics)."""
        p = self.p
        duty = min(max(duty, 0.0), 1.0)
        v_a = duty * v_bus
        r = self.resistance(temp_c) + p.r_driver
        drive = p.k_e * v_a / r                     # torque available at standstill
        load = load_factor * p.t_coulomb
        if v_a <= 0.0:
            return 0.0, 0.0
        if drive <= load:                           # stalled: full stall current flows
            return 0.0, v_a / r
        omega = (drive - load) / (p.k_e * p.k_e / r + p.b_visc)
        current = (v_a - p.k_e * omega) / r
        return omega, current

    def max_unit_rate(self, v_bus: float | None = None) -> float:
        """Units per second at full duty, nominal load and 25 C (used for scaling)."""
        omega, _ = self.steady_operating_point(1.0, v_bus or self.p.v_bus_nominal, 1.0, 25.0)
        return self.omega_to_unit_rate(omega)

    def omega_to_unit_rate(self, omega: float) -> float:
        return omega / (2.0 * math.pi) / self.p.gear_ratio / self.p.revs_per_unit

    # ------------------------------------------------------------------ dynamics
    def reset(self, temp_c: float = 30.0, v_bus: float | None = None) -> TwinState:
        self.state = TwinState(temp_c=temp_c, v_bus=v_bus or self.p.v_bus_nominal)
        return self.state

    def step(self, duty: float, dt: float, t_ambient: float, load_factor: float = 1.0,
             v_bus: float | None = None, fan_on: bool = False, enabled: bool = True) -> dict:
        """Advance the twin by dt seconds with inputs held constant. Returns step metrics."""
        p, s = self.p, self.state
        v_bus = p.v_bus_nominal if v_bus is None else v_bus
        omega, current = self.steady_operating_point(duty if enabled else 0.0, v_bus,
                                                     load_factor, s.temp_c)
        v_a = min(max(duty, 0.0), 1.0) * v_bus if enabled else 0.0
        r_arm = self.resistance(s.temp_c)

        p_motor_in = v_a * current + current * current * p.r_driver
        p_aux = p.p_aux if enabled else 0.4          # idle controller draw when disabled
        p_fan = p.p_fan if fan_on else 0.0
        p_in = p_motor_in + p_aux + p_fan

        p_heat = current * current * r_arm + p.heat_frac_visc * p.b_visc * omega * omega
        r_th = p.r_th_fan if fan_on else p.r_th
        tau = r_th * p.c_th
        t_ss = t_ambient + p_heat * r_th
        s.temp_c = t_ss + (s.temp_c - t_ss) * math.exp(-dt / tau)

        units = self.omega_to_unit_rate(omega) * dt
        e_wh = step_energy_wh(p_in, dt)
        s.omega, s.current_a, s.v_bus = omega, current, v_bus
        s.energy_wh += e_wh
        s.units += units
        return {
            "omega": omega,
            "rpm_output": omega * 60.0 / (2.0 * math.pi) / p.gear_ratio,
            "current_a": current,
            "power_w": p_in,
            "energy_wh": e_wh,
            "units": units,
            "temp_c": s.temp_c,
            "p_heat_w": p_heat,
        }
