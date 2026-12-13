"""Independent Safety Guardrail (command validator / shield).

Sits between the PPO agent and the motor driver. The agent only *proposes* a PWM duty;
the guardrail decides what is actually applied. It never relies on the agent behaving
well, and it keeps working if the agent stops sending commands (watchdog).

This Python version is the reference model for the planned ESP32-S3 firmware
implementation (same rules, same thresholds), so that the rules can be unit-tested and
fault-injected in the Digital Twin before any hardware is powered.

Hardware protection that sits *outside* this software (and is therefore not simulated):
hard-wired emergency stop that cuts motor supply, supply fuse, and the BTS7960's own
over-temperature / over-current shutdown.

All thresholds are proposed design values and must be confirmed against the selected
motor's datasheet before hardware testing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import GuardrailConfig


@dataclass
class GuardrailOutput:
    duty: float
    fan_on: bool
    alarm: bool
    intervened: bool
    reasons: list = field(default_factory=list)


class SafetyGuardrail:
    def __init__(self, cfg: GuardrailConfig | None = None):
        self.cfg = cfg or GuardrailConfig()
        self.reset()

    def reset(self, temp_init_c: float = 30.0, t_now: float = 0.0):
        self.duty = 0.0
        self.last_valid_cmd = 0.0
        self.t_last_cmd = t_now
        self.thermal_trip = False
        self.stall_until = -math.inf
        self.fan_on = False
        self.t_est = temp_init_c
        self.last_temp = temp_init_c
        self.low_timer = 0.0
        self.high_timer = 0.0
        self.sensor_fault = False
        self.estop_active = False
        self.counts: dict[str, int] = {}

    def trigger_estop(self):
        """Latch software emergency stop until explicitly cleared."""
        self.estop_active = True

    def clear_estop(self):
        """Clear latched software emergency stop."""
        self.estop_active = False

    # ------------------------------------------------------------------
    def _flag(self, reasons: list, name: str):
        reasons.append(name)
        self.counts[name] = self.counts.get(name, 0) + 1

    def _update_observer(self, current_a: float, ambient_c: float, dt: float, omega: float):
        c = self.cfg
        r_th = c.obs_r_th_fan if self.fan_on else c.obs_r_th
        r = c.obs_r_arm * (1.0 + 0.00393 * (self.t_est - 25.0))
        t_ss = ambient_c + (current_a * current_a * r + c.obs_visc_heat * omega * omega) * r_th
        self.t_est = t_ss + (self.t_est - t_ss) * math.exp(-dt / (r_th * c.obs_c_th))

    def filter(self, cmd: float | None, temp_c: float, current_a: float, v_bus: float,
               ambient_c: float, dt: float, t_now: float,
               omega: float = 0.0, estop: bool | None = None) -> GuardrailOutput:
        """Validate a proposed duty command against live measurements.

        cmd=None means no new command arrived this cycle (used by the watchdog).
        omega (rad/s, from the encoder) lets the thermal observer include friction heating.
        """
        c = self.cfg
        reasons: list[str] = []
        stop_now = False

        # 1. command validation ------------------------------------------------
        if cmd is not None:
            if not isinstance(cmd, (int, float)) or not math.isfinite(cmd):
                self._flag(reasons, "invalid_command")
                target = self.last_valid_cmd
            else:
                if cmd < 0.0 or cmd > c.duty_max:
                    self._flag(reasons, "out_of_range_clamped")
                target = min(max(float(cmd), 0.0), c.duty_max)
                self.last_valid_cmd = target
                self.t_last_cmd = t_now
        else:
            target = self.last_valid_cmd
        if target < c.duty_min_run:
            target = 0.0

        # 0. emergency stop (highest priority, cannot be overridden by AI) ---------
        if estop is not None:
            self.estop_active = bool(estop)
        if self.estop_active:
            self._flag(reasons, "emergency_stop")
            target, stop_now = 0.0, True

        # 2. watchdog --------------------------------------------------------------
        if t_now - self.t_last_cmd > c.watchdog_s:
            self._flag(reasons, "watchdog_timeout")
            target, stop_now = 0.0, True

        # 3. temperature sensor plausibility (range, rate, observer residual) ----------
        #    Reading far BELOW the model  -> sensor not trusted (stuck / detached): limp-home.
        #    Reading far ABOVE the model  -> cooling failure or model error: alarm, force fan,
        #                                    keep derating on the (higher) measured value.
        self._update_observer(current_a, ambient_c, dt, omega)
        lo, hi = c.temp_valid_range
        rate = abs(temp_c - self.last_temp) / max(dt, 1e-6)
        residual = temp_c - self.t_est
        self.low_timer = self.low_timer + dt if residual < -c.residual_limit_c else 0.0
        self.high_timer = self.high_timer + dt if residual > c.residual_limit_c else 0.0
        if (not lo <= temp_c <= hi) or rate > c.temp_max_rate_c_per_s \
                or self.low_timer >= c.residual_time_s:
            self.sensor_fault = True                       # latched until maintenance reset
        mismatch = self.high_timer >= c.residual_time_s
        if self.sensor_fault:
            self._flag(reasons, "temp_sensor_fault")
            target = min(target, c.sensor_fault_duty)
            # trust the more pessimistic of measurement and model
            temp_c = max(temp_c if lo <= temp_c <= hi else -math.inf, self.t_est)
        elif mismatch:
            self._flag(reasons, "cooling_or_model_mismatch")
        self.last_temp = temp_c

        # 4. thermal protection ------------------------------------------------------
        if temp_c >= c.temp_trip_c:
            self.thermal_trip = True
        if self.thermal_trip and temp_c <= c.temp_resume_c:
            self.thermal_trip = False
        if temp_c > c.temp_limit_c:
            # Spec rule: above 80 C, override AI command to safe cooling level (10% PWM)
            # and log a fault event; keep thermal_trip latched until cooled below resume.
            self._flag(reasons, "thermal_limit_cooling")
            if not stop_now:
                target = c.cooling_duty
        elif self.thermal_trip:
            self._flag(reasons, "thermal_trip")
            target, stop_now = 0.0, True
        elif temp_c > c.temp_soft_c:
            frac = (temp_c - c.temp_soft_c) / (c.temp_trip_c - c.temp_soft_c)
            ceiling = 1.0 - frac * (1.0 - c.derate_floor)
            if target > ceiling:
                self._flag(reasons, "thermal_derate")
                target = ceiling

        # 5. electrical protection ------------------------------------------------------
        if not c.v_min <= v_bus <= c.v_max:
            self._flag(reasons, "supply_voltage_fault")
            target, stop_now = 0.0, True
        if current_a >= c.i_stall_a:
            self.stall_until = t_now + c.stall_lockout_s
        if t_now < self.stall_until:
            self._flag(reasons, "stall_cutoff")
            target, stop_now = 0.0, True
        elif current_a >= c.i_overload_a and target > 0.8 * self.duty:
            self._flag(reasons, "overcurrent_derate")
            target = 0.8 * self.duty

        # 6. cooling fan (hysteresis) -------------------------------------------------
        if temp_c >= c.fan_on_c or self.thermal_trip or self.sensor_fault or mismatch:
            self.fan_on = True
        elif temp_c <= c.fan_off_c:
            self.fan_on = False

        # 7. ramp limit (increases only; safety stops are immediate) ---------------------
        if stop_now:
            applied = 0.0
        elif target > self.duty:
            applied = min(target, self.duty + c.ramp_per_s * dt)
        else:
            applied = target
        self.duty = applied

        safety_reasons = [r for r in reasons if r != "out_of_range_clamped"]
        alarm = bool(set(safety_reasons) & {"emergency_stop", "thermal_limit_cooling",
                                            "thermal_trip", "stall_cutoff",
                                            "watchdog_timeout", "supply_voltage_fault",
                                            "temp_sensor_fault", "invalid_command",
                                            "cooling_or_model_mismatch"})
        return GuardrailOutput(duty=applied, fan_on=self.fan_on, alarm=alarm,
                               intervened=bool(safety_reasons), reasons=reasons)


class PassThrough(SafetyGuardrail):
    """Ablation only: applies the command unchanged (no guardrail). Never used on hardware."""

    def filter(self, cmd, temp_c, current_a, v_bus, ambient_c, dt, t_now, omega=0.0, estop=None):
        if cmd is not None and math.isfinite(cmd):
            self.duty = min(max(float(cmd), 0.0), 1.0)
        self.fan_on = temp_c >= self.cfg.fan_on_c
        return GuardrailOutput(duty=self.duty, fan_on=self.fan_on, alarm=False,
                               intervened=False, reasons=[])
