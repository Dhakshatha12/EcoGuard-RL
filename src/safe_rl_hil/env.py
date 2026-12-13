"""Gymnasium environment: one operating day (06:00-22:00) of the motor load.

Decision interval: 5 min (the PPO agent proposes a PWM duty).
Inside each decision the guardrail and the Digital Twin run a 10 s inner loop,
mirroring the planned firmware loop on the ESP32-S3 (which will run faster on hardware).
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .config import DEFAULT_CONFIG, EnvTimingConfig, GuardrailConfig, RewardConfig
from .digital_twin import MotorDigitalTwin, MotorParams
from .energy_calculation import (cost_per_unit_paise, reference_cost_per_unit_rs,
                                 step_cost_rs, wh_per_unit)
from .guardrail import PassThrough, SafetyGuardrail
from .logger import SimulationLogger
from .motor_controller import MotorController
from .profiles import (MODE_LABELS, WINDOW_END_H, WINDOW_START_H, DayScenario,
                       sample_scenario, tod_multiplier)

OBS_NAMES = [
    "time_of_day", "tariff_now", "tariff_next_hour", "remaining_demand",
    "required_rate", "motor_speed", "motor_current", "bus_voltage", "motor_temp",
    "ambient_temp", "mode_eco", "mode_normal", "mode_turbo",
    "prev_duty", "guardrail_active",
]


class IndustrialEnergyEnv(gym.Env):
    metadata = {"render_modes": []}
    CONTROL_DT = DEFAULT_CONFIG.env_timing.control_dt_s
    SUBSTEPS = DEFAULT_CONFIG.env_timing.substeps
    MICRO_STEPS = DEFAULT_CONFIG.env_timing.micro_steps

    def __init__(self, params: MotorParams | None = None,
                 guard_cfg: GuardrailConfig | None = None, use_guardrail: bool = True,
                 reward_cfg: RewardConfig | None = None, mode: str | None = None,
                 hot: bool = False, fault_hook=None, record: bool = False,
                 log_enabled: bool = False, log_dir: str = "logs"):
        super().__init__()
        self.params = params or MotorParams()
        self.twin = MotorDigitalTwin(self.params)
        self.guard = SafetyGuardrail(guard_cfg) if use_guardrail else PassThrough(guard_cfg)
        self.controller = MotorController(self.guard)
        self.logger = SimulationLogger(log_dir=log_dir, enabled=log_enabled)
        self._last_logged_mode: str | None = None
        self.rcfg = reward_cfg or RewardConfig()
        self.fixed_mode, self.hot = mode, hot
        self.fault_hook = fault_hook          # callable(t_s, meas_dict) -> meas_dict (tests)
        self.record = record
        self.observation_space = gym.spaces.Box(-5.0, 5.0, shape=(len(OBS_NAMES),),
                                                dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.window_s = (WINDOW_END_H - WINDOW_START_H) * 3600.0
        self.max_rate = self.twin.max_unit_rate()
        op = self.twin.steady_operating_point(1.0, self.params.v_bus_nominal, 1.0, 25.0)
        self.omega_full = op[0]
        p_full = self.params.v_bus_nominal * op[1] + self.params.p_aux
        self.wh_per_unit_full = wh_per_unit(p_full / 3600.0, self.max_rate)

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.sc: DayScenario = options.get("scenario") or sample_scenario(
            self.np_random, mode=self.fixed_mode, hot=self.hot)
        self.t = 0.0
        hour0 = WINDOW_START_H
        self.twin.reset(temp_c=self.sc.ambient(hour0) + 2.0)
        self.controller.reset(temp_init_c=self.twin.state.temp_c, t_now=0.0)
        if self._last_logged_mode != self.sc.mode:
            self.logger.log_event(
                0.0, hour0, "mode_change", self.sc.mode,
                reason_code=f"mode={self.sc.mode}",
                temp_c=self.twin.state.temp_c, v_bus=self.twin.state.v_bus,
            )
            self._last_logged_mode = self.sc.mode
        self.demand = self.sc.demand_frac * self.max_rate * self.window_s
        self.remaining = self.demand
        self.prev_duty, self.prev_intervened = 0.0, False
        self.totals = dict(energy_wh=0.0, cost_rs=0.0, units=0.0, interventions=0,
                           breaches_s=0.0, max_temp_c=self.twin.state.temp_c,
                           peak_current_a=0.0)
        self.trace = []
        return self._obs(), {}

    def hour(self, t=None) -> float:
        return WINDOW_START_H + (self.t if t is None else t) / 3600.0

    def _obs(self) -> np.ndarray:
        s, h = self.twin.state, self.hour()
        time_left = max(self.window_s - self.t, 1.0)
        nxt = np.mean([tod_multiplier(h + k / 12.0) for k in range(12)])
        req = min(self.remaining / (self.max_rate * time_left), 2.0)
        return np.array([
            self.t / self.window_s,
            (tod_multiplier(h) - 1.0) / 0.2,
            (nxt - 1.0) / 0.2,
            self.remaining / max(self.demand, 1e-9),
            req,
            s.omega / self.omega_full,
            s.current_a / self.params.i_rated,
            (s.v_bus - 24.0) / 4.0,
            (s.temp_c - 25.0) / 55.0,
            (self.sc.ambient(h) - 30.0) / 10.0,
            1.0 if self.sc.mode == "eco" else 0.0,
            1.0 if self.sc.mode == "normal" else 0.0,
            1.0 if self.sc.mode == "turbo" else 0.0,
            self.prev_duty,
            1.0 if self.prev_intervened else 0.0,
        ], dtype=np.float32)

    def step(self, action):
        duty_cmd = self.controller.action_to_duty(action)
        return self.step_duty(duty_cmd)

    def step_duty(self, duty_cmd: float | None):
        dt = self.CONTROL_DT / self.SUBSTEPS
        cost = energy = needed_units = 0.0
        intervened, peak_t = False, -1e9
        reasons_step: set[str] = set()
        for k in range(self.SUBSTEPS):
            # Adaptive resolution: during a jam or supply sag the firmware's fast loop
            # (>=10 Hz on hardware) is what protects the motor, so the simulator drops
            # from 10 s steps to 0.2 s micro-steps for that interval.
            h0 = self.hour()
            h1 = self.hour(self.t + dt)
            nominal_load = self.sc.load_factor
            critical = (max(self.sc.load(h0), self.sc.load(h1)) > 1.5 * nominal_load
                        or min(self.sc.v_bus(h0), self.sc.v_bus(h1)) < self.params.v_bus_nominal - 1.0
                        or self.twin.state.current_a >= self.guard.cfg.i_overload_a)
            n_micro = self.MICRO_STEPS if critical else 1
            sub_dt = dt / n_micro
            for j in range(n_micro):
                h = self.hour()
                s = self.twin.state
                meas = {"temp_c": s.temp_c, "current_a": s.current_a, "v_bus": self.sc.v_bus(h),
                        "ambient_c": self.sc.ambient(h), "omega": s.omega}
                cmd = duty_cmd if (k == 0 and j == 0) else None   # one AI command per decision
                if self.fault_hook is not None:
                    meas, cmd = self.fault_hook(self.t, meas, cmd)
                out = self.controller.apply(
                    cmd, meas["temp_c"], meas["current_a"], meas["v_bus"],
                    meas["ambient_c"], sub_dt, self.t, omega=meas["omega"],
                    estop=meas.get("estop"),
                )
                fan_ok = not self.sc.extra.get("fan_failed", False)   # fault injection
                m = self.twin.step(out.duty, sub_dt, self.sc.ambient(h), self.sc.load(h),
                                   self.sc.v_bus(h), fan_on=out.fan_on and fan_ok)
                e_wh = m["energy_wh"]
                c_rs = step_cost_rs(e_wh, self.sc.tariff(h))
                useful = min(m["units"], self.remaining)
                self.remaining -= useful
                energy += e_wh
                cost += c_rs
                needed_units += useful
                intervened |= out.intervened
                reasons_step.update(out.reasons)
                peak_t = max(peak_t, m["temp_c"])
                if m["temp_c"] > self.guard.cfg.temp_limit_c:
                    self.totals["breaches_s"] += sub_dt
                self.totals["peak_current_a"] = max(self.totals["peak_current_a"], m["current_a"])
                self.t += sub_dt
            if self.logger.enabled:
                ev = "fault_event" if out.alarm else ("guardrail_intervention" if out.intervened else "sensor_reading")
                self.logger.log_event(
                    self.t, self.hour(), ev, self.sc.mode,
                    duty_cmd=duty_cmd, duty_applied=out.duty, reason_code=out.reason_code,
                    temp_c=m["temp_c"], current_a=m["current_a"],
                    v_bus=meas["v_bus"], rpm=m["rpm_output"], alarm=out.alarm,
                )
            if self.record:
                self.trace.append(dict(t_h=self.hour(), mode=self.sc.mode,
                                       duty_cmd=duty_cmd if duty_cmd is not None else np.nan,
                                       duty=out.duty, fan=int(out.fan_on), alarm=int(out.alarm),
                                       temp_c=m["temp_c"], temp_meas_c=meas["temp_c"],
                                       current_a=m["current_a"], rpm=m["rpm_output"],
                                       power_w=m["power_w"], tariff=self.sc.tariff(h),
                                       ambient_c=self.sc.ambient(h), units_cum=self.demand - self.remaining,
                                       cost_cum=self.totals["cost_rs"] + cost,
                                       reasons="|".join(sorted(reasons_step))))

        # ---- reward ------------------------------------------------------------
        r = self.rcfg
        w_cost = r.cost_weight(self.sc.mode)
        ref_cost_unit = reference_cost_per_unit_rs(self.wh_per_unit_full, self.sc.base_tariff)
        reward = (r.k_prod * needed_units - w_cost * cost / ref_cost_unit) / self.demand
        reward -= r.w_intervention * float(intervened)
        reward -= r.w_hot * max(0.0, peak_t - self.guard.cfg.temp_soft_c) / 10.0

        self.totals["energy_wh"] += energy
        self.totals["cost_rs"] += cost
        self.totals["units"] += needed_units
        self.totals["interventions"] += int(intervened)
        self.totals["max_temp_c"] = max(self.totals["max_temp_c"], peak_t)
        self.prev_duty, self.prev_intervened = self.guard.duty, intervened

        terminated = self.t >= self.window_s - 1e-6
        if terminated:
            k_short = r.shortage_penalty(self.sc.mode)
            reward -= k_short * self.remaining / self.demand
        info = {"reasons": sorted(reasons_step), "mode": self.sc.mode}
        if terminated:
            info["episode_metrics"] = self.metrics()
        return self._obs(), float(reward), terminated, False, info

    def metrics(self) -> dict:
        t = self.totals
        return dict(mode=self.sc.mode, mode_label=MODE_LABELS.get(self.sc.mode, self.sc.mode),
                    demand_units=self.demand, units=t["units"],
                    demand_met_pct=100.0 * t["units"] / self.demand,
                    energy_wh=t["energy_wh"], cost_rs=t["cost_rs"],
                    cost_per_unit_paise=cost_per_unit_paise(t["cost_rs"], t["units"]),
                    wh_per_unit=wh_per_unit(t["energy_wh"], t["units"]),
                    interventions=t["interventions"], breach_minutes=t["breaches_s"] / 60.0,
                    max_temp_c=t["max_temp_c"], peak_current_a=t["peak_current_a"])
