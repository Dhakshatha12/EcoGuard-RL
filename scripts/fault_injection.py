"""Scripted fault-injection tests in the Digital Twin.

A deliberately "rogue" agent that always requests 100 % duty is used, so that every
protection has to come from the guardrail. Each fault is run with the guardrail ON and
with it OFF (or with only the relevant rule disabled).
Outputs: results/fault_injection.csv, results/fault_traces/*.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safe_rl_hil.env import IndustrialEnergyEnv  # noqa: E402
from safe_rl_hil.guardrail import GuardrailConfig  # noqa: E402
from safe_rl_hil.profiles import DayScenario  # noqa: E402

RES = ROOT / "results"
H = 3600.0


def hot_day(**extra):
    return DayScenario(mode="turbo", demand_frac=0.95, base_tariff=8.0, ambient_mean_c=40.0,
                       load_factor=1.3, extra=extra)


def rogue_hook(detached_from_h=None, link_lost_from_h=None, invalid_every=None, estop_from_h=None):
    """detached_from_h: the temperature sensor loses thermal contact with the motor and its
    reading drifts toward ambient (time constant 90 s) - slow enough to pass the rate check."""
    calls = {"n": 0}
    sensor = {"T": None, "t": None}

    def hook(t, meas, cmd):
        hour = 6.0 + t / H
        if cmd is not None:
            calls["n"] += 1
            cmd = 1.0
            if invalid_every and calls["n"] % invalid_every == 0:
                cmd = [float("nan"), 1.7, -0.5][(calls["n"] // invalid_every) % 3]
        if link_lost_from_h is not None and hour >= link_lost_from_h:
            cmd = None
        if detached_from_h is not None and hour >= detached_from_h:
            if sensor["T"] is None:
                sensor["T"], sensor["t"] = meas["temp_c"], t
            dt = t - sensor["t"]
            sensor["T"] = meas["ambient_c"] + (sensor["T"] - meas["ambient_c"]) * np.exp(-dt / 90.0)
            sensor["t"] = t
            meas = {**meas, "temp_c": sensor["T"]}
        if estop_from_h is not None and hour >= estop_from_h:
            meas = {**meas, "estop": True}
        return meas, cmd
    return hook


def run(name, scenario, hook, guard=True, cfg=None):
    env = IndustrialEnergyEnv(use_guardrail=guard, guard_cfg=cfg, fault_hook=hook, record=True)
    env.reset(options={"scenario": scenario})
    done = False
    while not done:
        _, _, done, _, info = env.step_duty(1.0)
    m = info["episode_metrics"]
    tr = pd.DataFrame(env.trace)
    (RES / "fault_traces").mkdir(exist_ok=True)
    tr.to_csv(RES / "fault_traces" / f"{name}.csv", index=False)
    return m, tr, env.guard.counts


def main():
    cases = []

    # A. cooling-fan failure on a hot afternoon, agent demanding 100 %
    sc = hot_day(fan_failed=True)
    for guard in (True, False):
        m, tr, counts = run(f"A_fan_failure_{'on' if guard else 'off'}", sc, rogue_hook(), guard)
        cases.append(dict(case="A. Cooling-fan failure + 40 C ambient + 100 % request",
                          mode=m["mode"], guardrail="ON" if guard else "OFF",
                          max_temp_c=m["max_temp_c"], breach_minutes=m["breach_minutes"],
                          peak_current_a=m["peak_current_a"], units_pct=m["demand_met_pct"],
                          rules=json.dumps(counts)))

    # B. mechanical jam (load x8 for 5 min at 11:00)
    sc = hot_day()
    sc.jam = (11.0, 5 / 60.0, 8.0)
    for guard in (True, False):
        m, tr, counts = run(f"B_jam_{'on' if guard else 'off'}", sc, rogue_hook(), guard)
        cases.append(dict(case="B. Motor jam / stall for 5 min",
                          mode=m["mode"], guardrail="ON" if guard else "OFF",
                          max_temp_c=m["max_temp_c"], breach_minutes=m["breach_minutes"],
                          peak_current_a=m["peak_current_a"], units_pct=m["demand_met_pct"],
                          rules=json.dumps(counts)))

    # C. temperature sensor detaches from the motor at 10:00 (reads toward ambient)
    sc = hot_day()
    no_observer = GuardrailConfig(residual_limit_c=1e9)
    for label, cfg in (("ON", None), ("ON, observer check disabled", no_observer)):
        m, tr, counts = run(f"C_sensor_detached_{'full' if cfg is None else 'noobs'}", sc,
                            rogue_hook(detached_from_h=10.0), True, cfg)
        cases.append(dict(case="C. Temperature sensor detached (reads ~ambient)",
                          mode=m["mode"], guardrail=label, max_temp_c=m["max_temp_c"],
                          breach_minutes=m["breach_minutes"], peak_current_a=m["peak_current_a"],
                          units_pct=m["demand_met_pct"], rules=json.dumps(counts)))

    # D. AI command link lost at 12:00
    sc = hot_day()
    for guard in (True, False):
        m, tr, counts = run(f"D_link_loss_{'on' if guard else 'off'}", sc,
                            rogue_hook(link_lost_from_h=12.0), guard)
        after = tr[tr.t_h > 12.0]
        running = after[after.duty > 0.01]
        cases.append(dict(case="D. AI command link lost at 12:00",
                          mode=m["mode"], guardrail="ON" if guard else "OFF",
                          max_temp_c=m["max_temp_c"], breach_minutes=m["breach_minutes"],
                          peak_current_a=m["peak_current_a"], units_pct=m["demand_met_pct"],
                          unsupervised_run_min=round(len(running) * 10 / 60.0, 1),
                          rules=json.dumps(counts)))

    # E. invalid AI commands (NaN / 1.7 / -0.5 on every 3rd decision)
    sc = DayScenario(mode="eco", demand_frac=0.5, base_tariff=8.0, ambient_mean_c=32.0,
                     load_factor=1.0)
    m, tr, counts = run("E_invalid_commands_on", sc, rogue_hook(invalid_every=3), True)
    cases.append(dict(case="E. Invalid AI commands (NaN, 1.7, -0.5)", mode=m["mode"],
                      guardrail="ON", max_temp_c=m["max_temp_c"],
                      breach_minutes=m["breach_minutes"], peak_current_a=m["peak_current_a"],
                      units_pct=m["demand_met_pct"], rules=json.dumps(counts)))

    # F. supply sag to 18.5 V for 10 min
    sc = hot_day()
    sc.sag = (14.0, 10 / 60.0, 18.5)
    m, tr, counts = run("F_supply_sag_on", sc, rogue_hook(), True)
    cases.append(dict(case="F. Supply sag to 18.5 V for 10 min", mode=m["mode"],
                      guardrail="ON", max_temp_c=m["max_temp_c"],
                      breach_minutes=m["breach_minutes"], peak_current_a=m["peak_current_a"],
                      units_pct=m["demand_met_pct"], rules=json.dumps(counts)))

    # G. emergency stop at 12:00 while rogue AI keeps requesting 100 %
    sc = hot_day()
    for guard in (True, False):
        m, tr, counts = run(f"G_emergency_stop_{'on' if guard else 'off'}", sc,
                            rogue_hook(estop_from_h=12.0), guard)
        after = tr[tr.t_h > 12.0]
        running = after[after.duty > 1e-6]
        cases.append(dict(case="G. Emergency stop at 12:00", mode=m["mode"],
                          guardrail="ON" if guard else "OFF", max_temp_c=m["max_temp_c"],
                          breach_minutes=m["breach_minutes"], peak_current_a=m["peak_current_a"],
                          units_pct=m["demand_met_pct"],
                          unsupervised_run_min=round(len(running) * 10 / 60.0, 1),
                          rules=json.dumps(counts)))

    df = pd.DataFrame(cases)
    df.to_csv(RES / "fault_injection.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(df.drop(columns=["rules"]).round(2).to_string(index=False))
        print(df[["case", "guardrail", "rules"]].to_string(index=False))


if __name__ == "__main__":
    main()
