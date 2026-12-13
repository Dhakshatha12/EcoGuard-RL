"""Unit tests for energy_calculation, motor_controller, and SimulationLogger."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from safe_rl_hil.energy_calculation import (  # noqa: E402
    cost_per_unit_paise,
    cost_reduction_pct,
    reference_cost_per_unit_rs,
    step_cost_rs,
    step_energy_wh,
    wh_per_unit,
)
from safe_rl_hil.env import IndustrialEnergyEnv  # noqa: E402
from safe_rl_hil.guardrail import SafetyGuardrail  # noqa: E402
from safe_rl_hil.logger import SimulationLogger  # noqa: E402
from safe_rl_hil.motor_controller import MotorController  # noqa: E402
from safe_rl_hil.profiles import DayScenario  # noqa: E402


def test_energy_and_cost_calculations():
    e_wh = step_energy_wh(power_w=120.0, dt_s=300.0)
    assert e_wh == pytest.approx(10.0)
    c_rs = step_cost_rs(e_wh, tariff_rs_per_kwh=8.0)
    assert c_rs == pytest.approx(0.08)
    assert wh_per_unit(100.0, 200.0) == pytest.approx(0.5)
    assert cost_per_unit_paise(1.0, 200.0) == pytest.approx(0.5)
    assert cost_reduction_pct(0.30, 0.40) == pytest.approx(25.0)
    assert cost_reduction_pct(0.30, 0.0) == 0.0
    assert reference_cost_per_unit_rs(0.5, 8.0) == pytest.approx(0.004)


def test_motor_controller_returns_decision_and_reason_code():
    ctrl = MotorController(SafetyGuardrail())
    ctrl.reset(temp_init_c=40.0)
    assert ctrl.action_to_duty([-1.0]) == pytest.approx(0.0)
    assert ctrl.action_to_duty([1.0]) == pytest.approx(1.0)
    assert ctrl.action_to_duty([0.0]) == pytest.approx(0.5)

    ok = ctrl.apply(0.5, temp_c=40.0, current_a=2.0, v_bus=24.0, ambient_c=30.0, dt=1.0, t_now=0.0)
    assert ok.reason_code == "OK" and not ok.intervened

    ctrl.trigger_estop()
    stopped = ctrl.apply(0.9, temp_c=40.0, current_a=2.0, v_bus=24.0, ambient_c=30.0, dt=1.0, t_now=1.0)
    assert stopped.duty == 0.0
    assert "emergency_stop" in stopped.reason_code
    assert stopped.alarm and stopped.intervened


def test_simulation_logger_writes_csv_when_enabled(tmp_path):
    logger = SimulationLogger(log_dir=tmp_path, enabled=False)
    logger.log_event(0.0, 6.0, "sensor_reading", "eco")
    assert not (tmp_path / "simulation_log.csv").exists()

    env = IndustrialEnergyEnv(log_enabled=True, log_dir=str(tmp_path))
    sc = DayScenario(mode="normal", demand_frac=0.5, base_tariff=8.0, ambient_mean_c=30.0, load_factor=1.0)
    env.reset(options={"scenario": sc})
    env.step_duty(0.6)
    log_file = tmp_path / "simulation_log.csv"
    assert log_file.exists()
    with open(log_file, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 2
    assert rows[0]["event_type"] == "mode_change"
    assert rows[0]["mode"] == "normal"
