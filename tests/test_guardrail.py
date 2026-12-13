"""Unit tests for the Safety Guardrail rules (reference model for ESP32-S3 firmware)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from safe_rl_hil.guardrail import GuardrailConfig, SafetyGuardrail  # noqa: E402

NOMINAL = dict(temp_c=40.0, current_a=3.0, v_bus=24.0, ambient_c=35.0)


def settle(g, cmd, steps=200, dt=1.0, t0=0.0, **meas):
    """Feed the same measurements for a while so the ramp limit is not the active rule."""
    m = {**NOMINAL, **meas}
    g.t_est = m["temp_c"]          # observer agrees with the sensor in these tests
    g.last_temp = m["temp_c"]
    out = None
    for k in range(steps):
        out = g.filter(cmd if k == 0 else None, dt=dt, t_now=t0 + k * dt, **m)
        g.t_est = m["temp_c"]
    return out


def test_out_of_range_commands_are_clamped():
    g = SafetyGuardrail()
    assert settle(g, 1.7).duty <= 1.0
    g = SafetyGuardrail()
    assert settle(g, -0.4).duty == 0.0


def test_nan_command_is_rejected_and_last_valid_kept():
    g = SafetyGuardrail()
    settle(g, 0.5)
    out = g.filter(float("nan"), dt=1.0, t_now=500.0, **NOMINAL)
    assert "invalid_command" in out.reasons and out.alarm
    assert out.duty == pytest.approx(0.5)


def test_ramp_limit_soft_start():
    g = SafetyGuardrail()
    out = g.filter(1.0, dt=1.0, t_now=0.0, **NOMINAL)
    assert out.duty == pytest.approx(GuardrailConfig().ramp_per_s * 1.0)


def test_thermal_derating_between_70_and_78C():
    g = SafetyGuardrail()
    out = settle(g, 1.0, temp_c=74.0)
    assert "thermal_derate" in out.reasons
    assert out.duty == pytest.approx(1.0 - 0.5 * (1.0 - 0.30), abs=1e-6)
    assert out.fan_on


def test_thermal_trip_latches_until_cooled():
    g = SafetyGuardrail()
    out = settle(g, 1.0, temp_c=78.5, steps=5)
    assert out.duty == 0.0 and "thermal_trip" in out.reasons and out.alarm
    out = settle(g, 1.0, temp_c=70.0, steps=5, t0=10)      # still hot: stays tripped
    assert out.duty == 0.0
    out = settle(g, 1.0, temp_c=64.0, steps=100, t0=20)    # cooled: restart with ramp
    assert out.duty > 0.0 and not g.thermal_trip


def test_stall_current_cuts_immediately_and_locks_out():
    g = SafetyGuardrail()
    settle(g, 0.8)
    out = g.filter(None, dt=1.0, t_now=300.0, **{**NOMINAL, "current_a": 30.0})
    assert out.duty == 0.0 and "stall_cutoff" in out.reasons
    out = g.filter(None, dt=1.0, t_now=330.0, **NOMINAL)    # inside 60 s lockout
    assert out.duty == 0.0
    out = g.filter(0.8, dt=1.0, t_now=400.0, **NOMINAL)     # after lockout: ramps again
    assert 0.0 < out.duty <= 0.03


def test_overcurrent_steps_duty_down():
    g = SafetyGuardrail()
    settle(g, 0.9)
    out = g.filter(None, dt=1.0, t_now=300.0, **{**NOMINAL, "current_a": 7.5})
    assert "overcurrent_derate" in out.reasons
    assert out.duty == pytest.approx(0.8 * 0.9, abs=1e-6)


@pytest.mark.parametrize("v", [18.5, 28.0])
def test_supply_voltage_window(v):
    g = SafetyGuardrail()
    settle(g, 0.6)
    out = g.filter(None, dt=1.0, t_now=300.0, **{**NOMINAL, "v_bus": v})
    assert out.duty == 0.0 and "supply_voltage_fault" in out.reasons


def test_watchdog_stops_motor_when_commands_stop():
    cfg = GuardrailConfig(watchdog_s=2.0)
    g = SafetyGuardrail(cfg)
    out = settle(g, 0.6, steps=2)
    assert out.duty > 0.0
    out = g.filter(None, dt=1.0, t_now=5.0, **NOMINAL)
    assert out.duty == 0.0 and "watchdog_timeout" in out.reasons


def test_temperature_sensor_out_of_range_triggers_limp_home():
    g = SafetyGuardrail()
    settle(g, 1.0)
    out = g.filter(None, dt=1.0, t_now=300.0, **{**NOMINAL, "temp_c": 185.0})
    assert "temp_sensor_fault" in out.reasons
    assert out.duty <= GuardrailConfig().sensor_fault_duty + 1e-9


def test_stuck_temperature_sensor_detected_by_thermal_observer():
    """Sensor frozen at 40 C while a heavy current flows: the observer estimate diverges."""
    g = SafetyGuardrail()
    g.reset(temp_init_c=40.0)
    detected_at = None
    for k in range(3600):
        out = g.filter(1.0 if k == 0 else None, temp_c=40.0, current_a=6.0, v_bus=24.0,
                       ambient_c=35.0, dt=1.0, t_now=float(k))
        if "temp_sensor_fault" in out.reasons:
            detected_at = k
            break
    assert detected_at is not None and detected_at < 900
    assert g.duty <= GuardrailConfig().sensor_fault_duty + 1e-9


def test_fan_hysteresis():
    g = SafetyGuardrail()
    assert settle(g, 0.5, temp_c=56.0, steps=3).fan_on
    assert settle(g, 0.5, temp_c=52.0, steps=3, t0=10).fan_on      # inside hysteresis band
    assert not settle(g, 0.5, temp_c=49.0, steps=3, t0=20).fan_on


def test_reading_above_model_raises_cooling_alarm_without_limp_home():
    """Fan failure: the sensor reads hotter than the observer expects -> alarm + derate on
    the measured value, but no limp-home cap (the measurement is still trusted)."""
    g = SafetyGuardrail()
    g.reset(temp_init_c=62.0)
    out = None
    for k in range(700):
        out = g.filter(0.6 if k == 0 else None, temp_c=62.0, current_a=1.0, v_bus=24.0,
                       ambient_c=35.0, dt=1.0, t_now=float(k))
    assert "cooling_or_model_mismatch" in out.reasons and out.alarm and out.fan_on
    assert not g.sensor_fault
    assert out.duty == pytest.approx(0.6)


def test_emergency_stop_cuts_immediately_and_cannot_be_overridden():
    g = SafetyGuardrail()
    out = settle(g, 0.8)
    assert out.duty == pytest.approx(0.8)

    g.trigger_estop()
    for step in range(5):
        out = g.filter(1.0, dt=1.0, t_now=300.0 + step, **NOMINAL)
        assert out.duty == 0.0
        assert "emergency_stop" in out.reasons
        assert out.alarm and out.intervened

    g.clear_estop()
    out = g.filter(0.8, dt=1.0, t_now=310.0, **NOMINAL)
    assert 0.0 < out.duty <= GuardrailConfig().ramp_per_s + 1e-9


def test_high_temperature_derate_and_trip_direct():
    g = SafetyGuardrail()
    assert settle(g, 1.0, temp_c=68.0).duty == pytest.approx(1.0)
    out_derate = settle(g, 1.0, temp_c=74.0, t0=300.0)
    assert "thermal_derate" in out_derate.reasons
    assert 0.30 <= out_derate.duty < 1.0

    out_trip = settle(g, 1.0, temp_c=78.0, steps=5, t0=600.0)
    assert out_trip.duty == 0.0
    assert "thermal_trip" in out_trip.reasons and out_trip.alarm

    # Still above temp_resume_c (65 C) -> remains tripped
    assert settle(g, 1.0, temp_c=70.0, steps=5, t0=700.0).duty == 0.0
    # Cooled below temp_resume_c -> clears trip and resumes
    assert settle(g, 1.0, temp_c=64.0, steps=100, t0=800.0).duty > 0.0


@pytest.mark.parametrize("temp_c,expected_duty,expected_reason", [
    (69.0, 1.0, None),
    (70.0, 1.0, None),
    (78.0, 0.0, "thermal_trip"),
    (79.0, 0.0, "thermal_trip"),
    (80.0, 0.0, "thermal_trip"),
    (81.0, 0.10, "thermal_limit_cooling"),
])
def test_thermal_thresholds_exact(temp_c, expected_duty, expected_reason):
    g = SafetyGuardrail()
    out = settle(g, 1.0, temp_c=temp_c)
    assert out.duty == pytest.approx(expected_duty, abs=1e-6)
    if expected_reason is None:
        assert not out.intervened
        assert not out.alarm
    else:
        assert expected_reason in out.reasons
        assert out.intervened
        assert out.alarm
        assert out.fan_on
