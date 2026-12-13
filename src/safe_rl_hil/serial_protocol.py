"""Serial line protocol parser and formatter for ESP32-S3 HIL telemetry.

Line format (one reading per line, comma-separated, ending with newline):
    R,<time_ms>,<rpm>,<current_A>,<temp_C>,<bus_V>,<pwm_pct>,<estop 0 or 1>

Missing sensor values are encoded as NaN (for example, rpm=NaN if no encoder).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    """Parsed telemetry reading from the ESP32-S3 or test feed."""
    time_ms: float
    rpm: float
    current_a: float
    temp_c: float
    bus_v: float
    pwm_pct: float
    estop: int


def _parse_float(token: str, field_name: str, allow_nan: bool = True) -> tuple[float | None, str | None]:
    s = token.strip()
    if not s:
        return None, f"empty value for {field_name}"
    try:
        val = float(s)
    except ValueError:
        return None, f"non-numeric value for {field_name}: {s!r}"
    if math.isinf(val):
        return None, f"infinite value for {field_name}"
    if math.isnan(val) and not allow_nan:
        return None, f"NaN not allowed for {field_name}"
    return val, None


def parse_line(line: str) -> Reading | str:
    """Parse one protocol line. Returns a Reading on success or an error string on failure."""
    raw = line.strip()
    if not raw:
        return "empty line"
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 8:
        return f"wrong field count: expected 8, got {len(parts)}"
    if parts[0] != "R":
        return f"invalid record prefix: expected 'R', got {parts[0]!r}"

    time_ms, err = _parse_float(parts[1], "time_ms", allow_nan=False)
    if err:
        return err
    assert time_ms is not None
    if time_ms < 0.0:
        return f"time_ms out of range: {time_ms}"

    rpm, err = _parse_float(parts[2], "rpm", allow_nan=True)
    if err:
        return err
    assert rpm is not None
    if not math.isnan(rpm) and rpm < 0.0:
        return f"rpm out of range: {rpm}"

    current_a, err = _parse_float(parts[3], "current_A", allow_nan=True)
    if err:
        return err
    assert current_a is not None
    if not math.isnan(current_a) and not (0.0 <= current_a <= 30.0):
        return f"current_A outside 0..30 A: {current_a}"

    temp_c, err = _parse_float(parts[4], "temp_C", allow_nan=True)
    if err:
        return err
    assert temp_c is not None
    if not math.isnan(temp_c) and not (-20.0 <= temp_c <= 150.0):
        return f"temp_C outside -20..150 C: {temp_c}"

    bus_v, err = _parse_float(parts[5], "bus_V", allow_nan=True)
    if err:
        return err
    assert bus_v is not None
    if not math.isnan(bus_v) and not (0.0 <= bus_v <= 40.0):
        return f"bus_V outside 0..40 V: {bus_v}"

    pwm_pct, err = _parse_float(parts[6], "pwm_pct", allow_nan=True)
    if err:
        return err
    assert pwm_pct is not None
    if not math.isnan(pwm_pct) and not (0.0 <= pwm_pct <= 100.0):
        return f"pwm_pct outside 0..100 %: {pwm_pct}"

    estop_f, err = _parse_float(parts[7], "estop", allow_nan=False)
    if err:
        return err
    assert estop_f is not None
    if estop_f not in (0.0, 1.0):
        return f"estop must be 0 or 1, got {parts[7]!r}"

    return Reading(
        time_ms=time_ms,
        rpm=rpm,
        current_a=current_a,
        temp_c=temp_c,
        bus_v=bus_v,
        pwm_pct=pwm_pct,
        estop=int(estop_f),
    )


def format_line(time_ms: float, rpm: float, current_a: float, temp_c: float,
                bus_v: float, pwm_pct: float, estop: int) -> str:
    """Format a telemetry reading as a protocol line ending with newline."""
    def fmt(v: float, dec: int) -> str:
        return "NaN" if math.isnan(v) else f"{v:.{dec}f}"

    return (
        f"R,{int(round(time_ms))},{fmt(rpm, 2)},{fmt(current_a, 3)},"
        f"{fmt(temp_c, 2)},{fmt(bus_v, 2)},{fmt(pwm_pct, 2)},{1 if estop else 0}\n"
    )


def format_command(pwm_pct: float, mode: str, estop: bool = False) -> str:
    """Format a host-to-ESP32 command line."""
    return f"C,{pwm_pct:.2f},{mode},{1 if estop else 0}\n"
