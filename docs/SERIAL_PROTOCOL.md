# ESP32-S3 Serial Telemetry & Command Protocol

This document defines the ASCII line protocol between the ESP32-S3 firmware and the Python host (`src/safe_rl_hil/serial_protocol.py`).

## 1. Telemetry Line (ESP32-S3 -> Host)

One reading per line, comma-separated, terminated by `\n`:

```text
R,<time_ms>,<rpm>,<current_A>,<temp_C>,<bus_V>,<pwm_pct>,<estop>
```

| Field | Type | Valid Range | Missing Value | Notes |
|---|---|---|---|---|
| `R` | literal | `R` | - | Record prefix |
| `time_ms` | float/int | `>= 0` | not allowed | ESP32 `millis()` timestamp |
| `rpm` | float | `>= 0` | `NaN` | Output shaft RPM (`NaN` if no encoder) |
| `current_A` | float | `0` to `30` | `NaN` | Armature current in Amperes |
| `temp_C` | float | `-20` to `150` | `NaN` | Motor body temperature in °C |
| `bus_V` | float | `0` to `40` | `NaN` | DC bus voltage in Volts |
| `pwm_pct` | float | `0` to `100` | `NaN` | Applied PWM duty in % |
| `estop` | int | `0` or `1` | not allowed | `1` when emergency stop is latched |

Example:
```text
R,12400,142.50,3.120,41.80,24.05,55.00,0
R,12600,NaN,3.115,41.82,24.04,55.00,0
```

Any line with wrong field count, non-numeric fields, or values outside the valid ranges above is rejected by `parse_line()`.

## 2. Command Line (Host -> ESP32-S3)

Every command is validated by `SafetyGuardrail` before transmission:

```text
C,<pwm_pct>,<mode>,<estop>
```

- `pwm_pct`: `0.00` to `100.00` (forced to `0.00` if guardrail trips, E-stop is active, or link timeout `> 2.0 s` occurs).
- `mode`: `eco`, `normal`, or `turbo`.
- `estop`: `0` or `1`.
