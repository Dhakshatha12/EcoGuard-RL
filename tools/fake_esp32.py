"""Fake ESP32-S3 telemetry generator for testing the Hardware dashboard without hardware.

Writes protocol lines at ~5 Hz to a file or a serial port:
    R,<time_ms>,<rpm>,<current_A>,<temp_C>,<bus_V>,<pwm_pct>,<estop>

Usage:
    python tools/fake_esp32.py --out logs/fake_esp32.txt --scenario normal --duration 30
    python tools/fake_esp32.py --out logs/fake_esp32.txt --scenario rising_temp --count 50
    python tools/fake_esp32.py --port COM5 --scenario link_drop
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safe_rl_hil.serial_protocol import format_line  # noqa: E402


def generate_sample(step: int, scenario: str, no_rpm: bool = False) -> tuple[float, float, float, float, float, int]:
    """Return (rpm, current_a, temp_c, bus_v, pwm_pct, estop) for step index at 5 Hz."""
    t_s = step * 0.2
    bus_v = 24.0 + 0.08 * math.sin(t_s * 0.5)
    pwm_pct = 60.0
    estop = 0

    if scenario == "normal":
        rpm = 142.0 + 3.0 * math.sin(t_s * 0.4)
        current_a = 3.2 + 0.15 * math.cos(t_s * 0.7)
        temp_c = 42.0 + 2.5 * (1.0 - math.exp(-t_s / 30.0))
    elif scenario == "rising_temp":
        rpm = 165.0 - max(0.0, t_s - 10.0) * 1.5
        current_a = 5.4 + 0.2 * math.sin(t_s)
        temp_c = 50.0 + min(34.0, t_s * 1.6)  # crosses 65 C, 70 C, 78 C, 80 C
        if temp_c >= 78.0:
            pwm_pct = 10.0 if temp_c > 80.0 else 0.0
    elif scenario == "overcurrent":
        spike = (step % 25) in (10, 11, 12)
        current_a = 13.8 if spike else 3.3
        rpm = 0.0 if spike else 140.0
        temp_c = 48.0 + (2.0 if spike else 0.0)
        if spike:
            pwm_pct = 0.0
    elif scenario == "link_drop":
        rpm = 138.0 + 2.0 * math.sin(t_s)
        current_a = 3.1 + 0.1 * math.cos(t_s)
        temp_c = 43.0
    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")

    if no_rpm:
        rpm = float("nan")
    return rpm, current_a, temp_c, bus_v, pwm_pct, estop


def main():
    ap = argparse.ArgumentParser(description="Fake ESP32-S3 telemetry generator (~5 Hz)")
    ap.add_argument("--out", help="Output file path to append protocol lines")
    ap.add_argument("--port", help="Serial port (e.g. COM5 or /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument(
        "--scenario",
        choices=["normal", "rising_temp", "overcurrent", "link_drop"],
        default="normal",
    )
    ap.add_argument("--rate-hz", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = until Ctrl+C)")
    ap.add_argument("--count", type=int, default=0, help="Number of lines to emit (0 = unlimited)")
    ap.add_argument("--no-rpm", action="store_true", help="Emit NaN for rpm (no encoder)")
    ap.add_argument("--truncate", action="store_true", help="Truncate output file before starting")
    args = ap.parse_args()

    if not args.out and not args.port:
        ap.error("Specify either --out <file> or --port <serial_port>")

    ser = None
    out_path = Path(args.out) if args.out else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.truncate and out_path.exists():
            out_path.write_text("", encoding="utf-8")
    if args.port:
        import serial
        ser = serial.Serial(args.port, baudrate=args.baud, timeout=0.1)

    dt = 1.0 / max(args.rate_hz, 0.1)
    t0 = time.monotonic()
    step = 0
    dropped = False

    try:
        while True:
            elapsed = time.monotonic() - t0
            if args.duration > 0 and elapsed >= args.duration:
                break
            if args.count > 0 and step >= args.count:
                break

            if args.scenario == "link_drop" and not dropped and step >= 15:
                print("Simulating 5 s link drop...")
                time.sleep(5.0)
                dropped = True

            rpm, current_a, temp_c, bus_v, pwm_pct, estop = generate_sample(
                step, args.scenario, no_rpm=args.no_rpm
            )
            line = format_line(elapsed * 1000.0, rpm, current_a, temp_c, bus_v, pwm_pct, estop)

            if out_path is not None:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
            if ser is not None:
                ser.write(line.encode("utf-8"))
                ser.flush()

            step += 1
            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        if ser is not None:
            ser.close()


if __name__ == "__main__":
    main()
