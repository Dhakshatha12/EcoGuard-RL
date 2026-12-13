"""CSV simulation logger for sensor readings, guardrail events, mode changes, and faults."""
from __future__ import annotations

import csv
from pathlib import Path


class SimulationLogger:
    """Writes simulated telemetry and safety events to CSV files in logs/."""

    FIELDS = [
        "sim_time_s", "sim_time_h", "event_type", "mode",
        "duty_cmd", "duty_applied", "reason_code",
        "temp_c", "current_a", "v_bus", "rpm", "alarm",
    ]

    def __init__(self, log_dir: str | Path = "logs", enabled: bool = False,
                 filename: str = "simulation_log.csv"):
        self.enabled = enabled
        self.log_dir = Path(log_dir)
        self.path = self.log_dir / filename
        self._initialized = False

    def _ensure_header(self):
        if not self.enabled or self._initialized:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        if write_header:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.FIELDS)
        self._initialized = True

    def log_event(self, sim_time_s: float, sim_time_h: float, event_type: str,
                  mode: str, duty_cmd: float | None = None, duty_applied: float = 0.0,
                  reason_code: str = "OK", temp_c: float = 0.0, current_a: float = 0.0,
                  v_bus: float = 24.0, rpm: float = 0.0, alarm: bool = False):
        if not self.enabled:
            return
        self._ensure_header()
        row = [
            round(sim_time_s, 3), round(sim_time_h, 5), event_type, mode,
            "" if duty_cmd is None else round(float(duty_cmd), 4),
            round(float(duty_applied), 4), reason_code,
            round(float(temp_c), 3), round(float(current_a), 3),
            round(float(v_bus), 3), round(float(rpm), 2), int(bool(alarm)),
        ]
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
