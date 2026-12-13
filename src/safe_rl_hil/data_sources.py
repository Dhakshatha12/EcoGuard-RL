"""Unified data-source interface for Digital Twin, PySerial hardware, and Test Feed."""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from pathlib import Path

from .config import DEFAULT_CONFIG
from .env import IndustrialEnergyEnv
from .guardrail import SafetyGuardrail
from .serial_protocol import Reading, format_command, parse_line


class DataSource(ABC):
    """Common interface shared by Simulated, Serial, and TestFeed sources."""

    @abstractmethod
    def next_reading(self) -> Reading | None:
        """Fetch/advance to the next telemetry reading, or None if none available."""

    @abstractmethod
    def status(self) -> str:
        """Return current source status label."""

    @abstractmethod
    def send_command(self, pwm_pct: float, mode: str) -> float:
        """Validate command through SafetyGuardrail and dispatch it. Returns applied pwm_pct."""


class SimulatedSource(DataSource):
    """Wraps IndustrialEnergyEnv for Digital Twin simulation."""

    def __init__(self, env: IndustrialEnergyEnv | None = None, mode: str = "eco"):
        self.env = env or IndustrialEnergyEnv(mode=mode, record=True)
        self._pending_pwm_pct: float = 0.0
        self._mode: str = mode
        self._last_reading: Reading | None = None
        self._last_reward: float | None = None
        self._last_info: dict = {}

    def status(self) -> str:
        return "SIMULATED"

    def send_command(self, pwm_pct: float, mode: str) -> float:
        self._mode = mode
        self._pending_pwm_pct = float(pwm_pct)
        _, reward, _, _, info = self.env.step_duty(self._pending_pwm_pct / 100.0)
        self._last_reward = float(reward)
        self._last_info = info
        tr = self.env.trace[-1]
        s = self.env.twin.state
        self._last_reading = Reading(
            time_ms=self.env.t * 1000.0,
            rpm=float(tr["rpm"]),
            current_a=float(tr["current_a"]),
            temp_c=float(tr["temp_c"]),
            bus_v=float(s.v_bus),
            pwm_pct=float(tr["duty"]) * 100.0,
            estop=1 if self.env.guard.estop_active else 0,
        )
        return self._last_reading.pwm_pct

    def next_reading(self) -> Reading | None:
        return self._last_reading


class SerialSource(DataSource):
    """Reads protocol lines from an ESP32-S3 over PySerial and enforces SafetyGuardrail."""

    TIMEOUT_S = 2.0

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = 115200,
        serial_conn=None,
        guardrail: SafetyGuardrail | None = None,
        clock=time.monotonic,
    ):
        self.port = port
        self.baudrate = baudrate
        self.guard = guardrail or SafetyGuardrail(DEFAULT_CONFIG.guardrail)
        self._clock = clock
        self._conn = serial_conn
        if self._conn is None and port is not None:
            import serial  # lazy import so tests/sim run without opening hardware
            self._conn = serial.Serial(port, baudrate=baudrate, timeout=0.1)

        self._last_reading: Reading | None = None
        self._last_valid_ts: float | None = None
        self._last_wall_time: float | None = None
        self._last_error: str | None = None
        self._last_sent_cmd: str | None = None
        self._last_reasons: list[str] = []
        self._last_alarm: bool = False
        self._estop_requested: bool = False
        self._start_ts: float = self._clock()

    def trigger_estop(self):
        self._estop_requested = True
        self.guard.trigger_estop()

    def clear_estop(self):
        self._estop_requested = False
        self.guard.clear_estop()

    def last_reading_age_s(self) -> float | None:
        if self._last_valid_ts is None:
            return None
        return max(0.0, self._clock() - self._last_valid_ts)

    def last_reading_wall_time(self) -> float | None:
        return self._last_wall_time

    def status(self) -> str:
        if self._conn is None or self._last_valid_ts is None:
            return "NO DATA"
        if (self._clock() - self._last_valid_ts) > self.TIMEOUT_S:
            return "NO DATA"
        return "HARDWARE LIVE"

    def next_reading(self) -> Reading | None:
        if self._conn is None:
            return None
        latest: Reading | None = None
        # Drain all currently buffered lines so the UI stays on the freshest reading
        while True:
            in_waiting = getattr(self._conn, "in_waiting", 1)
            if in_waiting == 0:
                break
            raw = self._conn.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
            parsed = parse_line(line)
            if isinstance(parsed, Reading):
                latest = parsed
                self._last_reading = parsed
                self._last_valid_ts = self._clock()
                self._last_wall_time = time.time()
                self._last_error = None
            else:
                self._last_error = parsed
            if not hasattr(self._conn, "in_waiting"):
                break
        return latest

    def send_command(self, pwm_pct: float, mode: str) -> float:
        now = self._clock()
        t_rel = now - self._start_ts
        if self.status() != "HARDWARE LIVE" or self._last_reading is None:
            # Link timeout / no data -> force 0% output
            applied_pct = 0.0
            self._last_reasons = ["no_data_timeout"]
            self._last_alarm = True
        else:
            r = self._last_reading
            omega = 0.0 if math.isnan(r.rpm) else (r.rpm * 20.0 * 2.0 * math.pi / 60.0)
            current_a = 0.0 if math.isnan(r.current_a) else r.current_a
            v_bus = DEFAULT_CONFIG.guardrail.v_min if math.isnan(r.bus_v) else r.bus_v
            temp_c = r.temp_c  # NaN triggers temp_sensor_fault in SafetyGuardrail
            estop = bool(self._estop_requested or r.estop == 1)
            out = self.guard.filter(
                cmd=float(pwm_pct) / 100.0,
                temp_c=temp_c,
                current_a=current_a,
                v_bus=v_bus,
                ambient_c=30.0,
                dt=0.5,
                t_now=t_rel,
                omega=omega,
                estop=estop,
            )
            applied_pct = out.duty * 100.0
            self._last_reasons = list(out.reasons)
            self._last_alarm = out.alarm

        cmd_str = format_command(applied_pct, mode, estop=self._estop_requested)
        self._last_sent_cmd = cmd_str
        if self._conn is not None:
            self._conn.write(cmd_str.encode("utf-8"))
        return applied_pct

    def close(self):
        if self._conn is not None and hasattr(self._conn, "close"):
            self._conn.close()


class TestFeedSource(DataSource):
    """Reads protocol lines from a file (e.g. written by tools/fake_esp32.py)."""

    __test__ = False
    TIMEOUT_S = 2.0

    def __init__(
        self,
        feed_path: str | Path,
        guardrail: SafetyGuardrail | None = None,
        clock=time.monotonic,
    ):
        self.feed_path = Path(feed_path)
        self.guard = guardrail or SafetyGuardrail(DEFAULT_CONFIG.guardrail)
        self._clock = clock
        self._offset: int = 0
        self._last_reading: Reading | None = None
        self._last_valid_ts: float | None = None
        self._last_wall_time: float | None = None
        self._last_error: str | None = None
        self._last_sent_cmd: str | None = None
        self._last_reasons: list[str] = []
        self._last_alarm: bool = False
        self._estop_requested: bool = False
        self._start_ts: float = self._clock()

    def trigger_estop(self):
        self._estop_requested = True
        self.guard.trigger_estop()

    def clear_estop(self):
        self._estop_requested = False
        self.guard.clear_estop()

    def last_reading_age_s(self) -> float | None:
        if self._last_valid_ts is None:
            return None
        return max(0.0, self._clock() - self._last_valid_ts)

    def last_reading_wall_time(self) -> float | None:
        return self._last_wall_time

    def status(self) -> str:
        if self._last_valid_ts is None:
            return "NO DATA"
        if (self._clock() - self._last_valid_ts) > self.TIMEOUT_S:
            return "NO DATA"
        return "TEST FEED (not hardware)"

    def next_reading(self) -> Reading | None:
        if not self.feed_path.exists():
            return None
        size = self.feed_path.stat().st_size
        if size < self._offset:
            self._offset = 0  # file was truncated/restarted
        if size == self._offset:
            return None
        latest: Reading | None = None
        with open(self.feed_path, "r", encoding="utf-8") as f:
            f.seek(self._offset)
            for line in f:
                parsed = parse_line(line)
                if isinstance(parsed, Reading):
                    latest = parsed
                    self._last_reading = parsed
                    self._last_valid_ts = self._clock()
                    self._last_wall_time = time.time()
                    self._last_error = None
                elif line.strip():
                    self._last_error = parsed
            self._offset = f.tell()
        return latest

    def send_command(self, pwm_pct: float, mode: str) -> float:
        t_rel = self._clock() - self._start_ts
        if self.status() != "TEST FEED (not hardware)" or self._last_reading is None:
            applied_pct = 0.0
            self._last_reasons = ["no_data_timeout"]
            self._last_alarm = True
        else:
            r = self._last_reading
            omega = 0.0 if math.isnan(r.rpm) else (r.rpm * 20.0 * 2.0 * math.pi / 60.0)
            current_a = 0.0 if math.isnan(r.current_a) else r.current_a
            v_bus = 24.0 if math.isnan(r.bus_v) else r.bus_v
            estop = bool(self._estop_requested or r.estop == 1)
            out = self.guard.filter(
                cmd=float(pwm_pct) / 100.0,
                temp_c=r.temp_c,
                current_a=current_a,
                v_bus=v_bus,
                ambient_c=30.0,
                dt=0.5,
                t_now=t_rel,
                omega=omega,
                estop=estop,
            )
            applied_pct = out.duty * 100.0
            self._last_reasons = list(out.reasons)
            self._last_alarm = out.alarm

        self._last_sent_cmd = format_command(applied_pct, mode, estop=self._estop_requested)
        return applied_pct
