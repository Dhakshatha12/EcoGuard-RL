"""Unit tests for serial_protocol and data_sources."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from safe_rl_hil.data_sources import SerialSource, TestFeedSource  # noqa: E402
from safe_rl_hil.serial_protocol import Reading, format_line, parse_line  # noqa: E402


class FakeClock:
    def __init__(self, t0: float = 100.0):
        self.t = t0

    def __call__(self) -> float:
        return self.t


class FakeSerial:
    def __init__(self, lines=()):
        self._lines = [l.encode("utf-8") if isinstance(l, str) else l for l in lines]
        self.written: list[str] = []

    @property
    def in_waiting(self) -> int:
        return len(self._lines)

    def readline(self) -> bytes:
        return self._lines.pop(0) if self._lines else b""

    def write(self, data: bytes):
        self.written.append(data.decode("utf-8"))


def test_parse_line_valid_and_nan_fields():
    r = parse_line("R,1200,142.5,3.25,41.2,24.0,55.0,0\n")
    assert isinstance(r, Reading)
    assert r.time_ms == 1200.0 and r.rpm == pytest.approx(142.5)
    assert r.current_a == pytest.approx(3.25) and r.estop == 0

    r_nan = parse_line("R,1400,NaN,3.10,41.5,24.0,55.0,1\n")
    assert isinstance(r_nan, Reading)
    assert math.isnan(r_nan.rpm) and r_nan.estop == 1


@pytest.mark.parametrize("bad_line", [
    "R,1200,140,3.2,40.0,24.0,50.0",             # wrong field count (7)
    "X,1200,140,3.2,40.0,24.0,50.0,0",           # wrong prefix
    "R,1200,abc,3.2,40.0,24.0,50.0,0",           # non-numeric
    "R,1200,140,-0.5,40.0,24.0,50.0,0",          # current < 0
    "R,1200,140,30.1,40.0,24.0,50.0,0",          # current > 30
    "R,1200,140,3.2,-25.0,24.0,50.0,0",          # temp < -20
    "R,1200,140,3.2,155.0,24.0,50.0,0",          # temp > 150
    "R,1200,140,3.2,40.0,-1.0,50.0,0",           # bus_V < 0
    "R,1200,140,3.2,40.0,45.0,50.0,0",           # bus_V > 40
    "R,1200,140,3.2,40.0,24.0,-5.0,0",           # pwm < 0
    "R,1200,140,3.2,40.0,24.0,105.0,0",          # pwm > 100
    "R,1200,140,3.2,40.0,24.0,50.0,2",           # estop not 0 or 1
])
def test_parse_line_rejects_bad_lines(bad_line):
    res = parse_line(bad_line)
    assert isinstance(res, str)


def test_serial_source_timeout_shows_no_data_and_sends_zero():
    clk = FakeClock(100.0)
    ser = FakeSerial([format_line(1000, 140.0, 3.0, 30.0, 24.0, 50.0, 0)])
    src = SerialSource(serial_conn=ser, clock=clk)

    r = src.next_reading()
    assert r is not None
    assert src.status() == "HARDWARE LIVE"

    # Advance > 2 seconds with no new lines
    clk.t += 2.5
    assert src.next_reading() is None
    assert src.status() == "NO DATA"
    sent_pct = src.send_command(80.0, "eco")
    assert sent_pct == 0.0
    assert ser.written[-1].startswith("C,0.00,eco,")


def test_test_feed_source_label_is_never_hardware_live(tmp_path):
    feed = tmp_path / "feed.txt"
    feed.write_text(format_line(500, 130.0, 3.1, 35.0, 24.0, 40.0, 0), encoding="utf-8")
    src = TestFeedSource(feed)
    assert src.status() == "NO DATA"
    r = src.next_reading()
    assert r is not None
    assert src.status() == "TEST FEED (not hardware)"
    assert "HARDWARE LIVE" not in src.status()


def test_guardrail_rejected_command_not_sent_to_serial():
    clk = FakeClock(100.0)
    # 79 C exceeds temp_trip_c (78 C) -> guardrail forces 0%
    ser = FakeSerial([format_line(1000, 140.0, 3.0, 79.0, 24.0, 50.0, 0)])
    src = SerialSource(serial_conn=ser, clock=clk)
    src.guard.reset(temp_init_c=79.0, t_now=0.0)
    src.next_reading()
    sent_pct = src.send_command(90.0, "turbo")
    assert sent_pct == 0.0
    assert ser.written[-1] == "C,0.00,turbo,0\n"
