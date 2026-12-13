"""Single motor-control command path through the Safety Guardrail."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .guardrail import SafetyGuardrail


@dataclass
class ControlDecision:
    """Validated motor command and diagnostic reason code."""
    duty: float
    fan_on: bool
    alarm: bool
    intervened: bool
    reason_code: str
    reasons: list[str] = field(default_factory=list)


class MotorController:
    """Thin command-validation layer that routes every controller through the guardrail."""

    def __init__(self, guardrail: SafetyGuardrail):
        self.guard = guardrail

    @staticmethod
    def action_to_duty(action) -> float:
        """Map a normalized RL action in [-1, 1] to a PWM duty request in [0, 1]."""
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        return (a + 1.0) / 2.0

    def reset(self, temp_init_c: float = 30.0, t_now: float = 0.0):
        self.guard.reset(temp_init_c=temp_init_c, t_now=t_now)

    def trigger_estop(self):
        self.guard.trigger_estop()

    def clear_estop(self):
        self.guard.clear_estop()

    def apply(self, cmd: float | None, temp_c: float, current_a: float, v_bus: float,
              ambient_c: float, dt: float, t_now: float, omega: float = 0.0,
              estop: bool | None = None) -> ControlDecision:
        """Validate a proposed PWM duty command and return the safe duty + reason code."""
        out = self.guard.filter(
            cmd, temp_c=temp_c, current_a=current_a, v_bus=v_bus,
            ambient_c=ambient_c, dt=dt, t_now=t_now, omega=omega, estop=estop,
        )
        reason_code = "|".join(out.reasons) if out.reasons else "OK"
        return ControlDecision(
            duty=out.duty,
            fan_on=out.fan_on,
            alarm=out.alarm,
            intervened=out.intervened,
            reason_code=reason_code,
            reasons=list(out.reasons),
        )
