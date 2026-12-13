"""Non-learning reference controllers. All run through the same Safety Guardrail as PPO,
so differences in energy cost come from the control strategy, not from safety handling."""
from __future__ import annotations

import numpy as np

from .profiles import WINDOW_START_H, tod_multiplier

STALL_OFFSET = 0.06   # approx. duty below which the nominal load stalls the motor


def rate_to_duty(rate_ratio: float) -> float:
    """Approximate inverse of the speed-duty curve (production rate ratio -> duty)."""
    if rate_ratio <= 0.0:
        return 0.0
    return float(np.clip(STALL_OFFSET + rate_ratio * (1.0 - STALL_OFFSET), 0.0, 1.0))


class FixedSpeedPolicy:
    """Conventional operation: run at rated speed until the day's demand is met."""
    name = "Fixed speed (conventional)"

    def __call__(self, env) -> float:
        return 1.0 if env.remaining > 1e-6 else 0.0


class DemandFollowingPolicy:
    """Spreads the remaining demand evenly over the remaining window (tariff-blind)."""
    name = "Demand-following (even spread)"

    def __call__(self, env) -> float:
        if env.remaining <= 1e-6:
            return 0.0
        time_left = max(env.window_s - env.t, env.CONTROL_DT)
        need = env.remaining / (env.max_rate * time_left)
        return rate_to_duty(min(1.0, need * 1.05))


class RuleBasedToDPolicy:
    """Hand-written ToD scheduler: fill the cheapest remaining hours first, at the most
    energy-efficient speed, and only speed up / use costlier hours when demand needs it."""
    name = "Rule-based ToD scheduler"
    EFFICIENT_RATE = 0.40   # production-rate ratio near the twin's lowest energy per unit

    def __call__(self, env) -> float:
        if env.remaining <= 1e-6:
            return 0.0
        dt = env.CONTROL_DT
        n_left = int(round((env.window_s - env.t) / dt))
        hours = [WINDOW_START_H + (env.t + k * dt) / 3600.0 for k in range(n_left)]
        mults = np.array([tod_multiplier(h) for h in hours])
        cap_unit = env.max_rate * dt * 0.97          # margin for load / thermal uncertainty
        plan = np.zeros(n_left)
        rem = env.remaining
        for level in (self.EFFICIENT_RATE, 1.0):
            for m in sorted(set(mults)):
                idx = np.where(mults == m)[0]
                extra = (level - plan[idx]).clip(min=0) * cap_unit
                total = extra.sum()
                if total <= 0:
                    continue
                if total >= rem:
                    plan[idx] += (level - plan[idx]).clip(min=0) * rem / total
                    rem = 0.0
                    break
                plan[idx] = np.maximum(plan[idx], level)
                rem -= total
            if rem <= 0:
                break
        return rate_to_duty(plan[0])


def run_policy(env, policy, scenario, seed=0):
    env.reset(seed=seed, options={"scenario": scenario})
    done = False
    while not done:
        duty = policy(env)
        _, _, done, _, info = env.step_duty(duty)
    return info["episode_metrics"]
