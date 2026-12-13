"""Design study: how fast must the guardrail loop run to contain a motor jam?

Re-runs the jam fault (load x8 for 5 min, agent requesting 100 %) with the guardrail
checking every 10 s, 2 s and 0.2 s. Output: results/loop_rate_study.csv + traces.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from safe_rl_hil.env import IndustrialEnergyEnv  # noqa: E402
from safe_rl_hil.profiles import DayScenario  # noqa: E402

RES = ROOT / "results"


def main():
    rows = []
    for micro, label in ((1, "10 s"), (5, "2 s"), (50, "0.2 s")):
        sc = DayScenario(mode="turbo", demand_frac=0.95, base_tariff=8.0, ambient_mean_c=40.0,
                         load_factor=1.3, jam=(11.0, 5 / 60.0, 8.0))
        env = IndustrialEnergyEnv(record=True)
        env.MICRO_STEPS = micro
        env.reset(options={"scenario": sc})
        done = False
        while not done:
            _, _, done, _, info = env.step_duty(1.0)
        m = info["episode_metrics"]
        tr = pd.DataFrame(env.trace)
        win = tr[(tr.t_h > 10.9) & (tr.t_h < 11.4)]
        win.assign(loop=label).to_csv(RES / f"loop_rate_{label.replace(' ', '').replace('.', 'p')}.csv",
                                      index=False)
        rows.append(dict(mode=m["mode"], check_interval=label,
                         peak_current_a=round(m["peak_current_a"], 1),
                         max_temp_c=round(m["max_temp_c"], 1),
                         breach_minutes=round(m["breach_minutes"], 2)))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "loop_rate_study.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
