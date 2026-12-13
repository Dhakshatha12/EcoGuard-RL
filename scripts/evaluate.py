"""Evaluate the trained PPO agent against non-learning baselines in the Digital Twin.

All controllers see the same unseen test days and the same Safety Guardrail.
Outputs: results/eval_episodes.csv, results/eval_summary.json, results/safety_stress.csv,
         results/trace_<policy>.csv (one representative Eco-Saver day for figures/dashboard)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from safe_rl_hil.baselines import (DemandFollowingPolicy, FixedSpeedPolicy,  # noqa: E402
                                   RuleBasedToDPolicy, run_policy)
from safe_rl_hil.config import DEFAULT_CONFIG  # noqa: E402
from safe_rl_hil.energy_calculation import cost_reduction_pct  # noqa: E402
from safe_rl_hil.env import IndustrialEnergyEnv  # noqa: E402
from safe_rl_hil.motor_controller import MotorController  # noqa: E402
from safe_rl_hil.profiles import MODE_LABELS, VALID_MODES, sample_scenario  # noqa: E402

RES = ROOT / "results"
TEST_SEED = DEFAULT_CONFIG.seeds.test_seed
STRESS_SEED = DEFAULT_CONFIG.seeds.stress_seed
BOOTSTRAP_SEED = DEFAULT_CONFIG.seeds.bootstrap_seed


class PPOPolicy:
    name = "PPO Safe-RL (this project)"

    def __init__(self, path):
        self.model = PPO.load(path, device="cpu")

    def __call__(self, env) -> float:
        a, _ = self.model.predict(env._obs(), deterministic=True)
        return MotorController.action_to_duty(a)


def bootstrap_ci(x, n=5000, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(n_days=100):
    ppo = PPOPolicy(RES / "ppo_policy.zip")
    policies = [FixedSpeedPolicy(), DemandFollowingPolicy(), RuleBasedToDPolicy(), ppo]
    env = IndustrialEnergyEnv()
    rng = np.random.default_rng(TEST_SEED)
    rows, scenarios = [], {}
    for mode in VALID_MODES:
        for d in range(n_days):
            sc = sample_scenario(rng, mode=mode)
            scenarios[(mode, d)] = sc
            for pol in policies:
                m = run_policy(env, pol, sc)
                rows.append(dict(day=d, policy=pol.name, **m))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "eval_episodes.csv", index=False)

    summary = {"test_days_per_mode": n_days, "note": "Digital Twin simulation with ASSUMED "
               "motor parameters; not hardware results.", "modes": {}}
    for mode, g in df.groupby("mode"):
        base = g[g.policy == FixedSpeedPolicy.name].set_index("day")
        out = {}
        for name, gp in g.groupby("policy"):
            gp = gp.set_index("day")
            red = 100.0 * (base.cost_per_unit_paise - gp.cost_per_unit_paise) / base.cost_per_unit_paise
            lo, hi = bootstrap_ci(red.values)
            out[name] = dict(
                cost_per_unit_paise=round(gp.cost_per_unit_paise.mean(), 4),
                wh_per_unit=round(gp.wh_per_unit.mean(), 4),
                cost_reduction_vs_fixed_pct=round(red.mean(), 2),
                cost_reduction_ci95=[round(lo, 2), round(hi, 2)],
                demand_met_pct_mean=round(gp.demand_met_pct.mean(), 2),
                days_demand_fully_met_pct=round(100.0 * (gp.demand_met_pct >= 99.5).mean(), 1),
                interventions_per_day=round(gp.interventions.mean(), 2),
                breach_minutes_total=round(gp.breach_minutes.sum(), 2),
                max_temp_c=round(gp.max_temp_c.max(), 1))
        summary["modes"][mode] = out

    # ---- safety stress: hot, heavy days with and without the guardrail -------------
    srows = []
    rng = np.random.default_rng(STRESS_SEED)
    hot_days = [sample_scenario(rng, mode="turbo", hot=True) for _ in range(50)]
    for guard in (True, False):
        env_s = IndustrialEnergyEnv(use_guardrail=guard)
        for i, sc in enumerate(hot_days):
            for pol in (FixedSpeedPolicy(), ppo):
                m = run_policy(env_s, pol, sc)
                srows.append(dict(day=i, guardrail=guard, policy=pol.name, **m))
    sdf = pd.DataFrame(srows)
    sdf.to_csv(RES / "safety_stress.csv", index=False)
    stress = {}
    for (guard, name), g in sdf.groupby(["guardrail", "policy"]):
        stress[f"{name} | guardrail={'ON' if guard else 'OFF'}"] = dict(
            days=len(g), days_with_breach=int((g.breach_minutes > 0).sum()),
            breach_minutes_total=round(g.breach_minutes.sum(), 1),
            max_temp_c=round(g.max_temp_c.max(), 1),
            peak_current_a=round(g.peak_current_a.max(), 1),
            demand_met_pct_mean=round(g.demand_met_pct.mean(), 2))
    summary["safety_stress_hot_days"] = stress

    # ---- representative Eco-Saver day traces --------------------------------------
    eco = df[(df["mode"] == "eco") & (df.policy == ppo.name)]
    target = eco.demand_units.median()
    day = int((eco.demand_units - target).abs().idxmin())
    day_idx = int(df.loc[day, "day"])
    sc = scenarios[("eco", day_idx)]
    summary["representative_day"] = dict(mode="eco", mode_label=MODE_LABELS["eco"],
                                          day=day_idx, demand_frac=round(sc.demand_frac, 3),
                                          ambient_mean_c=round(sc.ambient_mean_c, 1),
                                          load_factor=round(sc.load_factor, 3),
                                          base_tariff=round(sc.base_tariff, 2))
    for pol, tag in ((ppo, "ppo"), (FixedSpeedPolicy(), "fixed"), (RuleBasedToDPolicy(), "rule")):
        env_r = IndustrialEnergyEnv(record=True)
        m = run_policy(env_r, pol, sc)
        pd.DataFrame(env_r.trace).to_csv(RES / f"trace_{tag}.csv", index=False)
        summary["representative_day"][tag] = {k: (round(v, 3) if isinstance(v, float) else v)
                                              for k, v in m.items()}

    json.dump(summary, open(RES / "eval_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
