"""Train the PPO agent inside the Digital Twin (simulation only).

Usage:  python scripts/train_ppo.py --steps 1000000 --seed 7
Outputs: results/ppo_policy.zip, results/train_monitor/*.monitor.csv, results/train_config.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

from safe_rl_hil.config import DEFAULT_CONFIG, AppConfig  # noqa: E402
from safe_rl_hil.digital_twin import MotorParams  # noqa: E402
from safe_rl_hil.env import IndustrialEnergyEnv  # noqa: E402


def main(steps: int = 1_000_000, seed: int | None = None, n_envs: int = 8,
         out_dir: str | Path = ROOT / "results"):
    cfg = AppConfig()
    if seed is None:
        seed = cfg.seeds.train_seed
    out = Path(out_dir)
    (out / "train_monitor").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    vec = make_vec_env(IndustrialEnergyEnv, n_envs=n_envs, seed=seed,
                       monitor_dir=str(out / "train_monitor"))
    hp = dict(n_steps=768, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=0.995,
              gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
              policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                                 activation_fn=torch.nn.Tanh, log_std_init=-0.5))
    model = PPO("MlpPolicy", vec, seed=seed, verbose=1, device="cpu", **hp)
    t0 = time.time()
    model.learn(total_timesteps=steps, progress_bar=False)
    model.save(out / "ppo_policy")

    hp_log = {k: v for k, v in hp.items() if k != "policy_kwargs"}
    hp_log["net_arch"] = "pi=[64,64], vf=[64,64], tanh"
    payload = {
        "algorithm": "PPO (Stable-Baselines3)",
        "total_timesteps": steps,
        "seed": seed,
        "n_envs": n_envs,
        "wall_clock_s": round(time.time() - t0, 1),
        "hyperparameters": hp_log,
        "motor_params": MotorParams().to_dict(),
        "torch": torch.__version__,
        **cfg.to_dict(),
    }
    with open(out / "train_config.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seeds.train_seed)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    main(steps=args.steps, seed=args.seed, n_envs=args.n_envs, out_dir=args.out)
