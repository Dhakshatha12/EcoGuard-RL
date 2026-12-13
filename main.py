"""Command-line entry point for the Safe-RL HIL Digital Twin simulation."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from safe_rl_hil.config import DEFAULT_CONFIG  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="Safe-RL Industrial Energy & Throughput Optimization (Simulation Only)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train the PPO agent in the Digital Twin")
    p_train.add_argument("--steps", type=int, default=1_000_000)
    p_train.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seeds.train_seed)
    p_train.add_argument("--n-envs", type=int, default=8)
    p_train.add_argument("--out", default=str(ROOT / "results"))

    p_eval = sub.add_parser("evaluate", help="Evaluate PPO and baselines across all 3 modes")
    p_eval.add_argument("--days", type=int, default=100)

    sub.add_parser("faults", help="Run scripted fault-injection scenarios (A-G)")

    p_shap = sub.add_parser("shap", help="Compute SHAP explanations for the PPO policy")
    p_shap.add_argument("--days", type=int, default=12)
    p_shap.add_argument("--samples", type=int, default=120)
    p_shap.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seeds.shap_seed)

    sub.add_parser("figures", help="Generate PNG figures in results/figures/")
    sub.add_parser("dashboard", help="Launch the Streamlit monitoring dashboard")

    args = parser.parse_args()
    if args.command == "train":
        from scripts.train_ppo import main as train_main
        train_main(steps=args.steps, seed=args.seed, n_envs=args.n_envs, out_dir=args.out)
    elif args.command == "evaluate":
        from scripts.evaluate import main as eval_main
        eval_main(n_days=args.days)
    elif args.command == "faults":
        from scripts.fault_injection import main as faults_main
        faults_main()
    elif args.command == "shap":
        from scripts.explain_shap import main as shap_main
        shap_main(n_days=args.days, n_explain=args.samples, seed=args.seed)
    elif args.command == "figures":
        from scripts.make_figures import main as figures_main
        figures_main()
    elif args.command == "dashboard":
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py")],
            check=True,
        )


if __name__ == "__main__":
    main()
