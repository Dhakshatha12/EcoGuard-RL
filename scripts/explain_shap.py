"""SHAP explanations of the trained PPO policy (which inputs drive the chosen PWM duty).

Outputs: results/shap_values.csv, results/shap_importance.csv, results/shap_states.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safe_rl_hil.config import DEFAULT_CONFIG  # noqa: E402
from safe_rl_hil.explainability import compute_shap_explanations  # noqa: E402

RES = ROOT / "results"


def main(n_days=12, n_explain=120, seed=DEFAULT_CONFIG.seeds.shap_seed):
    imp_df, expected_val = compute_shap_explanations(
        RES / "ppo_policy.zip", RES, n_days=n_days, n_explain=n_explain, seed=seed
    )
    print(imp_df.to_string(index=False))
    print("expected value (mean duty):", round(expected_val, 3))


if __name__ == "__main__":
    main()
