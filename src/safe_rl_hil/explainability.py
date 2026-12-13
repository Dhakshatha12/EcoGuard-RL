"""SHAP explainability utilities for the trained PPO policy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from stable_baselines3 import PPO

from .config import DEFAULT_CONFIG
from .env import OBS_NAMES, IndustrialEnergyEnv
from .profiles import sample_scenario


def compute_shap_explanations(
    model_path: str | Path,
    out_dir: str | Path,
    n_days: int = 12,
    n_explain: int = 120,
    seed: int = DEFAULT_CONFIG.seeds.shap_seed,
) -> tuple[pd.DataFrame, float]:
    """Compute KernelSHAP feature attributions for the PPO policy's PWM duty."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = PPO.load(model_path, device="cpu")
    env = IndustrialEnergyEnv()
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(n_days):
        env.reset(options={"scenario": sample_scenario(rng)})
        done = False
        while not done:
            obs = env._obs()
            states.append(obs)
            a, _ = model.predict(obs, deterministic=True)
            _, _, done, _, _ = env.step(a)
    X = np.array(states)

    def duty_fn(x):
        with torch.no_grad():
            t = torch.as_tensor(x, dtype=torch.float32)
            mean = model.policy.get_distribution(t).distribution.mean.numpy()[:, 0]
        return (np.clip(mean, -1, 1) + 1.0) / 2.0

    background = shap.kmeans(X, 25)
    pick = rng.choice(len(X), size=min(n_explain, len(X)), replace=False)
    explainer = shap.KernelExplainer(duty_fn, background)
    sv = np.asarray(explainer.shap_values(X[pick], nsamples=200, silent=True))

    pd.DataFrame(sv, columns=OBS_NAMES).to_csv(out / "shap_values.csv", index=False)
    pd.DataFrame(X[pick], columns=OBS_NAMES).to_csv(out / "shap_states.csv", index=False)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=OBS_NAMES).sort_values(ascending=False)
    imp_df = imp.rename("mean_abs_shap").rename_axis("feature").reset_index()
    imp_df.to_csv(out / "shap_importance.csv", index=False)
    expected_val = float(np.ravel(explainer.expected_value)[0])
    return imp_df, expected_val


def load_shap_importance(results_dir: str | Path) -> pd.DataFrame:
    """Load precomputed SHAP feature importance CSV."""
    return pd.read_csv(Path(results_dir) / "shap_importance.csv")
