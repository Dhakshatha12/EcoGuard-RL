"""Render result figures (PNG) from the CSV/JSON files in results/.
Every figure is stamped as simulation output so it cannot be mistaken for hardware data."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, GREEN, SLATE, AMBER, RED, BLUE = "#1E3A8A", "#059669", "#64748B", "#D97706", "#DC2626", "#2563EB"
INK, MUTED, GRID = "#0F172A", "#475569", "#E2E8F0"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5, "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlesize": 8, "axes.titlecolor": INK, "axes.titlelocation": "left"})

STAMP = "Simulation output (Digital Twin, assumed motor parameters) - not hardware data"


def stamp(fig, y=-0.045):
    fig.text(0.995, y, STAMP, ha="right", va="bottom", fontsize=5.5, color="#94A3B8", style="italic")


def tod_bands(ax):
    ax.axvspan(9, 17, color=GREEN, alpha=0.07, lw=0)
    ax.axvspan(18, 22, color=RED, alpha=0.07, lw=0)


def day_profile():
    ppo, fix, rule = (pd.read_csv(RES / f"trace_{k}.csv") for k in ("ppo", "fixed", "rule"))
    s = json.loads((RES / "eval_summary.json").read_text())["representative_day"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.9, 3.25), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.18))
    for ax in (a1, a2):
        tod_bands(ax)
    a1.step(fix.t_h, fix.duty, where="post", color=SLATE, lw=1.1, ls="--", label="Fixed speed")
    a1.step(rule.t_h, rule.duty, where="post", color=AMBER, lw=1.0, alpha=0.9, label="Rule-based ToD")
    a1.step(ppo.t_h, ppo.duty, where="post", color=GREEN, lw=1.6, label="PPO + guardrail")
    a1.set_ylabel("PWM duty")
    a1.set_ylim(-0.03, 1.08)
    a1.text(13, 1.0, "solar hours (-20 %)", ha="center", va="top", fontsize=6, color=GREEN)
    a1.text(20, 1.0, "peak (+20 %)", ha="center", va="top", fontsize=6, color=RED)
    a1.legend(loc="upper left", ncol=3, fontsize=6.3, bbox_to_anchor=(0.0, 1.22))
    a1.set_title("One simulated Eco-Saver day: how each controller spends energy", pad=16)
    a2.plot(fix.t_h, fix.temp_c, color=SLATE, lw=1.0, ls="--")
    a2.plot(ppo.t_h, ppo.temp_c, color=GREEN, lw=1.5)
    a2.axhline(80, color=RED, lw=0.8, ls=":")
    a2.text(21.9, 80, "80 C limit", ha="right", va="bottom", fontsize=6, color=RED)
    a2.set_ylabel("Motor temp (C)")
    a2.set_xlabel("Hour of day")
    a2.set_xlim(6, 22)
    a2.set_xticks(range(6, 23, 2))
    lo = min(ppo.temp_c.min(), fix.temp_c.min())
    a2.set_ylim(lo - 3, 84)
    c_ppo, c_fix = s["ppo"]["cost_rs"], s["fixed"]["cost_rs"]
    a2.text(6.2, 76.5, f"Day energy cost: PPO {100 * (c_ppo - c_fix) / c_fix:+.1f}% vs fixed speed, "
            f"demand met {s['ppo']['demand_met_pct']:.0f}%", fontsize=6.2, color=INK, va="top")
    stamp(fig)
    fig.savefig(FIG / "fig_day_profile.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_curve(figsize=(3.6, 2.1), name="fig_training_curve.png"):
    frames = []
    for f in sorted((RES / "train_monitor").glob("*.monitor.csv")):
        d = pd.read_csv(f, skiprows=1)
        d["steps"] = d.l.cumsum()
        frames.append(d)
    n = len(frames)
    allr = pd.concat(frames).sort_values("t")
    allr["global_steps"] = np.arange(1, len(allr) + 1) * allr.l.mean()
    roll = allr.r.rolling(200, min_periods=20).mean()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(allr.global_steps / 1e6, allr.r, color="#CBD5E1", lw=0.3)
    ax.plot(allr.global_steps / 1e6, roll, color=GREEN, lw=1.6)
    ax.set_xlabel(f"Training steps (millions, {n} parallel twins)")
    ax.set_ylabel("Episode reward")
    ax.set_title("PPO training curve in the Digital Twin")
    stamp(fig, y=-0.24)
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cost_comparison():
    s = json.loads((RES / "eval_summary.json").read_text())["modes"]["eco"]
    names = list(s)
    order = sorted(names, key=lambda k: -s[k]["cost_per_unit_paise"])
    vals = [100 - s[k]["cost_reduction_vs_fixed_pct"] for k in order]
    cols = [SLATE if "Fixed" in k else (GREEN if "PPO" in k else "#94A3B8") for k in order]
    fig, ax = plt.subplots(figsize=(3.6, 2.1))
    y = np.arange(len(order))
    ax.barh(y, vals, color=cols, height=0.6)
    for i, k in enumerate(order):
        lo, hi = s[k]["cost_reduction_ci95"]
        ax.text(vals[i] + 1, i, f"{vals[i]:.1f}  (demand met {s[k]['demand_met_pct_mean']:.0f}%)",
                va="center", fontsize=6.3, color=INK)
    ax.set_yticks(y, [k.replace(" (this project)", "") for k in order], fontsize=6.5)
    ax.set_xlim(0, 135)
    ax.axvline(100, color=SLATE, lw=0.6, ls=":")
    ax.set_xlabel("Energy cost per unit (fixed speed = 100)")
    ax.set_title("Eco-Saver mode, 100 unseen simulated days")
    ax.grid(axis="y", visible=False)
    stamp(fig)
    fig.savefig(FIG / "fig_cost_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fault_injection():
    T = RES / "fault_traces"
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.0))
    a = axs[0]
    for f, c, lab in (("A_fan_failure_off", SLATE, "guardrail OFF"), ("A_fan_failure_on", GREEN, "guardrail ON")):
        d = pd.read_csv(T / f"{f}.csv")
        a.plot(d.t_h, d.temp_c, color=c, lw=1.3, ls="--" if "off" in f else "-", label=lab)
    a.axhline(80, color=RED, lw=0.8, ls=":")
    a.set_title("A. Cooling-fan failure")
    a.set_ylabel("Motor temp (C)")
    a.legend(fontsize=6, loc="lower right")
    a = axs[1]
    for f, c in (("B_jam_off", SLATE), ("B_jam_on", GREEN)):
        d = pd.read_csv(T / f"{f}.csv")
        d = d[(d.t_h > 10.5) & (d.t_h < 12.5)]
        a.plot(d.t_h, d.temp_c.clip(upper=160), color=c, lw=1.3, ls="--" if "off" in f else "-")
    a.axhline(80, color=RED, lw=0.8, ls=":")
    a.set_title("B. 5-min motor jam (clipped at 160 C)")
    a = axs[2]
    for f, c, lab in (("C_sensor_detached_noobs", SLATE, "no observer check"),
                      ("C_sensor_detached_full", GREEN, "with observer check")):
        d = pd.read_csv(T / f"{f}.csv")
        a.plot(d.t_h, d.temp_c, color=c, lw=1.3, ls="--" if "noobs" in f else "-", label=lab)
    d = pd.read_csv(T / "C_sensor_detached_noobs.csv")
    a.plot(d.t_h, d.temp_meas_c, color=AMBER, lw=0.9, label="sensor reading")
    a.axhline(80, color=RED, lw=0.8, ls=":")
    a.set_title("C. Temperature sensor detached")
    a.set_ylim(35, 125)
    a.legend(fontsize=5.8, loc="upper left")
    for a in axs:
        a.set_xlabel("Hour of day")
    fig.tight_layout()
    stamp(fig, y=-0.05)
    fig.savefig(FIG / "fig_fault_injection.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def loop_rate():
    fig, ax = plt.subplots(figsize=(3.6, 2.1))
    for lab, c, ls in (("10s", SLATE, "--"), ("2s", AMBER, "-."), ("0p2s", GREEN, "-")):
        d = pd.read_csv(RES / f"loop_rate_{lab}.csv")
        ax.plot((d.t_h - 11.0) * 60, d.temp_c, color=c, lw=1.4, ls=ls,
                label=f"check every {lab.replace('p', '.')}")
    ax.axhline(80, color=RED, lw=0.8, ls=":")
    ax.axvspan(0, 5, color=RED, alpha=0.06, lw=0)
    ax.set_xlabel("Minutes from jam start")
    ax.set_ylabel("Motor temp (C)")
    ax.set_title("Guardrail loop rate vs jam heating")
    ax.legend(fontsize=6, loc="lower right")
    stamp(fig, y=-0.2)
    fig.savefig(FIG / "fig_loop_rate.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def shap_bar():
    imp = pd.read_csv(RES / "shap_importance.csv").head(8)[::-1]
    fig, ax = plt.subplots(figsize=(3.6, 2.1))
    ax.barh(imp.feature.str.replace("_", " "), imp.mean_abs_shap, color=NAVY, height=0.6)
    ax.set_xlabel("Mean |SHAP| contribution to PWM duty")
    ax.set_title("What drives the agent's speed choice")
    ax.grid(axis="y", visible=False)
    stamp(fig)
    fig.savefig(FIG / "fig_shap.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    training_curve((4.6, 1.85), "fig_training_curve_wide.png")
    for fn in (day_profile, training_curve, cost_comparison, fault_injection, loop_rate, shap_bar):
        try:
            fn()
            print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)


if __name__ == "__main__":
    main()
