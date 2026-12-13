"""EcoGuard RL Dashboard: Digital Twin (Simulated) & Hardware (Real-time).

    streamlit run dashboard/app.py
    python main.py dashboard
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safe_rl_hil.config import DEFAULT_CONFIG  # noqa: E402
from safe_rl_hil.data_sources import SerialSource, SimulatedSource, TestFeedSource  # noqa: E402
from safe_rl_hil.env import IndustrialEnergyEnv  # noqa: E402
from safe_rl_hil.explainability import load_shap_importance  # noqa: E402
from safe_rl_hil.motor_controller import MotorController  # noqa: E402
from safe_rl_hil.profiles import MODE_LABELS, VALID_MODES, sample_scenario  # noqa: E402

RES = ROOT / "results"
TRACES = {
    "PPO Safe-RL agent": "trace_ppo.csv",
    "Fixed speed (conventional)": "trace_fixed.csv",
    "Rule-based ToD scheduler": "trace_rule.csv",
}

THEME = {
    "bg": "#0B1120",
    "surface": "#111A2E",
    "surface_alt": "#16223B",
    "border": "#233554",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "green": "#22C55E",      # KPI: Motor Speed
    "blue": "#3B82F6",       # KPI: Current & active nav highlight
    "orange": "#F97316",     # KPI: Temperature & warm state
    "purple": "#A855F7",     # KPI: Bus Voltage
    "teal": "#2DD4BF",       # Normal / safe
    "amber": "#F59E0B",      # Warning / >65 C
    "red": "#EF4444",        # Emergency stop / trip ONLY
    "cool_blue": "#38BDF8",  # Motor cool state
    "font_sans": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    "font_mono": "'JetBrains Mono', 'Cascadia Code', Consolas, monospace",
}

NAV_ITEMS = ["Home", "Analytics", "Control", "Safety Logs", "Settings"]

st.set_page_config(
    page_title="EcoGuard RL",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css():
    t = THEME
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"], .stApp {{
            background-color: {t["bg"]};
            font-family: {t["font_sans"]};
            color: {t["text"]};
        }}
        .block-container {{
            padding-top: 0.9rem;
            padding-bottom: 1.5rem;
            max-width: 1360px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {t["surface"]};
            min-width: 250px !important;
            max-width: 280px !important;
            border-right: 1px solid {t["border"]};
        }}
        .nav-pill {{
            padding: 8px 12px;
            border-radius: 8px;
            margin-bottom: 4px;
            font-size: 0.88rem;
            font-weight: 600;
            border: 1px solid transparent;
        }}
        .nav-active {{
            background: rgba(59, 130, 246, 0.18);
            border-color: {t["blue"]};
            color: #FFFFFF;
            box-shadow: 0 0 10px rgba(59, 130, 246, 0.25);
        }}
        .card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 10px;
        }}
        .kpi-card {{
            background: {t["surface"]};
            border-radius: 12px;
            padding: 12px 14px 8px 14px;
            margin-bottom: 6px;
        }}
        .kpi-title {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {t["muted"]};
            font-weight: 600;
        }}
        .kpi-val {{
            font-family: {t["font_mono"]};
            font-variant-numeric: tabular-nums;
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
            margin-top: 2px;
        }}
        .kpi-delta {{
            font-family: {t["font_mono"]};
            font-size: 0.78rem;
            color: {t["muted"]};
            margin-top: 2px;
        }}
        .pill {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            border: 1px solid {t["border"]};
            white-space: nowrap;
        }}
        .pill-ok {{ border-color: {t["teal"]}; color: {t["teal"]}; background: rgba(45,212,191,0.08); }}
        .pill-warn {{ border-color: {t["amber"]}; color: {t["amber"]}; background: rgba(245,158,11,0.10); }}
        .pill-trip {{ border-color: {t["red"]}; color: {t["red"]}; background: rgba(239,68,68,0.12); }}
        .sim-notice {{
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
            border-left: 3px solid {t["amber"]};
            border-radius: 8px;
            padding: 6px 12px;
            font-size: 0.78rem;
            color: {t["text"]};
            margin-bottom: 10px;
        }}
        .mode-card {{
            border: 1px solid {t["border"]};
            border-radius: 10px;
            padding: 8px 10px;
            text-align: center;
            background: {t["surface_alt"]};
        }}
        .mode-card-active {{
            border-color: {t["blue"]};
            box-shadow: 0 0 10px rgba(59, 130, 246, 0.25);
        }}
        .sec-hdr {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t["muted"]};
            margin-bottom: 8px;
        }}
        .mono {{
            font-family: {t["font_mono"]};
            font-variant-numeric: tabular-nums;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=THEME["border"],
            gridOpacity=0.30,
            domainColor=THEME["border"],
            tickColor=THEME["border"],
            labelColor=THEME["muted"],
            titleColor=THEME["muted"],
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_legend(labelColor=THEME["text"], orient="top", title=None)
    )


def sparkline(df: pd.DataFrame, x_col: str, y_col: str, color: str) -> alt.Chart:
    tail = df.tail(60)
    return (
        alt.Chart(tail)
        .mark_line(color=color, strokeWidth=1.8)
        .encode(
            x=alt.X(f"{x_col}:Q", axis=None),
            y=alt.Y(f"{y_col}:Q", axis=None, scale=alt.Scale(zero=False)),
        )
        .properties(height=42)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
    )


def render_kpi_row(df: pd.DataFrame, x_col: str):
    """Row of 4 KPI cards: Motor Speed (green), Current (blue), Temperature (orange), Bus Voltage (purple)."""
    has_data = not df.empty
    latest = df.iloc[-1] if has_data else None
    prev = df.iloc[-2] if len(df) >= 2 else None

    def fmt_delta(col: str, unit: str, dec: int = 2) -> str:
        if prev is None or latest is None or math.isnan(latest[col]) or math.isnan(prev[col]):
            return "\u2014"
        diff = latest[col] - prev[col]
        return f"{diff:+.{dec}f} {unit}"

    if latest is None:
        spd_val = "\u2014"
    elif math.isnan(latest["rpm"]):
        spd_val = "RPM not measured"
    else:
        spd_val = f"{latest['rpm']:.1f} RPM"

    specs = [
        ("Motor Speed", THEME["green"], spd_val, fmt_delta("rpm", "RPM", 1), "rpm"),
        ("Current", THEME["blue"], f"{latest['current_a']:.2f} A" if has_data else "\u2014", fmt_delta("current_a", "A", 2), "current_a"),
        ("Temperature", THEME["orange"], f"{latest['temp_c']:.1f} \u00b0C" if has_data else "\u2014", fmt_delta("temp_c", "\u00b0C", 1), "temp_c"),
        ("Bus Voltage", THEME["purple"], f"{latest['bus_v']:.1f} V" if has_data else "\u2014", fmt_delta("bus_v", "V", 2), "bus_v"),
    ]
    cols = st.columns(4)
    for col_widget, (title, color, val_str, delta_str, col_name) in zip(cols, specs):
        with col_widget:
            st.markdown(
                f"""
                <div class="kpi-card" style="border:1px solid {color};box-shadow:0 0 12px {color}26;">
                    <div class="kpi-title">{title}</div>
                    <div class="kpi-val" style="color:{color};">{val_str}</div>
                    <div class="kpi-delta">change: {delta_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if has_data and not math.isnan(latest[col_name]):
                st.altair_chart(sparkline(df, x_col, col_name, color), use_container_width=True)


def render_motor_on_base(rpm: float | None, temp_c: float | None, pwm_pct: float | None):
    """Animated SVG motor on a glowing base."""
    gcfg = DEFAULT_CONFIG.guardrail
    if temp_c is None or math.isnan(temp_c):
        col, glow, label = THEME["cool_blue"], "rgba(56,189,248,0.30)", "IDLE"
    elif temp_c > gcfg.temp_trip_c:
        col, glow, label = THEME["red"], "rgba(239,68,68,0.45)", "TRIP / HOT"
    elif temp_c > 65.0:
        col, glow, label = THEME["amber"], "rgba(245,158,11,0.38)", "WARM"
    else:
        col, glow, label = THEME["cool_blue"], "rgba(56,189,248,0.35)", "COOL"

    rpm_ok = rpm is not None and not math.isnan(rpm)
    spinning = rpm_ok and rpm > 0.5
    if spinning:
        dur = max(0.25, min(4.0, 60.0 / max(rpm, 15.0)))
        anim = f"animation: spin-motor {dur:.3f}s linear infinite;"
        rpm_txt = f"{rpm:.1f} RPM"
    elif rpm is not None and not rpm_ok:
        anim, rpm_txt = "", "RPM not measured"
    else:
        anim, rpm_txt = "", "0.0 RPM"

    temp_txt = f"{temp_c:.1f} °C" if temp_c is not None and not math.isnan(temp_c) else "—"
    pwm_txt = f"{pwm_pct:.1f}%" if pwm_pct is not None and not math.isnan(pwm_pct) else "—"

    st.markdown(
        f"""
        <div class="card" style="border-color:{col};box-shadow:0 0 14px {glow};text-align:center;">
            <div class="sec-hdr">Animated Motor ({label})</div>
            <style>
            @keyframes spin-motor {{
                from {{ transform: rotate(0deg); }}
                to {{ transform: rotate(360deg); }}
            }}
            </style>
            <svg width="130" height="125" viewBox="0 0 140 135">
                <ellipse cx="70" cy="120" rx="52" ry="8" fill="{glow}"/>
                <circle cx="70" cy="60" r="46" fill="{THEME['surface_alt']}" stroke="{col}" stroke-width="3"/>
                <circle cx="70" cy="60" r="35" fill="none" stroke="{THEME['border']}" stroke-width="1.5"/>
                <g style="transform-origin: 70px 60px; {anim}">
                    <line x1="70" y1="26" x2="70" y2="94" stroke="{col}" stroke-width="4" stroke-linecap="round"/>
                    <line x1="36" y1="60" x2="104" y2="60" stroke="{col}" stroke-width="4" stroke-linecap="round"/>
                    <circle cx="70" cy="60" r="9" fill="{col}"/>
                </g>
            </svg>
            <div class="mono" style="font-size:1.05rem;font-weight:700;">{rpm_txt}</div>
            <div class="mono" style="font-size:0.8rem;color:{THEME['muted']};">Temp {temp_txt} &middot; PWM {pwm_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_thermal_scale_preview(temp_c: float | None):
    """Digital Twin Preview with vertical 0-100 C colour scale."""
    t_val = 25.0 if (temp_c is None or math.isnan(temp_c)) else max(0.0, min(100.0, float(temp_c)))
    marker_top_pct = 100.0 - t_val
    temp_str = f"{temp_c:.1f} \u00b0C" if (temp_c is not None and not math.isnan(temp_c)) else "\u2014"
    st.markdown(
        f"""
        <div class="card">
            <div class="sec-hdr">Digital Twin Thermal Preview</div>
            <div style="display:flex;align-items:center;justify-content:center;gap:18px;padding:8px 0;">
                <div style="position:relative;width:22px;height:150px;border-radius:11px;
                            border:1px solid {THEME['border']};
                            background:linear-gradient(to top, #38BDF8 0%, #22C55E 45%, #F59E0B 70%, #EF4444 85%, #EF4444 100%);">
                    <div style="position:absolute;left:-6px;right:-6px;top:{marker_top_pct:.1f}%;
                                height:3px;background:#FFFFFF;box-shadow:0 0 6px #FFFFFF;"></div>
                </div>
                <div>
                    <div class="mono" style="font-size:0.75rem;color:{THEME['muted']};">100 °C</div>
                    <div class="mono" style="font-size:1.45rem;font-weight:700;margin:34px 0;">{temp_str}</div>
                    <div class="mono" style="font-size:0.75rem;color:{THEME['muted']};">0 °C</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_combined_trends(df: pd.DataFrame, x_col: str, x_title: str):
    """Current, temperature, and bus voltage on one multi-series chart."""
    melt = df.melt(
        id_vars=[x_col],
        value_vars=["current_a", "temp_c", "bus_v"],
        var_name="signal",
        value_name="value",
    ).replace({
        "current_a": "Current (A)",
        "temp_c": "Temperature (C)",
        "bus_v": "Bus Voltage (V)",
    })
    ch = (
        alt.Chart(melt)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_title),
            y=alt.Y("value:Q", title="Measured Value"),
            color=alt.Color(
                "signal:N",
                scale=alt.Scale(
                    domain=["Current (A)", "Temperature (C)", "Bus Voltage (V)"],
                    range=[THEME["blue"], THEME["orange"], THEME["purple"]],
                ),
            ),
        )
        .properties(height=215)
    )
    st.altair_chart(style_chart(ch), use_container_width=True)


@st.cache_resource
def load_ppo_model():
    return PPO.load(RES / "ppo_policy.zip", device="cpu")


@st.cache_data
def load_eval_summary():
    return json.loads((RES / "eval_summary.json").read_text())


def init_sim_state(mode: str, seed: int = 42):
    env = IndustrialEnergyEnv(mode=mode, record=True)
    rng = np.random.default_rng(seed)
    sc = sample_scenario(rng, mode=mode)
    env.reset(seed=seed, options={"scenario": sc})
    st.session_state.sim = {
        "source": SimulatedSource(env=env, mode=mode),
        "mode": mode,
        "running": False,
        "done": False,
        "estop": False,
        "last_reward": None,
        "total_reward": None,
        "last_ppo_pct": None,
        "history": [],
        "overrides": [],
    }


def step_sim_once(model):
    sim = st.session_state.sim
    if sim["done"]:
        sim["running"] = False
        return
    src: SimulatedSource = sim["source"]
    env = src.env
    obs = env._obs()
    action, _ = model.predict(obs, deterministic=True)
    ppo_pct = MotorController.action_to_duty(action) * 100.0
    if sim["estop"]:
        env.controller.trigger_estop()
    else:
        env.controller.clear_estop()
    applied_pct = src.send_command(ppo_pct, sim["mode"])
    reading = src.next_reading()
    last_tr = env.trace[-1]
    sim["last_reward"] = src._last_reward
    sim["total_reward"] = src._last_reward if sim["total_reward"] is None else sim["total_reward"] + src._last_reward
    sim["last_ppo_pct"] = ppo_pct
    sim["done"] = env.t >= env.window_s - 1e-6
    if sim["done"]:
        sim["running"] = False
    assert reading is not None
    sim["history"].append({
        "t_h": last_tr["t_h"],
        "rpm": reading.rpm,
        "current_a": reading.current_a,
        "bus_v": reading.bus_v,
        "temp_c": reading.temp_c,
        "ppo_pct": ppo_pct,
        "applied_pct": applied_pct,
        "energy_wh": env.totals["energy_wh"],
        "cost_rs": last_tr["cost_cum"],
        "reasons": last_tr["reasons"],
        "alarm": last_tr["alarm"],
    })
    if last_tr["reasons"]:
        sim["overrides"].append({
            "Hour": round(last_tr["t_h"], 2),
            "PPO (%)": round(ppo_pct, 1),
            "Applied (%)": round(applied_pct, 1),
            "Temp (°C)": round(reading.temp_c, 1),
            "Current (A)": round(reading.current_a, 2),
            "Reason": last_tr["reasons"],
        })


def render_shap_chart():
    imp = load_shap_importance(RES)
    key_feats = {
        "motor_temp", "motor_current", "tariff_now", "tariff_next_hour",
        "remaining_demand", "required_rate", "motor_speed",
        "mode_eco", "mode_normal", "mode_turbo",
    }
    imp_view = imp[imp["feature"].isin(key_feats)].copy()
    ch = (
        alt.Chart(imp_view)
        .mark_bar(color=THEME["blue"])
        .encode(
            x=alt.X("mean_abs_shap:Q", title="Mean |SHAP| contribution"),
            y=alt.Y("feature:N", sort="-x", title=None),
        )
        .properties(height=240)
    )
    st.altair_chart(style_chart(ch), use_container_width=True)


def compute_safety_state(has_data: bool, estop: bool, alarm: bool, temp_c: float | None, current_a: float | None):
    gcfg = DEFAULT_CONFIG.guardrail
    temp_breach = temp_c is not None and not math.isnan(temp_c) and temp_c >= gcfg.temp_soft_c
    curr_breach = current_a is not None and not math.isnan(current_a) and current_a >= gcfg.i_overload_a
    if estop:
        return "EMERGENCY STOP", "pill-trip", THEME["red"], temp_breach, curr_breach
    if has_data and alarm:
        return "TRIPPED", "pill-trip", THEME["red"], temp_breach, curr_breach
    if temp_breach or curr_breach:
        return "WARNING", "pill-warn", THEME["amber"], temp_breach, curr_breach
    return "NORMAL", "pill-ok", THEME["teal"], temp_breach, curr_breach


def render_control_mode_cards(active_mode: str):
    cards = [
        ("eco", "ECO", "Eco-Saver", "Min cost"),
        ("normal", "NRM", "Normal", "Balanced"),
        ("turbo", "TRB", "Turbo-Urgent", "Max output"),
    ]
    c1, c2, c3 = st.columns(3)
    for w, (code, badge, title, sub) in zip((c1, c2, c3), cards):
        cls = "mode-card mode-card-active" if code == active_mode else "mode-card"
        w.markdown(
            f"""
            <div class="{cls}">
                <div class="mono" style="font-size:0.74rem;color:{THEME['blue']};font-weight:700;">[{badge}]</div>
                <div style="font-size:0.84rem;font-weight:700;">{title}</div>
                <div style="font-size:0.72rem;color:{THEME['muted']};">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    inject_css()
    summary = load_eval_summary()
    gcfg = DEFAULT_CONFIG.guardrail

    if "nav" not in st.session_state:
        st.session_state.nav = "Home"
    if "op_mode" not in st.session_state:
        st.session_state.op_mode = "eco"
    if "hw" not in st.session_state:
        st.session_state.hw = {"source": None, "history": [], "estop": False, "last_pwm_pct": 0.0, "cmd_pwm": 50.0}

    # Sidebar Navigation -------------------------------------------------------
    st.sidebar.markdown("<div class='sec-hdr'>Navigation</div>", unsafe_allow_html=True)
    nav_choice = st.sidebar.radio(
        "Section",
        NAV_ITEMS,
        index=NAV_ITEMS.index(st.session_state.nav),
        label_visibility="collapsed",
    )
    st.session_state.nav = nav_choice

    st.sidebar.markdown("---")
    # Top Bar: Title + Two-Module Selector + Status Pill + Date/Time -----------
    top_l, top_m, top_r = st.columns([1.2, 2.0, 1.8])
    with top_l:
        st.markdown("<h2 style='margin:0;padding:0;color:#F1F5F9;'>EcoGuard RL</h2>", unsafe_allow_html=True)
    with top_m:
        module = st.radio(
            "Module",
            ["Digital Twin (Simulated)", "Hardware (Real-time)"],
            horizontal=True,
            label_visibility="collapsed",
        )

    if module == "Digital Twin (Simulated)":
        st.markdown(
            "<div class='sim-notice'>SIMULATED \u2013 Digital Twin, assumed motor parameters</div>",
            unsafe_allow_html=True,
        )
        if "sim" not in st.session_state or st.session_state.sim["mode"] != st.session_state.op_mode:
            init_sim_state(st.session_state.op_mode)

        model = load_ppo_model()
        sim = st.session_state.sim

        st.sidebar.markdown("<div class='sec-hdr'>Simulation Controls</div>", unsafe_allow_html=True)
        new_mode = st.sidebar.selectbox(
            "Control Mode",
            list(VALID_MODES),
            index=list(VALID_MODES).index(st.session_state.op_mode),
            format_func=lambda m: MODE_LABELS[m],
        )
        if new_mode != st.session_state.op_mode:
            st.session_state.op_mode = new_mode
            init_sim_state(new_mode)
            st.rerun()

        b1, b2 = st.sidebar.columns(2)
        if b1.button("Start", use_container_width=True):
            sim["running"] = True
        if b2.button("Pause", use_container_width=True):
            sim["running"] = False
        b3, b4 = st.sidebar.columns(2)
        if b3.button("Step", use_container_width=True):
            step_sim_once(model)
        if b4.button("Reset", use_container_width=True):
            init_sim_state(st.session_state.op_mode, seed=int(time.time()) % 10000)
            st.rerun()

        @st.fragment(run_every=0.5)
        def sim_fragment():
            if sim["running"] and not sim["done"]:
                step_sim_once(model)

            status_lbl = sim["source"].status()
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with top_r:
                st.markdown(
                    f"<div style='text-align:right;padding-top:4px;'>"
                    f"<span class='pill pill-ok'>{status_lbl}</span> "
                    f"<span class='mono' style='font-size:0.8rem;color:{THEME['muted']};margin-left:8px;'>{now_str}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            df = pd.DataFrame(sim["history"])
            has_data = not df.empty
            latest = df.iloc[-1] if has_data else None
            sys_lbl, sys_cls, sys_col, t_breach, c_breach = compute_safety_state(
                has_data,
                sim["estop"],
                bool(latest["alarm"]) if has_data else False,
                float(latest["temp_c"]) if has_data else None,
                float(latest["current_a"]) if has_data else None,
            )

            if nav_choice == "Home":
                render_kpi_row(df, "t_h")

                mid1, mid2, mid3, mid4 = st.columns([1.05, 1.0, 1.15, 1.25])
                with mid1:
                    render_motor_on_base(
                        float(latest["rpm"]) if has_data else None,
                        float(latest["temp_c"]) if has_data else None,
                        float(latest["applied_pct"]) if has_data else None,
                    )
                with mid2:
                    st.markdown(
                        f"""
                        <div class="card" style="border-color:{sys_col};">
                            <div class="sec-hdr">System Status</div>
                            <div style="margin:12px 0;"><span class="pill {sys_cls}">{sys_lbl}</span></div>
                            <div class="mono" style="font-size:0.8rem;color:{THEME['muted']};">
                                PPO: {f"{latest['ppo_pct']:.1f}%" if has_data else "—"} &middot;
                                Applied: {f"{latest['applied_pct']:.1f}%" if has_data else "—"}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with mid3:
                    t_badge = "<span class='pill pill-warn'>BREACH</span>" if t_breach else "<span class='pill pill-ok'>OK</span>"
                    c_badge = "<span class='pill pill-warn'>BREACH</span>" if c_breach else "<span class='pill pill-ok'>OK</span>"
                    e_badge = "<span class='pill pill-trip'>BREACH</span>" if sim["estop"] else "<span class='pill pill-ok'>OK</span>"
                    st.markdown(
                        f"""
                        <div class="card">
                            <div class="sec-hdr">Safety Monitoring</div>
                            <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                                <span>Temp limit ({gcfg.temp_soft_c:.0f} / {gcfg.temp_limit_c:.0f} °C)</span>{t_badge}
                            </div>
                            <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                                <span>Current limit ({gcfg.i_overload_a:.1f} A)</span>{c_badge}
                            </div>
                            <div style="display:flex;justify-content:space-between;">
                                <span>Emergency Stop</span>{e_badge}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with mid4:
                    st.markdown("<div class='card'><div class='sec-hdr'>Control Mode</div>", unsafe_allow_html=True)
                    render_control_mode_cards(st.session_state.op_mode)
                    sb1, sb2 = st.columns(2)
                    if sb1.button("Start", key="home_start", use_container_width=True):
                        sim["running"] = True
                        sim["estop"] = False
                        sim["source"].env.controller.clear_estop()
                    if sb2.button("Stop", key="home_stop", type="primary", use_container_width=True):
                        sim["estop"] = True
                        sim["running"] = False
                        sim["source"].env.controller.trigger_estop()
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

                bot1, bot2, bot3 = st.columns([2.0, 1.1, 0.9])
                with bot1:
                    st.markdown("<div class='sec-hdr'>Real-Time Trends</div>", unsafe_allow_html=True)
                    if has_data:
                        render_combined_trends(df, "t_h", "Simulated Hour (h)")
                    else:
                        st.info("Waiting for first step. Click Start or Step.")
                with bot2:
                    cur_ppo = summary["modes"].get(st.session_state.op_mode, {}).get("PPO Safe-RL (this project)", {})
                    pct = cur_ppo.get("cost_reduction_vs_fixed_pct", 0.0)
                    ci = cur_ppo.get("cost_reduction_ci95", [0.0, 0.0])
                    st.markdown(
                        f"""
                        <div class="card">
                            <div class="sec-hdr">Energy Optimisation</div>
                            <div class="mono" style="font-size:1.8rem;font-weight:700;color:{THEME['green']};">{pct:.2f}% saved</div>
                            <div class="mono" style="font-size:0.78rem;color:{THEME['muted']};">
                                95% CI [{ci[0]:.2f}%, {ci[1]:.2f}%] &middot; assumed params
                            </div>
                            <div class="mono" style="font-size:0.86rem;margin-top:8px;">
                                Energy: {f"{latest['energy_wh']:.1f} Wh" if has_data else "—"} &middot;
                                Cost: {f"Rs {latest['cost_rs']:.3f}" if has_data else "—"}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with bot3:
                    render_thermal_scale_preview(float(latest["temp_c"]) if has_data else None)

            elif nav_choice == "Analytics":
                st.markdown("<div class='sec-hdr'>100-Day Evaluation Summary &amp; SHAP</div>", unsafe_allow_html=True)
                tabs = st.tabs([MODE_LABELS[m] for m in VALID_MODES if m in summary["modes"]])
                for tab, m in zip(tabs, [m for m in VALID_MODES if m in summary["modes"]]):
                    with tab:
                        st.dataframe(pd.DataFrame(summary["modes"][m]).T, use_container_width=True)
                render_shap_chart()

            elif nav_choice == "Control":
                render_control_mode_cards(st.session_state.op_mode)
                c1, c2 = st.columns(2)
                if c1.button("Trigger Emergency Stop", type="primary", use_container_width=True):
                    sim["estop"] = True
                    sim["source"].env.controller.trigger_estop()
                    st.rerun()
                if c2.button("Clear Emergency Stop", use_container_width=True):
                    sim["estop"] = False
                    sim["source"].env.controller.clear_estop()
                    st.rerun()

            elif nav_choice == "Safety Logs":
                st.markdown("<div class='sec-hdr'>Guardrail Override Log</div>", unsafe_allow_html=True)
                if sim["overrides"]:
                    st.dataframe(pd.DataFrame(sim["overrides"]), use_container_width=True, hide_index=True)
                else:
                    st.info("No guardrail overrides recorded yet.")

            elif nav_choice == "Settings":
                st.markdown("<div class='sec-hdr'>Digital Twin Replay Sub-View</div>", unsafe_allow_html=True)
                choice = st.radio("Controller Trace", list(TRACES), horizontal=True)
                tr = pd.read_csv(RES / TRACES[choice])
                tr["bus_v"] = 24.0
                render_combined_trends(tr, "t_h", "Hour of Day (h)")

        sim_fragment()

    else:
        # Hardware (Real-time) Module ------------------------------------------
        hw = st.session_state.hw
        st.sidebar.markdown("<div class='sec-hdr'>Hardware Source</div>", unsafe_allow_html=True)
        conn_kind = st.sidebar.radio("Source Type", ["USB Serial (ESP32-S3)", "Test Feed (file)"])
        if conn_kind == "USB Serial (ESP32-S3)":
            port = st.sidebar.text_input("Serial Port", value="COM3")
            if st.sidebar.button("Choose Serial Port / Connect", use_container_width=True):
                try:
                    hw["source"] = SerialSource(port=port)
                    hw["history"] = []
                except Exception as exc:
                    st.sidebar.error(f"Could not open {port}: {exc}")
        else:
            feed_path = st.sidebar.text_input("Test Feed File", value="logs/fake_esp32.txt")
            if st.sidebar.button("Connect Test Feed", use_container_width=True):
                hw["source"] = TestFeedSource(feed_path=feed_path)
                hw["history"] = []

        hw["cmd_pwm"] = st.sidebar.slider("Requested PWM (%)", 0.0, 100.0, float(hw["cmd_pwm"]), 5.0)

        @st.fragment(run_every=0.5)
        def hw_fragment():
            src = hw["source"]
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if src is None:
                with top_r:
                    st.markdown(
                        f"<div style='text-align:right;padding-top:4px;'><span class='pill pill-warn'>NO DATA</span> "
                        f"<span class='mono' style='font-size:0.8rem;color:{THEME['muted']};margin-left:8px;'>{now_str}</span></div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    "<div class='card'><strong>Waiting for ESP32 on USB.</strong> Use the sidebar to choose a serial port (or Test Feed).</div>",
                    unsafe_allow_html=True,
                )
                return

            reading = src.next_reading()
            if reading is not None:
                hw["history"].append({
                    "t_s": reading.time_ms / 1000.0,
                    "rpm": reading.rpm,
                    "current_a": reading.current_a,
                    "bus_v": reading.bus_v,
                    "temp_c": reading.temp_c,
                    "pwm_pct": reading.pwm_pct,
                    "estop": reading.estop,
                })
                if len(hw["history"]) > 300:
                    hw["history"] = hw["history"][-300:]

            if hw["estop"]:
                src.trigger_estop()
            else:
                src.clear_estop()
            hw["last_pwm_pct"] = src.send_command(0.0 if hw["estop"] else hw["cmd_pwm"], st.session_state.op_mode)

            st_lbl = src.status()
            pill_cls = "pill-ok" if st_lbl == "HARDWARE LIVE" else ("pill-warn" if "TEST FEED" in st_lbl else "pill-trip")
            age_s = src.last_reading_age_s()
            wall_t = src.last_reading_wall_time()
            age_txt = f"{age_s:.1f} s ago" if age_s is not None else "—"
            time_txt = datetime.fromtimestamp(wall_t).strftime("%H:%M:%S") if wall_t else "—"

            with top_r:
                st.markdown(
                    f"<div style='text-align:right;padding-top:4px;'><span class='pill {pill_cls}'>{st_lbl}</span> "
                    f"<span class='mono' style='font-size:0.8rem;color:{THEME['muted']};margin-left:8px;'>{now_str}</span></div>",
                    unsafe_allow_html=True,
                )

            if not hw["history"]:
                st.markdown(
                    "<div class='card'><strong>Waiting for ESP32 on USB.</strong> Port opened; no valid telemetry lines received yet.</div>",
                    unsafe_allow_html=True,
                )
                return

            df = pd.DataFrame(hw["history"])
            latest = df.iloc[-1]
            sys_lbl, sys_cls, sys_col, t_breach, c_breach = compute_safety_state(
                True, hw["estop"] or latest["estop"] == 1, src._last_alarm,
                float(latest["temp_c"]), float(latest["current_a"]),
            )

            render_kpi_row(df, "t_s")
            mid1, mid2, mid3, mid4 = st.columns([1.05, 1.0, 1.15, 1.25])
            with mid1:
                render_motor_on_base(float(latest["rpm"]), float(latest["temp_c"]), float(latest["pwm_pct"]))
            with mid2:
                st.markdown(
                    f"""
                    <div class="card" style="border-color:{sys_col};">
                        <div class="sec-hdr">System Status</div>
                        <div style="margin:10px 0;"><span class="pill {sys_cls}">{sys_lbl}</span></div>
                        <div class="mono" style="font-size:0.78rem;color:{THEME['muted']};">
                            Last: {time_txt} ({age_txt})<br/>Sent PWM: {hw['last_pwm_pct']:.1f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with mid3:
                t_badge = "<span class='pill pill-warn'>BREACH</span>" if t_breach else "<span class='pill pill-ok'>OK</span>"
                c_badge = "<span class='pill pill-warn'>BREACH</span>" if c_breach else "<span class='pill pill-ok'>OK</span>"
                e_badge = "<span class='pill pill-trip'>BREACH</span>" if hw["estop"] else "<span class='pill pill-ok'>OK</span>"
                st.markdown(
                    f"""
                    <div class="card">
                        <div class="sec-hdr">Safety Monitoring</div>
                        <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                            <span>Temp limit ({gcfg.temp_soft_c:.0f} / {gcfg.temp_limit_c:.0f} °C)</span>{t_badge}
                        </div>
                        <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                            <span>Current limit ({gcfg.i_overload_a:.1f} A)</span>{c_badge}
                        </div>
                        <div style="display:flex;justify-content:space-between;">
                            <span>Emergency Stop</span>{e_badge}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with mid4:
                st.markdown("<div class='card'><div class='sec-hdr'>Emergency Control</div>", unsafe_allow_html=True)
                render_control_mode_cards(st.session_state.op_mode)
                sb1, sb2 = st.columns(2)
                if sb1.button("Clear E-Stop", key="hw_clear", use_container_width=True):
                    hw["estop"] = False
                    src.clear_estop()
                    st.rerun()
                if sb2.button("Stop", key="hw_stop", type="primary", use_container_width=True):
                    hw["estop"] = True
                    src.trigger_estop()
                    src.send_command(0.0, st.session_state.op_mode)
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

            bot1, bot2 = st.columns([2.2, 0.9])
            with bot1:
                st.markdown("<div class='sec-hdr'>Real-Time Trends</div>", unsafe_allow_html=True)
                render_combined_trends(df, "t_s", "Device Time (s)")
            with bot2:
                render_thermal_scale_preview(float(latest["temp_c"]))

        hw_fragment()


if __name__ == "__main__":
    main()
