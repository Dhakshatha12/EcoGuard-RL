"""Physics sanity checks for the Digital Twin and the environment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from safe_rl_hil.baselines import FixedSpeedPolicy, run_policy  # noqa: E402
from safe_rl_hil.digital_twin import MotorDigitalTwin  # noqa: E402
from safe_rl_hil.env import OBS_NAMES, IndustrialEnergyEnv, RewardConfig  # noqa: E402
from safe_rl_hil.profiles import VALID_MODES, sample_scenario  # noqa: E402


def test_electrical_power_balance():
    tw = MotorDigitalTwin()
    p = tw.p
    for duty in (0.3, 0.6, 1.0):
        w, i = tw.steady_operating_point(duty, 24.0, 1.0, 25.0)
        r = tw.resistance(25.0) + p.r_driver
        v_a = duty * 24.0
        assert v_a * i == pytest.approx(i * i * r + p.k_e * w * i, rel=1e-9)


def test_speed_increases_with_duty_and_stall_draws_full_current():
    tw = MotorDigitalTwin()
    speeds = [tw.steady_operating_point(d, 24.0, 1.0, 25.0)[0] for d in (0.2, 0.5, 1.0)]
    assert speeds[0] < speeds[1] < speeds[2]
    w, i = tw.steady_operating_point(0.5, 24.0, 50.0, 25.0)   # jammed load
    assert w == 0.0
    assert i == pytest.approx(12.0 / (tw.resistance(25.0) + tw.p.r_driver))


def test_thermal_model_reaches_expected_steady_state():
    tw = MotorDigitalTwin()
    tw.reset(temp_c=30.0)
    for _ in range(400):
        m = tw.step(0.6, 30.0, t_ambient=30.0, load_factor=1.0, fan_on=False)
    expected = 30.0 + m["p_heat_w"] * tw.p.r_th
    assert tw.state.temp_c == pytest.approx(expected, abs=0.2)


def test_episode_length_and_observation_shape():
    env = IndustrialEnergyEnv()
    obs, _ = env.reset(seed=1)
    assert obs.shape == (len(OBS_NAMES),)
    steps, done = 0, False
    while not done:
        obs, r, done, trunc, info = env.step(env.action_space.sample())
        steps += 1
        assert np.all(np.isfinite(obs))
    assert steps == 192 and "episode_metrics" in info


def test_no_thermal_breach_with_guardrail_on_hot_days():
    env = IndustrialEnergyEnv()
    rng = np.random.default_rng(123)
    for _ in range(10):
        sc = sample_scenario(rng, mode="turbo", hot=True)
        m = run_policy(env, FixedSpeedPolicy(), sc)
        assert m["breach_minutes"] == 0.0
        assert m["max_temp_c"] <= 80.0


def test_normal_mode_observation_and_reward_weights():
    rcfg = RewardConfig()
    assert rcfg.w_cost_turbo < rcfg.w_cost_normal < rcfg.w_cost_eco
    assert rcfg.k_short_eco < rcfg.k_short_normal < rcfg.k_short_turbo

    env = IndustrialEnergyEnv()
    idx = {name: OBS_NAMES.index(name) for name in ("mode_eco", "mode_normal", "mode_turbo")}
    for mode, expected in (("eco", (1.0, 0.0, 0.0)),
                           ("normal", (0.0, 1.0, 0.0)),
                           ("turbo", (0.0, 0.0, 1.0))):
        sc = sample_scenario(np.random.default_rng(0), mode=mode)
        obs, _ = env.reset(options={"scenario": sc})
        assert (obs[idx["mode_eco"]], obs[idx["mode_normal"]], obs[idx["mode_turbo"]]) == expected
        _, _, _, _, info = env.step_duty(0.5)
        assert info["mode"] == mode


def test_sample_scenario_covers_all_three_modes():
    rng = np.random.default_rng(42)
    seen = {sample_scenario(rng).mode for _ in range(50)}
    assert seen == set(VALID_MODES)
