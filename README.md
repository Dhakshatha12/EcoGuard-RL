# Safe-RL Industrial Energy & Throughput Optimisation: Digital Twin (v0.1)

Simulation stage of the Vishwakarma Awards 2026-27 project
*"Autonomous Industrial Energy & Throughput Optimization using Safe Reinforcement Learning:
A Hardware-in-the-Loop Approach"* (Application ID VK26-IITI-AHM-0297).

> **Status: simulation only.** No hardware has been built or measured yet. All motor
> parameters are *assumed* values for a 24 V, ~100 W class geared DC motor
> (see `docs/CALIBRATION_PLAN.md`). Results are labelled as Digital Twin output and must
> not be read as hardware results.
>
> **Development note:** the initial version of this code was drafted with AI coding
> assistance (Claude, Anthropic). The team is responsible for reviewing, running and
> extending it.

## What is here

| Path | Purpose |
|---|---|
| `src/safe_rl_hil/digital_twin.py` | DC-motor twin: electrical, quasi-static mechanical, first-order thermal model, energy and throughput |
| `src/safe_rl_hil/profiles.py` | Time-of-Day tariff (illustrative), production demand, ambient, jam and supply-sag disturbances |
| `src/safe_rl_hil/guardrail.py` | **Independent Safety Guardrail**: reference model for the ESP32-S3 firmware |
| `src/safe_rl_hil/env.py` | Gymnasium environment (06:00-22:00 day, 5-min decisions, 10 s inner loop, 0.2 s during faults) |
| `src/safe_rl_hil/baselines.py` | Fixed-speed, demand-following and rule-based ToD controllers |
| `scripts/train_ppo.py` | PPO training (Stable-Baselines3) |
| `scripts/evaluate.py` | 100 unseen days per mode, all controllers, same guardrail; hot-day safety stress test |
| `scripts/fault_injection.py` | Fan failure, jam, detached sensor, link loss, invalid commands, supply sag |
| `scripts/loop_rate_study.py` | How fast the guardrail loop must run to contain a jam |
| `scripts/explain_shap.py` | SHAP attribution of the policy's PWM decision |
| `scripts/make_figures.py` | Figures in `results/figures/` |
| `dashboard/app.py` | Streamlit dashboard prototype (simulation replay) |
| `tests/` | Unit tests for guardrail rules and twin physics (`pytest -q`) |

## Agent formulation

* **Observation (15):** time of day, current and next-hour ToD tariff, remaining demand,
  required production rate, motor speed, current, bus voltage, motor temperature,
  ambient temperature, mode one-hot flags (Eco-Saver / Normal / Turbo-Urgent),
  previous duty, guardrail-active flag.
* **Action:** PWM duty request in [0, 1] every 5 minutes.
* **Policy architecture:** A single PPO policy (`results/ppo_policy.zip`) is trained across
  all three modes with the mode one-hot vector as part of the observation, rather than
  training three separate policies. This shares motor-dynamics and guardrail-avoidance
  experience across modes and keeps deployment to a single policy file.
* **Reward:** credit for needed units produced - weighted energy cost (weight 1.0 Eco-Saver,
  0.65 Normal, 0.3 Turbo-Urgent) - penalties for guardrail interventions and running hot;
  end-of-day penalty for unmet demand (3.0 Eco-Saver, 4.0 Normal, 5.0 Turbo-Urgent).
* **Safety:** the guardrail filters every request (clamp, ramp limit, thermal derate 70 C /
  trip 78 C / limit 80 C, stall cut-off 12 A, voltage window 20-27 V, watchdog, sensor
  plausibility vs a thermal observer). Hard-wired E-stop, fuse and BTS7960 protection sit
  outside the software.

## Run each module

| Task | Direct command | `main.py` subcommand |
|---|---|---|
| Setup environment | `pip install -r requirements.txt` | - |
| Unit tests | `pytest -q` | - |
| Train PPO | `python scripts/train_ppo.py --steps 1000000 --seed 7` | `python main.py train --steps 1000000 --seed 7` |
| Evaluate (3 modes + stress) | `python scripts/evaluate.py` | `python main.py evaluate` |
| Fault injection (A-G) | `python scripts/fault_injection.py` | `python main.py faults` |
| SHAP explainability | `python scripts/explain_shap.py` | `python main.py shap` |
| Generate figures | `python scripts/make_figures.py` | `python main.py figures` |
| Streamlit dashboard | `streamlit run dashboard/app.py` | `python main.py dashboard` |

See `SETUP.md` for step-by-step Windows and Linux setup instructions.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q
python scripts/train_ppo.py --steps 1500000 --seed 7
python scripts/evaluate.py
python scripts/fault_injection.py
python scripts/loop_rate_study.py
python scripts/explain_shap.py
python scripts/make_figures.py
streamlit run dashboard/app.py
```

## Next steps (hardware phase)

1. Procure parts; identify motor and thermal parameters on the bench; recalibrate the twin.
2. Port `guardrail.py` rules to ESP32-S3 firmware (>= 10 Hz loop), re-run the unit-test vectors.
3. Close the HIL loop (PPO on laptop <-> ESP32-S3 over USB serial), then compare measured
   energy cost, throughput and temperature against fixed-speed operation.
