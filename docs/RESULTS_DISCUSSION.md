# Simulation Results & Discussion

> **Disclaimer:** All results below are **simulation with assumed parameters** (Digital Twin, no hardware connected). They must not be read as measured hardware results.

## 1. Evaluation Results (100 Unseen Simulated Days per Mode)

Generated directly from `results/eval_summary.json`:

| Mode | Controller | Cost/unit (paise) | Wh/unit | Cost Reduction vs Fixed (95% CI) | Demand Met | Interventions/day | Breach min (total) | Max Temp (C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Eco-Saver | Demand-following (even spread) | 0.3155 | 0.4170 | 15.19% [14.13, 16.26] | 100.00% | 0.44 | 0.00 | 69.3 |
| Eco-Saver | Fixed speed (conventional) | 0.3720 | 0.5203 | 0.00% [0.00, 0.00] | 100.00% | 3.17 | 0.00 | 70.6 |
| Eco-Saver | PPO Safe-RL (this project) | 0.3086 | 0.4242 | 17.03% [15.97, 18.12] | 100.00% | 0.35 | 0.00 | 60.7 |
| Eco-Saver | Rule-based ToD scheduler | 0.3072 | 0.4231 | 17.37% [16.27, 18.53] | 100.00% | 0.44 | 0.00 | 67.6 |
| Normal | Demand-following (even spread) | 0.3414 | 0.4436 | 6.48% [5.58, 7.45] | 100.00% | 0.80 | 0.00 | 71.6 |
| Normal | Fixed speed (conventional) | 0.3644 | 0.5165 | 0.00% [0.00, 0.00] | 100.00% | 7.55 | 0.00 | 75.4 |
| Normal | PPO Safe-RL (this project) | 0.3432 | 0.4722 | 5.91% [5.17, 6.71] | 99.99% | 0.63 | 0.00 | 68.1 |
| Normal | Rule-based ToD scheduler | 0.3325 | 0.4582 | 8.90% [8.08, 9.78] | 100.00% | 3.09 | 0.00 | 75.4 |
| Turbo-Urgent | Demand-following (even spread) | 0.3463 | 0.4572 | 3.17% [2.76, 3.61] | 100.00% | 0.55 | 0.00 | 70.7 |
| Turbo-Urgent | Fixed speed (conventional) | 0.3573 | 0.5094 | 0.00% [0.00, 0.00] | 100.00% | 7.71 | 0.00 | 73.8 |
| Turbo-Urgent | PPO Safe-RL (this project) | 0.3476 | 0.4909 | 2.74% [2.53, 2.96] | 100.00% | 0.53 | 0.00 | 71.7 |
| Turbo-Urgent | Rule-based ToD scheduler | 0.3377 | 0.4759 | 5.57% [5.20, 5.98] | 100.00% | 4.44 | 0.00 | 73.8 |

## 2. Target Assessment (20% Energy-Cost Reduction)

The 20% energy-cost reduction target was **not met** in these simulations:
- In **Eco-Saver** mode, PPO achieved **17.03%** cost reduction vs. fixed-speed operation (95% CI: [15.97%, 18.12%]), and the rule-based ToD scheduler achieved **17.37%** (95% CI: [16.27%, 18.53%]).
- In **Normal** mode, PPO achieved **5.91%** (rule-based: **8.90%**).
- In **Turbo-Urgent** mode, PPO achieved **2.74%** (rule-based: **5.57%**).

## 3. Why the Rule-Based ToD Scheduler Matched or Outperformed PPO

In Eco-Saver mode, the rule-based ToD scheduler achieved **17.37%** cost reduction (0.3072 paise/unit, 0.4231 Wh/unit) compared to PPO's **17.03%** (0.3086 paise/unit, 0.4242 Wh/unit). The confidence intervals overlap, and in Normal and Turbo-Urgent modes the rule-based scheduler also achieved lower cost per unit (0.3325 vs. 0.3432 paise/unit in Normal; 0.3377 vs. 0.3476 paise/unit in Turbo-Urgent).

Based on the simulation structure and observed metrics:
1. **Exact knowledge of the tariff and capacity curve:** `RuleBasedToDPolicy` directly reads the deterministic `tod_multiplier` schedule across all remaining 5-minute slots and uses a fixed `EFFICIENT_RATE = 0.40` (near the twin's minimum Wh/unit) with a 0.97 capacity margin. By contrast, PPO only observes `tariff_now`, `tariff_next_hour`, `time_of_day`, `remaining_demand`, and `required_rate`, and must learn the optimal rate-vs-tariff trade-off from scalar rewards across three modes simultaneously.
2. **Conservative guardrail avoidance:** PPO incurred fewer guardrail interventions per day than the rule-based scheduler in Normal (0.63 vs. 3.09) and Turbo-Urgent (0.53 vs. 4.44) modes, and lower peak temperature in Eco-Saver (60.7 C vs. 67.6 C), consistent with its explicit `w_intervention` and `w_hot` reward penalties.
3. **Evidence limits:** Only one training seed (`seed=7`) and a 600,000-step training budget were evaluated here; we cannot claim whether a larger budget, separate per-mode policies, or hyperparameter tuning would close the remaining gap to the rule-based scheduler.

## 4. Limitations & Calibration Requirements

- **Assumed parameters:** All electrical, mechanical, and thermal parameters (`MotorParams` in `digital_twin.py`), ToD tariff blocks, and disturbance probabilities are assumed placeholders for a 24 V, ~100 W class geared DC motor.
- **Simulation only:** No physical motor, BTS7960 driver, INA219/DS18B20 sensors, or ESP32-S3 hardware is connected.
- **No stochastic sensor noise model:** Measurements (`temp_c`, `current_a`, `v_bus`, `omega`) are noiseless twin outputs unless altered by scripted fault hooks (e.g., sensor detachment).
- **Required calibration before hardware claims:** As specified in `docs/CALIBRATION_PLAN.md`, bench identification is required for `r_arm_25c`, `k_e`, `t_coulomb`, `b_visc`, `c_th`, `r_th`, `r_th_fan`, and `load_factor`, meeting <5% speed error, <10% current error, <3 K thermal prediction error, and <5 K observer residual in normal operation.

## 5. PPO Policy Model Card

- **Algorithm:** PPO (Stable-Baselines3), `MlpPolicy` (`pi=[64,64]`, `vf=[64,64]`, `Tanh`).
- **Observation space (15):** `time_of_day`, `tariff_now`, `tariff_next_hour`, `remaining_demand`, `required_rate`, `motor_speed`, `motor_current`, `bus_voltage`, `motor_temp`, `ambient_temp`, `mode_eco`, `mode_normal`, `mode_turbo`, `prev_duty`, `guardrail_active`.
- **Action space (1):** Continuous scalar in `[-1, 1]`, mapped linearly to PWM duty request in `[0, 1]` every 300 s (5 min).
- **Reward:** Normalised production credit (`k_prod = 1.0`) minus mode-weighted energy cost (`w_cost`: 1.0 Eco-Saver, 0.65 Normal, 0.30 Turbo-Urgent), minus guardrail intervention (`0.02`) and high-temperature (`0.02` per 10 K above 70 C) penalties, plus end-of-day unmet-demand penalty (`k_short`: 3.0 Eco-Saver, 4.0 Normal, 5.0 Turbo-Urgent).
- **Training budget & seed:** 600,000 timesteps, `n_envs = 8`, `seed = 7`.
- **Guardrail coupling:** Every proposed PWM duty passes through `MotorController` -> `SafetyGuardrail` (`ramp_per_s = 0.02`, `temp_soft_c = 70 C`, `temp_trip_c = 78 C`, `temp_limit_c = 80 C` -> `10%` cooling PWM, `i_stall_a = 12 A`, `v_min/v_max = 20-27 V`, `watchdog_s = 750 s`, software E-stop).
