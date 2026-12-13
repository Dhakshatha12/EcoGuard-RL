# Digital Twin calibration plan (before any result is called "validated")

The current twin uses **assumed** parameters for a 24 V, ~100 W class geared DC motor.
Once the motor, BTS7960 driver and sensors are procured, replace every assumed value:

| Parameter | How it will be identified on the bench | Instrument |
|---|---|---|
| Armature resistance `r_arm_25c` | Locked-rotor low-voltage test, V/I at 25 C | Bench PSU + INA219 (10 mOhm shunt) |
| Back-EMF / torque constant `k_e` | Spin motor at known RPM, measure open-circuit voltage | Encoder + multimeter |
| Friction `t_coulomb`, `b_visc` | Steady-state current at 5+ speeds (no load, nominal load) | Encoder + current sensor |
| Thermal `c_th`, `r_th`, `r_th_fan` | Heat-run at fixed current, fit first-order rise/decay, fan on/off | 2x DS18B20 (motor body + ambient) |
| Load model `load_factor` | Current at speed with representative conveyor/brake load | Prony brake or belt load |
| Throughput `revs_per_unit` | Defined by the conveyor/test-rig geometry | - |

Acceptance criteria for "twin calibrated":
* steady-state speed error < 5 % and current error < 10 % across 5 duty levels;
* temperature prediction error < 3 K over a 60-minute heat run;
* guardrail observer residual < 5 K in normal operation (alarm threshold is 15 K).

Only after this will simulated energy-cost results be re-run and reported as
"calibrated simulation", and only HIL measurements will be reported as "measured".
