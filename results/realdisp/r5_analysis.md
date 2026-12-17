# REALDISP R5 results (descriptive; registered 2026-12-17 in docs/decisions.md)

Unit = one value per evaluation seed (10 seeds); differences with seed-level 95% bootstrap CIs; no p-values.
Detector tables (R5.1 transferred PH and R5.4 re-tuned PH, no adaptation): `r5_detector.md`.

## R5.2 Oracle trigger on natural displacement N1 (does the late alarm or the repair limit recovery?)

Pre-drift F1 of the displaced clients: 0.965.

| system | post-change F1 | last 30 rounds (not registered) | worst displaced client |
|---|---|---|---|
| No adaptation | 0.398 | 0.398 | 0.051 |
| PH + align | 0.571 | 0.586 | 0.316 |
| PH + head | 0.584 | 0.663 | 0.331 |
| TLA | 0.585 | 0.618 | 0.364 |
| Oracle trigger + align | 0.549 | 0.555 | 0.297 |
| Oracle trigger + head | 0.569 | 0.625 | 0.298 |

| difference | post-change F1 [95% CI] | last 30 rounds [95% CI] |
|---|---|---|
| Oracle trigger + align - PH + align | -0.022 [-0.039, -0.006] | -0.031 [-0.053, -0.009] |
| Oracle trigger + head - PH + head | -0.015 [-0.019, -0.011] | -0.038 [-0.047, -0.028] |
| Oracle trigger + head - Oracle trigger + align | +0.020 [-0.011, +0.049] | +0.070 [+0.036, +0.103] |

## R5.3 Mutual displacement N2 (clients 2, 5, 15 switch to mutual<k> at round 30; descriptive)

Post-change macro-F1 of the displaced clients, mean over 10 seeds (pre-drift F1 in the first row).

| system | mutual4 | mutual5 | mutual6 | mutual7 | mean | uplink kB |
|---|---|---|---|---|---|---|
| (pre-drift) | 0.971 | 0.974 | 0.974 | 0.974 | 0.973 | |
| No adaptation | 0.127 | 0.039 | 0.013 | 0.018 | 0.049 | 0 |
| PH + FedProx | 0.198 | 0.112 | 0.068 | 0.094 | 0.118 | 2476 |
| PH + align | 0.426 | 0.264 | 0.279 | 0.267 | 0.309 | 0 |
| PH + head | 0.349 | 0.416 | 0.294 | 0.334 | 0.348 | 0 |
| TLA | 0.478 | 0.325 | 0.330 | 0.266 | 0.350 | 0 |
| Oracle trigger + align | 0.321 | 0.220 | 0.223 | 0.226 | 0.248 | 0 |
| Oracle trigger + head | 0.332 | 0.401 | 0.280 | 0.319 | 0.333 | 0 |

| difference (mean over k, per seed) | post-change F1 [95% CI] |
|---|---|
| TLA - No adaptation | +0.300 [+0.278, +0.321] |
| TLA - PH + FedProx | +0.232 [+0.209, +0.253] |
| TLA - PH + head | +0.001 [-0.020, +0.021] |
| PH + head - PH + align | +0.039 [+0.022, +0.057] |
| Oracle trigger + head - PH + head | -0.015 [-0.018, -0.012] |
| Oracle trigger + align - PH + align | -0.061 [-0.072, -0.050] |

Per subject (post-change F1, mean over seeds; '-' = no such recording):

| system | subject | mutual4 | mutual5 | mutual6 | mutual7 |
|---|---|---|---|---|---|
| No adaptation | 2 | 0.173 | 0.076 | 0.019 | 0.020 |
| No adaptation | 5 | 0.081 | 0.028 | 0.018 | 0.019 |
| No adaptation | 15 | - | 0.012 | 0.003 | 0.015 |
| PH + align | 2 | 0.425 | 0.292 | 0.324 | 0.313 |
| PH + align | 5 | 0.427 | 0.240 | 0.262 | 0.405 |
| PH + align | 15 | - | 0.260 | 0.252 | 0.084 |
| PH + head | 2 | 0.377 | 0.349 | 0.312 | 0.329 |
| PH + head | 5 | 0.320 | 0.592 | 0.261 | 0.284 |
| PH + head | 15 | - | 0.308 | 0.309 | 0.390 |
| TLA | 2 | 0.457 | 0.399 | 0.363 | 0.279 |
| TLA | 5 | 0.499 | 0.284 | 0.320 | 0.401 |
| TLA | 15 | - | 0.293 | 0.306 | 0.117 |

PH (PAMAP2 0.05/8) recall within 20 rounds on N2, from the PH + head runs: 1.00. Typer A chose 'virtual' (input alignment) in 95% of 121 calls.

## R5.4 Page-Hinkley re-tuned on REALDISP (0.02/4) vs transferred PAMAP2 setting (0.05/8)

Post-change F1 of drifted clients; difference = re-tuned - transferred, per seed. Clean-client F1 and alarms per stream also shown.

| setting | system | PAMAP2 PH | re-tuned PH | difference [95% CI] | clean F1 (PAMAP2 / re-tuned) | alarms per stream (PAMAP2 / re-tuned) |
|---|---|---|---|---|---|---|
| N1 natural_self | PH + align | 0.571 | 0.587 | +0.016 [+0.004, +0.030] | 0.972 / 0.972 | 5.8 / 12.4 |
| N1 natural_self | PH + head | 0.584 | 0.592 | +0.008 [+0.004, +0.011] | 0.972 / 0.974 | 5.9 / 8.2 |
| N1 natural_self | TLA | 0.585 | 0.569 | -0.015 [-0.029, -0.001] | 0.972 / 0.972 | 5.6 / 10.0 |
| S1 virtual_gain_partial | PH + align | 0.895 | 0.906 | +0.011 [-0.000, +0.023] | 0.972 / 0.972 | 5.0 / 7.4 |
| S1 virtual_gain_partial | PH + head | 0.776 | 0.778 | +0.002 [-0.002, +0.006] | 0.972 / 0.974 | 5.0 / 5.9 |
| S1 virtual_gain_partial | TLA | 0.880 | 0.890 | +0.010 [-0.003, +0.022] | 0.972 / 0.972 | 4.9 / 5.8 |
| S1 virtual_offset_partial | PH + align | 0.895 | 0.919 | +0.025 [+0.012, +0.039] | 0.972 / 0.972 | 5.1 / 6.6 |
| S1 virtual_offset_partial | PH + head | 0.827 | 0.837 | +0.010 [+0.003, +0.016] | 0.972 / 0.974 | 5.0 / 5.8 |
| S1 virtual_offset_partial | TLA | 0.876 | 0.907 | +0.031 [+0.025, +0.036] | 0.972 / 0.972 | 4.9 / 6.1 |
| S1 virtual_rotation_partial | PH + align | 0.873 | 0.909 | +0.036 [+0.028, +0.047] | 0.972 / 0.972 | 3.6 / 6.6 |
| S1 virtual_rotation_partial | PH + head | 0.851 | 0.873 | +0.022 [+0.015, +0.029] | 0.972 / 0.974 | 3.6 / 5.5 |
| S1 virtual_rotation_partial | TLA | 0.867 | 0.905 | +0.038 [+0.026, +0.051] | 0.972 / 0.972 | 3.5 / 5.8 |
| S1 real_partial | PH + align | 0.686 | 0.645 | -0.041 [-0.062, -0.017] | 0.972 / 0.972 | 6.1 / 10.2 |
| S1 real_partial | PH + head | 0.895 | 0.907 | +0.012 [+0.009, +0.016] | 0.972 / 0.974 | 5.0 / 5.7 |
| S1 real_partial | TLA | 0.736 | 0.697 | -0.039 [-0.068, -0.013] | 0.972 / 0.972 | 6.3 / 10.8 |
| S2 virtual_rotation_partial | PH + align | 0.875 | 0.914 | +0.040 [+0.031, +0.049] | 0.972 / 0.972 | 3.5 / 6.6 |
| S2 virtual_rotation_partial | PH + head | 0.860 | 0.881 | +0.022 [+0.014, +0.029] | 0.972 / 0.974 | 3.5 / 5.5 |
| S2 virtual_rotation_partial | TLA | 0.874 | 0.909 | +0.035 [+0.025, +0.046] | 0.972 / 0.972 | 3.4 / 5.7 |
| S2 real_partial | PH + align | 0.718 | 0.665 | -0.053 [-0.073, -0.036] | 0.972 / 0.972 | 6.0 / 10.8 |
| S2 real_partial | PH + head | 0.884 | 0.901 | +0.017 [+0.015, +0.019] | 0.972 / 0.974 | 5.0 / 6.0 |
| S2 real_partial | TLA | 0.742 | 0.691 | -0.051 [-0.084, -0.021] | 0.972 / 0.972 | 6.1 / 10.8 |
| S3 virtual_rotation_partial | PH + align | 0.887 | 0.890 | +0.003 [-0.003, +0.009] | 0.972 / 0.972 | 1.6 / 5.9 |
| S3 virtual_rotation_partial | PH + head | 0.889 | 0.901 | +0.013 [+0.008, +0.017] | 0.972 / 0.974 | 1.6 / 5.2 |
| S3 virtual_rotation_partial | TLA | 0.884 | 0.887 | +0.003 [-0.005, +0.012] | 0.972 / 0.972 | 1.7 / 5.6 |
| S3 real_partial | PH + align | 0.809 | 0.767 | -0.041 [-0.071, -0.011] | 0.972 / 0.972 | 3.1 / 8.8 |
| S3 real_partial | PH + head | 0.881 | 0.883 | +0.001 [-0.005, +0.007] | 0.972 / 0.974 | 3.3 / 6.7 |
| S3 real_partial | TLA | 0.840 | 0.789 | -0.050 [-0.066, -0.034] | 0.972 / 0.972 | 3.4 / 8.1 |

Injected mean (8 variants):

| system | PAMAP2 PH | re-tuned PH | difference [95% CI] |
|---|---|---|---|
| PH + align | 0.830 | 0.827 | -0.003 [-0.008, +0.003] |
| PH + head | 0.858 | 0.870 | +0.012 [+0.010, +0.015] |
| TLA | 0.837 | 0.834 | -0.003 [-0.009, +0.004] |
