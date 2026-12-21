# REALDISP R4 results (evaluation seeds; plan registered at commit 09dd4c3)

## A — confirmatory (PAMAP2 type classifier unchanged)

Natural sensor displacement N1, post-change macro-F1 of the displaced clients, mean of 10 evaluation seeds.

| | hypothesis | TLA | other | difference [95% CI] | seeds TLA better | p | p (Holm) | result |
|---|---|---|---|---|---|---|---|---|
| H1 | TLA > No adaptation | 0.585 | 0.398 | +0.186 [+0.157, +0.216] | 10/10 | 0.0010 | 0.0029 | supported |
| H2 | TLA > PH + FedProx | 0.585 | 0.448 | +0.137 [+0.099, +0.172] | 10/10 | 0.0010 | 0.0029 | supported |
| H3 | TLA vs PH + head | 0.585 | 0.584 | +0.001 [-0.028, +0.029] | 5/10 | 0.8457 | 0.8457 | not supported |

H4 (clean clients, non-inferiority margin 0.01): TLA − no adaptation = +0.0000 [+0.0000, +0.0000], p = 0.0010 → non-inferior.

### N1 all systems (descriptive)

| system | mean | min seed | max seed | worst displaced client (mean) | uplink kB |
|---|---|---|---|---|---|
| No adaptation | 0.398 | 0.315 | 0.520 | 0.051 | 0 |
| PH + FedProx | 0.448 | 0.350 | 0.558 | 0.114 | 4583 |
| PH + align | 0.571 | 0.456 | 0.648 | 0.316 | 0 |
| PH + head | 0.584 | 0.511 | 0.660 | 0.331 | 0 |
| TLA | 0.585 | 0.526 | 0.659 | 0.364 | 0 |

### Injected drift S1-S3 (descriptive)

| system | S1 v-gain | S1 v-offset | S1 v-rotation | S1 real | S2 v-rotation | S2 real | S3 v-rotation | S3 real | mean |
|---|---|---|---|---|---|---|---|---|---|
| No adaptation | 0.610 | 0.697 | 0.805 | 0.807 | 0.818 | 0.816 | 0.885 | 0.886 | 0.791 |
| PH + FedProx | 0.752 | 0.816 | 0.840 | 0.800 | 0.839 | 0.811 | 0.883 | 0.866 | 0.826 |
| PH + align | 0.895 | 0.895 | 0.873 | 0.686 | 0.875 | 0.718 | 0.887 | 0.809 | 0.830 |
| PH + head | 0.776 | 0.827 | 0.851 | 0.895 | 0.860 | 0.884 | 0.889 | 0.881 | 0.858 |
| TLA | 0.880 | 0.876 | 0.867 | 0.736 | 0.874 | 0.742 | 0.884 | 0.840 | 0.837 |
| TLA, true type | 0.880 | 0.880 | 0.867 | 0.889 | 0.874 | 0.879 | 0.884 | 0.881 | 0.879 |

Typer A on injected drift: virtual recall 0.97 (184 calls), real recall 0.11 (158 calls). On N1 it chose 'virtual' (input alignment) in 98% of 56 calls.

## B — additional, descriptive (type classifier refitted on REALDISP tuning episodes)

Same evaluation seeds and streams; only the type classifier differs. No p-values (not part of the registered tests).

| setting | TLA-A | TLA-B | B − A [95% CI] | PH + head | B − head [95% CI] |
|---|---|---|---|---|---|
| N1 natural_self | 0.585 | 0.578 | -0.006 [-0.029, +0.013] | 0.584 | -0.006 [-0.030, +0.017] |
| S1 virtual_gain_partial | 0.880 | 0.852 | -0.028 [-0.048, -0.010] | 0.776 | +0.076 [+0.061, +0.090] |
| S1 virtual_offset_partial | 0.876 | 0.861 | -0.016 [-0.027, -0.007] | 0.827 | +0.034 [+0.020, +0.048] |
| S1 virtual_rotation_partial | 0.867 | 0.863 | -0.005 [-0.008, -0.002] | 0.851 | +0.012 [+0.001, +0.024] |
| S1 real_partial | 0.736 | 0.794 | +0.058 [+0.032, +0.080] | 0.895 | -0.102 [-0.129, -0.072] |
| S2 virtual_rotation_partial | 0.874 | 0.870 | -0.004 [-0.007, -0.001] | 0.860 | +0.010 [+0.002, +0.019] |
| S2 real_partial | 0.742 | 0.825 | +0.083 [+0.053, +0.112] | 0.884 | -0.059 [-0.079, -0.039] |
| S3 virtual_rotation_partial | 0.884 | 0.886 | +0.002 [+0.001, +0.004] | 0.889 | -0.003 [-0.007, +0.001] |
| S3 real_partial | 0.840 | 0.868 | +0.028 [+0.011, +0.047] | 0.881 | -0.013 [-0.024, -0.004] |
| injected mean | 0.837 | 0.852 | +0.015 [+0.006, +0.023] | 0.858 | -0.006 [-0.011, +0.000] |

Typer B on injected drift: virtual recall 0.72 (185 calls), real recall 0.55 (144 calls). On N1 it chose 'virtual' in 77% of 56 calls.
