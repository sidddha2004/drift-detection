# REALDISP R5.4: Page-Hinkley re-tuned on REALDISP (tuning seeds 1001-1003, N1 + 8 injected)

Rule (PAMAP2): FA <= 1.0 per 1,000 clean windows, then minimum objective delay (miss = 20 rounds).

| delta | lambda | FA/1000 | recall | ever | delay | objective |
|---|---|---|---|---|---|---|
| 0.02 | 2 | 1.63 | 0.85 | 0.99 | 7.3 | 9.14 |
| 0.02 | 4 | 0.30 | 0.71 | 0.96 | 9.2 | 12.35 |
| 0.02 | 8 | 0.12 | 0.39 | 0.90 | 12.2 | 16.96 |
| 0.02 | 16 | 0.00 | 0.11 | 0.70 | 12.7 | 19.19 |
| 0.05 | 2 | 1.50 | 0.82 | 0.99 | 7.3 | 9.59 |
| 0.05 | 4 | 0.40 | 0.67 | 0.90 | 9.3 | 12.89 |
| 0.05 | 8 | 0.00 | 0.32 | 0.81 | 12.3 | 17.55 |
| 0.05 | 16 | 0.00 | 0.09 | 0.60 | 12.3 | 19.32 |
| 0.1 | 2 | 1.50 | 0.79 | 0.96 | 7.4 | 10.08 |
| 0.1 | 4 | 0.00 | 0.58 | 0.83 | 9.8 | 14.12 |
| 0.1 | 8 | 0.00 | 0.23 | 0.65 | 12.3 | 18.22 |
| 0.1 | 16 | 0.00 | 0.07 | 0.40 | 12.7 | 19.46 |
| 0.2 | 2 | 1.35 | 0.76 | 0.93 | 7.7 | 10.72 |
| 0.2 | 4 | 0.00 | 0.42 | 0.68 | 11.1 | 16.22 |
| 0.2 | 8 | 0.00 | 0.12 | 0.32 | 10.2 | 18.84 |
| 0.2 | 16 | 0.00 | 0.04 | 0.16 | 11.2 | 19.61 |

Selected: delta 0.02, lambda 4 (PAMAP2 setting: 0.05/8).

## Per variant (tuning seeds)

| scenario | variant | PH 0.05/8: FA/1000, recall, ever, delay | PH 0.02/4: FA/1000, recall, ever, delay |
|---|---|---|---|
| N1 | natural_self | 0.00, 0.73, 0.93, 6.3 | 0.54, 0.93, 0.93, 6.0 |
| S1 | virtual_gain_partial | 0.00, 0.53, 1.00, 12.9 | 0.27, 0.87, 1.00, 7.8 |
| S1 | virtual_offset_partial | 0.00, 0.53, 1.00, 15.6 | 0.27, 0.93, 1.00, 9.0 |
| S1 | virtual_rotation_partial | 0.00, 0.13, 0.73, 17.0 | 0.27, 0.53, 1.00, 8.4 |
| S1 | real_partial | 0.00, 0.33, 1.00, 12.8 | 0.27, 0.87, 1.00, 11.1 |
| S2 | virtual_rotation_partial | 0.00, 0.00, 0.73, nan | 0.27, 0.40, 1.00, 14.0 |
| S2 | real_partial | 0.00, 0.47, 1.00, 17.7 | 0.27, 0.73, 1.00, 13.0 |
| S3 | virtual_rotation_partial | 0.00, 0.00, 0.33, nan | 0.27, 0.60, 0.73, 9.1 |
| S3 | real_partial | 0.00, 0.13, 0.60, 5.0 | 0.27, 0.53, 1.00, 6.9 |

Pooled, PH 0.05/8: FA 0.00 per 1,000 clean windows, recall 0.32, ever 0.81, delay 12.3 rounds, objective 17.55

Pooled, PH 0.02/4: FA 0.30 per 1,000 clean windows, recall 0.71, ever 0.96, delay 9.2 rounds, objective 12.35
