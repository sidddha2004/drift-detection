# REALDISP R3a: PAMAP2-tuned Page-Hinkley on REALDISP streams (tuning seeds 1001-1003)

PH delta 0.05, lambda 8.0, cooldown 30 windows; 2 labelled windows per round; 5 of 14 clients drift; recall within 20 rounds. Bound used on PAMAP2: <= 1 false alarm per 1,000 clean windows.

| scenario | variant | FA / 1000 clean windows | recall (20 rounds) | alarmed ever | mean delay (rounds) |
|---|---|---|---|---|---|
| N1 | natural_self | 0.00 | 0.73 | 0.93 | 6.3 |
| S1 | real_partial | 0.00 | 0.33 | 1.00 | 11.5 |
| S1 | virtual_gain_partial | 0.00 | 0.53 | 1.00 | 13.9 |
| S1 | virtual_offset_partial | 0.00 | 0.53 | 1.00 | 15.6 |
| S1 | virtual_rotation_partial | 0.00 | 0.13 | 0.73 | 17.0 |
| S2 | real_partial | 0.00 | 0.47 | 1.00 | 17.6 |
| S2 | virtual_rotation_partial | 0.00 | 0.00 | 0.73 | nan |
| S3 | real_partial | 0.00 | 0.13 | 0.60 | 5.0 |
| S3 | virtual_rotation_partial | 0.00 | 0.00 | 0.33 | nan |

Pooled false alarms: 0.00 per 1,000 clean windows.
