# REALDISP R5.1 / R5.4: detector on the 10 evaluation seeds (E3b without adaptation)

Cooldown 30 windows; 2 labelled windows per round; 5 of 14 clients drift; recall within 20 rounds of the first onset. PH 0.05/8 = PAMAP2 setting (transfer, R5.1); PH 0.02/4 = re-tuned on REALDISP tuning seeds (R5.4).

| scenario | variant | PH 0.05/8: FA/1000, recall, ever, delay | PH 0.02/4: FA/1000, recall, ever, delay |
|---|---|---|---|
| N1 | natural_self | 0.00, 0.78, 0.98, 7.5 | 0.37, 0.90, 1.00, 5.1 |
| S1 | virtual_gain_partial | 0.00, 0.84, 0.98, 11.8 | 0.33, 0.94, 1.00, 6.7 |
| S1 | virtual_offset_partial | 0.00, 0.48, 1.00, 13.8 | 0.33, 0.86, 1.00, 8.7 |
| S1 | virtual_rotation_partial | 0.00, 0.22, 0.72, 16.2 | 0.33, 0.56, 0.96, 10.4 |
| S1 | real_partial | 0.00, 0.30, 1.00, 15.8 | 0.33, 0.72, 1.00, 10.5 |
| S2 | virtual_rotation_partial | 0.00, 0.08, 0.70, 16.0 | 0.32, 0.46, 0.94, 13.9 |
| S2 | real_partial | 0.00, 0.06, 1.00, 16.7 | 0.32, 0.60, 1.00, 13.8 |
| S3 | virtual_rotation_partial | 0.00, 0.08, 0.32, 13.5 | 0.33, 0.42, 0.76, 8.3 |
| S3 | real_partial | 0.00, 0.08, 0.60, 11.5 | 0.33, 0.52, 0.96, 8.1 |

Pooled, PH 0.05/8: FA 0.00 per 1,000 clean windows, recall 0.32, ever 0.81, delay 12.0 rounds, objective 17.40

Pooled, PH 0.02/4: FA 0.33 per 1,000 clean windows, recall 0.66, ever 0.96, delay 9.1 rounds, objective 12.74
