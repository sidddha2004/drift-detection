# REALDISP R1: stationary baselines on the ideal recordings

Config `configs/realdisp_r1.yaml`; runs `r1_baselines.json` (E1, E2, E3) and `r1_fedavg_ft.json` (E3, E3b); tuning seeds 1001-1003.
14 clients, 28 classes, 9 accelerometer channels (BACK, RLA, RC), 2.56 s windows; ~190-330 train windows per client.
Test = held-out blocks of the same ideal session (blocked split).

| Method | mean macro-F1 (range over 3 seeds) | worst client |
|---|---|---|
| E1 local only | 0.946 (0.935-0.960) | 0.847 |
| E2 centralised (reference) | 0.991 (0.985-0.994) | 0.959 |
| E3 FedAvg | 0.936 (0.933-0.941) | 0.795 |
| E3b FedAvg + local fine-tuning | 0.968 (0.964-0.972) | 0.906 |

The E3 numbers in both files are identical per seed (deterministic run).
