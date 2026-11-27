# REALDISP R2 pre-check: E3b models on the other session

Tuning seeds [1001, 1002, 1003]; macro-F1 of each client's personalised model; mean over seeds. 'moved' = used sensors (BACK, RLA, RC) whose R0 angle exceeds 20 deg.

| client | scenario | ideal test F1 | other-session F1 | drop | windows | moved used sensors | angles BACK/RLA/RC |
|---|---|---|---|---|---|---|---|
| 1 | self | 0.979 | 0.037 | +0.942 | 643 | RC | 3.7/6.3/147.9 |
| 2 | self | 0.961 | 0.156 | +0.805 | 635 | RLA, RC | 3.1/61.2/21.0 |
| 3 | self | 0.916 | 0.170 | +0.746 | 592 | RLA | 7.8/45.7/11.5 |
| 4 | self | 0.982 | 0.122 | +0.860 | 580 | RLA, RC | 4.7/59.8/28.4 |
| 5 | self | 0.961 | 0.657 | +0.303 | 608 | - | 14.3/7.8/3.4 |
| 8 | self | 0.990 | 0.884 | +0.106 | 523 | - | 5.1/9.1/3.8 |
| 9 | self | 0.993 | 0.392 | +0.601 | 598 | RLA | 3.2/47.1/2.5 |
| 10 | self | 0.970 | 0.419 | +0.551 | 592 | RC | 2.8/9.9/31.3 |
| 11 | self | 0.984 | 0.013 | +0.971 | 541 | BACK, RC | 32.1/3.9/154.6 |
| 12 | self | 0.961 | 0.776 | +0.185 | 508 | - | 2.1/13.4/4.7 |
| 14 | self | 0.920 | 0.112 | +0.808 | 548 | RLA | 5.4/144.9/13.8 |
| 15 | self | 1.000 | 0.380 | +0.620 | 554 | BACK | 20.1/3.8/2.4 |
| 16 | self | 0.959 | 0.041 | +0.918 | 671 | BACK | 164.3/17.5/3.6 |
| 17 | self | 0.974 | 0.755 | +0.219 | 303 | - | 11.9/5.2/2.9 |
| 2 | mutual4 | 0.961 | 0.172 | +0.789 | 755 | RC | 14.0/16.4/24.1 |
| 5 | mutual4 | 0.961 | 0.074 | +0.886 | 667 | BACK, RLA | 24.1/127.8/7.3 |
| 2 | mutual5 | 0.961 | 0.083 | +0.878 | 741 | RLA, RC | 4.6/73.2/23.8 |
| 5 | mutual5 | 0.961 | 0.029 | +0.932 | 385 | BACK, RLA | 158.3/128.0/9.2 |
| 15 | mutual5 | 1.000 | 0.014 | +0.986 | 683 | BACK, RLA | 158.3/58.2/5.4 |
| 2 | mutual6 | 0.961 | 0.017 | +0.944 | 713 | RC | 19.2/15.4/153.4 |
| 5 | mutual6 | 0.961 | 0.015 | +0.946 | 707 | BACK, RLA, RC | 23.6/50.7/167.3 |
| 15 | mutual6 | 1.000 | 0.004 | +0.996 | 590 | BACK, RLA | 161.1/58.0/2.7 |
| 2 | mutual7 | 0.961 | 0.011 | +0.950 | 599 | BACK, RC | 20.1/19.3/154.3 |
| 5 | mutual7 | 0.961 | 0.027 | +0.934 | 607 | RC | 14.4/13.0/166.9 |
| 15 | mutual7 | 1.000 | 0.030 | +0.970 | 522 | BACK, RLA | 44.1/44.7/17.7 |

**self, at least one used sensor moved:** 10 clients, mean drop +0.782 (min +0.551, max +0.971)

**self, no used sensor moved (session-change control):** 4 clients, mean drop +0.203 (min +0.106, max +0.303)
