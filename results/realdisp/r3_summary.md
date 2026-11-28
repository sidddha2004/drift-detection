# REALDISP R3: stream grid on tuning seeds 1001-1003 (descriptive)

Mean post-change F1 of the 5 drifted clients over 3 seeds. 14 clients, 120 rounds, onset 30, 2 labelled windows/round.
frozen_E3_global and adwin_full_fed_E4 come from the corrected rerun (streams_r3fix); reproducibility check on frozen_E3b_personal: 27 streams, max |difference| 0.00e+00.

| system | N1 natural_self | S1 v-gain | S1 v-offset | S1 v-rotation | S1 real | S2 v-rotation | S2 real | S3 v-rotation | S3 real | injected mean | clean F1 | uplink kB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen_E3_global | 0.388 | 0.614 | 0.667 | 0.777 | 0.775 | 0.788 | 0.779 | 0.852 | 0.851 | 0.763 | 0.941 | 0 |
| frozen_E3b_personal | 0.384 | 0.660 | 0.683 | 0.810 | 0.807 | 0.821 | 0.815 | 0.890 | 0.889 | 0.797 | 0.967 | 0 |
| periodic_E3c_full_fed | 0.418 | 0.749 | 0.830 | 0.836 | 0.770 | 0.844 | 0.774 | 0.867 | 0.844 | 0.814 | 0.940 | 33449 |
| adwin_full_fed_E4 | 0.419 | 0.720 | 0.734 | 0.804 | 0.773 | 0.821 | 0.775 | 0.890 | 0.873 | 0.799 | 0.967 | 1641 |
| ph_full_fed_E5 | 0.408 | 0.721 | 0.777 | 0.791 | 0.742 | 0.816 | 0.753 | 0.878 | 0.839 | 0.790 | 0.967 | 3178 |
| ph_fedprox_E7a | 0.447 | 0.772 | 0.829 | 0.845 | 0.805 | 0.840 | 0.813 | 0.887 | 0.867 | 0.832 | 0.967 | 3113 |
| ph_adapter_fed | 0.394 | 0.737 | 0.782 | 0.831 | 0.779 | 0.821 | 0.784 | 0.884 | 0.857 | 0.809 | 0.967 | 181 |
| ph_full_local | 0.408 | 0.696 | 0.760 | 0.791 | 0.746 | 0.826 | 0.762 | 0.873 | 0.839 | 0.787 | 0.967 | 0 |
| ph_align | 0.555 | 0.900 | 0.890 | 0.883 | 0.653 | 0.872 | 0.661 | 0.897 | 0.808 | 0.820 | 0.967 | 0 |
| ph_head_long | 0.569 | 0.813 | 0.823 | 0.865 | 0.907 | 0.868 | 0.905 | 0.895 | 0.884 | 0.870 | 0.967 | 0 |
| typed_learned | 0.546 | 0.882 | 0.873 | 0.877 | 0.667 | 0.868 | 0.712 | 0.894 | 0.825 | 0.825 | 0.967 | 0 |
| ph_mode_oracle | - | 0.884 | 0.879 | 0.877 | 0.905 | 0.868 | 0.900 | 0.894 | 0.883 | 0.886 | 0.967 | 0 |
| oracle_align | 0.524 | 0.878 | 0.903 | 0.900 | 0.735 | 0.865 | 0.755 | 0.892 | 0.807 | 0.842 | 0.967 | 0 |
| oracle_head_long | 0.566 | 0.824 | 0.837 | 0.882 | 0.906 | 0.886 | 0.907 | 0.918 | 0.888 | 0.881 | 0.967 | 0 |

## N1 natural displacement, per seed (post-change F1)

| system | 1001 | 1002 | 1003 | worst client |
|---|---|---|---|---|
| frozen_E3_global | 0.292 | 0.365 | 0.507 | 0.096 |
| frozen_E3b_personal | 0.274 | 0.374 | 0.503 | 0.082 |
| periodic_E3c_full_fed | 0.307 | 0.407 | 0.539 | 0.122 |
| adwin_full_fed_E4 | 0.315 | 0.404 | 0.538 | 0.154 |
| ph_full_fed_E5 | 0.317 | 0.368 | 0.540 | 0.123 |
| ph_fedprox_E7a | 0.325 | 0.438 | 0.579 | 0.195 |
| ph_adapter_fed | 0.303 | 0.385 | 0.492 | 0.109 |
| ph_full_local | 0.311 | 0.368 | 0.546 | 0.129 |
| ph_align | 0.513 | 0.554 | 0.597 | 0.329 |
| ph_head_long | 0.476 | 0.571 | 0.659 | 0.328 |
| typed_learned | 0.471 | 0.539 | 0.627 | 0.326 |
| oracle_align | 0.490 | 0.508 | 0.575 | 0.300 |
| oracle_head_long | 0.482 | 0.556 | 0.660 | 0.306 |

## Type classifier (transferred from PAMAP2)

| scenario | variant | true mode | calls | said virtual | accuracy |
|---|---|---|---|---|---|
| N1 | natural_self | natural | 18 | 18 | n/a |
| S1 | v-gain | virtual | 15 | 13 | 0.87 |
| S1 | v-offset | virtual | 15 | 14 | 0.93 |
| S1 | v-rotation | virtual | 11 | 11 | 1.00 |
| S1 | real | real | 20 | 20 | 0.00 |
| S2 | v-rotation | virtual | 11 | 11 | 1.00 |
| S2 | real | real | 19 | 18 | 0.05 |
| S3 | v-rotation | virtual | 5 | 5 | 1.00 |
| S3 | real | real | 10 | 10 | 0.00 |

Recall on injected virtual: 0.95 (57 calls).

Recall on injected real: 0.02 (49 calls).
