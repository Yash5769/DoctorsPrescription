# EXP-C002: calibration, final B1, IAM Aachen validation (held-out writer halves)

Each row: mean over 3 seeds x 2 directions (fit on one half of the writers, measured on the other).

## Word level: W-prod as P(word correct)

| Calibrator | ECE % | Brier | Log loss | AURC % | Mean predicted P | Actual accuracy |
|---|---|---|---|---|---|---|
| raw | 9.77 | 0.1024 | 0.4765 | 3.35 | 0.949 | 0.851 |
| temperature | 1.43 | 0.0798 | 0.2648 | 3.28 | 0.848 | 0.851 |
| platt | 1.84 | 0.0822 | 0.2708 | 3.31 | 0.852 | 0.851 |

Fitted values: EXP-B1-L1-S1 half 0: T = 2.10, Platt a = 0.42, b = -0.74; EXP-B1-L1-S1 half 1: T = 2.10, Platt a = 0.44, b = -0.74; EXP-B1-L1-S2 half 0: T = 2.15, Platt a = 0.44, b = -0.86; EXP-B1-L1-S2 half 1: T = 2.10, Platt a = 0.43, b = -0.70; EXP-B1-L1-S3 half 0: T = 2.10, Platt a = 0.43, b = -0.76; EXP-B1-L1-S3 half 1: T = 2.10, Platt a = 0.44, b = -0.71

Decision rule: adopted calibrator = **temperature** (lower mean held-out ECE, must at least halve raw).

## Thresholds on new writers (word level)

| Scores | Target risk | Method | Realised risk: mean (min–max over 6) | Coverage: mean (min–max) | Within 1.5x target in all 6? |
|---|---|---|---|---|---|
| raw | 2.00% | transferred | 2.09% (1.52–2.83) | 54.60% (52.19–57.98) | yes |
| raw | 2.00% | label_free | 10.86% (10.00–11.92) | 93.51% (91.66–94.88) | no |
| raw | 5.00% | transferred | 5.29% (3.84–6.84) | 79.16% (77.18–80.60) | yes |
| raw | 5.00% | label_free | 14.51% (13.36–15.97) | 99.53% (98.74–100.00) | no |
| temperature | 2.00% | transferred | 2.14% (1.56–2.80) | 56.78% (53.85–60.10) | yes |
| temperature | 2.00% | label_free | 2.45% (1.89–2.80) | 61.48% (58.21–65.72) | yes |
| temperature | 5.00% | transferred | 5.06% (4.08–6.59) | 79.63% (78.39–80.66) | yes |
| temperature | 5.00% | label_free | 5.05% (4.46–5.78) | 79.65% (76.87–82.94) | yes |
| platt | 2.00% | transferred | 2.09% (1.52–2.83) | 54.60% (52.19–57.98) | yes |
| platt | 2.00% | label_free | 2.40% (1.91–2.88) | 59.11% (56.53–61.94) | yes |
| platt | 5.00% | transferred | 5.29% (3.84–6.84) | 79.16% (77.18–80.60) | yes |
| platt | 5.00% | label_free | 4.93% (4.31–5.63) | 78.56% (76.20–80.54) | yes |

## Line level: L-ctc as P(line exact)

| Calibrator | ECE % | Brier | Log loss | Mean predicted P | Actual exact |
|---|---|---|---|---|---|
| raw | 29.48 | 0.2506 | 0.8176 | 0.634 | 0.339 |
| temperature | 6.62 | 0.1459 | 0.4469 | 0.337 | 0.339 |
| platt | 7.42 | 0.1547 | 0.4756 | 0.337 | 0.339 |

Line temperatures: 1.89, 1.80, 1.89, 1.80, 1.84, 1.80
