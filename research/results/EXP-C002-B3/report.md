# EXP-C002: calibration, B3 (HTR-VT, seeds 1-3), IAM Aachen validation (held-out writer halves)

Each row: mean over 3 seeds x 2 directions (fit on one half of the writers, measured on the other).

## Word level: W-prod as P(word correct)

| Calibrator | ECE % | Brier | Log loss | AURC % | Mean predicted P | Actual accuracy |
|---|---|---|---|---|---|---|
| raw | 5.02 | 0.0898 | 0.2977 | 4.20 | 0.900 | 0.855 |
| temperature | 4.54 | 0.0860 | 0.2911 | 4.27 | 0.866 | 0.855 |
| platt | 2.76 | 0.0827 | 0.2804 | 4.20 | 0.855 | 0.855 |

Fitted values: EXP-B3-S1 half 0: T = 1.08, Platt a = 1.25, b = -1.12; EXP-B3-S1 half 1: T = 1.05, Platt a = 1.37, b = -1.20; EXP-B3-S2 half 0: T = 1.08, Platt a = 1.23, b = -1.03; EXP-B3-S2 half 1: T = 1.05, Platt a = 1.33, b = -1.12; EXP-B3-S3 half 0: T = 1.08, Platt a = 1.29, b = -1.26; EXP-B3-S3 half 1: T = 1.05, Platt a = 1.33, b = -1.15

Decision rule: adopted calibrator = **none** (lower mean held-out ECE, must at least halve raw).

## Thresholds on new writers (word level)

| Scores | Target risk | Method | Realised risk: mean (min–max over 6) | Coverage: mean (min–max) | Within 1.5x target in all 6? |
|---|---|---|---|---|---|
| raw | 2.00% | transferred | 1.83% (0.00–2.82) | 39.48% (0.03–52.64) | yes |
| raw | 2.00% | label_free | 2.02% (1.26–3.04) | 22.15% (21.05–22.70) | no |
| raw | 5.00% | transferred | 5.17% (3.99–6.45) | 79.27% (77.97–80.98) | yes |
| raw | 5.00% | label_free | 6.61% (5.81–7.15) | 85.30% (82.53–88.19) | yes |
| temperature | 2.00% | transferred | 1.87% (0.00–2.71) | 37.95% (0.03–52.42) | yes |
| temperature | 2.00% | label_free | 4.22% (1.89–5.74) | 5.46% (4.06–6.85) | no |
| temperature | 5.00% | transferred | 5.16% (4.05–6.55) | 78.32% (75.72–81.10) | yes |
| temperature | 5.00% | label_free | 2.48% (1.48–3.45) | 51.88% (44.93–58.74) | yes |
| platt | 2.00% | transferred | 1.83% (0.00–2.82) | 39.48% (0.03–52.64) | yes |
| platt | 2.00% | label_free | 1.83% (1.15–2.59) | 22.15% (15.29–31.69) | yes |
| platt | 5.00% | transferred | 5.17% (3.99–6.45) | 79.27% (77.97–80.98) | yes |
| platt | 5.00% | label_free | 4.17% (2.88–5.64) | 72.93% (69.26–77.16) | yes |

## Line level: L-ctc as P(line exact)

| Calibrator | ECE % | Brier | Log loss | Mean predicted P | Actual exact |
|---|---|---|---|---|---|
| raw | 21.79 | 0.2385 | 0.6648 | 0.141 | 0.357 |
| temperature | 11.77 | 0.1676 | 0.5060 | 0.363 | 0.357 |
| platt | 6.21 | 0.1508 | 0.4619 | 0.356 | 0.357 |

Line temperatures: 0.90, 0.90, 0.90, 0.90, 0.92, 0.90
