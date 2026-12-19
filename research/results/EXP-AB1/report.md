# EXP-AB1: decoding ablation, IAM Aachen validation (976 lines)

| Model | Decoding | CER % | WER % | Line acc % |
|---|---|---|---|---|
| B1 | single greedy (mean ± SD, 3 seeds) | 3.75 ± 0.03 | 15.62 ± 0.12 | 34.02 ± 0.27 |
| B1 | single beam lm (mean ± SD, 3 seeds) | 3.55 ± 0.03 | 14.50 ± 0.05 | 36.95 ± 0.51 |
| B1 | ensemble greedy | 3.19 | 13.62 | 38.73 |
| B1 | ensemble beam no lm | 3.53 | 13.53 | 34.63 |
| B1 | ensemble beam lm | 2.90 | 11.93 | 43.75 |
| B3 | single greedy (mean ± SD, 3 seeds) | 3.56 ± 0.07 | 15.17 ± 0.40 | 35.79 ± 2.11 |
| B3 | single beam lm (mean ± SD, 3 seeds) | 3.03 ± 0.05 | 12.42 ± 0.35 | 43.34 ± 1.65 |
| B3 | ensemble greedy | 3.52 | 15.15 | 34.73 |
| B3 | ensemble beam no lm | 3.36 | 14.34 | 37.19 |
| B3 | ensemble beam lm | 2.86 | 11.87 | 44.06 |

LM weights: B1 alpha 0.1, beta 0.5; B3 alpha 0.3, beta 2.0

Reproduction checks: B1 ensemble greedy 3.19: ok, B1 ensemble+LM 2.90: ok, B3 ensemble greedy 3.52: ok, B3 ensemble+LM 2.86: ok
