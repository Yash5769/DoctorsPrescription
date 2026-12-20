# EXP-P1 / EXP-P1s: prescription fine-tuning, validation-A

446 validation images; 95 with a label never seen in train-A. Mean over 3 seeds (per-seed in brackets).

| Model | CER % | Word acc. % | Word acc., case-folded % | Unseen-name word acc. % |
|---|---|---|---|---|
| P0 | 51.83 (54.57, 53.30, 47.62) | 2.99 (1.79, 2.47, 4.71) | 4.33 (2.24, 3.59, 7.17) | 2.46 (1.05, 2.11, 4.21) |
| P1 | 12.36 (12.64, 12.38, 12.05) | 57.62 (57.40, 57.62, 57.85) | 68.24 (67.71, 67.94, 69.06) | 16.14 (18.95, 13.68, 15.79) |
| P1s | 14.53 (14.92, 13.81, 14.86) | 55.83 (56.73, 55.61, 55.16) | 65.70 (65.92, 65.47, 65.70) | 9.82 (10.53, 11.58, 7.37) |

| Comparison | CER diff (points) | 95% CI | p | Word acc. diff | 95% CI |
|---|---|---|---|---|---|
| P1 minus P0 | -39.47 | -41.88 to -37.09 | 0.0000 | +54.63 | +50.45 to +58.82 |
| P1 minus P1s | -2.18 | -3.23 to -1.13 | 0.0000 | +1.79 | -0.97 to +4.63 |
