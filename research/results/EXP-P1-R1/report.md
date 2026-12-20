# EXP-P1 / EXP-P1s: prescription fine-tuning, validation-A

446 validation images; 93 with a label never seen in train-A. Mean over 3 seeds (per-seed in brackets).

| Model | CER % | Word acc. % | Word acc., case-folded % | Unseen-name word acc. % |
|---|---|---|---|---|
| P0 | 51.78 (54.56, 53.25, 47.53) | 2.99 (1.79, 2.47, 4.71) | 4.33 (2.24, 3.59, 7.17) | 2.51 (1.08, 2.15, 4.30) |
| P1 | 12.21 (12.50, 12.23, 11.91) | 58.00 (57.62, 58.07, 58.30) | 68.61 (67.94, 68.39, 69.51) | 17.20 (19.35, 15.05, 17.20) |
| P1s | 14.39 (14.79, 13.67, 14.72) | 56.13 (57.17, 55.83, 55.38) | 65.99 (66.37, 65.70, 65.92) | 10.04 (10.75, 11.83, 7.53) |

| Comparison | CER diff (points) | 95% CI | p | Word acc. diff | 95% CI |
|---|---|---|---|---|---|
| P1 minus P0 | -39.57 | -41.98 to -37.18 | 0.0000 | +55.01 | +50.90 to +59.19 |
| P1 minus P1s | -2.18 | -3.23 to -1.14 | 0.0000 | +1.87 | -0.97 to +4.71 |
