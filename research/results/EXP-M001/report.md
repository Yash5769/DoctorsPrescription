# EXP-M001: full validation metrics (IAM Aachen validation, 976 lines, 56 writers)

## Per configuration (mean ± SD over seeds; %)

| Configuration | Seeds | CER | WER | CER case-folded | CER no punct. | Line acc. | Word acc. |
|---|---|---|---|---|---|---|---|
| B1 control (100 ep) | 3 | 4.13 ± 0.10 | 17.25 ± 0.32 | 4.00 ± 0.10 | 3.83 ± 0.09 | 32.00 ± 1.03 | 83.46 ± 0.32 |
| B1 + strong aug (100 ep) | 3 | 3.93 ± 0.01 | 16.48 ± 0.13 | 3.78 ± 0.01 | 3.61 ± 0.01 | 32.55 ± 0.88 | 84.18 ± 0.06 |
| B1 + strong aug, 240 ep | 3 | 3.75 ± 0.03 | 15.62 ± 0.12 | 3.58 ± 0.03 | 3.38 ± 0.04 | 34.02 ± 0.27 | 85.03 ± 0.08 |
| aug + stretch (seed 1) | 1 | 3.90 | 16.67 | 3.76 | 3.59 | 32.89 | 84.04 |
| aug + median (seed 1) | 1 | 3.91 | 16.58 | 3.77 | 3.60 | 33.20 | 84.07 |
| aug + binarize (seed 1) | 1 | 3.99 | 17.04 | 3.85 | 3.68 | 31.76 | 83.68 |
| aug + deskew (seed 1) | 1 | 3.93 | 16.40 | 3.79 | 3.61 | 34.22 | 84.36 |
| aug seed 1 (pre-screen control) | 1 | 3.94 | 16.50 | 3.78 | 3.62 | 31.76 | 84.16 |

## Per run (%)

| Run | CER | 95% CI (writers) | WER | Line acc. | Matches logged CER |
|---|---|---|---|---|---|
| EXP-B1-001 | 4.04 | 3.27–5.05 | 17.03 | 31.86 | yes |
| EXP-B1-002 | 4.23 | 3.46–5.18 | 17.62 | 31.05 | yes |
| EXP-B1-003 | 4.14 | 3.34–5.11 | 17.11 | 33.09 | yes |
| EXP-B1-A1-S1 | 3.94 | 3.18–4.87 | 16.50 | 31.76 | yes |
| EXP-B1-A1-S2 | 3.94 | 3.19–4.85 | 16.33 | 32.38 | yes |
| EXP-B1-A1-S3 | 3.92 | 3.20–4.83 | 16.60 | 33.50 | yes |
| EXP-B1-L1-S1 | 3.71 | 3.04–4.55 | 15.49 | 33.81 | yes |
| EXP-B1-L1-S2 | 3.78 | 3.09–4.66 | 15.72 | 33.91 | yes |
| EXP-B1-L1-S3 | 3.75 | 3.10–4.55 | 15.64 | 34.32 | yes |
| EXP-B1-P1-BINARIZE-S1 | 3.99 | 3.24–4.87 | 17.04 | 31.76 | yes |
| EXP-B1-P1-DESKEW-S1 | 3.93 | 3.19–4.83 | 16.40 | 34.22 | yes |
| EXP-B1-P1-MEDIAN-S1 | 3.91 | 3.18–4.80 | 16.58 | 33.20 | yes |
| EXP-B1-P1-STRETCH-S1 | 3.90 | 3.15–4.86 | 16.67 | 32.89 | yes |

## Paired comparisons (CER points, B minus A; negative = B better)

| A | B | Difference | 95% CI | p | Writers where B better |
|---|---|---|---|---|---|
| B1 control (100 ep) | B1 + strong aug (100 ep) | -0.202 | -0.333 to -0.084 | 0.0006 | 38/56 |
| B1 + strong aug (100 ep) | B1 + strong aug, 240 ep | -0.186 | -0.312 to -0.077 | 0.0004 | 35/56 |
| B1 control (100 ep) | B1 + strong aug, 240 ep | -0.388 | -0.575 to -0.224 | 0.0000 | 42/56 |
| aug seed 1 (pre-screen control) | aug + stretch (seed 1) | -0.034 | -0.199 to +0.142 | 0.7152 | 29/56 |
| aug seed 1 (pre-screen control) | aug + median (seed 1) | -0.027 | -0.169 to +0.139 | 0.7692 | 23/56 |
| aug seed 1 (pre-screen control) | aug + binarize (seed 1) | +0.057 | -0.108 to +0.229 | 0.4966 | 24/56 |
| aug seed 1 (pre-screen control) | aug + deskew (seed 1) | -0.010 | -0.183 to +0.188 | 0.9238 | 24/56 |
