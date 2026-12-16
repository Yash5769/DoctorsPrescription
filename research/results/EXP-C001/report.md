# EXP-C001: confidence and abstention, final B1, IAM Aachen validation

Runs: EXP-B1-L1-S1, EXP-B1-L1-S2, EXP-B1-L1-S3. Mean ± SD over runs. Lines per run: 976; predicted words per run: about 7466.

Without abstention: line error 65.98 ± 0.27%, CER 3.75 ± 0.03%, word error (predicted words) 14.82 ± 0.16%.

## Word level (primary)

| Score | AURC % | Excess AURC % | Coverage at 1% risk | at 2% | at 5% |
|---|---|---|---|---|---|
| W-charmin | 3.34 ± 0.06 | 2.18 ± 0.06 | 32.22 ± 3.65 | 53.04 ± 0.69 | 78.47 ± 0.18 |
| W-prod | 3.29 ± 0.05 | 2.13 ± 0.05 | 32.09 ± 4.40 | 54.05 ± 1.07 | 79.03 ± 0.12 |

Decision rule: lower mean AURC -> **W-prod** is the default word score for Phase II.

ECE of W-prod as P(word correct): 9.72 ± 0.18%.

### Threshold chosen on one half of the writers, applied to the other

| Score | Target risk | Run | Coverage (choose half) | Coverage (other half) | Realised risk (other half) |
|---|---|---|---|---|---|
| W-charmin | 2.00% | EXP-B1-L1-S1 | 49.54% | 54.64% | 1.87% |
| W-charmin | 2.00% | EXP-B1-L1-S1 | 56.82% | 51.95% | 2.27% |
| W-charmin | 2.00% | EXP-B1-L1-S2 | 45.05% | 50.77% | 1.51% |
| W-charmin | 2.00% | EXP-B1-L1-S2 | 61.16% | 55.94% | 2.76% |
| W-charmin | 2.00% | EXP-B1-L1-S3 | 51.29% | 56.50% | 2.03% |
| W-charmin | 2.00% | EXP-B1-L1-S3 | 57.55% | 52.42% | 2.14% |
| W-charmin | 5.00% | EXP-B1-L1-S1 | 73.57% | 77.03% | 3.75% |
| W-charmin | 5.00% | EXP-B1-L1-S1 | 82.94% | 80.32% | 6.69% |
| W-charmin | 5.00% | EXP-B1-L1-S2 | 74.96% | 79.34% | 4.47% |
| W-charmin | 5.00% | EXP-B1-L1-S2 | 81.92% | 78.75% | 6.41% |
| W-charmin | 5.00% | EXP-B1-L1-S3 | 74.97% | 78.42% | 4.17% |
| W-charmin | 5.00% | EXP-B1-L1-S3 | 82.27% | 79.10% | 6.11% |
| W-prod | 2.00% | EXP-B1-L1-S1 | 49.54% | 54.64% | 1.83% |
| W-prod | 2.00% | EXP-B1-L1-S1 | 58.33% | 53.11% | 2.33% |
| W-prod | 2.00% | EXP-B1-L1-S2 | 46.56% | 52.09% | 1.52% |
| W-prod | 2.00% | EXP-B1-L1-S2 | 63.07% | 57.45% | 2.83% |
| W-prod | 2.00% | EXP-B1-L1-S3 | 52.39% | 57.98% | 2.03% |
| W-prod | 2.00% | EXP-B1-L1-S3 | 57.88% | 52.19% | 1.94% |
| W-prod | 5.00% | EXP-B1-L1-S1 | 73.55% | 77.18% | 3.84% |
| W-prod | 5.00% | EXP-B1-L1-S1 | 82.89% | 80.60% | 6.84% |
| W-prod | 5.00% | EXP-B1-L1-S2 | 75.86% | 79.83% | 4.35% |
| W-prod | 5.00% | EXP-B1-L1-S2 | 82.28% | 79.60% | 6.45% |
| W-prod | 5.00% | EXP-B1-L1-S3 | 75.31% | 78.67% | 4.19% |
| W-prod | 5.00% | EXP-B1-L1-S3 | 82.35% | 79.07% | 6.04% |

## Line level

| Score | AURC (line error) % | Excess AURC % | Sel. CER at 50% / 80% / 90% coverage | Coverage at sel. CER ≤ 1% / 2% |
|---|---|---|---|---|
| L-frame | 55.66 ± 0.96 | 26.32 ± 1.10 | 2.80 / 3.18 / 3.40 | 0.82 / 12.74 |
| L-charmin | 43.26 ± 0.52 | 13.92 ± 0.24 | 1.96 / 2.99 / 3.31 | 27.36 / 50.92 |
| L-ctc | 41.27 ± 0.80 | 11.93 ± 0.72 | 1.71 / 2.69 / 3.09 | 31.01 / 60.01 |

ECE of L-ctc (unnormalised) as P(line exact): 29.43 ± 0.84%.
