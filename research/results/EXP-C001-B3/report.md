# EXP-C001: confidence and abstention, B3 (HTR-VT, seeds 1-3), IAM Aachen validation

Runs: EXP-B3-S1, EXP-B3-S2, EXP-B3-S3. Mean ± SD over runs. Lines per run: 976; predicted words per run: about 7477.

Without abstention: line error 64.21 ± 2.11%, CER 3.56 ± 0.07%, word error (predicted words) 14.42 ± 0.41%.

## Word level (primary)

| Score | AURC % | Excess AURC % | Coverage at 1% risk | at 2% | at 5% |
|---|---|---|---|---|---|
| W-charmin | 3.66 ± 0.41 | 2.56 ± 0.35 | 9.33 ± 16.07 | 59.01 ± 1.01 | 79.70 ± 0.88 |
| W-prod | 4.11 ± 0.30 | 3.01 ± 0.24 | 0.05 ± 0.01 | 46.53 ± 2.65 | 79.05 ± 0.79 |

Decision rule: lower mean AURC -> **W-charmin** is the default word score for Phase II.

ECE of W-prod as P(word correct): 4.98 ± 0.29%.

### Threshold chosen on one half of the writers, applied to the other

| Score | Target risk | Run | Coverage (choose half) | Coverage (other half) | Realised risk (other half) |
|---|---|---|---|---|---|
| W-charmin | 2.00% | EXP-B3-S1 | 52.98% | 58.00% | 1.67% |
| W-charmin | 2.00% | EXP-B3-S1 | 64.51% | 57.92% | 2.42% |
| W-charmin | 2.00% | EXP-B3-S2 | 56.31% | 62.37% | 1.89% |
| W-charmin | 2.00% | EXP-B3-S2 | 65.31% | 59.26% | 2.42% |
| W-charmin | 2.00% | EXP-B3-S3 | 44.99% | 50.31% | 1.52% |
| W-charmin | 2.00% | EXP-B3-S3 | 65.31% | 59.56% | 2.73% |
| W-charmin | 5.00% | EXP-B3-S1 | 75.45% | 79.81% | 3.81% |
| W-charmin | 5.00% | EXP-B3-S1 | 84.12% | 80.14% | 6.27% |
| W-charmin | 5.00% | EXP-B3-S2 | 75.16% | 80.16% | 3.76% |
| W-charmin | 5.00% | EXP-B3-S2 | 83.97% | 79.57% | 6.43% |
| W-charmin | 5.00% | EXP-B3-S3 | 74.16% | 78.78% | 3.96% |
| W-charmin | 5.00% | EXP-B3-S3 | 82.72% | 78.32% | 5.95% |
| W-prod | 2.00% | EXP-B3-S1 | 35.39% | 38.40% | 1.33% |
| W-prod | 2.00% | EXP-B3-S1 | 57.14% | 52.70% | 2.56% |
| W-prod | 2.00% | EXP-B3-S2 | 42.76% | 47.29% | 1.68% |
| W-prod | 2.00% | EXP-B3-S2 | 56.70% | 51.73% | 2.82% |
| W-prod | 2.00% | EXP-B3-S3 | 0.03% | 0.03% | 0.00% |
| W-prod | 2.00% | EXP-B3-S3 | 51.18% | 46.78% | 2.58% |
| W-prod | 5.00% | EXP-B3-S1 | 74.16% | 78.63% | 3.99% |
| W-prod | 5.00% | EXP-B3-S1 | 84.63% | 80.98% | 6.45% |
| W-prod | 5.00% | EXP-B3-S2 | 75.41% | 80.27% | 4.43% |
| W-prod | 5.00% | EXP-B3-S2 | 83.13% | 78.76% | 5.82% |
| W-prod | 5.00% | EXP-B3-S3 | 72.93% | 77.79% | 4.17% |
| W-prod | 5.00% | EXP-B3-S3 | 82.39% | 78.97% | 6.12% |

## Line level

| Score | AURC (line error) % | Excess AURC % | Sel. CER at 50% / 80% / 90% coverage | Coverage at sel. CER ≤ 1% / 2% |
|---|---|---|---|---|
| L-frame | 42.64 ± 1.32 | 15.13 ± 0.96 | 1.78 / 2.62 / 3.00 | 19.36 / 59.43 |
| L-charmin | 40.30 ± 2.10 | 12.80 ± 0.12 | 1.71 / 2.83 / 3.16 | 30.67 / 56.22 |
| L-ctc | 45.56 ± 2.30 | 18.05 ± 0.42 | 1.63 / 2.58 / 2.99 | 19.71 / 62.23 |

ECE of L-ctc (unnormalised) as P(line exact): 21.76 ± 1.60%.
