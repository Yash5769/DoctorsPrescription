# EXP-CVL1: final IAM models on CVL (no CVL training)

CVL test: 8847 lines, 283 writers, 68137 words, 376754 characters (English texts, IAM alphabet; scoring without punctuation other than ' and -, amendment A1).

## Q1 recognition (CVL test)

| System | CER % | 95% writer CI | WER % | Line acc. % |
|---|---|---|---|---|
| EXP-B1-L1-S1 (single, greedy) | 9.55 | 8.85-10.31 | 31.27 | 13.07 |
| EXP-B1-L1-S2 (single, greedy) | 9.52 | 8.83-10.24 | 31.38 | 12.72 |
| EXP-B1-L1-S3 (single, greedy) | 9.59 | 8.91-10.30 | 31.02 | 13.88 |
| B1 ensemble, greedy | 8.40 | 7.79-9.08 | 28.39 | 16.39 |
| B1 ensemble + LM | 7.58 | 7.00-8.21 | 24.32 | 20.49 |
| EXP-B3-S1 (single, greedy) | 9.45 | 8.74-10.17 | 31.25 | 13.91 |
| EXP-B3-S2 (single, greedy) | 9.52 | 8.82-10.26 | 31.42 | 13.32 |
| EXP-B3-S3 (single, greedy) | 9.62 | 8.92-10.34 | 31.67 | 13.26 |
| B3 ensemble, greedy | 9.17 | 8.50-9.89 | 30.67 | 14.15 |
| B3 ensemble + LM | 7.82 | 7.21-8.49 | 23.92 | 21.31 |

HTR-VT system minus CNN system: +0.24 CER points, 95% CI +0.10 to +0.39, p = 0.0012; HTR-VT better for 107/283 writers.

## B1 confidence (mean, min-max over 3 seeds)

Word error (greedy, single seed) 29.73 (29.52-29.87)%; line exact 13.22 (12.72-13.88)%.

| Fit on | Calibrator | Word ECE % | AURC % |
|---|---|---|---|
| Q2_iam_fit | raw | 17.93 (17.77-18.02) | 9.77 (9.47-10.11) |
| Q2_iam_fit | temperature | 1.73 (1.65-1.83) | 9.71 (9.38-10.09) |
| Q2_iam_fit | platt | 4.66 (4.47-4.78) | 9.78 (9.51-10.09) |
| Q3_cvl_fit | raw | 17.93 (17.77-18.02) | 9.77 (9.47-10.11) |
| Q3_cvl_fit | temperature | 1.60 (1.13-2.08) | 9.73 (9.39-10.11) |
| Q3_cvl_fit | platt | 3.39 (3.17-3.63) | 9.78 (9.51-10.09) |

| Fit on | Calibrator | Target | Label-free risk % | Coverage % | Transferred from calib: risk % |
|---|---|---|---|---|---|
| Q2_iam_fit | temperature | 2.00 | 4.58 (4.30-4.79) | 40.89 (40.75-40.99) |  |
| Q2_iam_fit | temperature | 5.00 | 7.20 (6.98-7.39) | 57.72 (57.47-57.94) |  |
| Q2_iam_fit | platt | 2.00 | 4.42 (4.17-4.57) | 38.45 (37.61-38.97) |  |
| Q2_iam_fit | platt | 5.00 | 7.09 (6.89-7.28) | 56.92 (56.63-57.38) |  |
| Q3_cvl_fit | temperature | 2.00 | 4.33 (4.08-4.60) | 36.82 (34.91-37.88) | 3.71 (2.01-5.38) |
| Q3_cvl_fit | temperature | 5.00 | 6.50 (6.20-6.91) | 54.61 (52.78-55.63) | 3.97 (3.01-5.14) |
| Q3_cvl_fit | platt | 2.00 | 3.97 (3.67-4.35) | 27.55 (25.72-28.67) | 0.00 (0.00-0.00) |
| Q3_cvl_fit | platt | 5.00 | 5.45 (5.28-5.79) | 48.56 (47.29-49.29) | 4.07 (3.76-4.47) |

| Score | AURC % (CVL test) |
|---|---|
| L-frame | 78.94 (77.58-80.42) |
| L-charmin | 69.88 (68.39-70.87) |
| L-ctc | 69.66 (68.00-70.80) |
| W-charmin | 9.82 (9.54-10.15) |
| W-prod | 9.77 (9.47-10.11) |
| line_oracle | 60.05 (58.71-61.06) |
| word_oracle | 4.94 (4.86-4.99) |

Q3 (calibrator temperature, refit on CVL calibration, label-free risk <= 1.5x target, every seed): **does not hold**

## B3 confidence (mean, min-max over 3 seeds)

Word error (greedy, single seed) 29.95 (29.78-30.22)%; line exact 13.50 (13.26-13.91)%.

| Fit on | Calibrator | Word ECE % | AURC % |
|---|---|---|---|
| Q2_iam_fit | raw | 11.98 (11.78-12.22) | 13.55 (13.48-13.64) |
| Q2_iam_fit | temperature | 8.51 (7.89-8.91) | 13.64 (13.53-13.72) |
| Q2_iam_fit | platt | 4.77 (4.64-4.88) | 13.55 (13.48-13.64) |
| Q3_cvl_fit | raw | 11.98 (11.78-12.22) | 13.55 (13.48-13.64) |
| Q3_cvl_fit | temperature | 7.54 (7.50-7.56) | 13.80 (13.69-13.91) |
| Q3_cvl_fit | platt | 4.31 (4.06-4.54) | 13.55 (13.48-13.64) |

| Fit on | Calibrator | Target | Label-free risk % | Coverage % | Transferred from calib: risk % |
|---|---|---|---|---|---|
| Q2_iam_fit | temperature | 2.00 | 28.22 (23.70-33.66) | 4.62 (3.61-5.58) |  |
| Q2_iam_fit | temperature | 5.00 | 6.19 (5.98-6.43) | 41.33 (33.34-45.71) |  |
| Q2_iam_fit | platt | 2.00 | 8.97 (8.44-9.53) | 16.94 (15.55-18.34) |  |
| Q2_iam_fit | platt | 5.00 | 7.54 (7.41-7.70) | 55.10 (54.44-55.82) |  |
| Q3_cvl_fit | temperature | 2.00 | 0.00 (0.00-0.00) | 0.02 (0.00-0.05) | 1.43 (0.00-4.29) |
| Q3_cvl_fit | temperature | 5.00 | 19.66 (18.61-21.61) | 7.02 (6.37-7.37) | 3.27 (0.00-9.80) |
| Q3_cvl_fit | platt | 2.00 | 43.59 (34.29-55.03) | 0.51 (0.20-0.78) | 3.12 (0.00-9.38) |
| Q3_cvl_fit | platt | 5.00 | 9.60 (9.05-10.01) | 15.30 (14.29-16.54) | 4.17 (0.00-12.50) |

| Score | AURC % (CVL test) |
|---|---|
| L-frame | 69.05 (68.23-69.78) |
| L-charmin | 69.30 (68.56-69.70) |
| L-ctc | 71.37 (70.84-71.73) |
| W-charmin | 11.90 (11.65-12.08) |
| W-prod | 13.55 (13.48-13.64) |
| line_oracle | 59.48 (58.65-59.96) |
| word_oracle | 5.02 (4.95-5.11) |

Q3 (calibrator platt, refit on CVL calibration, label-free risk <= 1.5x target, every seed): **does not hold**

## Q4 model-specific behaviour

(a) L-ctc better than L-charmin for every CNN seed and worse for every HTR-VT seed: **yes**
(b) word ECE after CVL fit, seed mean: CNN temperature 1.60 vs Platt 3.39; HTR-VT temperature 7.54 vs Platt 4.31: **as on IAM**

Q4 replicates on CVL: **yes**

