# EXP-C003-T: confidence and calibration on IAM Aachen test (161 writers)

Fitted on all validation writers per seed, applied unchanged to test. Mean (min-max) over 3 seeds.

## B1

Test word error 19.99 (19.91-20.10)%, line exact 27.90 (27.79-28.06)%.
Fitted word T: 2.10, 2.10, 2.10; line T: 1.84, 1.84, 1.80

| Word calibrator | ECE % | Brier | AURC % |
|---|---|---|---|
| raw | 12.43 (12.37-12.49) | 0.1244 | 4.50 (4.49-4.53) |
| temperature | 0.88 (0.83-0.95) | 0.0913 | 4.45 (4.44-4.46) |
| platt | 1.59 (1.49-1.68) | 0.0939 | 4.51 (4.48-4.55) |

| Scores | Target | Method | Realised risk % | Coverage % | Risk 95% writer CI (per seed) |
|---|---|---|---|---|---|
| raw | 2.00 | transferred | 1.82 (1.79-1.86) | 47.15 (46.51-48.19) |  |
| raw | 2.00 | label_free | 12.67 (12.58-12.77) | 88.64 (88.60-88.69) |  |
| raw | 5.00 | transferred | 5.87 (5.66-6.09) | 72.72 (72.56-72.80) |  |
| raw | 5.00 | label_free | 17.13 (17.05-17.19) | 96.07 (95.98-96.11) |  |
| temperature | 2.00 | transferred | 1.98 (1.92-2.07) | 50.14 (49.78-50.85) |  |
| temperature | 2.00 | label_free | 2.32 (2.25-2.38) | 53.93 (53.90-53.96) | 1.97-2.80; 1.90-2.74; 1.83-2.70 |
| temperature | 5.00 | transferred | 5.92 (5.46-6.33) | 73.18 (72.01-74.02) |  |
| temperature | 5.00 | label_free | 5.45 (5.36-5.52) | 71.67 (71.62-71.75) | 4.70-6.04; 4.79-6.22; 4.76-6.33 |
| platt | 2.00 | transferred | 1.82 (1.79-1.86) | 47.15 (46.51-48.19) |  |
| platt | 2.00 | label_free | 2.17 (2.17-2.18) | 51.30 (50.64-51.75) | 1.79-2.56; 1.78-2.60; 1.76-2.62 |
| platt | 5.00 | transferred | 5.87 (5.66-6.09) | 72.72 (72.56-72.80) |  |
| platt | 5.00 | label_free | 5.24 (5.09-5.42) | 70.68 (70.52-70.90) | 4.43-5.76; 4.53-5.95; 4.70-6.17 |

| Score | AURC % (test) |
|---|---|
| L-frame | 61.66 (61.24-62.08) |
| L-charmin | 47.85 (47.59-48.07) |
| L-ctc | 45.83 (45.79-45.89) |
| W-charmin | 4.57 (4.56-4.59) |
| W-prod | 4.50 (4.49-4.53) |
| line_oracle | 36.49 (36.29-36.64) |
| word_oracle | 2.15 (2.13-2.17) |

| Line calibrator (L-ctc) | ECE % | Mean P | Exact |
|---|---|---|---|
| raw | 28.22 (28.02-28.47) | 0.561 | 0.279 |
| temperature | 2.33 (1.75-2.84) | 0.283 | 0.279 |
| platt | 4.45 (3.65-5.21) | 0.292 | 0.279 |

EXP-AN2, wrong-word detection at the label-free 5% threshold:

| Calibrator | Precision % | Recall % | F1 % | Words flagged % |
|---|---|---|---|---|
| temperature | 56.75 (56.34-57.02) | 80.44 (80.24-80.74) | 66.55 (66.20-66.84) | 28.33 (28.25-28.38) |
| platt | 55.53 (55.23-55.87) | 81.46 (80.88-82.01) | 66.04 (65.83-66.20) | 29.32 (29.10-29.48) |

Pre-registered check (calibrator temperature, label-free risk <= 1.5x target for every seed): **holds**

## B3

Test word error 18.83 (18.61-19.04)%, line exact 29.98 (29.26-30.63)%.
Fitted word T: 1.05, 1.05, 1.08; line T: 0.90, 0.90, 0.90

| Word calibrator | ECE % | Brier | AURC % |
|---|---|---|---|
| raw | 6.33 (6.28-6.41) | 0.1035 | 4.89 (4.56-5.14) |
| temperature | 5.10 (4.92-5.24) | 0.0982 | 4.96 (4.61-5.20) |
| platt | 2.45 (2.33-2.57) | 0.0929 | 4.89 (4.56-5.14) |

| Scores | Target | Method | Realised risk % | Coverage % | Risk 95% writer CI (per seed) |
|---|---|---|---|---|---|
| raw | 2.00 | transferred | 2.19 (1.94-2.46) | 41.70 (39.67-44.42) |  |
| raw | 2.00 | label_free | 1.89 (1.57-2.17) | 18.55 (18.16-18.90) |  |
| raw | 5.00 | transferred | 5.59 (5.34-5.86) | 73.17 (72.72-73.46) |  |
| raw | 5.00 | label_free | 7.08 (6.86-7.27) | 78.72 (78.57-78.89) |  |
| temperature | 2.00 | transferred | 2.20 (1.98-2.42) | 40.30 (37.35-42.62) |  |
| temperature | 2.00 | label_free | 2.51 (1.79-3.09) | 4.48 (3.41-5.25) | 2.18-4.06; 1.09-2.56; 1.63-3.74 |
| temperature | 5.00 | transferred | 5.58 (5.31-5.85) | 72.40 (71.78-72.74) |  |
| temperature | 5.00 | label_free | 2.82 (2.25-3.35) | 49.40 (38.95-54.68) | 2.82-3.96; 2.44-3.35; 1.81-2.74 |
| platt | 2.00 | transferred | 2.19 (1.94-2.46) | 41.70 (39.67-44.42) |  |
| platt | 2.00 | label_free | 1.93 (1.59-2.22) | 18.66 (17.90-19.70) | 1.74-2.75; 1.22-2.01; 1.50-2.47 |
| platt | 5.00 | transferred | 5.59 (5.34-5.86) | 73.17 (72.72-73.46) |  |
| platt | 5.00 | label_free | 4.63 (4.37-4.90) | 66.95 (66.29-67.49) | 4.23-5.64; 3.81-4.98; 4.03-5.27 |

| Score | AURC % (test) |
|---|---|
| L-frame | 48.41 (47.41-49.27) |
| L-charmin | 45.58 (44.48-46.35) |
| L-ctc | 48.07 (46.97-49.50) |
| W-charmin | 4.56 (4.27-4.79) |
| W-prod | 4.89 (4.56-5.14) |
| line_oracle | 33.92 (33.14-34.79) |
| word_oracle | 1.90 (1.85-1.94) |

| Line calibrator (L-ctc) | ECE % | Mean P | Exact |
|---|---|---|---|
| raw | 17.74 (16.72-18.27) | 0.123 | 0.300 |
| temperature | 10.34 (9.06-11.77) | 0.329 | 0.300 |
| platt | 4.47 (3.74-5.83) | 0.303 | 0.300 |

EXP-AN2, wrong-word detection at the label-free 5% threshold:

| Calibrator | Precision % | Recall % | F1 % | Words flagged % |
|---|---|---|---|---|
| temperature | 34.94 (29.76-37.55) | 92.42 (90.28-95.40) | 50.54 (45.36-53.23) | 50.60 (45.32-61.05) |
| platt | 47.60 (47.39-47.81) | 83.54 (82.46-84.26) | 60.65 (60.52-60.85) | 33.05 (32.51-33.71) |

Pre-registered check (calibrator platt, label-free risk <= 1.5x target for every seed): **holds**

