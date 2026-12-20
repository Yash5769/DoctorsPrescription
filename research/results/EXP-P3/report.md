# EXP-P3: confidence for the adopted prescription decoder

446 images; case-folded accuracy 77.58%, wrong real drug 17.26%.

| Score | AURC % |
|---|---|
| S1_candidate_posterior | 24.49 |
| S2_seed_agreement | 15.52 |
| S3_mean_loglik_per_char | 13.27 |
| S4_margin | 24.23 |
| oracle | 2.75 |

Score used: S3_mean_loglik_per_char, Platt-calibrated (fitted on val-A). ECE 3.72%.

| Coverage % | Risk % | Wrong real drug among accepted % |
|---|---|---|
| 100.00 | 22.42 | 17.26 |
| 90.00 | 19.45 | 14.21 |
| 80.00 | 15.97 | 12.32 |
| 70.00 | 13.78 | 11.86 |
| 50.00 | 13.45 | 12.56 |

Label-free threshold, 5.00% target: coverage 0.00%, realised risk 0.00%, wrong real drug among accepted 0.00%.

Label-free threshold, 10.00% target: coverage 6.95%, realised risk 12.90%, wrong real drug among accepted 12.90%.

Two-fold split of val-A (fit on one half, apply to the other):
- fold 0: ECE 5.59%; label-free 5%: coverage 0.00%, risk 0.00%; 10%: coverage 0.00%, risk 0.00%
- fold 1: ECE 7.99%; label-free 5%: coverage 0.00%, risk 0.00%; 10%: coverage 21.52%, risk 10.42%
