# confidence_testA: confidence for the adopted prescription decoder

1115 images; case-folded accuracy 60.45%, wrong real drug 29.78%.

| Score | AURC % |
|---|---|
| S1_candidate_posterior | 43.47 |
| S2_seed_agreement | 28.81 |
| S3_mean_loglik_per_char | 32.01 |
| S4_margin | 43.53 |
| oracle | 9.14 |

Score used: S3_mean_loglik_per_char, Platt-calibrated (fitted on val-A). ECE 13.64%.

| Coverage % | Risk % | Wrong real drug among accepted % |
|---|---|---|
| 100.00 | 39.55 | 29.78 |
| 90.00 | 35.76 | 26.10 |
| 80.00 | 32.96 | 24.22 |
| 70.00 | 29.36 | 22.56 |
| 50.00 | 29.03 | 23.84 |

Label-free threshold, 5.00% target: coverage 0.00%, realised risk 0.00%, wrong real drug among accepted 0.00%.

Label-free threshold, 10.00% target: coverage 1.52%, realised risk 52.94%, wrong real drug among accepted 35.29%.
