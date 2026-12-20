# confidence_dbdtest: confidence for the adopted prescription decoder

780 images; case-folded accuracy 65.51%, wrong real drug 23.46%.

| Score | AURC % |
|---|---|
| S1_candidate_posterior | 44.60 |
| S2_seed_agreement | 31.38 |
| S3_mean_loglik_per_char | 22.45 |
| S4_margin | 44.76 |
| oracle | 6.80 |

Score used: S3_mean_loglik_per_char, Platt-calibrated (fitted on val-A). ECE 14.64%.

| Coverage % | Risk % | Wrong real drug among accepted % |
|---|---|---|
| 100.00 | 34.49 | 23.46 |
| 90.00 | 28.49 | 16.24 |
| 80.00 | 25.48 | 11.70 |
| 70.00 | 24.54 | 8.79 |
| 50.00 | 23.33 | 5.64 |

Label-free threshold, 5.00% target: coverage 0.00%, realised risk 0.00%, wrong real drug among accepted 0.00%.

Label-free threshold, 10.00% target: coverage 0.00%, realised risk 0.00%, wrong real drug among accepted 0.00%.
