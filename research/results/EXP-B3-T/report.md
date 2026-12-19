# EXP-B3-T: B3 (HTR-VT) on IAM Aachen test (2,915 lines, 161 writers)

Decoder fixed on validation (EXP-B3-DEC): alpha 0.3, beta 2.0, beam 16.

| System | CER % | 95% CI (writers) | WER % | Case-folded CER % | Line acc. % | Word acc. % | Median / worst writer CER % |
|---|---|---|---|---|---|---|---|
| EXP-B3-S1 (single, greedy) | 5.35 | 4.45-6.30 | 19.80 | 5.16 | 29.26 | 80.88 | 4.21 / 35.76 |
| EXP-B3-S2 (single, greedy) | 5.28 | 4.44-6.24 | 19.61 | 5.08 | 30.63 | 80.98 | 4.35 / 38.74 |
| EXP-B3-S3 (single, greedy) | 5.40 | 4.53-6.36 | 20.01 | 5.20 | 30.05 | 80.68 | 4.43 / 40.40 |
| B3 ensemble, greedy | 5.15 | 4.33-6.08 | 19.23 | 4.96 | 30.91 | 81.37 | 4.28 / 38.41 |
| B3 ensemble + LM | 4.18 | 3.50-4.92 | 14.58 | 3.99 | 40.31 | 86.32 | 3.37 / 37.42 |

| Paired comparison | CER difference (points) | 95% CI | p | Writers improved |
|---|---|---|---|---|
| B1 single seeds -> B3 single seeds (3 pooled each) | -0.519 | -0.943 to -0.155 | 0.0038 | 92/161 |
| B3 single seeds -> B3 ensemble greedy | -0.191 | -0.243 to -0.143 | 0.0000 | 110/161 |
| B3 ensemble greedy -> B3 ensemble + LM | -0.973 | -1.244 to -0.726 | 0.0000 | 119/161 |
| B1 final system -> B3 ensemble + LM | -0.351 | -0.685 to -0.057 | 0.0166 | 86/161 |
