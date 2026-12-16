# EXP-DEC1-T: final B1 system on IAM Aachen test (2,915 lines, 161 writers)

Decoder fixed on validation (EXP-DEC1-FINAL): alpha 0.1, beta 0.5, beam 16.

| System | CER % | 95% CI (writers) | WER % | Case-folded CER % | Line acc. % | Word acc. % | Median / worst writer CER % |
|---|---|---|---|---|---|---|---|
| EXP-B1-L1-S1 (single, greedy) | 5.87 | 4.99-6.86 | 21.10 | 5.63 | 28.06 | 79.44 | 4.49 / 40.07 |
| EXP-B1-L1-S2 (single, greedy) | 5.88 | 5.03-6.80 | 21.06 | 5.65 | 27.86 | 79.53 | 4.79 / 35.43 |
| EXP-B1-L1-S3 (single, greedy) | 5.83 | 4.93-6.79 | 21.28 | 5.61 | 27.79 | 79.21 | 4.47 / 36.75 |
| ensemble, greedy | 5.09 | 4.30-5.97 | 18.81 | 4.88 | 32.35 | 81.61 | 3.89 / 37.42 |
| ensemble + LM (final system) | 4.53 | 3.79-5.33 | 15.97 | 4.31 | 38.04 | 84.64 | 3.54 / 32.12 |

| Paired comparison | CER difference (points) | 95% CI | p | Writers improved |
|---|---|---|---|---|
| single seeds (3 pooled) -> ensemble greedy | -0.772 | -0.871 to -0.675 | 0.0000 | 152/161 |
| ensemble greedy -> ensemble + LM | -0.560 | -0.686 to -0.442 | 0.0000 | 113/161 |
| single seeds (3 pooled) -> final system | -1.333 | -1.533 to -1.138 | 0.0000 | 157/161 |
