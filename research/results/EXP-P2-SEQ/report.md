# EXP-P2-SEQ: ensemble and lexicon decoding, RxHandBD

446 images (93 with labels not in train-A). Lexicon: 15101 list names + train-A labels; 84.98% of references are lexicon entries (case-folded).

| Variant | CER % | Word acc. % | Case-folded % | Unseen-name % | Wrong real drug % |
|---|---|---|---|---|---|
| greedy | 11.78 | 60.31 | 70.18 | 19.35 | 11.43 |
| lexicon | 12.37 | 66.37 | 76.46 | 16.13 | 23.54 |
| hybrid delta=0.0 | 11.68 | 60.76 | 70.63 | 19.35 | 11.88 |
| hybrid delta=1.0 | 11.35 | 62.11 | 72.42 | 22.58 | 12.33 |
| hybrid delta=2.0 | 11.12 | 63.23 | 73.77 | 22.58 | 13.00 |
| hybrid delta=4.0 | 10.86 | 65.02 | 75.34 | 23.66 | 14.80 |
| hybrid delta=8.0 (chosen) | 10.53 | 67.26 | 77.58 | 21.51 | 17.26 |
| hybrid delta=16.0 | 11.25 | 67.04 | 77.35 | 19.35 | 21.08 |
| hybrid delta=inf | 12.37 | 66.37 | 76.46 | 16.13 | 23.54 |

Chosen minus ensemble greedy, word accuracy: +6.95 points, 95% CI +4.48 to +9.64, p = 0.0000 (image bootstrap).

## abstention chosen (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 22.42 | 17.26 | 17.26 |
| 90.00 | 19.45 | 12.33 | 13.72 |
| 80.00 | 19.05 | 10.09 | 12.61 |
| 70.00 | 20.19 | 8.97 | 12.82 |

AURC 24.49% (oracle 2.75%).
Label-free threshold, 5.00% target: coverage 84.30%, realised risk 18.62%, wrong real drug among accepted 12.50%.
Label-free threshold, 10.00% target: coverage 91.03%, realised risk 19.95%, wrong real drug among accepted 14.29%.

## abstention greedy (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 29.82 | 11.43 | 11.43 |
| 90.00 | 28.43 | 10.54 | 11.72 |
| 80.00 | 27.17 | 9.64 | 12.04 |
| 70.00 | 26.60 | 8.07 | 11.54 |

AURC 28.68% (oracle 5.00%).
Label-free threshold, 5.00% target: coverage 96.19%, realised risk 28.44%, wrong real drug among accepted 11.42%.
Label-free threshold, 10.00% target: coverage 100.00%, realised risk 29.82%, wrong real drug among accepted 11.43%.

