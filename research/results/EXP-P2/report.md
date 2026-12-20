# EXP-P2: ensemble and lexicon decoding, RxHandBD

446 images (93 with labels not in train-A). Lexicon: 15101 list names + train-A labels; 84.98% of references are lexicon entries (case-folded).

| Variant | CER % | Word acc. % | Case-folded % | Unseen-name % | Wrong real drug % |
|---|---|---|---|---|---|
| greedy | 13.35 | 53.36 | 61.43 | 15.05 | 10.54 |
| lexicon | 12.63 | 66.14 | 76.01 | 17.20 | 23.99 |
| hybrid delta=0.0 | 12.10 | 59.42 | 69.06 | 16.13 | 11.88 |
| hybrid delta=1.0 | 11.25 | 63.00 | 72.87 | 20.43 | 13.00 |
| hybrid delta=2.0 | 11.06 | 64.13 | 73.99 | 22.58 | 13.45 |
| hybrid delta=4.0 | 11.12 | 64.80 | 74.66 | 21.51 | 16.37 |
| hybrid delta=8.0 (chosen) | 10.86 | 66.82 | 76.91 | 20.43 | 18.83 |
| hybrid delta=16.0 | 11.48 | 66.59 | 76.68 | 19.35 | 21.75 |
| hybrid delta=inf | 12.63 | 66.14 | 76.01 | 17.20 | 23.99 |

Chosen minus ensemble greedy, word accuracy: +13.45 points, 95% CI +10.09 to +17.04, p = 0.0000 (image bootstrap).

## abstention chosen (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 23.09 | 18.83 | 18.83 |
| 90.00 | 19.20 | 13.00 | 14.46 |
| 80.00 | 17.93 | 10.09 | 12.61 |
| 70.00 | 18.27 | 8.52 | 12.18 |

AURC 25.11% (oracle 2.93%).
Label-free threshold, 5.00% target: coverage 71.08%, realised risk 17.98%, wrong real drug among accepted 11.99%.
Label-free threshold, 10.00% target: coverage 82.51%, realised risk 17.93%, wrong real drug among accepted 12.77%.

## abstention greedy (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 38.57 | 10.54 | 10.54 |
| 90.00 | 32.42 | 10.54 | 11.72 |
| 80.00 | 30.25 | 8.97 | 11.20 |
| 70.00 | 28.53 | 7.85 | 11.22 |

AURC 31.93% (oracle 8.68%).
Label-free threshold, 5.00% target: coverage 81.17%, realised risk 29.83%, wrong real drug among accepted 11.05%.
Label-free threshold, 10.00% target: coverage 92.15%, realised risk 33.33%, wrong real drug among accepted 11.44%.

