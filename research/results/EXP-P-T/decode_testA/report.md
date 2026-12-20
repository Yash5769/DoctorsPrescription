# decode_testA: ensemble and lexicon decoding, RxHandBD

1115 images (584 with labels not in train-A). Lexicon: 15101 list names + train-A labels; 75.96% of references are lexicon entries (case-folded).

| Variant | CER % | Word acc. % | Case-folded % | Unseen-name % | Wrong real drug % |
|---|---|---|---|---|---|
| greedy | 27.24 | 35.43 | 53.63 | 23.63 | 16.77 |
| lexicon | 27.82 | 36.41 | 56.41 | 18.15 | 43.59 |
| hybrid delta=0.0 | 27.18 | 35.61 | 53.99 | 23.97 | 16.86 |
| hybrid delta=1.0 | 26.95 | 36.23 | 55.70 | 23.46 | 18.48 |
| hybrid delta=2.0 | 26.73 | 37.04 | 57.31 | 23.63 | 19.73 |
| hybrid delta=4.0 | 26.24 | 38.65 | 59.64 | 24.32 | 23.68 |
| hybrid delta=8.0 (chosen) | 26.25 | 39.55 | 60.45 | 24.32 | 29.78 |
| hybrid delta=16.0 | 27.63 | 36.41 | 56.59 | 18.15 | 39.91 |
| hybrid delta=inf | 27.82 | 36.41 | 56.41 | 18.15 | 43.59 |

Chosen minus ensemble greedy, word accuracy: +4.13 points, 95% CI +2.51 to +5.74, p = 0.0000 (image bootstrap).

## abstention chosen (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 39.55 | 29.78 | 29.78 |
| 90.00 | 36.06 | 22.69 | 25.20 |
| 80.00 | 33.97 | 17.40 | 21.75 |
| 70.00 | 33.85 | 13.90 | 19.87 |

AURC 43.47% (oracle 9.14%).
Label-free threshold, 5.00% target: coverage 74.71%, realised risk 33.61%, wrong real drug among accepted 20.53%.
Label-free threshold, 10.00% target: coverage 82.24%, realised risk 34.35%, wrong real drug among accepted 22.46%.

## abstention greedy (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 46.37 | 16.77 | 16.77 |
| 90.00 | 44.92 | 14.62 | 16.24 |
| 80.00 | 45.18 | 12.74 | 15.92 |
| 70.00 | 44.10 | 11.21 | 16.03 |

AURC 48.80% (oracle 12.97%).
Label-free threshold, 5.00% target: coverage 92.74%, realised risk 45.45%, wrong real drug among accepted 16.44%.
Label-free threshold, 10.00% target: coverage 100.00%, realised risk 46.37%, wrong real drug among accepted 16.77%.

