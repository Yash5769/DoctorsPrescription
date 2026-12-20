# decode_dbdtest: ensemble and lexicon decoding, RxHandBD

780 images (490 with labels not in train-A). Lexicon: 15101 list names + train-A labels; 100.00% of references are lexicon entries (case-folded).

| Variant | CER % | Word acc. % | Case-folded % | Unseen-name % | Wrong real drug % |
|---|---|---|---|---|---|
| greedy | 29.29 | 17.69 | 26.03 | 15.51 | 2.18 |
| lexicon | 19.27 | 51.67 | 70.38 | 50.61 | 29.62 |
| hybrid delta=0.0 | 28.62 | 19.36 | 29.10 | 17.76 | 2.82 |
| hybrid delta=1.0 | 27.53 | 23.59 | 35.00 | 22.86 | 3.59 |
| hybrid delta=2.0 | 26.32 | 27.95 | 41.03 | 26.53 | 5.13 |
| hybrid delta=4.0 | 23.64 | 37.05 | 52.05 | 35.31 | 10.00 |
| hybrid delta=8.0 (chosen) | 20.73 | 47.82 | 65.51 | 46.94 | 23.46 |
| hybrid delta=16.0 | 19.41 | 51.54 | 70.26 | 50.61 | 29.62 |
| hybrid delta=inf | 19.27 | 51.67 | 70.38 | 50.61 | 29.62 |

Chosen minus ensemble greedy, word accuracy: +30.13 points, 95% CI +26.92 to +33.46, p = 0.0000 (image bootstrap).

## abstention chosen (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 34.49 | 23.46 | 23.46 |
| 90.00 | 31.62 | 17.44 | 19.37 |
| 80.00 | 30.29 | 13.21 | 16.51 |
| 70.00 | 28.94 | 9.23 | 13.19 |

AURC 44.60% (oracle 6.80%).
Label-free threshold, 5.00% target: coverage 34.23%, realised risk 37.83%, wrong real drug among accepted 5.62%.
Label-free threshold, 10.00% target: coverage 40.51%, realised risk 32.91%, wrong real drug among accepted 5.70%.

## abstention greedy (errors case-folded)

| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |
|---|---|---|---|
| 100.00 | 73.97 | 2.18 | 2.18 |
| 90.00 | 73.22 | 2.18 | 2.42 |
| 80.00 | 74.36 | 2.05 | 2.56 |
| 70.00 | 76.92 | 1.41 | 2.01 |

AURC 83.60% (oracle 38.99%).
Label-free threshold, 5.00% target: coverage 81.28%, realised risk 74.45%, wrong real drug among accepted 2.52%.
Label-free threshold, 10.00% target: coverage 95.13%, realised risk 72.91%, wrong real drug among accepted 2.29%.

