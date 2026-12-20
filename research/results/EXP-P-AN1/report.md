# EXP-P-AN1: name mix and the val-A / test-A gap (post-hoc, descriptive)

val-A: 353 seen / 93 unseen; test-A: 531 seen / 584 unseen (seen share 47.6%).

| Decoder | Metric | val-A | val seen | val unseen | val reweighted [95% CI] | test-A | test seen | test unseen |
|---|---|---|---|---|---|---|---|---|
| free reading | exact | 60.3 | 71.1 | 19.4 | 44.0 [39.4, 49.0] | 35.4 | 48.4 | 23.6 |
| free reading | casefold | 70.2 | 80.7 | 30.1 | 54.2 [49.1, 59.4] | 53.6 | 68.7 | 39.9 |
| free reading | wrong_real_drug | 11.4 | 7.4 | 26.9 | 17.6 [12.8, 22.6] | 16.8 | 8.7 | 24.1 |
| adopted | exact | 67.3 | 79.3 | 21.5 | 49.0 [44.3, 54.0] | 39.6 | 56.3 | 24.3 |
| adopted | casefold | 77.6 | 89.8 | 31.2 | 59.1 [54.2, 64.7] | 60.4 | 78.0 | 44.5 |
| adopted | wrong_real_drug | 17.3 | 9.9 | 45.2 | 28.4 [22.7, 33.5] | 29.8 | 15.1 | 43.2 |
