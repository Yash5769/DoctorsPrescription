# Phase 2 protocol: adapting B3 to handwritten prescriptions (pre-registered 2026-12-19, before any Phase 2 run)

Starting model: B3 (HTR-VT, seeds 1-3, IAM best EMA checkpoints), chosen at the end of Phase 1 (registry, ARCH-SEL override).
Question: how accurately can the IAM-trained transformer read handwritten medicine names after adaptation, and how often
does it output a wrong but real drug name instead of abstaining?

## Data

| Set | Use | Split |
|---|---|---|
| RxHandBD v3 raw (512×512 word crops, CC BY 4.0) | Main training and evaluation set | Official train (4,463) split into **train-A (90%) and val-A (10%)**, random with seed 20261219, near-duplicate groups (difference hash ≤ 2 bits) kept on one side. Official test (1,115) = **test-A**, read once per final configuration. Caveat: an earlier pre-project model (EXP-000) was evaluated on the 128-px copy of this test set, so test-A is reported as "inspected", not confirmatory. No writer IDs exist, so no writer-independent claim is made |
| Doctor's BD v2 (78 names, closed vocabulary, CC BY 4.0 + research use) | Secondary set, reported separately | Official training / validation / testing; every test name occurs in training, so it measures closed-vocabulary reading only |
| Fresh Indian collection (protocol 10) | Confirmatory test, when collected | Doctor-disjoint; sealed |
| Bangladesh medicinal products list (CC BY 4.0) | Lexicon for decoding and for counting wrong-drug outputs | Brand and generic names; the 9 RxHandBD labels with % kept |
| own_annotations | Never used quantitatively | Local, qualitative only |

## Image preparation (same for every model and experiment)
Greyscale; crop to the ink bounding box (Otsu threshold, 4 px margin); stretch the width by a factor **f** to undo the
horizontal squeeze of the 512×512 squares; then HTR-VT's own loader (height 64, aspect kept, padded to 512).
f is chosen from {1.0, 1.5, 2.0, 3.0} by zero-shot validation CER on val-A (EXP-P0), and then fixed.

## Model changes
B3's output layer has 80 units (79 IAM characters + blank). `%` (9 RxHandBD labels) gets one new output unit,
initialised as the mean of the non-blank units (amendment P-A1 below), so the IAM characters keep their
trained weights.

## Experiments (in order; each decision on val-A only)

| ID | What | Decision rule |
|---|---|---|
| EXP-P0 | Zero-shot: each B3 seed, greedy, on val-A at each f; also Doctor's BD validation | f with the lowest mean val-A CER over 3 seeds |
| EXP-P1 | Fine-tune each B3 seed on train-A (HTR-VT recipe: SAM, EMA, their augmentation; lr 1e-4, 1,000 warm-up iterations then cosine, 20,000 iterations at batch 32; validation every 500), best checkpoint by val-A CER | Adopted if mean val-A CER is lower than EXP-P0 (paired bootstrap over val-A images) |
| EXP-P1s | Ablation: the same training from random initialisation (3 seeds) | Measures what IAM pre-training contributes; reported either way |
| EXP-P1d | Fine-tune on train-A + Doctor's BD training, same settings | Adopted if val-A CER improves by ≥ 0.5 points |
| EXP-P2 | Decoding: 3-seed ensemble; then lexicon decoding (CTC score of each lexicon entry, beam-pruned) against the Bangladesh list plus train-A labels | Adopted if val-A word accuracy improves |
| EXP-P3 | Abstention: confidence scores and calibration re-checked on val-A (EXP-C001/C002 analyses). Outputs classed as correct, abstained, wrong non-drug, or **wrong real drug** (a different entry of the lexicon) | Report wrong-real-drug rate at fixed coverage |
| EXP-P-T | One test-A evaluation of the final configuration, then the Doctor's BD test | — |

Metrics: CER; word accuracy (exact match, case-sensitive and case-folded); wrong-real-drug rate; coverage and risk.
Intervals: bootstrap over images (no writer IDs). Three seeds wherever training is involved.

## Amendments
- **P-A1 (2026-12-19, after a 300-iteration pilot, before any reported run).** The new `%` unit was first initialised with zero weights and bias −10. The pilot collapsed (validation CER 100%, training loss 473). Cause: HTR-VT applies a parameter-free layer norm over all frames × classes after its output layer, so one outlier unit rescales every logit; on an IAM batch the CTC loss of the unchanged model went from 2.5 to 427 although the best path stayed the same. The new unit now starts as the mean of the non-blank units (IAM batch loss 2.45, `%` never the best class). No result was affected; the pilot run is discarded.
- **P-A2 (2026-12-19, before running).** EXP-P1s (training from random initialisation) uses the authors' from-scratch maximum learning rate 1e-3 instead of the fine-tuning rate 1e-4, so the ablation does not handicap the from-scratch model; everything else as EXP-P1.
- **P-A3 (2026-12-20).** Reference whitespace normalisation; see the registry (EXP-P1-R1). Applies to every later Phase 2 score.
- **P-A4 (2026-12-20, before EXP-P1d and EXP-P2 were run).** EXP-P1d started as registered (fine-tune each IAM B3 seed on train-A + Doctor's BD train, 7,137 images; same schedule; validation on val-A). EXP-P2 details, fixed before any lexicon output is seen:
  - Lexicon: brand and generic names of the Bangladesh list plus train-A labels, whitespace-normalised; entries with a character the model cannot output are dropped. Each list name is scored in four case forms (as listed, lower, Title, UPPER); train-A labels as written. Coverage of val-A labels (case-folded): 235/446 by the list, 379/446 with train-A labels.
  - Scores use the 3-seed ensemble (mean of frame probabilities). Pruning: candidates are the 200 case-folded names closest (normalised edit distance) to the ensemble greedy output; every case form of those is CTC-scored; the best scoring string is the lexicon output.
  - Variants on val-A: (a) ensemble greedy; (b) lexicon-forced; (c) hybrid: lexicon output if log P(entry) >= log P(greedy string) - delta, else the greedy string, with delta chosen from {0, 1, 2, 4, 8, 16, inf} by val-A word accuracy (case-sensitive). The variant with the highest val-A word accuracy is adopted, ties to the simpler one. Case-folded accuracy, CER, unseen-name accuracy and the wrong-real-drug rate (output is a lexicon entry, case-folded, different from the reference) are reported for every variant.
  - EXP-P3 confidence for the adopted output: candidate posterior (softmax of the CTC log-likelihoods of the scored candidates plus the greedy string). Reported on val-A: risk and wrong-real-drug rate at coverage 100, 90, 80 and 70%, AURC, and the label-free threshold (EXP-C003 rule) at 5% and 10% risk targets. The same fixed settings are applied once to test-A in EXP-P-T.
- **P-A5 (2026-12-20, after EXP-P2 on val-A, before any test-A read).** EXP-P2 (frame-averaged ensemble) gave word accuracy 53.36% for ensemble greedy, below every single seed (57.62/58.07/58.30, same normalised references). Diagnosis: the three fine-tuned seeds place character peaks up to a frame apart (median first-character spread 1 frame); averaging splits a peak and the blank wins, deleting characters ("monas" -> "onas"; 2,943 output characters against 3,014-3,017 per seed). Added variant family EXP-P2-SEQ, sequence-level ensemble: a string's score is the mean over seeds of each seed's own CTC log-likelihood; the free reading is whichever seed's greedy string scores best; lexicon candidates are pruned around it as in P-A4; greedy / lexicon / hybrid(delta) as in P-A4. The final choice between EXP-P2 and EXP-P2-SEQ variants is by val-A word accuracy; this second round of selection on val-A is disclosed, and test-A remains unread.
- **P-A6 (2026-12-20, after EXP-P2-SEQ on val-A, before any test-A read).** Adopted decoder: EXP-P2-SEQ hybrid, delta = 8 (val-A word accuracy 67.26%, the highest of all P2 and P2-SEQ variants). The registered P3 confidence (candidate posterior) ranks badly (val-A risk 22.4% at full coverage, 20.2% at 70%; label-free 5% target realised 18.6%). EXP-P3 therefore compares four scores for the adopted output on val-A, chosen by AURC (case-folded errors): S1 candidate posterior; S2 seed agreement (share of the 3 seeds whose greedy string equals the output, case-folded; S1 breaks ties); S3 length-normalised mean seed log-likelihood of the output, exp(logp/len); S4 margin between the output's score and the best case-folded-different candidate. The chosen score is calibrated by Platt scaling fitted on all val-A images (2-fold split of val-A reported for honesty), then applied unchanged to test-A, where risk and wrong-real-drug rate at coverage 100/90/80/70% and the label-free 5% and 10% thresholds are reported.
