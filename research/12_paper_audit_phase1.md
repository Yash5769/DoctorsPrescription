# Research audit for the Phase 1 paper (2026-12-19)

This audit comes before any new drafting, as the writing brief requires. It covers Phase 1 only (IAM). Phase 2 (prescriptions) is still training and is out of scope for this paper except as motivation and as the stated next stage.

Sources checked: `research/04_experiment_registry.md`, `research/05_research_log.md`, `research/results/*`, `research/09_systematic_review_results.md`, `paper/ieee/main.tex` (40 references in `refs.bib`, 4 figure data files), and the training code for B1 (`src/rxpipeline`) and B3 (HTR-VT plus `external/htrvt_patches`).

## 1. What has been done and verified

Every number below comes from a run directory or results report; none is estimated.

| Area | Experiments | Main result | Evidence |
|---|---|---|---|
| Data audit | EXP-A001 to A004 | Aachen split 6,482 / 976 / 2,915 lines, 283 / 56 / 161 writers, no writer overlap; XML labels and `lines.txt` agree after normalising spacing and quotes | reports in `research/results/EXP-A00*` |
| Pipeline gates | EXP-S3-001 to 007 | memorises 100 lines (CER 0.02%); bit-identical repeats only with CTC on the CPU; identical stop and resume | registry rows S3-001 to 007 |
| B1 baseline (CNN-BiLSTM-CTC, 7.3M) | EXP-B1-001/002/003, A1, L1 | validation CER 4.13 to 3.93 (augmentation) to 3.75% (240 epochs), 3 seeds each, paired writer bootstrap | Table `tab:val`, `tab:paired` |
| Preprocessing ablation | EXP-B1-P1-* | stretch, median, binarise, deskew: -0.03 to +0.06 points, all intervals include 0 | `tab:paired` |
| B1 test | EXP-B1-001-T, B1-L1-T | 5.86% CER, 21.15% WER; -0.77 points against baseline, p < 0.0001 | `tab:test` |
| Seed ensemble + character 6-gram LM | EXP-ENS1, LM1, DEC1, DEC1-T | B1 test 4.53% CER, 15.97% WER; held-out writer halves used before adoption | Results section |
| B3 (HTR-VT, 53.5M) | EXP-B3-S1..S3, B3-DEC, B3-T | seeds 5.28 to 5.40% test CER; ensemble + LM 4.18% CER, 14.58% WER; -0.35 points vs B1 system, p = 0.017, 86 of 161 writers better | `sec:arch` |
| Confidence (5 scores) | EXP-C001, C001-B3 | 21% word abstention gives 5% word risk (B1); B3 keeps 79.7% of words at 5% risk; L-ctc best line score for B1, worst for B3 | `tab:conf`, risk-coverage figure |
| Calibration | EXP-C002, C002-B3 | B1 word ECE 9.8 to 1.4% with one temperature; B3 raw ECE 5.0%, temperature 4.5%, Platt 2.8%; label-free threshold realises 5.05% (B1) and 4.17% (B3) for a 5% target | `tab:calib`, reliability figure |
| Systematic search | doc 08, 09 | 1,682 unique records, 165 included, one screener | `tab:lit` |

## 2. Contributions, judged as a reviewer would

1. A pre-registered, writer-independent protocol with three seeds, paired writer bootstrap, and a null result for four preprocessing operations. This is rigour, and reviewers value it, but it is not novelty on its own.
2. The CNN against transformer comparison under one protocol, with ensemble and language model. The components are all published (CTC, HTR-VT, seed averaging, character n-gram LM). The comparison is useful evidence; it is not a new method. 4.18% CER is competitive on IAM lines without extra data, but the transformer was chosen after the test was read, which must stay disclosed.
3. Five confidence scores compared under risk-coverage evaluation, for two architectures. Moderately new for HTR: earlier rejection work is mostly HMM-era.
4. Held-out-writer calibration, a label-free abstention threshold for unseen writers, and the finding that the best confidence score and the right calibrator change between two recognisers trained on the same data. This is the most defensible contribution and the one the title already names.
5. The systematic search, showing prescription readers rarely report abstention or calibration.

Honest verdict: as a Phase 1-only paper, the novelty rests on contributions 3 and 4. That is enough for a focused conference or workshop paper on confidence in HTR. It is thin for a journal unless the prescription results (Phase 2: wrong-drug rate with and without calibrated abstention) are included, because that is where the confidence layer is shown to matter.

## 3. Weaknesses a reviewer will raise

| Concern | Severity | Status |
|---|---|---|
| All confidence and calibration results are on validation; none on test | Major | Fixable without training: apply the already-fitted calibrators and thresholds to the saved test outputs once (new experiment EXP-C003-T, pre-registered) |
| Calibration novelty depends on Ayllón et al. 2024, whose full text we could not read | Major | Needs the full text (paywalled); the user may have library access |
| Only IAM; no second dataset | Major for a journal | CVL or RIMES cross-dataset test would answer it, but it widens scope and needs your approval (CLAUDE.md rule 7) |
| No inference time, memory or FLOPs | Medium | Measure after the GPU is free (about 07:00 on Dec 20), 1 hour |
| No architecture-component ablation inside B1 (auxiliary CTC head, LSTM depth, pooling) | Medium | Needs new 3-seed training runs; I would not add these unless a reviewer asks, because they do not touch the paper's claim |
| B1 is 1.24 points behind the comparable published CNN; cause untested | Medium | Disclosed; testing it means re-running their line preparation |
| B3 trained on a quarter of its published sample budget | Minor | Disclosed; a full-budget run costs about 64 GPU hours |
| Test set read four times | Minor | Disclosed, each read after the configuration was fixed |
| Single screener in the literature search | Minor | Disclosed |
| No per-condition analysis (writer, line length, segmentation flag) for the final systems | Medium | Computable from saved predictions, no training |
| No comparison table of published IAM line results | Medium | Needs verified numbers from 15 to 20 papers; literature pass with sources opened |

## 4. Missing experiments and analyses, in the order I would do them

None of these require new training except where stated.

1. EXP-C003-T: apply the fixed confidence scores, calibrators and label-free thresholds to the saved test outputs of both final systems; report realised risk, coverage, ECE and AURC on 161 unseen writers. Pre-registered before running.
2. EXP-AN1: per-condition breakdown of both final systems on test from saved predictions: CER by writer (distribution), line length, IAM segmentation flag; top character confusions as a matrix figure; qualitative examples (best, median, worst lines, with images).
3. EXP-AN2: error detection as classification: precision, recall and F1 of flagging a wrong word at the calibrated threshold, which is where those metrics fit this task. Line-level CER and WER stay the primary metrics; precision and recall are not meaningful for raw transcription.
4. EXP-CX1: parameters, FLOPs per line, GPU memory, and latency per line (batch 1 and batch 16) for B1 and B3, single model and three-seed ensemble, with and without the beam search. Waits for the GPU.
5. EXP-AB1: decoding ablation table from existing caches: single seed, ensemble, LM only, ensemble + LM, for both models on validation, with seed means and SD. No training.
6. Literature comparison table: published IAM line-level CER and WER, protocol (Aachen or other split, LM or not, extra data or not), with each number checked against the paper itself.
7. Optional, needs your approval: zero-shot evaluation of both final systems on CVL lines as a second dataset.

## 5. What the brief asks for that does not fit, and how I will handle it

- Precision, recall and F1 are used only for error detection (item 3 above), not for transcription.
- Confusion matrices are character-level, from saved predictions.
- "Performance on medical prescriptions" belongs to Phase 2. This paper states it as the next stage with no numbers, or waits for Phase 2 (about Dec 21) if you want one combined paper.
- "Robustness analysis" is covered by per-writer and per-condition breakdowns. I will not add synthetic degradations, because they test a condition we have no claim about.
- Similarity targets: the text is written from our own records, and every borrowed idea is cited. I cannot run a plagiarism checker here; run iThenticate or Turnitin before submission.
- Figures are drawn from run data or are labelled as schematics; none is illustrative data.

## 6. Proposed manuscript structure

Journal form (IEEEtran journal, two columns, about 12 to 14 pages), because the brief asks for more sections than a 6 to 8 page conference paper holds:

1. Title, abstract, index terms
2. Introduction (motivation from prescription safety, scope limited to IAM)
3. Related work: line-level HTR (CNN, recurrent, transformer); rejection and confidence; calibration of sequence recognisers; prescription reading
4. Research gap and problem formulation (formal definition of recognition, selective prediction and calibration)
5. Research contributions and novelty (the four contributions, each with limitation, method, evidence, significance, closest prior work)
6. Method: B1 architecture; HTR-VT; CTC loss; ensemble; LM decoding; confidence scores; calibration; label-free threshold (all equations numbered, every symbol defined, each tied to the code)
7. Data and experimental protocol (split, pre-registration, gates, bootstrap)
8. Implementation details (hyperparameters, hardware, software versions, seeds)
9. Results: baseline development; test results; decoding ablation; CNN against transformer; per-condition and error analysis; qualitative examples
10. Confidence, abstention and calibration (validation and test)
11. Comparison with published IAM results
12. Computational cost
13. Limitations
14. Future work (the prescription stage)
15. Conclusion, data and code availability, references

Figures planned: system and decoding pipeline for both models (schematic); research workflow and protocol (schematic); training curves (data); risk-coverage (data); reliability diagrams for both models (data); per-writer CER distribution (data); character confusion matrix (data); qualitative examples with real IAM lines (data); accuracy against cost plot (data).
