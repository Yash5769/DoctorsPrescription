# Simulated IEEE reviewer report on the Phase 1 journal draft (2026-12-19)

Manuscript: `paper/ieee/main.tex` (commit ad6bfda and the revision after it). Written as a strict reviewer for an IEEE journal in pattern recognition or document analysis would write it. Recommendation as the draft stands: major revision.

## Summary of the submission

The paper trains a CNN-BiLSTM-CTC recogniser and HTR-VT on IAM under a pre-registered, three-seed, writer-independent protocol, decodes each with a seed ensemble and a character 6-gram LM, and compares five confidence scores and two calibrators. Main findings: the transformer system is 0.35 points better on test (4.18% vs 4.53% CER), better only on longer lines; label-free abstention thresholds hold on test for both models; the best line score and the right calibrator differ between the two models.

## Strengths

- Unusually careful protocol: registered decision rules, three seeds, paired writer bootstrap, a single guarded test read per fixed configuration, failures and deviations reported (including the post-test model choice).
- The test-set confirmation of the confidence results (EXP-C003-T) was registered before it ran and reported with writer-level intervals.
- Honest comparison table that separates training data, LM and split, and makes no state-of-the-art claim.

## Major concerns

1. Generality of the main finding (C4). "Confidence behaviour is model-specific" rests on two architectures and one dataset. A reviewer will ask whether this is a property of CTC CNNs versus transformers or of these two trained models. Remedy: a third recogniser (for example HTR-ConvText or a CRNN), or the same two models on a second dataset (CVL or RIMES). Either is new training or new data and needs the researcher's approval.
2. Confidence is studied on single seeds with greedy decoding, but the system that is reported and carried forward is the ensemble with beam search and LM. Remedy, no training needed: compute word and line confidence from the ensemble posteriors and the beam score of the final systems on validation, then one registered test check. This is the most important missing experiment for the prescription use case.
3. Both recognisers are below their published counterparts as single models (CNN 5.86% vs 4.62%; HTR-VT 5.34% vs 4.7%). The paper offers plausible causes but tests none. A reviewer may question the implementations. Remedy: one HTR-VT seed at the full sample budget (about 45 GPU hours at batch 32 with gradient accumulation), or evaluation of the authors' released checkpoint if one exists, through our evaluation code.
4. Novelty against Ayllón et al. 2024 (calibration of HTR models) cannot be judged because its full text was not read. Remedy: obtain the paper (library access) and add a direct comparison paragraph.
5. The transformer was chosen after the test read. Disclosed, but it weakens any claim that the 4.18% is an unbiased estimate. No remedy except a fresh test set; the paper should keep the claim modest, which it does.

## Minor concerns

- Latency, throughput and memory are missing (EXP-CX1 registered, waiting for the GPU).
- The length effect (transformer worse on short lines) is reported with a hypothesis that was not tested; either test it (for example by resizing short lines differently on validation) or keep the cause explicitly open, as now.
- Two bootstrap implementations give p = 0.017 and p = 0.014 for the same comparison; state which one the paper uses (EXP-B3-T) and why they differ (random draws and resample code).
- The transformer's calibrator was not formally adopted by the validation rule; now disclosed in the text.
- "Pre-registered" means a version-controlled internal log, not a public registry; now stated.
- HTR-VT runs were not checked for bit-identity.
- The title is long; a shorter one would help, for example "Confidence Does Not Transfer: Calibrated Abstention for CNN and Transformer Handwriting Recognisers".
- The prescription motivation is strong in the introduction, but the paper contains no prescription result. A journal reviewer may ask for the Phase 2 results in the same paper. Option: submit Phase 1 as is, framed as a confidence study, or wait for Phase 2 and merge.
- The LaTeX has not been compiled in this environment; figures with pgfplots (confusion heatmap, grouped bars) need a compile check.
- Several comparison rows (Puigcerver, Yousef, VAN) are taken from other papers' tables and are marked; reading the originals would remove the marks.

## Missing experiments, in priority order

1. Confidence of the full ensemble + LM system (validation, then one registered test check). No training.
2. EXP-CX1 latency and memory. No training; waits for the GPU (about 07:00, Dec 20).
3. A third recogniser or a second dataset for the generality of C4. Needs approval.
4. Full-budget HTR-VT seed to explain the gap to the published 4.7%. About two GPU days.

## Weak novelty claims

- C1 (architecture comparison) is evidence, not novelty; the paper says so.
- C2 (score comparison) is incremental; L-ctc and per-character minimum scores exist in the speech and OCR literature.
- C3 (label-free thresholds) is the clearest new element for HTR, within the literature we searched.
- C4 depends on concern 1 and concern 4.

## Changes already made after this review

- Disclosed that the transformer's Platt calibrator did not pass the validation adoption rule.
- Stated that registration is a version-controlled log with commit history.
