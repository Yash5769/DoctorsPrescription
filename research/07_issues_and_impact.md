# Failed, open and unverified items, and whether they can change results
Written 2026-12-03. "Can alter results" means could change a number or a claim in the paper. Items resolved by a check say which experiment.

| # | Item | Requirement to resolve | Can it alter results? | Status |
|---|---|---|---|---|
| 1 | Batch size changes predictions (EXP-000b on the old model) | Check B1 | Yes: reported CER depends on evaluation padding | **Checked, EXP-B1-001-S1.** Batch size 1: CER 4.18%; sizes 8, 32, 128: 4.04%, 4.04%, 4.04%. Training used padded batches, so unpadded single-line input is slightly worse (0.15 points, about the seed spread). Reported numbers use batch 32. Single-line deployment must pad like training |
| 2 | Lines too short for CTC at the width cap | Count them on test and measure their cost | Slightly | **Checked, EXP-B1-001-F1.** Only 2 of 2,915 test lines are infeasible (57 edits). CER 6.63% would be 6.58% if both were perfect. Not a cause of the gap |
| 3 | Is the 4.62 benchmark comparable? | Read the source paper | Yes: the gate and every claim of "gap" | **Checked.** Reported on the test set, split inherited from Puigcerver 2017 (sizes not stated), **240 epochs**, no extra data or language model (read from the HTML full text by a delegated reader, 2026-12-03). Our run: 100 epochs, different line preparation. Our test set has 2,915 lines, the same as the other papers. The gap to 4.62 therefore mixes schedule length with other differences. Earlier note that the reference used 800 epochs was wrong or refers to its repository README; the paper says 240. A 240-epoch B1 run is planned to test the schedule |
| 4 | Label noise | Estimate rate from a random sample | Yes: CER is overstated if labels are wrong | **Partly checked, EXP-B1-001-R1/R2.** Worst 6 lines: 3 label errors. Random 12 of the 87 validation lines with 5 or more edits: 0 label errors (all errors were genuine misreadings). So label errors are concentrated in the very worst lines; the noise rate among the rest is low but the sample is small (95% upper bound about 22% of high-error lines). Labels not changed |
| 5 | Validation optimistic, test harder | Understand writer outliers | Yes | Open: writer 618 (49% test CER) not examined, to keep test out of diagnosis. Per-writer test CER reported as descriptive only |
| 6 | Single-seed test result | Test seeds 2 and 3 | Yes: one number | Open by design. Test evaluated once; more test looks only for final configurations |
| 7 | Stronger-augmentation verdict | Seed 3 and decision rule | Yes | **Resolved**: mean gain 0.20 CER points, rule met narrowly; see registry (ABL-AUG1) |
| 8 | Reproducibility: empty `pyproject.toml`, no locked requirements for the project | Lock versions | Yes (repeatability by others) | Package list exists for GPU environment (`data_manifests/env_gpu_requirements.txt`); project packaging still open |
| 9 | IAM terms of use not read (fki site refuses connection, retried 2026-12-03, same result) | Read terms | Licence limits, not numbers | Open. Zenodo record states CC BY-NC 4.0, recorded in the dataset register |
| 10 | EXP-000 settings, hardware, loss history unrecorded | Cannot recover | Prescription baseline only | Cannot fix; stays labelled exploratory |
| 11 | Prescription test set already inspected | Fresh held-out set | Yes for Stage 6–7 claims | Open: needs new data or a new split rule |
| 12 | Prescription sets: no writer IDs, near-duplicates between train and test (Doctor's BD) | Deduplicate; no writer-independent claim | Yes | Open for Stage 6 |
| 13 | Unverified literature (Kaggle pages, IEEE, Springer, DAN PDF, ethics statements) | Retry or mark | Novelty and benchmark rows | Open; rows stay marked A or S; no novelty claim |
| 14 | `own_annotations`: no labels | Transcribe, record source, remove identifiers | Only if used for numbers | Qualitative use only |
| 15 | Void launch of ABL-AUG1 (wrong config) | Quarantine | No | Resolved; files kept under `VOID` names |
| 16 | EXP-S3-002 (GPU CTC non-determinism) | CTC on CPU | Yes | Resolved (S3-003/004) |
