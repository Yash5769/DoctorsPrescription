# Research log

## 2026-12-01
- Code review; evaluated EXP-000 and variants.
- Fixed: image size saved in new checkpoints; resumed runs no longer overwrite a better `best.pt`.
- Code placed in a GitHub repository. (Correction, 2026-12-15: this said "private"; the repository is public, by the researcher's choice. See the 2026-12-15 entry.)

## 2026-12-02: Stage 1, first pass
**Done**
- Web verification of dataset pages and licences; targeted literature search.
- Downloaded paper PDFs (temporary folder) to check accuracy tables.
- Hardware check and EXP-A001 audit. No dataset downloaded, no model trained.

**Environment**
Windows 11; i7-11700K (8 cores); 31.7 GB RAM; RTX 3070 8 GB (driver 610.60); about 208 GB free.
Python 3.14.0, torch 2.14.0+cpu, torchvision 0.29.0+cpu, Pillow 12.3.0, numpy 2.5.3.

**Could not verify**
- IAM FKI pages and old RIMES page: connection refused. Synthea site: certificate error.
- Two Kaggle pages did not render. IEEE page empty; Springer article behind login.
- DAN PDF too large to fetch. Consent and ethics for the prescription sets: not stated by their pages.

**Decisions and reasons**
| Decision | Reason |
|---|---|
| IAM Aachen line split as primary | Used by the compact-model papers we compare with |
| Prescription results stay exploratory for now | No writer IDs; test set already inspected |
| RxNorm and DailyMed not enough as lexicon | US coverage; data is Bangladeshi |
| MIMIC-IV and Synthea deferred | No handwriting images; access limits |
| Own annotation images quarantined | Provenance unknown |

**Open questions for the researcher**
1. Where did the 129 images in `own_annotations` come from, and is there consent?
2. Is a pharmacist or clinician available to review labels?
3. Target venue and deadline?
4. Is the use strictly non-commercial? IAM, CVL and RIMES are NC-licensed.

## 2026-12-02: Stage 2, IAM acquisition and exploration
- User approved the download of five files for non-commercial research.
- The server dropped the `lines.tar` transfer twice (at 493 MB and 563 MB); it was resumed. Final checksums match.
- Archive member paths were listed first (no absolute paths, parent references or links), then extracted into separate subfolders.
- Wrote and ran `research/scripts/eda_iam.py` (EXP-A002). Results in the registry and dataset register.
- Verified writer-disjoint Aachen splits. Found that Aachen and official test sets overlap only partly, so every result must name its split.
- Gate for Stage 2 met: counts match source, zero writer overlap, licence metadata saved. The original FKI site could not be reached, so its terms remain unread.

## 2026-12-02: Stage 3 start, GPU environment (EXP-E001)
- User approved a separate environment with CUDA PyTorch. The existing `.venv` (CPU build) is unchanged.
- Created `C:\Users\yash\venvs\doctors-gpu` (outside the repository) with Python 3.14.0.
- Installed `torch 2.14.1+cu130` from the PyTorch CUDA 13.0 index; other packages from PyPI.
- **Problem:** pip took `torchvision 0.29.2` from PyPI, a CPU-only build. A CUDA operation (`nms`) failed with "no CUDA backend". **Fix:** reinstalled `torchvision 0.29.1+cu130` from the CUDA index, the newest build there; `nms` and a ConvNeXt forward pass then ran on the GPU.
- **Verification:** RTX 3070 (compute capability 8.6, 8.6 GB), driver 610.60, cuDNN 9.24.0; CTC loss runs on the GPU. EXP-000 validation reproduced exactly on the GPU: CER 0.1650, WER 0.4014, 16 s for 1,202 lines (no CPU timing was taken for comparison).
- Package list saved in `data_manifests/env_gpu_requirements.txt`.
- Not yet tested: training throughput, mixed precision, determinism settings.

## 2026-12-02: Stage 3, baseline pipeline
- **Label check (EXP-A003/A003b):** the two IAM label sources agree exactly except spacing and quote encoding. A reference implementation (Retsinas et al., read from its GitHub code by a delegated reader) uses the XML text, so the XML source is the default. Its README reports 4.2% CER on its own line preparation (word-box crops at half scale), which differs from our line images; do not treat it as our target.
- **Preprocessing (EXP-A004):** IAM images are already cleaned and deskewed; options stay off by default until ablated.
- **Built:** preprocessing operations, IAM dataset with cache, GPU augmentation, B1 model (7.3 M parameters), config-driven training with per-run directories, evaluation with a guarded test split, 46 tests.
- **Problems found and fixed:**
  1. My first test fixture put validation characters outside the training vocabulary; the new charset check caught it (fixture corrected, check kept).
  2. A dataset-array warning (read-only arrays) fixed by copying.
  3. EXP-S3-002: GPU runs were not repeatable because the GPU CTC backward is non-deterministic. Fixed by computing the CTC loss on the CPU (EXP-S3-003/004: identical).
  4. Resume failed on GPU in a first draft (generator state device); fixed, then verified (EXP-S3-006/007) and added a unit test.
- **Gates:** memorisation, repeatability, resume and pilot all passed (see [06_baseline_design.md](06_baseline_design.md)). Stage 3 exit gate met.
- **Open for Stage 4:** full-length training (about 62 s per epoch), error analysis, writer-level intervals, label noise review of `err` lines, and the first and only test evaluations.
- No test-split evaluation has been run.

## 2026-12-02: Stage 4, first full baseline run (EXP-B1-001)
- Plan recorded in the registry before starting; started on the GPU with user approval.
- Process was killed from outside after epoch 18; I found it stopped when the user asked, resumed from `last.pt`, and it finished all 100 epochs.
- Result on validation: CER 4.04%, WER 17.03%, 31.9% exact lines (best epoch 94). Test set untouched.
- Error analysis (A1, A2): mostly look-alike letter confusions; `err`-flagged lines have higher error (5.7% vs 3.75%); a few of the worst lines look mislabelled or mis-cropped (to be checked by eye).
- The first overfit-gate runs and this run all used seed 1; no seed spread yet.
- **Open:** decide when to run the single test evaluation; label-noise review of the worst and `err` lines; Stage 5 comparisons.

## Reproducibility notes
`pyproject.toml` is empty: run with `PYTHONPATH=src`. A locked requirements file is a Stage 3 task.

## 2026-12-02: Stage 4, test evaluation of B1
- User approved; ran the one test evaluation of EXP-B1-001 (epoch 94): CER 6.63%, WER 23.83%, exact lines 25.0% on 2,915 lines. Validation had been 4.04%.
- Stage 4 gate (within about 1 point of 4.62%) not met; gap about 2 points. Causes untested (see registry, EXP-B1-001-T).
- Writer 618 has CER 49%; the test set has writers much harder than any in validation.
- Next: examine writer 618 and label noise by eye; decide on Stage 5 changes using validation only.

## 2026-12-02: label-noise review (EXP-B1-001-R1)
- Looked at the 6 worst validation lines: 3 label errors (model right), 1 ambiguous crossing-out, 2 real failures. Labels left unchanged for comparability.
- Not done: random-sample noise estimate; writer 618 (test) not examined.
- Next: Stage 5, three seeds of B1, then ablations on validation.

## 2026-12-02: B1 seed repeats finished
- Seeds 2 and 3 completed without interruption: validation CER 4.23% and 4.14%. Three-seed mean 4.14% ± 0.10. Test set untouched.

## 2026-12-02: ABL-AUG1 started
- Pre-registered stronger-augmentation ablation (registry). First launch used the wrong config; caught within minutes, quarantined, relaunched with the config verified from the run's `config.json`. Three seeds running, about 2 h each.

## 2026-12-03: own_annotations
- Researcher says they collected and annotated these personally; this unquarantines them for **local, qualitative** use only.
- Opening 4 sample images showed they are not the researcher's own handwriting: they are varied photos and scans of third-party clinical documents (hospital letterheads, named doctors with registration numbers and email, patient names, an old US prescription). They carry identifiers and unknown reuse terms.
- The folder holds only JPGs; no annotation or label files were found. Where the annotations are stored is an open question.
- Constraints applied: data stays outside git (checked), no identifiers in any output, no upload to third-party services, no accuracy claims from it yet.
- Researcher confirms (2026-12-03): no annotations exist yet for these images. They stay unlabeled and qualitative-only.

- Interim (2026-12-03): ABL-AUG1 seeds 1 and 2 finished (best validation CER 3.94% each; controls 4.04% and 4.23%); seed 3 running. Results pushed as an interim checkpoint, verdict pending.

## 2026-12-03: ABL-AUG1 finished; ABL-SCHED1 planned
- Stronger augmentation: 3-seed mean validation CER 3.93% vs 4.13% control (gain 0.20, rule met by 0.001). Adopted as the default config. Documented in the registry.
- Next experiment (pre-registered): 240-epoch schedule, 3 seeds, to test how much of the benchmark gap is schedule length.

## 2026-12-03: unexpected shutdown during ABL-SCHED1
- Seed 1 stopped after epoch 205 when the PC shut down unexpectedly; resumed at 206, seeds 2 and 3 queued.

## 2026-12-03: second interruption of ABL-SCHED1
- Training had stopped after epoch 232 (15:48) without a reboot. Resumed at 233 in a visible terminal with a restartable runner.

## 2026-12-04: third interruption of ABL-SCHED1
- PC powered off at 01:57 during seed 3 (after epoch 125); resumed at 126 at 02:18.

## 2026-12-05: ABL-SCHED1 result recorded
- All three 240-epoch seeds finished. Mean validation CER 3.75% vs 3.93% at 100 epochs: gain 0.186, rule (more than 0.2) not met. 100 epochs stays the default. Test set untouched.

## 2026-12-05: ABL-PRE1 set up
- Preprocessing screen pre-registered: four operations, seed 1 each, with promotion and adoption rules. Pre-launch check passed (EXP-B1-P1-V1).

## 2026-12-06: ABL-PRE1 finished
- deskew 3.93% (0.01 better than control 3.94%), not promoted. No operation reached the 0.10 margin; no extra seeds; preprocessing stays off. Test set untouched.

## 2026-12-06: ABL-PRE1 interim and cause of two stops
- stretch and median finished; neither reaches the 0.10 screen margin. binarize resumed at epoch 83.
- The stops of 2026-12-03 15:48 and 2026-12-05 23:04 both coincide with updates of the desktop application hosting the training terminal, which close its terminal tabs. Long runs are safer in a terminal outside the app.

## 2026-12-06: external downloads for B3 and B4 (EXT-DL1)
- With approval: HTR-VT authors' code (Apache-2.0, pinned commit) and TrOCR base stage-1 weights (1.54 GB), outside the repo; transformers added to the GPU environment. Stage-1 chosen so IAM-fine-tuned weights do not leak. Nothing trained yet. Next: read the HTR-VT code against our split, then write pre-registered B3 and B4 configs.

## 2026-12-06: B3 (HTR-VT) preparation
- Added `research/scripts/prepare_htrvt_data.py`: builds HTR-VT's input folder (`data/processed/htrvt_iam`, not committed) from our Aachen train and validation lists and XML labels, so B3 and B1 see identical lines. No test list written.
- Installed timm, scikit-image, tensorboard, scipy, opencv-python-headless in the GPU environment. `editdistance` cannot be built on Python 3.14, so a pure-Python stand-in lives outside the repo (`C:\Users\yash\external\shims\editdistance.py`).
- HTR-VT's own settings: 53.5 M parameters, 512x64 input, batch 128, 100,000 iterations with SAM. A 41-iteration speed test was started twice and cut off by session ends; speed not measured yet. B3 not started; not yet pre-registered.

## 2026-12-15: repository visibility
- The GitHub repository (https://github.com/Yash5769/DoctorsPrescription) is **public**, not private as recorded on 2026-12-01. Researcher decided to keep it public.
- Checked the published tree (254 files): no data, run outputs, checkpoints, `debug_samples/` or `own_annotations` material; the only image is the IAM contact sheet of EXP-A004. `.gitignore` covers `data/`, `runs/`, `experiments/`, `debug_samples/`, `*.pt`.
- Consequence: everything committed from now on is published. Keep identifiers, prescription images and patient data out of `research/`, as the governance rules already require.
- Added a top-level README pointing to the current report and research records.

## 2026-12-15: B3 speed test blocked, environment missing
- All 20 runs in `runs/` are complete (each reached its last epoch and wrote `summary.json`); nothing to resume.
- B3 speed test could not start. This machine (user folder `C:\Users\Yash Srivastava`, Windows build 26300, NVIDIA driver 617.24) has none of the recorded tools: no `C:\Users\yash\venvs\doctors-gpu`, no `C:\Users\yash\external\` (HTR-VT code, TrOCR weights, editdistance shim), no Python installation (only the Windows Store stubs), no git. The project `.venv` points to `C:\Users\yash\...\Python314` and does not run.
- Earlier runs recorded Windows build 26200 and driver 610.60, so the project was moved from another machine or user profile. The GPU (RTX 3070) is present.
- Nothing installed or downloaded; waiting for the researcher's decision.

## 2026-12-15: environment rebuilt; B3 speed test
- Researcher approved setting up here. Installed Python 3.14.0, rebuilt the GPU environment with the recorded versions, downloaded HTR-VT at the pinned commit, recreated the editdistance stand-in (EXP-E002). 46 tests pass.
- Side effect: winget's first listing accepted the Microsoft Store source agreement (`--accept-source-agreements`); installs then used the winget source only.
- B3 speed test (EXP-B3-SPEED-001) at the authors' settings: over 2 minutes per iteration because batch 128 overflows the 8 GB card into system memory. Stopped after 21 minutes. B3 needs a memory-reduced setup, to be decided and pre-registered.
- Batch 32 speed tests (EXP-B3-SPEED-002/003): bf16 0.61 s per iteration at 3.6 GB; float32 0.85 s at 5.1 GB. Both fit. One seed of 100,000 iterations: about 17 h (bf16) or 24 h (float32); matching the authors' sample count (400,000 iterations) would take about 68 h or 95 h. B3 schedule and precision to be chosen and pre-registered next.

## 2026-12-15: refocus on the research brief; full metric check (EXP-M001)
- Researcher restated the original brief and asked to stay aligned with it, check all evaluation metrics and aim for notable results.
- Wrote `research/scripts/full_metrics.py`; recomputed all metrics for 13 B1 runs from saved validation predictions (matches logged CER exactly) and ran paired writer-bootstrap tests.
- Result: strong augmentation (−0.20, p = 0.0006) and 240 epochs (−0.19, p = 0.0004) are both real and additive; best B1 on validation is 3.75% CER, 15.62% WER. Preprocessing: no detectable effect.
- Metric gaps against the brief recorded in the registry: no architecture comparison beyond B1, no confidence/abstention metrics, no entity metrics yet, no inference-speed measure.
- Test set not touched.

## 2026-12-15: test evaluation of the final B1 (EXP-B1-L1-T)
- Pre-registered in the registry, then approved by the researcher. Evaluated the three 240-epoch strong-augmentation seeds once each on the Aachen test set.
- Test CER 5.86% ± 0.03 (WER 21.15%), down from 6.63% for the control: −0.77 points, p < 0.0001, 114/161 writers better.
- Stage 4 gate (≤ about 5.6%) still not met: 1.24 points above 4.62% at the same 240-epoch schedule, so the remaining gap is not schedule length. Line preparation and split remain untested causes.
- No further B1 variants will go to test.

## 2026-12-15: confidence and abstention (EXP-C001)
- Pre-registered, then ran on the three final B1 seeds, validation only. Added `rxpipeline.eval.confidence` with 4 unit tests (all pass).
- Word level: abstaining on 21% of words cuts the error among accepted words from 14.8% to 5%; on 46%, to 2%. W-prod chosen as the Phase II word score by the pre-set rule (practically tied with W-charmin).
- Line level: the CTC sequence probability ranks errors far better than the common frame-average score (excess AURC 11.9 vs 26.3).
- Raw probabilities are overconfident (lines: predicted 0.63 exact vs 0.34 actual); thresholds transfer between writer halves only roughly. Calibration is the next step before any safety claim.

## 2026-12-16: calibration (EXP-C002)
- Pre-registered, then ran: temperature scaling and Platt scaling, fitted on one writer half, measured on the other, 3 seeds.
- Temperature (T ≈ 2.1, stable across seeds and halves) cuts held-out word ECE from 9.8% to 1.4% and line ECE from 29.5% to 6.6%. Adopted for Phase II by the pre-set rule.
- With calibrated probabilities, a label-free abstention threshold on new writers gives 5.05% realised word error at a 5% target (raw: 14.5%). At 2% it overshoots slightly (2.45%); strict targets need a margin.

## 2026-12-16: architecture comparison started (ARCH1, EXP-B3)
- Researcher approved starting the architecture comparison. Pre-registered the common protocol (ARCH1) and B3 with its departures: batch 32, bf16, learning rate unchanged, 100,000 iterations (a quarter of the authors' samples).
- Wrote `external/htrvt_patches/train_b3.py` (the authors' loop plus bf16, checkpoint/resume, our run files) and `run_b3.py`/`run_b3_seeds.bat` (skip finished, resume unfinished).
- Pilot EXP-B3-P1 passed after fixing a resume bug (RNG state loaded onto the GPU). 7.9% validation CER after 2,000 iterations.
- Seeds 1–3 started ~14:40 in a separate window launched through Explorer; about 13–14 h per seed.
- Next while B3 trains: prepare B2 (ConvNeXt fixes) and B4 (TrOCR stage-1) code and pre-registrations; GPU is busy, so they run after B3.

## 2026-12-16: B2 and B4 prepared (no GPU used; B3 training)
- B2: ConvNeXt-Tiny backbone (to stage 3, width stride 8) with B1's head, added to our pipeline as a model type; config identical to final B1 except the model and a 0.1× backbone learning rate. 19 tests; CPU smoke run with resume passed. ImageNet weights not downloaded yet.
- B4: re-downloaded TrOCR-base stage-1 at the pinned revision (hash identical; pickle file skipped). Model card states no licence. Wrote `rxpipeline.htr.trocr` (Adafactor, bf16, gradient checkpointing, accumulation, resume, test guard). Tokenizer round-trips every IAM label.
- Problem found and fixed: transformers 5 left TrOCR's sinusoidal position table on the meta device ("Cannot copy out of meta tensor"); the loader now rebuilds it and checks no tensor is left empty.
- Small fix: B2's logged learning rate showed the backbone group; the head's rate is now "lr" and the backbone's "lr_backbone".
- All 75 tests pass. Both pre-registered (EXP-B2, EXP-B4) with pilots to run on the GPU after B3.
- With approval, downloaded the ConvNeXt-Tiny ImageNet-1k weights (114 MB, torchvision hash check passed, SHA-256 recorded). B2's built backbone matches the file tensor for tensor. B2 now has everything it needs except GPU time.

## 2026-12-16: TrOCR leakage check and B4 amendment
- Read the TrOCR paper (HTML; the PDF could not be parsed) and the official README via a delegated reader.
- Stage-1 weights were pretrained on printed lines from web PDFs only, so IAM images cannot have leaked; IAM text (LOB corpus) appearing in web PDFs cannot be excluded: low risk, stated as a B4 limitation. Stage 2 (synthetic handwriting) is not in our weights, so B4 is not a reproduction of the paper's 3.42%.
- The README gives the IAM fine-tuning recipe. Before any B4 run, amended the plan (A1) to follow it where 8 GB allows: lr 2e-5 with inverse-sqrt schedule, weight decay 1e-4, effective batch 64, the paper's augmentation, early stopping; Adafactor kept (Adam does not fit); greedy primary, beam 10 also reported.
- 3 tests added; CPU smoke run with A1 passed.

## 2026-12-16: systematic search started; paper draft
- Wrote the search protocol (`08_systematic_search_protocol.md`) before searching. Attempt 1 failed partly (OpenAlex cursor paging needs a key; arXiv time-out; Semantic Scholar throttled), kept as `litsearch/2026-12-16-attempt1/`; fixed and re-running in full as attempt 2. No OpenAlex key requested (it asks for the user's email).
- Drafted `paper/draft.tex` (plain article class; venue not chosen): introduction, provisional related work, data, method with the CTC and confidence/calibration mathematics, protocol, results for B1 (validation, paired tests, test, error analysis, confidence, calibration), limitations, ethics. Every number from the registry with its experiment ID; 31 red TODO markers for unfinished parts and unverified citations. No LaTeX installed here, so not compiled; a structural check passed (braces, environments, references, citation keys, table columns).

## 2026-12-16: systematic search screened (research/09)
- Attempt 2 completed: 2,201 records retrieved (Semantic Scholar refused 5 of 6 queries), 1,682 unique; 206 passed titles; 165 included after abstracts. Decision scripts and TSVs in `litsearch/2026-12-16/`.
- Key findings: rejection for IAM text lines (HMM era) and HTR calibration (ICDAR 2024) already exist, so our IAM confidence/calibration results are replication-level; a 2026 code release (ocr-lasa-safety) measures a confusable wrong-drug rate on our two prescription datasets with training-loss methods and a manuscript in preparation.
- Gap verdicts: G1 and G2 partly addressed; G3, G4 and H1 (abstention-controlled wrong-drug substitution at equal coverage, unseen names) not found. Paper contribution narrowed to the prescription setting; TODOs added to the draft's contribution list.
- Must-read list (paywalled or no abstract) recorded; R0866 is the most important.
- Researcher: full texts of the paywalled papers not obtainable for now.

## 2026-12-16: IEEE-format paper
- Wrote `paper/ieee/main.tex` (IEEEtran conference) with `refs.bib` (40 references, all cited; metadata checked against OpenAlex records saved in `research/litsearch/refs_2026-12-16.json`, the five arXiv entries from Stage 1). Content: finished, test-evaluated B1 work only; B2–B4 omitted while they train.
- Figures from recorded results via `research/scripts/make_paper_figures.py` (EXP-FIG1): validation CER per epoch, risk–coverage, reliability diagram (held-out writer halves with the EXP-C002 temperatures; pooled 10-bin ECE 9.7% raw, 0.9% temperature). Pipeline diagram in TikZ; plots in pgfplots.
- Not compiled here (no LaTeX installed); structural check passed. Paper states the final 240-epoch choice was made outside the pre-set rule, and treats calibration findings as consistent with prior work.

## 2026-12-16: Phase 2 data preparation started (no training)
- Researcher asked to keep the study focused on reading prescriptions correctly and approved starting data preparation while Phase 1 training continues on the GPU.
- RxHandBD v3 `RxHandBD-Raw.zip`: Mendeley's download is behind a Cloudflare bot check, so the researcher downloaded it; found in Downloads (dated 2026-11-30), copied into the project, SHA-256 matches Mendeley's.
- Audit (EXP-A005/A005b): the "raw" images are also squares (512×512), squeezed horizontally; labels and split identical to our copy; very few duplicates; half the test labels unseen in train. Cropping to ink helps CTC feasibility only partly (1,027 → 644 infeasible at stride 8).
- Drug-name list (Mendeley zhtvkny53n, CC BY 4.0) downloaded by the researcher; hash verified. EXP-A006: covers all Doctor's BD names with correct generics, but only about 60% of RxHandBD word labels; forcing readings onto the list would be wrong for about 40% of RxHandBD words.
- Researcher decided the prescription test set will be freshly collected. Drafted `research/10_fresh_test_collection_protocol.md` (scripted prescriptions by consenting doctors recommended first; at least 30 doctors with pseudonyms, about 1,200 medicine words with planned seen, unseen and out-of-lexicon names and look-alike pairs; aspect-preserving crops; two annotators plus pharmacist adjudication; frozen and hashed before any model sees it) and a label template. Nothing collected yet.
- Researcher: the participating doctors will practise in India. Protocol updated (section 3): the fresh test measures transfer from Bangladeshi training data to Indian handwriting; most Indian brands will be unseen; an Indian lexicon is needed. Candidate: NRCeS Common Drug Codes for India, Flat Files Package (release 15 Dec 2026); its License.txt must be read after download before use.
- CDCI Flat Files Package downloaded by the researcher (NRCeS CAPTCHA looped at first; resolved on their side or browser). License.txt read: CC BY 4.0, redistribution only within India, SNOMED CT content under its affiliate licence. Files kept out of git. EXP-A007: 72,784 Indian product names; only about 10% of Bangladeshi brands and 135 of 1,277 RxHandBD training labels occur in it, so an Indian test set will be mostly unseen vocabulary.
- Researcher decided to collect Indian training data too. Protocol section 4a: at least 60 training, 10 validation and 30 test doctors, assigned by seeded draw before collection; training and validation doctors write their own habitual medicine lists, test doctors write seeded scripts generated after training labels exist; Bangladeshi data stays for pretraining. Roadmap Stage 6 updated.
- Researcher states the collection is **already approved by an ethics committee**; committee name, reference and date to be recorded (asked).
- Field materials prepared: `research/collection/doctor_allocation.csv` (100 codes; 60 train, 10 val, 30 test; seed 20261216; SHA-256 `0bce0c97…a2f5`; drawn once by `research/scripts/make_doctor_allocation.py`, which refuses to redraw), `research/collection/field_materials.html` (researcher instructions, participant information sheet, consent form, writing sheet, session log; printable A4) and `research/collection/collection_log.csv`. Test-group doctors consent when recruited but write in a later visit, after training and validation sheets are labelled.
- Researcher has no time for field collection now; collection paused at the prepared stage (materials ready, ethics reference not yet recorded). Focus moved back to model accuracy: pre-registered EXP-ENS1 (seed ensemble) and EXP-LM1 (character language model in beam search), both without new training and validation-only.
- EXP-ENS1 and EXP-LM1 done (validation): 3-seed ensemble 3.19% CER (from 3.71–3.78%), character LM gains 0.16–0.47 points on held-out writer halves; both adopted by their pre-set rules. Final decoder fixed on validation: ensemble + 6-gram char LM, α 0.1, β 0.5. Beam search without LM is worse than greedy on the ensemble; verified the search is correct (beam outputs always more probable), so the effect comes from probability averaging. Test set not touched; one test evaluation of the final decoder awaits approval.
- Repository: git installed; commits now authored as Yash Srivastava; seven topic commits pushed (80a565e..ce74e4b). A history rewrite to remove AI co-author lines was prepared (backup branch and bundle made) but found nothing to change: every commit on `main` is already free of such lines. The 30 commits that carry them are leftovers of an earlier rewrite, reachable on GitHub only by exact commit ID and not part of the branch history. No commit IDs changed.
- Researcher cancelled B2 (ConvNeXt) and B4 (TrOCR); neither had been run. Architecture comparison is now B1 vs B3. Registry entries marked cancelled; roadmap Stage 5 updated.
- Open for Phase 2: width-rescale factor or model stride for square word crops; a fresh held-out test set (the official test was inspected by EXP-000); label review by a pharmacist or clinician (still unanswered). Until R0866 is read, the paper treats HTR calibration and temperature scaling as prior work and claims nothing new about them.
- Researcher: focus on B1 and B3, finish B3 quickly, test both, choose the better, start the paper. Pre-registered EXP-DEC1-T, B3 amendment A2 (4 loader processes, speed only) and ARCH-SEL (choice on validation, B3 gets the same ensemble + LM treatment, test reported once and does not change the choice).
- EXP-DEC1-T (test, once): final B1 system (3-seed ensemble + character 6-gram LM) 4.53% CER, 15.97% WER, from 5.86% / 21.15% single-model; -1.33 points, p < 0.0001, 157/161 writers better.
- `b3_cache_logprobs.py` written and checked on the pilot run (greedy decode of the cache equals its saved predictions; dropping HTR-VT's unused output columns changed no frame).
- B3-GATE1 added at the researcher's request: seeds 2-3 of B3 run only if seed 1 ends below 3.60% validation CER; otherwise B1 is kept and B3 reported as one seed. Implemented in run_b3.py and dry-run on current metrics (3.88%, would stop).
- B3 resumed with 4 loader processes at iteration 44,001: 0.41 s/iteration (from 0.60-0.62). Seed 1 expected about 06:00 on 2026-12-17; if B3-GATE1 passes, seeds 2-3 by about 06:00 on 2026-12-18.

## 2026-12-17
- B3 seed 1 stopped at 03:21 (Windows Update restart) at iteration 76,100; resumed at 14:00 from the 76,000 checkpoint. Best validation CER 3.56% (below the B3-GATE1 bar of 3.60%). New estimates: seed 1 about 17:00 on 2026-12-17, seeds 2-3 about 18:00 on 2026-12-18.
- B3 seed 1 finished: best validation CER 3.52% at iteration 81,000 (B1 single seeds 3.71-3.78%). B3-GATE1 passed; seed 2 started about 16:55. Seeds 2-3 expected about 18:00 on 2026-12-18.

## 2026-12-19
- B3 seeds 2-3 finished (3.51%, 3.64% validation). ARCH-SEL on validation: B3 full system 2.86% vs B1 2.90%, under the 0.10 margin, so B1 kept (recorded before testing).
- EXP-B3-T (test, once): B3 ensemble + LM 4.18% CER, 14.58% WER vs B1 final 4.53% / 15.97%; paired -0.35 points, p = 0.017, 86/161 writers. B3 singles 5.28-5.40% vs B1 5.83-5.88%. Decision on which model goes to Phase 2 put to the researcher.
- Researcher chose B3 for Phase 2 (option 3), after seeing EXP-B3-T; recorded in the registry as an override of ARCH-SEL to be disclosed in the paper.
- EXP-C001-B3/C002-B3: B3 words far less overconfident than B1 (ECE 5.0 vs 9.8%), temperature not adopted, Platt 2.8%; B3 line L-ctc underconfident and ranks worse than L-charmin (reverse of B1). Paper updated: transformer method, architecture comparison with the post-test choice disclosed, confidence results for the transformer.
