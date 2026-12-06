# Research log

## 2026-12-01
- Code review; evaluated EXP-000 and variants.
- Fixed: image size saved in new checkpoints; resumed runs no longer overwrite a better `best.pt`.
- Code placed in a private GitHub repository.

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
- The stops of 2026-12-03 15:48 and 2026-12-05 23:04 both coincide with Claude desktop app updates, which close its terminal tabs. Long runs are safer in a terminal outside the app.

## 2026-12-06: external downloads for B3 and B4 (EXT-DL1)
- With approval: HTR-VT authors' code (Apache-2.0, pinned commit) and TrOCR base stage-1 weights (1.54 GB), outside the repo; transformers added to the GPU environment. Stage-1 chosen so IAM-fine-tuned weights do not leak. Nothing trained yet. Next: read the HTR-VT code against our split, then write pre-registered B3 and B4 configs.

## 2026-12-06: B3 (HTR-VT) preparation
- Added `research/scripts/prepare_htrvt_data.py`: builds HTR-VT's input folder (`data/processed/htrvt_iam`, not committed) from our Aachen train and validation lists and XML labels, so B3 and B1 see identical lines. No test list written.
- Installed timm, scikit-image, tensorboard, scipy, opencv-python-headless in the GPU environment. `editdistance` cannot be built on Python 3.14, so a pure-Python stand-in lives outside the repo (`C:\Users\yash\external\shims\editdistance.py`).
- HTR-VT's own settings: 53.5 M parameters, 512x64 input, batch 128, 100,000 iterations with SAM. A 41-iteration speed test was started twice and cut off by session ends; speed not measured yet. B3 not started; not yet pre-registered.
