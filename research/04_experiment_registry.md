# Experiment registry

Every run gets an ID, including failed ones. Entries are appended, never rewritten.

## EXP-000: existing ConvNeXt-BiLSTM-CTC (retrospective)
Trained before this log existed; evaluated 2026-12-01.

| Item | Value |
|---|---|
| Data | RxHandBD + Doctor's BD, `manifest.jsonl`; train 6,920 / val 1,202 / test 1,862 |
| Model | ImageNet ConvNeXt-Tiny to stage 3 (stride 16), 2-layer BiLSTM (256), CTC, greedy |
| Settings | From saved PyCharm configuration: H160, W1280, batch 32, AdamW 1e-4, 120 epochs. Whether they held for the whole run is **unrecorded** |
| Augmentation | autocontrast with probability 0.3 |
| Training/validation loss history | **not saved** |
| Hardware | PyTorch build installed at audit time is CPU-only; hardware actually used is unrecorded |
| Checkpoint | `experiments/stage2_word_recognition/checkpoints/best.pt`, epoch 108 (not in git) |

| Subset | CER | WER | Exact |
|---|---|---|---|
| Validation, all | 0.1650 | 0.4014 | – |
| Test, all (1,862) | 0.3365 | 0.6640 | 35.8% |
| Test, RxHandBD (1,115) | 0.4917 | – | 6.9% |
| Test, Doctor's BD (747) | 0.0959 | – | 78.8% |

Single seed, no intervals. Test set has been inspected, so treat as exploratory only.

### Failed or misleading runs
- **EXP-000a:** same checkpoint at script defaults H64 / W512: val CER 0.5178, test 0.6457. Cause: evaluation size differed from training.
- **EXP-000b:** validation subset (every 4th sample), CER by size: 48 → 0.7226; 64 → 0.5183; 96 → 0.2681; 128 → 0.1961. At 64, batch size 1 gave 0.5558 versus 0.5183 at 32: padding changes predictions.

## EXP-B1-001: first full B1 baseline (started 2026-12-02)
Recorded before the run, so the plan cannot drift to fit the result.

| Item | Setting |
|---|---|
| Question | How well does B1 generalise to unseen writers on IAM (Aachen split) with a plain 100-epoch schedule? |
| Command | `python -m rxpipeline.htr.train --config configs/htr/b1_iam.toml --exp_id EXP-B1-001 --set train.save_every=25` |
| Data | Aachen train 6,482 / validation 976 lines; XML labels; no preprocessing options; height 64, width cap 1,600 |
| Model | B1, 7.32 M parameters, 3-layer BiLSTM (256), CTC shortcut weight 0.1, dropout 0.2 |
| Optimisation | AdamW, learning rate 1e-3 and weight decay 5e-5; steps down by 10× at epochs 50 and 75; batch 16; gradient clip 5; no mixed precision |
| Augmentation | Rotation ±1°, shear ±0.3, vertical scale 0.9–1.1, brightness, contrast, gamma, stroke thickness (probability 0.5) |
| Reproducibility | Seed 1; deterministic mode; CTC loss on the CPU |
| Selection | Best epoch by validation CER only |
| Expected | Not a target. For orientation, compact CTC models in the literature reach about 4.6–4.7% test CER with longer schedules; a 100-epoch run may fall short, and a shortfall is a finding, not a failure |
| Test set | Not touched by this run; evaluated once, afterwards, with explicit confirmation |
| Single seed | One run is not enough for a comparison claim; seed spread comes in Stage 5 |

### Result (validation set only; finished 2026-12-02)
- **Best epoch 94:** CER **4.04%**, WER **17.03%**, exact lines **31.9%** (976 lines). Final epoch 100: CER 4.09%, WER 17.28%. Training loss fell from 3.19 to 0.043 while validation loss stayed at 0.24–0.25 after epoch 25, so the model fits the training writers much better than new ones; CER kept improving slowly, mainly after each learning-rate drop (epoch 50: 4.96%, epoch 60: 4.26%, epoch 75: 4.15%).
- **Interruption:** the process was killed from outside after epoch 18 (no error in the log). Resumed from `last.pt` at epoch 19 with the same settings; resume exactness had been tested (EXP-S3-006/007). `summary.json` reports 6,007 s for the resumed part only (epochs 19–100, mean 74 s per epoch).
- **Cannot compare with published figures yet:** those are test-set results; this is validation, and no test evaluation has been run.
- Files: `research/results/EXP-B1-001/` (config, environment, metrics, validation predictions), checkpoints and console log in `runs/EXP-B1-001/` (not in git).

### EXP-B1-001-A1: error analysis on validation (`error_analysis.py`)
| Measure | Value |
|---|---|
| Edits (substitutions / deletions / insertions) | 1,641 = 69.7% / 17.7% / 12.6% |
| CER 95% interval, resampling the 56 writers | 3.27% – 5.06% |
| Per-writer CER (min / median / max) | 0.3% / 4.0% / 12.8% |
| CER ignoring case | 3.91% (case-only substitutions are 51 of 1,641 edits) |
| Space errors (deleted + inserted + substituted) | 141 edits (8.6%) |
| Punctuation errors | 151 edits (9.2%); apostrophe for quotation mark 15 times |
| Most frequent letter confusions | a→o 48, r→s 29, e→o 27, v→r 26, u→n 26, e→i 25, o→a 24 |
| CER by reference length | up to 20 characters 6.8% (43 lines); 21–35: 4.5%; 36–50: 4.0%; over 50: 3.9% |
| Lines with exactly 1 / 2 / 5 or more edits | 266 / 164 / 87 of 976 |

Reading: most errors are genuine look-alike letter confusions (a/o, r/s, e/o, u/n), not formatting. Long lines are not harder, so the earlier concern about length does not apply to B1. Writers matter: the worst writers (611, 544, 182) have CER of 10–13%.

### EXP-B1-001-A2: errors by IAM segmentation flag (`error_by_segmentation.py`)
| Flag | Lines | CER | Exact lines |
|---|---|---|---|
| ok | 840 | 3.75% | 34.1% |
| err | 136 | 5.71% | 18.4% |

The 14% of lines flagged `err` produce 20% of all edits, and 10 of the 40 worst lines are `err` lines. Some of the worst lines (for example `m04-000-01`, `m04-164-05`) show the model reading words the label does not contain, which suggests the image crop and the label disagree. This is label or segmentation noise to be reviewed, not a model failure; I have not yet looked at those images, so it is a hypothesis.

## Stage 3 experiments (2026-12-02)
Code in `src/rxpipeline/htr/`; design and reasoning in [06_baseline_design.md](06_baseline_design.md). Outputs in `research/results/<ID>/` (config, environment, per-epoch metrics, summary, validation predictions); checkpoints stay in `runs/<ID>/` (not in git). All runs: environment `doctors-gpu`, seed 1 unless stated.

| ID | Purpose | Config | Result |
|---|---|---|---|
| EXP-A003 | Compare `lines.txt` and XML labels | script `verify_iam_labels.py` | 8,891 of 13,353 lines differ as text; recorded as first run |
| EXP-A003b | Same, ignoring spacing and quote encoding | same script, extended | **0 differences**; writers and segmentation flags agree; 929 XML lines use an escaped quote; 8,527 `lines.txt` lines have a space before punctuation. Only 3 test lines repeat a training sentence exactly |
| EXP-A004 | Measure preprocessing options (600 train lines, seed 0) | `preprocess_report.py` | Background median 254.3 (mean); Otsu threshold 173 (mean); skew estimates median 0°, 5th to 95th percentile −0.5° to 0.5°; black-pixel fraction none 0.066, stretch 0.083, median 0.065, binarize 0.092, deskew 0.065 |
| EXP-S3-001 | Memorise 100 lines | `b1_overfit100.toml`, CTC on GPU, no augmentation, 120 epochs | CER 0.00023, WER 0.0013, 99% exact; 161 s. Gate passed |
| EXP-S3-002 | Repeat of 001, same seed | same | **0 of 120 epochs identical**; first difference at epoch 1; max train-loss difference 0.19; final CER equal (0.00023) but weights differ. Cause: GPU CTC backward is non-deterministic (PyTorch warned). Failed repeatability |
| EXP-S3-003 | Memorise 100 lines, CTC on CPU | `ctc_on_cpu = true` | CER 0.00023, 99% exact; 152.6 s |
| EXP-S3-004 | Repeat of 003 | same | **120 of 120 epochs identical**; identical best checkpoint hash. Gate passed |
| EXP-S3-005 | Pilot, full training set, 3 epochs | `b1_iam.toml`, `epochs = 3`, augmentation on | Validation CER 0.488 / 0.271 / 0.254 (epochs 1 / 2 / 3), WER 0.688 after epoch 3; 62 s per epoch. Schedule artefact: learning rate dropped to 1e-4 then 1e-5 inside 3 epochs. Not a performance result |
| EXP-S3-006 | Reference for resume test | overfit config, augmentation on, 4 epochs | – |
| EXP-S3-007 | Stop after 2 epochs, resume to 4 | same, `--resume` | Identical to 006 in all logged fields. Gate passed. (A first draft of the resume code failed on GPU because generator states were reloaded onto the GPU; fixed before this run.) |

Test-split evaluation: none performed. No new results on the Aachen test set exist yet.

## EXP-E001: GPU environment check (2026-12-02)
Environment `doctors-gpu` (see research log). Same command and settings as EXP-000 on validation, at 160 / 1280:
CER 0.1650, WER 0.4014, identical to the CPU result to four decimals. Single run; shows the GPU environment loads the old checkpoint correctly, not that training is reproducible.

## EXP-A002: IAM exploratory analysis (2026-12-02)
Command: `python -I research/scripts/eda_iam.py --iam data/raw/iam --out research/results/EXP-A002 --splits_out research/splits`
Outputs: `research/results/EXP-A002/report.json`; split line IDs in `research/splits/` (Aachen and official).
No training. Python 3.14.0, standard library only.

Aachen splits, per line:

| | Train | Validation | Test |
|---|---|---|---|
| Characters per line, median (5th–95th) | 43 (26–60) | 43 (23–59) | 43 (25–59) |
| Words per line, median | 8 | 9 | 9 |
| Image width px, median | 1,754 | 1,746 | 1,770 |
| Image height px, median (5th–95th) | 119 (75–183) | 115 (71–163) | 128 (78–191) |
| Width / height, median | 14.3 | 15.1 | 13.4 |

Character set: 79 symbols in train; every test character appears in train; six characters occur fewer than 20 times (`Z`, `*`, `Q`, `X`, `/`, `+`).
Test words absent from the train vocabulary: **15.5%**. Plain CTC without a language model must spell these from characters alone.

CTC feasibility (lines whose own scaled width gives too few time steps, train / validation / test; train = 6,482 lines):

| Height, stride | Train | Validation | Test |
|---|---|---|---|
| 64, 16 | **1,171** | 133 | 545 |
| 96, 16 | 50 | 1 | 49 |
| 128, 16 | 3 | 0 | 6 |
| 64, 8 | 3 | 0 | 6 |
| any height, 4 | 0 | 0 | 0 |

At height 128 a typical line is about 1,800 px wide: 5,693 of 6,482 train lines exceed a 1,280 px cap, so a width cap would squash most lines.

Consequences for Stage 3 design: (1) height 64 with stride 16 is unsuitable for lines; (2) the width cap and image height must be chosen together; (3) the 787 `err` train lines need a decision (keep for fidelity to published numbers, check separately).
Not yet done: label noise review, ink and noise statistics, skew estimates, per-writer line counts.

## EXP-A001: dataset audit (2026-12-02)
Command: `python research/scripts/audit_word_data.py --out research/results/EXP-A001`
Output: `research/results/EXP-A001/report.json`. Summary in the dataset register.

Observation to test (not yet shown to be the cause): RxHandBD's square crops give few time steps, which may explain part of its weak score. Planned EXP-001: rerun with the aspect-preserving original if it exists, same split and settings.

## EXP-B1-001-T: single test evaluation (2026-12-02)
Run once, after training and validation analysis, with nothing changed: `python -m rxpipeline.htr.evaluate --run runs/EXP-B1-001 --split test --confirm_final` (best.pt, epoch 94, Aachen test, 2,915 lines). Logged in `test_evaluations.jsonl`; predictions in `research/results/EXP-B1-001/`.

| Measure | Validation | Test |
|---|---|---|
| CER | 4.04% | **6.63%** (95% interval over writers 5.59%–7.81%) |
| WER | 17.03% | 23.83% |
| Exact lines | 31.9% | 25.0% |

Descriptive analysis (`EXP-B1-001-T1`, no decisions taken from it): edits 67.5% substitutions / 21.8% deletions / 10.7% insertions; per-writer CER median 5.1%, max 49.3% (writer 618; then 545 at 32%, 561 at 26%); CER by length: up to 20 chars 9.1%, 21–35 6.9%, 36–50 5.9%, over 50 8.3%; ignoring case 6.38%; top confusions a→o 196, o→a 138, r→s 107, s→r 97, u→n 91, t→l 90.

**Stage 4 gate: not met.** The gate asks for test CER within about 1 point of 4.62%; ours is about 2.0 points above. Single seed, 100-epoch schedule, own line preparation (height 64, no word-box crops). Possible reasons, **untested**: shorter schedule than published work; the test set has a few very hard writers (618 at 49% CER) and the validation set has none that bad, so validation was optimistic; the earlier test-width feasibility finding (more wide lines in test); no language model. None of these is claimed as the cause. Test results are not used to choose anything; further changes are judged on validation only, and this test result is now spent for B1 as configured.

## EXP-B1-001-R1: manual review of the 6 worst validation lines (2026-12-02)
Validation only; images viewed by one reviewer (not a clinician or second annotator; no agreement measured). IAM images are not copied into the repository (licence).

| Line | What the image shows | Verdict |
|---|---|---|
| m04-000-01 | Line ends with "itself"; the label omits it | **Label/segmentation error**: model read it correctly |
| m04-000-02 | Line starts "into orbit"; the label starts "itself into orbit" | **Label error** (the word belongs to the previous line) |
| m04-164-05 | "It simply said"; the label has "It said" | **Label error**: model read "simply" correctly |
| m04-007-07 | A word is scribbled out before "Miss"; label skips it | Ambiguous: crossed-out text, model outputs garbage |
| m02-083-11 | Underline running through the text, "O.G.O." | Genuine model error |
| m01-090-04 | Fast cursive ("firsts-of-June") | Genuine model error |

Reading: 3 of the 6 worst lines are wrong labels where the model was right, 1 is ambiguous, 2 are genuine failures. So the top of the error list overstates model error. This is a sample of the worst lines, not an estimate of the noise rate across the dataset. Labels are **not** corrected: published results use the official labels, so we keep them for comparability and report this as a limit on any CER (the true error is somewhat lower than measured). Estimating the noise rate would need a random sample of lines (not done). Writer 618 (test) was deliberately not examined, to keep the test set out of diagnosis.

## EXP-B1-002 and EXP-B1-003: seed repeats of B1 (started 2026-12-02)
Recorded before the runs. Identical to EXP-B1-001 except the seed (2 and 3). Question: how much does validation CER vary across seeds? Run one after the other on the GPU. Selection by validation CER only; test set not touched. Any interruption and resume will be noted here.
Command: `python -m rxpipeline.htr.train --config configs/htr/b1_iam.toml --exp_id EXP-B1-00N --set train.save_every=25 --set train.seed=N` (key location checked in the config before launch).

### Result of the seed repeats (validation only; finished 2026-12-02)
| Run | Seed | Best epoch CER | WER | Exact lines |
|---|---|---|---|---|
| EXP-B1-001 | 1 | 4.04% | 17.03% | 31.9% |
| EXP-B1-002 | 2 | 4.23% | 17.62% | 31.0% |
| EXP-B1-003 | 3 | 4.14% | 17.11% | 33.1% |
| Mean ± sample SD | | **4.14% ± 0.10** | 17.25% ± 0.31 | 32.0% ± 1.1 |

Three seeds are few, so the SD is itself uncertain; it shows the seed effect is about 0.1 CER points, much smaller than the writer-resampling interval (about ±0.9) and than the validation-to-test gap. Differences between model variants below roughly 0.2 points should not be called real without more seeds. No interruptions in 002 and 003. Test set untouched for these runs.

## ABL-AUG1: stronger augmentation, 3 seeds (started 2026-12-02)
Recorded before the runs.

| Item | Setting |
|---|---|
| Question | Does stronger augmentation lower validation CER, given training loss 0.04 vs validation 0.24 (overfitting)? |
| Control | EXP-B1-001/002/003 (seeds 1–3): CER 4.04 / 4.23 / 4.14%, mean 4.14% ± 0.10 |
| Change | Only `[augment]`, in `configs/htr/b1_iam_augstrong.toml`: p 0.5→0.8, rotation ±1°→±2°, shear ±0.3→±0.5, vertical scale 0.9–1.1→0.8–1.2, brightness ±0.15→±0.2, contrast 0.8–1.2→0.7–1.3, gamma 0.8–1.2→0.7–1.3, morphology probability 0.25→0.3 |
| Runs | EXP-B1-A1-S1, -S2, -S3 (seeds 1–3), same 100-epoch schedule, one after another |
| Metric | Best validation CER; compare means with the seed SD (0.10) |
| Decision rule (set now) | Call it an improvement only if the 3-seed mean is lower than the control by more than 0.2 points and no seed is worse than the control's worst (4.23%). Otherwise report no demonstrated effect |
| Known confounds | Several knobs change together, so a result cannot say which one matters; stronger augmentation may need a longer schedule than 100 epochs, so a null result is not proof it cannot help |
| Test set | Not touched |

### ABL-AUG1 launch problem (2026-12-02)
My first launch used a config whose augmentation edit had silently failed (wrong Python for the edit script), so two runs started with the **unchanged** augmentation. I stopped them after about 1–2 epochs, moved their files to `runs/VOID/` and `research/results/VOID-EXP-B1-A1-S{1,2}-wrong-config/` (kept, not deleted; not results), fixed the config and relaunched under the same IDs. The relaunched run's saved `config.json` shows the strong settings (checked before continuing). Seeds 1–3 run one after another.

## Corrections after checking the benchmark (2026-12-03)
The Retsinas et al. paper reports 4.62 / 15.89 on the **test** set after **240 epochs** (not 800), partition inherited from Puigcerver 2017. Details and other checks: [07_issues_and_impact.md](07_issues_and_impact.md). Batch-size sensitivity (EXP-B1-001-S1) and CTC feasibility (EXP-B1-001-F1) are recorded there.

### ABL-AUG1 result (validation only; finished 2026-12-03)
| Seed | Control best CER (epoch) | Stronger augmentation best CER (epoch) | Difference |
|---|---|---|---|
| 1 | 4.04% (94) | 3.94% (98) | −0.10 |
| 2 | 4.23% (86) | 3.94% (98) | −0.29 |
| 3 | 4.14% (92) | 3.92% (88) | −0.22 |
| Mean ± SD | 4.13% ± 0.10 | **3.93% ± 0.01** | **−0.20** |

Other measures, mean of three seeds: WER 17.25% → 16.48%; exact lines 32.0% → 32.5%. Training loss at the end stays clearly higher with stronger augmentation (less memorisation); validation loss 0.205 vs 0.243.

**Verdict by the pre-set rule:** met, but only just. The mean gain is 0.201 points against a threshold of "more than 0.2", and no strong-augmentation seed is worse than 4.23%. All three paired differences are in the same direction, and the worst strong run (3.94%) beats the best control run (4.04%). Read this as a modest, consistent gain of about 0.2 CER points (0.8 WER points), not a large one. Limits: three seeds, validation set only, several settings changed together (which one matters is unknown), no test evaluation of the new configuration yet.
Decision: `b1_iam_augstrong.toml` becomes the default for later runs. Files: `research/results/EXP-B1-A1-S{1,2,3}/`.

## ABL-SCHED1: 240-epoch schedule (planned 2026-12-03, before running)
| Item | Setting |
|---|---|
| Question | How much of the gap to the published 4.62% test CER is schedule length? The paper trains 240 epochs; we used 100 |
| Config | `configs/htr/b1_iam_augstrong_240.toml`: identical to ABL-AUG1's strong config except `epochs = 240` (learning-rate steps at epochs 120 and 180, the same positions as the paper) |
| Runs | EXP-B1-L1-S1, -S2, -S3 (seeds 1–3), one after another, about 5 hours each |
| Comparison | ABL-AUG1 (100 epochs, 3.93% ± 0.01 validation CER) |
| Decision rule (set now) | A longer schedule counts as better only if the 3-seed mean beats 3.93% by more than 0.2 points; otherwise 100 epochs stays the default for later ablations |
| Test set | Not touched |

### ABL-SCHED1 interruption (2026-12-03)
The computer shut down unexpectedly during seed 1 (Windows events 41 and 6008: rebooted without a clean shutdown, back at 15:13; cause unknown). The last completed epoch was 205 of 240. Resumed from `last.pt` with `--resume` (a copy of that file kept as `last_before_resume_epoch205.pt`); seeds 2 and 3 queued after it. Resume exactness was tested earlier (EXP-S3-006/007).

### ABL-SCHED1 second interruption (2026-12-03)
Seed 1 stopped again after epoch 232 (last log write 15:48). No reboot or error was found; the likely cause is that the background process ended with the assistant's session, but this is not proven. Resumed at epoch 233 at 18:00 from `last.pt` (copy kept), now run by `runs/run_l1.sh` in a visible terminal tab; the script skips finished seeds and resumes unfinished ones.

### ABL-SCHED1 third interruption (2026-12-04)
Seeds 1 and 2 had finished all 240 epochs. Seed 3 stopped after epoch 125 because the computer was powered off at 01:57 (Windows event 1074: power off initiated through Explorer in the logged-in session). Resumed at epoch 126 at 02:18 from `last.pt` (copy kept) with `runs/run_l1.sh`. The decision rule is unchanged.

### ABL-SCHED1 result (validation only; all runs finished 2026-12-04)
| Seed | 100 epochs best CER (epoch) | 240 epochs best CER (epoch) | Difference |
|---|---|---|---|
| 1 | 3.94% (98) | 3.71% (232) | −0.22 |
| 2 | 3.94% (98) | 3.78% (210) | −0.16 |
| 3 | 3.92% (88) | 3.75% (195) | −0.17 |
| Mean ± SD | 3.93% ± 0.01 | **3.75% ± 0.03** | **−0.19** |

Other measures, mean of three seeds: WER 16.48% → 15.62%; exact lines 32.5% → 34.0%. Last-epoch CER (no best-epoch selection), mean of three: 3.97% → 3.78%. Training time per seed about 2.1 h → 5.0 h.

**Verdict by the pre-set rule: not met.** The mean gain is 0.186 points; the rule required more than 0.2. **100 epochs stays the default** for later ablations. The threshold was not changed after seeing the results. All three seeds improved and every 240-epoch run beats every 100-epoch run, so there is evidence of a small real gain; it is below the size set in advance as worth 2.4 times the training cost. Limits: three seeds, validation set only, and a longer run offers more epochs to pick the best from. The 240-epoch models were not evaluated on test, so how much of the test gap to 4.62% the schedule explains is **not measured**; a 0.19-point validation gain suggests it is a small part, assuming it carries over to test (unverified). All three runs used `b1_iam_augstrong_240.toml`; seed 1 was resumed twice and seed 3 once. Files: `research/results/EXP-B1-L1-S{1,2,3}/`.

## ABL-PRE1: preprocessing screen (planned 2026-12-05, before running)
| Item | Setting |
|---|---|
| Question | Does any single preprocessing operation lower validation CER on IAM lines? |
| Arms | `stretch`, `median`, `binarize`, `deskew`, each alone, applied to training and validation images |
| Configs | `configs/htr/b1_iam_pre_<op>.toml`: identical to `b1_iam_augstrong.toml` except `data.ops`; 100 epochs |
| Runs | EXP-B1-P1-{STRETCH,MEDIAN,BINARIZE,DESKEW}-S1, seed 1, one after another with `research/scripts/run_abl_pre1.sh`, about 2.1 h each |
| Control | EXP-B1-A1-S1 (same seed and settings, no preprocessing): 3.94%. Source files are byte-identical to those of the control run (EXP-B1-P1-V1) |
| Screen rule (set now) | An operation gets seeds 2 and 3 only if its seed-1 best validation CER is at least 0.10 points below 3.94% |
| Adoption rule (set now) | A promoted operation becomes a default only if its three-seed mean beats 3.93% by more than 0.2 points |
| Prior expectation | EXP-A004 found skew within ±0.5° for 90% of sampled lines and clean backgrounds, so little or no gain is expected |
| Departure from the Stage 5 gate | The gate asks for three seeds per arm. Arms that fail the screen have one seed only: they are reported as "not promoted", not as shown to have no effect. Chosen to save about 17 GPU hours |
| Limits | One seed in the screen; four comparisons against one control run; operations are not combined |
| Test set | Not touched |

Pre-launch check EXP-B1-P1-V1 (validation images): every config differs from the control only in `data.ops`; lines changed: stretch 976, median 976, binarize 976, deskew 274 of 976; image sizes unchanged. Files: `research/results/EXP-B1-P1-V1/`.

### ABL-PRE1 result (2026-12-06, screen finished)
| Arm (seed 1) | Best validation CER (epoch) | Gain over control 3.94% | WER | Exact lines | Screen (needs 0.10) |
|---|---|---|---|---|---|
| control EXP-B1-A1-S1 | 3.94% (98) | - | 16.50% | 31.8% | - |
| stretch | 3.90% (95) | 0.03 | 16.67% | 32.9% | not promoted |
| median | 3.91% (96) | 0.03 | 16.58% | 33.2% | not promoted |
| binarize | 3.99% (71) | -0.06 (worse) | 17.04% | 31.8% | not promoted |
| deskew | 3.93% (90) | 0.01 | 16.40% | 34.2% | not promoted |

Verdict: no operation reached the 0.10 margin, so no extra seeds were run and `ops = []` stays the default. Single seed per arm: "not promoted", not "no effect". Test set not touched. Runs: `EXP-B1-P1-{STRETCH,MEDIAN,BINARIZE,DESKEW}-S1`, results in `research/results/`.

### ABL-PRE1 interruption (2026-12-05)
The binarize run stopped after epoch 82 (last write 23:03:56). Windows application events show the Claude desktop app being updated at 23:04:06 (its service stopped and restarted), which closes the app's terminal tabs. Resumed at epoch 83 on 2026-12-06 at 01:19 from `last.pt` (copy kept).

### Correction to the ABL-SCHED1 second interruption
The same signature is present at 2026-12-03 15:48:33 (Claude desktop app service stopped for an update; `bash.exe` reported hung and closed), matching the stop after epoch 232. This replaces the earlier unproven explanation.

## EXT-DL1: external code and weights for B3 and B4 (2026-12-06)
Downloaded with the researcher's explicit approval. Stored outside the repository (not committed): `C:\Users\yash\external\`.

| Item | Source | Version | Licence | Notes |
|---|---|---|---|---|
| B3 code, HTR-VT | https://github.com/Intellindust-AI-Lab/HTR-VT (authors' repository; the paper links the older address YutingLi0606/HTR-VT) | commit `649ce7feca3ba55787498b0e1f4c48a38d403e07`, 7.9 MB | Apache-2.0 (LICENSE.txt in repo) | Not run yet. Code read and checked against the paper's split before use. |
| B4 weights, TrOCR base **stage 1** | https://huggingface.co/microsoft/trocr-base-stage1 (revision `59270604e602d5094b8d344298053f9fd3979dcf`) | `model.safetensors` 1.54 GB, SHA-256 `881612edf38f0bd647f22e22fced77a71f379219ed9043ad121ab0b1e5f762f9` | Licence not yet read from the model card; check before any redistribution | Loads on the GPU environment (384.9 M parameters). |
| Python packages | pip: transformers 5.26.0, huggingface_hub 2.6.0, safetensors 0.8.0, tokenizers 0.23.3 | | | Added to the GPU environment; list updated in `data_manifests/env_gpu_requirements.txt`. torch unchanged (2.14.1+cu130). |

Choice of stage-1 weights: the published `trocr-*-handwritten` checkpoints were already fine-tuned on IAM, so they would leak IAM training information into a comparison on IAM. Stage 1 was pretrained on other data. Whether stage 1 saw IAM test lines still has to be checked against the TrOCR paper before B4 results are reported. B4 stays a separate "pretrained" track. No training was run and no test data touched.
