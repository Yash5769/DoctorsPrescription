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
The binarize run stopped after epoch 82 (last write 23:03:56). Windows application events show the desktop application hosting the training terminal being updated at 23:04:06 (its service stopped and restarted), which closes that application's terminal tabs. Resumed at epoch 83 on 2026-12-06 at 01:19 from `last.pt` (copy kept).

### Correction to the ABL-SCHED1 second interruption
The same signature is present at 2026-12-03 15:48:33 (the hosting desktop application's service stopped for an update; `bash.exe` reported hung and closed), matching the stop after epoch 232. This replaces the earlier unproven explanation.

## EXT-DL1: external code and weights for B3 and B4 (2026-12-06)
Downloaded with the researcher's explicit approval. Stored outside the repository (not committed): `C:\Users\yash\external\`.

| Item | Source | Version | Licence | Notes |
|---|---|---|---|---|
| B3 code, HTR-VT | https://github.com/Intellindust-AI-Lab/HTR-VT (authors' repository; the paper links the older address YutingLi0606/HTR-VT) | commit `649ce7feca3ba55787498b0e1f4c48a38d403e07`, 7.9 MB | Apache-2.0 (LICENSE.txt in repo) | Not run yet. Code read and checked against the paper's split before use. |
| B4 weights, TrOCR base **stage 1** | https://huggingface.co/microsoft/trocr-base-stage1 (revision `59270604e602d5094b8d344298053f9fd3979dcf`) | `model.safetensors` 1.54 GB, SHA-256 `881612edf38f0bd647f22e22fced77a71f379219ed9043ad121ab0b1e5f762f9` | Licence not yet read from the model card; check before any redistribution | Loads on the GPU environment (384.9 M parameters). |
| Python packages | pip: transformers 5.26.0, huggingface_hub 2.6.0, safetensors 0.8.0, tokenizers 0.23.3 | | | Added to the GPU environment; list updated in `data_manifests/env_gpu_requirements.txt`. torch unchanged (2.14.1+cu130). |

Choice of stage-1 weights: the published `trocr-*-handwritten` checkpoints were already fine-tuned on IAM, so they would leak IAM training information into a comparison on IAM. Stage 1 was pretrained on other data. Whether stage 1 saw IAM test lines still has to be checked against the TrOCR paper before B4 results are reported. B4 stays a separate "pretrained" track. No training was run and no test data touched.

## EXP-E002: environment rebuilt on the current machine (2026-12-15)
The project moved to a machine without the recorded tools (log, 2026-12-15). Rebuilt with the researcher's approval:

| Item | Location | Check |
|---|---|---|
| Python 3.14.0 (winget, python.org installer, hash verified) | user install | – |
| GPU environment | `C:\Users\Yash Srivastava\venvs\doctors-gpu` | torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, cuDNN 9.24.0: same as EXP-E001. GPU `nms` and CTC backward run. Project tests: 46 passed |
| Packages | `data_manifests/env_gpu_requirements_2026-12-15.txt` | Every package of the earlier list at the same version; 14 additions are the B3 dependencies (timm 1.0.32, scikit-image 0.26.0, scipy 1.18.1, tensorboard 2.22.0, opencv-python-headless 5.1.0.95 and their requirements) |
| HTR-VT code | `C:\Users\Yash Srivastava\external\HTR-VT` | GitHub archive of commit `649ce7fe…`, zip SHA-256 `16090d5a…3ffe3`. Builds 53,486,096 parameters at 512x64, 80 classes |
| editdistance stand-in | `C:\Users\Yash Srivastava\external\shims\editdistance.py` | Pure-Python Levenshtein; `eval("kitten","sitting") = 3` |

Differences from EXP-E001: Windows build 26300 (was 26200), NVIDIA driver 617.24 (was 610.60). TrOCR weights not re-downloaded (B4 not needed yet). B1 has not been re-run on this machine, so equality of results across machines is untested.

## EXP-B3-SPEED-001: HTR-VT throughput at the authors' IAM settings (2026-12-15)
**Purpose:** measure time per iteration before pre-registering B3. Not a result; no validation or test evaluation.
**Setup:** authors' `run/iam.sh` settings (batch 128, 512x64, SAM, mask ratio 0.4, attention mask 0.1, span 8, weight decay 0.5, lr 1e-3), `--total-iter 42` (41 iterations), evaluation switched off, our Aachen train list from `data/processed/htrvt_iam`. Output outside the repository (`external\htrvt_runs\B3-SPEED-001`).
**Result:** did not reach iteration 10 in 21 minutes (data loading 25 s, then training 18:48:27 to 19:09), so **more than 2 minutes per iteration**. Stopped by hand. Process memory: 6.7 GB dedicated GPU memory plus **13.6 GB spilled to shared system memory**. GPU showed 100% busy at 81 W, consistent with waiting on spilled memory.
**Consequence:** batch 128 does not fit in 8 GB. At this speed the paper's 100,000 iterations would take at least 146 days. B3 at the authors' settings is not feasible on this GPU. Any B3 run needs a smaller batch, mixed precision, gradient accumulation or a combination, which departs from the authors' recipe and must be pre-registered with that departure stated.

## EXP-B3-SPEED-002 and -003: batch 32, with and without bf16 (2026-12-15)
**Purpose:** find a B3 setting that fits in 8 GB, and its cost. Not a result.
**Setup:** as SPEED-001 except batch 32. Run through `external\htrvt_patches\train_amp.py`, a wrapper that leaves the authors' files unchanged: it optionally wraps HTR-VT's `compute_loss` (both SAM passes) in `torch.autocast(bfloat16)` and records synchronised time stamps per iteration and peak memory. The authors' code already casts the output to float32 before log-softmax and CTC.

| Run | Precision | s / iteration (iterations 11–41) | Peak allocated / reserved GPU memory | Loss at iteration 40 |
|---|---|---|---|---|
| SPEED-002 | bf16 autocast | **0.612** | 3.57 / 3.98 GB | 178.2 |
| SPEED-003 | float32 | **0.852** | 5.09 / 6.09 GB | 151.8 |

Both fit on the card with no spill to system memory. bf16 is 28% faster and uses about 1.5 GB less. The two loss values at iteration 40 are not comparable as evidence: 40 iterations into warm-up, with different numerics.

**Projected training time per seed** (training only; evaluation every 1,000 iterations adds more, not measured):

| Schedule | Iterations at batch 32 | bf16 | float32 |
|---|---|---|---|
| Same number of iterations as the authors | 100,000 | about 17 h | about 24 h |
| Same number of training samples as the authors (100,000 × 128) | 400,000 | about 68 h | about 95 h |

Three seeds triple these. Not yet measured: batch 64 (might fit with bf16), evaluation time, and whether results at batch 32 match the authors' reported CER. These choices go into the B3 pre-registration.

## EXP-M001: complete validation metrics and paired significance tests (2026-12-15)
**Purpose:** check every evaluation metric the research brief requires against what exists, and test which B1 changes are statistically real. Validation only; no test predictions read; no training.
**Method:** `research/scripts/full_metrics.py` recomputes, from each run's saved `predictions_val.tsv` (best checkpoint), CER, WER, case-folded CER, CER without punctuation, exact-line accuracy and word accuracy, with 95% intervals by bootstrapping writers. Configurations are compared on the same 976 lines with a paired bootstrap over the 56 writers (seeds pooled per configuration; 10,000 resamples, seed 0). Output: `research/results/EXP-M001/report.md` and `report.json`.
**Consistency:** the recomputed CER equals the logged CER for all 13 runs.

| Configuration (validation, mean ± SD over 3 seeds) | CER % | WER % | Case-folded CER % | Line acc. % | Word acc. % |
|---|---|---|---|---|---|
| B1 control, 100 epochs | 4.13 ± 0.10 | 17.25 ± 0.32 | 4.00 ± 0.10 | 32.0 ± 1.0 | 83.46 ± 0.32 |
| B1 + strong augmentation, 100 epochs | 3.93 ± 0.01 | 16.48 ± 0.13 | 3.78 ± 0.01 | 32.6 ± 0.9 | 84.18 ± 0.06 |
| B1 + strong augmentation, 240 epochs | **3.75 ± 0.03** | **15.62 ± 0.12** | 3.58 ± 0.03 | 34.0 ± 0.3 | 85.03 ± 0.08 |

| Paired comparison (B minus A, CER points) | Difference | 95% CI | p | Writers improved |
|---|---|---|---|---|
| control → strong augmentation | −0.20 | −0.33 to −0.08 | 0.0006 | 38 / 56 |
| strong augmentation → 240 epochs | −0.19 | −0.31 to −0.08 | 0.0004 | 35 / 56 |
| control → strong augmentation + 240 epochs | −0.39 | −0.58 to −0.22 | <0.0001 | 42 / 56 |
| preprocessing screens (stretch, median, binarize, deskew) vs their control | −0.03 to +0.06 | all intervals include 0 | 0.50–0.92 | 23–29 / 56 |

**Findings.**
1. Both adopted or tested B1 changes are statistically clear improvements, and they add up: −0.39 points (−9.4% relative) from the control.
2. The 240-epoch gain is real (p = 0.0004; last-epoch CER also improves, 3.97 → 3.78, so it is not an artefact of best-epoch selection) but smaller than the pre-set 0.2-point threshold. That threshold decided the default for later **ablations** (cost 2.4×); it did not decide the final B1 configuration. Best B1 configuration on validation: strong augmentation + 240 epochs.
3. No preprocessing operation has a detectable effect (one seed each); the "off" decision of ABL-PRE1 stands.
4. Case and punctuation account for little: case-folding lowers CER by about 0.15 points, removing punctuation by about 0.35.
Limits: the bootstrap treats the 56 validation writers as the sampling unit and seeds as fixed; across-seed SDs (0.01–0.10) are small next to the differences.

**Metric coverage against the research brief** (✓ done, ◐ partial, ✗ missing):

| Required metric | State |
|---|---|
| CER, WER, recognition accuracy (exact line, word) | ✓ all B1 runs (validation); test for B1 control only |
| Writer-clustered intervals; paired tests between models | ✓ (this entry) |
| Case-folded CER (for drug names) | ✓ IAM; prescription sets pending |
| Architecture comparison: CRNN/CNN-BiLSTM-CTC, Transformer HTR, TrOCR | ◐ only B1 trained on IAM; B2 (ConvNeXt), B3 (HTR-VT), B4 (TrOCR) not run |
| Hyperparameter optimisation | ◐ augmentation, schedule, preprocessing only |
| Confidence: risk–coverage, AURC, coverage at fixed risk, ECE | ✗ nothing computed; needed for the brief's "flag uncertain entries" rule |
| Entity precision / recall / F1, wrong-drug substitution rate | ✗ Phase II; needs prescription annotations and a lexicon |
| Model size and inference speed (lightweight optimisation) | ◐ parameters recorded; inference speed not measured |

## EXP-B1-L1-T: test evaluation of the final B1 configuration (planned 2026-12-15, before running)
| Item | Setting |
|---|---|
| Question | Test CER of the final B1 configuration, chosen on validation only (EXP-M001): strong augmentation + 240 epochs, the same schedule as the 4.62% reference |
| Runs | EXP-B1-L1-S1, -S2, -S3, each `best.pt` (chosen by validation CER), evaluated once with `rxpipeline.htr.evaluate --split test --confirm_final`, evaluation batch 32 as all reported numbers |
| Test set | IAM Aachen test, 2,915 lines, 161 writers. Previously evaluated only for EXP-B1-001 (6.63%) |
| Reported | Mean ± SD over seeds of CER, WER, case-folded CER, line and word accuracy; writer-bootstrap 95% CI; paired writer-bootstrap difference against EXP-B1-001 (seed 1 of each, the only control on test) |
| Rules | No setting is changed after seeing these numbers; no further test evaluation of B1 variants. Stage 4 gate (within about 1 point of 4.62%) judged on the 3-seed mean |
| Approval | Researcher, 2026-12-15 |

### EXP-B1-L1-T result (2026-12-15; each seed evaluated once)
| Run | Best epoch | Test CER % (95% CI, writers) | WER % | Case-folded CER % | Line acc. % | Word acc. % | Worst writer CER % |
|---|---|---|---|---|---|---|---|
| EXP-B1-L1-S1 | 232 | 5.87 (4.99–6.86) | 21.10 | 5.63 | 28.06 | 79.44 | 40.1 |
| EXP-B1-L1-S2 | 210 | 5.88 (5.03–6.80) | 21.06 | 5.65 | 27.86 | 79.53 | 35.4 |
| EXP-B1-L1-S3 | 195 | 5.83 (4.93–6.79) | 21.28 | 5.61 | 27.79 | 79.21 | 36.8 |
| **Final B1, mean ± SD** | | **5.86 ± 0.03** | **21.15 ± 0.12** | 5.63 ± 0.02 | 27.9 ± 0.1 | 79.4 ± 0.2 | 37.4 ± 2.4 |
| EXP-B1-001 (control, seed 1, 2026-12-02) | 94 | 6.63 (5.60–7.75) | 23.83 | 6.38 | 25.0 | 76.7 | 49.3 |

Paired writer bootstrap against the control: **−0.77 CER points** (95% CI −1.02 to −0.54, p < 0.0001; 114 of 161 writers improved; seed 1 alone: −0.75). Relative reduction 11.5% in CER and 11.2% in WER.

**Reading.**
- The improvement found on validation carries over to test and is about twice as large there (validation −0.33 for seed 1 vs seed 1; test −0.75). The worst test writer improves most (49.3% → about 37%), so stronger augmentation and the longer schedule appear to help unusual hands most. This is an observation, not a tested hypothesis.
- **Stage 4 gate still not met:** 5.86% is 1.24 points above the 4.62% reference, which the gate allows only up to about 1 point. Same schedule (240 epochs) and no extra data, so schedule length is now ruled out as the main cause. Remaining known differences: line image preparation (the reference repository's README reports results on its own crops) and the evaluation split (the paper inherits Puigcerver's partition; sizes not stated). Not tested.
- Test set has now been evaluated for two B1 configurations (control and final), as planned. No further B1 variant goes to test. Files: `runs/EXP-B1-L1-S*/predictions_test_*.tsv`, `research/results/EXP-B1-L1-T/`.

## EXP-C001: confidence and abstention of the final B1 (planned 2026-12-15, before running)
| Item | Setting |
|---|---|
| Question | Can B1's own output probabilities identify its errors well enough to abstain on them? Groundwork for the brief's rule to flag uncertain entries (candidate gap G1) |
| Models and data | Final B1, EXP-B1-L1-S1..S3 `best.pt`; IAM Aachen **validation** only (976 lines, 56 writers). No test |
| Line-level scores | **L-frame**: geometric mean of the per-frame maximum probability over all frames; **L-charmin**: lowest character confidence on the line (a character's confidence = highest probability among the frames that emit it); **L-ctc**: P(prediction \| image) summed over all CTC alignments, per character (exp of mean log-probability per character) |
| Word-level scores | Words = space-separated runs of the decoded line. **W-charmin**: lowest character confidence in the word; **W-prod**: product of its character confidences |
| Correctness | Line: exact match. Word: a predicted word is correct if the word alignment matches it to an identical reference word; inserted words count as wrong |
| Metrics | Risk–coverage curves; AURC and excess AURC over the oracle ordering; coverage at risk ≤ 1%, 2%, 5%; selective CER of accepted lines; ECE (15 equal-width bins) for L-ctc (unnormalised, as P(line exact)) and W-prod (as P(word correct)) |
| Threshold check | Writers split into two fixed halves (sorted writer IDs, alternating). Threshold chosen on one half to reach word risk ≤ 2% and ≤ 5%, applied to the other half; realised risk and coverage reported both ways |
| Decision rule (set now) | The word-level score with the lower mean AURC over the 3 seeds becomes the default for Phase II. Line-level scores are reported, not used for a decision |
| Limits known in advance | Validation was also used to pick each run's best epoch. IAM is general English, so word coverage here is not an estimate for drug names |

### EXP-C001 result (2026-12-15)
Code: `src/rxpipeline/eval/confidence.py` (4 unit tests in `tests/htr/test_confidence.py`), `research/scripts/confidence_study.py`. Decoded text equals each run's saved `predictions_val.tsv` for all 976 lines of all three runs. Output: `research/results/EXP-C001/` (`report.md`, `report.json`, `line_scores.tsv`). Mean ± SD over the 3 seeds; about 7,470 predicted words per run.

Without abstention: word error 14.82 ± 0.16% (share of predicted words that are wrong), line error 66.0%, CER 3.75%.

| Word score | AURC % | Excess AURC % | Coverage at 1% risk | at 2% risk | at 5% risk |
|---|---|---|---|---|---|
| W-charmin | 3.34 ± 0.06 | 2.18 ± 0.06 | 32.2 ± 3.7% | 53.0 ± 0.7% | 78.5 ± 0.2% |
| **W-prod** | **3.29 ± 0.05** | **2.13 ± 0.05** | 32.1 ± 4.4% | 54.1 ± 1.1% | 79.0 ± 0.1% |

| Line score | AURC, line error % | Excess AURC % | Selective CER at 50% / 80% / 90% coverage | Coverage at selective CER ≤ 1% / 2% |
|---|---|---|---|---|
| L-frame | 55.7 ± 1.0 | 26.3 ± 1.1 | 2.80 / 3.18 / 3.40% | 1% / 13% |
| L-charmin | 43.3 ± 0.5 | 13.9 ± 0.2 | 1.96 / 2.99 / 3.31% | 27% / 51% |
| **L-ctc** | **41.3 ± 0.8** | **11.9 ± 0.7** | **1.71 / 2.69 / 3.09%** | **31% / 60%** |

**Decision (pre-set rule):** W-prod has the lower mean AURC and becomes the default word score for Phase II. The margin over W-charmin is small (0.05 points, about one SD), so the two are practically equivalent.

**Findings.**
1. **Abstention works at word level.** Holding back the least confident 21% of words lowers the error among accepted words from 14.8% to 5%; holding back 46% lowers it to 2%.
2. **The choice of score matters a lot at line level.** The frame-average score (mean of per-frame maximum probability, which includes blank frames) is clearly worst: excess AURC 26.3 vs 11.9 for the CTC sequence probability. At 2% selective CER it keeps 13% of lines against 60%.
3. **Raw probabilities are strongly overconfident.** As P(line exact), L-ctc averages 0.63 while 0.34 of lines are exact; of lines with P > 0.8, only 62.5% are exact (ECE 29.4%). W-prod as P(word correct): ECE 9.7%. The raw scores rank errors well but cannot be read as probabilities without calibration.
4. **Thresholds transfer between writers only roughly.** Chosen on one half of the writers for a 5% word risk, they give 3.8–6.8% on the other half (2% target: 1.5–2.8%). A safety threshold needs a margin or a larger calibration set. Coverage at 1% risk varies by about ±4 points between seeds, so it is not yet a stable figure.
Limits: validation only; general English words, not drug names; the frame and character scores ignore the alternative readings that CTC sums over.

## EXP-C002: calibration of B1 confidence (planned 2026-12-16, before running)
| Item | Setting |
|---|---|
| Question | Can a post-hoc calibrator make B1's confidence usable as a probability, and does that give safer thresholds on new writers? |
| Models and data | As EXP-C001: final B1 seeds 1–3, IAM Aachen validation only, the same two fixed writer halves. Every fit uses one half; every number is reported on the other half, both directions |
| Calibrators | **Temperature**: log-probabilities divided by T before softmax (does not change the decoded text); T from a grid of 91 values, 0.5–5 log-spaced, minimising log loss. **Platt**: logistic regression on the logit of the raw score (monotone, so ranking unchanged) |
| Targets | Word: W-prod as P(word correct) (the Phase II default from EXP-C001). Line: L-ctc unnormalised as P(line exact) |
| Metrics (held-out half) | ECE (15 equal-width bins), Brier score, log loss, word AURC (temperature can change the ranking) |
| Thresholds on new writers | For a 2% and a 5% target word risk on the held-out half: (a) **transferred** threshold chosen with labels on the fitting half (as EXP-C001); (b) **label-free**: on the held-out half, accept the most confident words while the mean of (1 − calibrated probability) stays at or below the target. Report realised risk and coverage of each |
| Decision rule (set now) | The calibrator with the lower mean held-out word ECE over 3 seeds × 2 directions is adopted for Phase II, provided it at least halves the raw ECE; otherwise no calibrator is adopted. Label-free thresholds count as usable only if realised risk stays within 1.5× the target in all 6 held-out cases |
| Test set | Not touched |

### EXP-C002 result (2026-12-16)
Code: calibration functions added to `src/rxpipeline/eval/confidence.py` (2 more unit tests), `research/scripts/calibration_study.py`. Decoded text matched the saved predictions for all runs. Output: `research/results/EXP-C002/`. Every number below is measured on the held-out half of the writers; mean over 3 seeds × 2 directions.

| Word level, W-prod as P(word correct) | ECE % | Brier | Log loss | Word AURC % | Mean predicted P vs actual accuracy |
|---|---|---|---|---|---|
| Raw | 9.77 | 0.102 | 0.477 | 3.35 | 0.949 vs 0.851 |
| **Temperature (T = 2.10–2.15)** | **1.43** | **0.080** | **0.265** | 3.28 | 0.848 vs 0.851 |
| Platt | 1.84 | 0.082 | 0.271 | 3.31 | 0.852 vs 0.851 |

| Line level, L-ctc as P(line exact) | ECE % | Brier | Log loss | Mean predicted P vs actual |
|---|---|---|---|---|
| Raw | 29.48 | 0.251 | 0.818 | 0.634 vs 0.339 |
| **Temperature (T = 1.80–1.89)** | **6.62** | **0.146** | **0.447** | 0.337 vs 0.339 |
| Platt | 7.42 | 0.155 | 0.476 | 0.337 vs 0.339 |

| Word thresholds on new writers | Target 2%: realised risk (range) / coverage | Target 5%: realised risk (range) / coverage |
|---|---|---|
| Raw, label-free | 10.86% (10.00–11.92) / 93.5% | 14.51% (13.36–15.97) / 99.5% |
| Threshold transferred with labels (any score) | 2.09–2.14% (1.52–2.83) / 55–57% | 5.06–5.29% (3.84–6.84) / 79–80% |
| **Temperature, label-free** | **2.45% (1.89–2.80) / 61.5%** | **5.05% (4.46–5.78) / 79.7%** |
| Platt, label-free | 2.40% (1.91–2.88) / 59.1% | 4.93% (4.31–5.63) / 78.6% |

**Decision (pre-set rule): temperature scaling is adopted** for Phase II (held-out ECE 1.43% vs raw 9.77%, an 85% reduction; the rule required at least 50%). Label-free thresholds with calibrated probabilities are **usable** by the pre-set rule (all 6 cases within 1.5× the target, for both calibrators).

**Findings.**
1. One parameter fixes most of the overconfidence. The fitted temperature is nearly identical across seeds and writer halves (2.10–2.15 for words, 1.80–1.89 for lines), so it is a property of the model, not of the writers it was fitted on.
2. After calibration, the model's own probabilities can set an abstention threshold for new writers **without any labels from them**: at a 5% target the realised error is 5.05% with a narrower spread (4.46–5.78) than a threshold copied from labelled writers (3.84–6.84). With raw probabilities the same procedure fails badly (14.5% error at a 5% target).
3. At the 2% target the label-free method overshoots slightly on average (2.45%), so the tail is still a little optimistic; a safety margin is needed at strict targets.
4. Temperature also changes the ranking slightly and improves word AURC (3.35 → 3.28); Platt cannot change ranking.
Limits: validation only, general English; the calibrator is fitted on 28 writers; drug names may need their own calibration.

## ARCH1: architecture comparison on IAM (planned 2026-12-16, before running)
Brief, Phase I: compare CRNN/CNN-BiLSTM-CTC, Transformer-based HTR and TrOCR and identify the best baseline. B1 (residual CNN-BiLSTM-CTC) is done. Common protocol for every architecture:

| Item | Rule |
|---|---|
| Data | IAM Aachen lines, the same 6,482 train / 976 validation ID lists and XML labels as B1; test (2,915) only once per final configuration of each architecture |
| Seeds | 3 per architecture |
| Selection | Best checkpoint by validation CER, as each architecture's own code or our pipeline does it |
| Metrics | Computed by our code from saved predictions, identical for all (`full_metrics.py` definitions): CER, WER, case-folded CER, line and word accuracy, writer-bootstrap intervals; paired writer bootstrap against B1 final. Also parameters, training time and inference time per line on the RTX 3070 |
| Confidence | Each architecture's validation outputs also go through the EXP-C001/C002 analysis (AURC, coverage at risk, temperature calibration) |
| Departures | Any change from an architecture's published recipe is stated before the run; results are reported as "under our compute budget", not as reproductions |
| Order | B3 (HTR-VT, ready) → B2 (ConvNeXt-Tiny + BiLSTM + CTC, needs the fixes listed in the roadmap) → B4 (TrOCR stage-1 fine-tune, weights to re-download). B2 and B4 get their own pre-registration before running |

## EXP-B3: HTR-VT under our compute budget (planned 2026-12-16, before running)
| Item | Setting |
|---|---|
| Code | Authors' HTR-VT at commit `649ce7fe` (model, SAM, augmentation, data loader, learning-rate schedule, EMA all unchanged), driven by `external/htrvt_patches/train_b3.py`, which repeats their training loop and adds: bf16 autocast, checkpoints every 2,000 iterations with resume, full validation predictions, our run-directory files |
| Settings kept from the authors' `run/iam.sh` | 512×64 input, patch 4×64, max lr 1e-3, 1,000 warm-up iterations then cosine, AdamW + SAM (rho 0.05), weight decay 0.5, mask ratio 0.4, span 8, proj 8, dilation/erosion kernel 2, EMA 0.9999; evaluation of the EMA model every 1,000 iterations; best checkpoint by validation CER |
| **Departures (stated in advance)** | Batch **32** instead of 128 (does not fit in 8 GB, EXP-B3-SPEED-001); **bf16** mixed precision (EXP-B3-SPEED-002); learning rate not rescaled for the smaller batch; therefore 100,000 iterations see **one quarter** of the authors' training samples. Resume reshuffles the data order, so a resumed run is not bit-identical to an uninterrupted one. GPU CTC backward is non-deterministic in their code (not changed) |
| Notes from reading the code | `--attn-mask-ratio` and `--alpha` are parsed but not used by the authors' training code; HTR-VT squeezes lines wider than 512 px at height 64 into 512 px (their design). Labels as HTR-VT reads them equal ours for all validation lines and 6,481 of 6,482 training lines (one double space collapsed) |
| Runs | EXP-B3-S1, -S2, -S3 (seeds 1–3), one after another, each about 17–18 h; started in a separate PowerShell window so desktop-app updates cannot stop them |
| Gates before seed 1 | Pilot EXP-B3-P1: 2,000 iterations with validation at 1,000 and 2,000; stop after the first checkpoint and resume; loss must fall, validation must run, predictions must match the saved file format |
| Reference | Published HTR-VT: 4.7% test CER, 14.9% WER on the same Aachen split at batch 128 (literature review, level T) |
| Test set | Not touched until all three seeds finish and B3's final configuration is fixed |

### EXP-B3-P1: pilot (2026-12-16) — all gates passed
2,000 iterations (`--total-iter 2001`), seed 1, validation at 1,000 and 2,000, deliberate stop after 1,000, then resume. Run directory `runs/EXP-B3-P1/`.
- Training loss 197 (iteration 100) → 56 (iteration 2,000). Validation CER (EMA model) 10.1% at 1,000 → 7.9% at 2,000. Validation pass: about 17–22 s for 976 lines (0.018 s per line, batch 8).
- **Problem found and fixed:** the first resume failed because the checkpoint was loaded onto the GPU and PyTorch requires the saved random-number state on the CPU. Fixed by loading to CPU (`train_b3.py`); the second resume continued at 1,001 with a continuous loss (63.8 → 61.3).
- An earlier launch was refused because the launcher creates the run folder before the runner checks it; the runner now checks for `config.json` instead.
- `predictions_val.tsv`: 976 lines, same order and references as our split. `summary.json`, `best.pt`, `last.pt` written.
- Speed in a real run: about 0.46 s per iteration (faster than the 41-iteration speed test), so about 13–14 h per seed including 99 validations.
- **Authors' schedule quirk (kept):** `update_lr_cos` uses the iteration number, not iterations since warm-up, so the cosine reaches its minimum at iteration 99,000 of 100,000 and rises slightly in the last 1,000. Kept unchanged as part of their recipe.

### EXP-B3-S1..S3 launched (2026-12-16 ~14:40)
Started by `external/htrvt_patches/run_b3_seeds.bat` through Explorer, so the run is independent of the desktop app's terminal. Restart the same file after any interruption: finished seeds are skipped, the current one resumes from its last checkpoint (every 2,000 iterations). Expected finish: seed 1 about 04:00 on 2026-12-17, all three about 2026-12-18 morning. *Revised 2026-12-16 15:00:* the first 3,300 iterations averaged 0.62 s (CPU-heavy smoke tests ran alongside; data loading is on the CPU), so allow up to about 17 h per seed: seed 1 by about 08:00 on 2026-12-17, all three by about 2026-12-19 morning. Validation CER at 3,000 iterations: 6.2%.

## EXP-A005 and EXP-A005b: audit of RxHandBD v3 raw images (2026-12-16, Phase 2 data preparation, no training)
Scripts `research/scripts/audit_rxhandbd_raw.py` and `audit_rxhandbd_ink.py`; outputs `research/results/EXP-A005/` (report, per-image index with size, split, label, MD5) and `EXP-A005b/` (grey levels, ink boxes). Findings in the dataset register: the "raw" release is 512×512 squares, horizontally compressed, labels and split identical to the 128×128 copy, 0 exact and 3 near duplicates across the split, 557 of 1,115 test labels unseen in train; cropping to ink reduces CTC-infeasible labels at stride 8 from 1,027 to 644.

## EXP-A006: drug-name lexicon coverage (2026-12-16, Phase 2 data preparation, no training)
Script `research/scripts/lexicon_coverage.py`; output `research/results/EXP-A006/report.json`. Lexicon: Bangladesh medicinal-products list (Mendeley zhtvkny53n v1, CC BY 4.0, source of the list not stated). Matching is case-insensitive, no fuzzy matching.

| Label set | Labels | Whole label in lexicon | Every word in lexicon |
|---|---|---|---|
| Doctor's BD (all splits) | 4,680 (78 names) | 100% | 100% |
| RxHandBD train | 4,463 | 60.0% | 67.6% |
| RxHandBD test | 1,115 | 59.1% | 65.7% |
| RxHandBD test, labels unseen in train | 431 | 43.2% | 52.2% |

- All 78 Doctor's BD brands are in the list, and the list's generic name agrees with Doctor's BD's label for every one: an independent check that the list is accurate for these brands.
- RxHandBD words outside the list are of four kinds (from the most frequent): instructions and other words ("Diet", "high", "Diabetic", "CBC"), abbreviations ("tab", "supp"), brands absent from the list ("Dexter", 100 labels; "Calboral", "Vonocab"), and spellings that look like label or handwriting variants ("Fexofenadinee"). 4 labels contain "?" for unreadable letters.
- Consequence: forcing every reading onto the list would turn about 40% of RxHandBD words into wrong entries. A lexicon step must allow out-of-list words or abstain, which is what hypothesis H1 tests.

## EXP-A007: Indian drug list (CDCI) and its overlap with the Bangladeshi data (2026-12-16, no training)
Script `research/scripts/cdci_profile.py`; output `research/results/EXP-A007/report.json`. Exact, case-insensitive matching.

| Overlap | Result |
|---|---|
| Bangladeshi brand names that are Indian product names | 1,428 of 13,622 (10.5%) |
| Bangladeshi generic components that are Indian substance names | 922 of 1,492 (61.8%) |
| Distinct RxHandBD training labels that are Indian product or substance names | 135 of 1,277 (for example Cefixime, Ceftriaxone, Omeprazole, Montelukast, Clexane) |
| Distinct Doctor's BD training names that are Indian product or substance names | 16 of 78 (for example Montair, Rivotril, Fexo) |

A few matches are generic words that happen to be substance names ("blood", "protein"). Consequence: an Indian test set will consist mostly of names never seen in training, so Bangladeshi training mainly transfers character-level handwriting reading, not vocabulary; the "seen" group of the fresh test can only draw on about 135 shared names.

## EXP-ENS1 and EXP-LM1: accuracy without new training (planned 2026-12-16, before running)
Researcher's request: make the model as accurate as possible. Both studies reuse the three final B1 checkpoints
(EXP-B1-L1-S1..S3), validation only; the test set is not touched.

| Item | EXP-ENS1: seed ensemble | EXP-LM1: character language model in decoding |
|---|---|---|
| Question | Does averaging the three seeds' frame probabilities lower CER? | Does CTC prefix beam search with a character n-gram language model lower CER and WER? |
| Method | Same architecture and frame rate, so frames align: average the per-frame probabilities of the three models (log of the mean), greedy decoding | Character n-gram (order 6, Witten–Bell interpolation) trained **only on the 6,482 IAM Aachen training transcriptions**; prefix beam search (beam 16) with score log P_CTC + α log P_LM + β per character |
| Tuning | None | α ∈ {0, 0.1, 0.2, 0.3, 0.5, 0.7}, β ∈ {0, 0.5, 1, 2}; chosen on one half of the validation writers and measured on the other half, both directions (as EXP-C002) |
| Comparison | Each single seed; paired writer bootstrap of the ensemble against the best single seed | Greedy decoding of the same model; paired writer bootstrap on held-out halves |
| Decision rule (set now) | Adopt if CER is lower than **every** single seed and the paired test against the best seed gives p < 0.05 | Adopt if held-out CER improves by more than 0.10 points in both directions |
| Reporting | IAM results with the language model are reported separately from lexicon-free results, as in the literature |

### EXP-ENS1 / EXP-LM1 results (2026-12-16; validation only)
Code: `src/rxpipeline/htr/decode.py` (5 unit tests), `research/scripts/cache_val_logprobs.py` (cache in `runs/EXP-DEC-cache/`; greedy decoding of the cache equals each run's saved predictions), `research/scripts/decode_study.py`; output `research/results/EXP-DEC1/report.json`.

**EXP-ENS1 (seed ensemble, greedy):**

| Model | Validation CER | WER | Line accuracy |
|---|---|---|---|
| Seed 1 / 2 / 3 | 3.71 / 3.78 / 3.75% | 15.49 / 15.72 / 15.64% | 33.8 / 33.9 / 34.3% |
| **3-seed ensemble** | **3.19%** | **13.62%** | **38.7%** |

Paired writer bootstrap against the best seed: −0.53 CER points (95% CI −0.69 to −0.36, p < 0.0001; 41 of 56 writers better). **Adopted** by the pre-set rule (lower than every seed, p < 0.05).

**EXP-LM1 (character 6-gram LM, beam 16; α, β fitted on one writer half, CER measured on the other):**

| Model | Fit half 0 → held-out half 1: CER greedy → LM (α, β) | Fit half 1 → held-out half 0 | WER on held-out halves, greedy → LM |
|---|---|---|---|
| Seed 1 | 3.38 → 3.04% (0.5, 1.0) | 4.07 → 3.75% (0.3, 1.0) | 14.1 → 11.8%; 17.0 → 14.9% |
| Seed 2 | 3.31 → 3.15% (0.5, 0.0) | 4.28 → 3.81% (0.3, 1.0) | 14.1 → 12.2%; 17.5 → 14.9% |
| Seed 3 | 3.37 → 2.99% (0.3, 1.0) | 4.16 → 3.73% (0.3, 0.5) | 14.3 → 12.2%; 17.1 → 14.5% |
| Ensemble (reported) | 2.87 → 2.65% (0.1, 0.5) | 3.53 → 3.26% (0.1, 0.0) | 12.4 → 10.9%; 15.0 → 13.3% |

Gains 0.16–0.47 CER points in all six seed cases: **adopted** by the pre-set rule (more than 0.10 in both directions).

**Final decoder** (`research/scripts/select_final_decoder.py`, `research/results/EXP-DEC1-FINAL/decoder.json`): 3-seed ensemble + character 6-gram LM, beam 16, **α = 0.1, β = 0.5**, chosen on the full validation set (validation CER 2.90%, optimistic because selected on the same data; the held-out-half estimates above are the honest validation figures).

**Diagnostic (beam search without LM on the ensemble):** at α = 0, β = 0 the ensemble's beam output had 3.53% CER against 3.19% greedy. Checked on 300 lines: wherever beam and greedy differ (7 lines for seed 1, 38 for the ensemble) the beam output has the higher exact CTC probability, so the search is correct; averaging three models' frame probabilities makes the most probable labelling slightly worse than the best path. Averaging log-probabilities instead is an untested alternative.

**Leakage check:** the LM is trained on IAM Aachen training transcriptions only; only 3 test lines repeat a training sentence exactly (EXP-A003b).

## ARCH1 scope change (2026-12-16): B2 and B4 cancelled by the researcher
The researcher decided not to train B2 (ConvNeXt backbone) or B4 (TrOCR). Neither was ever run on the GPU; their code, configs, tests and the CPU smoke runs stay in the repository, and their pre-registrations below stay as written, marked cancelled. The architecture comparison is now B1 (CNN–BiLSTM–CTC) against B3 (HTR-VT), under the ARCH1 protocol. Downloaded weights (ConvNeXt ImageNet, TrOCR stage 1) are unused.

## EXP-B2: ConvNeXt-Tiny backbone + B1 head (planned 2026-12-16, before running) — CANCELLED 2026-12-16, never run
| Item | Setting |
|---|---|
| Question | Does an ImageNet-pretrained backbone beat B1's small residual CNN trained from scratch, with everything else equal? (The brief's CNN-BiLSTM-CTC with a modern pretrained CNN; controlled backbone comparison) |
| Code | `src/rxpipeline/htr/model_convnext.py`, selected by `[model] type = "b2_convnext"` in our B1 pipeline (`train.py`); config `configs/htr/b2_iam_convnext.toml` |
| Model | torchvision ConvNeXt-Tiny, ImageNet-1k weights (`ConvNeXt_Tiny_Weights.DEFAULT`), stem to stage 3 (384 channels); then B1's head unchanged: column-wise max-pool over height, packed 3-layer BiLSTM (256), CTC with a 0.1-weighted CTC shortcut. 16.9 M parameters (B1: 7.3 M) |
| Fixes from the roadmap | Per-sample CTC lengths (the earlier model counted padding as text); width stride 8 instead of 16 (the downsample before stage 3 uses stride (2, 1), keeping its pretrained 2×2 kernel), which gives 199 frames for a 1,600 px line instead of 100; grey input copied to 3 channels and ImageNet-normalised; all settings saved in checkpoints |
| Training | Identical to final B1 (`b1_iam_augstrong_240.toml`): strong augmentation, 240 epochs, AdamW lr 1e-3 with steps at 50% and 75%, batch 16, float32, deterministic CTC on CPU; **except** the backbone learns at 0.1 × lr (1e-4), a standard choice for pretrained layers, stated here |
| Runs | EXP-B2-S1..S3 after B3 finishes; pilot EXP-B2-P1 first (speed and memory on the GPU; 240 epochs may be long) |
| Later ablations (validation only) | ImageNet normalisation off; width stride 16 (the earlier design) |
| Checks done (2026-12-16) | 19 unit tests (output length formula exact for both strides at widths 32–1,600, padding never reaches valid frames, parameter groups, model dispatch). CPU smoke run with random weights: 2 epochs on 16 lines, resume to epoch 3, all run files written |
| Weights (downloaded 2026-12-16, researcher approved) | `https://download.pytorch.org/models/convnext_tiny-983f1562.pth` (torchvision `IMAGENET1K_V1`, ImageNet-1k top-1 82.52%), 114,419,221 bytes, SHA-256 `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d` (prefix matches torchvision's filename check), stored in the torch hub cache `C:\Users\Yash Srivastava\.cache\torch\hub\checkpoints\`. Licence: BSD-3-Clause per torchvision (not re-read on the download page). All 147 backbone tensors of the built B2 model are identical to the file, including the stride-(2, 1) downsample convolution |

## EXP-B4: TrOCR-base, stage-1 weights, fine-tuned (planned 2026-12-16, before running) — CANCELLED 2026-12-16, never run
| Item | Setting |
|---|---|
| Question | Transformer encoder-decoder with large-scale pretraining (the brief's TrOCR); a separate "pretrained" track, not compared as if trained from scratch |
| Weights | `microsoft/trocr-base-stage1`, revision `59270604…`, `model.safetensors` SHA-256 `881612ed…62f9` (re-downloaded 2026-12-16, identical to EXT-DL1). `pytorch_model.bin` not downloaded (pickle format). 384.9 M parameters. **Licence: the model card states none**; not redistributed; check the original repository's licence before any release of derived weights |
| Loading checks | Only the vision pooler (unused by the encoder-decoder) is missing from the checkpoint; one fairseq buffer is unused. The decoder's sinusoidal position table is left empty by transformers' meta-device loading; our loader rebuilds it and refuses to run if any tensor is still empty |
| Code | `src/rxpipeline/htr/trocr.py` (train, resume, evaluate with the test guard), config `configs/htr/b4_iam_trocr_base_stage1.toml` |
| Input and labels | Original-resolution IAM line PNG → RGB → the model's processor (384×384, mean/std 0.5); our XML labels, tokenised by TrOCR's RoBERTa tokenizer, which round-trips all 7,458 train and validation labels exactly (tested), ≤ 128 tokens |
| **Our choices (the paper's fine-tuning recipe has not been read)** | Adafactor (no momentum, factored second moments) instead of Adam, because AdamW state for 385 M parameters does not fit in 8 GB; lr 5e-5, 1 warm-up epoch then cosine to 0; 20 epochs; effective batch 32 (8 × 4 accumulation); bf16; gradient checkpointing; gradient clipping 1.0; B1's strong-augmentation families and ranges re-implemented on PIL images; greedy decoding (num_beams 1), the same decoding class as the CTC models |
| Leakage check still open | Whether TrOCR's stage-1 pretraining data include IAM test text or images (EXT-DL1) must be checked against the paper before B4 is reported |
| Runs | EXP-B4-S1..S3 after B2; pilot EXP-B4-P1 first (memory: if 8 lines per micro-batch do not fit, 4 × 8 accumulation, same effective batch) |
| Checks done (2026-12-16) | 4 unit tests (augmentation seeded, label padding, schedule, tokenizer round trip). CPU smoke run: 8 lines, 2 optimiser steps, stop, resume, validation generation and predictions file all work |

### EXP-B4 leakage check (2026-12-16; TrOCR paper HTML v5 and unilm/trocr README, read by a delegated reader)
Sources: https://arxiv.org/html/2109.10282, https://github.com/microsoft/unilm/blob/master/trocr/README.md, https://github.com/microsoft/unilm/blob/master/LICENSE.
- **Stage 1** (the weights we use): 684 M **printed** text lines cropped from about 2 M public, digital-born PDF pages rendered to images. No handwriting. Stage-2 models are initialised from it.
- **Stage 2** (not used by us): handwritten 17.9 M lines (IIIT-HWS plus synthetic lines in 5,427 handwriting fonts with Wikipedia text); printed receipts; scene text.
- **IAM in pre-training:** not stated either way; no deduplication against IAM test is mentioned. IAM appears only as a benchmark.
- **Assessment.** IAM **images** cannot be in stage 1 (handwritten scans vs rendered printed PDFs). IAM **text** comes from the LOB corpus of published 1961 British English; passages from those sources could occur in web PDFs, which would give the decoder prior knowledge of some test sentences (language, not handwriting). This risk is **low but cannot be excluded** and is stated as a limitation of B4. Using stage 1 avoids stage 2's synthetic handwriting entirely, so B4 is **not** a reproduction of the paper's 3.42%: that model had 17.9 M extra handwritten lines.
- **Comparability:** the paper fine-tunes on 6,161 train / 966 validation lines (ours: 6,482 / 976 Aachen) and tests on the same 2,915 lines; decoding uses beam 10; no external language model.
- **Licence:** unilm repository MIT (covers "the Software"; weights not mentioned). The HuggingFace card states none. Paper: CC BY-NC-SA 4.0.

### EXP-B4 amendment A1 (2026-12-16, before any run): follow the authors' fine-tuning recipe where 8 GB allows
The README's IAM command replaces the choices made before it was read:

| Setting | Before (unread recipe) | **A1 (authors where feasible)** | Authors (README) |
|---|---|---|---|
| Optimiser | Adafactor | Adafactor (Adam state does not fit) | Adam |
| Learning rate, schedule | 5e-5, cosine | **2e-5, inverse square root, 500 warm-up updates from 1e-8** | same |
| Weight decay | 0 | **1e-4** | 1e-4 |
| Effective batch | 32 | **64** (8 × 8 accumulation) | 8 per GPU × 8 GPUs |
| Epochs | 20 | **cap 40, early stop after 10 epochs without improvement** (cap confirmed after the pilot) | up to 300, patience 20 |
| Augmentation | B1's families | **paper's: one of original, rotation ±10°, Gaussian blur, dilation, erosion, downscaling, underlining, equal chance** (blur, downscale and underline strengths not given: ours in the config) | "DA2" |
| Precision | bf16 | bf16 | fp16 |
| Decoding | greedy | **greedy as primary result** (same class as the CTC models); **beam 10 also reported** on the final configuration | beam 10 |

Code: `augment_trocr`, inverse-square-root schedule, patience and `--num_beams` added to `rxpipeline/htr/trocr.py`; 3 new tests (7 in all for B4). CPU smoke run with A1 settings: 2 steps, resume, validation all work.

## EXP-DEC1-T: one test evaluation of the final B1 system (planned 2026-12-16, before running)
Researcher instruction (2026-12-16): focus on B1 and B3, test both, pick the better one, start the paper.
| Item | Setting |
|---|---|
| System | EXP-B1-L1-S1..S3 best checkpoints, mean of frame probabilities, character 6-gram Witten-Bell LM on the 6,482 training transcriptions, prefix beam 16, alpha 0.1, beta 0.5: all read from `research/results/EXP-DEC1-FINAL/decoder.json`, fixed on validation before this entry |
| Data | IAM Aachen test, 2,915 lines, 161 writers; run once; nothing changed after seeing it |
| Check | Each seed's recomputed test log-probs must decode greedily to exactly its saved `predictions_test_*.tsv` (EXP-B1-L1-T), else the script stops |
| Reported | CER, WER, case-folded and no-punctuation CER, line and word accuracy, writer-bootstrap 95% intervals, median and worst writer, for: each single seed, ensemble greedy, ensemble + LM. Paired writer bootstrap (10,000): singles pooled vs ensemble, ensemble vs ensemble + LM, singles vs final |
| Script | `research/scripts/test_final_decoder.py`, output `research/results/EXP-DEC1-T/` (refuses to overwrite) |

## EXP-B3 amendment A2 (2026-12-16 ~23:00): four data-loader processes, speed only
The authors' loader default is 0 worker processes, so image loading and augmentation (0.13 s per batch of 32, measured on this machine) ran in series with the GPU step (0.62 s per iteration). From iteration 44,001 of seed 1 and for seeds 2 and 3: `--num-workers 4`, persistent workers (0.05 s per batch measured). Same data, same augmentation code and probabilities; only the random streams that draw augmentations differ, and the seed-1 resume already reshuffles data order (stated in EXP-B3). Code change: `train_b3.py` passes `persistent_workers` and checks `--exp-id` inside `main()` (Windows starts loader processes by re-importing the script); `run_b3.py` adds `--num-workers 4`. Seed 1's `environment.json` keeps the hash of the code it started with.

## ARCH-SEL: choosing the model to carry into Phase 2 (planned 2026-12-16, before B3 finishes)
Candidates: B1 (CNN-BiLSTM-CTC, final configuration) and B3 (HTR-VT, 3 seeds). B2 and B4 were cancelled by the researcher.
| Item | Rule |
|---|---|
| Same treatment | B3 gets the same post-processing as B1: 3-seed ensemble (mean of frame probabilities) and the same character LM, alpha and beta chosen on the full validation set over the EXP-DEC1-FINAL grid (alpha 0-0.7, beta 0-2, beam 16) |
| Decision metric | Validation CER of each full system (ensemble + LM). Both are selected on validation, so both carry the same optimism; held-out-half CERs (EXP-LM1 halves) reported alongside |
| Tie | If B3's full system is less than 0.10 points better on validation, B1 is kept: 7.3M parameters against HTR-VT's much larger model, so faster to adapt to small prescription data |
| Test | After the choice is fixed, B3's three seeds and its full system get one test evaluation each (EXP-B3-T), with the EXP-DEC1-T metrics and a paired writer bootstrap against the B1 final system. The test result is reported and does not change the choice |
| Also reported | Parameters, training time, inference time per line, and the EXP-C001/C002 confidence analysis for B3's validation outputs |

### EXP-DEC1-T result (2026-12-16 ~23:00) — run once, as pre-registered
All three seeds' recomputed test outputs decoded exactly to their saved EXP-B1-L1-T predictions. Full table: `research/results/EXP-DEC1-T/report.md`.
| System (IAM Aachen test) | CER % (95% CI, writers) | WER % | Line acc. % | Word acc. % |
|---|---|---|---|---|
| Single seeds (greedy) | 5.87, 5.88, 5.83 | 21.10, 21.06, 21.28 | 27.8-28.1 | 79.2-79.5 |
| 3-seed ensemble, greedy | 5.09 (4.30-5.97) | 18.81 | 32.35 | 81.61 |
| **Final B1 system: ensemble + character LM** | **4.53 (3.79-5.33)** | **15.97** | **38.04** | **84.64** |

Paired writer bootstrap: singles to ensemble -0.77 points (p < 0.0001, 152/161 writers better); ensemble to + LM -0.56 (p < 0.0001, 113/161); singles to final -1.33 (-1.53 to -1.14, p < 0.0001, 157/161). The final system is below the Stage 4 benchmark (4.62%, set from published CNN-BiLSTM-CTC results). Caveat for the paper: that benchmark is greedy, no-LM; the fair comparison for an LM system is with published LM results.

## B3-GATE1: seed-1 checkpoint rule (researcher decision, 2026-12-16 23:10, before seed 1 finished)
Seeds 2 and 3 cost about 28 of the remaining 37 hours. Rule, applied automatically by `run_b3.py` when seed 1 ends: **seeds 2 and 3 run only if seed 1's best validation CER (EMA model, best checkpoint) is below 3.60%**, i.e. at least 0.11 points below the best B1 single seed (3.71%) and 0.15 below the B1 mean (3.75%). The outcome is written to `runs/EXP-B3-S1/gate_B3-GATE1.txt`.
- If it passes: ARCH-SEL as registered (3 seeds, ensemble + LM, compare full systems).
- If it fails: B1 is kept as the Phase 2 model. B3 is reported with one seed: its greedy single-model validation and one test evaluation, compared with B1's single seeds (not with B1's ensemble), stated as a one-seed result. The seed-1 validation output still goes through the confidence analysis.

### EXP-B3 amendment A2 applied (2026-12-16 23:13)
Seed 1 stopped after iteration 44,100 (last.pt at 44,000, best validation CER 3.86% at 44,000) and resumed at 44,001 with 4 persistent loader processes. Loss continuous (13.6-15.3 per 100 iterations before and after). Speed: 0.41 s per iteration, from 0.60-0.62.

### EXP-B3-S1 interruption (2026-12-17)
Windows Update restarted the computer at 03:21. Seed 1 had stopped at iteration 76,100; last.pt (iteration 76,000, best validation CER 3.56% at 76,000) was intact. Resumed at 14:00 from iteration 76,001 (resume reshuffles data order, as stated in EXP-B3). About 10.5 h of GPU time lost; no results affected.

### EXP-B3-S1 finished (2026-12-17 ~17:00); B3-GATE1 passed
Best validation CER 3.52% (WER 14.93%, line accuracy 37.8%) at iteration 81,000 of 100,000; no further improvement in the last 19,000 iterations. 53,486,096 parameters; 57,014 s of training (15.8 h, excluding the 10.5 h stop). Gate: 3.52% < 3.60%, so seeds 2 and 3 started automatically. Validation outputs cached and checked (greedy decode equals predictions_val.tsv).

### ARCH-SEL decision (2026-12-19, validation only, before any B3 test output)
B3 seeds 2 and 3 finished: best validation CER 3.51% (iteration 83,000) and 3.64% (73,000); seed 1 3.52%. Decoder selection with the EXP-DEC1-FINAL grid (`research/results/EXP-B3-DEC/decoder.json`):
| Validation (976 lines) | B1 | B3 |
|---|---|---|
| Single seeds, greedy | 3.71, 3.78, 3.75 | 3.52, 3.51, 3.64 |
| 3-seed ensemble, greedy | 3.19 | 3.52 |
| Ensemble + LM, full-validation fit | 2.90 (alpha 0.1, beta 0.5) | **2.86** (alpha 0.3, beta 2.0) |
| Held-out writer halves (fit on the other half) | 2.65 / 3.26 | 2.52 / 3.26 |

**Decision by the pre-registered rule: B1 is kept** (B3 better by 0.044 points, under the 0.10 margin). Observations: averaging B3's seeds gave no gain over its best seed (3.52 vs 3.51), while B1's ensemble gained 0.5 points; the LM gave B3 a much larger gain (3.52 to 2.86). B3's chosen beta (2.0) is at the edge of the grid. The B3 test evaluation (EXP-B3-T) follows as registered and does not change this decision.

### EXP-B3-T result (2026-12-19) — run once, after the ARCH-SEL decision was recorded
Full table: `research/results/EXP-B3-T/report.md`. Test lines for HTR-VT were written to `data/processed/htrvt_iam_test` only for this run.
| IAM Aachen test (2,915 lines) | B1 | B3 |
|---|---|---|
| Single seeds, greedy (CER %) | 5.87, 5.88, 5.83 | 5.35, 5.28, 5.40 |
| 3-seed ensemble, greedy | 5.09 | 5.15 |
| Ensemble + LM (CER / WER / line acc. %) | 4.53 / 15.97 / 38.0 | **4.18 / 14.58 / 40.3** (95% CI 3.50-4.92) |

Paired writer bootstrap: B1 singles to B3 singles -0.52 points (p = 0.004, 92/161 writers better); B3 singles to ensemble -0.19 (p < 0.0001); B3 ensemble to + LM -0.97 (p < 0.0001); **B1 final system to B3 final system -0.35 (-0.69 to -0.06, p = 0.017, 86/161 writers better)**.
Interpretation: on test, B3 is better as a single model and as a full system; validation pointed the same way but by less than the pre-set 0.10 margin (2.86 vs 2.90). The pre-registered decision (B1 kept) stands as recorded; any change to it now would be informed by test data and must be reported as such. B3: 53.5M parameters (B1 7.3M), 4-6 ms per line at batch 8 on the RTX 3070.

### ARCH-SEL override (2026-12-19): researcher chose B3 after seeing EXP-B3-T
The researcher chose B3 (HTR-VT, 3 seeds, ensemble + character LM, alpha 0.3, beta 2.0) as the model carried into Phase 2, replacing the pre-registered decision (B1). Options offered: carry both into Phase 2 and choose on prescription validation data; keep B1; switch to B3. The choice was made with the IAM test results in view, so: (1) the paper states this; (2) B3's IAM test numbers are reported as the test result of the chosen model with that caveat, and B1's numbers are reported alongside; (3) validation also favoured B3 (2.86 vs 2.90%, held-out halves 2.52/3.26 vs 2.65/3.26), by less than the pre-set margin. Phase 2 test data remain untouched and independent of this choice.

## EXP-C001-B3 and EXP-C002-B3: confidence and calibration of B3 (planned 2026-12-19, before running)
As registered under ARCH-SEL ('also reported'): the EXP-C001 and EXP-C002 analyses, unchanged, on B3 seeds 1-3, validation only. Input: each seed's cached validation log-probs (`runs/EXP-DEC-cache`, greedy decode checked equal to predictions_val.tsv). Code: `--from_cache` option added to both scripts; the calibration script after this change reproduces EXP-C002 byte for byte on B1. Same scores, metrics, writer halves and thresholds as for B1.

### EXP-C001-B3 and EXP-C002-B3 results (2026-12-19)
Reports: `research/results/EXP-C001-B3/`, `EXP-C002-B3/` (title line of each report.md corrected from the script's fixed "final B1" text). All seeds' greedy decodes matched predictions_val.tsv.
| Validation, mean of 3 seeds | B1 | B3 |
|---|---|---|
| Word AURC, best score | 3.29% (W-prod) | 3.66% (W-charmin) |
| Word coverage at 5% risk | 79.0% | 79.7% (W-charmin) |
| Raw word ECE (held-out halves) | 9.77% | 5.02% |
| Word temperature | 2.10-2.15 | 1.05-1.08 |
| Adopted calibrator (must halve ECE) | temperature (1.43%) | none (temperature 4.54%, Platt 2.76%) |
| Line L-ctc vs L-charmin AURC | 41.3 vs 43.3 (L-ctc best) | 45.6 vs 40.3 (L-charmin best) |
| Raw line L-ctc mean P vs exact | 0.63 vs 0.34 (over) | 0.14 vs 0.36 (under) |
| Label-free threshold, 5% target | 5.05% (temperature) | 4.17% (Platt), 6.61% raw |
Conclusion: the B1 calibration findings are model-specific; for B3 the defaults are W-charmin and Platt scaling. Phase 2 must re-check confidence on prescription data.

## PHASE 2 starts (2026-12-19): protocol pre-registered in research/11_phase2_protocol.md
Plan EXP-P0 (zero-shot, choose width factor), EXP-P1 (fine-tune B3 from IAM), EXP-P1s (from scratch, ablation), EXP-P1d (+ Doctor's BD), EXP-P2 (ensemble, lexicon decoding), EXP-P3 (abstention, wrong-real-drug rate), EXP-P-T (one test-A evaluation). All choices on val-A (10% of RxHandBD train).

### EXP-P-DATA (2026-12-19)
`research/scripts/prepare_rx_b3.py`: RxHandBD train-A 4,017 / val-A 446 / test-A 1,115 (23 near-duplicate groups, 46 images, kept on one side); val-A has 276 distinct labels, 93 images whose label is not in train-A. Doctor's BD 3,120 / 780 / 780. ID lists in `research/splits/rxhandbd_*.txt`. A viewed sample showed some crops keep fragments of neighbouring words, and one label ("Ubi Core") that looks written as "UbiCare".

### EXP-P0 result: zero-shot B3 on prescriptions (2026-12-19)
IAM-trained B3, greedy, val-A (446 images). CER % (word accuracy %):
| Seed | f 1.0 | f 1.5 | f 2.0 | f 3.0 | Doctor's BD val |
|---|---|---|---|---|---|
| S1 | 57.3 (1.3) | 54.6 (1.8) | 57.0 (0.9) | 63.3 (0.4) | 61.3 (1.0) |
| S2 | 56.9 (2.5) | 53.3 (2.5) | 56.6 (0.9) | 62.7 (0.2) | 61.8 (1.0) |
| S3 | 48.7 (6.3) | 47.6 (4.7) | 49.7 (3.4) | 57.9 (0.9) | 53.0 (2.8) |
| Mean | 54.3 | **51.8** | 54.4 | 61.3 | 58.7 |
**f = 1.5 fixed** for all later experiments (lowest mean CER, and lowest for every seed). Predictions are near-misses of the right words ("Indiver" read as "gndivel", "Endurex" as "Endusay"), so the pipeline is sound and the gap is domain shift. Zero-shot reading of medicine names is not usable (2-5% exact).

### EXP-P1 pilot and launch (2026-12-19)
First pilot (300 iterations) collapsed because of the new-unit initialisation; fixed and recorded as amendment P-A1 in `research/11_phase2_protocol.md` (also P-A2: from-scratch runs use max lr 1e-3). Second pilot: val-A CER 57.9% at 150 iterations and 33.7% at 300 (word accuracy 15.7%), so the pipeline works; pilot runs discarded. EXP-P1-S1..S3 then EXP-P1s-S1..S3 started by `external/htrvt_patches/run_p1_all.bat` (restart-safe), about 2.8 h per run.

### EXP-P1-S2 interruption (2026-12-19)
The computer was restarted from the Start menu at 20:51 while EXP-P1-S2 was at iteration 17,600. Training resumed at 21:12 from the iteration-16,000 checkpoint (best validation CER 12.38% at iteration 11,500 kept); 1,600 iterations were repeated. No results affected.

## Paper analyses, pre-registered 2026-12-19 (before running; no training, no new model choices)
Purpose: close the reviewer gaps listed in `research/12_paper_audit_phase1.md`. Nothing here changes a model, decoder or calibrator already chosen.

### EXP-C003-T: confidence and calibration on the test set (one read)
- Inputs: cached per-line log-probabilities of the six final single models (B1 L1-S1..S3, B3 S1..S3) on validation and test (`runs/EXP-DEC-cache`); greedy decoding, as in EXP-C001/C002. Decoded text must equal the cached greedy test predictions, or the script stops.
- Fitting: per seed, on all 56 validation writers: word temperature (same 91-value grid) and Platt scaling on W-prod; line temperature and Platt on L-ctc; validation-labelled word thresholds for 2% and 5% risk.
- Measured once on the 161 test writers: word and line ECE (raw, temperature, Platt); AURC of all five scores; realised risk and coverage of (a) the validation threshold transferred and (b) the label-free threshold on test probabilities; writer-bootstrap 95% intervals (10,000 resamples) for the realised risk of the label-free rule.
- Decision rule fixed now: the label-free claim holds on test if, for the calibrator named in the paper for each model (B1 temperature, B3 Platt), realised word risk is at most 1.5x the target for every seed. Whatever the outcome, it is reported.

### EXP-AN2: wrong-word detection as classification (same run as EXP-C003-T)
Positive class = a wrong word. A word is flagged when it is rejected by the label-free 5% threshold. Report precision, recall and F1 of flagging, per model, mean and range over seeds, on test. These are the only places precision, recall and F1 are used.

### EXP-AN1: error breakdowns of the two final systems (saved predictions only)
From `research/results/EXP-DEC1-T/predictions_test_final_system.tsv` and `EXP-B3-T/predictions_test_b3_ensemble_lm.tsv`: CER per writer (distribution, quartiles), CER by line-length tertile, CER by IAM segmentation flag, character substitution counts from edit alignments (top confusions and a confusion matrix over the most frequent characters), and best, median and worst lines for qualitative figures. Paired writer bootstrap for B3 minus B1 within each length tertile. Descriptive; no decision depends on it.

### EXP-AB1: decoding ablation on validation (cached outputs)
For both models: single seeds greedy (mean, SD), single seeds + LM (decoder settings as already selected), ensemble greedy, ensemble + LM. Validation only. Numbers already reported elsewhere must be reproduced exactly; any mismatch is reported.

### EXP-CX1: computational cost (after Phase 2 training frees the GPU)
Parameters, multiply-accumulates per line at the median test line width, peak GPU memory and latency per line at batch 1 and batch 16 (median of 5 timed passes over 500 test lines after warm-up), for single model, 3-seed ensemble, greedy and beam + LM, on the RTX 3070.

### EXP-C003-T result (2026-12-19)
Pre-registered check holds for both models: with the paper's calibrator, label-free word thresholds on test realise B1 5.45% (5.36-5.52 over seeds) and 2.32% for 5% and 2% targets; B3 (Platt) 4.63% and 1.93%. Test word error before abstention: B1 19.99%, B3 18.83%. Word ECE on test: B1 raw 12.43% -> temperature 0.88%; B3 raw 6.33% -> temperature 5.10%, Platt 2.45%. Line ranking on test repeats the validation reversal: B1 L-ctc best (AURC 45.8 vs L-charmin 47.9), B3 L-charmin best (45.6 vs L-ctc 48.1). Wrong-word detection at the 5% label-free threshold (EXP-AN2): B1 temperature precision 56.8%, recall 80.4%, F1 66.6%; B3 Platt 47.6 / 83.5 / 60.7. Full tables: `research/results/EXP-C003-T/report.md`.

### EXP-AN1 result (2026-12-19)
Reproduces 4.53% (B1) and 4.18% (B3). B3 is worse than B1 on the shortest third of lines (< 39 characters: 4.92% vs 4.47%, +0.45 points, 95% CI [+0.13, +0.82]) and better on the longest third (>= 45: 4.11% vs 4.94%, -0.83, [-1.42, -0.35]). The worst 10% of writers produce about 40% of all errors for both systems. Lines flagged as segmentation errors by IAM have about twice the CER (B1 7.57%, B3 6.86%). B3 makes fewer deletions (933 vs 1,341) and more insertions (790 vs 549). The overall paired test here gives p = 0.014 (bootstrap implementation in this script); the paper keeps p = 0.017 from EXP-B3-T. Tables: `research/results/EXP-AN1/report.md`.

### EXP-AB1 result (2026-12-19)
All four previously reported values reproduce (B1 ensemble greedy 3.19%, ensemble+LM 2.90%; B3 3.52%, 2.86%). New cells: single seed + LM lowers CER from 3.75 to 3.55% (B1) and 3.56 to 3.03% (B3), so most of B3's full-system gain comes from the LM and almost none from averaging seeds. One unexpected result: for B1, beam search without the LM on the averaged posteriors is worse than greedy (3.53% vs 3.19%). Diagnosis on validation: 211 extra insertions relative to greedy, 150 of them doubled letters. Averaging three seeds whose CTC peaks fall on different frames leaves blank-separated repeats, and prefix search, which sums over alignments, reads them as two characters; greedy decoding does not, and the LM suppresses them. Single-seed beam without LM equals greedy (3.15 vs 3.14% on the first 300 lines). Reported as found; no setting changed.

## EXP-CVL1: second dataset (CVL), registered 2026-12-19 before download finished
Approved by the researcher on 2026-12-19 ("Yes, add CVL"; download approved separately). Purpose: reviewer concern 1 in `research/13_reviewer_report_phase1.md`, whether the confidence findings hold beyond IAM.
- Data: CVL database v1.1 (Kleber et al., ICDAR 2013), Zenodo 10.5281/zenodo.1492267, `cvl-database-1-1.zip`, md5 9cf3cdcd177f1ff26ac5c085382e5b4f. Licence CC BY-NC 4.0; kept out of git. English texts only (the German text has characters outside the IAM alphabet); any English line with a character outside the 79-character IAM training alphabet is excluded and counted.
- Split: the database's own train part (27 writers) is the CVL calibration set; its test part (283 writers) is the CVL test set. If the zip has no such split, writers are split 1:9 by sorted writer ID, fixed before any model output is seen.
- Models: the six final single models and the two final systems, unchanged (no CVL training, decoder weights as fitted on IAM validation). Line images are converted to grey level and fed through each model's own IAM preparation; nothing is tuned on CVL. Inference on the GPU in the same precision as on IAM, after Phase 2 training frees it.
- Q1 recognition: CER, WER, line accuracy of single seeds (mean, SD), ensembles and ensemble + LM, on CVL test; paired writer bootstrap of HTR-VT minus CNN (full systems). Descriptive; no model choice depends on it.
- Q2 transfer of IAM calibration: calibrators and label-free thresholds fitted on IAM validation applied to CVL test. Reported whatever the result.
- Q3 refit on CVL: calibrators fitted on the CVL calibration set, label-free thresholds on CVL test probabilities. The label-free claim holds on CVL if realised word risk is at most 1.5x the target (5% and 2%) for every seed, with each model's paper calibrator (CNN temperature, HTR-VT Platt).
- Q4 model-specific behaviour (the paper's C4): it replicates on CVL only if both hold on CVL test: (a) L-ctc has lower line AURC than L-charmin for the CNN and higher for HTR-VT, for every seed; (b) after fitting on the CVL calibration set, temperature scaling gives lower word ECE than Platt for the CNN, and Platt lower than temperature for HTR-VT, in the seed mean. If either fails, the paper says the finding did not replicate on CVL.
- Line labels: built from the database's own word-level ground truth in reading order; the construction is recorded and checked on 50 random lines by eye before any model is run.

## EXP-C004 / EXP-C004-T: confidence of the full systems (ensemble + LM), registered 2026-12-19
Purpose: reviewer concern 2 (confidence was studied on single greedy seeds, but the reported systems are ensemble + beam + LM). No training.
- Output: the final system's hypothesis for each line (cached ensemble posteriors, beam 16, LM weights as fitted on IAM validation). Characters are aligned to frames by CTC forced (Viterbi) alignment of the hypothesis on the averaged posteriors; s_c = max over the character's aligned frames of the averaged posterior of that character.
- Scores: W-prod and W-charmin from s_c; line scores L-charmin and L-ctc (averaged-posterior CTC probability of the hypothesis, length-normalised for ranking, unnormalised as P(line exact)).
- Calibration: temperature applied to the averaged log-posteriors (91-value grid) and Platt on raw W-prod, fitted on all IAM validation writers; held-out writer halves reported on validation as in EXP-C002.
- EXP-C004-T, one test read after the validation numbers are recorded: the label-free claim holds for the full systems if realised word risk on test is at most 1.5x the target (5%, 2%) for the calibrator with the lower held-out validation ECE, for each model. Wrong-word precision, recall and F1 at the 5% label-free threshold are reported.

### EXP-C004 / EXP-C004-T results (2026-12-19)
Full systems reproduce their CER (validation 2.90% / 2.86%, test 4.53% / 4.18%); Viterbi alignment never failed. Held-out validation word ECE: CNN raw 10.5%, temperature 11.2%, Platt 4.3%; HTR-VT raw 22.5% (underconfident, fitted T = 0.81), temperature 20.2%, Platt 3.0%. Platt chosen for both by the registered rule.
Test (one read): **the label-free claim holds for the CNN system and fails for the HTR-VT system.** CNN with Platt: 5.55% realised risk for a 5% target (coverage 61.5%, writer CI 4.81-6.34), 2.85% for 2% (44.8%). HTR-VT with Platt: 6.06% for 5% (47.0%, CI 5.23-6.95) and 3.28% for 2% (coverage 4.4%), above the 1.5x bound at the 2% target. Word ECE on test after Platt: 4.63% and 2.83%.
Posterior-based word confidence is much weaker for the full systems than for single greedy models: at the 5% label-free threshold the CNN system flags 38.5% of words with precision 30.6% and recall 77.5% (single models: 28.3%, 56.8%, 80.4%); HTR-VT 53.0%, 21.1%, 79.7%. Words the LM corrected keep low acoustic posteriors and are flagged though correct. Line ranking: CNN L-ctc 41.2 vs L-charmin 43.6 (test); HTR-VT 42.3 vs 42.1, so the HTR-VT single-model reversal is not visible in the full system. Reported as found; implication for Phase 2: the confidence of an LM- or lexicon-decoded system must include the decoder's score, not only the recogniser's posteriors.

### EXP-CVL1 amendment A1 (2026-12-20, after download and audit, before any model output on CVL)
Audit of `cvl-database-1-1.zip` (md5 verified): 310 writers (train part 27, test part 283, as registered), 13,473 line images, 99,904 word images. The database's readme gives the licence as CC BY-NC 3.0 (Zenodo page: 4.0); both are non-commercial, data stays out of git. Texts are numbered 1-4 and 6-8; text 6 is the German Faust passage (excluded as registered), text 3 contains the word "Mailüfterl" (lines with it are excluded by the alphabet rule).
Ground truth exists only per word, in file names (`writer-text-line-word-label.tif`). The labels contain letters, the digits 1, 5 and 9, apostrophe and hyphen, and no other punctuation, although commas, full stops and quotation marks are written on the pages (checked by eye on lines 0001-1-1 and 0001-7-0). 1,266 lines skip word positions; on the inspected line the skipped positions are detached commas, segmented as words and left unlabelled.
Amendments, fixed before any CVL output is seen:
- Line label = the line's word labels joined by single spaces in word-index order. Lines with skipped positions are kept. Line images without word labels are dropped and counted.
- Scoring on CVL: every character other than letters, digits, apostrophe, hyphen and space is deleted from the hypothesis, spaces are collapsed, then CER/WER/line accuracy as on IAM. The same normalisation is applied to the reference (it changes nothing there).
- Word confidence on CVL: a hypothesis word's score is computed over its kept characters only; words empty after normalisation are dropped; correctness is judged after normalisation.
- The 50-line visual check of labels against images is done on a fixed random sample (seed 0) before any model is run.
- Built by `research/scripts/prepare_cvl.py` (summary in `data/processed/cvl/summary.json`, local only). Calibration set: 1,327 lines, 27 writers, 10,292 words, 55,960 characters. Test set: 8,847 lines, 283 writers, 68,137 words, 376,754 characters. Dropped: German text 216 + 2,244 lines; outside the IAM alphabet 69 + 737; no word labels 12 + 21. Kept lines with skipped (unlabelled punctuation) positions: 520 + 495.
- 50-line visual check (seed 0, done 2026-12-20 before any model output): 47 of 50 labels match the ink apart from the expected missing punctuation. Three problems: 0390-1-4 is labelled "with" where the writer wrote "without" (the label follows the source text, so some CVL labels describe the printed passage, not the ink); 0255-3-9 labels the hyphenated "Volltransistor-Rechenautomat" as two words with a space; 0027-2-0's line image contains ink from the next line. Labels are used as distributed; this label noise is reported as a limitation of the CVL numbers.

### EXP-P1 / EXP-P1s results (2026-12-20, validation-A only; `research/results/EXP-P1`)
All six runs finished (20,000 iterations each; EXP-P1-S2 resumed once after an interruption, logged above). Best checkpoints: P1 iterations 8,000/11,500/10,000; P1s 14,000/10,000/11,500.
- P0 (IAM model, no prescription training): CER 51.83%, word accuracy 2.99%.
- P1 (fine-tuned from IAM): CER 12.36% (12.64/12.38/12.05), word accuracy 57.62%, case-folded 68.24%, unseen-name word accuracy 16.14%.
- P1s (same training from random initialisation, lr 1e-3 per P-A2): CER 14.53% (14.92/13.81/14.86), word accuracy 55.83%, unseen-name 9.82%.
- Paired image bootstrap (seeds pooled): P1 - P0 CER -39.47 points [-41.88, -37.09], p < 0.0001 -> P1 adopted as registered. P1 - P1s CER -2.18 points [-3.23, -1.13], p < 0.0001; word accuracy +1.79 [-0.97, +4.63] (not significant).
- Correction (same day): the 95 unseen images above is wrong, and so is the explanation first written here. Cause: two validation label files (P1672, P1875, "Zollium  ") and 28 train-A label files end in spaces. HTR-VT normalises whitespace in training targets, but the training script reads validation references raw, so these references kept the spaces. See amendment P-A3 and EXP-P1-R1.
- Reading: IAM pre-training lowers character error on prescriptions by about 2 points and every P1 seed beats every P1s seed, but whole-word accuracy is not separated at this validation size. Unseen-name accuracy is low for both (16% vs 10%), which is the motivation for lexicon decoding in EXP-P2.

### Phase 2 amendment P-A3 (2026-12-20, after EXP-P1 validation, before any test-A or Doctor's BD read)
RxHandBD label files can end in spaces (2 in val-A, 28 in train-A). HTR-VT trains on whitespace-normalised labels (`" ".join(label.split())`), but `train_b3.py` read validation references raw, so a correct "Zollium" scored two deletions and no exact match, in every run and every checkpoint alike. From now on every RxHandBD and Doctor's BD reference is whitespace-normalised the same way before scoring; predictions are not changed. Checkpoint selection is not redone: the error added the same 4 characters to every checkpoint's reference.
EXP-P1-R1 (`research/results/EXP-P1-R1`, same script with `--normalise-refs`; EXP-P1 kept): P0 CER 51.78%, word accuracy 2.99%; P1 CER 12.21% (12.50/12.23/11.91), word accuracy 58.00%, case-folded 68.61%, unseen-name (93 images) 17.20%; P1s CER 14.39%, word accuracy 56.13%, unseen-name 10.04%. P1 - P0: CER -39.57 [-41.98, -37.18]; P1 - P1s: CER -2.18 [-3.23, -1.14], p < 0.0001, word accuracy +1.87 [-0.97, +4.71]. Conclusions unchanged.

### EXP-CVL1 amendment A2 (2026-12-20, after caching, before any CVL metric was computed)
Inference for the six models on both CVL sets finished (CNN 1.9-2.2 ms/line, HTR-VT 4.9-7.3 ms/line, batch 8 or the run's eval batch; on the GPU the CVL input path reproduced 64 IAM validation lines exactly, max probability difference 0.0). The evaluation script stopped at its consistency check: for 14 of 26,541 CNN test lines (seed 1: 3, seed 2: 2, seed 3: 9; none for calibration lines or HTR-VT) greedy decoding of the stored float16 log-probabilities differs from the float32 greedy text saved at inference. Every such line has an exact top-2 tie after float16 rounding. Fix: the check counts these lines instead of stopping. Single-seed recognition (Q1) uses the float32 greedy text (the model's actual output); confidence analyses (Q2-Q4) and ensembles use the float16 log-probabilities, as on IAM. The count is written to the report.

### EXP-CVL1 results (2026-12-20; `research/results/EXP-CVL1`)
CVL test, 8,847 lines, 283 writers, no CVL training. Float16 tie lines (A2) in the report.
- Q1: single seeds CER 9.45-9.62% (both architectures); CNN ensemble + LM 7.58% [7.00, 8.21], WER 24.32%; HTR-VT ensemble + LM 7.82% [7.21, 8.49], WER 23.92%. HTR-VT minus CNN: +0.24 points [+0.10, +0.39], p = 0.0012, HTR-VT better for 107/283 writers. The IAM ranking of the two systems reverses on CVL for CER (WER slightly favours HTR-VT).
- Q2/Q3: after refitting on the CVL calibration set, the label-free rule does not hold for either model (CNN temperature at the 2% target realised 4.33%; HTR-VT Platt at the 5% target realised 9.60%). Pre-registered verdict: does not hold.
- Q4: (a) L-ctc ranks better than L-charmin for every CNN seed and worse for every HTR-VT seed; (b) CVL-fitted word ECE: CNN temperature 1.60% < Platt 3.39%; HTR-VT Platt 4.31% < temperature 7.54%. Pre-registered verdict: replicates.

### EXP-P2 / EXP-P2-SEQ / EXP-P3 results (2026-12-20, val-A only; `research/results/EXP-P2`, `EXP-P2-SEQ`, `EXP-P3`)
- EXP-P2 (frame-averaged ensemble): ensemble greedy word accuracy 53.36% (below each single seed; diagnosis in protocol P-A5); best hybrid (delta 8) 66.82%.
- EXP-P2-SEQ (sequence-level ensemble): greedy 60.31%, CER 11.78%; lexicon-forced 66.37%; hybrid delta 8 **67.26%** (case-folded 77.58%, CER 10.53%, unseen names 21.51%), +6.95 points over sequence-ensemble greedy [+4.48, +9.64]. Adopted. Wrong-real-drug outputs: 11.43% (greedy) -> 17.26% (adopted) -> 23.54% (forced).
- EXP-P3: AURC (case-folded errors) S1 candidate posterior 24.49%, S2 seed agreement 15.52%, S3 mean log-likelihood per character 13.27%, S4 margin 24.23%; oracle 2.75%. S3 adopted, Platt-calibrated on val-A (ECE 3.72%). Risk 22.42% at full coverage, 15.97% at 80%, 13.78% at 70%, 13.45% at 50%; wrong real drug among accepted stays near 12%. Label-free thresholds give 0% coverage at the 5% target and 6.95% at 10% (two-fold val-A: similar), i.e. the rule abstains rather than meet a target it cannot reach.

### EXP-P1d result (2026-12-20, val-A, references whitespace-normalised per P-A3)
Three seeds fine-tuned from IAM B3 on train-A + Doctor's BD train (7,137 images). Best val-A CER 12.37 / 12.63 / 12.17% (iterations 9,000 / 15,500 / 9,500), mean 12.39%, exact-word accuracy 58.00%. EXP-P1: 12.21%, 58.00%. Rule (adopt if val-A CER improves by >= 0.5 points): **not adopted**; P1 seeds remain the final recognisers. Adding Doctor's BD did not help RxHandBD reading.

### EXP-P-T: the single test read, started 2026-12-20 after all choices were fixed
Configuration fixed on val-A: EXP-P1 seeds 1-3; sequence-level ensemble; hybrid lexicon decoding, delta 8 (`research/results/EXP-P2-SEQ/settings.json`); confidence = per-character likelihood with the val-A Platt fit (`research/results/EXP-P3/fit.json`). Applied once to RxHandBD test-A (1,115 images) and once to the Doctor's BD test set (780 images), with references whitespace-normalised. Nothing is chosen on these results.

### EXP-P-T results (2026-12-20; `research/results/EXP-P-T`)
**RxHandBD test-A (1,115 images; 584 = 52% with a label absent from train-A, against 21% in val-A; 76.0% of references are lexicon entries, case-folded, against 85.0% in val-A).**
- Single seeds, greedy: CER 27.84 / 28.42 / 28.01%, exact 34.53 / 33.81 / 33.90% (val-A: 12.21% / 58.00%).
- Sequence-ensemble free reading: CER 27.24%, exact 35.43%, case-folded 53.63%, WRD 16.77%.
- Adopted (hybrid, delta 8): CER 26.25%, exact **39.55%**, case-folded **60.45%**, unseen names 24.32%, **WRD 29.78%**; +4.13 exact points over the free reading [+2.51, +5.74]. Forced lexicon: exact 36.41%, WRD 43.59%.
- Seen vs unseen names (adopted): seen (531) exact 56.3%, case-folded 78.0%; unseen (584) exact 24.3%, case-folded 44.5%. (Correction, same day: this line first compared the 78.0% with val-A's overall 77.58%, which is not like for like; val-A seen names are read at 89.8% case-folded. See EXP-P-AN1.) Case-only errors (free reading): 203 images; test-A labels are Title case more often than train-A (82.8% vs 70.3%).
- Confidence (val-A choice, per-character likelihood + val-A Platt): ECE 13.64% (val-A 3.72%); risk 39.55% at full coverage, 32.96% at 80%, 29.36% at 70%; WRD among accepted 22.56% at 70%. AURC: seed agreement 28.81% < per-character likelihood 32.01% < margin 43.53% ~ candidate posterior 43.47% (the val-A ranking of the first two is reversed). Label-free thresholds accept 0% (5% target) and 1.5% (10% target).
**Doctor's BD test (780 images; no Doctor's BD training, P1d not adopted; every reference is a lexicon entry).**
- Free reading: CER 29.29%, exact 17.69%, WRD 2.18%. Adopted: CER 20.73%, exact 47.82%, case-folded 65.51%, WRD 23.46% (+30.13 exact points [+26.92, +33.46]). Forced lexicon: exact 51.67%, WRD 29.62%.
- Confidence: ECE 14.64%; risk 34.49% -> 24.54% at 70% coverage -> 23.33% at 50%; WRD among accepted 23.46% -> 8.79% at 70% -> 5.64% at 50%; per-character likelihood has the lowest AURC (22.45%).
**Reading.** Val-A, drawn from the official training set, shares most of its names with train-A and overstates accuracy on the official test set, which is half unseen names. (Corrected by EXP-P-AN1: the name mix explains most of the overall gap, but seen names are read worse on test and unseen names better.) Lexicon decoding helps accuracy on both test sets and raises the wrong-real-drug rate on both; validation calibration does not transfer to test-A.

### EXP-P-AN1: name mix and the val-A / test-A gap (2026-12-20, post-hoc, descriptive; `research/results/EXP-P-AN1`)
Defined after EXP-P-T; no model or setting is chosen by it. Val-A accuracy and wrong-real-drug rate per stratum (name seen / unseen in train-A), reweighted to the test-A mix (47.6% seen), stratified bootstrap 2,000.
- Adopted decoder: case-folded accuracy val-A 77.6% -> reweighted 59.1% [54.2, 64.7], test-A 60.4%; WRD 17.3% -> 28.4% [22.7, 33.5], test 29.8%; exact 67.3% -> 49.0% [44.3, 54.0], test 39.6% (the remaining exact-match gap is consistent with the case shift: 203 case-only errors).
- Per stratum the two sets differ in opposite directions: seen names case-folded 89.8% (val) vs 78.0% (test); unseen 31.2% (val, n = 93) vs 44.5% (test). The overall match is partly these shifts cancelling; RxHandBD has no writer IDs, so a writer shift cannot be checked.
