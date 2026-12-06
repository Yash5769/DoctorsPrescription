# Stage 3: baseline pipeline design and reasoning

Code: `src/rxpipeline/htr/` (preprocess, iam, augment, model, train, evaluate). Configs: `configs/htr/`. Tests: `tests/htr/` (46 tests).
Run: `PYTHONPATH=src C:\Users\yash\venvs\doctors-gpu\Scripts\python.exe -m rxpipeline.htr.train --config configs/htr/b1_iam.toml --exp_id <ID>`.

## Decisions and why

| Decision | Reason | Evidence |
|---|---|---|
| Split IDs from files (`research/splits/`), not hard-coded | Same lines every run; checksums recorded per run | EXP-A002 |
| Labels from the XML text by default; `lines_txt` selectable | The reference code reads the XML text (natural spacing); `lines.txt` spaces out punctuation, which changes WER a lot. The two agree exactly apart from spacing and quote encoding | EXP-A003b: 8,891 lines differ in spacing only, 0 differ in content |
| Case-sensitive character vocabulary from the training split only | Test characters are a subset of training ones; no information from validation or test | EXP-A002 |
| Preprocessing as switchable options, **off by default** | Images are already clean (background median 255 on average). Skew estimates are within ±0.5° for almost all lines. Binarising raises the black-pixel fraction from 6.6% to 9.2% and changes the image far more than other options. Each option is a hypothesis for an ablation, not a given | EXP-A004 |
| Fixed height 64, width scaled, cap 1,600 px | Height 64 with stride 8 leaves only 3 of 6,482 training lines too short for CTC (stride 16 left 1,171). Lines scaled to height 64 are about 940 px wide, within the cap | EXP-A002, pilot |
| Width stride 8 | A typical line has 43 characters in about 118 frames, so the model has room for blanks between characters | EXP-A002 |
| Residual CNN, column max-pool, 3-layer BiLSTM, CTC shortcut head | Reproduces the best-practice recipe we compare with (aspect ratio kept, max-pool flattening, auxiliary CTC) | Retsinas et al. ablation, 5.93 to 4.62 CER |
| Per-sample sequence lengths and packed LSTM | The earlier ConvNeXt code counted padding as text and ran the recurrent layers over padding, so predictions depended on batch composition | EXP-000b; unit test shows padded frames cannot change valid ones |
| Augmentation on the GPU, seeded | Mild rotation, slant, vertical scale, brightness, contrast, gamma, stroke thickness; avoids distortions that could change a character | tests: seeded, range-preserving |
| CTC loss computed on the CPU (`ctc_on_cpu`) | PyTorch's GPU CTC backward is not deterministic; the CPU one is | EXP-S3-002 vs 003/004 |
| Test split only through `evaluate --confirm_final`, logged | Prevents repeated peeking at the test set | tests |
| New directory per run, IDs never reused, resume only with `--resume` | Never overwrite results | tests |

Differences from the reference code, to keep in mind when comparing: line images come from IAM's own line crops, not from cropping the forms by word boxes at half scale; height 64, not 128 in a 128 × 1024 canvas; batch 16 and the reference's 800-epoch schedule are not reproduced yet.

## Gates for Stage 3

| Gate | Result | Experiment |
|---|---|---|
| Memorise 100 lines (training-subset CER below 2%) | **Passed**: CER 0.00023, 99 of 100 lines exact, 120 epochs, 161 s | EXP-S3-001 |
| Same seed gives same result | GPU with CTC on the GPU: **failed** (runs differ from epoch 1; both reached the same final CER, but weights differ) | EXP-S3-002 vs 001 |
| Same seed gives same result, CTC on the CPU | **Passed**: 120 of 120 epochs identical in every logged field; identical checkpoint hash; no speed loss (152.6 s) | EXP-S3-003 vs 004 |
| Stop-and-resume equals uninterrupted run | **Passed** (4 epochs, all fields identical) | EXP-S3-006 vs 007; unit test |
| Pilot on the full training set | Loss falls; validation CER 0.488, 0.271, 0.254 after 1, 2, 3 epochs. The 3-epoch schedule dropped the learning rate after the first epoch, so this is a speed and sanity check, not a performance result | EXP-S3-005 |
| Throughput | About 105 lines per second, 62 s per epoch, 7.3 M parameters, about 1 GB GPU memory | EXP-S3-005 |

Training-subset CER measures memorisation only. It says nothing about generalisation.

## Known limits
- Batch normalisation statistics include white padding columns in training; mixing widths in a batch changes them slightly. Width bucketing is a Stage 5 option.
- Training length: at about 62 s per epoch, the reference's 800 epochs would take about 14 hours; Stage 4 will use a shorter schedule and report it as such.
- Greedy decoding only; no language model or lexicon.
- Learning-rate instability appeared with constant 1e-3 during the memorisation run (CER briefly rose between epochs 90 and 100). The full schedule uses step decay.
- Preprocessing options are implemented and unit tested and screened with one seed each (ABL-PRE1): none improved validation CER by the 0.10 needed, so none is used.
