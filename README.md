# Handwritten text recognition for medical prescriptions

A research prototype. The current stage builds and studies a reproducible handwritten-line recogniser on the IAM database. Transfer to prescription handwriting comes later.

> **Not for clinical use.** This is a research recogniser. It is not validated on patients and never recommends, prescribes or changes medication. No prescription-understanding result is claimed yet.

**Current report:** [research/report/HTR_results_report.pdf](research/report/HTR_results_report.pdf). It covers datasets, method and all results so far, and you can rebuild it with `research/report/make_report.py`.

## Results so far (IAM lines, Aachen split)

| Configuration | Validation CER (3 seeds) | Test CER |
|---|---|---|
| B1 baseline, 100 epochs | 4.13% ± 0.10 | 6.63% (seed 1) |
| B1, stronger augmentation, 100 epochs | 3.93% ± 0.01 | not evaluated |
| **B1 final: stronger augmentation, 240 epochs** | **3.75% ± 0.03** | **5.86% ± 0.03** (3 seeds; WER 21.15%) |

CER is character error rate (lower is better). The model is a 7.3 M-parameter residual CNN with a BiLSTM and CTC, decoded greedily without a lexicon. The final configuration lowers test CER by 0.77 points against the baseline (paired writer bootstrap, p < 0.0001). The stage target (within about 1 point of the published 4.62% at the same schedule) is still not met. See [research/07_issues_and_impact.md](research/07_issues_and_impact.md) for what is known about the gap.

## Repository layout

| Path | Contents |
|---|---|
| [research/](research/README.md) | Literature review, dataset register, roadmap and protocol, experiment registry, research log, open issues, analysis scripts and their saved results |
| `src/rxpipeline/htr/` | Current IAM pipeline: preprocessing, dataset, augmentation, B1 model, training, evaluation |
| `src/rxpipeline/{preprocessing,models,training}/` | Earlier ConvNeXt word model on prescription crops (exploratory) |
| `configs/htr/` | Training configurations, one per experiment family |
| `tests/htr/` | Pytest suite |

Datasets, run outputs and checkpoints are not in the repository (see `.gitignore`). The [dataset register](research/02_dataset_register.md) says where each dataset comes from, its licence, and how it was checked.

## Running

Packaging is not set up yet (`pyproject.toml` is empty), so run from the repository root with `PYTHONPATH=src`. The GPU environment used for the experiments is listed in [research/data_manifests/env_gpu_requirements.txt](research/data_manifests/env_gpu_requirements.txt).

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/htr
python -m rxpipeline.htr.train --config configs/htr/b1_iam_augstrong.toml --exp_id EXP-NEW-001
python -m rxpipeline.htr.evaluate --run runs/EXP-NEW-001 --split val
```

Training expects IAM 3.0 in `data/raw/iam/` (Zenodo record 19003721). The test split is evaluated only with `--confirm_final`, once per final configuration.

## Licences

IAM, CVL and RIMES are licensed CC BY-NC 4.0, so non-commercial use only. The prescription datasets have their own terms, listed in the dataset register. The code has no licence file yet.
