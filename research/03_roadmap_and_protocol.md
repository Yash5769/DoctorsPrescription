# Roadmap and evaluation protocol

## Objectives
1. A reproducible, writer-independent HTR baseline on IAM comparable with published results.
2. Transfer to prescription words and pages, evaluated at word and entity level.
3. A system that abstains on uncertain or illegible entries. It never recommends, prescribes or changes medication, and is not validated for clinical use.

IAM results and prescription results are always reported separately.

## Stages and exit gates

| Stage | Work | Exit gate | State |
|---|---|---|---|
| 1 | Literature, dataset and licence checks, roadmap | Register and first review written; systematic search still open | **First pass done** |
| 2 | Acquire IAM; checksums; EDA (writers, lengths, characters, image sizes); save split IDs | Counts match source; zero writer overlap; licence copy saved | **Done** (label review and noise statistics still open) |
| 3 | Config-driven pipeline, tests, B1 baseline | Can overfit 100 lines to near-zero CER; same seed reproduces | **Done**: see [06_baseline_design.md](06_baseline_design.md) |
| 4 | Train B1–B2, error analysis | B1 test CER at most about 1 point above 4.62, or the gap explained | **Run; gate not met** (test CER 6.63%, gap only partly examined: [07](07_issues_and_impact.md)) |
| 5 | B3, ablations, tuning on validation only (B2 and B4 cancelled by the researcher, 2026-12-16) | 3 seeds each, intervals reported | **In progress**: augmentation (ABL-AUG1, adopted), schedule (ABL-SCHED1, not adopted), preprocessing screen (ABL-PRE1, none promoted), seed ensemble and character LM decoding (EXP-ENS1/LM1, adopted) done; B3 training |
| 6 | Prescription data: raw RxHandBD, page sets, label review, ethics record; **fresh Indian collection** (training, validation and sealed test, doctor-disjoint; protocol [10](10_fresh_test_collection_protocol.md)) | Provenance and permission recorded for every set; Indian collection approved by an ethics committee or exempted | **Started 2026-12-16**: RxHandBD raw audited (EXP-A005), Bangladeshi and Indian drug lists acquired (EXP-A006, A007), collection protocol drafted; nothing collected yet |
| 7 | Domain adaptation; lexicon; confidence | Pre-registered comparison with Stage 6 baseline | – |
| 8 | Full evaluation and ablations | Every table traces to an experiment ID | – |
| 9 | Paper | Systematic novelty check done; limitations stated | – |

Preprocessing is tested, not assumed: binarisation, denoising and deskewing each get an on/off ablation, because they can remove faint strokes.

## Planned IAM experiments

| ID | Model | Purpose |
|---|---|---|
| B1 | ResNet-style CNN, max-pool, BiLSTM, CTC shortcut, aspect ratio kept | Reference baseline from literature |
| B2 | Existing ConvNeXt-Tiny + BiLSTM + CTC, with fixes | Compare current design fairly |
| B3 | HTR-VT, authors' code | Transformer without external data |
| B4 | TrOCR small or base fine-tune | Pretrained track, reported separately |

Fixes needed before B2: per-sample CTC input lengths (padding currently counts), stride suited to line length, backbone normalisation as an ablation, run configuration saved in checkpoints.

## Protocol
- **Splits:** IAM Aachen lines, writer disjointness verified. Prescription sets have no writer IDs, so no writer-independent claim can be made on them.
- **Test discipline:** choose everything on validation; evaluate test once per final configuration. Past runs already looked at the current prescription test set (see EXP-000), so a fresh held-out set is needed for confirmatory claims.
- **Seeds:** at least 3. Report mean and spread, with bootstrap intervals clustered by writer (IAM) or page (prescriptions). Compare models with paired tests.
- **Never overwrite:** one new directory per run, `runs/<EXP-ID>/` holding config, code commit, environment, split IDs, log, metrics, predictions and checkpoints.

## Definitions
For reference r_i and prediction p_i, with edit distance d:

- CER = Σ d(p_i, r_i) / Σ |r_i|; WER is the same over words. Report case-sensitive, plus case-folded for drug names.
- CTC loss: −log Σ_{π ∈ B⁻¹(y)} Π_t P(π_t | x), where B merges repeats and removes blanks. Feasibility needs T ≥ |y| + number of adjacent repeats.
- Confidence c(x) in [0,1]; accept if c ≥ τ, with τ fixed on validation.
  Coverage φ(τ) = accepted / all. Selective risk R(τ) = wrong accepted / accepted.
  Report risk–coverage curve, area under it, coverage at 1% and 5% risk, and expected calibration error.
- Wrong-drug substitution rate = accepted outputs that are a valid lexicon drug different from the true drug / accepted drug entries.
- Entity precision, recall and F1 for name, dose, frequency, duration, route, once page-level annotations exist.

## Data governance
- Store licence text, source URL, version, download date and SHA-256 per dataset.
- No identifiable patient data in the repository, logs, figures or third-party services.
- Newly collected prescriptions need ethics approval or a documented exemption, and de-identification, before use.
- Clinical labels need review by a pharmacist or clinician; record inter-annotator agreement.

## Compute
RTX 3070, 8 GB. The project's `.venv` has the **CPU-only** PyTorch build. Experiments use `C:\Users\yash\venvs\doctors-gpu` (Python 3.14.0, torch 2.14.1+cu130, torchvision 0.29.1+cu130; list in `data_manifests/env_gpu_requirements.txt`). Run with `PYTHONPATH=src`. Expect mixed precision and gradient accumulation for B3 and B4.

## Paper material checklist
Abstract (last) · introduction · related work (from the review) · gap and hypothesis · method · datasets (from the register) · mathematics (above) · setup · results · ablations · comparison · error and safety analysis · limitations · references.
