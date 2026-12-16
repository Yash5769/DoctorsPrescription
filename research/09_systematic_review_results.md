# Systematic literature search: results (2026-12-16)

Protocol: [08_systematic_search_protocol.md](08_systematic_search_protocol.md). Files: `litsearch/2026-12-16/`
(`raw/` responses with query strings and times, `search_log.json`, `candidates.tsv`, `title_screening.tsv`,
`screening.tsv`, and the two decision scripts). Single screener (AI-assisted screening); no second reviewer.

## Flow (PRISMA-style)
| Step | Records |
|---|---|
| Retrieved: OpenAlex 1,815 (caps hit for Q2, Q5, Q6), PubMed 261, arXiv 124, Semantic Scholar 1 | 2,201 |
| Unique after de-duplication (DOI, then normalised title) | **1,682** |
| Excluded at title: T (off-topic) 1,436; T2 (application whose subject is not recognition) 40 | 1,476 |
| Abstracts screened | 206 |
| Excluded at abstract: E1 1, E2 8, E3 1, E4 1, E5 (no abstract) 30 | 41 |
| **Included** | **165** (RQ1 110, RQ2 44, RQ3 15, RQ4 4, RQ5 4; a record can serve several) |
| Full text or publisher page read for deciding records (delegated reader + Semantic Scholar + web search) | 13 attempted, 7 informative |

Source problems: Semantic Scholar refused 5 of 6 queries (HTTP 429, no key) and contributes 1 record; OpenAlex reached
its 400-record cap on Q2, Q5, Q6; attempt 1 failed partly and is not used (see protocol, Deviations). Off-topic noise
was high: "CTC" also matches circulating tumour cells, "handwriting" matches Parkinson's and dementia screening.

## Key included studies (extraction)
Level: **F** = full text or repository read; **A** = abstract; **S** = secondary source (Semantic Scholar TLDR, search snippet).

| ID | Study | Task, data | Confidence / calibration / abstention | Drug-safety measure | Level |
|---|---|---|---|---|---|
| R1518 | Bertolami, Zimmermann, Bunke 2006, PRL | Offline handwritten **text lines, IAM**, HMM recogniser | Rejection strategies; new confidence measures beat normalised likelihood and n-best baselines | – | S |
| R1570 | Zimmermann et al. 2004, ICPR | Offline handwritten sentences, IAM, HMM + bigram LM | Three rejection strategies from candidate lists | – | A |
| R0866 | Ayllón, Castellanos, Calvo-Zaragoza 2024, ICDAR | Calibration of state-of-the-art **HTR** models and calibration techniques | Calibration analysed and improved; details **unread** (paywall) | – | S |
| R1131 | Zhu et al. 2019, ICONIP | Calibration of a recurrent text-recognition network | Probability calibration for sequential text recognition | – | S |
| R0051 | 2023, LNCS (scene text) | Several scene-text recognisers | Consistently **overconfident**; word-level calibration, sequence-level extensions reduce calibration error up to about 7× | – | A |
| R0283 | 2021, ACM MM | Scene text and speech | Context-aware selective label smoothing for calibration | – | A |
| R0851 | Liu, Chen, Yin, Liu 2024, ICDAR | Handwritten **Chinese text** recognition | Context-aware confidence estimation for rejection | – | title only (E5) |
| R1393, R1330 | 2011, 2013 (ICDAR, IJDAR) | Handwritten Chinese text | Confidence transformation of classifier outputs (sigmoid, softmax, D-S), fitted by cross-entropy on validation | – | A / title |
| R1569, R1594, R1596, R1580, R1394, R1421 | 2002–2011 | Handwritten words, sentences, characters | Rejection thresholds (global, class-, hypothesis-dependent); confidence post-processing; ROC of reject vs accept | – | A |
| R0094, R0186, R0467, R0471 | 2025–2026 | VLM-based OCR, scene text | Abstention: black-box geometric probes, latent probes, selective routing, refusal gating | – | A |
| R0083 | 2026, South Sudan | Residual U-Net HTR on prescriptions + clinical lexicon snapping | **Flags high-risk transcriptions** (AUC 0.96, summary-sourced); notes that forcing out-of-lexicon terms to plausible drugs is dangerous | WER 8.5% → 3.2%; **no wrong-drug rate**; no calibration or risk–coverage | F (summary) |
| R0086 | ocr-lasa-safety 2026 (code release; manuscript in preparation) | **Doctor's BD and RxHandBD** (our datasets); LoRA fine-tuning of an OCR model; TrOCR baseline | Training-time margin-ranking and severity-weighted losses; **no abstention** | **Confusable wrong-drug rate**; reduction holds over 5 seeds but costs correct reads; did not replicate on a second dataset | F (README) |
| R0023 | Karunathilaka et al. 2026, ISIEA review | 20 studies, OCR vs post-OCR correction | – | "Raw OCR silently propagates approximately 59% of valid-but-wrong-word errors" (basis unread) | A |
| R0036 | RxScribe Bench 2026 (arXiv) | VLMs on Indian prescriptions | Benchmark withholds results under low evidence (not model abstention) | Hallucination axis for fabricated drugs | A |
| R0035 | Rosheta 2026 (arXiv) | 2,000 Egyptian prescriptions, pharmacist gold | None | Wrong names resolve to real drugs (qualitative); best VLM 35.3% F1 vs pharmacists 94.3% | A |
| R0006 | On-device reader 2026 (arXiv) | 49 photos of 15 synthetic prescriptions | OCR confidence gate (method not given) + rule backstop | Unsafe outputs 45 → 1 | A |
| R0025 | PACCF 2026 | Multi-engine OCR fusion on prescriptions | Confidence used to fuse engines; **no abstention or calibration** | – | A |
| R0074, R0261, R0050, R0173 | 2022–2026 | Prescription word recognition + dictionary / fuzzy matching | – | Accuracy only | A |
| R0014 | Paul et al. 2023 | 9,645 private prescriptions, doctor-disjoint | – | Medicine-name Jaccard | A (earlier T) |
| R0585 | BCD-Dataset 2026, SIBGRAPI | 13,916 Brazilian clinical-form text lines (HTR) | – | – | A |

Pattern across the 110 RQ1 records: mostly closed-vocabulary word classifiers or app pipelines on small, often
self-collected sets; we found none that reports writer- or doctor-independent splits apart from Paul et al., none that
reports calibration, and none that reports risk–coverage of medication-name recognition.

## Answers
- **RQ1 (prescription methods and data).** Many systems, little rigour. Public word-level sets are RxHandBD and
  Doctor's BD (ours); new page-level benchmarks appeared in 2026 (Rosheta, RxScribe Bench, BHCP-DOC) and a clinical
  line-level HTR set (BCD). Evaluation is mostly accuracy on closed vocabularies.
- **RQ2 (rejection, confidence in text recognition).** Long-established: rejection for handwritten characters, words,
  sentences and **IAM text lines** (2004–2006, HMM era); confidence transformation for Chinese text (2011–2013, 2024);
  recent abstention work targets VLM-based OCR. We found no study of risk–coverage for deep CTC line recognisers on IAM
  with label-free thresholds for new writers; this is a narrow absence, not a broad gap.
- **RQ3 (drug-name correction, wrong-drug substitution).** Lexicon or fuzzy-match correction is common. In 2026,
  wrong-drug substitution became an explicit target: ocr-lasa-safety measures a confusable wrong-drug rate on our two
  datasets and reduces it by training changes; a review quantifies silent valid-but-wrong errors; the South Sudan study
  flags high-risk transcriptions. None uses calibrated abstention to control wrong-drug substitutions or compares
  correction strategies at equal coverage.
- **RQ4 (calibration of CTC / sequence recognisers).** Addressed: scene-text calibration (2023), recurrent text
  recognition (2019), HTR models (2024, details unread), sequence label smoothing (2021). Our finding that CTC HTR is
  overconfident and fixable by temperature scaling is **expected, not new**.
- **RQ5 (synthetic data for medical handwriting).** Only GAN augmentation of word images and generic post-processing;
  nothing on synthetic drug-name pretraining for unseen names.

## Verdict on candidate gaps (01_literature_review.md, section 5) and on our results
| Gap / claim | Verdict | Evidence |
|---|---|---|
| G1: calibrated reject option for medication-name recognition, seen vs unseen names | **Partly addressed** | Rejection in HTR is old (R1518, R1570); HTR calibration exists (R0866); prescription high-risk flagging exists (R0083). Not found: calibrated risk–coverage for drug names, seen/unseen split, label-free thresholds on new writers |
| G2: lexicon correction producing a different valid drug; can abstention limit it? | **Partly addressed, contested** | Wrong-drug rate measured on our datasets (R0086, training-loss approach, manuscript in preparation); silent valid-but-wrong errors (R0023). Not found: abstention-based control or equal-coverage comparison |
| G3: dataset artefacts (duplicates, label conflicts, closed vocabulary, crop distortion) on public prescription sets | **Not found** | R0086 notes non-replication across datasets, without an audit |
| G4: synthetic drug-name pretraining for unseen names | **Not found** | Only GAN augmentation (R0049, R0112) |
| G5: doctor-independent adaptation | Not feasible with public data | Paul et al. only (private data) |
| Our EXP-C002 "CTC HTR overconfident; temperature fixes it" | **Not new** | R0866, R1131, R0051; cite as replication on our model |
| Our EXP-C001 "CTC sequence probability beats frame average for line rejection" | **Probably not new as a principle** (likelihood-based confidence measures compared in R1518, HMM era; CTC word confidence in speech, R0934) | A CTC-specific, risk–coverage comparison on IAM was not found |
| Our EXP-C002 "label-free thresholds on unseen writers from calibrated probabilities" | **Not found** | Candidate supporting contribution |
| H1: confidence-aware lexicon correction yields fewer wrong-drug substitutions than nearest-neighbour correction at equal coverage, for unseen names | **Not found; still open** | Closest: R0086 (training losses, no abstention), R0083 (no wrong-drug rate) |

## Consequences for the paper
1. The IAM confidence and calibration results become **supporting evidence** (replication on our recogniser,
   method validation), not the headline. Cite R1518, R0866, R1131, R0051.
2. The defensible contribution narrows to the prescription setting: **calibrated abstention as a control for
   wrong-drug substitutions**, evaluated at equal coverage against plain and nearest-neighbour lexicon correction,
   separately for seen and unseen medication names, with label-free thresholds for new writers (H1 + G1), and an
   artefact audit of the public sets as the evaluation protocol (G3).
3. **Timing risk:** R0086 works on the same datasets and the same harm (wrong drugs) and has a manuscript in
   preparation. Our angle (abstention and calibration rather than training losses) is distinct, but the window is
   short.

## Must read before any novelty claim (E5 or paywalled)
R0866 (Ayllón et al. 2024, HTR calibration: which models, datasets, techniques, whether abstention is studied);
R0851 (Liu et al. 2024, context-aware rejection); R1518 (full results); R1131; R0086 manuscript when released;
R0023 (basis of the 59% figure); R0083 full text (how "high-risk" is defined).

## Limitations of this search
Single screener; titles screened by one pass; Semantic Scholar effectively missing; three OpenAlex queries capped at 400
by relevance; IEEE Xplore, ACM DL and Springer reached only through OpenAlex metadata; 30 records without abstracts
excluded (E5), of which the decisive ones are listed above; full texts mostly unread.
