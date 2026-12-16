# Dataset register (Stage 1 verification, 2026-12-02)

Status: **P** = read on the source page; **S** = search summary only, confirm before relying on it; **L** = measured locally.
No dataset was downloaded in Stage 1. Recheck each licence on the download page and save a copy of it at acquisition.

## General handwriting

| ID | Dataset | Size | Licence / access | Splits and annotation | Status | Decision |
|---|---|---|---|---|---|---|
| DS-IAM | [IAM 3.0 (Zenodo copy)](https://zenodo.org/records/19003721) | 657 writers, 1,539 pages, 13,353 lines, 115,320 words; 300 dpi grey PNG | CC BY-NC 4.0; "non-commercial research"; no registration mentioned | Official writer-independent line task 6,161 / 900 / 940 / 1,861 (500 writers); XML and ASCII | P. FKI site refused connection, so original terms unread | **Primary** |
| DS-CVL | [CVL 1.1](https://zenodo.org/records/1492267) | 310 writers (some sources 311), 7 texts; 4.2 GB full, 1.2 GB cropped | CC BY-NC 4.0; public | No official split stated; word boxes in XML | P (the TU Wien page, per search, says CC BY-NC **3.0**) | Later, cross-dataset test |
| DS-RIMES | [RIMES complete](https://zenodo.org/records/10812725) | 5,605 letters, 12,610 images, 14.8 GB; French | CC BY-NC 4.0; public | Folder ranges, no official train/test stated on page; XML | P. The old a2ialab link refused connection. Line version used in papers (2011) is a [separate record](https://zenodo.org/records/10805048) | Optional, multilingual |
| DS-BEN | [Bentham R0](https://zenodo.org/records/44519) | 3.5 GB; ICFHR 2014 lines 9,198 / 1,415 / 860 (S) | CC BY 4.0; public | PAGE XML, line transcripts; historical, essentially one collection | P | Optional robustness test; not writer-independent evidence |

### IAM acquisition (2026-12-02, Stage 2)
Downloaded from the Zenodo record into `data/raw/iam/` (not tracked by git), with user approval.

| File | Size | MD5 against Zenodo | SHA-256 |
|---|---|---|---|
| `lines.tar` | 683.4 MB | match | `c4851f56…7a2348` |
| `xml.tar` | 38.3 MB | match | `ec8d039d…142442` |
| `ascii.tar` | 7.8 MB | match | `4366cb72…dfd7855`* |
| `largeWriterIndependentTextLineRecognitionTask.zip` | 23 KB | match | `2c8b868d…dfdc3` |
| `splits.zip` (OpenSLR 56) | 3.3 KB | no published checksum | `9bfc048e…279190` |

Full values: [data_manifests/iam_sha256.txt](data_manifests/iam_sha256.txt); record metadata: [data_manifests/iam_zenodo_record.json](data_manifests/iam_zenodo_record.json). Records show licence `cc-by-nc-4.0`. The archives contained no licence or terms file. The first `lines.tar` transfer was interrupted twice and resumed; the final file matches its checksum.
*Truncated for layout; use the full file.

Measured on the extracted data ([EXP-A002](04_experiment_registry.md)):
13,353 line images (all present, 8-bit greyscale PNG), 1,539 forms, 657 writers.
Of the lines, 2,009 are flagged `err` (automatic segmentation reported problems): 787 in Aachen train, 136 in validation, 577 in test.

| Split | Lines | Forms | Writers |
|---|---|---|---|
| Aachen train | 6,482 | 747 | 283 |
| Aachen validation | 976 | 116 | 56 |
| Aachen test | 2,915 | 336 | 161 |
| Official train / val1 / val2 / test | 6,161 / 900 / 940 / 1,861 | – | 283 / 46 / 43 / 128 |

- **Writer independence confirmed:** zero shared writers between Aachen train, validation and test, and between all official sets.
- **The two split families must not be mixed:** 548 official test lines are in Aachen train or validation, and only 1,313 of 2,915 Aachen test lines are in the official test set. Aachen test lines never appear in official train.
- 2,980 lines belong to no Aachen split.

### IAM split decision
Three line splits are in circulation and results are **not** interchangeable:

| Split | Train / val / test lines | Source |
|---|---|---|
| Official task | 6,161 / 900+940 / 1,861 | Zenodo record |
| "Aachen" (common) | 6,482 / 976 / 2,915 | [OpenSLR 56](https://www.openslr.org/56/), HTR-VT, VAN |
| As reported by TrOCR and DTrOCR | 6,161 / 966 / 2,915 | the papers |

Use Aachen 6,482 / 976 / 2,915 as primary, save the ID lists with the experiment, and **verify writer disjointness from `forms.txt` ourselves**. The OpenSLR page does not state it.

## Prescription data

| ID | Dataset | Size / content | Licence | Concerns | Status |
|---|---|---|---|---|---|
| DS-RXHBD | [RxHandBD v3](https://data.mendeley.com/datasets/dsb5r6vskg/3) ([Zenodo v1](https://zenodo.org/records/18478741)) | 5,578 word crops, 4,463 / 1,115 | Mendeley CC BY 4.0; Zenodo MIT | No consent, ethics or collection statement; no writer or prescription IDs. Page sizes differ (512 vs 128 px) | P, L |
| DS-DRBD | [Doctor's Handwritten Prescription BD v2](https://data.mendeley.com/datasets/zjjtptvn6f/2) | 4,680 crops, 78 names, 60 each | CC BY 4.0, plus "educational and research purposes only" | Closed vocabulary; no writer IDs; collection "with permission" and anonymised, no ethics approval stated | P, L |
| DS-BDPAGE | [Curated BD prescriptions v2](https://data.mendeley.com/datasets/k62rfd23kz/2) | 200 de-identified pages, medicine-name boxes | CC BY 4.0 | Boxes only, no transcripts; mixes printed and handwritten | P |
| DS-BDBIL | [Bilingual image-to-text v2](https://data.mendeley.com/datasets/tg2hm7n2bs/2) | 1,000 handwritten pages, Bangla and English text | CC BY 4.0 | Patient names blacked out; check residual identifiers before use | P |
| DS-OWN | local `data/raw/own_annotations` | 129 JPG (photos and scans, 191–3120 px wide); **no annotation files in the folder** | Researcher states (2026-12-03) they collected and annotated it personally; third-party terms unknown | **Local-only, qualitative use.** Four sampled images show hospital letterheads, doctor names, registration numbers, an email and patient names, so it is third-party clinical material with identifiers. Never committed, never shown in figures or reports, never sent to a service. No quantitative claim until: annotation files located, source and permission recorded, identifiers removed | L (4 images opened) |
| (excluded for now) | Kaggle "Handwritten Medical Prescriptions Collection" | unknown | unknown | Page did not render | failed |

Other leads, unverified (S): RxScribe Bench (200 Indian prescriptions; availability not stated), MIRAGE (simulated Indian prescriptions), a Pakistani set in arXiv 2412.18199, a 9,645-image private set in arXiv 2306.06823.

## Local audit (EXP-A001, plus the earlier duplicate check)

| Check | RxHandBD | Doctor's BD |
|---|---|---|
| Local copy used (train / val / test, after dedup) | 4,017 / 446 / 1,115 | 2,903 / 756 / 747 |
| Square images | **5,577 of 5,578** (local copy is 128×128) | 0 of 4,406 |
| Test images with too few CTC steps, H64 / H160 | **1,023** / 34 | 4 / 0 |
| Test labels unseen in train (case-sensitive / casefold) | 585 / 442 | 0 / 0 |
| Test images with a train neighbour, correlation ≥0.99 / ≥0.95 | 0 / 0 | **4 / 9** (one ≥0.95 pair has different labels: Flugal / Progut) |

- Exact duplicates: 242 groups, 516 records, 274 removed, 55 groups across splits, 3 groups with conflicting labels.
- Across both sets: 1,813 distinct labels, 1,122 seen once.
- The near-duplicate test (32×32 correlation) misses shifted or re-cropped copies. A viewed sample showed visibly similar RxHandBD crops that it did not score highly.
- A viewed sample also had a label that looks inconsistent with its image ("Indever" beside "Inderen"). Needs a systematic label review by a qualified person.
- Square 128×128 crops leave 10 time steps at stride 16 even at height 160. Check whether the "Raw" download keeps the aspect ratio.

### RxHandBD v3 "Original Raw Data" (acquired 2026-12-16, EXP-A005/A005b)
Source: https://data.mendeley.com/datasets/dsb5r6vskg/3 (version 3, published 2026-03-20; Bangladesh University of Business and Technology; CC BY 4.0). File `RxHandBD-Raw.zip`, 128,150,558 bytes, SHA-256 `7bf9fc741112a32e29968758374ee40a806ac08fd3b8b7c575fff1c694e996e2` (matches Mendeley's published hash). Scripted download was blocked by a Cloudflare bot check; the researcher downloaded it in a browser. Stored as `data/raw/rxhandbd_v3_download/` (zip) and `data/raw/rxhandbd_raw/` (extracted; not in git). Archive checked before extraction: 5,578 JPG, `Prescription_Labels.csv` and `.xlsx`, no unsafe paths.

| Check | Result |
|---|---|
| Image size | **All 5,578 are 512×512 RGB squares** (Mendeley's description: "standardized to a 512x512 pixel resolution"). The "raw" version does **not** keep the original aspect ratio |
| Look | Black ink on white, cleaned; JPEG keeps 251–256 grey levels; fragments of neighbouring words at some edges |
| Labels, split | Identical to the 128×128 copy for all 5,578 images (4,463 train / 1,115 test); label file has only image name and text (no prescription, writer or doctor ID) |
| Duplicates | 0 exact; 3 near-duplicate test/train pairs (difference hash ≤ 2 bits), all with the same label |
| Vocabulary | 1,787 distinct labels, 1,147 seen once; 557 of 1,115 test labels unseen in train (438 ignoring case); median 7 characters, 713 labels contain a space |
| Horizontal compression | Median ink-box width/height 1.32 (5th–95th percentile 0.80–2.03) for a median 7-character word: the words were squeezed horizontally into the square; the original shape cannot be recovered |
| CTC feasibility (height 64, width stride 8) | Full square: 1,027 of 5,578 labels too long for the frames; cropped to ink: 644 |

Consequence for Phase 2: these crops need a width rescale (stretching back to an assumed handwriting aspect) or a finer model stride; the factor must be chosen on validation data. This is a design decision for the adaptation stage, not yet made.

## Text resources (not images)

| Resource | Terms | Use and limit |
|---|---|---|
| [RxNorm Current Prescribable](https://www.nlm.nih.gov/research/umls/rxnorm/docs/prescribe.html) | No licence restriction; full RxNorm needs free UMLS licence (S) | US drugs; foreign-only drugs excluded (S), so Bangladeshi brands will largely be missing |
| [DailyMed](https://dailymed.nlm.nih.gov/dailymed/spl-resources.cfm) | No licence statement on the pages read | US labels; confirm terms first |
| [Bangladesh medicinal products](https://data.mendeley.com/datasets/zhtvkny53n) | **CC BY 4.0** (checked 2026-12-16 on the Mendeley record, version 1, published 2024-09-18, DOI 10.17632/zhtvkny53n.1; Md Mahmudur Rahman, Md M Khan, University of Dhaka) | Candidate drug-name lexicon: one CSV of generic names, brand names, dosage strengths and manufacturers, 2,177,882 bytes, SHA-256 `293036d5…a8fd`. **Source of the list not stated** by the record (no linked article); coverage of our prescription labels unknown until downloaded. Download blocked for scripts (Cloudflare). **Acquired 2026-12-16** by the researcher (browser); zip SHA-256 `52a53ca3…2301`, extracted CSV matches the published hash; stored as `data/raw/bd_medicinal_products/bd_medicinal_products.csv` (not in git). 21,361 products: 13,622 brands, 1,507 generics, 111 dosage forms, 226 manufacturers. Coverage (EXP-A006): Doctor's BD 100% of labels and all 78 brand→generic pairs agree with its labels; RxHandBD about 60% of word labels exactly (67% if every word only has to occur in the list), 43% of test labels unseen in training |
| [Common Drug Codes for India (CDCI), Flat Files Package](https://www.nrces.in/services/national-releases) | **CC BY 4.0** (License.txt, read 2026-12-16), with conditions: redistribution and derivatives allowed **within India**; SNOMED CT codes and terms inside follow the SNOMED CT Affiliate Licence; brand names remain their owners' marks; no warranty of accuracy | Indian drug-name lexicon for the fresh Indian test set. Release 2026-12-15 by NRCeS, C-DAC Pune; downloaded by the researcher after a CAPTCHA (zip SHA-256 `ef9580db…248d`; file checksums in `data/raw/cdci/SHA256SUMS.txt`); stored in `data/raw/cdci/` (not in git, and must not be published outside India). 72,784 product names, 94,587 branded entries, 10,429 generic clinical drugs, 3,298 substances, 8,243 suppliers, 427 dose forms (EXP-A007). Licence status of all branded entries recorded as "UNKNOWN" |
| [Synthea](https://raw.githubusercontent.com/synthetichealth/synthea/master/LICENSE) | Apache 2.0 (main site failed to load) | Synthetic records; no handwriting. Not needed for recognition |
| [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/) | Credentialing, training, data use agreement | No images. [Agreement prohibits sharing with third parties, including APIs](https://physionet.org/news/post/llm-responsible-use/): never paste MIMIC data into an AI assistant. Deferred |

## Pretrained models
[TrOCR base handwritten](https://huggingface.co/microsoft/trocr-base-handwritten): MIT tag, already fine-tuned on IAM. Using it for an "IAM-trained" comparison must be disclosed.
