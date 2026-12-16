# Systematic literature search: protocol (fixed 2026-12-16, before any search was run)

Purpose: replace the targeted first-pass review (01) with a recorded, repeatable search, so that any novelty
claim in the paper rests on it (brief: "do not claim novelty without literature verification"; roadmap Stage 9 gate).
Reporting follows PRISMA 2020 where it applies to a methods review.

## Research questions
| ID | Question | Linked gap / claim |
|---|---|---|
| RQ1 | What methods and datasets exist for automatic recognition of handwritten prescriptions or medication names? | G3, Stage 6 |
| RQ2 | How have rejection, abstention, selective prediction and confidence estimation been used in handwriting or text recognition? | G1, EXP-C001 |
| RQ3 | Has lexicon/dictionary correction of recognised drug names been studied, and has anyone measured substitutions of one valid drug for another (look-alike names) in OCR/HTR output? | G2, hypothesis H1 |
| RQ4 | Has confidence calibration (e.g. temperature scaling) of CTC or sequence text recognisers been studied? | EXP-C002 |
| RQ5 | Has synthetic or generated handwriting been used for medical or drug-name recognition? | G4 |

## Sources and limits
| Source | Access | Field searched | Cap per query |
|---|---|---|---|
| OpenAlex (covers IEEE, ACM, Springer, Elsevier, ACL, arXiv metadata) | public API, no key (shared free allowance) | title and abstract (`title_and_abstract.search`) | 400 by relevance |
| PubMed | NCBI E-utilities | all fields | 400 newest |
| arXiv | export API | all fields | 200 by relevance |
| Semantic Scholar | Graph API, no key | relevance search | 100 |
IEEE Xplore, ACM DL and SpringerLink are not searched directly (keys or logins needed); their records enter through
OpenAlex. Google Scholar is not used (no reproducible export). Years 2000–2026. English only.
No personal data is sent; no API key is requested (OpenAlex asks for the user's email to issue one: declined).

## Queries (identical concepts in every source; source-specific syntax in `research/scripts/lit_search.py`)
| ID | Concept query |
|---|---|
| Q1 | (prescription* OR "medicine name" OR "medication name" OR "drug name") AND (handwrit*) AND (recogni* OR OCR OR "deep learning" OR neural) |
| Q2 | (handwrit* OR "text recognition" OR OCR) AND (rejection OR "reject option" OR abstention OR "selective prediction" OR "confidence estimation" OR "uncertainty estimation") |
| Q3 | ("drug name" OR "medication name" OR medicine) AND (OCR OR "text recognition" OR handwrit*) AND (lexicon OR dictionary OR "spelling correction" OR "post-correction" OR "look-alike" OR "sound-alike" OR "wrong drug") |
| Q4 | ("connectionist temporal classification" OR CTC OR "text recognition" OR "handwriting recognition") AND (calibration OR "temperature scaling") |
| Q5 | (synthetic OR generat* OR augmentation) AND (handwrit*) AND (prescription* OR medical OR clinical OR drug) |
| Q6 | (dataset OR benchmark OR corpus) AND (handwrit*) AND (prescription* OR "medical record" OR clinical) |

## Eligibility
Include: primary research, dataset or system papers (journal, conference, preprint) that address at least one RQ with an
automatic method or a dataset for one.
Exclude (reason codes): **E1** no automatic recognition (e.g. clinical studies of prescription legibility or error rates);
**E2** not text/handwriting recognition (for RQ2/RQ4: confidence in other tasks); **E3** printed or scene text only, unless
RQ2/RQ4 method transfers directly and is cited as such; **E4** not English; **E5** no full text or abstract to judge;
**E6** duplicate or superseded version.

## Process
1. Run all queries; save raw responses with date and query string under `research/litsearch/2026-12-16/raw/`.
2. Merge and de-duplicate (DOI, then normalised title).
3. Screen titles, then abstracts, recording a decision and reason code per record (`screening.tsv`).
4. Extract from included records: task, data, writer independence, metrics, confidence/abstention, lexicon use, results.
5. Report counts at every step (PRISMA-style flow) and answer each RQ; judge G1–G5 and H1 as "addressed", "partly
   addressed" or "not found".

## Deviations during execution (2026-12-16)
- **Attempt 1 failed partly** (kept unchanged in `research/litsearch/2026-12-16-attempt1/`): OpenAlex refused every
  second results page (HTTP 401, "API key required for cursor paging"), so 5 of 6 OpenAlex queries failed; arXiv Q2
  timed out; Semantic Scholar was throttled (HTTP 429) for over 10 minutes and the attempt was stopped by hand. Its
  results are not used.
- **Fixes, then a complete re-run (attempt 2, `research/litsearch/2026-12-16/`):** OpenAlex now pages with `page=`
  (allowed without a key up to 10,000 results); read time-outs are retried like server errors. Queries, sources and
  caps are unchanged.

## Known limitations (stated in advance)
Single screener (AI-assisted screening), no second reviewer and no agreement measure; full texts read only for records that decide a
gap; relevance caps can miss low-ranked records; the free OpenAlex allowance may limit repeats on the same day.
