# Literature review, first pass (2026-12-02)

**Scope warning.** This is a targeted web search, not a systematic review. It cannot establish novelty.
Evidence level: **T** = table or text read in the paper; **A** = abstract only; **S** = search summary only.

## 1. Line-level HTR on IAM

| Method | CER % | WER % | Extra data / LM | Split reported | Level |
|---|---|---|---|---|---|
| [Retsinas et al., best practices](https://arxiv.org/pdf/2404.11339) (CNN-BiLSTM-CTC) | 4.62 | 15.89 | lexicon-free, 240 epochs | test set; partition from Puigcerver 2017, sizes not stated | T |
| [HTR-VT](https://arxiv.org/pdf/2409.08573) (ViT encoder, CTC) | 4.7 | 14.9 | none | 6,482 / 976 / 2,915 | T |
| [TrOCR small / base / large](https://arxiv.org/abs/2109.10282) | 4.22 / 3.42 / 2.89 | not given | stage 1: 684 M printed lines from web PDFs; stage 2: 17.9 M handwritten (IIIT-HWS + synthetic fonts); beam 10; no external LM. Fine-tune: Adam 2e-5, inverse sqrt, 500 warm-up, batch 8 × 8 GPUs, up to 300 epochs (README). IAM in pretraining not stated (checked 2026-12-16, registry EXP-B4) | 6,161 / 966 / 2,915 | T |
| [DTrOCR](https://arxiv.org/pdf/2308.15996) | 2.38 | not given | large synthetic pretraining, no external LM | 6,161 train, 2,915 test | T |
| [Few-shot writer adaptation](https://arxiv.org/abs/2603.29450) (8M parameters, preprint) | 3.92 | not read | uses examples from target writer | not read | A |

Paragraph level, **not comparable** with the table above: [VAN](https://arxiv.org/abs/2012.03868), IAM 4.45 / 14.55, RIMES 1.91 / 6.72 (T).
Retsinas also reports RIMES lines 2.75 / 9.93 (T).

Reading of this evidence:
- Compact CTC models reach about 4.6–4.7% CER without extra data. The lower figures above (2.4–3.4%) come with large synthetic pretraining.
- Splits differ between papers, so compare only on identical ID lists.
- In Retsinas' ablation, keeping aspect ratio, max-pool flattening and a CTC shortcut moved line CER from 5.93 to 4.62. These are cheap and directly relevant to our code.

Not yet read: CRNN (Shi et al.), CTC (Graves et al.), Puigcerver 2017, DAN, MetaHTR.

## 2. Writer and domain adaptation
- [MetaWriter](https://arxiv.org/abs/2505.20513): prompt tuning at test time with a self-supervised loss (A).
- [Test-time adaptation of line recognisers](https://arxiv.org/abs/2308.15037): adapts from one unlabelled page using language-model feedback (A).
- [Few-shot in-context adaptation](https://arxiv.org/abs/2603.29450): no weight updates (A).

All need writer or page grouping, which the two local prescription datasets do not provide.

## 3. Prescription recognition

| Work | Data | Result as reported | Caveats | Level |
|---|---|---|---|---|
| [Paul et al., Google](https://arxiv.org/pdf/2306.06823) | 9,645 pages, 117 doctors; no doctor overlap in 80/20 split | medicine-name mean Jaccard 45.9 (49.8 with true boxes) | private data; weak labels; synthetic medicine language model | T |
| [Ali et al. 2024](https://arxiv.org/pdf/2412.18199) | about 1,000 Pakistani prescriptions, augmented to 9,920 | claims 1.4% CER, Mask R-CNN + TrOCR + string matching | own data; writer split not established; extracted table could not be read reliably | T (abstract, method) |
| [RxScribe Bench](https://arxiv.org/abs/2609.13280) (preprint) | 200 real Indian prescriptions | four frontier vision-language models: 47–58% correct on medicine fields; many fabrications | evaluation only | A + page text |
| [On-device reader](https://arxiv.org/html/2611.18699) (preprint) | 15 synthetic prescriptions, one writer | recall 8% to 67% after replacing pipeline; confidence gate studied | in-sample, very small | page text |
| [RxVLM](https://link.springer.com/article/10.1007/s00371-026-04420-2) | curated set | 91.43% accuracy | paywalled, unread | S |
| Doctor's BD source paper ([IEEE](https://ieeexplore.ieee.org/document/10499631)) | 4,680 crops | not retrieved | page returned empty | unread |

I found no peer-reviewed RxHandBD benchmark in this search.

## 4. Confidence, rejection and correction
- Rejection for handwriting is not new: [HMM line recognition, 2006](https://www.sciencedirect.com/science/article/abs/pii/S0167865506001632) and [Chinese HTR, ICDAR 2024](https://link.springer.com/chapter/10.1007/978-3-031-70533-5_9) (S).
- Paul et al. and RxMap ([JAMIA Open](https://pmc.ncbi.nlm.nih.gov/articles/PMC13221971/), S) already use domain vocabularies or RxNorm.
- Vision-language work above already measures fabricated medications.

So "add confidence scores" or "add a drug dictionary" is **not** a contribution on its own.

## 5. Candidate gaps (hypotheses to be tested against a systematic search)
**Update 2026-12-16:** the systematic search has been run; verdicts on G1–G5 and H1 are in
[09_systematic_review_results.md](09_systematic_review_results.md) (G1, G2 partly addressed; G3, G4, H1 not found).

| ID | Question | Why it may matter | Nearest prior work | Feasible now? |
|---|---|---|---|---|
| G1 | With a calibrated reject option, what coverage can word recognition of medication names reach at a fixed error rate, on seen versus unseen names? | Safety needs abstention | rejection HTR; on-device reader | Yes |
| G2 | How often does lexicon correction turn an error into a **different valid drug**, and can abstention limit that? | CER hides the most dangerous errors | Paul et al.; RxScribe's fabrication axis | Yes, needs a local lexicon |
| G3 | How much do duplicates, label conflicts, closed vocabulary and distorted crops inflate or depress results on public prescription sets? | Our audit already finds all four | none found | Yes |
| G4 | Does synthetic drug-name pretraining help unseen names? | Open vocabulary | TrOCR synthetic pretraining; Paul et al. | Yes |
| G5 | Doctor-independent adaptation | Realistic deployment | section 2 | No: needs writer-grouped data |

**Recommendation:** build the paper around G2 with G1 as the method and G3 as the evaluation protocol.
Working hypothesis H1: *for unseen medication names, confidence-aware lexicon correction yields fewer wrong-drug substitutions than nearest-neighbour correction at equal coverage.*

## 6. Before claiming novelty
Search ACL Anthology, IEEE Xplore, ACM DL, SpringerLink, PubMed and arXiv with recorded query strings, dates and inclusion rules; follow citations of the works above; read the unread items.
