# Fresh prescription test set: collection protocol (draft, 2026-12-16)

Decision (researcher, 2026-12-16): prescription results will be confirmed on a **freshly collected test set**, because
the official RxHandBD and Doctor's BD test sets were already evaluated by the earlier model (EXP-000). This document fixes
how that set is collected, labelled and sealed. Nothing here has been collected yet.

## 1. What the test set must answer
| Question (from the roadmap and H1) | Requirement on the data |
|---|---|
| How accurately are medicine names read on handwriting from doctors never seen in training? | Doctor (writer) identity recorded as a pseudonym; no test doctor contributes training data |
| Does abstention lower wrong-drug readings at equal coverage (H1)? | Exact ground truth per medicine word; a drug lexicon that matches the market the prescriptions come from |
| Are names seen in training read better than unseen names? | Both kinds present in planned numbers (section 4) |
| Do the results survive a reviewer asking "was this test set tuned on"? | Set frozen and hashed before any model is run on it; evaluated once per final configuration |

## 2. Two collection routes
| | Route A: scripted prescriptions (recommended first) | Route B: real patient prescriptions |
|---|---|---|
| What | Practising doctors write prescriptions by hand, at their normal speed, from a list of medicines and instructions we provide; no patient exists | Copies of prescriptions issued to patients |
| Personal data | None about patients; doctors' handwriting only | Patient and doctor identifiers on the page |
| Approvals | Informed consent from each doctor; an ethics committee review or documented exemption from the researcher's institution | Ethics approval; patient consent or an approved waiver; de-identification before any copy leaves the clinic |
| Ground truth | Known from the script, then checked against the image (doctors may change a name) | Must be transcribed by annotators and checked by a pharmacist |
| Control over seen/unseen names | Full | None |
| Main weakness | Doctors may write more carefully than in real practice: stated as a limitation, reduced by asking for normal speed and timing each sheet | Time, approvals, privacy risk |

Route A answers every question in section 1 with the least risk and can start once consent forms and an ethics
decision exist. Route B can follow as a smaller realism check.

The local `own_annotations` folder cannot serve as this test set: it holds third-party clinical documents with
identifiers and no recorded consent (dataset register).

## 3. Market match
The training data (RxHandBD, Doctor's BD) and the drug list (EXP-A006) are Bangladeshi. **Decision (researcher,
2026-12-16): the participating doctors practise in India.** Consequences:
- Brand names differ between the two markets; generic names, dosage forms and instruction words largely do not. The
  test set therefore measures transfer from Bangladeshi training handwriting to Indian doctors' handwriting, and most
  Indian brand names will be unseen in training.
- The lexicon for the Indian test must be an Indian medicine list with known provenance and usable terms (section 3a).
  The Bangladeshi list stays for the existing datasets.
- The script design (section 4) is recomputed against the Indian list: "seen" names are those that also occur in the
  Bangladeshi training labels (mostly generics and common words); "unseen in training but in the lexicon" becomes
  the largest group; "not in the lexicon" stays at about one sixth.
- Ethics review and consent follow the rules of the researcher's Indian institution.

### 3a. Indian medicine list
Requirements: official or clearly licensed source, brand and generic names, recorded version and download date.

Searched 2026-12-16 (web search, then the NRCeS National Releases page read by a delegated reader):
- **Acquired 2026-12-16** (see dataset register and EXP-A007): CC BY 4.0 with redistribution limited to India. Only
  135 of 1,277 distinct RxHandBD training labels and 16 of 78 Doctor's BD names are Indian product or substance names,
  so the "seen in training" group in section 4 must be drawn from these and will be smaller than half of the script
  unless Indian training handwriting is also collected.
- **Selected candidate: Common Drug Codes for India (CDCI), Flat Files Package**, released by NRCeS (National Resource
  Centre for EHR Standards) at C-DAC Pune; latest release 15 December 2026
  (https://www.nrces.in/services/national-releases). Tab-separated text files for substances, trade or brand names,
  suppliers, drug forms, generic medicines and branded medicines. Use is governed by a `License.txt` inside the package,
  which can only be read after download; research use, publication of derived results and redistribution are
  therefore unconfirmed. Counts of brands and generics not stated on the page.
- The SNOMED CT India Drug Extension (same content as coded concepts) is offered only to SNOMED CT affiliate
  licensees through MLDS: not needed for our use.
- Not used: the Jan Aushadhi list (2,110 generics, no brands); NLEM (generics only); community datasets on GitHub and
  Hugging Face (scraped brand lists, licences not stated).

## 4. Size and design (Route A)
| Item | Target | Reason |
|---|---|---|
| Doctors | at least 30, each a distinct pseudonym (D001, D002, ...) | Doctor-level bootstrap intervals need enough independent writers; 30 is a minimum, more is better |
| Prescriptions per doctor | 8 sheets, about 5 medicines each | Spreads each doctor's words over several sheets |
| Medicine words | about 1,200 in total | A 95% interval of roughly ±3 points on an accuracy near 70%, before doctor clustering widens it |
| Names seen in training | about half the script, drawn from RxHandBD/Doctor's BD training labels | Seen vs unseen comparison |
| Names unseen in training, in the lexicon | about one third | Tests whether the lexicon helps unseen names |
| Names not in the lexicon (new brands) | about one sixth | Tests that abstention, not a wrong guess, happens when the list cannot help |
| Look-alike pairs | include pairs that differ by one or two letters (chosen from the lexicon) | Measures wrong-drug substitutions directly |
| Other fields | dose, frequency, duration as written by habit | Later entity-level evaluation; not needed for the first test |

Scripts are generated by a seeded program from the lexicon and the training labels, so the design can be reproduced;
each doctor receives a different random script.

## 4a. Indian training and validation data (decision of 2026-12-16)
The researcher decided to collect Indian doctors' handwriting for training as well, because only about 10% of Indian
brand names occur in the Bangladeshi data (EXP-A007). The same consent, capture and cropping rules apply.

| Item | Training | Validation | Test (sections 4, 6, 7) |
|---|---|---|---|
| Doctors | at least 60 | at least 10 | at least 30 |
| Medicine words (approximate) | 6,000 (about 100 per doctor) | 1,000 | 1,200 |
| What each doctor writes | **Habit list**: the medicines (brand or generic, as they usually write them) they prescribe most, plus usual dose, frequency and instruction words; no patient information | Same as training | Seeded scripts (section 4) |
| Labelling | One annotator; a pharmacist checks a random 10% and every entry the annotator marks unsure | Two annotators plus pharmacist, as test | Two annotators plus pharmacist |
| Use | Fine-tuning | Every choice of method, threshold and calibration | Once per final configuration |

Rules that keep the test honest:
- Each doctor is assigned to training, validation or test by a seeded draw **before** collection, recorded in a file
  the researcher keeps; no doctor appears in two parts.
- Test scripts are generated **after** training and validation labels exist, so "unseen in training" can be defined
  exactly: names in no training label (Bangladeshi or Indian). The planned share of unseen, out-of-lexicon and
  look-alike names in section 4 then applies.
- Habit lists give realistic vocabulary and frequency for training; scripted test sheets give control over seen and
  unseen names. The difference between the two is stated as a limitation.
- The Bangladeshi datasets remain in use for pretraining on prescription handwriting; the Indian training data is
  added on top, and the gain from it is measured on the Indian validation set.

## 5. Capture
- Paper: plain A5 or the clinic's own blank pad with any printed identifiers covered.
- Pens: the doctor's usual pen.
- Imaging: flatbed scan at 300 dpi greyscale where possible, plus a phone photo of the same sheet (records both
  conditions); file names carry only the sheet code (for example D014-S05).
- Cropping: each medicine word is cropped by a box that **keeps its original aspect ratio** (the reason RxHandBD's
  squares fail, EXP-A005); crops are stored at full resolution with their box coordinates.

## 6. Labelling
1. The scripted text is the provisional label.
2. Two annotators independently transcribe each crop exactly as written (including misspellings and abbreviations),
   without seeing the script; a pharmacist adjudicates disagreements and confirms the intended drug.
3. Recorded per crop: written text, intended drug (generic and brand), whether the doctor changed the scripted name,
   legibility judged by the pharmacist (legible / partly legible / illegible).
4. Agreement between the two annotators is reported (exact-match rate and character-level agreement).

Label file: `research/templates/fresh_test_labels_template.csv` (one row per cropped word). Columns: `crop_id`,
`doctor_code`, `sheet_code`, `capture` (scan or phone), box coordinates in the full sheet image, `scripted_text`,
`annotator1_text`, `annotator2_text`, `adjudicated_text`, `intended_brand`, `intended_generic`, `changed_from_script`
(yes/no), `legibility` (legible / partly / illegible), `in_training_labels`, `in_lexicon`, `lookalike_group`, `notes`.

## 7. Sealing
- When labelling ends, the crops, labels and a SHA-256 manifest are frozen in a read-only folder outside the repository.
- No model, script or person looks at model outputs on this set until the final configurations are fixed on the
  existing training and validation data and registered.
- Every evaluation on it is logged, as for IAM test.

## 8. Ethics and data handling
- Consent form for doctors: purpose, what is collected (handwriting only), pseudonymisation, storage, withdrawal, no
  commercial use.
- Ethics committee submission or exemption letter from the researcher's institution, filed before collection.
- Consent forms are kept separately from the data; the mapping from doctor to pseudonym is kept offline by the
  researcher only.
- No images in the repository, figures only after checking that no identifier is visible.

## 9. Decisions needed from the researcher
| Decision | Options |
|---|---|
| Country of the participating doctors | **Decided: India** (lexicon: CDCI, section 3a) |
| Indian training data | **Decided: collect** (section 4a); at least 100 doctors in total |
| Route | A first (recommended), B later, or both |
| Institution for ethics review | **Approved** (researcher, 2026-12-16); committee name, reference number and date to be recorded here |
| Pharmacist or clinician for adjudication | Named person |
