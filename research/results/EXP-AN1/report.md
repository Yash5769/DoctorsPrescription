# EXP-AN1: error breakdowns of the final systems, IAM Aachen test

2915 lines, 161 writers. Overall CER: B1 4.53%, B3 4.18% (reproduces the reported values).

## Per-writer CER (%)

| System | min | q10 | q25 | median | q75 | q90 | max | errors from worst 10% of writers |
|---|---|---|---|---|---|---|---|---|
| B1 | 0.00 | 1.11 | 2.06 | 3.54 | 5.70 | 9.80 | 32.12 | 40.61% |
| B3 | 0.00 | 1.00 | 1.99 | 3.37 | 5.74 | 9.04 | 37.42 | 39.51% |

## By reference length (cuts at 39 and 45 characters)

| Length | Lines | B1 CER % | B3 CER % | B3 - B1 (points) | 95% CI | p | writers better |
|---|---|---|---|---|---|---|---|
| short | 956 | 4.47 | 4.92 | +0.45 | [+0.13, +0.82] | 0.0060 | 39/144 |
| medium | 873 | 3.94 | 3.68 | -0.26 | [-0.59, +0.03] | 0.0816 | 54/130 |
| long | 1086 | 4.94 | 4.11 | -0.83 | [-1.42, -0.35] | 0.0000 | 70/124 |
| all | 2915 | 4.53 | 4.18 | -0.35 | [-0.69, -0.06] | 0.0136 | 86/161 |

## By IAM segmentation flag

| Flag | Lines | B1 CER % | B3 CER % |
|---|---|---|---|
| ok | 2338 | 3.76 | 3.50 |
| err | 577 | 7.57 | 6.86 |

## Edit operations

| System | Substitutions | Deletions | Insertions | Top substitutions (ref->hyp: count) |
|---|---|---|---|---|
| B1 | 3633 | 1341 | 549 | 'a'->'o': 125, 'o'->'a': 96, 'u'->'n': 61, 's'->'r': 60, 't'->'l': 57, 'r'->'s': 55, 'r'->'n': 51, 'm'->'n': 51 |
| B3 | 3372 | 933 | 790 | 'a'->'o': 124, 'o'->'a': 93, 's'->'r': 66, 'r'->'n': 64, 't'->'l': 55, 'u'->'n': 53, '"'->"'": 52, 'n'->'m': 51 |

## Qualitative picks (B3 line CER, lines of 20+ characters)

- b3_correct_b1_wrong `c04-139-01` (B1 1.45%, B3 0.00%)
  - ref: such as a chair and a motor-car. The idea is to see what happens when
  - B1:  such as a chair and a motor-ear. The idea is to see what happens when
  - B3:  such as a chair and a motor-car. The idea is to see what happens when
- b3_correct_b1_wrong `c04-165-01` (B1 2.22%, B3 0.00%)
  - ref: Guest" programmes because of an electricians'
  - B1:  Guest" programmes because of an electricians
  - B3:  Guest" programmes because of an electricians'
- b3_correct_b1_wrong `c04-165-03` (B1 2.13%, B3 0.00%)
  - ref: of an American T V reporter, Eric Sevareid, and
  - B1:  of an American TV reporter, Eric Sevareid, and
  - B3:  of an American T V reporter, Eric Sevareid, and
- median `n02-033-01` (B1 4.65%, B3 2.33%)
  - ref: For the time being Beryl was content to let
  - B1:  For the time being Boyl was content to let
  - B3:  For the time being Bery) was content to let
- worst `p03-033-00` (B1 35.82%, B3 46.27%)
  - ref: "Bless you! I hope Luke is suitably grateful, darling." "Oh, well,"
  - B1:  (Bas you! I more luke is suirasus Genreful, salive." "Out, wan,"
  - B3:  'Boas you! I' tore like is suitous Gerretry, smarine. " 'Ot, war, "
- worst `p02-109-00` (B1 56.00%, B3 64.00%)
  - ref: Sentence Database P02-109
  - B1:  sto Dtab por-109
  - B3:  a to Dth Pon-10s
- worst `p02-109-01` (B1 100.00%, B3 100.00%)
  - ref: -----------------------------------------------------
  - B1:  even ence a a ase
  - B3:  wren ence an as
