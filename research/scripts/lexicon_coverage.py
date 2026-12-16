"""
EXP-A006: coverage of the Bangladesh medicinal-products list (Mendeley zhtvkny53n v1, CSV SHA-256 293036d5...a8fd)
over the prescription word labels of RxHandBD (train / test) and Doctor's Handwritten Prescription BD.
No training. Matching is case-insensitive after collapsing whitespace; no fuzzy matching.

Lexicon entries: brand names, generic names (whole strings and each component of combinations split on '+'),
dosage forms. Label coverage levels:
  exact      the whole label equals a brand, generic or dosage form
  all_words  every space-separated word of the label (dots and commas stripped) is a word of some lexicon entry
Also: for Doctor's BD, whether the lexicon maps the labelled brand to the labelled generic.
    python -I research/scripts/lexicon_coverage.py --out research/results/EXP-A006
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(".")
LEX = ROOT / "data/raw/bd_medicinal_products/bd_medicinal_products.csv"
RX_RAW = ROOT / "data/raw/rxhandbd_raw/RxHandBD-Raw/Prescription_Labels.csv"
RX_TRAIN = ROOT / "data/raw/rxhandbd/Train_Label.csv"
DBD = {s: ROOT / f"data/raw/doctor_bd/{d}/{f}" for s, d, f in
       (("train", "Training", "training_labels.csv"), ("val", "Validation", "validation_labels.csv"),
        ("test", "Testing", "testing_labels.csv"))}


def norm(s):
    return " ".join(s.lower().split())


def words(s):
    return [w for w in re.split(r"[\s+/]+", re.sub(r"[.,;:()]", " ", s.lower())) if w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    sys.stdout.reconfigure(encoding="utf-8")

    rows = list(csv.DictReader(open(LEX, encoding="utf-8")))
    brands = {norm(r["brandName"]) for r in rows if r["brandName"].strip()}
    generics = {norm(r["genericName"]) for r in rows if r["genericName"].strip()}
    components = {norm(c) for r in rows for c in r["genericName"].split("+") if c.strip()}
    forms = {norm(r["dosageType"]) for r in rows if r["dosageType"].strip()}
    entries = brands | generics | components | forms
    lex_words = {w for e in entries for w in words(e)}
    brand2gen = collections.defaultdict(set)
    for r in rows:
        brand2gen[norm(r["brandName"])].add(norm(r["genericName"]))
    rep = {"lexicon": {"rows": len(rows), "distinct_brands": len(brands), "distinct_generics": len(generics),
                       "generic_components": len(components), "dosage_forms": len(forms),
                       "distinct_manufacturers": len({r["manufacturer"] for r in rows}),
                       "brands_with_several_generics": sum(1 for v in brand2gen.values() if len(v) > 1)}}

    def coverage(labels):
        c = collections.Counter(labels)
        exact = sum(n for l, n in c.items() if norm(l) in entries)
        allw = sum(n for l, n in c.items() if words(l) and all(w in lex_words for w in words(l)))
        dl = len(c)
        return {"labels": sum(c.values()), "distinct": dl,
                "exact": exact, "exact_share": round(exact / sum(c.values()), 4),
                "exact_distinct": sum(1 for l in c if norm(l) in entries),
                "all_words": allw, "all_words_share": round(allw / sum(c.values()), 4),
                "uncovered_most_common": [(l, n) for l, n in c.most_common() if not (words(l) and all(w in lex_words for w in words(l)))][:25]}

    rx = {}
    with open(RX_RAW, encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if r and r[0] != "Images":
                rx[r[0]] = r[1]
    train_ids = {r[0] for r in csv.reader(open(RX_TRAIN, encoding="utf-8-sig")) if r and r[0] != "Images"}
    rx_train = [l for i, l in rx.items() if i in train_ids]
    rx_test = [l for i, l in rx.items() if i not in train_ids]
    rep["rxhandbd_train"] = coverage(rx_train)
    rep["rxhandbd_test"] = coverage(rx_test)
    seen = {norm(l) for l in rx_train}
    unseen = [l for l in rx_test if norm(l) not in seen]
    rep["rxhandbd_test_unseen_in_train"] = coverage(unseen)

    dbd = {}
    for s, p in DBD.items():
        dbd[s] = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    names = sorted({r["MEDICINE_NAME"] for rs in dbd.values() for r in rs})
    pairs = sorted({(r["MEDICINE_NAME"], r["GENERIC_NAME"]) for rs in dbd.values() for r in rs})
    rep["doctor_bd"] = coverage([r["MEDICINE_NAME"] for rs in dbd.values() for r in rs])
    agree = [(b, g) for b, g in pairs if norm(b) in brand2gen and any(norm(g) == x or norm(g) in x for x in brand2gen[norm(b)])]
    rep["doctor_bd_brand_generic_pairs"] = {"pairs": len(pairs), "brand_in_lexicon": sum(1 for b, _ in pairs if norm(b) in brand2gen),
                                            "generic_agrees": len(agree),
                                            "brand_missing": [b for b, _ in pairs if norm(b) not in brand2gen],
                                            "generic_disagrees": [(b, g, sorted(brand2gen[norm(b)])) for b, g in pairs
                                                                  if norm(b) in brand2gen and (b, g) not in agree][:15]}
    rep["doctor_bd_distinct_names"] = len(names)

    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
