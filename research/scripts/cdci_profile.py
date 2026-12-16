"""
EXP-A007: profile of Common Drug Codes for India (NRCeS / C-DAC Pune, Flat Files Package, release 2026-12-15) and its
overlap with the Bangladeshi data. No training. Case-insensitive exact matching after collapsing whitespace.
  - sizes: distinct product (brand) names, substances, generic clinical drugs, suppliers, dose forms
  - which RxHandBD and Doctor's BD labels are Indian product names or substance names (the future "seen in training"
    group for the Indian test set)
  - overlap between Bangladeshi brand names (EXP-A006 list) and Indian product names
    python -I research/scripts/cdci_profile.py --out research/results/EXP-A007
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

D = Path("data/raw/cdci/files")
BD = Path("data/raw/bd_medicinal_products/bd_medicinal_products.csv")
RX = Path("data/raw/rxhandbd_raw/RxHandBD-Raw/Prescription_Labels.csv")
RX_TRAIN = Path("data/raw/rxhandbd/Train_Label.csv")
DBD_TRAIN = Path("data/raw/doctor_bd/Training/training_labels.csv")


def norm(s):
    return " ".join(s.lower().split())


def tsv(name):
    with open(D / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    sys.stdout.reconfigure(encoding="utf-8")
    products = tsv("ProductMaster.txt")
    brands = tsv("BrandMaster.txt")
    generics = tsv("GenericMaster.txt")
    subs = tsv("SubstanceMaster.txt")
    supp = tsv("SupplierMaster.txt")
    forms = tsv("DrugFormMaster.txt")
    prod_names = {norm(r["Product Name"]) for r in products if r.get("Product Name", "").strip()}
    sub_names = {norm(r["Substance Name"]) for r in subs if r.get("Substance Name", "").strip()}
    rep = {"rows": {"ProductMaster": len(products), "BrandMaster": len(brands), "GenericMaster": len(generics),
                    "SubstanceMaster": len(subs), "SupplierMaster": len(supp), "DrugFormMaster": len(forms)},
           "distinct_product_names": len(prod_names), "distinct_substance_names": len(sub_names),
           "brand_rows_by_licence_status": dict(collections.Counter(r.get("License Status", "") for r in brands).most_common(6)),
           "brand_rows_updated_year": dict(sorted(collections.Counter((r.get("last_updated_on") or "")[:4] for r in brands).items()))}

    bd_rows = list(csv.DictReader(open(BD, encoding="utf-8")))
    bd_brands = {norm(r["brandName"]) for r in bd_rows if r["brandName"].strip()}
    bd_generic_parts = {norm(c) for r in bd_rows for c in r["genericName"].split("+") if c.strip()}
    rep["bangladesh_brands_also_indian_products"] = {"bd_brands": len(bd_brands), "in_indian_products": len(bd_brands & prod_names)}
    rep["bangladesh_generic_components_also_indian_substances"] = {"bd_components": len(bd_generic_parts),
                                                                   "in_indian_substances": len(bd_generic_parts & sub_names)}

    train_ids = {r[0] for r in csv.reader(open(RX_TRAIN, encoding="utf-8-sig")) if r and r[0] != "Images"}
    rx_train = [r[1] for r in csv.reader(open(RX, encoding="utf-8-sig")) if r and r[0] in train_ids]
    dbd_train = [r["MEDICINE_NAME"] for r in csv.DictReader(open(DBD_TRAIN, encoding="utf-8-sig"))]

    def overlap(labels, name):
        c = collections.Counter(norm(l) for l in labels)
        hits_p = {l for l in c if l in prod_names}
        hits_s = {l for l in c if l in sub_names}
        rep[name] = {"distinct_labels": len(c), "are_indian_products": len(hits_p), "are_indian_substances": len(hits_s),
                     "are_either": len(hits_p | hits_s),
                     "examples_products": sorted(hits_p)[:25], "examples_substances": sorted(hits_s)[:25]}

    overlap(rx_train, "rxhandbd_train_labels")
    overlap(dbd_train, "doctor_bd_train_labels")
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
