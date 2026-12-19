"""
Phase 2 data preparation (research/11_phase2_protocol.md) for B3 (HTR-VT loader format).

RxHandBD v3 raw 512x512 crops: official train split into train-A / val-A (10%, seed 20261219, near-duplicate groups
by 8x8 difference hash <= 2 bits kept on one side); official test = test-A. Every image: greyscale, crop to the ink box
(Otsu, 4 px margin), stretch width by f in {1.0, 1.5, 2.0, 3.0}. Doctor's BD: ink crop only (f = 1.0), official splits.

Writes (not in git): data/processed/rx_b3/rxhandbd_f<f>/{lines/<id>.png,.txt, trainA.ln, valA.ln, testA.ln},
data/processed/rx_b3/doctorbd/{lines, train.ln, val.ln, test.ln}.
Writes (in git): research/splits/rxhandbd_{trainA,valA,testA}.txt, research/results/EXP-P-DATA/summary.json.
Refuses to overwrite. Run: python research/scripts/prepare_rx_b3.py
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu

RAW = Path("data/raw/rxhandbd_raw/RxHandBD-Raw")
SPLIT_SRC = Path("data/raw/rxhandbd")
DBD = Path("data/raw/doctor_bd")
OUT = Path("data/processed/rx_b3")
FACTORS = [1.0, 1.5, 2.0, 3.0]
SEED = 20261219


def read_csv(p, key=0, val=1):
    rows = list(csv.reader(open(p, encoding="utf-8-sig")))
    return {r[key]: r[val] for r in rows[1:] if r and r[key]}


def dhash(im):
    a = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def ink_crop(im):
    g = np.asarray(im.convert("L"))
    t = threshold_otsu(g) if g.min() < g.max() else 128
    ys, xs = np.nonzero(g < t)
    if len(xs) == 0:
        return Image.fromarray(g)
    m = 4
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, g.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, g.shape[1])
    return Image.fromarray(g[y0:y1, x0:x1])


def stretch(im, f):
    return im if f == 1.0 else im.resize((max(1, round(im.width * f)), im.height), Image.BICUBIC)


def groups_by_dhash(names, hashes):
    h = np.array([hashes[n] for n in names], dtype=np.uint64)
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(names)):
        x = np.bitwise_xor(h[i + 1:], h[i])
        pc = np.zeros(len(x), dtype=np.int64)
        for s in range(64):
            pc += ((x >> np.uint64(s)) & np.uint64(1)).astype(np.int64)
        for j in np.nonzero(pc <= 2)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    g = {}
    for i, n in enumerate(names):
        g.setdefault(find(i), []).append(n)
    return list(g.values())


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; not overwriting")
    labels_raw = read_csv(RAW / "Prescription_Labels.csv")
    train = read_csv(SPLIT_SRC / "Train_Label.csv")
    test = read_csv(SPLIT_SRC / "Test_Labels.csv")
    for n, t in {**train, **test}.items():
        if labels_raw.get(n) != t:
            sys.exit(f"label mismatch for {n}: {labels_raw.get(n)!r} vs {t!r}")
    imgs = {n: Image.open(RAW / "Images" / n) for n in list(train) + list(test)}
    names = sorted(train)
    groups = groups_by_dhash(names, {n: dhash(imgs[n]) for n in names})
    rng = random.Random(SEED)
    rng.shuffle(groups)
    val, target = [], round(0.1 * len(names))
    for g in groups:
        if len(val) >= target:
            break
        val += g
    val = sorted(val)
    vs = set(val)
    trainA = [n for n in names if n not in vs]
    testA = sorted(test)
    Path("research/splits").mkdir(exist_ok=True)
    for nm, lst in (("trainA", trainA), ("valA", val), ("testA", testA)):
        Path(f"research/splits/rxhandbd_{nm}.txt").write_text("".join(f"{Path(n).stem}\n" for n in lst), encoding="utf-8")

    crops = {n: ink_crop(im) for n, im in imgs.items()}
    lab = {**train, **test}
    for f in FACTORS:
        d = OUT / f"rxhandbd_f{f}"
        (d / "lines").mkdir(parents=True)
        for n, c in crops.items():
            s = Path(n).stem
            stretch(c, f).save(d / "lines" / f"{s}.png")
            (d / "lines" / f"{s}.txt").write_text(lab[n], encoding="utf-8")
        for nm, lst in (("trainA", trainA), ("valA", val), ("testA", testA)):
            (d / f"{nm}.ln").write_text("".join(f"{Path(n).stem}.png\n" for n in lst), encoding="utf-8")
        print("written f =", f, flush=True)

    d = OUT / "doctorbd"
    (d / "lines").mkdir(parents=True)
    dcounts = {}
    for split, sub, csvn, folder in (("train", "Training", "training_labels.csv", "training_words"),
                                     ("val", "Validation", "validation_labels.csv", "validation_words"),
                                     ("test", "Testing", "testing_labels.csv", "testing_words")):
        lb = read_csv(DBD / sub / csvn)
        ids = []
        for n, t in lb.items():
            s = f"{split}_{Path(n).stem}"
            ink_crop(Image.open(DBD / sub / folder / n)).save(d / "lines" / f"{s}.png")
            (d / "lines" / f"{s}.txt").write_text(t, encoding="utf-8")
            ids.append(s)
        (d / f"{split}.ln").write_text("".join(f"{s}.png\n" for s in ids), encoding="utf-8")
        dcounts[split] = len(ids)

    sizes = [g for g in groups if len(g) > 1]
    vl, tl = {lab[n] for n in val}, {lab[n] for n in trainA}
    summ = {"rxhandbd": {"trainA": len(trainA), "valA": len(val), "testA": len(testA),
                         "near_duplicate_groups_in_train": len(sizes), "images_in_those_groups": sum(map(len, sizes)),
                         "valA_labels_unseen_in_trainA": sum(lab[n] not in tl for n in val),
                         "valA_distinct_labels": len(vl), "factors": FACTORS, "seed": SEED},
            "doctorbd": dcounts}
    Path("research/results/EXP-P-DATA").mkdir(parents=True, exist_ok=True)
    Path("research/results/EXP-P-DATA/summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
