"""
EXP-A005: audit of RxHandBD v3 "Original Raw Data" (RxHandBD-Raw.zip, SHA-256 7bf9fc74...96e2) against the
128x128 copy used so far (data/raw/rxhandbd). No training. Reads images and label files only.

Reports: label file structure; image sizes and aspect ratios; CTC feasibility at height 64 and width stride 8 (B1's
frame rate); agreement of labels and split membership with the 128x128 copy; exact duplicates (MD5 of pixels) and
near duplicates (64-bit difference hash, Hamming distance <= 2) within and across the official train/test split;
vocabulary statistics (distinct labels, singletons, test labels unseen in train).
    python -I research/scripts/audit_rxhandbd_raw.py --raw data/raw/rxhandbd_raw/RxHandBD-Raw --old data/raw/rxhandbd \
        --out research/results/EXP-A005
"""
import argparse
import collections
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from PIL import Image


def read_labels(path):
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.reader(f):
            if not r or r[0].strip().lower() == "images":
                continue
            rows[r[0].strip()] = r[1] if len(r) > 1 else ""
    return rows


def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for y in range(size):
        for x in range(size):
            bits = (bits << 1) | (px[y * (size + 1) + x] > px[y * (size + 1) + x + 1])
    return bits


def b1_frames(w, h, height=64, cap=1600):
    w64 = min(cap, max(1, round(w * height / h)))
    return max(1, ((w64 + 1) // 2) // 4)


def ctc_needed(s):
    return len(s) + sum(1 for a, b in zip(s, s[1:]) if a == b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    raw, old = Path(a.raw), Path(a.old)
    labels = read_labels(raw / "Prescription_Labels.csv")
    old_train = read_labels(old / "Train_Label.csv")
    old_test = read_labels(old / "Test_Labels.csv")
    split = {k: "train" for k in old_train} | {k: "test" for k in old_test}

    files = sorted((raw / "Images").glob("*.jpg"))
    rep = {"label_rows": len(labels), "image_files": len(files),
           "images_without_label": sorted(f.name for f in files if f.name not in labels)[:20],
           "labels_without_image": sorted(set(labels) - {f.name for f in files})[:20]}

    sizes, info = [], {}
    for f in files:
        with Image.open(f) as im:
            im.load()
            w, h = im.size
            info[f.name] = {"w": w, "h": h, "mode": im.mode,
                            "md5": hashlib.md5(im.convert("L").tobytes()).hexdigest(), "dhash": dhash(im)}
            sizes.append((w, h))
    ws, hs = [s[0] for s in sizes], [s[1] for s in sizes]
    ar = [w / h for w, h in sizes]
    q = lambda v: {"min": min(v), "p5": sorted(v)[len(v) // 20], "median": statistics.median(v),  # noqa: E731
                   "p95": sorted(v)[len(v) * 19 // 20], "max": max(v)}
    rep["width"], rep["height"], rep["aspect_w_over_h"] = q(ws), q(hs), q([round(x, 3) for x in ar])
    rep["square_images"] = sum(1 for w, h in sizes if w == h)
    rep["modes"] = dict(collections.Counter(v["mode"] for v in info.values()))

    # CTC feasibility at B1's frame rate, raw images vs the 128x128 copy
    infeas_raw = infeas_sq = 0
    for name, lab in labels.items():
        if name in info:
            need = ctc_needed(lab)
            infeas_raw += b1_frames(info[name]["w"], info[name]["h"]) < need
            infeas_sq += b1_frames(128, 128) < need
    rep["ctc_infeasible_at_h64_stride8"] = {"raw_images": infeas_raw, "square_128_copy": infeas_sq,
                                           "frames_for_square_image": b1_frames(128, 128)}

    # agreement with the 128x128 copy
    rep["split_membership"] = dict(collections.Counter(split.get(n, "not in old copy") for n in labels))
    agree = sum(1 for n, l in labels.items() if n in split and (old_train.get(n) or old_test.get(n)) == l)
    diff = [(n, (old_train.get(n) or old_test.get(n)), l) for n, l in labels.items()
            if n in split and (old_train.get(n) or old_test.get(n)) != l]
    rep["labels_equal_to_old_copy"] = agree
    rep["labels_differing_from_old_copy"] = {"count": len(diff), "examples": diff[:15]}

    # duplicates
    def groups(key):
        g = collections.defaultdict(list)
        for n, v in info.items():
            g[v[key]].append(n)
        return [sorted(v) for v in g.values() if len(v) > 1]
    exact = groups("md5")
    cross = [g for g in exact if len({split.get(n) for n in g}) > 1]
    conflict = [g for g in exact if len({labels.get(n) for n in g}) > 1]
    rep["exact_duplicates"] = {"groups": len(exact), "images": sum(len(g) for g in exact),
                               "groups_across_train_test": len(cross), "groups_with_different_labels": len(conflict),
                               "examples_across": cross[:5], "examples_conflicting": [[(n, labels.get(n)) for n in g] for g in conflict[:5]]}
    names = list(info)
    near_cross = []
    by_split = collections.defaultdict(list)
    for n in names:
        by_split[split.get(n)].append(n)
    for t in by_split.get("test", []):
        for r in by_split.get("train", []):
            if bin(info[t]["dhash"] ^ info[r]["dhash"]).count("1") <= 2 and info[t]["md5"] != info[r]["md5"]:
                near_cross.append((t, r, labels.get(t), labels.get(r)))
    rep["near_duplicates_test_vs_train_dhash_le2"] = {"pairs": len(near_cross),
                                                      "test_images_involved": len({p[0] for p in near_cross}),
                                                      "pairs_with_different_labels": sum(1 for p in near_cross if p[2] != p[3]),
                                                      "examples": near_cross[:10]}

    # vocabulary
    tr = [labels[n] for n in labels if split.get(n) == "train"]
    te = [labels[n] for n in labels if split.get(n) == "test"]
    cnt = collections.Counter(labels.values())
    rep["vocabulary"] = {"distinct_labels": len(cnt), "singletons": sum(1 for v in cnt.values() if v == 1),
                         "test_labels_unseen_in_train": sum(1 for l in te if l not in set(tr)),
                         "test_labels_unseen_casefold": sum(1 for l in te if l.lower() not in {x.lower() for x in tr}),
                         "chars_per_label": q([len(l) for l in labels.values()]),
                         "labels_with_space": sum(1 for l in labels.values() if " " in l),
                         "most_common": cnt.most_common(10)}

    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / "image_index.tsv", "w", encoding="utf-8") as f:
        f.write("image\tsplit\tlabel\twidth\theight\tmd5\n")
        for n in sorted(info):
            v = info[n]
            f.write(f"{n}\t{split.get(n, '')}\t{labels.get(n, '')}\t{v['w']}\t{v['h']}\t{v['md5']}\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
