"""
EXP-A005b: for RxHandBD v3 raw images (512x512), measure (1) how many grey levels the images use (are they
binarised?), (2) the ink bounding box (pixels darker than 128, ignoring components touching the image border, which
are fragments of neighbouring words), and (3) CTC feasibility at height 64 / width stride 8 if each image is cropped
to that box. No training; reads images and the EXP-A005 index only.
    python -I research/scripts/audit_rxhandbd_ink.py --raw data/raw/rxhandbd_raw/RxHandBD-Raw \
        --index research/results/EXP-A005/image_index.tsv --out research/results/EXP-A005b
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def ink_box(a, thr=128):
    """Bounding box of dark pixels after dropping connected components that touch the border (4-connectivity)."""
    ink = a < thr
    h, w = ink.shape
    seen = np.zeros_like(ink)
    stack = [(y, x) for y in (0, h - 1) for x in range(w) if ink[y, x]] + \
            [(y, x) for x in (0, w - 1) for y in range(h) if ink[y, x]]
    for y, x in stack:
        seen[y, x] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and ink[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    keep = ink & ~seen
    if not keep.any():
        keep = ink
    if not keep.any():
        return None
    ys, xs = np.where(keep)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def frames(w, h, height=64):
    w64 = max(1, round(w * height / h))
    return max(1, ((w64 + 1) // 2) // 4)


def need(s):
    return len(s) + sum(1 for a, b in zip(s, s[1:]) if a == b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    rows = list(csv.DictReader(open(a.index, encoding="utf-8"), delimiter="\t"))
    levels, aspects, inf_crop, inf_full, empty, boxes = [], [], 0, 0, 0, {}
    for r in rows:
        g = np.asarray(Image.open(Path(a.raw) / "Images" / r["image"]).convert("L"))
        levels.append(len(np.unique(g)))
        b = ink_box(g)
        if b is None:
            empty += 1
            continue
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        boxes[r["image"]] = b
        aspects.append(bw / bh)
        inf_crop += frames(bw, bh) < need(r["label"])
        inf_full += frames(512, 512) < need(r["label"])
    q = lambda v: {"min": round(min(v), 3), "p5": round(sorted(v)[len(v) // 20], 3), "median": round(statistics.median(v), 3),  # noqa: E731
                   "p95": round(sorted(v)[len(v) * 19 // 20], 3), "max": round(max(v), 3)}
    rep = {"images": len(rows), "grey_levels_per_image": q(levels),
           "images_with_at_most_16_levels": sum(1 for l in levels if l <= 16),
           "no_ink_found": empty, "ink_box_aspect_w_over_h": q(aspects),
           "ctc_infeasible_h64_stride8": {"full_square": inf_full, "cropped_to_ink": inf_crop, "labels": len(rows)}}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    with open(out / "ink_boxes.tsv", "w", encoding="utf-8") as f:
        f.write("image\tx0\ty0\tx1\ty1\n")
        for n, b in sorted(boxes.items()):
            f.write(n + "\t" + "\t".join(map(str, b)) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
