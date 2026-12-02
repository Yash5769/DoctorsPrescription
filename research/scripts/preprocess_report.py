"""
Measures what each preprocessing operation does to IAM lines (EXP-A004).

Descriptive only: no recognition accuracy is measured here. Reports intensity
statistics, ink fraction before and after each operation, and the distribution
of estimated skew angles on a fixed random sample, and saves a contact sheet.

Usage (from the project root, with the GPU or project environment):
    python -I research/scripts/preprocess_report.py --iam data/raw/iam --splits research/splits \
        --out research/results/EXP-A004 --n 600 --seed 0
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")
from rxpipeline.htr import preprocess as P  # noqa: E402


def line_path(iam, line_id):
    form = line_id.rsplit("-", 1)[0]
    return iam / "lines" / line_id.split("-")[0] / form / f"{line_id}.png"


def summarize(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": round(float(x.mean()), 4), "std": round(float(x.std()), 4),
            "p5": round(float(np.percentile(x, 5)), 4), "median": round(float(np.median(x)), 4),
            "p95": round(float(np.percentile(x, 95)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iam", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    iam = Path(args.iam)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    ids = (Path(args.splits) / "iam_aachen_train_lines.txt").read_text().split()
    sample = random.Random(args.seed).sample(ids, args.n)

    ops_sets = {"none": [], "stretch": ["stretch"], "median": ["median"], "binarize": ["binarize"], "deskew": ["deskew"]}
    ink = {k: [] for k in ops_sets}
    changed = {k: [] for k in ops_sets}
    bg, ink_level, otsu, skews = [], [], [], []
    for line_id in sample:
        a = P.load_gray(line_path(iam, line_id))
        bg.append(float(np.median(a)))
        ink_level.append(float(np.percentile(a, 0.5)))
        otsu.append(P.otsu_threshold(a))
        skews.append(P.estimate_skew(a))
        for name, ops in ops_sets.items():
            b = P.apply_ops(a, ops)
            ink[name].append(float((b < 128).mean()))
            changed[name].append(float(np.abs(b.astype(np.int16) - a.astype(np.int16)).mean()))

    report = {
        "sample_size": args.n, "seed": args.seed,
        "background_median_level": summarize(bg),
        "ink_level_p0.5": summarize(ink_level),
        "otsu_threshold": summarize(otsu),
        "skew_estimate_degrees": summarize(skews),
        "skew_estimate_at_search_limit_fraction": round(float(np.mean(np.abs(skews) >= 5.0)), 4),
        "ink_fraction_below_128": {k: summarize(v) for k, v in ink.items()},
        "mean_abs_pixel_change": {k: summarize(v) for k, v in changed.items()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # contact sheet: 6 lines x 5 variants, each resized to height 48
    rows = []
    for line_id in sample[:6]:
        a = P.load_gray(line_path(iam, line_id))
        tiles = [P.resize_to_height(P.apply_ops(a, ops), 48, 700) for ops in ops_sets.values()]
        row = np.full((52, sum(t.shape[1] + 6 for t in tiles)), 200, dtype=np.uint8)
        x = 0
        for t in tiles:
            row[2:50, x:x + t.shape[1]] = t
            x += t.shape[1] + 6
        rows.append(row)
    width = max(r.shape[1] for r in rows)
    sheet = np.full((sum(r.shape[0] for r in rows), width), 200, dtype=np.uint8)
    y = 0
    for r in rows:
        sheet[y:y + r.shape[0], :r.shape[1]] = r
        y += r.shape[0]
    Image.fromarray(sheet).save(out / "contact_sheet.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
