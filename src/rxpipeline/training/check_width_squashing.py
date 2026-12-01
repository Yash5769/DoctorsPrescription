"""
Checks how often the max_width cap forces horizontal squishing, broken
down by word length. If a large fraction of long words exceed max_width
before capping, their images are being aspect-distorted — a likely cause
of the length-dependent CER blowup.

Usage:
    python check_width_squishing.py \
        --manifest_path data/processed/unified/manifest.jsonl \
        --img_height 64 --max_width 512 --split test
"""

import argparse
import json
from collections import defaultdict

from PIL import Image


def length_bucket(n: int) -> str:
    if n <= 4:
        return "1-4 chars"
    elif n <= 7:
        return "5-7 chars"
    elif n <= 10:
        return "8-10 chars"
    else:
        return "11+ chars"


def main(args):
    records = []
    with open(args.manifest_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["official_split"] == args.split:
                records.append(rec)

    bucket_natural_widths = defaultdict(list)
    bucket_squished_count = defaultdict(int)
    bucket_total = defaultdict(int)

    for rec in records:
        try:
            with Image.open(rec["image_path"]) as img:
                w, h = img.size
        except FileNotFoundError:
            continue

        natural_w = int(w * (args.img_height / h))
        bucket = length_bucket(len(rec["transcription"]))
        bucket_natural_widths[bucket].append(natural_w)
        bucket_total[bucket] += 1
        if natural_w > args.max_width:
            bucket_squished_count[bucket] += 1

    print(f"Width analysis on '{args.split}' split, img_height={args.img_height}, "
          f"max_width={args.max_width}\n")
    print(f"{'Bucket':<12} {'Count':<8} {'Avg natural W':<15} {'% squished'}")
    print("-" * 55)
    for bucket in ["1-4 chars", "5-7 chars", "8-10 chars", "11+ chars"]:
        if bucket_total[bucket] == 0:
            continue
        widths = bucket_natural_widths[bucket]
        avg_w = sum(widths) / len(widths)
        pct_squished = 100 * bucket_squished_count[bucket] / bucket_total[bucket]
        print(f"{bucket:<12} {bucket_total[bucket]:<8} {avg_w:<15.1f} {pct_squished:.1f}%")

    print("\nIf '% squished' rises sharply for longer buckets, those words are being "
          "aspect-distorted by the max_width cap — raising --max_width should help "
          "directly, without needing any architecture change.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--img_height", type=int, default=64)
    parser.add_argument("--max_width", type=int, default=512)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    main(args)