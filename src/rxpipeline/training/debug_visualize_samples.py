"""
Sanity-check tool: saves a handful of word images from the manifest, each
renamed to include its assigned label, so you can open them in File
Explorer and visually confirm the image actually matches the text the
loader thinks it has. Run this BEFORE assuming poor CER is purely a
training-length issue — a silent image/label mismatch would produce
exactly the kind of "confidently wrong, short guesses" pattern we saw.

Usage:
    python debug_visualize_samples.py \
        --manifest_path data/processed/unified/manifest.jsonl \
        --out_dir debug_samples --n 15 --split test
"""

import argparse
import json
import random
import shutil
from pathlib import Path


def load_manifest(manifest_path):
    records = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def main(args):
    records = load_manifest(args.manifest_path)
    pool = [r for r in records if r["official_split"] == args.split]
    if args.source:
        pool = [r for r in pool if r["source_dataset"] == args.source]

    if not pool:
        print(f"No records found for split='{args.split}'"
              + (f", source='{args.source}'" if args.source else ""))
        return

    random.seed(args.seed)
    sample = random.sample(pool, min(args.n, len(pool)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, rec in enumerate(sample):
        src_path = Path(rec["image_path"])
        if not src_path.exists():
            print(f"[MISSING] {src_path} (label was supposed to be '{rec['transcription']}')")
            continue

        # sanitize label for use in a filename
        safe_label = "".join(c if c.isalnum() else "_" for c in rec["transcription"])
        dest_name = f"{i:02d}__label_is_{safe_label}{src_path.suffix}"
        shutil.copy(src_path, out_dir / dest_name)

    print(f"Copied {len(sample)} images to {out_dir.resolve()}")
    print("Open that folder and check: does each image's handwriting actually "
          "say the text baked into its filename? If even a few don't match, "
          "that's a loader bug, not a training-length issue.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--out_dir", default="debug_samples")
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--split", default="test")
    parser.add_argument("--source", default=None, help="Optional: RxHandBD or DoctorPrescriptionBD")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    main(args)