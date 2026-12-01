"""
Merge RxHandBD + Doctor's Prescription BD into one unified manifest
(JSONL), with a hash-based check that no identical image appears in
both a train split and a test split (across or within datasets).

Usage:
    python merge_datasets.py \
        --rxhandbd_root /data/raw/rxhandbd \
        --doctorbd_root /data/raw/doctor_bd \
        --out_path /data/processed/unified/manifest.jsonl
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict

from rxpipeline.preprocessing.loaders.rxhandbd import RxHandBDDataset
from rxpipeline.preprocessing.loaders.doctor_bd import DoctorPrescriptionBDDataset


def load_all_records():
    rx = RxHandBDDataset(root_dir=args.rxhandbd_root, load_images=False)
    doc = DoctorPrescriptionBDDataset(root_dir=args.doctorbd_root, load_images=False)

    print(f"RxHandBD: {len(rx)} records")
    print(f"Doctor's Prescription BD: {len(doc)} records")

    rx.compute_image_hashes()
    doc.compute_image_hashes()

    return rx.records + doc.records


def resolve_leakage(records):
    """For any image hash that appears in more than one split, keep it in
    only the highest-priority split (test > val > train) and drop the
    duplicate(s) from the lower-priority split(s). This prevents a model
    from being evaluated on an image it was also trained on, at the cost
    of a slightly smaller training set."""
    SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}

    hash_to_records = defaultdict(list)
    for rec in records:
        hash_to_records[rec.image_sha1].append(rec)

    kept = []
    dropped_count = 0
    for h, recs in hash_to_records.items():
        if len(recs) == 1:
            kept.append(recs[0])
            continue
        # multiple records share this exact image — keep the one in the
        # highest-priority split, drop the rest
        recs_sorted = sorted(recs, key=lambda r: SPLIT_PRIORITY.get(r.official_split, 99))
        kept.append(recs_sorted[0])
        dropped_count += len(recs_sorted) - 1

    if dropped_count:
        print(f"\nResolved leakage: dropped {dropped_count} duplicate record(s) "
              f"from lower-priority splits (kept the test/val copy, removed from train).")

    return kept


def check_leakage(records):
    """Flag any image hash that shows up in both a train-labeled record
    and a test-labeled record. This catches accidental duplicates within
    or across the two source datasets before they contaminate results."""
    hash_to_splits = defaultdict(set)
    for rec in records:
        hash_to_splits[rec.image_sha1].add(rec.official_split)

    leaked = {h: splits for h, splits in hash_to_splits.items() if len(splits) > 1}
    if leaked:
        print(f"[WARNING] {len(leaked)} image(s) appear across multiple splits:")
        for h, splits in list(leaked.items())[:10]:
            print(f"  {h[:10]}... -> {splits}")
        if len(leaked) > 10:
            print(f"  ...and {len(leaked) - 10} more")
    else:
        print("No cross-split image duplicates found.")

    return leaked


def report_label_distribution(records):
    per_source = defaultdict(lambda: defaultdict(int))
    for rec in records:
        per_source[rec.source_dataset][rec.official_split] += 1

    print("\nSplit sizes by source:")
    for source, splits in per_source.items():
        print(f"  {source}: {dict(splits)}")


def write_manifest(records, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec)) + "\n")
    print(f"\nWrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rxhandbd_root", required=True)
    parser.add_argument("--doctorbd_root", required=True)
    parser.add_argument("--out_path", required=True)
    args = parser.parse_args()

    all_records = load_all_records()
    check_leakage(all_records)
    all_records = resolve_leakage(all_records)
    report_label_distribution(all_records)
    write_manifest(all_records, args.out_path)