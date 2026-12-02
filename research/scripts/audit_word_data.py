"""
Read-only audit of the local prescription word datasets.

Reports image geometry, CTC time-step feasibility, label statistics and
near-duplicate images across train/test. Writes results to a new directory and
refuses to overwrite an existing one.

Usage (from the project root):
    python research/scripts/audit_word_data.py --out research/results/EXP-A001
"""

import argparse
import collections
import json
import platform
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "src")
from rxpipeline.preprocessing.word_recognition_dataset import load_manifest, make_splits  # noqa: E402

STRIDE = 16
THRESHOLDS = (0.99, 0.95, 0.90)


def ctc_steps_needed(text):
    """CTC needs one step per character plus a blank between repeated characters."""
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


def thumbnails(records):
    """32x32 grayscale, zero mean, unit norm: a dot product is then a correlation."""
    rows = []
    for r in records:
        with Image.open(r["image_path"]) as im:
            v = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        v -= v.mean()
        rows.append(v / (np.linalg.norm(v) + 1e-8))
    return np.stack(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", default="data/processed/unified/manifest.jsonl")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    train, val, test = make_splits(load_manifest(args.manifest_path))
    report = {"python": platform.python_version(), "stride": STRIDE, "datasets": {}}

    for source in ("RxHandBD", "DoctorPrescriptionBD"):
        splits = {
            name: [r for r in recs if r["source_dataset"] == source]
            for name, recs in (("train", train), ("val", val), ("test", test))
        }
        entry = {"counts": {k: len(v) for k, v in splits.items()}}

        sizes = []
        for r in splits["train"] + splits["val"] + splits["test"]:
            with Image.open(r["image_path"]) as im:
                sizes.append(im.size)
        entry["square_images"] = sum(w == h for w, h in sizes)
        entry["total_images"] = len(sizes)

        # CTC feasibility of each test image at its own width, without batch padding
        entry["test_infeasible"] = {}
        for height, max_width in ((64, 512), (160, 1280)):
            bad = 0
            for r in splits["test"]:
                with Image.open(r["image_path"]) as im:
                    w, h = im.size
                steps = max(1, min(int(w * height / h), max_width) // STRIDE)
                bad += ctc_steps_needed(r["transcription"]) > steps
            entry["test_infeasible"][f"H{height}_W{max_width}"] = bad

        train_labels = {r["transcription"] for r in splits["train"]}
        train_lower = {t.lower() for t in train_labels}
        entry["unique_train_labels"] = len(train_labels)
        entry["test_label_unseen"] = sum(r["transcription"] not in train_labels for r in splits["test"])
        entry["test_label_unseen_casefold"] = sum(
            r["transcription"].lower() not in train_lower for r in splits["test"]
        )

        sims = thumbnails(splits["test"]) @ thumbnails(splits["train"]).T
        best = sims.argmax(axis=1)
        best_sim = sims[np.arange(len(best)), best]
        same_label = np.array([
            r["transcription"].lower() == splits["train"][j]["transcription"].lower()
            for r, j in zip(splits["test"], best)
        ])
        entry["near_duplicates_test_vs_train"] = {
            str(t): {
                "test_images": int((best_sim >= t).sum()),
                "with_same_label": int(((best_sim >= t) & same_label).sum()),
            }
            for t in THRESHOLDS
        }
        top = np.argsort(-best_sim)[:12]
        entry["closest_pairs"] = [
            {
                "similarity": round(float(best_sim[i]), 4),
                "test": splits["test"][i]["sample_id"],
                "test_label": splits["test"][i]["transcription"],
                "train": splits["train"][best[i]]["sample_id"],
                "train_label": splits["train"][best[i]]["transcription"],
            }
            for i in top
        ]
        report["datasets"][source] = entry

    labels = collections.Counter(r["transcription"] for r in train + val + test)
    report["all"] = {"unique_labels": len(labels), "labels_seen_once": sum(v == 1 for v in labels.values())}

    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
