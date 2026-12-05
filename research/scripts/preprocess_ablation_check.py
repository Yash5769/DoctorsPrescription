"""
Pre-launch check for ABL-PRE1: each config must differ from the control only in data.ops,
the loader must really apply the operation, and the source files must match the ones the
control run used. Validation split only; writes numbers, no images.

    PYTHONPATH=src python research/scripts/preprocess_ablation_check.py --out research/results/EXP-B1-P1-V1

Refuses to overwrite an existing output directory.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rxpipeline.htr.iam import IamLineDataset, build_vocab, read_ids, read_labels
from rxpipeline.htr.train import load_config, sha256_file

CONTROL_CONFIG = "configs/htr/b1_iam_augstrong.toml"
CONTROL_ENV = "research/results/EXP-B1-A1-S1/environment.json"
OPS = ("stretch", "median", "binarize", "deskew")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")

    control = load_config(CONTROL_CONFIG, [])
    d = control["data"]
    labels = read_labels(d["iam_root"], d["label_source"])
    splits = Path(d["splits_dir"])
    vocab = build_vocab(read_ids(splits / d["train_ids"]), labels)
    ids = read_ids(splits / d["val_ids"])

    def images(ops):
        return IamLineDataset(d["iam_root"], ids, labels, vocab, ops=ops, height=d["height"],
                              max_width=d["max_width"], cache_dir=d["cache_dir"]).images

    def dark(ims):
        return round(sum(int((a < 128).sum()) for a in ims) / sum(a.size for a in ims), 4)

    base = images([])
    report = {"split": "validation", "lines": len(ids), "control_dark_fraction": dark(base), "ops": {}}
    for op in OPS:
        path = f"configs/htr/b1_iam_pre_{op}.toml"
        cfg = load_config(path, [])
        expected = json.loads(json.dumps(control))
        expected["data"]["ops"] = [op]
        if cfg != expected:
            raise SystemExit(f"{path} differs from the control in more than data.ops")
        ims = images([op])
        same_width = all(a.shape == b.shape for a, b in zip(base, ims))
        changed = sum(a.shape != b.shape or bool((a != b).any()) for a, b in zip(base, ims))
        diff = [np.abs(a.astype(int) - b.astype(int)).mean() for a, b in zip(base, ims) if a.shape == b.shape]
        report["ops"][op] = {"lines_changed": changed, "all_shapes_unchanged": same_width,
                             "mean_abs_pixel_difference": round(float(np.mean(diff)), 3),
                             "dark_fraction": dark(ims)}
        if changed == 0:
            raise SystemExit(f"operation '{op}' changed no validation line")

    used = json.loads(Path(CONTROL_ENV).read_text(encoding="utf-8"))["code_sha256"]
    now = {p.name: sha256_file(p) for p in sorted(Path("src/rxpipeline/htr").glob("*.py"))}
    report["source_files_differing_from_control_run"] = sorted(k for k in set(used) | set(now) if used.get(k) != now.get(k))

    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
