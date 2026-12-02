"""
Does the batch composition (padding) change B1's predictions? Evaluates one run on the
validation split with several evaluation batch sizes and reports CER for each, plus the
number of lines whose prediction differs from batch size 1.

    PYTHONPATH=src python -I research/scripts/batch_sensitivity.py --run runs/EXP-B1-001 \
        --out research/results/EXP-B1-001-S1

Validation split only. Refuses to overwrite an existing output directory.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rxpipeline.htr.iam import IamLineDataset, collate, read_ids, read_labels
from rxpipeline.htr.train import build_model, evaluate
from rxpipeline.preprocessing.vocab import CTCVocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 32, 128])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(args.run) / "best.pt", map_location=device)
    cfg, d = ck["config"], ck["config"]["data"]
    vocab = CTCVocab(ck["idx2char"][1:])
    labels = read_labels(d["iam_root"], d["label_source"])
    ids = read_ids(Path(d["splits_dir"]) / d["val_ids"])
    ds = IamLineDataset(d["iam_root"], ids, labels, vocab, ops=d["ops"], height=d["height"],
                        max_width=d["max_width"], cache_dir=d.get("cache_dir"))
    model = build_model(cfg, vocab.size).to(device)
    model.load_state_dict(ck["model_state_dict"])
    ctc = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)

    results, preds_by_size = {}, {}
    for bs in args.sizes:
        loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
        metrics, preds = evaluate(model, loader, vocab, device, ctc)
        results[bs] = {k: round(float(v), 5) for k, v in metrics.items()}
        preds_by_size[bs] = preds
        print(bs, results[bs], flush=True)

    ref = preds_by_size[args.sizes[0]]
    # preds layout is whatever evaluate returns; compare element-wise as strings
    for bs in args.sizes[1:]:
        diff = sum(str(a) != str(b) for a, b in zip(ref, preds_by_size[bs]))
        results[bs]["lines_different_from_first_size"] = diff
    (out / "report.json").write_text(json.dumps({"run": args.run, "lines": len(ds), "results": results}, indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
