"""
Evaluate a trained run on a split. Settings (image size, preprocessing, labels, vocabulary)
come from the checkpoint, so they cannot drift from training.

    python -m rxpipeline.htr.evaluate --run runs/EXP-B1-001 --split val
    python -m rxpipeline.htr.evaluate --run runs/EXP-B1-001 --split test --confirm_final

The test split is evaluated only with --confirm_final, and every such evaluation is appended
to <run>/test_evaluations.jsonl. Choose all settings on validation first.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rxpipeline.htr.iam import IamLineDataset, collate, read_ids, read_labels
from rxpipeline.htr.train import build_model, evaluate
from rxpipeline.preprocessing.vocab import CTCVocab

SPLIT_KEYS = {"train": "train_ids", "val": "val_ids", "test": "test_ids"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--split", choices=list(SPLIT_KEYS), default="val")
    ap.add_argument("--confirm_final", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_final:
        raise SystemExit("Refusing to evaluate on the test split without --confirm_final.")

    run = Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(run / args.checkpoint, map_location=device)
    cfg = ck["config"]
    d = cfg["data"]

    vocab = CTCVocab(ck["idx2char"][1:])
    labels = read_labels(d["iam_root"], d["label_source"])
    ids = read_ids(Path(d["splits_dir"]) / d[SPLIT_KEYS[args.split]])
    ds = IamLineDataset(d["iam_root"], ids, labels, vocab, ops=d["ops"], height=d["height"],
                        max_width=d["max_width"], cache_dir=d.get("cache_dir"))
    loader = DataLoader(ds, batch_size=cfg["train"]["eval_batch_size"], shuffle=False, collate_fn=collate)
    model = build_model(cfg, vocab.size).to(device)
    model.load_state_dict(ck["model_state_dict"])

    ctc = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    metrics, preds = evaluate(model, loader, vocab, device, ctc)
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "split": args.split, "checkpoint": args.checkpoint,
              "epoch": ck["epoch"], "lines": len(ds), **metrics}
    print(json.dumps(record, indent=2))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(run / f"predictions_{args.split}_{stamp}.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tprediction\n")
        for i, r, p in preds:
            f.write(f"{i}\t{r}\t{p}\n")
    if args.split == "test":
        with open(run / "test_evaluations.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
