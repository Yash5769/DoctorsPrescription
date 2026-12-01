"""
Diagnostic: evaluates a checkpoint and buckets results by reference word
length, so we can see whether errors concentrate on longer words (pointing
to a CTC alignment/capacity problem) or are spread evenly (pointing to a
general recognition weakness instead).

Usage:
    python analyze_errors_by_length.py \
        --manifest_path data/processed/unified/manifest.jsonl \
        --vocab_path experiments/stage2_word_recognition/vocab.json \
        --checkpoint_path experiments/stage2_word_recognition/checkpoints/best.pt \
        --split test
"""

import argparse
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from rxpipeline.preprocessing.vocab import CTCVocab
from rxpipeline.preprocessing.word_recognition_dataset import (
    load_manifest, make_splits, WordRecognitionDataset, ctc_collate_fn,
)
from rxpipeline.models.text_recognizer import ConvNeXtCTCRecognizer
from rxpipeline.eval.metrics import cer as cer_fn
from rxpipeline.training.checkpoint_utils import resolve_image_size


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint_path, map_location=device)
    resolve_image_size(args, ckpt)

    vocab = CTCVocab.load(args.vocab_path)
    records = load_manifest(args.manifest_path)
    train_records, val_records, test_records = make_splits(records)
    split_map = {"train": train_records, "val": val_records, "test": test_records}
    target_records = split_map[args.split]

    ds = WordRecognitionDataset(target_records, vocab, img_height=args.img_height,
                                 max_width=args.max_width, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=ctc_collate_fn)

    model = ConvNeXtCTCRecognizer(vocab_size=vocab.size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bucket_cers = defaultdict(list)
    bucket_pred_lengths = defaultdict(list)
    bucket_counts = defaultdict(int)

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            log_probs = model(images)
            pred_ids = log_probs.argmax(dim=-1).permute(1, 0)

            for ids, ref in zip(pred_ids.tolist(), batch["texts"]):
                pred = vocab.decode_greedy(ids)
                bucket = length_bucket(len(ref))
                bucket_cers[bucket].append(cer_fn(pred, ref))
                bucket_pred_lengths[bucket].append(len(pred) - len(ref))  # signed diff
                bucket_counts[bucket] += 1

    print(f"Length-stratified results on '{args.split}' split "
          f"(checkpoint epoch {ckpt.get('epoch', '?')}):\n")
    print(f"{'Bucket':<12} {'Count':<8} {'Mean CER':<10} {'Avg len(pred)-len(ref)'}")
    print("-" * 55)

    for bucket in ["1-4 chars", "5-7 chars", "8-10 chars", "11+ chars"]:
        if bucket_counts[bucket] == 0:
            continue
        mean_cer = sum(bucket_cers[bucket]) / len(bucket_cers[bucket])
        mean_len_diff = sum(bucket_pred_lengths[bucket]) / len(bucket_pred_lengths[bucket])
        print(f"{bucket:<12} {bucket_counts[bucket]:<8} {mean_cer:<10.4f} {mean_len_diff:+.2f}")

    print("\nA strongly negative 'avg len(pred)-len(ref)' for longer buckets means the "
          "model is systematically truncating long words — a CTC alignment/capacity "
          "issue, not a general recognition weakness. Near-zero across all buckets "
          "would instead suggest errors are just ordinary misreads, spread evenly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--vocab_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--img_height", type=int, default=None, help="Defaults to the checkpoint's value.")
    parser.add_argument("--max_width", type=int, default=None, help="Defaults to the checkpoint's value.")
    args = parser.parse_args()

    main(args)