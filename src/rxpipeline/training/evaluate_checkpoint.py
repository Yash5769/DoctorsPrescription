"""
Evaluate a saved checkpoint on any split (train/val/test) without retraining.

Usage:
    python evaluate_checkpoint.py \
        --manifest_path data/processed/unified/manifest.jsonl \
        --vocab_path experiments/stage2_word_recognition/vocab.json \
        --checkpoint_path experiments/stage2_word_recognition/checkpoints/best.pt \
        --split test
"""

import argparse

import torch
from torch.utils.data import DataLoader

from rxpipeline.preprocessing.vocab import CTCVocab
from rxpipeline.preprocessing.word_recognition_dataset import (
    load_manifest, make_splits, WordRecognitionDataset, ctc_collate_fn,
)
from rxpipeline.models.text_recognizer import ConvNeXtCTCRecognizer
from rxpipeline.eval.metrics import corpus_cer_wer
from rxpipeline.training.checkpoint_utils import resolve_image_size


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

    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}, "
          f"evaluating on '{args.split}' split ({len(target_records)} samples)")

    all_preds, all_refs = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            log_probs = model(images)
            pred_ids = log_probs.argmax(dim=-1).permute(1, 0)
            for ids, ref in zip(pred_ids.tolist(), batch["texts"]):
                all_preds.append(vocab.decode_greedy(ids))
                all_refs.append(ref)

    metrics = corpus_cer_wer(all_preds, all_refs)
    print(f"\n{args.split} CER: {metrics['cer']:.4f}")
    print(f"{args.split} WER: {metrics['wer']:.4f}")

    print("\nSample predictions (first 10):")
    for pred, ref in list(zip(all_preds, all_refs))[:10]:
        marker = "OK " if pred == ref else "ERR"
        print(f"  [{marker}] pred='{pred}'  ref='{ref}'")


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