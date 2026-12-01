"""
Stage 2 training: medical domain adaptation of the ConvNeXt+BiLSTM+CTC
word recognizer on the unified RxHandBD + Doctor's Prescription BD manifest.

Usage (fresh run):
    python train_word_recognition.py \
        --manifest_path data/processed/unified/manifest.jsonl \
        --vocab_path experiments/stage2_word_recognition/vocab.json \
        --checkpoint_dir experiments/stage2_word_recognition/checkpoints \
        --epochs 20 --batch_size 32 --lr 1e-4

Usage (resume and extend to a higher total epoch count):
    python train_word_recognition.py \
        --manifest_path data/processed/unified/manifest.jsonl \
        --vocab_path experiments/stage2_word_recognition/vocab.json \
        --checkpoint_dir experiments/stage2_word_recognition/checkpoints \
        --resume_from experiments/stage2_word_recognition/checkpoints/best.pt \
        --epochs 60 --batch_size 32 --lr 1e-4

Note: --epochs is always the TOTAL target epoch count, not "epochs to add".
Resuming from epoch 20 with --epochs 60 runs epochs 21 through 60.
"""

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rxpipeline.preprocessing.vocab import build_vocab_from_manifest, CTCVocab
from rxpipeline.preprocessing.word_recognition_dataset import (
    load_manifest,
    make_splits,
    WordRecognitionDataset,
    ctc_collate_fn,
)
from rxpipeline.models.text_recognizer import ConvNeXtCTCRecognizer
from rxpipeline.eval.metrics import corpus_cer_wer
from rxpipeline.training.checkpoint_utils import resolve_image_size, load_best_val_cer


def evaluate(model, loader, vocab, device):
    model.eval()
    all_preds, all_refs = [], []

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            log_probs = model(images)  # (T, B, vocab_size)

            # greedy decode: argmax per time-step, then CTC-collapse
            pred_ids = log_probs.argmax(dim=-1).permute(1, 0)  # (B, T)
            for ids, ref in zip(pred_ids.tolist(), batch["texts"]):
                all_preds.append(vocab.decode_greedy(ids))
                all_refs.append(ref)

    model.train()
    return corpus_cer_wer(all_preds, all_refs)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.vocab_path).parent.mkdir(parents=True, exist_ok=True)

    # --- image size (resolved before the datasets are built) ---
    ckpt = None
    if args.resume_from:
        print(f"Resuming from checkpoint: {args.resume_from}")
        ckpt = torch.load(args.resume_from, map_location=device)
        resolve_image_size(args, ckpt)
    else:
        args.img_height = 64 if args.img_height is None else args.img_height
        args.max_width = 512 if args.max_width is None else args.max_width

    # --- vocab ---
    if os.path.exists(args.vocab_path):
        vocab = CTCVocab.load(args.vocab_path)
        print(f"Loaded existing vocab ({vocab.size} tokens) from {args.vocab_path}")
    else:
        vocab = build_vocab_from_manifest(args.manifest_path)
        vocab.save(args.vocab_path)
        print(f"Built new vocab ({vocab.size} tokens), saved to {args.vocab_path}")

    # --- data ---
    records = load_manifest(args.manifest_path)
    train_records, val_records, test_records = make_splits(records, val_fraction=args.val_fraction)
    print(f"Split sizes -> train: {len(train_records)}, val: {len(val_records)}, test: {len(test_records)}")

    train_ds = WordRecognitionDataset(train_records, vocab, img_height=args.img_height,
                                       max_width=args.max_width, augment=True)
    val_ds = WordRecognitionDataset(val_records, vocab, img_height=args.img_height,
                                     max_width=args.max_width, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=ctc_collate_fn, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=ctc_collate_fn, num_workers=args.num_workers)

    # --- model ---
    model = ConvNeXtCTCRecognizer(vocab_size=vocab.size).to(device)
    ctc_loss_fn = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_val_cer = float("inf")

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1

        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print("  Restored optimizer state (momentum, etc.) too.")
        else:
            print("  No optimizer state in this checkpoint (older format) — "
                  "optimizer starts fresh, model weights still resumed correctly.")

        # taken from best.pt itself: epoch_N.pt may be older or lack a score
        best_val_cer = load_best_val_cer(args.checkpoint_dir, device)
        print(f"  Resuming at epoch {start_epoch}, best_val_cer so far: {best_val_cer:.4f}")

        if start_epoch > args.epochs:
            print(f"  --epochs ({args.epochs}) is <= the checkpoint's epoch ({ckpt.get('epoch', 0)}). "
                  f"Nothing to do — raise --epochs above {ckpt.get('epoch', 0)} to continue training.")
            return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader):
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            label_lengths = batch["label_lengths"].to(device)

            optimizer.zero_grad()
            log_probs = model(images)  # (T, B, vocab_size)
            input_lengths = model.input_lengths_for_batch(images).to(device)

            # CTC requires input_length >= label_length per sample — skip
            # batches that violate this rather than letting the loss blow up,
            # and print a warning so you can see how often it happens (a
            # frequent warning means max_width/img_height need tuning)
            if (label_lengths > input_lengths).any():
                print(f"  [skip] epoch {epoch} step {step}: a label is longer than "
                      f"the model's time-steps ({input_lengths[0].item()}) — "
                      f"consider raising --max_width or --img_height")
                continue

            loss = ctc_loss_fn(log_probs, labels, input_lengths, label_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()

            if step % args.log_every == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")

        avg_loss = total_loss / max(len(train_loader), 1)
        val_metrics = evaluate(model, val_loader, vocab, device)
        print(f"== epoch {epoch} done. avg_train_loss={avg_loss:.4f} "
              f"val_cer={val_metrics['cer']:.4f} val_wer={val_metrics['wer']:.4f} ==")

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "val_cer": val_metrics["cer"],
            "img_height": args.img_height,
            "max_width": args.max_width,
        }
        torch.save(checkpoint, Path(args.checkpoint_dir) / f"epoch_{epoch}.pt")

        if val_metrics["cer"] < best_val_cer:
            best_val_cer = val_metrics["cer"]
            best_path = Path(args.checkpoint_dir) / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"  -> new best (val_cer={best_val_cer:.4f}), saved to {best_path}")

    print(f"\nTraining complete. Best val CER: {best_val_cer:.4f}")
    print("Run a separate eval pass on test_records (held out, untouched) "
          "once you've picked a checkpoint via validation — don't tune on test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--vocab_path", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--resume_from", default=None,
                         help="Path to a checkpoint (.pt) to resume from. Omit for a fresh run.")
    parser.add_argument("--epochs", type=int, default=20,
                         help="TOTAL target epoch count (not epochs-to-add when resuming)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img_height", type=int, default=None,
                         help="Fresh run default: 64. When resuming, defaults to the checkpoint's value.")
    parser.add_argument("--max_width", type=int, default=None,
                         help="Fresh run default: 512. When resuming, defaults to the checkpoint's value.")
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()

    main(args)