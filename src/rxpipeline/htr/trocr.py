"""
B4: fine-tune TrOCR (pre-trained "stage 1" weights, not the IAM-fine-tuned release) on IAM lines,
Aachen split, with our labels. Plan and departures: research/04_experiment_registry.md, EXP-B4.

    python -m rxpipeline.htr.trocr train --config configs/htr/b4_iam_trocr_base_stage1.toml --exp_id EXP-B4-S1 [--resume]
    python -m rxpipeline.htr.trocr evaluate --run runs/EXP-B4-S1 --split val
    python -m rxpipeline.htr.trocr evaluate --run runs/EXP-B4-S1 --split test --confirm_final

Run directory as for B1: config.json, environment.json, metrics.jsonl, last.pt (resume), best.pt,
predictions_val.tsv, summary.json; copies without checkpoints in research/results/<ID>.
Images: the original-resolution IAM line PNG, converted to RGB and resized to 384x384 by the
model's own image processor (TrOCR's design). Decoding during training and in the primary result:
greedy (num_beams = 1), like the CTC models; `evaluate --num_beams 10` gives the paper's beam size.
"""

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

from rxpipeline.eval.metrics import corpus_cer_wer
from rxpipeline.htr.iam import line_image_path, read_ids, read_labels
from rxpipeline.htr.train import environment_info, git_info, load_config, set_seed, sha256_file

SPLIT_KEYS = {"train": "train_ids", "val": "val_ids", "test": "test_ids"}


# ----------------------------------------------------------------------------- data

def augment_image(img: Image.Image, rng: random.Random, a: dict) -> Image.Image:
    """Greyscale PIL line image (white paper) -> augmented image, with B1's families and ranges
    (rxpipeline.htr.augment): each family is applied independently with probability p —
    geometry (rotation, horizontal shear as a pixel-space tangent, vertical scale), contrast and
    brightness, gamma — and strokes are thickened with probability `morph` or thinned with
    probability `morph` (3x3 dilation or erosion of the ink)."""
    if rng.random() < a["p"]:
        w, h = img.size
        img = img.resize((w, max(8, int(round(h * rng.uniform(*a["scale_y"]))))), Image.BILINEAR)
        sh = rng.uniform(-a["shear"], a["shear"])
        w, h = img.size
        img = img.transform((w + int(abs(sh) * h), h), Image.AFFINE,
                            (1, sh, -sh * h if sh > 0 else 0, 0, 1, 0), Image.BILINEAR, fillcolor=255)
        img = img.rotate(rng.uniform(-a["rotate_deg"], a["rotate_deg"]), Image.BILINEAR, expand=True, fillcolor=255)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if rng.random() < a["p"]:
        arr = (arr - 0.5) * rng.uniform(*a["contrast"]) + 0.5 + rng.uniform(-a["brightness"], a["brightness"])
    arr = np.clip(arr, 1e-6, 1.0)
    if rng.random() < a["p"]:
        arr = arr ** rng.uniform(*a["gamma"])
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    r = rng.random()
    if r < a["morph"]:
        img = img.filter(ImageFilter.MinFilter(3))    # darker pixels spread: thicker ink
    elif r < 2 * a["morph"]:
        img = img.filter(ImageFilter.MaxFilter(3))    # thinner ink
    return img


def augment_trocr(img: Image.Image, rng: random.Random, a: dict) -> Image.Image:
    """TrOCR paper's handwritten augmentation: one of seven choices with equal probability —
    the original image, random rotation (-10 to 10 degrees), Gaussian blur, dilation, erosion,
    downscaling, underlining. The paper does not give blur, downscale or underline strengths;
    ours are in the config (blur_radius, downscale, underline_width)."""
    k = rng.randrange(7)
    if k == 1:
        return img.rotate(rng.uniform(-a["rotate_deg"], a["rotate_deg"]), Image.BILINEAR, expand=True, fillcolor=255)
    if k == 2:
        return img.filter(ImageFilter.GaussianBlur(rng.uniform(*a["blur_radius"])))
    if k == 3:
        return img.filter(ImageFilter.MinFilter(3))      # thicker ink (dilation of dark strokes)
    if k == 4:
        return img.filter(ImageFilter.MaxFilter(3))      # thinner ink (erosion)
    if k == 5:
        w, h = img.size
        s = rng.uniform(*a["downscale"])
        small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if k == 6:
        arr = np.asarray(img).copy()
        h = arr.shape[0]
        y = int(h * rng.uniform(0.75, 0.95))
        arr[y: y + a["underline_width"], :] = 0
        return Image.fromarray(arr)
    return img


class TrOCRLines(Dataset):
    def __init__(self, iam_root, ids, labels, processor, max_target_tokens, augment=None, seed=0):
        self.iam_root, self.ids, self.labels = iam_root, list(ids), labels
        self.processor, self.max_tokens = processor, max_target_tokens
        self.augment, self.rng = augment, random.Random(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        lid = self.ids[i]
        img = ImageOps.grayscale(Image.open(line_image_path(self.iam_root, lid)))
        if self.augment:
            fn = augment_trocr if self.augment.get("kind", "b1") == "trocr" else augment_image
            img = fn(img, self.rng, self.augment)
        pix = self.processor(images=img.convert("RGB"), return_tensors="pt").pixel_values[0]
        tok = self.processor.tokenizer(self.labels[lid], max_length=self.max_tokens, truncation=True).input_ids
        return {"id": lid, "text": self.labels[lid], "pixel_values": pix, "labels": tok}


def collate(batch, pad_id=-100):
    n = max(len(b["labels"]) for b in batch)
    lab = torch.full((len(batch), n), pad_id, dtype=torch.long)
    for k, b in enumerate(batch):
        lab[k, : len(b["labels"])] = torch.tensor(b["labels"])
    return {"ids": [b["id"] for b in batch], "texts": [b["text"] for b in batch],
            "pixel_values": torch.stack([b["pixel_values"] for b in batch]), "labels": lab}


# ----------------------------------------------------------------------------- model

def load_model(model_dir, grad_ckpt):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from transformers.models.trocr.modeling_trocr import TrOCRSinusoidalPositionalEmbedding
    processor = TrOCRProcessor.from_pretrained(model_dir)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir)
    # transformers builds the model on the "meta" device before loading weights; the decoder's
    # sinusoidal position table is a plain tensor (not in the checkpoint), so it stays empty. Rebuild it.
    for mod in model.modules():
        if isinstance(mod, TrOCRSinusoidalPositionalEmbedding) and mod.weights is not None and mod.weights.is_meta:
            mod.weights = mod.get_embedding(mod.weights.size(0), mod.embedding_dim, mod.padding_idx)
    empty = [n for n, x in list(model.named_parameters()) + list(model.named_buffers()) if x.is_meta]
    if empty:
        raise RuntimeError(f"tensors left uninitialised after loading: {empty[:5]}")
    tok = processor.tokenizer
    # The stage-1 top-level config leaves these unset; values from its decoder/generation config.
    model.config.decoder_start_token_id = model.config.decoder.decoder_start_token_id  # 2 = </s>
    model.config.pad_token_id = tok.pad_token_id                                         # 1
    model.config.eos_token_id = tok.eos_token_id                                         # 2
    model.generation_config.decoder_start_token_id = model.config.decoder_start_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.num_beams = 1
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return processor, model


@torch.no_grad()
def evaluate(model, processor, loader, device, amp, max_new_tokens, num_beams=1):
    model.eval()
    preds, refs, ids, t0 = [], [], [], time.perf_counter()
    for b in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model.generate(b["pixel_values"].to(device), max_new_tokens=max_new_tokens, num_beams=num_beams,
                                 do_sample=False, use_cache=True)
        preds += processor.batch_decode(out, skip_special_tokens=True)
        refs += b["texts"]
        ids += b["ids"]
    secs = time.perf_counter() - t0
    model.train()
    m = corpus_cer_wer(preds, refs)
    m["line_accuracy"] = sum(p == r for p, r in zip(preds, refs)) / max(len(refs), 1)
    m["seconds_per_line"] = secs / max(len(refs), 1)
    return m, list(zip(ids, refs, preds))


def lr_at(step, total, warm, peak, kind="cosine", init=1e-8):
    """cosine: linear warm-up to peak, cosine to 0 at `total`.
    inverse_sqrt (fairseq, the TrOCR README): linear from `init` to peak over `warm` updates,
    then peak * sqrt(warm / update)."""
    if kind == "inverse_sqrt":
        u = step + 1
        if u <= warm:
            return init + (peak - init) * u / warm
        return peak * math.sqrt(warm / u)
    if step < warm:
        return peak * (step + 1) / warm
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))


# ----------------------------------------------------------------------------- train

def train(args):
    from transformers.optimization import Adafactor
    cfg = load_config(args.config, args.overrides)
    t, d, m = cfg["train"], cfg["data"], cfg["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir, results_dir = Path(args.runs_dir) / args.exp_id, Path(args.results_dir) / args.exp_id
    if args.resume:
        if not (run_dir / "last.pt").exists():
            raise SystemExit(f"nothing to resume in {run_dir}")
    elif run_dir.exists() or results_dir.exists():
        raise SystemExit(f"{args.exp_id} already exists; experiment IDs are never reused")
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(t["seed"], deterministic=False)

    processor, model = load_model(m["model_dir"], m["gradient_checkpointing"])
    model.to(device)
    labels = read_labels(d["iam_root"], d["label_source"])
    tr_ids = read_ids(Path(d["splits_dir"]) / d["train_ids"])
    va_ids = read_ids(Path(d["splits_dir"]) / d["val_ids"])
    n = int(d.get("subset_n", 0))
    if n > 0:
        tr_ids = tr_ids[:: max(1, len(tr_ids) // n)][:n]
        va_ids = va_ids[: max(n // 4, 8)]
    aug = cfg.get("augment") if t["augment"] else None
    tr = TrOCRLines(d["iam_root"], tr_ids, labels, processor, m["max_target_tokens"], aug, seed=t["seed"])
    va = TrOCRLines(d["iam_root"], va_ids, labels, processor, m["max_target_tokens"])
    g = torch.Generator().manual_seed(t["seed"])
    tl = DataLoader(tr, batch_size=t["micro_batch"], shuffle=True, collate_fn=collate, generator=g, num_workers=0)
    vl = DataLoader(va, batch_size=t["eval_batch_size"], shuffle=False, collate_fn=collate, num_workers=0)

    accum = t["batch_size"] // t["micro_batch"]
    steps_per_epoch = math.ceil(len(tl) / accum)
    total = t["epochs"] * steps_per_epoch
    warm = int(t["warmup_updates"]) if "warmup_updates" in t else int(t["warmup_epochs"] * steps_per_epoch)
    kind = t.get("scheduler", "cosine")
    patience = int(t.get("patience", 0))          # stop after this many evaluations without improvement (0: off)
    since_best = 0
    opt = Adafactor(model.parameters(), lr=t["lr"], scale_parameter=False, relative_step=False,
                    warmup_init=False, weight_decay=t["weight_decay"], clip_threshold=1.0)
    amp = device.type == "cuda" and t["amp"]

    start_epoch, best_cer, step = 1, float("inf"), 0
    if args.resume:
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        g.set_state(ck["rng"]["loader"])
        tr.rng.setstate(ck["rng"]["augment"])
        start_epoch, best_cer, step = ck["epoch"] + 1, ck["best_cer"], ck["step"]
        since_best = ck.get("since_best", 0)
        print(f"resumed at epoch {start_epoch}", flush=True)
    else:
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        env = environment_info(device)
        env.update({"git": git_info(), "parameters": sum(p.numel() for p in model.parameters()),
                    "train_lines": len(tr), "val_lines": len(va), "overrides": args.overrides,
                    "model_safetensors_sha256": sha256_file(Path(m["model_dir"]) / "model.safetensors"),
                    "split_sha256": {k: sha256_file(Path(d["splits_dir"]) / d[k]) for k in ("train_ids", "val_ids")}})
        (run_dir / "environment.json").write_text(json.dumps(env, indent=2))
        print(json.dumps({k: env[k] for k in ("parameters", "train_lines", "val_lines")}), flush=True)

    def save(path, epoch, metrics):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step,
                    "best_cer": best_cer, "since_best": since_best, "metrics": metrics, "config": cfg,
                    "rng": {"loader": g.get_state(), "augment": tr.rng.getstate()}}, tmp)
        tmp.replace(path)

    t_start = time.time()
    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        ep0, loss_sum, nb = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for k, b in enumerate(tl):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(pixel_values=b["pixel_values"].to(device), labels=b["labels"].to(device))
            (out.loss / accum).backward()
            loss_sum += float(out.loss.detach())
            nb += 1
            if (k + 1) % accum == 0 or k + 1 == len(tl):
                for grp in opt.param_groups:
                    grp["lr"] = lr_at(step, total, warm, t["lr"], kind)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if args.max_steps and step >= args.max_steps:
                break
        rec = {"epoch": epoch, "step": step, "train_loss": loss_sum / max(nb, 1), "lr": lr_at(step, total, warm, t["lr"], kind),
               "train_seconds": round(time.time() - ep0, 1)}
        if torch.cuda.is_available():
            rec["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        metrics = None
        if epoch % t["eval_every"] == 0 or epoch == t["epochs"] or args.max_steps:
            metrics, _ = evaluate(model, processor, vl, device, amp, m["max_new_tokens"])
            rec.update({"val_cer": metrics["cer"], "val_wer": metrics["wer"], "val_line_accuracy": metrics["line_accuracy"],
                        "val_seconds_per_line": round(metrics["seconds_per_line"], 4)})
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if metrics is not None:
            if metrics["cer"] < best_cer:
                best_cer, since_best = metrics["cer"], 0
                save(run_dir / "best.pt", epoch, metrics)
            else:
                since_best += 1
        save(run_dir / "last.pt", epoch, metrics)
        if args.max_steps and step >= args.max_steps:
            print(f"stopped after {step} optimiser steps as requested", flush=True)
            return
        if patience and since_best >= patience:
            print(f"early stop: no validation improvement for {patience} evaluations", flush=True)
            break

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["model"])
    final, preds = evaluate(model, processor, vl, device, amp, m["max_new_tokens"])
    with open(run_dir / "predictions_val.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tprediction\n")
        for i, r, p in preds:
            f.write(f"{i}\t{r}\t{p}\n")
    summary = {"exp_id": args.exp_id, "best_val_cer": best_cer, "final_best_checkpoint_metrics": final,
               "total_seconds": round(time.time() - t_start, 1), "epochs": t["epochs"],
               "parameters": sum(p.numel() for p in model.parameters())}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    results_dir.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "environment.json", "metrics.jsonl", "summary.json", "predictions_val.tsv"):
        shutil.copy2(run_dir / name, results_dir / name)
    print(json.dumps(summary), flush=True)


def evaluate_run(args):
    if args.split == "test" and not args.confirm_final:
        raise SystemExit("Refusing to evaluate on the test split without --confirm_final.")
    run = Path(args.run)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg, d, m = ck["config"], ck["config"]["data"], ck["config"]["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_model(m["model_dir"], grad_ckpt=False)
    model.load_state_dict(ck["model"])
    model.to(device)
    labels = read_labels(d["iam_root"], d["label_source"])
    ids = read_ids(Path(d["splits_dir"]) / d[SPLIT_KEYS[args.split]])
    loader = DataLoader(TrOCRLines(d["iam_root"], ids, labels, processor, m["max_target_tokens"]),
                        batch_size=cfg["train"]["eval_batch_size"], shuffle=False, collate_fn=collate)
    metrics, preds = evaluate(model, processor, loader, device, cfg["train"]["amp"] and device.type == "cuda",
                              m["max_new_tokens"], num_beams=args.num_beams)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "split": args.split, "epoch": ck["epoch"], "lines": len(ids),
           "num_beams": args.num_beams, **metrics}
    print(json.dumps(rec, indent=2))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(run / f"predictions_{args.split}_beam{args.num_beams}_{stamp}.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tprediction\n")
        for i, r, p in preds:
            f.write(f"{i}\t{r}\t{p}\n")
    if args.split == "test":
        with open(run / "test_evaluations.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--config", required=True)
    a.add_argument("--exp_id", required=True)
    a.add_argument("--set", action="append", default=[], dest="overrides")
    a.add_argument("--runs_dir", default="runs")
    a.add_argument("--results_dir", default="research/results")
    a.add_argument("--resume", action="store_true")
    a.add_argument("--max_steps", type=int, default=0, help="stop after this many optimiser steps (pilot)")
    e = sub.add_parser("evaluate")
    e.add_argument("--run", required=True)
    e.add_argument("--split", choices=list(SPLIT_KEYS), default="val")
    e.add_argument("--confirm_final", action="store_true")
    e.add_argument("--num_beams", type=int, default=1, help="1 = greedy (primary); 10 = the paper's beam size")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate_run(args)


if __name__ == "__main__":
    main()
