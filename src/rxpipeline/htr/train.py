"""
Config-driven training for the IAM line baseline (B1).

    python -m rxpipeline.htr.train --config configs/htr/b1_iam.toml --exp_id EXP-B1-001 \
        [--set train.epochs=3 --set data.subset_n=100]

Every run gets its own directory under --runs_dir (refuses to reuse one), holding the
resolved config, environment, split checksums, per-epoch metrics, checkpoints and
validation predictions. A small copy (no checkpoints) goes to --results_dir so it can be
tracked. The test split is never read here: use rxpipeline.htr.evaluate with an explicit flag.
"""

import os

# Required for deterministic cuBLAS; must be set before CUDA is first used.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import platform
import random
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rxpipeline.eval.metrics import corpus_cer_wer
from rxpipeline.htr.augment import AugmentConfig, augment_batch
from rxpipeline.htr.iam import (
    IamLineDataset, build_vocab, check_charset, collate, ctc_steps_needed, read_ids, read_labels, to_model_input,
)
from rxpipeline.htr.model import B1Config, B1Recognizer, count_parameters
from rxpipeline.preprocessing.vocab import CTCVocab


# ----------------------------------------------------------------------------- config

def load_config(path, overrides):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for item in overrides:
        key, _, value = item.partition("=")
        section, _, name = key.partition(".")
        if section not in cfg or not name:
            raise SystemExit(f"--set expects section.key=value with an existing section, got '{item}'")
        cfg[section][name] = tomllib.loads(f"v = {value}")["v"]
    return cfg


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def environment_info(device):
    info = {
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "numpy": np.__version__,
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    src = Path(__file__).resolve().parent
    info["code_sha256"] = {p.name: sha256_file(p) for p in sorted(src.glob("*.py"))}
    return info


# ----------------------------------------------------------------------------- data / model

def build_data(cfg, device_is_cuda):
    d = cfg["data"]
    splits = Path(d["splits_dir"])
    train_ids = read_ids(splits / d["train_ids"])
    val_ids = read_ids(splits / d["val_ids"])
    labels = read_labels(d["iam_root"], d["label_source"])

    n = int(d.get("subset_n", 0))
    if n > 0:  # deterministic, evenly spaced subset (used for the overfit sanity check)
        step = max(1, len(train_ids) // n)
        train_ids = train_ids[::step][:n]
        if d.get("val_on_train_subset", False):
            val_ids = list(train_ids)

    vocab = build_vocab(read_ids(splits / d["train_ids"]), labels)
    check_charset(val_ids, labels, vocab, "validation split")
    kw = dict(ops=d["ops"], height=d["height"], max_width=d["max_width"], cache_dir=d.get("cache_dir"))
    train_ds = IamLineDataset(d["iam_root"], train_ids, labels, vocab, **kw)
    val_ds = IamLineDataset(d["iam_root"], val_ids, labels, vocab, **kw)
    return train_ds, val_ds, vocab


def build_model(cfg, vocab_size):
    m = cfg["model"]
    if m.get("type", "b1") == "b2_convnext":
        from rxpipeline.htr.model_convnext import B2Config, B2Recognizer
        return B2Recognizer(B2Config(
            vocab_size=vocab_size, pretrained=m["pretrained"], width_stride=m["width_stride"],
            normalise=m["normalise"], lstm_hidden=m["lstm_hidden"], lstm_layers=m["lstm_layers"],
            dropout=m["dropout"], shortcut=m["shortcut_weight"] > 0,
        ))
    if m.get("type", "b1") != "b1":
        raise SystemExit(f"unknown model type '{m['type']}'")
    return B1Recognizer(B1Config(
        vocab_size=vocab_size, stem_channels=m["stem_channels"],
        stages=tuple(tuple(s) for s in m["stages"]), lstm_hidden=m["lstm_hidden"],
        lstm_layers=m["lstm_layers"], dropout=m["dropout"], shortcut=m["shortcut_weight"] > 0,
    ))


def greedy_decode(vocab: CTCVocab, log_probs: torch.Tensor, lengths: torch.Tensor):
    ids = log_probs.argmax(-1).permute(1, 0).cpu().tolist()
    return [vocab.decode_greedy(seq[:l]) for seq, l in zip(ids, lengths.cpu().tolist())]


@torch.no_grad()
def evaluate(model, loader, vocab, device, ctc_loss):
    model.eval()
    preds, refs, ids, total_loss, n = [], [], [], 0.0, 0
    for batch in loader:
        x = to_model_input(batch["images"].to(device))
        out = model(x, batch["widths"])
        loss = ctc_loss(out["log_probs"].float(), batch["labels"].to(device), out["lengths"], batch["label_lengths"].to(device))
        total_loss += float(loss) * len(batch["ids"])
        n += len(batch["ids"])
        preds += greedy_decode(vocab, out["log_probs"], out["lengths"])
        refs += batch["texts"]
        ids += batch["ids"]
    model.train()
    m = corpus_cer_wer(preds, refs)
    m["line_accuracy"] = sum(p == r for p, r in zip(preds, refs)) / max(len(refs), 1)
    m["loss"] = total_loss / max(n, 1)
    return m, list(zip(ids, refs, preds))


def ctc_value(ctc, log_probs, labels, lengths, label_lengths, on_cpu):
    """CTC loss in float32. The GPU CTC backward pass is not deterministic in PyTorch, so for
    bitwise-repeatable training the loss can be computed on the CPU (gradients flow back)."""
    log_probs = log_probs.float()
    if on_cpu:
        return ctc(log_probs.cpu(), labels.cpu(), lengths.cpu(), label_lengths.cpu())
    return ctc(log_probs, labels, lengths, label_lengths)


def make_scheduler(opt, tcfg, steps_per_epoch):
    kind = tcfg["scheduler"]
    if kind == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0), "step"
    if kind == "multistep":
        miles = [int(f * tcfg["epochs"]) for f in tcfg["milestones"]]
        return torch.optim.lr_scheduler.MultiStepLR(opt, miles, gamma=0.1), "epoch"
    if kind == "cosine":
        total = tcfg["epochs"] * steps_per_epoch
        warm = int(tcfg.get("warmup_epochs", 0) * steps_per_epoch)
        def f(step):
            if step < warm:
                return (step + 1) / max(warm, 1)
            return 0.5 * (1 + np.cos(np.pi * (step - warm) / max(total - warm, 1)))
        return torch.optim.lr_scheduler.LambdaLR(opt, f), "step"
    raise SystemExit(f"unknown scheduler '{kind}'")


def save_checkpoint(path, model, opt, sched, cfg, vocab, epoch, metrics, best_cer, rng):
    torch.save({
        "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(), "config": cfg, "idx2char": vocab.idx2char,
        "epoch": epoch, "metrics": metrics, "best_val_cer": best_cer, "rng": rng,
    }, path)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp_id", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--results_dir", default="research/results")
    ap.add_argument("--resume", action="store_true", help="continue the existing run directory of --exp_id")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    t, d = cfg["train"], cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.runs_dir) / args.exp_id
    results_dir = Path(args.results_dir) / args.exp_id
    if args.resume:
        if not (run_dir / "last.pt").exists():
            raise SystemExit(f"nothing to resume in {run_dir}")
    else:
        if run_dir.exists() or results_dir.exists():
            raise SystemExit(f"{args.exp_id} already exists; experiment IDs are never reused")
        run_dir.mkdir(parents=True)

    set_seed(t["seed"], t["deterministic"])
    train_ds, val_ds, vocab = build_data(cfg, device.type == "cuda")
    model = build_model(cfg, vocab.size).to(device)

    g = torch.Generator().manual_seed(t["seed"])
    aug_gen = torch.Generator(device=device).manual_seed(t["seed"] + 1)
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, collate_fn=collate,
                              generator=g, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=t["eval_batch_size"], shuffle=False, collate_fn=collate, num_workers=0)

    mult = cfg["model"].get("backbone_lr_mult", 1.0)
    if hasattr(model, "backbone_parameters") and mult != 1.0:   # B2: pretrained backbone learns more slowly
        params = [{"params": list(model.backbone_parameters()), "lr": t["lr"] * mult},
                  {"params": model.head_parameters(), "lr": t["lr"]}]
    else:
        params = model.parameters()
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    sched, sched_unit = make_scheduler(opt, t, len(train_loader))
    ctc = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)
    aug_cfg = AugmentConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.get("augment", {}).items()})

    start_epoch, best_cer = 1, float("inf")
    if args.resume:
        ck = torch.load(run_dir / "last.pt", map_location=device)
        model.load_state_dict(ck["model_state_dict"]); opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start_epoch, best_cer = ck["epoch"] + 1, ck["best_val_cer"]
        g.set_state(ck["rng"]["loader"].cpu())          # generator states must be CPU byte tensors
        aug_gen.set_state(ck["rng"]["augment"].cpu())
        print(f"resumed at epoch {start_epoch}")
    else:
        infeasible = sum(ctc_steps_needed(s) > int(model.output_lengths(torch.tensor([w]))[0])
                         for s, w in zip(train_ds.labels, train_ds.widths))
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        env = environment_info(device)
        env.update({"git": git_info(), "parameters": count_parameters(model), "train_lines": len(train_ds),
                    "val_lines": len(val_ds), "vocab_size": vocab.size, "train_lines_too_short_for_ctc": infeasible,
                    "split_sha256": {n: sha256_file(Path(d["splits_dir"]) / d[n]) for n in ("train_ids", "val_ids")},
                    "overrides": args.overrides})
        (run_dir / "environment.json").write_text(json.dumps(env, indent=2))
        vocab.save(str(run_dir / "vocab.json"))
        print(json.dumps({k: env[k] for k in ("parameters", "train_lines", "val_lines", "train_lines_too_short_for_ctc")}))

    amp = device.type == "cuda" and t["amp"]
    steps, t_start = 0, time.time()
    metrics_file = run_dir / "metrics.jsonl"
    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        ep_start, loss_sum, main_sum, short_sum, n_batches, lines_seen = time.time(), 0.0, 0.0, 0.0, 0, 0
        for batch in train_loader:
            images = batch["images"].to(device, non_blocking=True)
            if t["augment"]:
                x = augment_batch(images.float() / 255.0, aug_gen, aug_cfg)
                x = (x - 0.5) / 0.5
            else:
                x = to_model_input(images)
            labels, llen = batch["labels"].to(device), batch["label_lengths"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(x, batch["widths"])
            on_cpu = t.get("ctc_on_cpu", False)
            loss_main = ctc_value(ctc, out["log_probs"], labels, out["lengths"], llen, on_cpu)
            loss = loss_main
            if "short_log_probs" in out:
                loss_short = ctc_value(ctc, out["short_log_probs"], labels, out["lengths"], llen, on_cpu)
                loss = loss_main + cfg["model"]["shortcut_weight"] * loss_short.to(loss_main.device)
                short_sum += float(loss_short.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            if sched_unit == "step":
                sched.step()
            loss_sum += float(loss.detach()); main_sum += float(loss_main.detach()); n_batches += 1
            lines_seen += len(batch["ids"]); steps += 1
        if sched_unit == "epoch":
            sched.step()
        train_time = time.time() - ep_start

        rec = {"epoch": epoch, "train_loss": loss_sum / n_batches, "train_ctc_main": main_sum / n_batches,
               "train_ctc_shortcut": short_sum / n_batches, "lr": opt.param_groups[-1]["lr"],
               "train_seconds": round(train_time, 2), "lines_per_second": round(lines_seen / train_time, 1)}
        if len(opt.param_groups) > 1:
            rec["lr_backbone"] = opt.param_groups[0]["lr"]          # "lr" is the head's (last group)
        metrics = None
        if epoch % t["eval_every"] == 0 or epoch == t["epochs"]:
            metrics, _ = evaluate(model, val_loader, vocab, device, ctc)
            rec.update({"val_cer": metrics["cer"], "val_wer": metrics["wer"],
                        "val_line_accuracy": metrics["line_accuracy"], "val_loss": metrics["loss"]})
        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

        rng = {"loader": g.get_state(), "augment": aug_gen.get_state()}
        if metrics is not None and metrics["cer"] < best_cer:
            best_cer = metrics["cer"]
            save_checkpoint(run_dir / "best.pt", model, opt, sched, cfg, vocab, epoch, metrics, best_cer, rng)
        save_checkpoint(run_dir / "last.pt", model, opt, sched, cfg, vocab, epoch, metrics, best_cer, rng)
        if t.get("save_every", 0) and epoch % t["save_every"] == 0:
            save_checkpoint(run_dir / f"epoch_{epoch}.pt", model, opt, sched, cfg, vocab, epoch, metrics, best_cer, rng)

    # final validation predictions from the best checkpoint
    best_path = run_dir / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])
    final, preds = evaluate(model, val_loader, vocab, device, ctc)
    with open(run_dir / "predictions_val.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tprediction\n")
        for i, r, p in preds:
            f.write(f"{i}\t{r}\t{p}\n")
    summary = {"exp_id": args.exp_id, "best_val_cer": best_cer, "final_best_checkpoint_metrics": final,
               "total_seconds": round(time.time() - t_start, 1), "epochs": t["epochs"]}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    results_dir.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "environment.json", "metrics.jsonl", "summary.json", "predictions_val.tsv"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, results_dir / name)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
