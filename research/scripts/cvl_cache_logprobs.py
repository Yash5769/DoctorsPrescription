"""EXP-CVL1: cache per-line CTC log-probabilities of the final IAM models on CVL lines.

No training and no tuning on CVL. Each model sees CVL line images through its own IAM
input path: B1 through rxpipeline's preprocess_line with the run's own ops/height/width,
B3 through HTR-VT's get_images (grey, height 64, width capped at 512), in bf16 as on IAM.
Output format matches runs/EXP-DEC-cache so the IAM decoder and confidence code can be reused.

    PYTHONPATH=src python research/scripts/cvl_cache_logprobs.py --split calib EXP-B1-L1-S1 ... EXP-B3-S3
Output (not in git): runs/EXP-CVL1-cache/<run>_<split>.pt
"""
import argparse
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
HTRVT = Path(r"C:\Users\Yash Srivastava\external\HTR-VT")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

DEVICE = os.environ.get("CVL_DEVICE", "cuda")
CACHE = PROJECT / "runs" / "EXP-CVL1-cache"
CVL_ROOT = PROJECT / "data" / "raw" / "cvl" / "cvl-database-1-1"


def read_split(split):
    rows = [l.split("\t") for l in (PROJECT / "data/processed/cvl" / f"{split}.tsv")
            .read_text(encoding="utf-8").splitlines()[1:]]
    return [r[0] for r in rows], [r[1] for r in rows], [CVL_ROOT / r[3] for r in rows], [r[4] for r in rows]


@torch.no_grad()
def cache_b1(rid, ids, paths, refs):
    from rxpipeline.htr.iam import IamLineDataset, collate
    from rxpipeline.htr.preprocess import preprocess_line
    from rxpipeline.htr.train import build_model, to_model_input
    from rxpipeline.preprocessing.vocab import CTCVocab

    ck = torch.load(PROJECT / "runs" / rid / "best.pt", map_location=DEVICE, weights_only=False)
    cfg, d = ck["config"], ck["config"]["data"]
    vocab = CTCVocab(ck["idx2char"][1:])
    path_of = dict(zip(ids, paths))

    class CvlLines(IamLineDataset):
        def _load(self, iam_root, cache_dir, num_threads):
            return [preprocess_line(path_of[i], self.ops, self.height, self.max_width) for i in self.ids]

    ds = CvlLines(".", ids, dict(zip(ids, refs)), vocab, ops=d["ops"], height=d["height"],
                  max_width=d["max_width"], cache_dir=None)
    loader = DataLoader(ds, batch_size=cfg["train"]["eval_batch_size"], shuffle=False, collate_fn=collate)
    model = build_model(cfg, vocab.size).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    out = {}
    t0 = time.perf_counter()
    for b in loader:
        o = model(to_model_input(b["images"].to(DEVICE)), b["widths"])
        lp, lens = o["log_probs"].float().cpu(), o["lengths"].cpu().tolist()
        for k, i in enumerate(b["ids"]):
            x = lp[: lens[k], k, :]
            out[i] = (x.half(), vocab.decode_greedy(x.argmax(-1).tolist()))
    torch.cuda.synchronize() if DEVICE == "cuda" else None
    return vocab.idx2char, out, time.perf_counter() - t0, sum(p.numel() for p in model.parameters())


@torch.no_grad()
def cache_b3(rid, ids, paths, refs):
    cwd = os.getcwd()
    sys.path.insert(0, str(HTRVT))
    sys.path.insert(2, str(HTRVT.parent / "shims"))
    os.chdir(HTRVT)
    from data import dataset
    from model import HTR_VT
    os.chdir(cwd)
    ck = torch.load(PROJECT / "runs" / rid / "best.pt", map_location=DEVICE, weights_only=False)
    args, ralph = ck["args"], ck["ralph"]
    idx2char = ["<blank>"] + list(ralph.values())
    model = HTR_VT.create_model(nb_cls=args["nb_cls"], img_size=args["img_size"][::-1]).to(DEVICE)
    model.load_state_dict(ck["state_dict_ema"])
    model.eval()
    w, h = args["img_size"]
    out = {}
    t0 = time.perf_counter()
    for s in range(0, len(ids), 8):
        imgs = np.stack([dataset.get_images(str(p), w, h).transpose((2, 0, 1)) for p in paths[s:s + 8]])
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            o = model(torch.from_numpy(imgs).to(DEVICE))
        full = o.float().log_softmax(2).cpu()
        for i, x in zip(ids[s:s + 8], full):
            g_full = x.argmax(-1).tolist()
            xs = x[:, : len(idx2char)]
            xs = xs - torch.logsumexp(xs, dim=1, keepdim=True)
            hyp, prev = [], None
            for t in g_full:
                if t != 0 and t != prev and t < len(idx2char):
                    hyp.append(idx2char[t])
                prev = t
            out[i] = (xs.half(), "".join(hyp))
    torch.cuda.synchronize() if DEVICE == "cuda" else None
    return idx2char, out, time.perf_counter() - t0, sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["calib", "test"], required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    ids, writers, paths, refs = read_split(a.split)
    CACHE.mkdir(parents=True, exist_ok=True)
    for rid in a.runs:
        dst = CACHE / f"{rid}_{a.split}.pt"
        if dst.exists():
            print(rid, a.split, "cached already")
            continue
        fn = cache_b3 if rid.startswith("EXP-B3") else cache_b1
        idx2char, out, secs, params = fn(rid, ids, paths, refs)
        torch.save({"run": rid, "split": a.split, "ids": ids, "writers": writers, "refs": refs,
                    "idx2char": idx2char, "log_probs": [out[i][0] for i in ids],
                    "greedy": [out[i][1] for i in ids], "inference_seconds": secs, "params": params}, dst)
        print(f"{rid} {a.split}: {len(ids)} lines, {secs / len(ids) * 1000:.1f} ms/line", flush=True)


if __name__ == "__main__":
    main()
