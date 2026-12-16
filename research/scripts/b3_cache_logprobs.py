"""
Cache per-line CTC log-probabilities of B3 (HTR-VT) best EMA checkpoints, in the same format as
cache_val_logprobs.py, so B3 goes through the same ensemble + LM decoder as B1 (ARCH-SEL).
    PYTHONPATH=src python research/scripts/b3_cache_logprobs.py --split val EXP-B3-S1 EXP-B3-S2 EXP-B3-S3
--split val checks that greedy decoding of the cache equals each run's predictions_val.tsv.
--split test needs data/processed/htrvt_iam_test (made only for the one test evaluation, EXP-B3-T).
Columns the model has but the alphabet does not use (HTR-VT has 80 outputs) are dropped and the rest renormalised;
the check above shows whether that ever changes a greedy decision.
Output (not in git): runs/EXP-DEC-cache/<run>.pt (val) or <run>_test.pt (test).
"""
import argparse
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
HTRVT = Path(r"C:\Users\Yash Srivastava\external\HTR-VT")
sys.path.insert(0, str(HTRVT))
sys.path.insert(2, str(HTRVT.parent / "shims"))

import torch  # noqa: E402

from rxpipeline.htr.iam import read_labels  # noqa: E402

CACHE = PROJECT / "runs" / "EXP-DEC-cache"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    cwd = os.getcwd()
    os.chdir(HTRVT)
    from data import dataset
    from model import HTR_VT
    os.chdir(cwd)
    data = PROJECT / "data" / "processed" / ("htrvt_iam" if a.split == "val" else "htrvt_iam_test")
    labels = read_labels(str(PROJECT / "data/raw/iam"), "xml")
    CACHE.mkdir(parents=True, exist_ok=True)
    for rid in a.runs:
        dst = CACHE / (f"{rid}.pt" if a.split == "val" else f"{rid}_test.pt")
        if dst.exists():
            print(rid, "cached already")
            continue
        run = PROJECT / "runs" / rid
        ck = torch.load(run / "best.pt", map_location="cuda", weights_only=False)
        args = ck["args"]
        ralph = ck["ralph"]
        idx2char = ["<blank>"] + list(ralph.values())
        model = HTR_VT.create_model(nb_cls=args["nb_cls"], img_size=args["img_size"][::-1]).cuda()
        model.load_state_dict(ck["state_dict_ema"])
        model.eval()
        ds = dataset.myLoadDS(str(data / f"{a.split}.ln"), str(data / "lines") + "/", args["img_size"], ralph=ralph)
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)
        ids = [Path(f).stem for f in ds.fns]
        lps, hyps, n_full_diff, t0 = [], [], 0, time.perf_counter()
        for image, _ in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(image.cuda())
            full = out.float().log_softmax(2).cpu()                     # (B, T, 80), as in training validation
            for x in full:
                g_full = x.argmax(-1).tolist()
                xs = x[:, : len(idx2char)]
                xs = xs - torch.logsumexp(xs, dim=1, keepdim=True)
                g = xs.argmax(-1).tolist()
                n_full_diff += g != g_full
                s, prev = [], None
                for t in g_full:                                          # the authors' decode rule
                    if t != 0 and t != prev and t < len(idx2char):
                        s.append(idx2char[t])
                    prev = t
                hyps.append("".join(s))
                lps.append(xs.half())
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        refs = [labels[i] for i in ids]
        if a.split == "val":
            saved = {l.split("\t")[0]: (l.split("\t") + ["", ""])[2]
                     for l in (run / "predictions_val.tsv").read_text(encoding="utf-8").splitlines()[1:]}
            bad = sum(saved[i] != h for i, h in zip(ids, hyps))
            if bad:
                sys.exit(f"{rid}: {bad} lines differ from predictions_val.tsv")
        torch.save({"run": rid, "ids": ids, "refs": refs, "idx2char": idx2char, "log_probs": lps, "greedy": hyps,
                    "frames_changed_by_dropping_unused_columns": n_full_diff,
                    "inference_seconds": secs, "params": sum(p.numel() for p in model.parameters())}, dst)
        print(f"{rid} {a.split}: {len(ids)} lines cached, {secs / len(ids) * 1000:.1f} ms/line (batch 8), "
              f"{n_full_diff} lines with a frame changed by dropping unused columns", flush=True)


if __name__ == "__main__":
    main()
