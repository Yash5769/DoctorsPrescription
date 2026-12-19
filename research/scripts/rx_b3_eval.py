"""
Greedy evaluation of HTR-VT (B3) checkpoints on a Phase 2 word list (research/11_phase2_protocol.md).
    PYTHONPATH=src python research/scripts/rx_b3_eval.py --ckpt runs/EXP-B3-S1/best.pt \
        --data data/processed/rx_b3/rxhandbd_f2.0 --list valA.ln [--save preds.tsv] [--cache out.pt]
Prints JSON: images, CER, word accuracy (exact, case-folded). Labels come from the <id>.txt files.
Characters the checkpoint cannot output are kept in the references, so they count as errors.
--cache saves per-image log-probs (float16) for ensembling and lexicon decoding.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HTRVT = Path(r"C:\Users\Yash Srivastava\external\HTR-VT")
sys.path.insert(0, str(HTRVT))
sys.path.insert(2, str(HTRVT.parent / "shims"))

import torch  # noqa: E402

from rxpipeline.eval.metrics import _levenshtein as lev  # noqa: E402


def load_model(ckpt_path):
    cwd = os.getcwd()
    os.chdir(HTRVT)
    from model import HTR_VT
    os.chdir(cwd)
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    args = ck["args"]
    sd = ck.get("state_dict_ema") or ck["ema"]
    nb = sd["head.weight"].shape[0] if "head.weight" in sd else args["nb_cls"]
    model = HTR_VT.create_model(nb_cls=nb, img_size=args["img_size"][::-1]).cuda()
    model.load_state_dict(sd)
    model.eval()
    return model, ck, args


@torch.no_grad()
def run(model, ralph, img_size, data, lst):
    cwd = os.getcwd()
    os.chdir(HTRVT)
    from data import dataset
    os.chdir(cwd)
    idx2char = ["<blank>"] + list(ralph.values())
    ds = dataset.myLoadDS(str(Path(data) / lst), str(Path(data) / "lines") + "/", img_size, ralph=ralph)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)
    ids = [Path(f).stem for f in ds.fns]
    refs = [Path(f).with_suffix(".txt").read_text(encoding="utf-8") for f in ds.fns]
    hyps, lps = [], []
    for image, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(image.cuda())
        lp = out.float().log_softmax(2).cpu()[:, :, : len(idx2char)]
        lp = lp - torch.logsumexp(lp, dim=2, keepdim=True)
        for x in lp:
            s, prev = [], None
            for t in x.argmax(-1).tolist():
                if t != 0 and t != prev:
                    s.append(idx2char[t])
                prev = t
            hyps.append("".join(s))
            lps.append(x.half())
    return ids, refs, hyps, lps, idx2char


def metrics(refs, hyps):
    ce = sum(lev(list(h), list(r)) for h, r in zip(hyps, refs))
    return {"images": len(refs), "cer": ce / sum(len(r) for r in refs),
            "word_acc": sum(h == r for h, r in zip(hyps, refs)) / len(refs),
            "word_acc_casefold": sum(h.lower() == r.lower() for h, r in zip(hyps, refs)) / len(refs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--save")
    ap.add_argument("--cache")
    a = ap.parse_args()
    model, ck, args = load_model(a.ckpt)
    ids, refs, hyps, lps, idx2char = run(model, ck["ralph"], args["img_size"], a.data, a.list)
    m = metrics(refs, hyps)
    m.update({"ckpt": a.ckpt, "data": a.data, "list": a.list})
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            f.write("id\treference\tprediction\n")
            for i, r, h in zip(ids, refs, hyps):
                f.write(f"{i}\t{r}\t{h}\n")
    if a.cache:
        torch.save({"ids": ids, "refs": refs, "idx2char": idx2char, "log_probs": lps, "greedy": hyps}, a.cache)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
