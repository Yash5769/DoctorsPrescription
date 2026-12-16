"""
EXP-ENS1 and EXP-LM1 (pre-registered in research/04_experiment_registry.md). Validation only, from the cache written
by cache_val_logprobs.py. Refuses to overwrite its output directory.

ENS1: greedy CER of each seed and of the 3-seed probability average; paired writer bootstrap (10,000 resamples,
      seed 0) of the ensemble against the best single seed.
LM1:  character 6-gram LM (Witten-Bell) trained on the IAM Aachen training transcriptions only; CTC prefix beam search
      (beam 16); alpha and beta chosen on one writer half by CER and measured on the other half, both directions;
      done for each seed (decision) and for the ensemble (reported).
    PYTHONPATH=src python research/scripts/decode_study.py --out research/results/EXP-DEC1
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from rxpipeline.eval.metrics import _levenshtein as lev
from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search
from rxpipeline.htr.iam import read_ids, read_labels

RUNS = ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
BETAS = [0.0, 0.5, 1.0, 2.0]


def greedy(x, idx2char):
    ids = x.argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:
            out.append(idx2char[i])
        prev = i
    return "".join(out)


def edits(hyps, refs, idx):
    return sum(lev(list(hyps[i]), list(refs[i])) for i in idx), sum(len(refs[i]) for i in idx)


def wer_counts(hyps, refs, idx):
    return sum(lev(hyps[i].split(), refs[i].split()) for i in idx), sum(len(refs[i].split()) for i in idx)


def paired(writer_of, refs, ha, hb, n=10000):
    """CER(b) - CER(a) with a writer bootstrap; returns diff, ci, p, writers where b is better."""
    per = {}
    for i, r in enumerate(refs):
        w = writer_of[i]
        e = per.setdefault(w, [0, 0, 0])
        e[0] += lev(list(ha[i]), list(r))
        e[1] += lev(list(hb[i]), list(r))
        e[2] += len(r)
    ws = sorted(per)
    cer = lambda s, k: sum(per[w][k] for w in s) / sum(per[w][2] for w in s)  # noqa: E731
    obs = cer(ws, 1) - cer(ws, 0)
    rng = random.Random(0)
    d = sorted(cer(s, 1) - cer(s, 0) for s in ([rng.choice(ws) for _ in ws] for _ in range(n)))
    p = min(1.0, 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / n)
    better = sum(1 for w in ws if per[w][1] < per[w][0])
    return {"diff": obs, "ci95": [d[int(0.025 * n)], d[int(0.975 * n) - 1]], "p": p, "writers_better": better, "writers": len(ws)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    torch.set_num_threads(1)
    caches = [torch.load(f"runs/EXP-DEC-cache/{r}.pt", weights_only=False) for r in RUNS]
    ids, refs, idx2char = caches[0]["ids"], caches[0]["refs"], caches[0]["idx2char"]
    assert all(c["ids"] == ids for c in caches)
    lps = {r: [x.float().numpy() for x in c["log_probs"]] for r, c in zip(RUNS, caches)}
    lps["ensemble"] = [ensemble_log_probs([lps[r][i] for r in RUNS]) for i in range(len(ids))]

    fw = {}
    for raw in Path("data/raw/iam/ascii/forms.txt").read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            fw[p[0]] = p[1]
    writer_of = [fw["-".join(i.split("-")[:2])] for i in ids]
    writers = sorted(set(writer_of))
    fold = {w: k % 2 for k, w in enumerate(writers)}
    halves = [[i for i in range(len(ids)) if fold[writer_of[i]] == h] for h in (0, 1)]
    allidx = list(range(len(ids)))

    rep = {"ens1": {}, "lm1": {}}
    greedy_h = {m: [greedy(x, idx2char) for x in lps[m]] for m in lps}
    for m in lps:
        e, n = edits(greedy_h[m], refs, allidx)
        we, wn = wer_counts(greedy_h[m], refs, allidx)
        rep["ens1"][m] = {"cer": e / n, "wer": we / wn, "line_acc": sum(h == r for h, r in zip(greedy_h[m], refs)) / len(refs)}
    best = min(RUNS, key=lambda r: rep["ens1"][r]["cer"])
    rep["ens1"]["best_single"] = best
    rep["ens1"]["paired_vs_best"] = paired(writer_of, refs, greedy_h[best], greedy_h["ensemble"])
    rep["ens1"]["lower_than_every_seed"] = all(rep["ens1"]["ensemble"]["cer"] < rep["ens1"][r]["cer"] for r in RUNS)
    print(json.dumps(rep["ens1"], indent=1), flush=True)

    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
    for m in RUNS + ["ensemble"]:
        grid = {}
        for al in ALPHAS:
            for be in BETAS:
                if al == 0.0 and be != 0.0:
                    continue
                grid[(al, be)] = [prefix_beam_search(x, idx2char, lm=lm, alpha=al, beta=be, beam=16) for x in lps[m]]
        res = []
        for h in (0, 1):
            fit, held = halves[h], halves[1 - h]
            choice = min(grid, key=lambda k: edits(grid[k], refs, fit)[0] / edits(grid[k], refs, fit)[1])
            e_g, n_g = edits(greedy_h[m], refs, held)
            e_l, n_l = edits(grid[choice], refs, held)
            we_g, wn = wer_counts(greedy_h[m], refs, held)
            we_l, _ = wer_counts(grid[choice], refs, held)
            res.append({"fit_half": h, "alpha": choice[0], "beta": choice[1],
                        "held_greedy_cer": e_g / n_g, "held_lm_cer": e_l / n_l, "gain_points": 100 * (e_g / n_g - e_l / n_l),
                        "held_greedy_wer": we_g / wn, "held_lm_wer": we_l / wn})
        rep["lm1"][m] = res
        print(m, json.dumps(res), flush=True)
    rep["lm1"]["adopt"] = all(r["gain_points"] > 0.10 for m in RUNS for r in rep["lm1"][m])
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print("adopt ensemble:", rep["ens1"]["lower_than_every_seed"] and rep["ens1"]["paired_vs_best"]["p"] < 0.05,
          "| adopt LM:", rep["lm1"]["adopt"])


if __name__ == "__main__":
    main()
