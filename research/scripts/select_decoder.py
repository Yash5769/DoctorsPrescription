"""
ARCH-SEL: the EXP-DEC1-FINAL procedure for any set of cached seeds (validation only), so B3 gets exactly B1's
treatment. Reports single-seed and ensemble greedy CER, the full-validation alpha/beta grid (same grid as
EXP-DEC1-FINAL), the chosen setting, and the held-out writer-half CERs (alpha/beta fitted on one half of the
writers, measured on the other, as in EXP-LM1). Refuses to overwrite its output.
    PYTHONPATH=src python research/scripts/select_decoder.py --runs EXP-B3-S1 EXP-B3-S2 EXP-B3-S3 \
        --forms data/raw/iam/ascii/forms.txt --out research/results/EXP-B3-DEC
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from rxpipeline.eval.metrics import _levenshtein as lev
from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search
from rxpipeline.htr.iam import read_ids, read_labels

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
BETAS = [0.0, 0.5, 1.0, 2.0]


def greedy(x, idx2char):
    out, prev = [], None
    for t in x.argmax(-1).tolist():
        if t != prev and t != 0:
            out.append(idx2char[t])
        prev = t
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    torch.set_num_threads(1)
    caches = [torch.load(f"runs/EXP-DEC-cache/{r}.pt", weights_only=False) for r in a.runs]
    ids, refs, idx2char = caches[0]["ids"], caches[0]["refs"], caches[0]["idx2char"]
    if any(c["ids"] != ids or c["idx2char"] != idx2char for c in caches):
        sys.exit("caches disagree on line order or alphabet")
    lps = [[x.float().numpy() for x in c["log_probs"]] for c in caches]
    ens = [ensemble_log_probs([s[k] for s in lps]) for k in range(len(ids))]

    def cer(hyps, idx=None):
        idx = range(len(refs)) if idx is None else idx
        return sum(lev(list(hyps[i]), list(refs[i])) for i in idx) / sum(len(refs[i]) for i in idx)

    rep = {"runs": a.runs, "lines": len(ids)}
    rep["single_greedy_cer"] = {r: cer([greedy(x, idx2char) for x in s]) for r, s in zip(a.runs, lps)}
    rep["ensemble_greedy_cer"] = cer([greedy(x, idx2char) for x in ens])
    print("single", rep["single_greedy_cer"], "ensemble", rep["ensemble_greedy_cer"], flush=True)

    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
    hyps = {}
    for al in ALPHAS:
        for be in BETAS:
            if al == 0.0 and be != 0.0:
                continue
            hyps[(al, be)] = [prefix_beam_search(x, idx2char, lm=lm, alpha=al, beta=be, beam=16) for x in ens]
            print(al, be, round(100 * cer(hyps[(al, be)]), 3), flush=True)
    grid = {f"{k[0]},{k[1]}": cer(h) for k, h in hyps.items()}
    best = min(hyps, key=lambda k: cer(hyps[k]))
    rep.update({"beam": 16, "lm": "character 6-gram Witten-Bell, IAM Aachen train transcriptions",
                "validation_cer_by_setting": grid, "alpha": best[0], "beta": best[1],
                "full_system_validation_cer": cer(hyps[best]),
                "note": "full-system validation CER is optimistic (setting chosen on the same data)"})

    fw = {}
    for raw in Path(a.forms).read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            fw[p[0]] = p[1]
    writer_of = [fw["-".join(i.split("-")[:2])] for i in ids]
    fold = {w: k % 2 for k, w in enumerate(sorted(set(writer_of)))}
    halves = [[i for i in range(len(ids)) if fold[writer_of[i]] == h] for h in (0, 1)]
    held = []
    for h in (0, 1):
        fit, other = halves[h], halves[1 - h]
        k = min(hyps, key=lambda s: cer(hyps[s], fit))
        held.append({"fit_half": h, "alpha": k[0], "beta": k[1], "held_out_cer": cer(hyps[k], other),
                     "held_out_ensemble_greedy_cer": cer([greedy(x, idx2char) for x in ens], other)})
    rep["held_out_halves"] = held
    out.mkdir(parents=True)
    (out / "decoder.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("alpha", "beta", "full_system_validation_cer", "held_out_halves")}, indent=1))


if __name__ == "__main__":
    main()
