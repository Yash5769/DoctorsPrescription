"""
Fix alpha and beta of the final decoder (3-seed ensemble + character 6-gram LM) on the FULL validation set, same grid
as EXP-LM1. Validation only. Writes research/results/EXP-DEC1-FINAL/decoder.json (refuses to overwrite).
    PYTHONPATH=src python research/scripts/select_final_decoder.py
"""
import json
import sys
from pathlib import Path

import torch

from rxpipeline.eval.metrics import _levenshtein as lev
from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search
from rxpipeline.htr.iam import read_ids, read_labels

RUNS = ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
BETAS = [0.0, 0.5, 1.0, 2.0]
OUT = Path("research/results/EXP-DEC1-FINAL")

if OUT.exists():
    sys.exit(f"{OUT} exists; not overwriting")
torch.set_num_threads(1)
caches = [torch.load(f"runs/EXP-DEC-cache/{r}.pt", weights_only=False) for r in RUNS]
refs, idx2char = caches[0]["refs"], caches[0]["idx2char"]
ens = [ensemble_log_probs([c["log_probs"][i].float().numpy() for c in caches]) for i in range(len(refs))]
labels = read_labels("data/raw/iam", "xml")
lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
nchar = sum(len(r) for r in refs)
scores = {}
for a in ALPHAS:
    for b in BETAS:
        if a == 0.0 and b != 0.0:
            continue
        hyp = [prefix_beam_search(x, idx2char, lm=lm, alpha=a, beta=b, beam=16) for x in ens]
        scores[f"{a},{b}"] = sum(lev(list(h), list(r)) for h, r in zip(hyp, refs)) / nchar
        print(a, b, round(100 * scores[f"{a},{b}"], 3), flush=True)
best = min(scores, key=scores.get)
a, b = map(float, best.split(","))
OUT.mkdir(parents=True)
(OUT / "decoder.json").write_text(json.dumps({"models": RUNS, "ensemble": "mean of frame probabilities",
                                              "lm": {"order": 6, "smoothing": "Witten-Bell", "trained_on": "IAM Aachen train transcriptions (6,482 lines)"},
                                              "beam": 16, "alpha": a, "beta": b,
                                              "validation_cer_by_setting": scores,
                                              "note": "validation CER at the chosen setting is optimistic (selected on the same data)"}, indent=1))
print("chosen alpha", a, "beta", b, "val CER", round(100 * scores[best], 3))
