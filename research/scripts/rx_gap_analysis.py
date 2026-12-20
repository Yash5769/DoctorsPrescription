"""
EXP-P-AN1 (post-hoc, descriptive; after EXP-P-T): does the share of names unseen in training explain the gap between
val-A and test-A? Per stratum (seen / unseen in train-A) accuracy and wrong-real-drug rate on val-A, reweighted to the
test-A mix, with a stratified bootstrap (2,000, seed 0); compared with test-A. Reads saved predictions only.
    python -I research/scripts/rx_gap_analysis.py --out research/results/EXP-P-AN1
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / "data/processed/rx_b3/rxhandbd_f1.5/lines"


def load(p):
    return [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8").readlines()[1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    tr = {" ".join((L / f"{i}.txt").read_text(encoding="utf-8").split())
          for i in (ROOT / "research/splits/rxhandbd_trainA.txt").read_text().split()}
    lex = {t.lower() for t in tr}
    for r in csv.DictReader(open(ROOT / "data/raw/bd_medicinal_products/bd_medicinal_products.csv", encoding="utf-8")):
        lex |= {" ".join(r[k].split()).lower() for k in ("brandName", "genericName")}
    V = load(ROOT / "research/results/EXP-P2-SEQ/predictions.tsv")
    T = load(ROOT / "research/results/EXP-P-T/decode_testA/predictions.tsv")
    metrics = {"exact": lambda R, c: sum(r[c] == r[1] for r in R) / len(R),
               "casefold": lambda R, c: sum(r[c].lower() == r[1].lower() for r in R) / len(R),
               "wrong_real_drug": lambda R, c: sum(r[c].lower() != r[1].lower() and r[c].lower() in lex for r in R) / len(R)}
    split = lambda R: ([r for r in R if r[1] in tr], [r for r in R if r[1] not in tr])  # noqa: E731
    vs, vu = split(V)
    ts_, tu = split(T)
    w = len(ts_) / len(T)
    rng, rep = random.Random(0), {"val": {"seen": len(vs), "unseen": len(vu)}, "test": {"seen": len(ts_), "unseen": len(tu)},
                                  "test_seen_share": w, "decoders": {}}
    for col, name in ((2, "free reading"), (3, "adopted")):
        d = {}
        for m, f in metrics.items():
            bs = sorted(w * f([rng.choice(vs) for _ in vs], col) + (1 - w) * f([rng.choice(vu) for _ in vu], col)
                        for _ in range(2000))
            d[m] = {"val": f(V, col), "val_seen": f(vs, col), "val_unseen": f(vu, col),
                    "val_reweighted": w * f(vs, col) + (1 - w) * f(vu, col), "val_reweighted_ci95": [bs[49], bs[1949]],
                    "test": f(T, col), "test_seen": f(ts_, col), "test_unseen": f(tu, col)}
        rep["decoders"][name] = d
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    P = lambda x: f"{100 * x:.1f}"  # noqa: E731
    Ls = ["# EXP-P-AN1: name mix and the val-A / test-A gap (post-hoc, descriptive)", "",
          f"val-A: {len(vs)} seen / {len(vu)} unseen; test-A: {len(ts_)} seen / {len(tu)} unseen (seen share {P(w)}%).", "",
          "| Decoder | Metric | val-A | val seen | val unseen | val reweighted [95% CI] | test-A | test seen | test unseen |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, d in rep["decoders"].items():
        for m, x in d.items():
            Ls.append(f"| {name} | {m} | {P(x['val'])} | {P(x['val_seen'])} | {P(x['val_unseen'])} | {P(x['val_reweighted'])} "
                      f"[{P(x['val_reweighted_ci95'][0])}, {P(x['val_reweighted_ci95'][1])}] | {P(x['test'])} | "
                      f"{P(x['test_seen'])} | {P(x['test_unseen'])} |")
    (out / "report.md").write_text("\n".join(Ls) + "\n", encoding="utf-8")
    print("\n".join(Ls))


if __name__ == "__main__":
    main()
