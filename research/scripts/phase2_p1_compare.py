"""
EXP-P1 / EXP-P1s decision (research/11_phase2_protocol.md): validation-A only, from saved predictions.
P0 = IAM B3 seeds, no prescription training (width factor 1.5, fixed in EXP-P0); P1 = fine-tuned from IAM;
P1s = same training from random initialisation. Seeds pooled; paired bootstrap over images (10,000, seed 0).
Unseen = validation words whose label never occurs in train-A.

    python -I research/scripts/phase2_p1_compare.py --out research/results/EXP-P1
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINES = ROOT / "data/processed/rx_b3/rxhandbd_f1.5/lines"
NORM = False
SETS = {"P0": [ROOT / f"research/results/EXP-P0/valA_S{s}_f1.5.tsv" for s in (1, 2, 3)],
        "P1": [ROOT / f"runs/EXP-P1-S{s}/predictions_val.tsv" for s in (1, 2, 3)],
        "P1s": [ROOT / f"runs/EXP-P1s-S{s}/predictions_val.tsv" for s in (1, 2, 3)]}


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def read(p):
    rows = [l.split("\t") for l in p.read_text(encoding="utf-8").splitlines()[1:]]
    # references normalised as HTR-VT normalises training labels (amendment P-A3); predictions untouched
    return {r[0]: (" ".join(r[1].split()) if NORM else r[1], r[2] if len(r) > 2 else "") for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--normalise-refs", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    global NORM
    NORM = a.normalise_refs
    lab = lambda i: (LINES / f"{i}.txt").read_text(encoding="utf-8")  # noqa: E731
    train = {(" ".join(lab(i).split()) if NORM else lab(i).strip())
             for i in (ROOT / "research/splits/rxhandbd_trainA.txt").read_text().split()}
    data = {k: [read(p) for p in ps] for k, ps in SETS.items()}
    ids = sorted(data["P1"][0])
    for k, runs in data.items():
        for r in runs:
            if sorted(r) != ids:
                sys.exit(f"{k}: prediction files cover different images")
    ref = {i: data["P1"][0][i][0] for i in ids}
    unseen = [i for i in ids if ref[i] not in train]
    # per image, per set: (edits, ref chars, exact count, casefold exact count) summed over seeds
    per = {k: {i: [sum(lev(ref[i], r[i][1]) for r in runs), 3 * len(ref[i]),
                   sum(r[i][1] == ref[i] for r in runs), sum(r[i][1].lower() == ref[i].lower() for r in runs)]
               for i in ids} for k, runs in data.items()}
    rep = {"images": len(ids), "unseen_images": len(unseen), "sets": {}, "comparisons": {}}
    for k, runs in data.items():
        seeds = []
        for r in runs:
            e = sum(lev(ref[i], r[i][1]) for i in ids)
            seeds.append({"cer": e / sum(len(ref[i]) for i in ids),
                          "word_acc": sum(r[i][1] == ref[i] for i in ids) / len(ids),
                          "word_acc_casefold": sum(r[i][1].lower() == ref[i].lower() for i in ids) / len(ids),
                          "unseen_word_acc": sum(r[i][1] == ref[i] for i in unseen) / len(unseen)})
        rep["sets"][k] = {"seeds": seeds, **{m: sum(s[m] for s in seeds) / 3 for m in seeds[0]}}
    for A, B in (("P0", "P1"), ("P1s", "P1")):
        rng, diffs = random.Random(0), []
        obs_c = (sum(per[B][i][0] for i in ids) - sum(per[A][i][0] for i in ids)) / sum(per[A][i][1] for i in ids)
        obs_w = (sum(per[B][i][2] for i in ids) - sum(per[A][i][2] for i in ids)) / (3 * len(ids))
        dw = []
        for _ in range(10000):
            s = [ids[rng.randrange(len(ids))] for _ in ids]
            n = sum(per[A][i][1] for i in s)
            diffs.append((sum(per[B][i][0] for i in s) - sum(per[A][i][0] for i in s)) / n)
            dw.append((sum(per[B][i][2] for i in s) - sum(per[A][i][2] for i in s)) / (3 * len(s)))
        diffs.sort()
        dw.sort()
        p = min(1.0, 2 * min(sum(d >= 0 for d in diffs), sum(d <= 0 for d in diffs)) / len(diffs))
        rep["comparisons"][f"{B} minus {A}"] = {"cer_diff": obs_c, "cer_ci95": [diffs[249], diffs[9749]], "cer_p": p,
                                                "word_acc_diff": obs_w, "word_acc_ci95": [dw[249], dw[9749]]}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-P1 / EXP-P1s: prescription fine-tuning, validation-A", "",
         f"{len(ids)} validation images; {len(unseen)} with a label never seen in train-A. Mean over 3 seeds (per-seed in brackets).", "",
         "| Model | CER % | Word acc. % | Word acc., case-folded % | Unseen-name word acc. % |", "|---|---|---|---|---|"]
    for k, v in rep["sets"].items():
        L.append(f"| {k} | " + " | ".join(f"{P(v[m])} ({', '.join(P(s[m]) for s in v['seeds'])})"
                                          for m in ("cer", "word_acc", "word_acc_casefold", "unseen_word_acc")) + " |")
    L += ["", "| Comparison | CER diff (points) | 95% CI | p | Word acc. diff | 95% CI |", "|---|---|---|---|---|---|"]
    for k, c in rep["comparisons"].items():
        L.append(f"| {k} | {100 * c['cer_diff']:+.2f} | {100 * c['cer_ci95'][0]:+.2f} to {100 * c['cer_ci95'][1]:+.2f} | "
                 f"{c['cer_p']:.4f} | {100 * c['word_acc_diff']:+.2f} | {100 * c['word_acc_ci95'][0]:+.2f} to "
                 f"{100 * c['word_acc_ci95'][1]:+.2f} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
