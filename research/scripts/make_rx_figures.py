"""
EXP-RXFIG: data for the prescription paper's figures, from saved run outputs only (no model is run, nothing is chosen).
Writes to paper/ieee_rx/figures (and a copy of the numbers to research/results/EXP-RXFIG):
  curves_p1.dat      val-A CER (training-time references) against iteration, mean/min/max of 3 seeds, P1 and P1s
  strata.dat         case-insensitive accuracy and WRD for seen / unseen names, val-A and test-A (from EXP-P-AN1)
  riskcov_<set>.dat  risk and WRD among accepted against coverage, per-character likelihood with the val-A Platt fit
  examples/*.png     test-A images, two drawn at random (seed 0) from each outcome class; examples.json lists them
Checks: the recomputed val-A AURC of the per-character likelihood must equal EXP-P3's.
    PYTHONPATH=src python research/scripts/make_rx_figures.py
"""
import json
import math
import random
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rx_lexicon_decode as R  # noqa: E402

from rxpipeline.eval import confidence as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "paper/ieee_rx/figures"
RES = ROOT / "research/results/EXP-RXFIG"
SETS = {"val": ("valA", "research/results/EXP-P2-SEQ/predictions.tsv", "rxhandbd_f1.5"),
        "testA": ("testA", "research/results/EXP-P-T/decode_testA/predictions.tsv", "rxhandbd_f1.5"),
        "dbd": ("dbdtest", "research/results/EXP-P-T/decode_dbdtest/predictions.tsv", "doctorbd")}


def curves():
    rows = []
    data = {}
    for e in ("P1", "P1s"):
        per = []
        for s in (1, 2, 3):
            m = {}
            for l in open(ROOT / f"runs/EXP-{e}-S{s}/metrics.jsonl", encoding="utf-8"):
                d = json.loads(l)
                if "val_cer" in d:
                    m[d["iter"]] = 100 * d["val_cer"]
            per.append(m)
        its = sorted(set.intersection(*[set(m) for m in per]))
        data[e] = {i: [m[i] for m in per] for i in its}
    its = sorted(set(data["P1"]) & set(data["P1s"]))
    rows.append("iter p1 p1min p1max p1s p1smin p1smax")
    for i in its:
        a, b = data["P1"][i], data["P1s"][i]
        rows.append(f"{i} {sum(a) / 3:.3f} {min(a):.3f} {max(a):.3f} {sum(b) / 3:.3f} {min(b):.3f} {max(b):.3f}")
    return "\n".join(rows) + "\n"


def strata():
    rep = json.loads((ROOT / "research/results/EXP-P-AN1/report.json").read_text())["decoders"]["adopted"]
    cf, wd = rep["casefold"], rep["wrong_real_drug"]
    return ("group valcf testcf valwrd testwrd\n"
            f"seen {100 * cf['val_seen']:.2f} {100 * cf['test_seen']:.2f} {100 * wd['val_seen']:.2f} {100 * wd['test_seen']:.2f}\n"
            f"unseen {100 * cf['val_unseen']:.2f} {100 * cf['test_unseen']:.2f} {100 * wd['val_unseen']:.2f} {100 * wd['test_unseen']:.2f}\n"
            f"all {100 * cf['val']:.2f} {100 * cf['test']:.2f} {100 * wd['val']:.2f} {100 * wd['test']:.2f}\n")


def riskcov(key, lex_cf, fit):
    tag, pred, _ = SETS[key]
    caches = [torch.load(ROOT / f"runs/EXP-P2-cache/EXP-P1-S{s}_{tag}.pt", weights_only=False) for s in (1, 2, 3)]
    c2i = {ch: i for i, ch in enumerate(caches[0]["idx2char"])}
    rows = {r[0]: r for r in (l.rstrip("\n").split("\t") for l in open(ROOT / pred, encoding="utf-8").readlines()[1:])}
    raw, okc, wd = [], [], []
    for n, i in enumerate(caches[0]["ids"]):
        ref, h = rows[i][1], rows[i][3]
        if h:
            lp = sum(R.ctc_logp(c["log_probs"][n].float(), [h], c2i)[0] for c in caches) / 3
            raw.append(math.exp(lp / len(h)))
        else:
            raw.append(0.0)
        okc.append(h.lower() == ref.lower())
        wd.append((h.lower() != ref.lower()) and h.lower() in lex_cf)
    conf = C.apply_platt(raw, fit["platt"])
    err = [0.0 if o else 1.0 for o in okc]
    order = sorted(range(len(conf)), key=lambda k: -conf[k])
    out = ["cov risk wrd"]
    for pc in range(5, 101, 5):
        keep = order[: max(1, round(pc / 100 * len(order)))]
        out.append(f"{pc} {100 * sum(err[k] for k in keep) / len(keep):.2f} {100 * sum(wd[k] for k in keep) / len(keep):.2f}")
    return "\n".join(out) + "\n", C.aurc(raw, err)


def examples(lex_cf):
    _, pred, d = SETS["testA"]
    rows = [l.rstrip("\n").split("\t") for l in open(ROOT / pred, encoding="utf-8").readlines()[1:]]
    cls = {"correct": [], "lexicon_fixed": [], "wrong_real_drug": [], "case_only": []}
    for r in rows:
        i, ref, g, h = r[0], r[1], r[2], r[3]
        if h == ref and g != ref:
            cls["lexicon_fixed"].append(r)
        elif h == ref:
            cls["correct"].append(r)
        elif h.lower() == ref.lower():
            cls["case_only"].append(r)
        elif h.lower() in lex_cf:
            cls["wrong_real_drug"].append(r)
    rng = random.Random(0)
    pick = {k: rng.sample(v, 2) for k, v in cls.items()}
    (FIG / "examples").mkdir(exist_ok=True)
    for v in pick.values():
        for r in v:
            shutil.copyfile(ROOT / f"data/processed/rx_b3/{d}/lines/{r[0]}.png", FIG / "examples" / f"{r[0]}.png")
    return {k: [{"id": r[0], "reference": r[1], "free": r[2], "output": r[3]} for r in v] for k, v in pick.items()}, \
        {k: len(v) for k, v in cls.items()}


def main():
    if RES.exists():
        sys.exit(f"{RES} exists; not overwriting")
    torch.set_num_threads(4)
    FIG.mkdir(parents=True, exist_ok=True)
    caches0 = torch.load(ROOT / "runs/EXP-P2-cache/EXP-P1-S1_valA.pt", weights_only=False)
    forms, _, _ = R.build_lexicon(set(caches0["idx2char"][1:]))
    lex_cf = set(forms)
    fit = json.loads((ROOT / "research/results/EXP-P3/fit.json").read_text())
    files = {"curves_p1.dat": curves(), "strata.dat": strata()}
    aurcs = {}
    for k in SETS:
        files[f"riskcov_{k}.dat"], aurcs[k] = riskcov(k, lex_cf, fit)
    ref = json.loads((ROOT / "research/results/EXP-P3/report.json").read_text())["aurc"]["S3_mean_loglik_per_char"]
    if abs(aurcs["val"] - ref) > 1e-6:
        sys.exit(f"val-A AURC {aurcs['val']} differs from EXP-P3 {ref}")
    ex, counts = examples(lex_cf)
    RES.mkdir(parents=True)
    for n, t in files.items():
        (FIG / n).write_text(t)
        (RES / n).write_text(t)
    meta = {"aurc_per_char_likelihood": aurcs, "examples": ex, "test_class_counts": counts}
    (FIG / "examples.json").write_text(json.dumps(meta, indent=2))
    (RES / "examples.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
