"""
EXP-P3 (research/11_phase2_protocol.md, P-A6): confidence scores for the adopted prescription decoder
(sequence-level ensemble, hybrid lexicon decoding, delta from settings). Validation chooses the score and fits Platt;
test applies them unchanged.
    PYTHONPATH=src python research/scripts/rx_confidence.py --caches <3 val caches> --settings research/results/EXP-P2-SEQ/settings.json \
        --out research/results/EXP-P3
    ... --caches <3 test caches> --fit research/results/EXP-P3/fit.json --out research/results/EXP-P-T/confidence
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rx_lexicon_decode as R  # noqa: E402

from rxpipeline.eval import confidence as C  # noqa: E402

SCORES = ("S1_candidate_posterior", "S2_seed_agreement", "S3_mean_loglik_per_char", "S4_margin")


def per_image(caches, forms, delta):
    ids, idx2char = caches[0]["ids"], caches[0]["idx2char"]
    c2i = {ch: i for i, ch in enumerate(idx2char)}
    res = R.decode_all(caches, forms, "seq")
    out = []
    for n, r in enumerate(res):
        h, lp = R.choose(r, "hybrid", delta)
        lps = [c["log_probs"][n].float() for c in caches]
        seeds = [R.greedy(x, idx2char) for x in lps]
        agree = sum(s.lower() == h.lower() for s in seeds) / 3
        post = R.confidence(r, lp)
        others = [v for v in r["cand_logps"] if abs(v - lp) > 1e-9]
        margin = lp - max(others) if others else 50.0
        out.append({"id": r["id"], "hyp": h, "S1_candidate_posterior": post,
                    "S2_seed_agreement": agree + 0.01 * post,
                    "S3_mean_loglik_per_char": math.exp(lp / max(len(h), 1)) if h else 0.0,
                    "S4_margin": 1 / (1 + math.exp(-margin))})
    return out


def report_cov(conf, okc, wd):
    order = sorted(range(len(conf)), key=lambda k: -conf[k])
    rep = {}
    for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
        keep = order[: max(1, round(cov * len(order)))]
        rep[f"{cov:.1f}"] = {"risk": sum(not okc[k] for k in keep) / len(keep),
                             "wrong_real_drug_among_accepted": sum(wd[k] for k in keep) / len(keep)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings")
    ap.add_argument("--fit")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    torch.set_num_threads(4)
    caches = [torch.load(p, weights_only=False) for p in a.caches]
    forms, train, _ = R.build_lexicon(set(caches[0]["idx2char"][1:]))
    lex_cf = set(forms)
    fit = json.loads(Path(a.fit).read_text()) if a.fit else None
    st = json.loads(Path(a.settings or fit["settings"]).read_text())
    delta = float(st["chosen"].split("=")[1])
    refs = {i: R.ws(r) for i, r in zip(caches[0]["ids"], caches[0]["refs"])}
    rows = per_image(caches, forms, delta)
    okc = [r["hyp"].lower() == refs[r["id"]].lower() for r in rows]
    wd = [(not o) and r["hyp"].lower() in lex_cf for r, o in zip(rows, okc)]
    err = [0.0 if o else 1.0 for o in okc]
    rep = {"images": len(rows), "accuracy_casefold": sum(okc) / len(okc), "wrong_real_drug": sum(wd) / len(wd),
           "aurc": {s: C.aurc([r[s] for r in rows], err) for s in SCORES}, "oracle_aurc": C.oracle_aurc(err)}
    if fit is None:
        best = min(SCORES, key=lambda s: rep["aurc"][s])
        raw = [r[best] for r in rows]
        ab = C.fit_platt(raw, okc)
        ids = sorted(range(len(rows)), key=lambda k: rows[k]["id"])
        rng = random.Random(0)
        rng.shuffle(ids)
        half = [ids[: len(ids) // 2], ids[len(ids) // 2:]]
        cv = []
        for f in (0, 1):
            tr, te = half[f], half[1 - f]
            ab_f = C.fit_platt([raw[k] for k in tr], [okc[k] for k in tr])
            p = C.apply_platt([raw[k] for k in te], ab_f)
            cv.append({"ece": C.ece(p, [okc[k] for k in te]),
                       **{f"label_free@{t}": dict(zip(("coverage", "risk"), C.apply_threshold(
                           p, [err[k] for k in te], C.label_free_threshold(p, t)[0]))) for t in (0.05, 0.10)}})
        rep["two_fold_val"] = cv
        fit = {"score": best, "platt": ab, "settings": a.settings}
        (out.parent / out.name).mkdir(parents=True)
        (out / "fit.json").write_text(json.dumps(fit, indent=2))
    else:
        out.mkdir(parents=True)
    s = fit["score"]
    p = C.apply_platt([r[s] for r in rows], fit["platt"])
    rep["chosen_score"] = s
    rep["coverage_table"] = report_cov(p, okc, wd)
    rep["ece_platt"] = C.ece(p, okc)
    for t in (0.05, 0.10):
        tau, _ = C.label_free_threshold(p, t)
        cov, risk = C.apply_threshold(p, err, tau)
        rep[f"label_free@{t}"] = {"coverage": cov, "risk": risk,
                                  "wrong_real_drug_among_accepted": sum(w for w, q in zip(wd, p) if q >= tau) / max(1, sum(q >= tau for q in p))}
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = [f"# {out.name}: confidence for the adopted prescription decoder", "",
         f"{len(rows)} images; case-folded accuracy {P(rep['accuracy_casefold'])}%, wrong real drug {P(rep['wrong_real_drug'])}%.", "",
         "| Score | AURC % |", "|---|---|"] + [f"| {k} | {P(v)} |" for k, v in rep["aurc"].items()] + \
        [f"| oracle | {P(rep['oracle_aurc'])} |", "", f"Score used: {s}, Platt-calibrated (fitted on val-A). ECE {P(rep['ece_platt'])}%.", "",
         "| Coverage % | Risk % | Wrong real drug among accepted % |", "|---|---|---|"]
    for k, v in rep["coverage_table"].items():
        L.append(f"| {P(float(k))} | {P(v['risk'])} | {P(v['wrong_real_drug_among_accepted'])} |")
    for t in (0.05, 0.10):
        x = rep[f"label_free@{t}"]
        L.append(f"\nLabel-free threshold, {P(t)}% target: coverage {P(x['coverage'])}%, realised risk {P(x['risk'])}%, "
                 f"wrong real drug among accepted {P(x['wrong_real_drug_among_accepted'])}%.")
    if "two_fold_val" in rep:
        L += ["", "Two-fold split of val-A (fit on one half, apply to the other):"]
        for f, x in enumerate(rep["two_fold_val"]):
            L.append(f"- fold {f}: ECE {P(x['ece'])}%; label-free 5%: coverage {P(x['label_free@0.05']['coverage'])}%, "
                     f"risk {P(x['label_free@0.05']['risk'])}%; 10%: coverage {P(x['label_free@0.1']['coverage'])}%, "
                     f"risk {P(x['label_free@0.1']['risk'])}%")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
