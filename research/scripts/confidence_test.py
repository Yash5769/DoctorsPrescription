"""
EXP-C003-T and EXP-AN2 (pre-registered in research/04_experiment_registry.md): confidence and calibration of the six
final single models measured once on the IAM Aachen TEST set. Calibrators and thresholds are fitted on all validation
writers of the same seed, then applied unchanged to test. Reads cached log-probs only (runs/EXP-DEC-cache), runs on CPU.
Refuses to overwrite its output directory.

    PYTHONPATH=src python research/scripts/confidence_test.py --forms data/raw/iam/ascii/forms.txt \
        --out research/results/EXP-C003-T
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

from rxpipeline.eval import confidence as C

TEMPS = [math.exp(math.log(0.5) + k * (math.log(5.0) - math.log(0.5)) / 90) for k in range(91)]
RISKS = (0.02, 0.05)
MODELS = {"B1": ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"], "B3": ["EXP-B3-S1", "EXP-B3-S2", "EXP-B3-S3"]}
PAPER_CAL = {"B1": "temperature", "B3": "platt"}  # calibrator named in the paper for the label-free rule
CACHE = Path("runs/EXP-DEC-cache")


def load(name):
    c = torch.load(CACHE / f"{name}.pt", weights_only=False)
    return c


def decode(c, check_greedy):
    idx2char = c["idx2char"]
    char2idx = {ch: i for i, ch in enumerate(idx2char)}
    lines = []
    for k, (lid, ref, x) in enumerate(zip(c["ids"], c["refs"], c["log_probs"])):
        x = x.float()
        hyp, confs, geo = C.greedy_with_confidence(x, idx2char)
        if check_greedy and hyp != c["greedy"][k]:
            sys.exit(f"{c['run']} {lid}: decoded text differs from cached greedy prediction")
        ids_ = x.argmax(-1).tolist()
        runs, prev = [], None
        for t, i in enumerate(ids_):
            if i != prev and i != 0:
                runs.append([t])
            elif i == prev and i != 0:
                runs[-1].append(t)
            prev = i
        words, cur = [], []
        for j, ch in enumerate(hyp):
            if ch == " ":
                if cur:
                    words.append(cur)
                cur = []
            else:
                cur.append(j)
        if cur:
            words.append(cur)
        ok = C.hyp_word_correct(ref.split(), ["".join(hyp[j] for j in w) for w in words])
        lines.append({"id": lid, "lp": x, "runs": runs, "words": words, "word_ok": ok, "hyp": hyp, "ref": ref,
                      "exact": hyp == ref, "confs": confs, "geo": geo, "target": [char2idx[ch] for ch in hyp]})
    return lines


def char_conf(l, t):
    m = C.apply_temperature(l["lp"], t).max(-1).values.exp().tolist() if t != 1.0 else l["lp"].max(-1).values.exp().tolist()
    return [max(m[f] for f in r) for r in l["runs"]]


def word_scores(lines, t, kind="prod"):
    out = []
    for l in lines:
        cc = char_conf(l, t)
        f = math.prod if kind == "prod" else min
        out.append([f(cc[j] for j in w) for w in l["words"]])
    return out


def line_probs(lines, t):
    res = []
    for s in range(0, len(lines), 256):
        chunk = lines[s:s + 256]
        lp = [C.apply_temperature(l["lp"], t) if t != 1.0 else l["lp"] for l in chunk]
        T = max(x.shape[0] for x in lp)
        pad = torch.full((T, len(lp), lp[0].shape[1]), -1e4)
        for i, x in enumerate(lp):
            pad[: x.shape[0], i] = x
        tgt = torch.tensor([c for l in chunk for c in l["target"]], dtype=torch.long)
        nll = torch.nn.functional.ctc_loss(pad.log_softmax(-1), tgt, torch.tensor([x.shape[0] for x in lp]),
                                           torch.tensor([len(l["target"]) for l in chunk]), blank=0,
                                           reduction="none", zero_infinity=False)
        res += [math.exp(-float(v)) for v in nll]
    return res


def flat(per_line, lines):
    return [s for p in per_line for s in p], [ok for l in lines for ok in l["word_ok"]]


def word_writers(lines, writer):
    return [writer(l["id"]) for l in lines for _ in l["word_ok"]]


def summarize(prob, ok):
    err = [1 - float(y) for y in ok]
    return {"ece": C.ece(prob, ok), "brier": C.brier(prob, ok), "log_loss": C.log_loss(prob, ok),
            "aurc": C.aurc(prob, err), "mean_prob": sum(prob) / len(prob), "accuracy": sum(ok) / len(ok)}


def boot_risk(prob, ok, ww, tau, n=10000, seed=0):
    per = {}
    for p, y, w in zip(prob, ok, ww):
        a = per.setdefault(w, [0, 0])
        if p >= tau:
            a[0] += 1
            a[1] += 0 if y else 1
    ws = sorted(per)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        acc = err = 0
        for _ in ws:
            a = per[ws[rng.randrange(len(ws))]]
            acc += a[0]
            err += a[1]
        vals.append(err / acc if acc else 0.0)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def detection(prob, ok, tau):
    flag = [p < tau for p in prob]
    wrong = [not y for y in ok]
    tp = sum(f and w for f, w in zip(flag, wrong))
    fp = sum(f and not w for f, w in zip(flag, wrong))
    fn = sum((not f) and w for f, w in zip(flag, wrong))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "flagged": sum(flag) / len(flag)}


def run_seed(rid, writer):
    val, test = decode(load(rid), False), decode(load(f"{rid}_test"), True)
    # ---- fit on all validation writers
    raw_v, ok_v = flat(word_scores(val, 1.0), val)
    t_w = min(TEMPS, key=lambda t: C.log_loss(flat(word_scores(val, t), val)[0], ok_v))
    ab_w = C.fit_platt(raw_v, ok_v)
    ex_v = [l["exact"] for l in val]
    lp_v = {t: line_probs(val, t) for t in TEMPS}
    t_l = min(TEMPS, key=lambda t: C.log_loss(lp_v[t], ex_v))
    ab_l = C.fit_platt(line_probs(val, 1.0), ex_v)
    val_cal = {"raw": raw_v, "temperature": flat(word_scores(val, t_w), val)[0], "platt": C.apply_platt(raw_v, ab_w)}
    err_v = [1 - float(y) for y in ok_v]
    # ---- apply to test
    raw_t, ok_t = flat(word_scores(test, 1.0), test)
    err_t = [1 - float(y) for y in ok_t]
    ww = word_writers(test, writer)
    test_cal = {"raw": raw_t, "temperature": flat(word_scores(test, t_w), test)[0], "platt": C.apply_platt(raw_t, ab_w)}
    res = {"T_word": t_w, "platt_word": ab_w, "T_line": t_l, "platt_line": ab_l,
           "test_words": len(ok_t), "test_word_error": sum(err_t) / len(err_t),
           "test_line_exact": sum(l["exact"] for l in test) / len(test), "word": {}, "thresholds": {}, "detection": {}}
    for n in ("raw", "temperature", "platt"):
        res["word"][n] = summarize(test_cal[n], ok_t)
        for r in RISKS:
            tau_v, cov_v = C.threshold_for_risk(val_cal[n], err_v, r)
            cov_tr, risk_tr = C.apply_threshold(test_cal[n], err_t, tau_v)
            tau_lf, _ = C.label_free_threshold(test_cal[n], r)
            cov_lf, risk_lf = C.apply_threshold(test_cal[n], err_t, tau_lf)
            ci = boot_risk(test_cal[n], ok_t, ww, tau_lf) if n == "temperature" or n == "platt" else None
            res["thresholds"][f"{n}@{r}"] = {"transferred": {"coverage": cov_tr, "risk": risk_tr, "val_coverage": cov_v},
                                             "label_free": {"coverage": cov_lf, "risk": risk_lf, "risk_ci95": ci}}
            if r == 0.05 and n != "raw":
                res["detection"][n] = detection(test_cal[n], ok_t, tau_lf)
    # ---- AURC of the five scores on test (raw scores)
    line_err = [0.0 if l["exact"] else 1.0 for l in test]
    lctc = line_probs(test, 1.0)
    res["aurc"] = {
        "L-frame": C.aurc([l["geo"] for l in test], line_err),
        "L-charmin": C.aurc([min(l["confs"]) if l["confs"] else 0.0 for l in test], line_err),
        "L-ctc": C.aurc([math.exp(math.log(max(p, 1e-300)) / max(len(l["hyp"]), 1)) for p, l in zip(lctc, test)], line_err),
        "W-charmin": C.aurc(flat(word_scores(test, 1.0, "min"), test)[0], err_t),
        "W-prod": C.aurc(raw_t, err_t),
        "line_oracle": C.oracle_aurc(line_err), "word_oracle": C.oracle_aurc(err_t)}
    # ---- line calibration on test (L-ctc as P(line exact))
    ex_t = [l["exact"] for l in test]
    res["line"] = {"raw": summarize(lctc, ex_t), "temperature": summarize(line_probs(test, t_l), ex_t),
                   "platt": summarize(C.apply_platt(lctc, ab_l), ex_t)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    fw = {}
    for raw in Path(a.forms).read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            fw[p[0]] = p[1]
    writer = lambda i: fw["-".join(i.split("-")[:2])]  # noqa: E731
    torch.set_num_threads(4)
    per = {m: {} for m in MODELS}
    for m, rids in MODELS.items():
        for rid in rids:
            per[m][rid] = run_seed(rid, writer)
            print(rid, "done", file=sys.stderr, flush=True)
    verdict = {m: all(per[m][r]["thresholds"][f"{PAPER_CAL[m]}@0.05"]["label_free"]["risk"] <= 0.075 and
                      per[m][r]["thresholds"][f"{PAPER_CAL[m]}@0.02"]["label_free"]["risk"] <= 0.03 for r in per[m])
               for m in MODELS}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({"per_run": per, "paper_calibrator": PAPER_CAL,
                                                 "label_free_holds_on_test": verdict}, indent=2))
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    L = ["# EXP-C003-T: confidence and calibration on IAM Aachen test (161 writers)", "",
         "Fitted on all validation writers per seed, applied unchanged to test. Mean (min-max) over 3 seeds.", ""]
    for m in MODELS:
        R = list(per[m].values())
        g = lambda f: f"{P(mean([f(r) for r in R]))} ({P(min(f(r) for r in R))}-{P(max(f(r) for r in R))})"  # noqa: E731
        L += [f"## {m}", "", f"Test word error {g(lambda r: r['test_word_error'])}%, line exact {g(lambda r: r['test_line_exact'])}%.",
              f"Fitted word T: {', '.join(f'{r['T_word']:.2f}' for r in R)}; line T: {', '.join(f'{r['T_line']:.2f}' for r in R)}", "",
              "| Word calibrator | ECE % | Brier | AURC % |", "|---|---|---|---|"]
        for n in ("raw", "temperature", "platt"):
            L.append(f"| {n} | {g(lambda r, n=n: r['word'][n]['ece'])} | {mean([r['word'][n]['brier'] for r in R]):.4f} | "
                     f"{g(lambda r, n=n: r['word'][n]['aurc'])} |")
        L += ["", "| Scores | Target | Method | Realised risk % | Coverage % | Risk 95% writer CI (per seed) |", "|---|---|---|---|---|---|"]
        for n in ("raw", "temperature", "platt"):
            for rk in RISKS:
                for meth in ("transferred", "label_free"):
                    k = f"{n}@{rk}"
                    ci = "; ".join(f"{P(r['thresholds'][k][meth]['risk_ci95'][0])}-{P(r['thresholds'][k][meth]['risk_ci95'][1])}"
                                   for r in R) if meth == "label_free" and n != "raw" else ""
                    L.append(f"| {n} | {P(rk)} | {meth} | {g(lambda r, k=k, meth=meth: r['thresholds'][k][meth]['risk'])} | "
                             f"{g(lambda r, k=k, meth=meth: r['thresholds'][k][meth]['coverage'])} | {ci} |")
        L += ["", "| Score | AURC % (test) |", "|---|---|"]
        for s in ("L-frame", "L-charmin", "L-ctc", "W-charmin", "W-prod", "line_oracle", "word_oracle"):
            L.append(f"| {s} | {g(lambda r, s=s: r['aurc'][s])} |")
        L += ["", "| Line calibrator (L-ctc) | ECE % | Mean P | Exact |", "|---|---|---|---|"]
        for n in ("raw", "temperature", "platt"):
            L.append(f"| {n} | {g(lambda r, n=n: r['line'][n]['ece'])} | {mean([r['line'][n]['mean_prob'] for r in R]):.3f} | "
                     f"{mean([r['line'][n]['accuracy'] for r in R]):.3f} |")
        L += ["", "EXP-AN2, wrong-word detection at the label-free 5% threshold:", "",
              "| Calibrator | Precision % | Recall % | F1 % | Words flagged % |", "|---|---|---|---|---|"]
        for n in ("temperature", "platt"):
            L.append(f"| {n} | " + " | ".join(g(lambda r, n=n, q=q: r['detection'][n][q]) for q in ("precision", "recall", "f1", "flagged")) + " |")
        L += ["", f"Pre-registered check (calibrator {PAPER_CAL[m]}, label-free risk <= 1.5x target for every seed): "
                  f"**{'holds' if verdict[m] else 'does not hold'}**", ""]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
