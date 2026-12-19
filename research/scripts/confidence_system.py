"""
EXP-C004 / EXP-C004-T (pre-registered in research/04_experiment_registry.md): confidence of the FULL systems
(3-seed posterior ensemble + prefix beam + character LM). Characters of the system hypothesis are aligned to frames by
CTC Viterbi alignment on the averaged posteriors. Calibrators are fitted on IAM validation; with --test they are applied
once to the test set (hypotheses read from the saved final-system predictions, spot-checked against a fresh decode).
Refuses to overwrite its output.

    PYTHONPATH=src python research/scripts/confidence_system.py --forms data/raw/iam/ascii/forms.txt --out research/results/EXP-C004
    PYTHONPATH=src python research/scripts/confidence_system.py --forms data/raw/iam/ascii/forms.txt --test \
        --fit research/results/EXP-C004/report.json --out research/results/EXP-C004-T
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

from rxpipeline.eval import confidence as C
from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search
from rxpipeline.htr.iam import read_ids, read_labels

TEMPS = [math.exp(math.log(0.5) + k * (math.log(5.0) - math.log(0.5)) / 90) for k in range(91)]
RISKS = (0.02, 0.05)
MODELS = {"B1": (["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"], "research/results/EXP-DEC1-FINAL/decoder.json",
                 "research/results/EXP-DEC1-T/predictions_test_final_system.tsv"),
          "B3": (["EXP-B3-S1", "EXP-B3-S2", "EXP-B3-S3"], "research/results/EXP-B3-DEC/decoder.json",
                 "research/results/EXP-B3-T/predictions_test_b3_ensemble_lm.tsv")}


def viterbi_frames(lp, target):
    """CTC Viterbi alignment of target (ids, no blanks) on log-probs lp (T,V). Returns list of frame lists per char,
    or None if the target cannot be aligned."""
    T = lp.shape[0]
    ext = [0]
    for c in target:
        ext += [c, 0]
    S = len(ext)
    if not target:
        return []
    NEG = -1e30
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), dtype=np.int64)
    dp[0, 0] = lp[0, 0]
    dp[0, 1] = lp[0, ext[1]]
    ext_a = np.array(ext)
    skip_ok = np.zeros(S, dtype=bool)
    for s in range(2, S):
        skip_ok[s] = ext[s] != 0 and ext[s] != ext[s - 2]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate(([NEG], prev[:-1]))
        c2 = np.where(skip_ok, np.concatenate(([NEG, NEG], prev[:-2])), NEG)
        stack = np.stack([c0, c1, c2])
        arg = stack.argmax(0)
        dp[t] = stack.max(0) + lp[t, ext_a]
        bp[t] = arg
    end = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end] <= NEG / 2:
        return None
    path = [end]
    s = end
    for t in range(T - 1, 0, -1):
        s = s - bp[t, s]
        path.append(s)
    path.reverse()
    frames = [[] for _ in target]
    for t, s in enumerate(path):
        if s % 2 == 1:
            frames[(s - 1) // 2].append(t)
    return frames


def line_items(ens_lp, hyps, refs, ids, char2idx):
    out, bad = [], 0
    for lp, hyp, ref, lid in zip(ens_lp, hyps, refs, ids):
        tgt = [char2idx[c] for c in hyp]
        fr = viterbi_frames(lp, tgt)
        if fr is None:
            bad += 1
            fr = [[0] for _ in tgt]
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
        out.append({"id": lid, "lp": torch.from_numpy(lp).float(), "frames": fr, "tgt": tgt, "words": words,
                    "word_ok": ok, "exact": hyp == ref, "hyp": hyp})
    return out, bad


def char_scores(l, t):
    lp = C.apply_temperature(l["lp"], t) if t != 1.0 else l["lp"]
    p = lp.exp()
    return [max(float(p[f, c]) for f in fr) for fr, c in zip(l["frames"], l["tgt"])]


def word_scores(lines, t, kind="prod"):
    res = []
    for l in lines:
        cc = char_scores(l, t)
        f = math.prod if kind == "prod" else min
        res.append([f(cc[j] for j in w) for w in l["words"]])
    return res


def line_ctc(lines, t):
    out = []
    for l in lines:
        lp = C.apply_temperature(l["lp"], t) if t != 1.0 else l["lp"]
        out.append(math.exp(C.ctc_sequence_logprob(lp, l["tgt"])) if l["tgt"] else 0.0)
    return out


def flat(per, lines, idx=None):
    idx = range(len(lines)) if idx is None else idx
    return [s for i in idx for s in per[i]], [y for i in idx for y in lines[i]["word_ok"]]


def summarize(prob, ok):
    err = [1 - float(y) for y in ok]
    return {"ece": C.ece(prob, ok), "brier": C.brier(prob, ok), "aurc": C.aurc(prob, err),
            "mean_prob": sum(prob) / len(prob), "accuracy": sum(ok) / len(ok)}


def boot_risk(prob, ok, ww, tau, n=10000, seed=0):
    per = {}
    for p, y, w in zip(prob, ok, ww):
        a = per.setdefault(w, [0, 0])
        if p >= tau:
            a[0] += 1
            a[1] += 0 if y else 1
    ws = sorted(per)
    rng = random.Random(seed)
    v = []
    for _ in range(n):
        acc = err = 0
        for _ in ws:
            a = per[ws[rng.randrange(len(ws))]]
            acc, err = acc + a[0], err + a[1]
        v.append(err / acc if acc else 0.0)
    v.sort()
    return [v[int(0.025 * n)], v[int(0.975 * n) - 1]]


def detection(prob, ok, tau):
    flag = [p < tau for p in prob]
    wrong = [not y for y in ok]
    tp = sum(f and w for f, w in zip(flag, wrong))
    fp = sum(f and not w for f, w in zip(flag, wrong))
    fn = sum((not f) and w for f, w in zip(flag, wrong))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "flagged": sum(flag) / len(flag)}


def load_ens(runs, split):
    suf = "" if split == "val" else "_test"
    cs = [torch.load(f"runs/EXP-DEC-cache/{r}{suf}.pt", weights_only=False) for r in runs]
    ids, refs, i2c = cs[0]["ids"], cs[0]["refs"], cs[0]["idx2char"]
    if any(c["ids"] != ids for c in cs):
        sys.exit("caches disagree on line order")
    lps = [[x.float().numpy() for x in c["log_probs"]] for c in cs]
    ens = [ensemble_log_probs([s[k] for s in lps]) for k in range(len(ids))]
    return ids, refs, i2c, ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--fit", help="validation report.json with fitted calibrators (required with --test)")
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
    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
    fit = json.loads(Path(a.fit).read_text()) if a.test else None
    rep = {}
    for m, (runs, decp, test_tsv) in MODELS.items():
        dec = json.loads(Path(decp).read_text())
        ids, refs, i2c, ens = load_ens(runs, "test" if a.test else "val")
        c2i = {c: i for i, c in enumerate(i2c)}
        if a.test:
            saved = {r.split("\t")[0]: (r.split("\t") + [""])[2] for r in Path(test_tsv).read_text(encoding="utf-8").splitlines()[1:]}
            hyps = [saved[i] for i in ids]
            chk = [prefix_beam_search(ens[k], i2c, lm=lm, alpha=dec["alpha"], beta=dec["beta"], beam=16) for k in range(100)]
            if chk != hyps[:100]:
                sys.exit(f"{m}: saved test predictions differ from a fresh decode on the first 100 lines")
        else:
            hyps = [prefix_beam_search(x, i2c, lm=lm, alpha=dec["alpha"], beta=dec["beta"], beam=16) for x in ens]
        lines, bad = line_items(ens, hyps, refs, ids, c2i)
        r = {"lines": len(lines), "viterbi_failures": bad,
             "cer": sum(C_lev(h, rf) for h, rf in zip(hyps, refs)) / sum(len(x) for x in refs)}
        raw, ok = flat(word_scores(lines, 1.0), lines)
        err = [1 - float(y) for y in ok]
        r["word_error"] = sum(err) / len(err)
        ex = [l["exact"] for l in lines]
        lctc_raw = line_ctc(lines, 1.0)
        lerr = [0.0 if e else 1.0 for e in ex]
        r["aurc"] = {"W-prod": C.aurc(raw, err), "W-charmin": C.aurc(flat(word_scores(lines, 1.0, "min"), lines)[0], err),
                     "L-charmin": C.aurc([min(char_scores(l, 1.0)) if l["tgt"] else 0.0 for l in lines], lerr),
                     "L-ctc": C.aurc([p ** (1 / max(len(l["tgt"]), 1)) for p, l in zip(lctc_raw, lines)], lerr),
                     "word_oracle": C.oracle_aurc(err), "line_oracle": C.oracle_aurc(lerr)}
        if not a.test:
            ws_t = {t: word_scores(lines, t) for t in TEMPS}
            writers = sorted({writer(i) for i in ids})
            fold = {w: k % 2 for k, w in enumerate(writers)}
            halves = [[i for i in range(len(lines)) if fold[writer(ids[i])] == h] for h in (0, 1)]
            held = []
            for h in (0, 1):
                A, B = halves[h], halves[1 - h]
                tw = min(TEMPS, key=lambda t: C.log_loss(*flat(ws_t[t], lines, A)))
                rA, okA = flat(ws_t[1.0] if 1.0 in ws_t else word_scores(lines, 1.0), lines, A)
                rA, okA = flat(word_scores(lines, 1.0), lines, A)
                rB, okB = flat(word_scores(lines, 1.0), lines, B)
                ab = C.fit_platt(rA, okA)
                held.append({"T": tw, "raw": summarize(rB, okB), "temperature": summarize(flat(ws_t[tw], lines, B)[0], okB),
                             "platt": summarize(C.apply_platt(rB, ab), okB)})
            r["held_out"] = held
            r["held_out_mean_ece"] = {n: sum(x[n]["ece"] for x in held) / 2 for n in ("raw", "temperature", "platt")}
            r["T_word"] = min(TEMPS, key=lambda t: C.log_loss(flat(ws_t[t], lines)[0], ok))
            r["platt_word"] = C.fit_platt(raw, ok)
            r["chosen"] = min(("temperature", "platt"), key=lambda n: r["held_out_mean_ece"][n])
            for n, cal in (("temperature", flat(ws_t[r["T_word"]], lines)[0]), ("platt", C.apply_platt(raw, r["platt_word"]))):
                for rk in RISKS:
                    tau, cov = C.label_free_threshold(cal, rk)
                    r[f"val_label_free_{n}@{rk}"] = dict(zip(("coverage", "risk"), C.apply_threshold(cal, err, tau)))
        else:
            f = fit[m]
            cal = {"raw": raw, "temperature": flat(word_scores(lines, f["T_word"]), lines)[0],
                   "platt": C.apply_platt(raw, f["platt_word"])}
            ww = [writer(l["id"]) for l in lines for _ in l["word_ok"]]
            r["chosen"] = f["chosen"]
            r["word"] = {n: summarize(v, ok) for n, v in cal.items()}
            for n in ("temperature", "platt"):
                for rk in RISKS:
                    tau, _ = C.label_free_threshold(cal[n], rk)
                    cov, risk = C.apply_threshold(cal[n], err, tau)
                    r[f"label_free_{n}@{rk}"] = {"coverage": cov, "risk": risk, "risk_ci95": boot_risk(cal[n], ok, ww, tau)}
                tau5, _ = C.label_free_threshold(cal[n], 0.05)
                r[f"detection_{n}"] = detection(cal[n], ok, tau5)
            ch = f["chosen"]
            r["claim_holds"] = all(r[f"label_free_{ch}@{rk}"]["risk"] <= 1.5 * rk for rk in RISKS)
        rep[m] = r
        print(m, json.dumps({k: v for k, v in r.items() if k not in ("held_out",)}, indent=1), flush=True)
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))


def C_lev(a, b):
    from rxpipeline.eval.metrics import _levenshtein
    return _levenshtein(list(a), list(b))


if __name__ == "__main__":
    main()
