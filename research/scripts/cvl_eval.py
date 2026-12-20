"""
EXP-CVL1 (pre-registered, with amendment A1, in research/04_experiment_registry.md): the final IAM models on CVL.
No training or tuning on CVL; decoder weights are the ones fixed on IAM validation.

Q1 recognition on CVL test: single seeds (greedy), ensembles (greedy), ensemble + LM (final systems); writer CIs and a
   paired writer bootstrap of HTR-VT system minus CNN system.
Q2 IAM calibration transferred: word calibrators fitted on IAM validation (as in EXP-C003-T), applied to CVL test.
Q3 refit on CVL: calibrators fitted on the CVL calibration set (27 writers); label-free thresholds on CVL test.
   Holds if realised word risk <= 1.5x target (5%, 2%) for every seed with the paper calibrator.
Q4 model-specific behaviour replicates only if (a) AURC(L-ctc) < AURC(L-charmin) for every CNN seed and > for every
   HTR-VT seed on CVL test, and (b) after fitting on CVL calibration, temperature ECE < Platt ECE for the CNN and
   Platt < temperature for HTR-VT, in the seed mean on CVL test.
Scoring (A1): hypotheses keep only letters, digits, apostrophe, hyphen and space; spaces collapsed.

    PYTHONPATH=src python research/scripts/cvl_eval.py --out research/results/EXP-CVL1
"""
import argparse
import collections
import json
import math
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_test as CT  # noqa: E402
from full_metrics import ci_writers, line_stats  # noqa: E402

from rxpipeline.eval import confidence as C  # noqa: E402
from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search  # noqa: E402
from rxpipeline.htr.iam import read_ids, read_labels  # noqa: E402

MODELS = CT.MODELS
PAPER_CAL = CT.PAPER_CAL
CVL_CACHE = Path("runs/EXP-CVL1-cache")
DECODERS = {"B1": "research/results/EXP-DEC1-T/report.json", "B3": "research/results/EXP-B3-DEC/decoder.json"}
FP16_TIES = {}
KEEP = re.compile(r"[^A-Za-z0-9' -]")


def norm(s):
    return " ".join(KEEP.sub("", s).split())


def writer_of(line_id):
    return line_id.split("-")[0]


def load_cvl(rid, split):
    return torch.load(CVL_CACHE / f"{rid}_{split}.pt", weights_only=False)


def decode_cvl(c):
    """As confidence_test.decode, but words are built from kept characters only (A1)."""
    idx2char = c["idx2char"]
    char2idx = {ch: i for i, ch in enumerate(idx2char)}
    lines = []
    for k, (lid, ref, x) in enumerate(zip(c["ids"], c["refs"], c["log_probs"])):
        x = x.float()
        hyp, confs, geo = C.greedy_with_confidence(x, idx2char)
        if hyp != c["greedy"][k]:  # fp16 storage ties (A2): counted, not fatal
            FP16_TIES[c["run"] + "_" + c.get("split", "")] = FP16_TIES.get(c["run"] + "_" + c.get("split", ""), 0) + 1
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
            elif not KEEP.match(ch):
                cur.append(j)
        if cur:
            words.append(cur)
        hw = ["".join(hyp[j] for j in w) for w in words]
        ref = norm(ref)
        lines.append({"id": lid, "lp": x, "runs": runs, "words": words, "word_ok": C.hyp_word_correct(ref.split(), hw),
                      "hyp": hyp, "hyp_norm": " ".join(hw), "ref": ref, "exact": " ".join(hw) == ref,
                      "confs": confs, "geo": geo, "target": [char2idx[ch] for ch in hyp]})
    return lines


def fit(lines):
    raw, ok = CT.flat(CT.word_scores(lines, 1.0), lines)
    t = min(CT.TEMPS, key=lambda tt: C.log_loss(CT.flat(CT.word_scores(lines, tt), lines)[0], ok))
    return t, C.fit_platt(raw, ok)


def apply_cal(lines, t, ab):
    raw, ok = CT.flat(CT.word_scores(lines, 1.0), lines)
    return {"raw": raw, "temperature": CT.flat(CT.word_scores(lines, t), lines)[0], "platt": C.apply_platt(raw, ab)}, ok


def conf_seed(rid):
    iam_val = CT.decode(CT.load(rid), False)
    calib, test = decode_cvl(load_cvl(rid, "calib")), decode_cvl(load_cvl(rid, "test"))
    ww = CT.word_writers(test, writer_of)
    res = {"test_words": sum(len(l["word_ok"]) for l in test)}
    for setting, src in (("Q2_iam_fit", iam_val), ("Q3_cvl_fit", calib)):
        t, ab = fit(src)
        cal, ok = apply_cal(test, t, ab)
        err = [1 - float(y) for y in ok]
        r = {"T_word": t, "platt_word": ab, "word": {n: CT.summarize(cal[n], ok) for n in cal}, "label_free": {}}
        if setting == "Q3_cvl_fit":
            cal_c, ok_c = apply_cal(calib, t, ab)
            err_c = [1 - float(y) for y in ok_c]
        for n in ("temperature", "platt"):
            for rk in CT.RISKS:
                tau, _ = C.label_free_threshold(cal[n], rk)
                cov, risk = C.apply_threshold(cal[n], err, tau)
                d = {"coverage": cov, "risk": risk, "risk_ci95": CT.boot_risk(cal[n], ok, ww, tau)}
                if setting == "Q3_cvl_fit":
                    tau_c, _ = C.threshold_for_risk(cal_c[n], err_c, rk)
                    d["transferred_from_calib"] = dict(zip(("coverage", "risk"), C.apply_threshold(cal[n], err, tau_c)))
                r["label_free"][f"{n}@{rk}"] = d
            tau5, _ = C.label_free_threshold(cal[n], 0.05)
            r.setdefault("detection", {})[n] = CT.detection(cal[n], ok, tau5)
        res[setting] = r
    line_err = [0.0 if l["exact"] else 1.0 for l in test]
    lctc = CT.line_probs(test, 1.0)
    _, ok = CT.flat(CT.word_scores(test, 1.0), test)
    err = [1 - float(y) for y in ok]
    res["aurc"] = {
        "L-frame": C.aurc([l["geo"] for l in test], line_err),
        "L-charmin": C.aurc([min(l["confs"]) if l["confs"] else 0.0 for l in test], line_err),
        "L-ctc": C.aurc([math.exp(math.log(max(p, 1e-300)) / max(len(l["hyp"]), 1)) for p, l in zip(lctc, test)], line_err),
        "W-charmin": C.aurc(CT.flat(CT.word_scores(test, 1.0, "min"), test)[0], err),
        "W-prod": C.aurc(CT.flat(CT.word_scores(test, 1.0), test)[0], err),
        "line_oracle": C.oracle_aurc(line_err), "word_oracle": C.oracle_aurc(err)}
    res["word_error"] = sum(err) / len(err)
    res["line_exact"] = 1 - sum(line_err) / len(line_err)
    return res


def greedy(x, idx2char):
    out, prev = [], None
    for t in x.argmax(-1).tolist():
        if t != prev and t != 0:
            out.append(idx2char[t])
        prev = t
    return "".join(out)


def recognition():
    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
    systems, ids, refs = {}, None, None
    for m, rids in MODELS.items():
        caches = [load_cvl(r, "test") for r in rids]
        ids, refs, idx2char = caches[0]["ids"], caches[0]["refs"], caches[0]["idx2char"]
        if any(c["ids"] != ids for c in caches):
            sys.exit("caches disagree on line order")
        for c in caches:
            systems[f"{c['run']} (single, greedy)"] = c["greedy"]
        ens = [ensemble_log_probs([c["log_probs"][k].float().numpy() for c in caches]) for k in range(len(ids))]
        systems[f"{m} ensemble, greedy"] = [greedy(x, idx2char) for x in ens]
        dj = json.loads(Path(DECODERS[m]).read_text())
        dec = dj.get("decoder", dj)
        fin = []
        for k, x in enumerate(ens):
            fin.append(prefix_beam_search(x, idx2char, lm=lm, alpha=dec["alpha"], beta=dec["beta"], beam=dec["beam"]))
            if (k + 1) % 1000 == 0:
                print(f"{m} beam search {k + 1}/{len(ens)}", file=sys.stderr, flush=True)
        systems[f"{m} ensemble + LM"] = fin
        systems[f"__settings_{m}"] = {"alpha": dec["alpha"], "beta": dec["beta"], "beam": dec["beam"]}
    settings = {k: systems.pop(k) for k in list(systems) if k.startswith("__settings_")}
    refs = [norm(r) for r in refs]
    stats = {s: [line_stats(r, norm(h)) for r, h in zip(refs, hs)] for s, hs in systems.items()}
    rng, rep = random.Random(0), {}
    for s, st in stats.items():
        t, pw = collections.Counter(), collections.defaultdict(lambda: [0, 0])
        for i, x in zip(ids, st):
            for k in ("ce", "cn", "we", "wn", "exact"):
                t[k] += x[k]
            pw[writer_of(i)][0] += x["ce"]
            pw[writer_of(i)][1] += x["cn"]
        rep[s] = {"cer": t["ce"] / t["cn"], "wer": t["we"] / t["wn"], "line_acc": t["exact"] / len(ids),
                  "cer_ci95": list(ci_writers(pw, rng))}
    # paired writer bootstrap, B3 system minus B1 system
    pw = collections.defaultdict(lambda: [0, 0, 0])
    for i, a, b in zip(ids, stats["B1 ensemble + LM"], stats["B3 ensemble + LM"]):
        w = pw[writer_of(i)]
        w[0] += a["ce"]
        w[1] += b["ce"]
        w[2] += a["cn"]
    ws = sorted(pw)
    obs = sum(pw[w][1] for w in ws) / sum(pw[w][2] for w in ws) - sum(pw[w][0] for w in ws) / sum(pw[w][2] for w in ws)
    rng, diffs = random.Random(0), []
    for _ in range(10000):
        s = [ws[rng.randrange(len(ws))] for _ in ws]
        n = sum(pw[w][2] for w in s)
        diffs.append((sum(pw[w][1] for w in s) - sum(pw[w][0] for w in s)) / n)
    diffs.sort()
    p = min(1.0, 2 * min(sum(d >= 0 for d in diffs), sum(d <= 0 for d in diffs)) / len(diffs))
    better = sum(pw[w][1] < pw[w][0] for w in ws)
    comp = {"diff_cer": obs, "ci95": [diffs[249], diffs[9749]], "p": p, "writers_b3_better": better, "writers": len(ws)}
    return rep, comp, settings, {"lines": len(ids), "writers": len(set(map(writer_of, ids))),
                                 "chars": sum(len(r) for r in refs), "words": sum(len(r.split()) for r in refs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    torch.set_num_threads(4)
    per = {m: {} for m in MODELS}
    for m, rids in MODELS.items():
        for rid in rids:
            per[m][rid] = conf_seed(rid)
            print(rid, "confidence done", file=sys.stderr, flush=True)
    rec, comp, settings, size = recognition()
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    q3 = {m: all(r["Q3_cvl_fit"]["label_free"][f"{PAPER_CAL[m]}@0.05"]["risk"] <= 0.075 and
                 r["Q3_cvl_fit"]["label_free"][f"{PAPER_CAL[m]}@0.02"]["risk"] <= 0.03 for r in per[m].values())
          for m in MODELS}
    q4a = (all(r["aurc"]["L-ctc"] < r["aurc"]["L-charmin"] for r in per["B1"].values()) and
           all(r["aurc"]["L-ctc"] > r["aurc"]["L-charmin"] for r in per["B3"].values()))
    ece = {m: {n: mean([r["Q3_cvl_fit"]["word"][n]["ece"] for r in per[m].values()]) for n in ("temperature", "platt")}
           for m in MODELS}
    q4b = ece["B1"]["temperature"] < ece["B1"]["platt"] and ece["B3"]["platt"] < ece["B3"]["temperature"]
    verdict = {"Q3_label_free_holds": q3, "Q4a_line_score_order": q4a, "Q4b_calibrator_order": q4b,
               "Q4_replicates": q4a and q4b, "Q3_ece_seed_mean": ece}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({"size": size, "decoders": settings, "recognition": rec,
                                                 "b3_minus_b1_system": comp, "confidence": per, "fp16_tie_lines": FP16_TIES,
                                                 "verdict": verdict}, indent=2))
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-CVL1: final IAM models on CVL (no CVL training)", "",
         f"CVL test: {size['lines']} lines, {size['writers']} writers, {size['words']} words, {size['chars']} characters "
         "(English texts, IAM alphabet; scoring without punctuation other than ' and -, amendment A1).", "",
         "## Q1 recognition (CVL test)", "", "| System | CER % | 95% writer CI | WER % | Line acc. % |", "|---|---|---|---|---|"]
    for s, r in rec.items():
        L.append(f"| {s} | {P(r['cer'])} | {P(r['cer_ci95'][0])}-{P(r['cer_ci95'][1])} | {P(r['wer'])} | {P(r['line_acc'])} |")
    L += ["", f"HTR-VT system minus CNN system: {100 * comp['diff_cer']:+.2f} CER points, 95% CI "
              f"{100 * comp['ci95'][0]:+.2f} to {100 * comp['ci95'][1]:+.2f}, p = {comp['p']:.4f}; "
              f"HTR-VT better for {comp['writers_b3_better']}/{comp['writers']} writers.", ""]
    for m in MODELS:
        R = list(per[m].values())
        g = lambda f: f"{P(mean([f(r) for r in R]))} ({P(min(f(r) for r in R))}-{P(max(f(r) for r in R))})"  # noqa: E731
        L += [f"## {m} confidence (mean, min-max over 3 seeds)", "",
              f"Word error (greedy, single seed) {g(lambda r: r['word_error'])}%; line exact {g(lambda r: r['line_exact'])}%.", "",
              "| Fit on | Calibrator | Word ECE % | AURC % |", "|---|---|---|---|"]
        for st in ("Q2_iam_fit", "Q3_cvl_fit"):
            for n in ("raw", "temperature", "platt"):
                L.append(f"| {st} | {n} | {g(lambda r, st=st, n=n: r[st]['word'][n]['ece'])} | "
                         f"{g(lambda r, st=st, n=n: r[st]['word'][n]['aurc'])} |")
        L += ["", "| Fit on | Calibrator | Target | Label-free risk % | Coverage % | Transferred from calib: risk % |",
              "|---|---|---|---|---|---|"]
        for st in ("Q2_iam_fit", "Q3_cvl_fit"):
            for n in ("temperature", "platt"):
                for rk in CT.RISKS:
                    k = f"{n}@{rk}"
                    tr = g(lambda r, st=st, k=k: r[st]['label_free'][k]['transferred_from_calib']['risk']) if st == "Q3_cvl_fit" else ""
                    L.append(f"| {st} | {n} | {P(rk)} | {g(lambda r, st=st, k=k: r[st]['label_free'][k]['risk'])} | "
                             f"{g(lambda r, st=st, k=k: r[st]['label_free'][k]['coverage'])} | {tr} |")
        L += ["", "| Score | AURC % (CVL test) |", "|---|---|"]
        for s in ("L-frame", "L-charmin", "L-ctc", "W-charmin", "W-prod", "line_oracle", "word_oracle"):
            L.append(f"| {s} | {g(lambda r, s=s: r['aurc'][s])} |")
        L += ["", f"Q3 (calibrator {PAPER_CAL[m]}, refit on CVL calibration, label-free risk <= 1.5x target, every seed): "
                  f"**{'holds' if q3[m] else 'does not hold'}**", ""]
    L += ["## Q4 model-specific behaviour", "",
          f"(a) L-ctc better than L-charmin for every CNN seed and worse for every HTR-VT seed: **{'yes' if q4a else 'no'}**",
          f"(b) word ECE after CVL fit, seed mean: CNN temperature {P(ece['B1']['temperature'])} vs Platt {P(ece['B1']['platt'])}; "
          f"HTR-VT temperature {P(ece['B3']['temperature'])} vs Platt {P(ece['B3']['platt'])}: **{'as on IAM' if q4b else 'not as on IAM'}**",
          "", f"Q4 replicates on CVL: **{'yes' if q4a and q4b else 'no'}**", ""]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
