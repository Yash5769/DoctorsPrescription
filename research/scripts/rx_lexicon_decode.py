"""
EXP-P2 / EXP-P3 (research/11_phase2_protocol.md, amendment P-A4): ensemble and lexicon decoding of the fine-tuned
HTR-VT seeds on RxHandBD, wrong-real-drug rate and abstention.

Validation (chooses the variant and delta, writes settings.json):
    PYTHONPATH=src python research/scripts/rx_lexicon_decode.py --caches runs/EXP-P2-cache/EXP-P1-S{1,2,3}_valA.pt \
        --out research/results/EXP-P2
Test (settings fixed from validation, nothing chosen):
    ... --caches <test caches> --settings research/results/EXP-P2/settings.json --out research/results/EXP-P-T
"""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import torch

from rxpipeline.eval import confidence as C

ROOT = Path(__file__).resolve().parents[2]
LINES = ROOT / "data/processed/rx_b3/rxhandbd_f1.5/lines"
DELTAS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, math.inf]
TOPK = 200
COVERAGES = (1.0, 0.9, 0.8, 0.7)


def ws(s):
    return " ".join(s.split())


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def build_lexicon(alphabet):
    rows = list(csv.DictReader(open(ROOT / "data/raw/bd_medicinal_products/bd_medicinal_products.csv", encoding="utf-8")))
    names = {ws(r[k]) for r in rows for k in ("brandName", "genericName")} - {""}
    train = {ws((LINES / f"{i}.txt").read_text(encoding="utf-8"))
             for i in (ROOT / "research/splits/rxhandbd_trainA.txt").read_text().split()}
    forms = {}  # case-folded name -> set of surface strings to score
    for n in names:
        for v in (n, n.lower(), n.title(), n.upper()):
            if v and all(c in alphabet for c in v):
                forms.setdefault(v.lower(), set()).add(v)
    for t in train:
        if t and all(c in alphabet for c in t):
            forms.setdefault(t.lower(), set()).add(t)
    return forms, train, len(names)


def ctc_logp(lp, strings, char2idx):
    """log P(string | frames) under CTC for each string, same frames for all."""
    out = []
    for s in range(0, len(strings), 2048):
        chunk = strings[s:s + 2048]
        tgt = torch.tensor([char2idx[c] for t in chunk for c in t], dtype=torch.long)
        x = lp.unsqueeze(1).expand(-1, len(chunk), -1)
        nll = torch.nn.functional.ctc_loss(x, tgt, torch.full((len(chunk),), lp.shape[0], dtype=torch.long),
                                           torch.tensor([len(t) for t in chunk]), blank=0, reduction="none",
                                           zero_infinity=True)
        out += [-float(v) for v in nll]
    return out


def greedy(lp, idx2char):
    s, prev = [], None
    for t in lp.argmax(-1).tolist():
        if t != 0 and t != prev:
            s.append(idx2char[t])
        prev = t
    return "".join(s)


def decode_all(caches, forms, mode="frame"):
    ids, idx2char = caches[0]["ids"], caches[0]["idx2char"]
    for c in caches:
        if c["ids"] != ids:
            sys.exit("caches disagree on image order")
    char2idx = {ch: i for i, ch in enumerate(idx2char)}
    keys = list(forms)
    by_len = {}
    for k in keys:
        by_len.setdefault(len(k), []).append(k)
    res = []
    for n, i in enumerate(ids):
        lps = [c["log_probs"][n].float() for c in caches]
        lp = torch.stack(lps).exp().mean(0).clamp_min(1e-30).log()
        if mode == "seq":  # P-A5: sequence-level ensemble, mean of per-seed CTC log-likelihoods
            score_fn = lambda strings: [sum(v) / len(lps) for v in zip(*[ctc_logp(x, strings, char2idx) for x in lps])]  # noqa: E731
            free = sorted({greedy(x, idx2char) for x in lps} - {""})
            fs = score_fn(free) if free else []
            g = free[max(range(len(free)), key=lambda j: fs[j])] if free else ""
        else:
            score_fn = lambda strings: ctc_logp(lp, strings, char2idx)  # noqa: E731
            g = greedy(lp, idx2char)
        gf = g.lower()
        L = max(len(gf), 1)
        pool = [k for ln, ks in by_len.items() if abs(ln - len(gf)) <= max(3, L // 2) for k in ks]
        pool.sort(key=lambda k: (lev(gf, k) / max(len(k), L), k))
        cands = sorted({v for k in pool[:TOPK] for v in forms[k]})
        scores = score_fn(cands) if cands else []
        g_score = score_fn([g])[0] if g else -math.inf
        best = max(range(len(cands)), key=lambda j: scores[j]) if cands else None
        res.append({"id": i, "greedy": g, "greedy_logp": g_score,
                    "lex": cands[best] if best is not None else g, "lex_logp": scores[best] if best is not None else g_score,
                    "cand_logps": sorted(set(scores + ([g_score] if g and g not in cands else [])), reverse=True)})
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(ids)}", file=sys.stderr, flush=True)
    return res


def choose(r, variant, delta):
    if variant == "greedy":
        return r["greedy"], r["greedy_logp"]
    if variant == "lexicon":
        return r["lex"], r["lex_logp"]
    if r["lex_logp"] >= r["greedy_logp"] - delta:
        return r["lex"], r["lex_logp"]
    return r["greedy"], r["greedy_logp"]


def confidence(r, logp):
    z = r["cand_logps"]
    if not z or logp == -math.inf:
        return 0.0
    m = max(z + [logp])
    tot = sum(math.exp(v - m) for v in z)
    if all(abs(v - logp) > 1e-9 for v in z):
        tot += math.exp(logp - m)
    return math.exp(logp - m) / tot


def score(res, refs, variant, delta, lex_cf, train, unseen_ids):
    outs = [choose(r, variant, delta) for r in res]
    hyp = [o[0] for o in outs]
    conf = [confidence(r, o[1]) for r, o in zip(res, outs)]
    ok = [h == refs[r["id"]] for h, r in zip(hyp, res)]
    okc = [h.lower() == refs[r["id"]].lower() for h, r in zip(hyp, res)]
    wrong_drug = [(not c) and h.lower() in lex_cf for h, c in zip(hyp, okc)]
    un = [k for k, r in enumerate(res) if r["id"] in unseen_ids]
    ce = sum(lev(refs[r["id"]], h) for h, r in zip(hyp, res))
    return {"cer": ce / sum(len(refs[r["id"]]) for r in res), "word_acc": sum(ok) / len(ok),
            "word_acc_casefold": sum(okc) / len(okc), "unseen_word_acc": sum(ok[k] for k in un) / len(un),
            "wrong_real_drug": sum(wrong_drug) / len(ok)}, hyp, conf, okc, wrong_drug


def abstention(conf, okc, wrong_drug):
    order = sorted(range(len(conf)), key=lambda k: -conf[k])
    rep = {}
    for cov in COVERAGES:
        keep = order[: max(1, round(cov * len(order)))]
        rep[f"{cov:.1f}"] = {"risk": sum(not okc[k] for k in keep) / len(keep),
                             "wrong_real_drug_rate_all_images": sum(wrong_drug[k] for k in keep) / len(order),
                             "wrong_real_drug_among_accepted": sum(wrong_drug[k] for k in keep) / len(keep)}
    err = [0.0 if y else 1.0 for y in okc]
    rep["aurc"] = C.aurc(conf, err)
    rep["oracle_aurc"] = C.oracle_aurc(err)
    for target in (0.05, 0.10):
        tau, _ = C.label_free_threshold(conf, target)
        cov, risk = C.apply_threshold(conf, err, tau)
        rep[f"label_free@{target}"] = {"tau": tau, "coverage": cov, "risk": risk,
                                       "wrong_real_drug_among_accepted":
                                           sum(w for w, c in zip(wrong_drug, conf) if c >= tau) / max(1, sum(c >= tau for c in conf))}
    return rep


def boot_diff(a, b, n=10000, seed=0):
    rng, k, d = random.Random(seed), len(a), []
    for _ in range(n):
        s = [rng.randrange(k) for _ in range(k)]
        d.append(sum(b[i] - a[i] for i in s) / k)
    d.sort()
    p = min(1.0, 2 * min(sum(x >= 0 for x in d), sum(x <= 0 for x in d)) / n)
    return [d[249], d[9749]], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings")
    ap.add_argument("--ensemble", choices=["frame", "seq"], default="frame")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    torch.set_num_threads(4)
    caches = [torch.load(p, weights_only=False) for p in a.caches]
    alphabet = set(caches[0]["idx2char"][1:])
    forms, train, n_names = build_lexicon(alphabet)
    lex_cf = set(forms)
    refs = {i: ws(r) for i, r in zip(caches[0]["ids"], caches[0]["refs"])}
    unseen = {i for i, r in refs.items() if r not in train}
    mode = json.loads(Path(a.settings).read_text()).get("ensemble", "frame") if a.settings else a.ensemble
    res = decode_all(caches, forms, mode)
    table = {}
    for variant, deltas in (("greedy", [None]), ("lexicon", [None]), ("hybrid", DELTAS)):
        for d in deltas:
            table[f"{variant}" + (f" delta={d}" if d is not None else "")] = score(res, refs, variant, d, lex_cf, train, unseen)
    if a.settings:
        st = json.loads(Path(a.settings).read_text())
        chosen = st["chosen"]
    else:
        order = ["greedy", "lexicon"] + [f"hybrid delta={d}" for d in DELTAS]
        chosen = max(order, key=lambda k: (table[k][0]["word_acc"], -order.index(k)))
    _, hyp, conf, okc, wd = table[chosen]
    g_ok = [h == refs[r["id"]] for h, r in zip(table["greedy"][1], res)]
    c_ok = [h == refs[r["id"]] for h, r in zip(hyp, res)]
    ci, p = boot_diff([float(x) for x in g_ok], [float(x) for x in c_ok])
    rep = {"images": len(res), "unseen": len(unseen), "lexicon_names": n_names, "lexicon_casefolded_keys": len(forms),
           "label_coverage_casefold": sum(r.lower() in lex_cf for r in refs.values()) / len(refs),
           "variants": {k: v[0] for k, v in table.items()}, "chosen": chosen,
           "chosen_minus_greedy_word_acc": {"diff": sum(c_ok) / len(c_ok) - sum(g_ok) / len(g_ok), "ci95": ci, "p": p},
           "abstention_chosen": abstention(conf, okc, wd), "abstention_greedy": abstention(*[table["greedy"][k] for k in (2, 3, 4)])}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    if not a.settings:
        (out / "settings.json").write_text(json.dumps({"chosen": chosen, "ensemble": mode, "topk": TOPK, "caches": a.caches}, indent=2))
    with open(out / "predictions.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tgreedy\tchosen\tconfidence\n")
        for r, h, c in zip(res, hyp, conf):
            f.write(f"{r['id']}\t{refs[r['id']]}\t{r['greedy']}\t{h}\t{c:.4f}\n")
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = [f"# {out.name}: ensemble and lexicon decoding, RxHandBD", "",
         f"{len(res)} images ({len(unseen)} with labels not in train-A). Lexicon: {n_names} list names + train-A labels; "
         f"{P(rep['label_coverage_casefold'])}% of references are lexicon entries (case-folded).", "",
         "| Variant | CER % | Word acc. % | Case-folded % | Unseen-name % | Wrong real drug % |", "|---|---|---|---|---|---|"]
    for k, (m, *_rest) in table.items():
        L.append(f"| {k}{' (chosen)' if k == chosen else ''} | {P(m['cer'])} | {P(m['word_acc'])} | "
                 f"{P(m['word_acc_casefold'])} | {P(m['unseen_word_acc'])} | {P(m['wrong_real_drug'])} |")
    c = rep["chosen_minus_greedy_word_acc"]
    L += ["", f"Chosen minus ensemble greedy, word accuracy: {100 * c['diff']:+.2f} points, 95% CI "
              f"{100 * c['ci95'][0]:+.2f} to {100 * c['ci95'][1]:+.2f}, p = {c['p']:.4f} (image bootstrap).", ""]
    for name in ("abstention_chosen", "abstention_greedy"):
        ab = rep[name]
        L += [f"## {name.replace('_', ' ')} (errors case-folded)", "",
              "| Coverage | Risk % | Wrong real drug, % of all images | Wrong real drug among accepted % |", "|---|---|---|---|"]
        for cov in COVERAGES:
            x = ab[f"{cov:.1f}"]
            L.append(f"| {P(cov)} | {P(x['risk'])} | {P(x['wrong_real_drug_rate_all_images'])} | {P(x['wrong_real_drug_among_accepted'])} |")
        L += ["", f"AURC {P(ab['aurc'])}% (oracle {P(ab['oracle_aurc'])}%)."]
        for t in (0.05, 0.10):
            x = ab[f"label_free@{t}"]
            L.append(f"Label-free threshold, {P(t)}% target: coverage {P(x['coverage'])}%, realised risk {P(x['risk'])}%, "
                     f"wrong real drug among accepted {P(x['wrong_real_drug_among_accepted'])}%.")
        L.append("")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
