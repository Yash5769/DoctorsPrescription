"""
EXP-M001: one complete metric table for every finished IAM run, from saved validation predictions,
plus paired, writer-clustered significance tests between configurations.

Reads only runs/<ID>/predictions_val.tsv (written from each run's best checkpoint) and IAM forms.txt.
Never reads test predictions. Standard library only. Refuses to overwrite its output directory.

Metrics per run (all micro-averaged over the split):
  cer, wer                 edit distance / reference length (characters; whitespace-split words)
  cer_casefold             CER after lower-casing both sides (protocol: report for drug names later)
  cer_nopunct              CER after removing punctuation and collapsing spaces (diagnostic only)
  line_acc                 share of lines predicted exactly
  word_acc                 share of reference words matched in the word-level alignment
  cer_ci95                 95% interval, bootstrap over writers (2,000 resamples, seed 0)

Configuration comparisons (paired over the same validation lines):
  For configurations A and B, per writer w: E_A(w), E_B(w) = character edits summed over the
  configuration's seeds, N(w) = reference characters x seeds. Statistic: CER_B - CER_A.
  Bootstrap over writers (10,000 resamples, seed 0) gives a 95% interval and a two-sided p-value
  (2 x the smaller tail share of resampled differences on either side of 0).

    python -I research/scripts/full_metrics.py --runs runs --forms data/raw/iam/ascii/forms.txt \
        --out research/results/EXP-M001
"""

import argparse
import collections
import json
import random
import string
import sys
from pathlib import Path

CONFIGS = {  # name: (description, run IDs); seeds of one configuration are pooled in comparisons
    "B1 control (100 ep)": ["EXP-B1-001", "EXP-B1-002", "EXP-B1-003"],
    "B1 + strong aug (100 ep)": ["EXP-B1-A1-S1", "EXP-B1-A1-S2", "EXP-B1-A1-S3"],
    "B1 + strong aug, 240 ep": ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"],
    "aug + stretch (seed 1)": ["EXP-B1-P1-STRETCH-S1"],
    "aug + median (seed 1)": ["EXP-B1-P1-MEDIAN-S1"],
    "aug + binarize (seed 1)": ["EXP-B1-P1-BINARIZE-S1"],
    "aug + deskew (seed 1)": ["EXP-B1-P1-DESKEW-S1"],
    "aug seed 1 (pre-screen control)": ["EXP-B1-A1-S1"],
}
COMPARISONS = [  # (A, B): is B different from A?
    ("B1 control (100 ep)", "B1 + strong aug (100 ep)"),
    ("B1 + strong aug (100 ep)", "B1 + strong aug, 240 ep"),
    ("B1 control (100 ep)", "B1 + strong aug, 240 ep"),
    ("aug seed 1 (pre-screen control)", "aug + stretch (seed 1)"),
    ("aug seed 1 (pre-screen control)", "aug + median (seed 1)"),
    ("aug seed 1 (pre-screen control)", "aug + binarize (seed 1)"),
    ("aug seed 1 (pre-screen control)", "aug + deskew (seed 1)"),
]


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_matches(ref_w, hyp_w):
    """Number of reference words matched (M operations) in a minimum-edit word alignment."""
    n, m = len(ref_w), len(hyp_w)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref_w[i - 1] != hyp_w[j - 1]))
    i, j, hits = n, m, 0
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (ref_w[i - 1] != hyp_w[j - 1]):
            hits += ref_w[i - 1] == hyp_w[j - 1]
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return hits


_PUNCT = str.maketrans("", "", string.punctuation)


def nopunct(s):
    return " ".join(s.translate(_PUNCT).split())


def read_preds(path):
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    out = {}
    for r in rows:
        i, ref, hyp = (r.split("\t") + ["", ""])[:3]
        out[i] = (ref, hyp)
    return out


def line_stats(ref, hyp):
    rw, hw = ref.split(), hyp.split()
    return {
        "ce": lev(ref, hyp), "cn": len(ref),
        "we": lev(rw, hw), "wn": len(rw),
        "cfe": lev(ref.lower(), hyp.lower()),
        "npe": lev(nopunct(ref), nopunct(hyp)), "npn": len(nopunct(ref)),
        "exact": ref == hyp, "wm": word_matches(rw, hw),
    }


def ci_writers(per_writer, rng, n=2000):
    ws = list(per_writer)
    vals = []
    for _ in range(n):
        e = c = 0
        for w in (rng.choice(ws) for _ in ws):
            e += per_writer[w][0]
            c += per_writer[w][1]
        vals.append(e / c)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")

    form_writer = {}
    for raw in Path(a.forms).read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            form_writer[p[0]] = p[1]

    def writer(line_id):
        return form_writer["-".join(line_id.split("-")[:2])]

    run_ids = sorted({r for ids in CONFIGS.values() for r in ids})
    stats, line_sets, summaries = {}, {}, {}
    for rid in run_ids:
        preds = read_preds(Path(a.runs) / rid / "predictions_val.tsv")
        line_sets[rid] = set(preds)
        stats[rid] = {i: line_stats(*preds[i]) for i in preds}
        s = json.loads((Path(a.runs) / rid / "summary.json").read_text())
        summaries[rid] = s
    common = set.intersection(*line_sets.values())
    if any(ls != common for ls in line_sets.values()):
        sys.exit("runs do not share the same validation lines")

    rng = random.Random(0)
    per_run = {}
    for rid in run_ids:
        st = stats[rid]
        tot = collections.Counter()
        pw = collections.defaultdict(lambda: [0, 0])
        for i, x in st.items():
            for k in ("ce", "cn", "we", "wn", "cfe", "npe", "npn", "wm"):
                tot[k] += x[k]
            tot["exact"] += x["exact"]
            pw[writer(i)][0] += x["ce"]
            pw[writer(i)][1] += x["cn"]
        lo, hi = ci_writers(pw, rng)
        logged = summaries[rid]["final_best_checkpoint_metrics"]["cer"]
        per_run[rid] = {
            "lines": len(st), "writers": len(pw),
            "cer": tot["ce"] / tot["cn"], "wer": tot["we"] / tot["wn"],
            "cer_casefold": tot["cfe"] / tot["cn"], "cer_nopunct": tot["npe"] / tot["npn"],
            "line_acc": tot["exact"] / len(st), "word_acc": tot["wm"] / tot["wn"],
            "cer_ci95": [lo, hi], "logged_cer": logged,
            "matches_logged": abs(logged - tot["ce"] / tot["cn"]) < 1e-9,
            "best_epoch_of": summaries[rid].get("epochs"),
        }

    def mean_sd(v):
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
        return m, sd

    per_config = {}
    for name, ids in CONFIGS.items():
        per_config[name] = {k: mean_sd([per_run[r][k] for r in ids])
                            for k in ("cer", "wer", "cer_casefold", "cer_nopunct", "line_acc", "word_acc")}
        per_config[name]["runs"] = ids

    def pooled_writer_edits(ids):
        pw = collections.defaultdict(lambda: [0, 0])
        for r in ids:
            for i, x in stats[r].items():
                pw[writer(i)][0] += x["ce"]
                pw[writer(i)][1] += x["cn"]
        return pw

    comps = []
    brng = random.Random(0)
    for A, B in COMPARISONS:
        pa, pb = pooled_writer_edits(CONFIGS[A]), pooled_writer_edits(CONFIGS[B])
        ws = sorted(pa)
        obs = sum(pb[w][0] for w in ws) / sum(pb[w][1] for w in ws) - \
            sum(pa[w][0] for w in ws) / sum(pa[w][1] for w in ws)
        diffs = []
        for _ in range(10000):
            s = [brng.choice(ws) for _ in ws]
            diffs.append(sum(pb[w][0] for w in s) / sum(pb[w][1] for w in s)
                         - sum(pa[w][0] for w in s) / sum(pa[w][1] for w in s))
        diffs.sort()
        p = 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / len(diffs)
        better = sum(1 for w in ws if pb[w][0] / pb[w][1] < pa[w][0] / pa[w][1])
        comps.append({"A": A, "B": B, "cer_diff_B_minus_A": obs,
                      "ci95": [diffs[249], diffs[9749]], "p_two_sided": min(p, 1.0),
                      "writers_B_better": better, "writers": len(ws)})

    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(
        {"per_run": per_run, "per_config": per_config, "comparisons": comps}, indent=2))

    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-M001: full validation metrics (IAM Aachen validation, 976 lines, 56 writers)", "",
         "## Per configuration (mean ± SD over seeds; %)", "",
         "| Configuration | Seeds | CER | WER | CER case-folded | CER no punct. | Line acc. | Word acc. |",
         "|---|---|---|---|---|---|---|---|"]
    for name, c in per_config.items():
        f = lambda k: f"{pct(c[k][0])} ± {pct(c[k][1])}" if len(c['runs']) > 1 else pct(c[k][0])  # noqa: E731
        L.append(f"| {name} | {len(c['runs'])} | {f('cer')} | {f('wer')} | {f('cer_casefold')} | "
                 f"{f('cer_nopunct')} | {f('line_acc')} | {f('word_acc')} |")
    L += ["", "## Per run (%)", "", "| Run | CER | 95% CI (writers) | WER | Line acc. | Matches logged CER |",
          "|---|---|---|---|---|---|"]
    for rid, r in per_run.items():
        L.append(f"| {rid} | {pct(r['cer'])} | {pct(r['cer_ci95'][0])}–{pct(r['cer_ci95'][1])} | "
                 f"{pct(r['wer'])} | {pct(r['line_acc'])} | {'yes' if r['matches_logged'] else 'NO'} |")
    L += ["", "## Paired comparisons (CER points, B minus A; negative = B better)", "",
          "| A | B | Difference | 95% CI | p | Writers where B better |", "|---|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {c['A']} | {c['B']} | {100 * c['cer_diff_B_minus_A']:+.3f} | "
                 f"{100 * c['ci95'][0]:+.3f} to {100 * c['ci95'][1]:+.3f} | {c['p_two_sided']:.4f} | "
                 f"{c['writers_B_better']}/{c['writers']} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
