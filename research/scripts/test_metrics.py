"""
EXP-B1-L1-T analysis: full metrics on the IAM Aachen TEST predictions of the final B1 configuration
(EXP-B1-L1-S1..S3) and the earlier control (EXP-B1-001), with the same definitions as
full_metrics.py (EXP-M001). Reads existing predictions_test_*.tsv files only; runs no model.
Refuses to overwrite its output directory.

    python -I research/scripts/test_metrics.py --runs runs --forms data/raw/iam/ascii/forms.txt \
        --out research/results/EXP-B1-L1-T
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_metrics import ci_writers, line_stats, read_preds  # noqa: E402

FINAL = ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"]
CONTROL = ["EXP-B1-001"]


def one_file(run_dir):
    files = sorted(run_dir.glob("predictions_test_*.tsv"))
    if len(files) != 1:
        sys.exit(f"{run_dir}: expected exactly one test prediction file, found {len(files)}")
    return files[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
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

    stats, files = {}, {}
    for rid in FINAL + CONTROL:
        f = one_file(Path(a.runs) / rid)
        files[rid] = f.name
        p = read_preds(f)
        stats[rid] = {i: line_stats(*p[i]) for i in p}
    if len({frozenset(s) for s in stats.values()}) != 1:
        sys.exit("test prediction files do not cover the same lines")

    rng = random.Random(0)
    per_run = {}
    for rid, st in stats.items():
        t = collections.Counter()
        pw = collections.defaultdict(lambda: [0, 0])
        for i, x in st.items():
            for k in ("ce", "cn", "we", "wn", "cfe", "npe", "npn", "wm", "exact"):
                t[k] += x[k]
            pw[writer(i)][0] += x["ce"]
            pw[writer(i)][1] += x["cn"]
        wc = sorted(e / c for e, c in pw.values())
        per_run[rid] = {"file": files[rid], "lines": len(st), "writers": len(pw),
                        "cer": t["ce"] / t["cn"], "wer": t["we"] / t["wn"],
                        "cer_casefold": t["cfe"] / t["cn"], "cer_nopunct": t["npe"] / t["npn"],
                        "line_acc": t["exact"] / len(st), "word_acc": t["wm"] / t["wn"],
                        "cer_ci95": list(ci_writers(pw, rng)),
                        "median_writer_cer": wc[len(wc) // 2], "worst_writer_cer": wc[-1]}

    def pooled(ids):
        pw = collections.defaultdict(lambda: [0, 0])
        for r in ids:
            for i, x in stats[r].items():
                pw[writer(i)][0] += x["ce"]
                pw[writer(i)][1] += x["cn"]
        return pw

    comps = []
    brng = random.Random(0)
    for label, A, B in (("control seed 1 -> final seed 1", CONTROL, ["EXP-B1-L1-S1"]),
                        ("control seed 1 -> final, 3 seeds pooled", CONTROL, FINAL)):
        pa, pb = pooled(A), pooled(B)
        ws = sorted(pa)
        cer = lambda p, s: sum(p[w][0] for w in s) / sum(p[w][1] for w in s)  # noqa: E731
        obs = cer(pb, ws) - cer(pa, ws)
        d = []
        for _ in range(10000):
            s = [brng.choice(ws) for _ in ws]
            d.append(cer(pb, s) - cer(pa, s))
        d.sort()
        p = 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / len(d)
        comps.append({"comparison": label, "diff": obs, "ci95": [d[249], d[9749]], "p": min(p, 1.0),
                      "writers_better": sum(pb[w][0] / pb[w][1] < pa[w][0] / pa[w][1] for w in ws),
                      "writers": len(ws)})

    def ms(k):
        v = [per_run[r][k] for r in FINAL]
        m = sum(v) / len(v)
        return m, (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5

    final = {k: ms(k) for k in ("cer", "wer", "cer_casefold", "cer_nopunct", "line_acc", "word_acc",
                                "median_writer_cer", "worst_writer_cer")}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({"per_run": per_run, "final_mean_sd": final,
                                                 "comparisons": comps}, indent=2))
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-B1-L1-T: IAM Aachen test (2,915 lines, 161 writers)", "",
         "| Run | CER % | 95% CI (writers) | WER % | Case-folded CER % | Line acc. % | Word acc. % | Median / worst writer CER % |",
         "|---|---|---|---|---|---|---|---|"]
    for r, x in per_run.items():
        L.append(f"| {r} | {pct(x['cer'])} | {pct(x['cer_ci95'][0])}–{pct(x['cer_ci95'][1])} | {pct(x['wer'])} | "
                 f"{pct(x['cer_casefold'])} | {pct(x['line_acc'])} | {pct(x['word_acc'])} | "
                 f"{pct(x['median_writer_cer'])} / {pct(x['worst_writer_cer'])} |")
    f = lambda k: f"{pct(final[k][0])} ± {pct(final[k][1])}"  # noqa: E731
    L.append(f"| **Final B1, mean ± SD** | **{f('cer')}** | | {f('wer')} | {f('cer_casefold')} | "
             f"{f('line_acc')} | {f('word_acc')} | {f('median_writer_cer')} / {f('worst_writer_cer')} |")
    L += ["", "| Paired comparison | CER difference (points) | 95% CI | p | Writers improved |", "|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {c['comparison']} | {100 * c['diff']:+.3f} | {100 * c['ci95'][0]:+.3f} to "
                 f"{100 * c['ci95'][1]:+.3f} | {c['p']:.4f} | {c['writers_better']}/{c['writers']} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
