"""
EXP-AN1 (pre-registered in research/04_experiment_registry.md): error breakdowns of the two final systems on the
IAM Aachen test set, from saved predictions only (no model is run, nothing is chosen). Refuses to overwrite output.

    python research/scripts/error_breakdown.py --forms data/raw/iam/ascii/forms.txt \
        --lines_txt data/raw/iam/ascii/lines.txt --out research/results/EXP-AN1
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

SYSTEMS = {"B1": "research/results/EXP-DEC1-T/predictions_test_final_system.tsv",
           "B3": "research/results/EXP-B3-T/predictions_test_b3_ensemble_lm.tsv"}
EXPECTED_CER = {"B1": 0.0453, "B3": 0.0418}  # reported values, 2 decimals in %


def read_tsv(p):
    rows = Path(p).read_text(encoding="utf-8").splitlines()[1:]
    return {r.split("\t")[0]: (r.split("\t")[1], r.split("\t")[2] if len(r.split("\t")) > 2 else "") for r in rows}


def align(ref, hyp):
    """Levenshtein alignment; returns (distance, list of (ref_char|None, hyp_char|None)) for edits only."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append((ref[i - 1], None))
            i -= 1
        else:
            ops.append((None, hyp[j - 1]))
            j -= 1
    return D[n][m], ops


def pooled(lines, idx):
    e = sum(lines[i]["d"] for i in idx)
    n = sum(lines[i]["n"] for i in idx)
    return e / n if n else 0.0


def paired_boot(a, b, ids, writer, n=10000, seed=0):
    by_w = collections.defaultdict(list)
    for k in ids:
        by_w[writer(k)].append(k)
    ws = sorted(by_w)
    agg = {w: (sum(a[k]["d"] for k in by_w[w]), sum(b[k]["d"] for k in by_w[w]), sum(a[k]["n"] for k in by_w[w])) for w in ws}
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        ea = eb = nn = 0
        for _ in ws:
            x = agg[ws[rng.randrange(len(ws))]]
            ea, eb, nn = ea + x[0], eb + x[1], nn + x[2]
        diffs.append((eb - ea) / nn)
    diffs.sort()
    ea, eb, nn = (sum(x[i] for x in agg.values()) for i in range(3))
    p = 2 * min(sum(d >= 0 for d in diffs), sum(d <= 0 for d in diffs)) / n
    return {"delta": (eb - ea) / nn, "ci95": [diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]], "p": min(p, 1.0),
            "writers_better": sum(agg[w][1] < agg[w][0] for w in ws), "writers": len(ws)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", required=True)
    ap.add_argument("--lines_txt", required=True)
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
    seg = {}
    for raw in Path(a.lines_txt).read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            seg[p[0]] = p[1]

    data = {}
    for s, path in SYSTEMS.items():
        t = read_tsv(path)
        lines = {}
        for k, (ref, hyp) in t.items():
            d, ops = align(ref, hyp)
            lines[k] = {"ref": ref, "hyp": hyp, "d": d, "n": len(ref), "ops": ops}
        data[s] = lines
    ids = sorted(data["B1"])
    if sorted(data["B3"]) != ids or any(data["B1"][k]["ref"] != data["B3"][k]["ref"] for k in ids):
        sys.exit("the two prediction files do not cover the same lines with the same references")
    rep = {"lines": len(ids), "writers": len({writer(k) for k in ids})}

    # overall, reproduction check
    rep["overall"] = {s: pooled(data[s], ids) for s in SYSTEMS}
    for s in SYSTEMS:
        if abs(round(100 * rep["overall"][s], 2) - 100 * EXPECTED_CER[s]) > 0.005:
            sys.exit(f"{s}: CER {rep['overall'][s]} does not reproduce the reported {EXPECTED_CER[s]}")

    # per writer
    ws = sorted({writer(k) for k in ids})
    per_w = {s: {w: pooled(data[s], [k for k in ids if writer(k) == w]) for w in ws} for s in SYSTEMS}
    def q(v):
        v = sorted(v)
        return {f"q{int(p * 100)}": v[min(int(p * len(v)), len(v) - 1)] for p in (0.1, 0.25, 0.5, 0.75, 0.9)} | {"max": v[-1], "min": v[0]}
    rep["per_writer"] = {s: q(per_w[s].values()) for s in SYSTEMS}
    rep["per_writer_share_of_errors_top10pct"] = {}
    for s in SYSTEMS:
        err_w = sorted(((sum(data[s][k]["d"] for k in ids if writer(k) == w), w) for w in ws), reverse=True)
        top = err_w[: max(1, len(ws) // 10)]
        rep["per_writer_share_of_errors_top10pct"][s] = sum(e for e, _ in top) / sum(e for e, _ in err_w)

    # length tertiles (reference characters)
    lens = sorted(data["B1"][k]["n"] for k in ids)
    c1, c2 = lens[len(lens) // 3], lens[2 * len(lens) // 3]
    groups = {"short": [k for k in ids if data["B1"][k]["n"] < c1],
              "medium": [k for k in ids if c1 <= data["B1"][k]["n"] < c2],
              "long": [k for k in ids if data["B1"][k]["n"] >= c2]}
    rep["length_cuts"] = [c1, c2]
    rep["by_length"] = {g: {"lines": len(v), **{s: pooled(data[s], v) for s in SYSTEMS},
                            "b3_minus_b1": paired_boot(data["B1"], data["B3"], v, writer)} for g, v in groups.items()}
    rep["overall_paired"] = paired_boot(data["B1"], data["B3"], ids, writer)

    # segmentation flag
    sg = {f: [k for k in ids if seg.get(k) == f] for f in ("ok", "err")}
    rep["by_segmentation"] = {f: {"lines": len(v), **{s: pooled(data[s], v) for s in SYSTEMS}} for f, v in sg.items()}

    # confusions
    rep["edits"] = {}
    conf = {}
    freq = collections.Counter(c for k in ids for c in data["B1"][k]["ref"])
    top_chars = [c for c, _ in freq.most_common(20)]
    for s in SYSTEMS:
        sub, dele, ins = collections.Counter(), collections.Counter(), collections.Counter()
        for k in ids:
            for r, h in data[s][k]["ops"]:
                if r is not None and h is not None:
                    sub[(r, h)] += 1
                elif r is not None:
                    dele[r] += 1
                else:
                    ins[h] += 1
        rep["edits"][s] = {"substitutions": sum(sub.values()), "deletions": sum(dele.values()), "insertions": sum(ins.values()),
                           "top_substitutions": [[r, h, c] for (r, h), c in sub.most_common(15)],
                           "top_deletions": dele.most_common(8), "top_insertions": ins.most_common(8)}
        conf[s] = {r: {h: sub[(r, h)] for h in top_chars} | {"<del>": dele[r]} for r in top_chars}
    rep["confusion_chars"] = top_chars
    rep["confusion_ref_counts"] = {c: freq[c] for c in top_chars}

    # qualitative picks by B3 line CER (lines of at least 20 characters)
    cand = sorted((data["B3"][k]["d"] / data["B3"][k]["n"], k) for k in ids if data["B3"][k]["n"] >= 20)
    picks = {"best_nonzero_b1_error": None}
    zero_b3 = [k for c, k in cand if c == 0 and data["B1"][k]["d"] > 0]
    picks["b3_correct_b1_wrong"] = zero_b3[:3]
    picks["median"] = [cand[len(cand) // 2][1]]
    picks["worst"] = [k for _, k in cand[-3:]]
    picks.pop("best_nonzero_b1_error")
    rep["qualitative"] = {g: [{"id": k, "ref": data["B1"][k]["ref"], "B1": data["B1"][k]["hyp"], "B3": data["B3"][k]["hyp"],
                               "cer_B1": data["B1"][k]["d"] / data["B1"][k]["n"], "cer_B3": data["B3"][k]["d"] / data["B3"][k]["n"]}
                              for k in v] for g, v in picks.items()}

    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "confusion.json").write_text(json.dumps(conf, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "per_writer_cer.dat", "w", encoding="utf-8") as f:
        f.write("writer b1 b3\n")
        for w in ws:
            f.write(f"{w} {100 * per_w['B1'][w]:.3f} {100 * per_w['B3'][w]:.3f}\n")
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-AN1: error breakdowns of the final systems, IAM Aachen test", "",
         f"{rep['lines']} lines, {rep['writers']} writers. Overall CER: B1 {P(rep['overall']['B1'])}%, B3 {P(rep['overall']['B3'])}% "
         f"(reproduces the reported values).", "", "## Per-writer CER (%)", "", "| System | min | q10 | q25 | median | q75 | q90 | max | errors from worst 10% of writers |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        r = rep["per_writer"][s]
        L.append(f"| {s} | {P(r['min'])} | {P(r['q10'])} | {P(r['q25'])} | {P(r['q50'])} | {P(r['q75'])} | {P(r['q90'])} | {P(r['max'])} | "
                 f"{P(rep['per_writer_share_of_errors_top10pct'][s])}% |")
    L += ["", f"## By reference length (cuts at {c1} and {c2} characters)", "",
          "| Length | Lines | B1 CER % | B3 CER % | B3 - B1 (points) | 95% CI | p | writers better |", "|---|---|---|---|---|---|---|---|"]
    for g, r in list(rep["by_length"].items()) + [("all", {"lines": len(ids), **rep["overall"], "b3_minus_b1": rep["overall_paired"]})]:
        b = r["b3_minus_b1"]
        L.append(f"| {g} | {r['lines']} | {P(r['B1'])} | {P(r['B3'])} | {100 * b['delta']:+.2f} | [{100 * b['ci95'][0]:+.2f}, {100 * b['ci95'][1]:+.2f}] | "
                 f"{b['p']:.4f} | {b['writers_better']}/{b['writers']} |")
    L += ["", "## By IAM segmentation flag", "", "| Flag | Lines | B1 CER % | B3 CER % |", "|---|---|---|---|"]
    for f, r in rep["by_segmentation"].items():
        L.append(f"| {f} | {r['lines']} | {P(r['B1'])} | {P(r['B3'])} |")
    L += ["", "## Edit operations", "", "| System | Substitutions | Deletions | Insertions | Top substitutions (ref->hyp: count) |", "|---|---|---|---|---|"]
    for s in SYSTEMS:
        e = rep["edits"][s]
        L.append(f"| {s} | {e['substitutions']} | {e['deletions']} | {e['insertions']} | "
                 + ", ".join(f"{r!r}->{h!r}: {c}" for r, h, c in e["top_substitutions"][:8]) + " |")
    L += ["", "## Qualitative picks (B3 line CER, lines of 20+ characters)", ""]
    for g, v in rep["qualitative"].items():
        for x in v:
            L += [f"- {g} `{x['id']}` (B1 {P(x['cer_B1'])}%, B3 {P(x['cer_B3'])}%)", f"  - ref: {x['ref']}", f"  - B1:  {x['B1']}", f"  - B3:  {x['B3']}"]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
