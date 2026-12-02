"""
Error analysis of a run's predictions (reads a predictions TSV: id, reference, prediction).

Reports edit-type counts, confusions, errors by line length and by writer, a writer-clustered
bootstrap interval, and how much of the error is only case, spacing or punctuation.
Standard library only. Refuses to overwrite an existing output directory.

    python -I research/scripts/error_analysis.py --predictions runs/EXP-B1-001/predictions_val.tsv \
        --forms data/raw/iam/ascii/forms.txt --out research/results/EXP-B1-001-A1
"""

import argparse
import collections
import json
import random
import statistics
import string
from pathlib import Path


def align(ref, hyp):
    """Levenshtein alignment; returns list of (op, ref_char, hyp_char), op in M/S/I/D."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("M" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def edits(a, b):
    return sum(op != "M" for op, _, _ in align(a, b))


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    rows = []
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()[1:]:
        i, r, h = line.split("\t")
        rows.append((i, r, h))
    form_writer = {}
    for raw in Path(args.forms).read_text(encoding="utf-8").splitlines():
        if not raw.startswith("#") and raw.strip():
            p = raw.split()
            form_writer[p[0]] = p[1]

    ref_chars = sum(len(r) for _, r, _ in rows)
    counts = collections.Counter()
    confusions, deletions, insertions = collections.Counter(), collections.Counter(), collections.Counter()
    per_line = []
    for i, r, h in rows:
        ops = align(r, h)
        e = sum(op != "M" for op, _, _ in ops)
        per_line.append((i, r, h, e))
        for op, a, b in ops:
            counts[op] += 1
            if op == "S":
                confusions[(a, b)] += 1
            elif op == "D":
                deletions[a] += 1
            elif op == "I":
                insertions[b] += 1
    total_edits = counts["S"] + counts["I"] + counts["D"]

    # which kinds of characters the errors involve
    def kind(c):
        return "space" if c == " " else "punctuation" if c in string.punctuation else "digit" if c.isdigit() else \
            "upper" if c.isupper() else "lower"
    kinds = collections.Counter()
    for (a, b), n in confusions.items():
        kinds["case_only_substitution" if a.lower() == b.lower() else f"sub:{kind(a)}"] += n
    for c, n in deletions.items():
        kinds[f"del:{kind(c)}"] += n
    for c, n in insertions.items():
        kinds[f"ins:{kind(c)}"] += n

    def corpus_cer(pairs, norm):
        e = sum(edits(norm(r), norm(h)) for r, h in pairs)
        return e / max(sum(len(norm(r)) for r, _ in pairs), 1)
    pairs = [(r, h) for _, r, h in rows]
    variants = {
        "as_is": corpus_cer(pairs, lambda s: s),
        "ignore_case": corpus_cer(pairs, str.lower),
        "ignore_spaces": corpus_cer(pairs, lambda s: s.replace(" ", "")),
        "ignore_case_and_spaces": corpus_cer(pairs, lambda s: s.lower().replace(" ", "")),
        "letters_only_case_folded": corpus_cer(pairs, lambda s: "".join(c for c in s.lower() if c.isalpha())),
    }

    # by reference length
    buckets = collections.defaultdict(lambda: [0, 0, 0])
    for _, r, h, e in per_line:
        b = "<=20" if len(r) <= 20 else "21-35" if len(r) <= 35 else "36-50" if len(r) <= 50 else ">50"
        buckets[b][0] += 1; buckets[b][1] += e; buckets[b][2] += len(r)
    by_length = {b: {"lines": v[0], "cer": round(v[1] / v[2], 4)} for b, v in buckets.items()}

    # by writer, plus clustered bootstrap over writers
    writer_stats = collections.defaultdict(lambda: [0, 0, 0])
    for i, r, h, e in per_line:
        w = form_writer[i.rsplit("-", 1)[0]]
        writer_stats[w][0] += 1; writer_stats[w][1] += e; writer_stats[w][2] += len(r)
    wcer = {w: v[1] / v[2] for w, v in writer_stats.items()}
    rng = random.Random(0)
    writers = list(writer_stats)
    boots = []
    for _ in range(args.bootstrap):
        sample = [writer_stats[rng.choice(writers)] for _ in writers]
        boots.append(sum(s[1] for s in sample) / sum(s[2] for s in sample))
    worst = sorted(wcer.items(), key=lambda kv: -kv[1])[:5]

    # words
    word_err = collections.Counter()
    ref_words = hyp_wrong = 0
    for _, r, h, _e in per_line:
        rw, hw = r.split(), h.split()
        ref_words += len(rw)
        for a, b in zip(rw, hw) if len(rw) == len(hw) else []:
            if a != b:
                word_err[(a, b)] += 1
                hyp_wrong += 1

    line_acc = sum(e == 0 for *_, e in per_line) / len(per_line)
    report = {
        "lines": len(rows), "reference_chars": ref_chars, "edits": total_edits,
        "cer": round(total_edits / ref_chars, 4),
        "edit_types": {k: counts[k] for k in "SID"}, "edit_type_share": {k: round(counts[k] / total_edits, 3) for k in "SID"},
        "line_accuracy": round(line_acc, 4),
        "lines_with_1_edit": sum(e == 1 for *_, e in per_line), "lines_with_2_edits": sum(e == 2 for *_, e in per_line),
        "lines_with_5_or_more_edits": sum(e >= 5 for *_, e in per_line),
        "cer_variants_after_normalising": {k: round(v, 4) for k, v in variants.items()},
        "error_kinds": {k: v for k, v in kinds.most_common()},
        "top_substitutions": [{"ref": a, "hyp": b, "count": n} for (a, b), n in confusions.most_common(15)],
        "top_deletions": [{"char": c, "count": n} for c, n in deletions.most_common(8)],
        "top_insertions": [{"char": c, "count": n} for c, n in insertions.most_common(8)],
        "cer_by_reference_length": by_length,
        "writers": len(writers),
        "writer_cer": {"min": round(min(wcer.values()), 4), "median": round(statistics.median(wcer.values()), 4),
                       "max": round(max(wcer.values()), 4), "worst_5": [(w, round(c, 4)) for w, c in worst]},
        "cer_95pct_interval_over_writers": [round(percentile(boots, 0.025), 4), round(percentile(boots, 0.975), 4)],
        "most_common_word_errors_same_word_count": [{"ref": a, "hyp": b, "count": n} for (a, b), n in word_err.most_common(15)],
        "worst_lines": [{"id": i, "ref": r, "hyp": h, "edits": e} for i, r, h, e in sorted(per_line, key=lambda x: -x[3])[:8]],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
