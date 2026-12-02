"""CER of a predictions TSV split by IAM's own segmentation flag (ok / err) for each line (EXP-B1-001-A2).

    python -I research/scripts/error_by_segmentation.py --predictions runs/EXP-B1-001/predictions_val.tsv \
        --lines_txt data/raw/iam/ascii/lines.txt --out research/results/EXP-B1-001-A2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_analysis import align  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--lines_txt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    status = {}
    for raw in Path(a.lines_txt).read_text(encoding="utf-8").splitlines():
        if not raw.startswith("#") and raw.strip():
            p = raw.split(" ", 2)
            status[p[0]] = p[1]
    stats = {}
    worst = []
    for line in Path(a.predictions).read_text(encoding="utf-8").splitlines()[1:]:
        i, r, h = line.split("\t")
        e = sum(op != "M" for op, _, _ in align(r, h))
        s = stats.setdefault(status[i], {"lines": 0, "edits": 0, "chars": 0, "exact": 0, "ge5": 0, "len_diff_ge8": 0})
        s["lines"] += 1; s["edits"] += e; s["chars"] += len(r); s["exact"] += e == 0; s["ge5"] += e >= 5
        s["len_diff_ge8"] += abs(len(h) - len(r)) >= 8
        worst.append((e, i, status[i]))
    worst.sort(reverse=True)
    top = worst[:40]
    rep = {k: {**v, "cer": round(v["edits"] / v["chars"], 4), "line_accuracy": round(v["exact"] / v["lines"], 4)}
           for k, v in stats.items()}
    rep["share_of_all_edits_from_err_lines"] = round(stats["err"]["edits"] / sum(v["edits"] for v in stats.values()), 4)
    rep["err_lines_among_40_worst"] = sum(s == "err" for _, _, s in top)
    rep["err_lines_among_100_worst"] = sum(s == "err" for _, _, s in worst[:100])
    (out / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
