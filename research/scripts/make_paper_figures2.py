"""
EXP-FIG2: figure data for the journal version, from recorded results and cached outputs only (no model is run,
nothing is chosen). Writes pgfplots .dat files to paper/ieee/figures/ and copies to research/results/EXP-FIG2/.
  test_reliability.dat : word reliability on TEST, raw vs paper calibrator, pooled over 3 seeds (EXP-C003-T fits)
  test_risk_cov.dat    : word risk vs coverage on TEST, mean of 3 seeds (B1 W-prod, B3 W-charmin)
  length_cer.dat       : CER by reference-length tertile, final systems (EXP-AN1)
  confusion_b1.dat, confusion_b3.dat : substitution/deletion rates over the 20 most frequent characters (EXP-AN1)
  decode_ablation.dat  : validation CER by decoding stage (EXP-AB1)
  b3_val_curve.dat     : B3 validation CER per evaluation, mean of 3 seeds (runs/EXP-B3-S*/metrics.jsonl)
    PYTHONPATH=src python research/scripts/make_paper_figures2.py
"""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_test as CT  # noqa: E402
from rxpipeline.eval import confidence as C  # noqa: E402

OUT, RES = Path("paper/ieee/figures"), Path("research/results/EXP-FIG2")


def write(name, header, rows):
    text = header + "\n" + "\n".join(" ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) for r in rows) + "\n"
    for d in (OUT, RES):
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text, encoding="utf-8")


def main():
    summ = {}
    c3 = json.loads(Path("research/results/EXP-C003-T/report.json").read_text())["per_run"]
    bins, covs = 10, [round(0.05 * k, 2) for k in range(1, 21)]
    rel = {}
    rc = {}
    for m, rids in CT.MODELS.items():
        acc = {k: [[0, 0.0, 0.0] for _ in range(bins)] for k in ("raw", "cal")}
        curves = []
        for rid in rids:
            test = CT.decode(CT.load(f"{rid}_test"), True)
            raw, ok = CT.flat(CT.word_scores(test, 1.0), test)
            f = c3[m][rid]
            cal = CT.flat(CT.word_scores(test, f["T_word"]), test)[0] if CT.PAPER_CAL[m] == "temperature" else C.apply_platt(raw, f["platt_word"])
            for key, sc in (("raw", raw), ("cal", cal)):
                for p, y in zip(sc, ok):
                    b = min(int(p * bins), bins - 1)
                    acc[key][b][0] += 1
                    acc[key][b][1] += p
                    acc[key][b][2] += float(y)
            rank = raw if m == "B1" else CT.flat(CT.word_scores(test, 1.0, "min"), test)[0]
            order = sorted(range(len(rank)), key=lambda i: -rank[i])
            err = [0 if ok[i] else 1 for i in order]
            curves.append([100 * sum(err[: max(1, int(round(c * len(err))))]) / max(1, int(round(c * len(err)))) for c in covs])
            print(m, rid, "done", file=sys.stderr, flush=True)
        rel[m] = acc
        rc[m] = [st.mean(v) for v in zip(*curves)]
    rows = []
    for b in range(bins):
        row = [round((b + 0.5) / bins, 3)]
        for m in CT.MODELS:
            for key in ("raw", "cal"):
                n, sc, sk = rel[m][key][b]
                row += [round(sc / n, 4) if n else "nan", round(sk / n, 4) if n else "nan"]
        rows.append(row)
    write("test_reliability.dat", "bin b1raw_conf b1raw_acc b1cal_conf b1cal_acc b3raw_conf b3raw_acc b3cal_conf b3cal_acc", rows)
    write("test_risk_cov.dat", "coverage b1 b3", [[c, round(a, 4), round(b, 4)] for c, a, b in zip(covs, rc["B1"], rc["B3"])])
    summ["risk_at_full_coverage"] = {m: rc[m][-1] for m in rc}

    an = json.loads(Path("research/results/EXP-AN1/report.json").read_text(encoding="utf-8"))
    write("length_cer.dat", "group idx b1 b3", [[g, i, round(100 * an["by_length"][g]["B1"], 3), round(100 * an["by_length"][g]["B3"], 3)]
                                                  for i, g in enumerate(("short", "medium", "long"))])
    conf = json.loads(Path("research/results/EXP-AN1/confusion.json").read_text(encoding="utf-8"))
    chars, cnt = an["confusion_chars"], an["confusion_ref_counts"]
    label = lambda c: "sp" if c == " " else c  # noqa: E731
    for m in ("B1", "B3"):
        rows = []
        for i, r in enumerate(chars):
            for j, h in enumerate(chars + ["<del>"]):
                v = 0.0 if h == r else 1000 * conf[m][r][h] / cnt[r]   # per 1,000 reference occurrences
                rows.append([j, i, round(v, 3)])
        write(f"confusion_{m.lower()}.dat", "x y rate", rows)
    summ["confusion_labels"] = [label(c) for c in chars] + ["del"]

    ab = json.loads(Path("research/results/EXP-AB1/report.json").read_text())
    stages = [("single_greedy", True), ("single_beam_lm", True), ("ensemble_greedy", False), ("ensemble_beam_lm", False)]
    write("decode_ablation.dat", "stage idx b1 b3",
          [[s, i, *(round(100 * (st.mean(x["cer"] for x in ab[m][s]) if many else ab[m][s]["cer"]), 3) for m in ("B1", "B3"))]
           for i, (s, many) in enumerate(stages)])

    per = []
    for k in (1, 2, 3):
        d = {}
        for line in Path(f"runs/EXP-B3-S{k}/metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "val_cer" in r:
                d[r["iter"]] = r["val_cer"]
        per.append(d)
    its = sorted(set.intersection(*(set(d) for d in per)))
    write("b3_val_curve.dat", "iter cer", [[i, round(100 * st.mean(d[i] for d in per), 4)] for i in its])
    summ["b3_curve_points"] = len(its)
    (RES / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
