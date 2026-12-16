"""
Figure data for the IEEE paper, from recorded results only (validation split; test never read).
Writes pgfplots .dat files to paper/ieee/figures/ and a copy plus a summary JSON to research/results/EXP-FIG1/.
  1. val_cer_epochs.dat   : mean validation CER per epoch for B1 control (100 ep), +strong aug (100 ep),
                            +strong aug 240 ep (3 seeds each; from runs/<ID>/metrics.jsonl)
  2. risk_cov_word.dat    : word risk vs coverage, W-prod and W-charmin, mean of 3 seeds (EXP-C001 report.json)
     sel_cer_line.dat     : line selective CER vs coverage for L-frame, L-charmin, L-ctc (EXP-C001)
  3. reliability_word.dat : reliability diagram of W-prod on held-out writer halves, raw vs temperature
                            (temperatures as fitted in EXP-C002; model re-run on validation, CPU)
    PYTHONPATH=src python research/scripts/make_paper_figures.py
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_study import collect, word_scores  # noqa: E402

ROOT = Path(".")
OUT = ROOT / "paper/ieee/figures"
RES = ROOT / "research/results/EXP-FIG1"
CONFIGS = {"control": ["EXP-B1-001", "EXP-B1-002", "EXP-B1-003"],
           "aug": ["EXP-B1-A1-S1", "EXP-B1-A1-S2", "EXP-B1-A1-S3"],
           "aug240": ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"]}
FINAL = CONFIGS["aug240"]


def write(name, header, rows):
    text = header + "\n" + "\n".join(" ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) for r in rows) + "\n"
    for d in (OUT, RES):
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text)


def main():
    summary = {}
    # 1. validation CER per epoch
    curves = {}
    for name, ids in CONFIGS.items():
        per = []
        for rid in ids:
            cer = {}
            for line in (ROOT / "runs" / rid / "metrics.jsonl").read_text().splitlines():
                r = json.loads(line)
                if "val_cer" in r:
                    cer[r["epoch"]] = r["val_cer"]       # a resumed epoch, if logged twice, keeps the last value
            per.append(cer)
        epochs = sorted(set.intersection(*(set(c) for c in per)))
        curves[name] = {e: 100 * sum(c[e] for c in per) / len(per) for e in epochs}
    emax = max(max(c) for c in curves.values())
    rows = []
    for e in range(1, emax + 1):
        rows.append([e] + [round(curves[n][e], 4) if e in curves[n] else "nan" for n in CONFIGS])
    write("val_cer_epochs.dat", "epoch control aug aug240", rows)
    summary["val_cer_epochs"] = {n: {"epochs": len(c), "min": min(c.values())} for n, c in curves.items()}

    # 2. risk-coverage (EXP-C001)
    c1 = json.loads((ROOT / "research/results/EXP-C001/report.json").read_text())["per_run"]
    def mean_curve(get):
        pts = [dict((round(c, 2), r) for c, r in get(c1[rid])) for rid in FINAL]
        covs = sorted(set.intersection(*(set(p) for p in pts)))
        return [(c, 100 * sum(p[c] for p in pts) / len(pts)) for c in covs]
    wp = mean_curve(lambda r: r["word"]["W-prod"]["curve"])
    wc = dict(mean_curve(lambda r: r["word"]["W-charmin"]["curve"]))
    write("risk_cov_word.dat", "coverage wprod wcharmin", [[c, round(v, 4), round(wc[c], 4)] for c, v in wp])
    lf = mean_curve(lambda r: r["line"]["L-frame"]["curve_selective_cer"])
    lm = dict(mean_curve(lambda r: r["line"]["L-charmin"]["curve_selective_cer"]))
    lc = dict(mean_curve(lambda r: r["line"]["L-ctc"]["curve_selective_cer"]))
    write("sel_cer_line.dat", "coverage lframe lcharmin lctc",
          [[c, round(v, 4), round(lm[c], 4), round(lc[c], 4)] for c, v in lf])

    # 3. reliability diagram, held-out halves, raw vs fitted temperature (EXP-C002)
    c2 = json.loads((ROOT / "research/results/EXP-C002/report.json").read_text())["per_run"]
    fw = {}
    for raw in (ROOT / "data/raw/iam/ascii/forms.txt").read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            fw[p[0]] = p[1]
    writer = lambda i: fw["-".join(i.split("-")[:2])]  # noqa: E731
    bins = 10
    acc = {k: [[0, 0.0, 0.0] for _ in range(bins)] for k in ("raw", "temp")}   # n, sum conf, sum correct
    device = torch.device("cpu")
    for rid in FINAL:
        lines = collect(ROOT / "runs" / rid, device)
        writers = sorted({writer(l["id"]) for l in lines})
        fold = {w: i % 2 for i, w in enumerate(writers)}
        raw = word_scores(lines, 1.0)
        for case in c2[rid]:
            a, t = case["fit_half"], case["word"]["T"]
            held = [i for i, l in enumerate(lines) if fold[writer(l["id"])] != a]
            temp = word_scores(lines, t)
            for key, sc in (("raw", raw), ("temp", temp)):
                for i in held:
                    for p, ok in zip(sc[i], lines[i]["word_ok"]):
                        b = min(int(p * bins), bins - 1)
                        acc[key][b][0] += 1
                        acc[key][b][1] += p
                        acc[key][b][2] += float(ok)
        print(rid, "done", flush=True)
    rows = []
    for b in range(bins):
        row = [round((b + 0.5) / bins, 3)]
        for key in ("raw", "temp"):
            n, sc, sk = acc[key][b]
            row += [round(sc / n, 4) if n else "nan", round(sk / n, 4) if n else "nan", n]
        rows.append(row)
    write("reliability_word.dat", "bin raw_conf raw_acc raw_n temp_conf temp_acc temp_n", rows)
    tot = {k: sum(r[0] for r in acc[k]) for k in acc}
    ece = {k: sum(abs(r[1] - r[2]) for r in acc[k] if r[0]) / tot[k] for k in acc}
    summary["reliability"] = {"words_pooled": tot, "ece_10bins_pooled": ece}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
