"""
EXP-C002: calibration of the final B1's confidence on IAM Aachen VALIDATION (pre-registered in
research/04_experiment_registry.md). Fits on one fixed half of the writers, reports on the other.
Never reads the test split. Refuses to overwrite its output directory.

    PYTHONPATH=src python research/scripts/calibration_study.py --runs EXP-B1-L1-S1 EXP-B1-L1-S2 EXP-B1-L1-S3 \
        --forms data/raw/iam/ascii/forms.txt --out research/results/EXP-C002
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rxpipeline.eval import confidence as C
from rxpipeline.htr.iam import IamLineDataset, collate, read_ids, read_labels
from rxpipeline.htr.train import build_model, to_model_input
from rxpipeline.preprocessing.vocab import CTCVocab

TEMPS = [math.exp(math.log(0.5) + k * (math.log(5.0) - math.log(0.5)) / 90) for k in range(91)]
RISKS = (0.02, 0.05)


def model_outputs(run_dir, device):
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg, d = ck["config"], ck["config"]["data"]
    vocab = CTCVocab(ck["idx2char"][1:])
    labels = read_labels(d["iam_root"], d["label_source"])
    ids = read_ids(Path(d["splits_dir"]) / d["val_ids"])
    ds = IamLineDataset(d["iam_root"], ids, labels, vocab, ops=d["ops"], height=d["height"],
                        max_width=d["max_width"], cache_dir=d.get("cache_dir"))
    loader = DataLoader(ds, batch_size=cfg["train"]["eval_batch_size"], shuffle=False, collate_fn=collate)
    model = build_model(cfg, vocab.size).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    items = []
    with torch.no_grad():
        for batch in loader:
            out = model(to_model_input(batch["images"].to(device)), batch["widths"])
            lp, lens = out["log_probs"].float().cpu(), out["lengths"].cpu().tolist()
            for b, (lid, ref) in enumerate(zip(batch["ids"], batch["texts"])):
                items.append((lid, ref, lp[: lens[b], b, :].clone()))
    return items, vocab.idx2char


def cache_outputs(rid):
    """B3 (HTR-VT) and any other run: per-line validation log-probs from runs/EXP-DEC-cache/<run>.pt."""
    c = torch.load(Path("runs/EXP-DEC-cache") / f"{rid}.pt", weights_only=False)
    return [(i, r, x.float()) for i, r, x in zip(c["ids"], c["refs"], c["log_probs"])], c["idx2char"]


def collect(run_dir, device, from_cache=False):
    items, idx2char = cache_outputs(run_dir.name) if from_cache else model_outputs(run_dir, device)
    char2idx = {ch: i for i, ch in enumerate(idx2char)}
    lines = []
    for lid, ref, x in items:
        if True:
            ids_ = x.argmax(-1).tolist()
            runs, chars, prev = [], [], None          # frame indices of each emitted character
            for t, i in enumerate(ids_):
                if i != prev and i != 0:
                    runs.append([t])
                    chars.append(idx2char[i])
                elif i == prev and i != 0:
                    runs[-1].append(t)
                prev = i
            hyp = "".join(chars)
            words, cur = [], []                        # character positions of each word
            for k, ch in enumerate(chars):
                if ch == " ":
                    if cur:
                        words.append(cur)
                    cur = []
                else:
                    cur.append(k)
            if cur:
                words.append(cur)
            ok = C.hyp_word_correct(ref.split(), ["".join(chars[k] for k in w) for w in words])
            lines.append({"id": lid, "lp": x, "runs": runs, "words": words, "word_ok": ok, "hyp": hyp,
                          "exact": hyp == ref, "target": [char2idx[c] for c in hyp]})
    return lines


def word_scores(lines, t):
    out = []
    for l in lines:
        m = C.apply_temperature(l["lp"], t).max(-1).values.exp().tolist()
        cc = [max(m[f] for f in r) for r in l["runs"]]
        out.append([math.prod(cc[k] for k in w) for w in l["words"]])
    return out


def line_probs(lines, t):
    lp = [C.apply_temperature(l["lp"], t) for l in lines]
    T = max(x.shape[0] for x in lp)
    V = lp[0].shape[1]
    pad = torch.full((T, len(lp), V), -1e4)
    for i, x in enumerate(lp):
        pad[: x.shape[0], i] = x
    tl = [len(l["target"]) for l in lines]
    tgt = torch.tensor([c for l in lines for c in l["target"]], dtype=torch.long)
    nll = torch.nn.functional.ctc_loss(pad.log_softmax(-1), tgt, torch.tensor([x.shape[0] for x in lp]),
                                       torch.tensor(tl), blank=0, reduction="none", zero_infinity=False)
    return [math.exp(-float(v)) for v in nll]


def flat(per_line, lines, idx):
    return [s for i in idx for s in per_line[i]], [ok for i in idx for ok in lines[i]["word_ok"]]


def summarize(prob, ok):
    err = [1 - float(y) for y in ok]
    return {"ece": C.ece(prob, ok), "brier": C.brier(prob, ok), "log_loss": C.log_loss(prob, ok),
            "aurc": C.aurc(prob, err), "mean_prob": sum(prob) / len(prob), "accuracy": sum(ok) / len(ok)}


def analyse(lines, writer):
    writers = sorted({writer(l["id"]) for l in lines})
    fold = {w: i % 2 for i, w in enumerate(writers)}
    halves = [[i for i, l in enumerate(lines) if fold[writer(l["id"])] == h] for h in (0, 1)]
    ws_by_t = {t: word_scores(lines, t) for t in TEMPS}
    lp_by_t = {t: line_probs(lines, t) for t in TEMPS}
    exact = [l["exact"] for l in lines]
    res = []
    for a in (0, 1):
        A, B = halves[a], halves[1 - a]
        # word level
        t_w = min(TEMPS, key=lambda t: C.log_loss(*flat(ws_by_t[t], lines, A)))
        raw1 = word_scores(lines, 1.0)
        rawA, okA = flat(raw1, lines, A)
        rawB, okB = flat(raw1, lines, B)
        ab = C.fit_platt(rawA, okA)
        cal = {"raw": (rawA, rawB), "temperature": (flat(ws_by_t[t_w], lines, A)[0], flat(ws_by_t[t_w], lines, B)[0]),
               "platt": (C.apply_platt(rawA, ab), C.apply_platt(rawB, ab))}
        word = {"T": t_w, "platt_ab": ab, "held_out": {}, "thresholds": {}}
        errA, errB = [1 - float(y) for y in okA], [1 - float(y) for y in okB]
        for name, (pa, pb) in cal.items():
            word["held_out"][name] = summarize(pb, okB)
            for r in RISKS:
                tau, cov_a = C.threshold_for_risk(pa, errA, r)
                cov_t, risk_t = C.apply_threshold(pb, errB, tau)
                tau_lf, cov_lf = C.label_free_threshold(pb, r)
                cov_l, risk_l = C.apply_threshold(pb, errB, tau_lf)
                word["thresholds"][f"{name}@{r}"] = {"transferred": {"coverage": cov_t, "risk": risk_t},
                                                     "label_free": {"coverage": cov_l, "risk": risk_l}}
        # line level
        t_l = min(TEMPS, key=lambda t: C.log_loss([lp_by_t[t][i] for i in A], [exact[i] for i in A]))
        raw_l = line_probs(lines, 1.0)
        ab_l = C.fit_platt([raw_l[i] for i in A], [exact[i] for i in A])
        okB_l = [exact[i] for i in B]
        line = {"T": t_l, "platt_ab": ab_l, "held_out": {
            "raw": summarize([raw_l[i] for i in B], okB_l),
            "temperature": summarize([lp_by_t[t_l][i] for i in B], okB_l),
            "platt": summarize(C.apply_platt([raw_l[i] for i in B], ab_l), okB_l)}}
        res.append({"fit_half": a, "word": word, "line": line})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--forms", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from_cache", action="store_true", help="read runs/EXP-DEC-cache/<run>.pt (B3)")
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_run = {}
    for rid in a.runs:
        lines = collect(Path(a.runs_dir) / rid, device, a.from_cache)
        saved = {r.split("\t")[0]: r.split("\t")[2] for r in
                 (Path(a.runs_dir) / rid / "predictions_val.tsv").read_text(encoding="utf-8").splitlines()[1:]}
        if any(saved[l["id"]] != l["hyp"] for l in lines):
            sys.exit(f"{rid}: decoded text differs from predictions_val.tsv")
        per_run[rid] = analyse(lines, writer)
        print(rid, "done", file=sys.stderr)

    cases = [(rid, f) for rid in a.runs for f in per_run[rid]]
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    ece_w = {n: mean([f["word"]["held_out"][n]["ece"] for _, f in cases]) for n in ("raw", "temperature", "platt")}
    best = min(("temperature", "platt"), key=lambda n: ece_w[n])
    adopted = best if ece_w[best] <= ece_w["raw"] / 2 else None
    lf_ok = {f"{n}@{r}": all(f["word"]["thresholds"][f"{n}@{r}"]["label_free"]["risk"] <= 1.5 * r for _, f in cases)
             for n in ("temperature", "platt") for r in RISKS}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({"per_run": per_run, "temps": TEMPS, "mean_word_ece": ece_w,
                                                 "adopted": adopted, "label_free_usable": lf_ok}, indent=2))

    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-C002: calibration, final B1, IAM Aachen validation (held-out writer halves)", "",
         "Each row: mean over 3 seeds x 2 directions (fit on one half of the writers, measured on the other).", "",
         "## Word level: W-prod as P(word correct)", "",
         "| Calibrator | ECE % | Brier | Log loss | AURC % | Mean predicted P | Actual accuracy |", "|---|---|---|---|---|---|---|"]
    for n in ("raw", "temperature", "platt"):
        g = lambda k, n=n: mean([f["word"]["held_out"][n][k] for _, f in cases])  # noqa: E731
        L.append(f"| {n} | {P(g('ece'))} | {g('brier'):.4f} | {g('log_loss'):.4f} | {P(g('aurc'))} | "
                 f"{g('mean_prob'):.3f} | {g('accuracy'):.3f} |")
    L += ["", "Fitted values: " + "; ".join(
        f"{rid} half {f['fit_half']}: T = {f['word']['T']:.2f}, Platt a = {f['word']['platt_ab'][0]:.2f}, "
        f"b = {f['word']['platt_ab'][1]:.2f}" for rid, f in cases), "",
          f"Decision rule: adopted calibrator = **{adopted or 'none'}** (lower mean held-out ECE, must at least halve raw).", "",
          "## Thresholds on new writers (word level)", "",
          "| Scores | Target risk | Method | Realised risk: mean (min–max over 6) | Coverage: mean (min–max) | Within 1.5x target in all 6? |",
          "|---|---|---|---|---|---|"]
    for n in ("raw", "temperature", "platt"):
        for r in RISKS:
            for m in ("transferred", "label_free"):
                rk = [f["word"]["thresholds"][f"{n}@{r}"][m]["risk"] for _, f in cases]
                cv = [f["word"]["thresholds"][f"{n}@{r}"][m]["coverage"] for _, f in cases]
                L.append(f"| {n} | {P(r)}% | {m} | {P(mean(rk))}% ({P(min(rk))}–{P(max(rk))}) | "
                         f"{P(mean(cv))}% ({P(min(cv))}–{P(max(cv))}) | {'yes' if max(rk) <= 1.5 * r else 'no'} |")
    L += ["", "## Line level: L-ctc as P(line exact)", "",
          "| Calibrator | ECE % | Brier | Log loss | Mean predicted P | Actual exact |", "|---|---|---|---|---|---|"]
    for n in ("raw", "temperature", "platt"):
        g = lambda k, n=n: mean([f["line"]["held_out"][n][k] for _, f in cases])  # noqa: E731
        L.append(f"| {n} | {P(g('ece'))} | {g('brier'):.4f} | {g('log_loss'):.4f} | {g('mean_prob'):.3f} | {g('accuracy'):.3f} |")
    L += ["", "Line temperatures: " + ", ".join(f"{f['line']['T']:.2f}" for _, f in cases)]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
