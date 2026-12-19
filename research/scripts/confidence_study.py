"""
EXP-C001: confidence and abstention of the final B1 on IAM Aachen VALIDATION (pre-registered in
research/04_experiment_registry.md). Never reads the test split. Refuses to overwrite its output.

For every run: runs best.pt on validation (batch 32, as all reported numbers), checks the decoded
text equals the run's saved predictions_val.tsv, then computes the scores and metrics defined in
rxpipeline.eval.confidence.

    PYTHONPATH=src python research/scripts/confidence_study.py --runs EXP-B1-L1-S1 EXP-B1-L1-S2 EXP-B1-L1-S3 \
        --forms data/raw/iam/ascii/forms.txt --out research/results/EXP-C001
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rxpipeline.eval import confidence as C
from rxpipeline.eval.metrics import _levenshtein as lev
from rxpipeline.htr.iam import IamLineDataset, collate, read_ids, read_labels
from rxpipeline.htr.train import build_model, to_model_input
from rxpipeline.preprocessing.vocab import CTCVocab

RISKS = (0.01, 0.02, 0.05)
LINE_SCORES = ("L-frame", "L-charmin", "L-ctc")
WORD_SCORES = ("W-charmin", "W-prod")


def collect_cache(rid):
    """B3 (HTR-VT) and any other run: per-line validation log-probs from runs/EXP-DEC-cache/<run>.pt."""
    c = torch.load(Path("runs/EXP-DEC-cache") / f"{rid}.pt", weights_only=False)
    idx2char = c["idx2char"]
    char2idx = {ch: i for i, ch in enumerate(idx2char)}
    lines = []
    for lid, ref, x in zip(c["ids"], c["refs"], c["log_probs"]):
        x = x.float()
        text, confs, geo = C.greedy_with_confidence(x, idx2char)
        seq_lp = C.ctc_sequence_logprob(x, [char2idx[ch] for ch in text])
        lines.append({"id": lid, "ref": ref, "hyp": text, "confs": confs, "geo": geo, "seq_lp": seq_lp})
    return lines, "cache"


@torch.no_grad()
def collect(run_dir: Path, device):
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
    lines = []
    for batch in loader:
        out = model(to_model_input(batch["images"].to(device)), batch["widths"])
        lp, lens = out["log_probs"].float().cpu(), out["lengths"].cpu().tolist()
        for b, (lid, ref) in enumerate(zip(batch["ids"], batch["texts"])):
            x = lp[: lens[b], b, :]
            text, confs, geo = C.greedy_with_confidence(x, vocab.idx2char)
            seq_lp = C.ctc_sequence_logprob(x, [vocab.char2idx[c] for c in text]) if text else \
                C.ctc_sequence_logprob(x, [])
            lines.append({"id": lid, "ref": ref, "hyp": text, "confs": confs, "geo": geo, "seq_lp": seq_lp})
    return lines, ck["epoch"]


def selective_cer(conf, edits, chars):
    """[(coverage, selective CER, tau)] at every threshold."""
    order = sorted(range(len(conf)), key=lambda k: -conf[k])
    pts, e, c, i = [], 0, 0, 0
    while i < len(order):
        tau = conf[order[i]]
        while i < len(order) and conf[order[i]] == tau:
            e += edits[order[i]]
            c += chars[order[i]]
            i += 1
        pts.append((i / len(order), e / c, tau))
    return pts


def at_cov(pts, cov):
    for c, r, _ in pts:
        if c >= cov - 1e-12:
            return r
    return pts[-1][1]


def curve(pts, step=0.05):
    out, k = [], 1
    for c, r, _ in pts:
        while k * step <= c + 1e-12 and k <= round(1 / step):
            out.append([round(k * step, 2), r])
            k += 1
    return out


def analyse(lines, writer):
    n = len(lines)
    line_err = [float(l["hyp"] != l["ref"]) for l in lines]
    edits = [lev(list(l["hyp"]), list(l["ref"])) for l in lines]
    chars = [max(len(l["ref"]), 1) for l in lines]
    scores = {
        "L-frame": [l["geo"] for l in lines],
        "L-charmin": [min(l["confs"]) if l["confs"] else 0.0 for l in lines],
        "L-ctc": [math.exp(l["seq_lp"] / max(len(l["hyp"]), 1)) for l in lines],
    }
    res = {"lines": n, "line_error": sum(line_err) / n, "cer": sum(edits) / sum(chars), "line": {}, "word": {}}
    for s in LINE_SCORES:
        sc = selective_cer(scores[s], edits, chars)
        res["line"][s] = {
            "aurc_line_error": C.aurc(scores[s], line_err),
            "eaurc_line_error": C.aurc(scores[s], line_err) - C.oracle_aurc(line_err),
            "selective_cer_at_cov": {str(c): at_cov(sc, c) for c in (0.5, 0.8, 0.9, 1.0)},
            "cov_at_selective_cer": {str(r): max([c for c, x, _ in sc if x <= r] or [0.0]) for r in RISKS},
            "curve_selective_cer": curve(sc),
        }
    p_line = [math.exp(l["seq_lp"]) for l in lines]
    res["line"]["L-ctc"]["ece_line_exact"] = C.ece(p_line, [1 - e for e in line_err])

    words = []
    for l in lines:
        hw = C.split_words(l["hyp"], l["confs"])
        ok = C.hyp_word_correct(l["ref"].split(), [w for w, _ in hw])
        for (w, cc), good in zip(hw, ok):
            words.append({"w": writer(l["id"]), "charmin": min(cc), "prod": math.prod(cc), "err": float(not good)})
    werr = [x["err"] for x in words]
    res["words"] = len(words)
    res["word_error"] = sum(werr) / len(words)
    writers = sorted({x["w"] for x in words})
    fold = {w: i % 2 for i, w in enumerate(writers)}
    for s, key in (("W-charmin", "charmin"), ("W-prod", "prod")):
        conf = [x[key] for x in words]
        r = {"aurc": C.aurc(conf, werr), "eaurc": C.aurc(conf, werr) - C.oracle_aurc(werr),
             "cov_at_risk": {str(k): C.coverage_at_risk(conf, werr, k) for k in RISKS},
             "curve": curve(C.risk_coverage(conf, werr)), "transfer": {}}
        if s == "W-prod":
            r["ece_word_correct"] = C.ece(conf, [1 - e for e in werr])
        for k in (0.02, 0.05):
            rows = []
            for a in (0, 1):
                ca = [c for c, x in zip(conf, words) if fold[x["w"]] == a]
                ea = [e for e, x in zip(werr, words) if fold[x["w"]] == a]
                cb = [c for c, x in zip(conf, words) if fold[x["w"]] != a]
                eb = [e for e, x in zip(werr, words) if fold[x["w"]] != a]
                tau, cov_a = C.threshold_for_risk(ca, ea, k)
                cov_b, risk_b = C.apply_threshold(cb, eb, tau)
                rows.append({"tau": tau, "coverage_choose_half": cov_a, "coverage_other_half": cov_b,
                             "risk_other_half": risk_b})
            r["transfer"][str(k)] = rows
        res["word"][s] = r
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

    per_run, dumps = {}, {}
    for rid in a.runs:
        run_dir = Path(a.runs_dir) / rid
        lines, epoch = collect_cache(rid) if a.from_cache else collect(run_dir, device)
        saved = {r.split("\t")[0]: r.split("\t")[2] if r.count("\t") >= 2 else ""
                 for r in (run_dir / "predictions_val.tsv").read_text(encoding="utf-8").splitlines()[1:]}
        mism = sum(saved.get(l["id"]) != l["hyp"] for l in lines)
        if mism:
            sys.exit(f"{rid}: {mism} decoded lines differ from predictions_val.tsv")
        res = analyse(lines, writer)
        res["epoch"] = epoch
        per_run[rid] = res
        dumps[rid] = lines
        print(rid, "ok; lines", res["lines"], "words", res["words"], file=sys.stderr)

    def ms(get):
        v = [get(per_run[r]) for r in a.runs]
        m = sum(v) / len(v)
        return m, ((sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0)

    best_word = min(WORD_SCORES, key=lambda s: ms(lambda r: r["word"][s]["aurc"])[0])
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps({"per_run": per_run, "decision_word_score": best_word}, indent=2))
    with open(out / "line_scores.tsv", "w", encoding="utf-8") as f:
        f.write("run\tid\treference\tprediction\tframe_geo\tchar_min\tctc_logprob\n")
        for rid, ls in dumps.items():
            for l in ls:
                f.write(f"{rid}\t{l['id']}\t{l['ref']}\t{l['hyp']}\t{l['geo']:.6f}\t"
                        f"{(min(l['confs']) if l['confs'] else 0.0):.6f}\t{l['seq_lp']:.4f}\n")

    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    F = lambda t: f"{P(t[0])} ± {P(t[1])}"  # noqa: E731
    r0 = per_run[a.runs[0]]
    L = ["# EXP-C001: confidence and abstention, final B1, IAM Aachen validation", "",
         f"Runs: {', '.join(a.runs)}. Mean ± SD over runs. Lines per run: {r0['lines']}; "
         f"predicted words per run: about {r0['words']}.", "",
         f"Without abstention: line error {F(ms(lambda r: r['line_error']))}%, CER {F(ms(lambda r: r['cer']))}%, "
         f"word error (predicted words) {F(ms(lambda r: r['word_error']))}%.", "",
         "## Word level (primary)", "",
         "| Score | AURC % | Excess AURC % | Coverage at 1% risk | at 2% | at 5% |", "|---|---|---|---|---|---|"]
    for s in WORD_SCORES:
        g = lambda k, s=s: ms(lambda r: r["word"][s][k])  # noqa: E731
        c = lambda k, s=s: ms(lambda r: r["word"][s]["cov_at_risk"][k])  # noqa: E731
        L.append(f"| {s} | {F(g('aurc'))} | {F(g('eaurc'))} | {F(c('0.01'))} | {F(c('0.02'))} | {F(c('0.05'))} |")
    L += ["", f"Decision rule: lower mean AURC -> **{best_word}** is the default word score for Phase II.", "",
          f"ECE of W-prod as P(word correct): {F(ms(lambda r: r['word']['W-prod']['ece_word_correct']))}%.", "",
          "### Threshold chosen on one half of the writers, applied to the other", "",
          "| Score | Target risk | Run | Coverage (choose half) | Coverage (other half) | Realised risk (other half) |",
          "|---|---|---|---|---|---|"]
    for s in WORD_SCORES:
        for k in ("0.02", "0.05"):
            for rid in a.runs:
                for row in per_run[rid]["word"][s]["transfer"][k]:
                    L.append(f"| {s} | {P(float(k))}% | {rid} | {P(row['coverage_choose_half'])}% | "
                             f"{P(row['coverage_other_half'])}% | {P(row['risk_other_half'])}% |")
    L += ["", "## Line level", "",
          "| Score | AURC (line error) % | Excess AURC % | Sel. CER at 50% / 80% / 90% coverage | Coverage at sel. CER ≤ 1% / 2% |",
          "|---|---|---|---|---|"]
    for s in LINE_SCORES:
        g = lambda k, s=s: ms(lambda r: r["line"][s][k])  # noqa: E731
        sc = lambda c, s=s: ms(lambda r: r["line"][s]["selective_cer_at_cov"][c])  # noqa: E731
        cv = lambda c, s=s: ms(lambda r: r["line"][s]["cov_at_selective_cer"][c])  # noqa: E731
        L.append(f"| {s} | {F(g('aurc_line_error'))} | {F(g('eaurc_line_error'))} | "
                 f"{P(sc('0.5')[0])} / {P(sc('0.8')[0])} / {P(sc('0.9')[0])} | {P(cv('0.01')[0])} / {P(cv('0.02')[0])} |")
    L += ["", f"ECE of L-ctc (unnormalised) as P(line exact): "
              f"{F(ms(lambda r: r['line']['L-ctc']['ece_line_exact']))}%."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
