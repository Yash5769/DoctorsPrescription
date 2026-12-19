"""
EXP-B3-T: the one IAM Aachen TEST evaluation of B3 (HTR-VT, seeds 1-3), registered under ARCH-SEL. Settings are read
from research/results/EXP-B3-DEC/decoder.json (fixed on validation); nothing is tuned here.
Before running: data/processed/htrvt_iam_test (made by --prepare) and the test caches
(b3_cache_logprobs.py --split test EXP-B3-S1 EXP-B3-S2 EXP-B3-S3).
Compares with the B1 final system (research/results/EXP-DEC1-T/predictions_test_final_system.tsv) and with
B1's single seeds (their saved test predictions). Refuses to overwrite its output.
    PYTHONPATH=src python research/scripts/b3_test_eval.py --prepare
    PYTHONPATH=src python research/scripts/b3_test_eval.py --forms data/raw/iam/ascii/forms.txt
"""
import argparse
import collections
import json
import random
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_metrics import ci_writers, line_stats, read_preds  # noqa: E402

from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search  # noqa: E402
from rxpipeline.htr.iam import line_image_path, read_ids, read_labels  # noqa: E402

RUNS = ["EXP-B3-S1", "EXP-B3-S2", "EXP-B3-S3"]
B1 = ["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"]
OUT = Path("research/results/EXP-B3-T")
TEST_DIR = Path("data/processed/htrvt_iam_test")


def prepare():
    if TEST_DIR.exists():
        sys.exit(f"{TEST_DIR} exists")
    (TEST_DIR / "lines").mkdir(parents=True)
    labels = read_labels(Path("data/raw/iam"), "xml")
    ids = read_ids(Path("research/splits/iam_aachen_test_lines.txt"))
    for i in ids:
        shutil.copyfile(line_image_path(Path("data/raw/iam"), i), TEST_DIR / "lines" / f"{i}.png")
        (TEST_DIR / "lines" / f"{i}.txt").write_text(labels[i], encoding="utf-8")
    (TEST_DIR / "test.ln").write_text("".join(f"{i}.png\n" for i in ids), encoding="utf-8")
    print("test lines", len(ids))


def greedy(x, idx2char):
    out, prev = [], None
    for t in x.argmax(-1).tolist():
        if t != prev and t != 0:
            out.append(idx2char[t])
        prev = t
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--forms")
    a = ap.parse_args()
    if a.prepare:
        return prepare()
    if OUT.exists():
        sys.exit(f"{OUT} exists; not overwriting")
    dec = json.loads(Path("research/results/EXP-B3-DEC/decoder.json").read_text())
    torch.set_num_threads(1)
    caches = [torch.load(f"runs/EXP-DEC-cache/{r}_test.pt", weights_only=False) for r in RUNS]
    ids, refs, idx2char = caches[0]["ids"], caches[0]["refs"], caches[0]["idx2char"]
    if any(c["ids"] != ids for c in caches):
        sys.exit("caches disagree on line order")
    ens = [ensemble_log_probs([c["log_probs"][k].float().numpy() for c in caches]) for k in range(len(ids))]
    systems = {f"{c['run']} (single, greedy)": dict(zip(ids, c["greedy"])) for c in caches}
    systems["B3 ensemble, greedy"] = dict(zip(ids, [greedy(x, idx2char) for x in ens]))
    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
    fin = []
    for k, x in enumerate(ens):
        fin.append(prefix_beam_search(x, idx2char, lm=lm, alpha=dec["alpha"], beta=dec["beta"], beam=dec["beam"]))
        if (k + 1) % 500 == 0:
            print(f"beam search {k + 1}/{len(ens)}", flush=True)
    systems["B3 ensemble + LM"] = dict(zip(ids, fin))
    ref = dict(zip(ids, refs))
    b1 = {}
    for r in B1:
        f = sorted(Path("runs", r).glob("predictions_test_*.tsv"))[0]
        b1[f"{r} (single, greedy)"] = {i: h for i, (_, h) in read_preds(f).items()}
    b1["B1 final system (EXP-DEC1-T)"] = {i: h for i, (_, h) in
                                          read_preds(Path("research/results/EXP-DEC1-T/predictions_test_final_system.tsv")).items()}
    for s in b1.values():
        if set(s) != set(ids):
            sys.exit("B1 predictions cover different lines")

    fw = {}
    for raw in Path(a.forms).read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            fw[p[0]] = p[1]
    writer = lambda i: fw["-".join(i.split("-")[:2])]  # noqa: E731
    allsys = {**systems, **b1}
    stats = {s: {i: line_stats(ref[i], h[i]) for i in ids} for s, h in allsys.items()}
    rng, report = random.Random(0), {}
    for s in systems:
        t, pw = collections.Counter(), collections.defaultdict(lambda: [0, 0])
        for i, x in stats[s].items():
            for k in ("ce", "cn", "we", "wn", "cfe", "npe", "npn", "wm", "exact"):
                t[k] += x[k]
            pw[writer(i)][0] += x["ce"]
            pw[writer(i)][1] += x["cn"]
        wc = sorted(e / c for e, c in pw.values())
        report[s] = {"cer": t["ce"] / t["cn"], "wer": t["we"] / t["wn"], "cer_casefold": t["cfe"] / t["cn"],
                     "cer_nopunct": t["npe"] / t["npn"], "line_acc": t["exact"] / len(ids),
                     "word_acc": t["wm"] / t["wn"], "cer_ci95": list(ci_writers(pw, rng)),
                     "median_writer_cer": wc[len(wc) // 2], "worst_writer_cer": wc[-1]}

    def pooled(names):
        pw = collections.defaultdict(lambda: [0, 0])
        for s in names:
            for i, x in stats[s].items():
                pw[writer(i)][0] += x["ce"]
                pw[writer(i)][1] += x["cn"]
        return pw

    b3s = [s for s in systems if "single" in s]
    b1s = [s for s in b1 if "single" in s]
    comps, brng = [], random.Random(0)
    for label, A, B in (("B1 single seeds -> B3 single seeds (3 pooled each)", b1s, b3s),
                        ("B3 single seeds -> B3 ensemble greedy", b3s, ["B3 ensemble, greedy"]),
                        ("B3 ensemble greedy -> B3 ensemble + LM", ["B3 ensemble, greedy"], ["B3 ensemble + LM"]),
                        ("B1 final system -> B3 ensemble + LM", ["B1 final system (EXP-DEC1-T)"], ["B3 ensemble + LM"])):
        pa, pb = pooled(A), pooled(B)
        ws = sorted(pa)
        cer = lambda p, s: sum(p[w][0] for w in s) / sum(p[w][1] for w in s)  # noqa: E731
        obs = cer(pb, ws) - cer(pa, ws)
        d = []
        for _ in range(10000):
            smp = [brng.choice(ws) for _ in ws]
            d.append(cer(pb, smp) - cer(pa, smp))
        d.sort()
        p = 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / len(d)
        comps.append({"comparison": label, "diff": obs, "ci95": [d[249], d[9749]], "p": min(p, 1.0),
                      "writers_better": sum(pb[w][0] / pb[w][1] < pa[w][0] / pa[w][1] for w in ws),
                      "writers": len(ws)})

    OUT.mkdir(parents=True)
    with open(OUT / "predictions_test_b3_ensemble_lm.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tprediction\n")
        for i in ids:
            f.write(f"{i}\t{ref[i]}\t{systems['B3 ensemble + LM'][i]}\n")
    secs = [c["inference_seconds"] / len(ids) for c in caches]
    (OUT / "report.json").write_text(json.dumps({"decoder": dec, "systems": report, "comparisons": comps,
                                                 "params": caches[0]["params"],
                                                 "inference_ms_per_line_batch8": [1000 * s for s in secs]}, indent=2))
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-B3-T: B3 (HTR-VT) on IAM Aachen test (2,915 lines, 161 writers)", "",
         f"Decoder fixed on validation (EXP-B3-DEC): alpha {dec['alpha']}, beta {dec['beta']}, beam {dec['beam']}.", "",
         "| System | CER % | 95% CI (writers) | WER % | Case-folded CER % | Line acc. % | Word acc. % | Median / worst writer CER % |",
         "|---|---|---|---|---|---|---|---|"]
    for s, x in report.items():
        L.append(f"| {s} | {pct(x['cer'])} | {pct(x['cer_ci95'][0])}-{pct(x['cer_ci95'][1])} | {pct(x['wer'])} | "
                 f"{pct(x['cer_casefold'])} | {pct(x['line_acc'])} | {pct(x['word_acc'])} | "
                 f"{pct(x['median_writer_cer'])} / {pct(x['worst_writer_cer'])} |")
    L += ["", "| Paired comparison | CER difference (points) | 95% CI | p | Writers improved |", "|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {c['comparison']} | {100 * c['diff']:+.3f} | {100 * c['ci95'][0]:+.3f} to "
                 f"{100 * c['ci95'][1]:+.3f} | {c['p']:.4f} | {c['writers_better']}/{c['writers']} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
