"""
EXP-DEC1-T: the one IAM Aachen TEST evaluation of the final B1 system fixed on validation in EXP-DEC1-FINAL
(3-seed ensemble, mean of frame probabilities, character 6-gram LM, alpha/beta/beam from decoder.json).
Nothing here is tuned: every setting is read from research/results/EXP-DEC1-FINAL/decoder.json.

Steps: (1) test log-probs of each seed's best.pt, cached in runs/EXP-DEC-cache/<run>_test.pt (not in git), checked
against the seed's saved predictions_test_*.tsv; (2) ensemble greedy and ensemble + LM; (3) the EXP-B1-L1-T metric
definitions with writer-clustered intervals and paired writer bootstrap tests. Refuses to overwrite its output.

    PYTHONPATH=src python research/scripts/test_final_decoder.py --forms data/raw/iam/ascii/forms.txt
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_metrics import ci_writers, line_stats  # noqa: E402

from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search  # noqa: E402
from rxpipeline.htr.iam import IamLineDataset, collate, read_ids, read_labels  # noqa: E402
from rxpipeline.htr.train import build_model, to_model_input  # noqa: E402
from rxpipeline.preprocessing.vocab import CTCVocab  # noqa: E402

DEC = Path("research/results/EXP-DEC1-FINAL/decoder.json")
OUT = Path("research/results/EXP-DEC1-T")
CACHE = Path("runs/EXP-DEC-cache")
TEST_IDS = Path("research/splits/iam_aachen_test_lines.txt")


@torch.no_grad()
def cache_test(rid, device):
    dst = CACHE / f"{rid}_test.pt"
    if dst.exists():
        return torch.load(dst, weights_only=False)
    run = Path("runs") / rid
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg, d = ck["config"], ck["config"]["data"]
    vocab = CTCVocab(ck["idx2char"][1:])
    labels = read_labels(d["iam_root"], d["label_source"])
    ids = read_ids(TEST_IDS)
    ds = IamLineDataset(d["iam_root"], ids, labels, vocab, ops=d["ops"], height=d["height"],
                        max_width=d["max_width"], cache_dir=d.get("cache_dir"))
    loader = DataLoader(ds, batch_size=cfg["train"]["eval_batch_size"], shuffle=False, collate_fn=collate)
    model = build_model(cfg, vocab.size).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    out_ids, refs, lps, hyps = [], [], [], []
    for b in loader:
        o = model(to_model_input(b["images"].to(device)), b["widths"])
        lp, lens = o["log_probs"].float().cpu(), o["lengths"].cpu().tolist()
        for k, (i, r) in enumerate(zip(b["ids"], b["texts"])):
            x = lp[: lens[k], k, :]
            out_ids.append(i)
            refs.append(r)
            lps.append(x.half())
            hyps.append(vocab.decode_greedy(x.argmax(-1).tolist()))
    files = sorted(run.glob("predictions_test_*.tsv"))
    if len(files) != 1:
        sys.exit(f"{rid}: expected one predictions_test file, found {len(files)}")
    saved = {l.split("\t")[0]: (l.split("\t") + ["", ""])[2]
             for l in files[0].read_text(encoding="utf-8").splitlines()[1:]}
    bad = sum(saved[i] != h for i, h in zip(out_ids, hyps))
    if bad:
        sys.exit(f"{rid}: {bad} test lines differ from {files[0].name}")
    c = {"run": rid, "ids": out_ids, "refs": refs, "idx2char": vocab.idx2char, "log_probs": lps, "greedy": hyps}
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(c, dst)
    print(rid, "test cached,", len(out_ids), "lines; greedy matches", files[0].name, flush=True)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", required=True)
    a = ap.parse_args()
    if OUT.exists():
        sys.exit(f"{OUT} exists; not overwriting")
    dec = json.loads(DEC.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    caches = [cache_test(r, device) for r in dec["models"]]
    ids, refs, idx2char = caches[0]["ids"], caches[0]["refs"], caches[0]["idx2char"]
    if any(c["ids"] != ids for c in caches):
        sys.exit("seed caches disagree on line order")
    torch.set_num_threads(1)
    ens = [ensemble_log_probs([c["log_probs"][k].float().numpy() for c in caches]) for k in range(len(ids))]
    blank = 0
    def greedy(x):
        out, prev = [], None
        for t in x.argmax(-1).tolist():
            if t != prev and t != blank:
                out.append(idx2char[t])
            prev = t
        return "".join(out)
    systems = {f"{c['run']} (single, greedy)": c["greedy"] for c in caches}
    systems["ensemble, greedy"] = [greedy(x) for x in ens]
    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))],
                     order=dec["lm"]["order"])
    final = []
    for k, x in enumerate(ens):
        final.append(prefix_beam_search(x, idx2char, lm=lm, alpha=dec["alpha"], beta=dec["beta"], beam=dec["beam"]))
        if (k + 1) % 500 == 0:
            print(f"beam search {k + 1}/{len(ens)}", flush=True)
    systems["ensemble + LM (final system)"] = final

    fw = {}
    for raw in Path(a.forms).read_text(encoding="utf-8").splitlines():
        if raw and not raw.startswith("#"):
            p = raw.split()
            fw[p[0]] = p[1]
    writer = lambda i: fw["-".join(i.split("-")[:2])]  # noqa: E731

    stats = {s: [line_stats(r, h) for r, h in zip(refs, hyp)] for s, hyp in systems.items()}
    rng = random.Random(0)
    report = {}
    for s, st in stats.items():
        t = collections.Counter()
        pw = collections.defaultdict(lambda: [0, 0])
        for i, x in zip(ids, st):
            for k in ("ce", "cn", "we", "wn", "cfe", "npe", "npn", "wm", "exact"):
                t[k] += x[k]
            pw[writer(i)][0] += x["ce"]
            pw[writer(i)][1] += x["cn"]
        wc = sorted(e / c for e, c in pw.values())
        report[s] = {"lines": len(st), "writers": len(pw), "cer": t["ce"] / t["cn"], "wer": t["we"] / t["wn"],
                     "cer_casefold": t["cfe"] / t["cn"], "cer_nopunct": t["npe"] / t["npn"],
                     "line_acc": t["exact"] / len(st), "word_acc": t["wm"] / t["wn"],
                     "cer_ci95": list(ci_writers(pw, rng)), "median_writer_cer": wc[len(wc) // 2],
                     "worst_writer_cer": wc[-1]}

    def pooled(names):
        pw = collections.defaultdict(lambda: [0, 0])
        for s in names:
            for i, x in zip(ids, stats[s]):
                pw[writer(i)][0] += x["ce"]
                pw[writer(i)][1] += x["cn"]
        return pw

    singles = [s for s in systems if "single" in s]
    comps, brng = [], random.Random(0)
    for label, A, B in (("single seeds (3 pooled) -> ensemble greedy", singles, ["ensemble, greedy"]),
                        ("ensemble greedy -> ensemble + LM", ["ensemble, greedy"], ["ensemble + LM (final system)"]),
                        ("single seeds (3 pooled) -> final system", singles, ["ensemble + LM (final system)"])):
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
    with open(OUT / "predictions_test_final_system.tsv", "w", encoding="utf-8") as f:
        f.write("id\treference\tprediction\n")
        for i, r, h in zip(ids, refs, final):
            f.write(f"{i}\t{r}\t{h}\n")
    (OUT / "report.json").write_text(json.dumps({"decoder": dec, "systems": report, "comparisons": comps}, indent=2))
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-DEC1-T: final B1 system on IAM Aachen test (2,915 lines, 161 writers)", "",
         f"Decoder fixed on validation (EXP-DEC1-FINAL): alpha {dec['alpha']}, beta {dec['beta']}, beam {dec['beam']}.", "",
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
