"""
EXP-AB1 (pre-registered in research/04_experiment_registry.md): decoding ablation on IAM Aachen VALIDATION from
cached log-probs. For each model: single seeds greedy, single seeds with beam + LM, ensemble greedy, ensemble beam
without LM, ensemble beam + LM. Decoder weights are the ones already selected (EXP-DEC1-FINAL, EXP-B3-DEC); nothing
is chosen here. Refuses to overwrite its output.

    PYTHONPATH=src python research/scripts/decode_ablation.py --out research/results/EXP-AB1
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import torch

from rxpipeline.eval.metrics import _levenshtein as lev
from rxpipeline.htr.decode import CharNgramLM, ensemble_log_probs, prefix_beam_search
from rxpipeline.htr.iam import read_ids, read_labels

MODELS = {"B1": (["EXP-B1-L1-S1", "EXP-B1-L1-S2", "EXP-B1-L1-S3"], "research/results/EXP-DEC1-FINAL/decoder.json"),
          "B3": (["EXP-B3-S1", "EXP-B3-S2", "EXP-B3-S3"], "research/results/EXP-B3-DEC/decoder.json")}


def greedy(x, idx2char):
    out, prev = [], None
    for t in x.argmax(-1).tolist():
        if t != prev and t != 0:
            out.append(idx2char[t])
        prev = t
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    torch.set_num_threads(1)
    labels = read_labels("data/raw/iam", "xml")
    lm = CharNgramLM([labels[i] for i in read_ids(Path("research/splits/iam_aachen_train_lines.txt"))], order=6)
    rep = {}
    for m, (runs, dec_path) in MODELS.items():
        dec = json.loads(Path(dec_path).read_text())
        al, be = dec["alpha"], dec["beta"]
        caches = [torch.load(f"runs/EXP-DEC-cache/{r}.pt", weights_only=False) for r in runs]
        refs, idx2char = caches[0]["refs"], caches[0]["idx2char"]
        lps = [[x.float().numpy() for x in c["log_probs"]] for c in caches]
        ens = [ensemble_log_probs([s[k] for s in lps]) for k in range(len(refs))]

        def score(h):
            ce = sum(lev(list(h[i]), list(refs[i])) for i in range(len(refs))) / sum(len(r) for r in refs)
            we = sum(lev(h[i].split(), refs[i].split()) for i in range(len(refs))) / sum(len(r.split()) for r in refs)
            return {"cer": ce, "wer": we, "line_acc": sum(h[i] == refs[i] for i in range(len(refs))) / len(refs)}

        r = {"alpha": al, "beta": be}
        r["single_greedy"] = [score([greedy(x, idx2char) for x in s]) for s in lps]
        r["single_beam_lm"] = [score([prefix_beam_search(x, idx2char, lm=lm, alpha=al, beta=be, beam=16) for x in s]) for s in lps]
        r["ensemble_greedy"] = score([greedy(x, idx2char) for x in ens])
        r["ensemble_beam_no_lm"] = score([prefix_beam_search(x, idx2char, lm=lm, alpha=0.0, beta=0.0, beam=16) for x in ens])
        r["ensemble_beam_lm"] = score([prefix_beam_search(x, idx2char, lm=lm, alpha=al, beta=be, beam=16) for x in ens])
        rep[m] = r
        print(m, "done", file=sys.stderr, flush=True)
    # reproduction checks against reported values
    checks = {"B1 ensemble greedy 3.19": round(100 * rep["B1"]["ensemble_greedy"]["cer"], 2) == 3.19,
              "B1 ensemble+LM 2.90": round(100 * rep["B1"]["ensemble_beam_lm"]["cer"], 2) == 2.90,
              "B3 ensemble greedy 3.52": round(100 * rep["B3"]["ensemble_greedy"]["cer"], 2) == 3.52,
              "B3 ensemble+LM 2.86": round(100 * rep["B3"]["ensemble_beam_lm"]["cer"], 2) == 2.86}
    rep["reproduction_checks"] = checks
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    P = lambda x: f"{100 * x:.2f}"  # noqa: E731
    L = ["# EXP-AB1: decoding ablation, IAM Aachen validation (976 lines)", "",
         "| Model | Decoding | CER % | WER % | Line acc % |", "|---|---|---|---|---|"]
    for m, r in rep.items() if False else ((k, rep[k]) for k in MODELS):
        for name in ("single_greedy", "single_beam_lm"):
            v = r[name]
            f = lambda k: f"{P(st.mean(x[k] for x in v))} ± {P(st.stdev(x[k] for x in v))}"  # noqa: E731
            L.append(f"| {m} | {name.replace('_', ' ')} (mean ± SD, 3 seeds) | {f('cer')} | {f('wer')} | {f('line_acc')} |")
        for name in ("ensemble_greedy", "ensemble_beam_no_lm", "ensemble_beam_lm"):
            v = r[name]
            L.append(f"| {m} | {name.replace('_', ' ')} | {P(v['cer'])} | {P(v['wer'])} | {P(v['line_acc'])} |")
    L += ["", "LM weights: " + "; ".join(f"{m} alpha {rep[m]['alpha']}, beta {rep[m]['beta']}" for m in MODELS),
          "", "Reproduction checks: " + ", ".join(f"{k}: {'ok' if v else 'MISMATCH'}" for k, v in checks.items())]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
