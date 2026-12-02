"""
Which evaluation lines are impossible for CTC at the model's width cap, and how many edits
do they necessarily cost? Uses the run's saved settings; reads predictions of a finished
evaluation (TSV: id, reference, prediction). Prints and saves a report.

    PYTHONPATH=src python research/scripts/ctc_feasibility_check.py --run runs/EXP-B1-001 \
        --split test --predictions runs/EXP-B1-001/predictions_test_<stamp>.tsv --out research/results/EXP-B1-001-F1
"""
import argparse, json
from pathlib import Path
import torch
from rxpipeline.htr.iam import IamLineDataset, read_ids, read_labels, ctc_steps_needed
from rxpipeline.htr.train import build_model
from rxpipeline.preprocessing.vocab import CTCVocab


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--predictions", required=True); ap.add_argument("--out", required=True)
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
ck = torch.load(Path(args.run) / "best.pt", map_location="cpu")
cfg, d = ck["config"], ck["config"]["data"]
vocab = CTCVocab(ck["idx2char"][1:])
labels = read_labels(d["iam_root"], d["label_source"])
key = {"val": "val_ids", "test": "test_ids"}[args.split]
ids = read_ids(Path(d["splits_dir"]) / d[key])
ds = IamLineDataset(d["iam_root"], ids, labels, vocab, ops=d["ops"], height=d["height"],
                    max_width=d["max_width"], cache_dir=d.get("cache_dir"))
model = build_model(cfg, vocab.size)
preds = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in Path(args.predictions).read_text(encoding="utf-8").splitlines()[1:]}
bad, total_edits, total_chars = [], 0, 0
for i in range(len(ds)):
    item = ds[i]
    w = int(item['image'].shape[1])
    T = int(model.output_lengths(torch.tensor([w]))[0])
    need = ctc_steps_needed(item['text'])
    ref = preds[ids[i]][1]; hyp = preds[ids[i]][2]
    total_chars += len(ref); total_edits += lev(ref, hyp)
    if T < need:
        bad.append({"id": ids[i], "width": w, "steps_available": T, "steps_needed": need, "ref_len": len(ref),
                    "edits": lev(ref, hyp)})
rep = {"split": args.split, "lines": len(ds), "infeasible_lines": len(bad), "edits_in_infeasible_lines": sum(b["edits"] for b in bad),
       "total_edits": total_edits, "total_ref_chars": total_chars, "cer": round(total_edits / total_chars, 5),
       "cer_if_infeasible_lines_were_perfect": round((total_edits - sum(b["edits"] for b in bad)) / (total_chars), 5),
       "lines": bad}
(out / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in rep.items() if k != "lines"}, indent=2)); print(bad)
