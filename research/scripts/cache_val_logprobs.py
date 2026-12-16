"""
Cache validation log-probabilities of the final B1 seeds (EXP-ENS1 / EXP-LM1). Validation split only.
Checks that greedy decoding of the cache equals each run's saved predictions_val.tsv.
Output (not in git): runs/EXP-DEC-cache/<run>.pt with ids, references, idx2char and per-line float16 log-probs.
    PYTHONPATH=src python research/scripts/cache_val_logprobs.py EXP-B1-L1-S1 EXP-B1-L1-S2 EXP-B1-L1-S3
"""
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rxpipeline.htr.iam import IamLineDataset, collate, read_ids, read_labels
from rxpipeline.htr.train import build_model, to_model_input
from rxpipeline.preprocessing.vocab import CTCVocab

OUT = Path("runs/EXP-DEC-cache")


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for rid in sys.argv[1:]:
        dst = OUT / f"{rid}.pt"
        if dst.exists():
            print(rid, "cached already")
            continue
        run = Path("runs") / rid
        ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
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
        saved = {l.split("\t")[0]: (l.split("\t") + ["", ""])[2]
                 for l in (run / "predictions_val.tsv").read_text(encoding="utf-8").splitlines()[1:]}
        bad = sum(saved[i] != h for i, h in zip(out_ids, hyps))
        if bad:
            sys.exit(f"{rid}: {bad} lines differ from predictions_val.tsv")
        torch.save({"run": rid, "ids": out_ids, "refs": refs, "idx2char": vocab.idx2char, "log_probs": lps}, dst)
        print(rid, "cached", len(out_ids), "lines; greedy matches saved predictions")


if __name__ == "__main__":
    main()
