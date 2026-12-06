"""Build the HTR-VT (B3) input folder from OUR Aachen split files, so B3 and B1 see the same lines and labels.

Writes data/processed/htrvt_iam/{lines/<id>.png, lines/<id>.txt, train.ln, val.ln}.
The TEST list is deliberately not written; it is created only for the one final evaluation.
Refuses to overwrite an existing folder. Run: PYTHONPATH=src python research/scripts/prepare_htrvt_data.py
"""
import shutil
import sys
from pathlib import Path

from rxpipeline.htr.iam import line_image_path, read_ids, read_labels

iam_root = Path("data/raw/iam")
out = Path("data/processed/htrvt_iam")
if out.exists():
    sys.exit(f"{out} exists; not overwriting")
(out / "lines").mkdir(parents=True)
labels = read_labels(iam_root, "xml")
for name, f in (("train", "iam_aachen_train_lines.txt"), ("val", "iam_aachen_validation_lines.txt")):
    ids = read_ids(Path("research/splits") / f)
    for i in ids:
        shutil.copyfile(line_image_path(iam_root, i), out / "lines" / f"{i}.png")
        (out / "lines" / f"{i}.txt").write_text(labels[i], encoding="utf-8")
    (out / f"{name}.ln").write_text("".join(f"{i}.png\n" for i in ids), encoding="utf-8")
    print(name, len(ids))
