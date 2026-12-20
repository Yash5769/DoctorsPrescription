"""EXP-P1d data: RxHandBD train-A (f = 1.5) plus Doctor's BD training images in one HTR-VT folder.
Validation list is val-A unchanged. Doctor's BD files are renamed dbd_<name>. Refuses to overwrite.
    python -I research/scripts/prepare_p1d_data.py
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RX = ROOT / "data/processed/rx_b3/rxhandbd_f1.5"
DBD = ROOT / "data/processed/rx_b3/doctorbd"
OUT = ROOT / "data/processed/rx_b3/p1d_f1.5"
if OUT.exists():
    sys.exit(f"{OUT} exists; not overwriting")
(OUT / "lines").mkdir(parents=True)
train = []
for src, names, prefix in ((RX, (RX / "trainA.ln").read_text().split(), ""),
                           (RX, (RX / "valA.ln").read_text().split(), None),
                           (DBD, (DBD / "train.ln").read_text().split(), "dbd_")):
    for n in names:
        stem = Path(n).stem
        dst = (prefix or "") + stem
        for ext in (".png", ".txt"):
            shutil.copyfile(src / "lines" / (stem + ext), OUT / "lines" / (dst + ext))
        if prefix is not None:
            train.append(dst + ".png")
(OUT / "train.ln").write_text("".join(t + "\n" for t in train))
shutil.copyfile(RX / "valA.ln", OUT / "valA.ln")
print("train", len(train), "val", len((RX / "valA.ln").read_text().split()))
