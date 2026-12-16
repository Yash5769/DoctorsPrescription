"""
Doctor-to-group allocation for the Indian prescription collection (protocol research/10, section 4a), drawn once
with a fixed seed BEFORE any doctor is recruited. Codes are given out in recruitment order (the first doctor
recruited receives D001, the next D002, ...), so nobody chooses which doctor goes to the test group.
The file holds no personal data; the mapping from real doctor to code is kept offline by the researcher.
Refuses to overwrite an existing allocation.
    python -I research/scripts/make_doctor_allocation.py --out research/collection/doctor_allocation.csv
"""
import argparse
import hashlib
import random
import sys
from pathlib import Path

SEED = 20261216
GROUPS = [("train", 60), ("val", 10), ("test", 30)]
SHEETS = {"train": 5, "val": 5, "test": 8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; the allocation is drawn once and never redrawn")
    labels = [g for g, n in GROUPS for _ in range(n)]
    random.Random(SEED).shuffle(labels)
    lines = ["doctor_code,group,sheets_planned"]
    for i, g in enumerate(labels, 1):
        lines.append(f"D{i:03d},{g},{SHEETS[g]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    print(f"seed {SEED}; {len(labels)} codes; sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    for g, n in GROUPS:
        print(g, n, "first codes:", [f"D{i:03d}" for i, x in enumerate(labels, 1) if x == g][:6])


if __name__ == "__main__":
    main()
