"""EXP-CVL1: build CVL line lists from word-level ground truth (registry amendment A1).

Line label = word labels (from word image file names) joined by single spaces in
word-index order. English texts only (text 6 is German). Lines containing a
character outside the IAM training alphabet are excluded and counted. The
database's train part (27 writers) is the calibration set, its test part
(283 writers) the test set.

Writes data/processed/cvl/{calib,test}.tsv and a summary JSON. Optionally draws
contact sheets of a fixed random sample (seed 0) for the visual label check.
"""
import argparse, collections, json, os, random, re, sys

IAM_ALPHABET = set(' !"#&\'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
GERMAN_TEXT = "6"
PARTS = {"trainset": "calib", "testset": "test"}
WORD_RE = re.compile(r"(\d+)-(\d+)-(\d+)-(\d+)-(.*)\.tif$")


def build(root):
    rows = {"calib": [], "test": []}
    stats = collections.Counter()
    for part, split in PARTS.items():
        words = collections.defaultdict(dict)
        for wr in sorted(os.listdir(os.path.join(root, part, "words"))):
            for f in os.listdir(os.path.join(root, part, "words", wr)):
                m = WORD_RE.match(f)
                if not m:
                    stats["bad_word_filename"] += 1
                    continue
                w, t, l, i, lab = m.groups()
                words[(w, t, int(l))][int(i)] = lab
        for wr in sorted(os.listdir(os.path.join(root, part, "lines"))):
            for f in sorted(os.listdir(os.path.join(root, part, "lines", wr))):
                m = re.match(r"(\d+)-(\d+)-(\d+)\.tif$", f)
                if not m:
                    stats["bad_line_filename"] += 1
                    continue
                w, t, l = m.groups()
                stats[f"{split}_line_images"] += 1
                d = words.get((w, t, int(l)))
                if not d:
                    stats[f"{split}_no_word_labels"] += 1
                    continue
                if t == GERMAN_TEXT:
                    stats[f"{split}_german"] += 1
                    continue
                label = " ".join(d[k] for k in sorted(d))
                if any(c not in IAM_ALPHABET for c in label):
                    stats[f"{split}_outside_alphabet"] += 1
                    continue
                if max(d) + 1 != len(d):
                    stats[f"{split}_kept_with_skipped_positions"] += 1
                rows[split].append((f[:-4], w, t, os.path.join(part, "lines", wr, f), label))
    for split in rows:
        stats[f"{split}_kept_lines"] = len(rows[split])
        stats[f"{split}_kept_writers"] = len({r[1] for r in rows[split]})
        stats[f"{split}_kept_chars"] = sum(len(r[4]) for r in rows[split])
        stats[f"{split}_kept_words"] = sum(len(r[4].split()) for r in rows[split])
    return rows, stats


def contact_sheets(root, rows, out_dir, n=50, per_sheet=10):
    from PIL import Image, ImageDraw
    allrows = rows["calib"] + rows["test"]
    sample = random.Random(0).sample(allrows, n)
    os.makedirs(out_dir, exist_ok=True)
    for s in range(0, n, per_sheet):
        chunk = sample[s:s + per_sheet]
        tiles = []
        for r in chunk:
            im = Image.open(os.path.join(root, r[3])).convert("L")
            im = im.resize((1400, max(1, int(im.height * 1400 / im.width))))
            tiles.append((r, im))
        h = sum(im.height + 34 for _, im in tiles)
        sheet = Image.new("L", (1400, h), 255)
        dr = ImageDraw.Draw(sheet)
        y = 0
        for r, im in tiles:
            dr.text((4, y + 4), f"{r[0]}: {r[4]}", fill=0)
            sheet.paste(im, (0, y + 30))
            y += im.height + 34
        sheet.save(os.path.join(out_dir, f"cvl_check_{s // per_sheet + 1}.png"))
    return [r[0] for r in sample]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/cvl/cvl-database-1-1")
    ap.add_argument("--out", default="data/processed/cvl")
    ap.add_argument("--sheets", default=None, help="directory for the 50-line check sheets")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "test.tsv")):
        sys.exit(f"{a.out}/test.tsv exists; refusing to overwrite")
    rows, stats = build(a.root)
    os.makedirs(a.out, exist_ok=True)
    for split, rs in rows.items():
        with open(os.path.join(a.out, f"{split}.tsv"), "w", encoding="utf-8") as fh:
            fh.write("id\twriter\ttext\tpath\tlabel\n")
            for r in rs:
                fh.write("\t".join(r) + "\n")
    summary = {"stats": dict(sorted(stats.items()))}
    if a.sheets:
        summary["check_sample_ids"] = contact_sheets(a.root, rows, a.sheets)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
