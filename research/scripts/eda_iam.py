"""
Exploratory analysis of IAM line images and the split definitions.

Read-only on the dataset. Writes a new results directory plus the line-ID lists
for each split, and refuses to overwrite an existing directory.

Usage (from the project root):
    python -I research/scripts/eda_iam.py --iam data/raw/iam --out research/results/EXP-A002 \
        --splits_out research/splits
"""

import argparse
import collections
import json
import statistics
import struct
from pathlib import Path

STRIDE = 16


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    return struct.unpack(">II", head[16:24])


def read_lines_txt(path):
    rows = {}
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        parts = raw.split(" ", 8)
        rows[parts[0]] = {"status": parts[1], "text": parts[8].replace("|", " ")}
    return rows


def read_forms_txt(path):
    form_writer = {}
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        parts = raw.split()
        form_writer[parts[0]] = parts[1]
    return form_writer


def form_of(line_id):
    return line_id.rsplit("-", 1)[0]


def ctc_steps_needed(text):
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


def summarize(xs):
    xs = sorted(xs)
    n = len(xs)
    return {"min": xs[0], "p5": xs[int(0.05 * n)], "median": xs[n // 2], "p95": xs[int(0.95 * n)], "max": xs[-1],
            "mean": round(statistics.fmean(xs), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits_out", required=True)
    args = ap.parse_args()

    iam = Path(args.iam)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    splits_out = Path(args.splits_out)
    splits_out.mkdir(parents=True, exist_ok=True)

    lines = read_lines_txt(iam / "ascii" / "lines.txt")
    form_writer = read_forms_txt(iam / "ascii" / "forms.txt")
    report = {"lines_in_ascii": len(lines), "forms": len(form_writer), "writers": len(set(form_writer.values()))}

    # image files
    img_dir = iam / "lines"
    sizes = {}
    for line_id in lines:
        p = img_dir / line_id.split("-")[0] / form_of(line_id) / f"{line_id}.png"
        if p.exists():
            sizes[line_id] = png_size(p)
    report["images_found"] = len(sizes)
    report["missing_images"] = sorted(set(lines) - set(sizes))[:10]
    report["segmentation_status"] = dict(collections.Counter(r["status"] for r in lines.values()))

    # Aachen split by forms
    aachen = {}
    for name in ("train", "validation", "test"):
        forms = set((iam / "splits" / "splits" / f"{name}.uttlist").read_text().split())
        aachen[name] = sorted(l for l in lines if form_of(l) in forms)
        report.setdefault("aachen", {})[name] = {
            "forms": len(forms),
            "lines": len(aachen[name]),
            "writers": len({form_writer[form_of(l)] for l in aachen[name]}),
            "unknown_forms": len(forms - set(form_writer)),
        }
    writers = {k: {form_writer[form_of(l)] for l in v} for k, v in aachen.items()}
    report["aachen"]["writer_overlap"] = {
        "train_val": len(writers["train"] & writers["validation"]),
        "train_test": len(writers["train"] & writers["test"]),
        "val_test": len(writers["validation"] & writers["test"]),
    }
    report["aachen"]["lines_not_in_any_split"] = len(set(lines) - {l for v in aachen.values() for l in v})

    # official writer-independent task
    task_dir = iam / "task" / "largeWriterIndependentTextLineRecognitionTask"
    task = {}
    for name in ("trainset", "validationset1", "validationset2", "testset"):
        task[name] = [l.strip() for l in (task_dir / f"{name}.txt").read_text().splitlines() if l.strip()]
    task_writers = {k: {form_writer[form_of(l)] for l in v} for k, v in task.items()}
    report["official_task"] = {
        k: {"lines": len(v), "writers": len(task_writers[k])} for k, v in task.items()
    }
    names = list(task)
    report["official_task"]["writer_overlap"] = {
        f"{a}|{b}": len(task_writers[a] & task_writers[b]) for i, a in enumerate(names) for b in names[i + 1:]
    }
    report["official_task"]["lines_missing_from_ascii"] = sum(l not in lines for v in task.values() for l in v)
    all_task = {l for v in task.values() for l in v}
    report["official_vs_aachen_test_line_overlap"] = len(set(aachen["test"]) & set(task["testset"]))
    report["official_test_lines_in_aachen_train_or_val"] = len(
        set(task["testset"]) & (set(aachen["train"]) | set(aachen["validation"]))
    )
    report["aachen_test_lines_in_official_train"] = len(set(aachen["test"]) & set(task["trainset"]))
    report["lines_outside_official_task"] = len(set(lines) - all_task)

    # content statistics, per Aachen split
    chars_all = collections.Counter()
    stats = {}
    for name, ids in aachen.items():
        texts = [lines[l]["text"] for l in ids]
        w = [sizes[l][0] for l in ids if l in sizes]
        h = [sizes[l][1] for l in ids if l in sizes]
        entry = {
            "text_length": summarize([len(t) for t in texts]),
            "width_px": summarize(w),
            "height_px": summarize(h),
            "aspect_w_over_h": summarize([round(a / b, 2) for a, b in zip(w, h)]),
            "words_per_line": summarize([len(t.split()) for t in texts]),
            "err_segmentation_lines": sum(lines[l]["status"] != "ok" for l in ids),
        }
        # CTC feasibility at several heights/strides, using each line's own width
        feas = {}
        for height in (64, 96, 128):
            for stride in (4, 8, 16):
                bad = 0
                for l, t in zip(ids, texts):
                    if l not in sizes:
                        continue
                    wpx, hpx = sizes[l]
                    steps = int(wpx * height / hpx) // stride
                    bad += ctc_steps_needed(t) > steps
                feas[f"H{height}_stride{stride}"] = bad
        entry["lines_with_too_few_ctc_steps"] = feas
        entry["lines_wider_than_1280_at_H128"] = sum(
            int(sizes[l][0] * 128 / sizes[l][1]) > 1280 for l in ids if l in sizes
        )
        stats[name] = entry
        if name == "train":
            for t in texts:
                chars_all.update(t)
    report["aachen_stats"] = stats

    train_chars = set(chars_all)
    test_chars = collections.Counter()
    for l in aachen["test"]:
        test_chars.update(lines[l]["text"])
    report["charset"] = {
        "train_size": len(train_chars),
        "train_chars": "".join(sorted(train_chars)),
        "test_chars_absent_from_train": {c: n for c, n in test_chars.items() if c not in train_chars},
        "rare_train_chars_under_20": {c: n for c, n in chars_all.items() if n < 20},
    }
    train_words = {w for l in aachen["train"] for w in lines[l]["text"].split()}
    test_words = [w for l in aachen["test"] for w in lines[l]["text"].split()]
    report["out_of_vocabulary_test_word_rate"] = round(sum(w not in train_words for w in test_words) / len(test_words), 4)

    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, ids in aachen.items():
        (splits_out / f"iam_aachen_{name}_lines.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    for name, ids in task.items():
        (splits_out / f"iam_official_{name}_lines.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
