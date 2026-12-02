"""
Label verification for IAM lines (EXP-A003).

Cross-checks the transcription in ascii/lines.txt against the independent copy in
the per-form XML files, checks writers against forms.txt, and looks for text
shared between splits. Read-only on the dataset; writes a new results directory.

Usage (from the project root):
    python -I research/scripts/verify_iam_labels.py --iam data/raw/iam --splits research/splits \
        --out research/results/EXP-A003
"""

import argparse
import collections
import html
import json
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path


def read_lines_txt(path):
    rows = {}
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        parts = raw.split(" ", 8)
        rows[parts[0]] = {"status": parts[1], "text": parts[8].replace("|", " ")}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iam", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    iam, splits = Path(args.iam), Path(args.splits)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    lines = read_lines_txt(iam / "ascii" / "lines.txt")
    form_writer = {}
    for raw in (iam / "ascii" / "forms.txt").read_text(encoding="utf-8").splitlines():
        if not raw.startswith("#") and raw.strip():
            p = raw.split()
            form_writer[p[0]] = p[1]

    xml_text, xml_status, writer_mismatch = {}, {}, []
    for f in sorted((iam / "xml").glob("*.xml")):
        root = ET.parse(f).getroot()
        if form_writer.get(root.get("id")) != root.get("writer-id"):
            writer_mismatch.append(root.get("id"))
        for ln in root.iter("line"):
            xml_text[ln.get("id")] = ln.get("text")
            xml_status[ln.get("id")] = ln.get("segmentation")

    report = {
        "lines_txt": len(lines), "lines_xml": len(xml_text),
        "ids_only_in_lines_txt": len(set(lines) - set(xml_text)),
        "ids_only_in_xml": len(set(xml_text) - set(lines)),
        "writer_mismatch_forms": writer_mismatch[:10], "writer_mismatch_count": len(writer_mismatch),
    }
    both = sorted(set(lines) & set(xml_text))
    diff = [(i, lines[i]["text"], xml_text[i]) for i in both if lines[i]["text"] != xml_text[i]]
    report["text_mismatch_count"] = len(diff)
    report["text_mismatch_examples"] = [{"id": i, "lines_txt": a, "xml": b} for i, a, b in diff[:10]]
    # Differences that are only spacing or quote encoding are expected: lines.txt is
    # word-tokenised (spaces around punctuation); the XML text is not.
    def squash(s):
        return html.unescape(s).replace("&quot;", '"').replace(" ", "")

    residual = [(i, a, b) for i, a, b in diff if squash(a) != squash(b)]
    report["mismatch_after_ignoring_spaces_and_quote_encoding"] = len(residual)
    report["residual_examples"] = [{"id": i, "lines_txt": a, "xml": b} for i, a, b in residual[:15]]
    report["lines_txt_space_before_punctuation"] = sum(
        any(f" {p}" in lines[i]["text"] for p in ".,;:!?") for i in lines
    )
    report["xml_contains_escaped_quote_entity"] = sum("&quot;" in t for t in xml_text.values())
    report["status_mismatch_count"] =sum(lines[i]["status"] != xml_status[i] for i in both)

    texts = {i: lines[i]["text"] for i in lines}
    report["content_checks"] = {
        "empty": sum(not t.strip() for t in texts.values()),
        "leading_or_trailing_space": sum(t != t.strip() for t in texts.values()),
        "double_space": sum("  " in t for t in texts.values()),
        "non_ascii": sum(any(ord(c) > 127 for c in t) for t in texts.values()),
        "control_characters": sum(any(unicodedata.category(c).startswith("C") for c in t) for t in texts.values()),
        "length_1_to_3_chars": sum(len(t) <= 3 for t in texts.values()),
    }

    split_ids = {n: (splits / f"iam_aachen_{n}_lines.txt").read_text().split() for n in ("train", "validation", "test")}
    split_text = {n: {texts[i] for i in ids} for n, ids in split_ids.items()}
    report["text_shared_between_aachen_splits"] = {
        "train_test_distinct_texts": len(split_text["train"] & split_text["test"]),
        "train_validation_distinct_texts": len(split_text["train"] & split_text["validation"]),
        "test_lines_whose_exact_text_is_in_train": sum(texts[i] in split_text["train"] for i in split_ids["test"]),
        "test_lines": len(split_ids["test"]),
    }
    counts = collections.Counter(texts.values())
    report["most_repeated_texts"] = [{"text": t, "count": c} for t, c in counts.most_common(5) if c > 1]
    report["note"] = "Sentences can be copied by several writers; sharing text across writers is not sharing handwriting."

    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
