"""Shared fixtures: a tiny synthetic IAM-style tree so tests need no real data."""

import html
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TEXTS = {
    "a01-000u-00": ("A MOVE to stop", "A|MOVE|to|stop"),
    "a01-000u-01": ('said "hello" , Mr.', 'said|"|hello|"|,|Mr.'),
    "a01-000x-00": ("the cat sat", "the|cat|sat"),
    "b02-001-00": ("on a mat .", "on|a|mat|."),
    "b02-001-01": ("it was ok", "it|was|ok"),
    "c03-002-00": ("good day", "good|day"),
}


def make_line_png(path: Path, text: str, rng):
    w, h = 24 * len(text) + 40, 60
    a = np.full((h, w), 255, dtype=np.uint8)
    for i in range(len(text)):  # one dark blob per character
        x = 20 + 24 * i
        a[18:44, x:x + 12] = rng.integers(20, 120)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


@pytest.fixture
def iam_tree(tmp_path):
    root = tmp_path / "iam"
    rng = np.random.default_rng(0)
    (root / "ascii").mkdir(parents=True)
    (root / "xml").mkdir()
    ascii_lines = ["# comment line"]
    forms = {}
    for lid, (natural, tokenised) in TEXTS.items():
        form = lid.rsplit("-", 1)[0]
        forms.setdefault(form, []).append((lid, natural))
        ascii_lines.append(f"{lid} ok 154 19 408 746 1661 89 {tokenised}")
        make_line_png(root / "lines" / lid.split("-")[0] / form / f"{lid}.png", natural, rng)
    (root / "ascii" / "lines.txt").write_text("\n".join(ascii_lines) + "\n", encoding="utf-8")
    for n, (form, items) in enumerate(forms.items()):
        # the real IAM XML escapes some characters twice, e.g. &amp;quot;
        body = "".join(
            f'<line id="{lid}" segmentation="ok" text="{html.escape(html.escape(t, quote=True), quote=True)}"/>'
            for lid, t in items
        )
        (root / "xml" / f"{form}.xml").write_text(
            f'<form id="{form}" writer-id="{n:03d}"><handwritten-part>{body}</handwritten-part></form>',
            encoding="utf-8",
        )
    splits = tmp_path / "splits"
    splits.mkdir()
    # Smoke-test splits: validation lines are also in train so every character is in the vocabulary.
    (splits / "train.txt").write_text("\n".join(TEXTS) + "\n")
    (splits / "val.txt").write_text("b02-001-01\nc03-002-00\n")
    return root, splits
