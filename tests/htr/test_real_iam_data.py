"""Integration checks on the real IAM download; skipped when it is not present."""

from pathlib import Path

import pytest

from rxpipeline.htr import iam

ROOT = Path("data/raw/iam")
SPLITS = Path("research/splits")
pytestmark = pytest.mark.skipif(not (ROOT / "ascii" / "lines.txt").exists(), reason="IAM data not available")

NAMES = ("train", "validation", "test")


def ids(name):
    return iam.read_ids(SPLITS / f"iam_aachen_{name}_lines.txt")


def test_aachen_split_sizes():
    assert [len(ids(n)) for n in NAMES] == [6482, 976, 2915]


def test_no_line_in_two_splits():
    sets = [set(ids(n)) for n in NAMES]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_splits_are_writer_independent():
    form_writer = {}
    for raw in (ROOT / "ascii" / "forms.txt").read_text().splitlines():
        if not raw.startswith("#") and raw.strip():
            p = raw.split()
            form_writer[p[0]] = p[1]
    writers = [{form_writer[i.rsplit("-", 1)[0]] for i in ids(n)} for n in NAMES]
    assert not (writers[0] & writers[1]) and not (writers[0] & writers[2]) and not (writers[1] & writers[2])


def test_every_line_has_image_and_label():
    labels = iam.read_labels(ROOT, "xml")
    for n in NAMES:
        for i in ids(n):
            assert i in labels and labels[i].strip()
            assert iam.line_image_path(ROOT, i).exists()


def test_test_characters_are_covered_by_training_vocabulary():
    labels = iam.read_labels(ROOT, "xml")
    vocab = iam.build_vocab(ids("train"), labels)
    for n in ("validation", "test"):
        iam.check_charset(ids(n), labels, vocab, n)


def test_label_sources_agree_up_to_spacing():
    xml, tok = iam.read_labels(ROOT, "xml"), iam.read_labels(ROOT, "lines_txt")
    assert xml.keys() == tok.keys()
    assert all(xml[k].replace(" ", "") == tok[k].replace(" ", "") for k in xml)
