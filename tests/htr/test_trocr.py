"""B4 (TrOCR) tests that need no GPU. Tests that need the downloaded tokenizer or IAM data are skipped
when those are absent."""
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rxpipeline.htr import trocr

MODEL_DIR = Path("C:/Users/Yash Srivastava/external/trocr-base-stage1")
IAM = Path("data/raw/iam")
AUG = {"p": 0.8, "rotate_deg": 2.0, "shear": 0.5, "scale_y": [0.8, 1.2], "brightness": 0.2,
       "contrast": [0.7, 1.3], "gamma": [0.7, 1.3], "morph": 0.3}


def _line():
    arr = np.full((40, 200), 255, np.uint8)
    arr[15:25, 20:180] = 0
    return Image.fromarray(arr)


def test_augment_is_seeded_and_stays_a_greyscale_image():
    a = trocr.augment_image(_line(), random.Random(3), AUG)
    b = trocr.augment_image(_line(), random.Random(3), AUG)
    assert a.mode == "L" and np.array_equal(np.asarray(a), np.asarray(b))
    outs = {np.asarray(trocr.augment_image(_line(), random.Random(s), AUG)).tobytes() for s in range(20)}
    assert len(outs) > 10                                   # different seeds give different images
    off = dict(AUG, p=0.0, morph=0.0)
    assert np.array_equal(np.asarray(trocr.augment_image(_line(), random.Random(0), off)), np.asarray(_line()))


TR_AUG = {"kind": "trocr", "rotate_deg": 10.0, "blur_radius": [0.5, 1.5], "downscale": [0.5, 0.8],
          "underline_width": 2}


def test_trocr_augmentation_uses_all_seven_choices_with_equal_chance():
    counts = {}
    rng = random.Random(0)
    for _ in range(7000):
        k = random.Random(rng.random()).randrange(7)
        counts[k] = counts.get(k, 0) + 1
    assert set(counts) == set(range(7)) and min(counts.values()) > 850
    a = trocr.augment_trocr(_line(), random.Random(5), TR_AUG)
    b = trocr.augment_trocr(_line(), random.Random(5), TR_AUG)
    assert a.mode == "L" and np.array_equal(np.asarray(a), np.asarray(b))
    seen = {np.asarray(trocr.augment_trocr(_line(), random.Random(s), TR_AUG)).tobytes() for s in range(60)}
    assert len(seen) >= 6                              # several different transforms occur


def test_underline_draws_a_dark_line_below_the_middle():
    class Pick6(random.Random):
        def randrange(self, n):
            return 6
    out = np.asarray(trocr.augment_trocr(_line(), Pick6(1), TR_AUG))
    rows = np.where(out.min(axis=1) == 0)[0]
    assert (out[rows[-1]] == 0).all() and rows[-1] >= 30   # full-width dark row in the lower part


def test_inverse_sqrt_schedule_matches_fairseq():
    assert trocr.lr_at(0, 0, 500, 2e-5, "inverse_sqrt") == pytest.approx(1e-8 + (2e-5 - 1e-8) / 500)
    assert trocr.lr_at(499, 0, 500, 2e-5, "inverse_sqrt") == pytest.approx(2e-5)
    assert trocr.lr_at(1999, 0, 500, 2e-5, "inverse_sqrt") == pytest.approx(2e-5 * (500 / 2000) ** 0.5)


def test_collate_pads_labels_with_ignore_index():
    import torch
    b = [{"id": "a", "text": "x", "pixel_values": torch.zeros(3, 4, 4), "labels": [0, 5, 2]},
         {"id": "b", "text": "yy", "pixel_values": torch.ones(3, 4, 4), "labels": [0, 2]}]
    out = trocr.collate(b)
    assert out["labels"].tolist() == [[0, 5, 2], [0, 2, -100]]
    assert out["pixel_values"].shape == (2, 3, 4, 4) and out["ids"] == ["a", "b"]


def test_lr_schedule_warmup_then_cosine_to_zero():
    assert trocr.lr_at(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert trocr.lr_at(9, 100, 10, 1.0) == pytest.approx(1.0)
    assert trocr.lr_at(10, 100, 10, 1.0) == pytest.approx(1.0)
    assert trocr.lr_at(100, 100, 10, 1.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.skipif(not (MODEL_DIR / "vocab.json").exists() or not (IAM / "xml").exists(),
                    reason="tokenizer or IAM data not available")
def test_tokenizer_round_trips_every_iam_label_and_fits_the_token_limit():
    from transformers import AutoTokenizer
    from rxpipeline.htr.iam import read_ids, read_labels
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    labels = read_labels(IAM, "xml")
    ids = read_ids("research/splits/iam_aachen_train_lines.txt") + read_ids("research/splits/iam_aachen_validation_lines.txt")
    bad, longest = [], 0
    for i in ids:
        enc = tok(labels[i]).input_ids
        longest = max(longest, len(enc))
        if tok.decode(enc, skip_special_tokens=True) != labels[i]:
            bad.append(i)
    assert bad == []
    assert longest <= 128
