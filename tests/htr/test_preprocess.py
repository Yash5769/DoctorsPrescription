import numpy as np
import pytest
from PIL import Image

from rxpipeline.htr import preprocess as P


def synthetic_line(angle=0.0):
    a = np.full((60, 400), 255, dtype=np.uint8)
    a[28:34, 20:380] = 40  # a thick horizontal stroke
    if angle:
        a = np.asarray(Image.fromarray(a).rotate(angle, resample=Image.BILINEAR, fillcolor=255), dtype=np.uint8)
    return a


def test_all_ops_keep_shape_dtype():
    a = synthetic_line()
    for name in P.OPERATIONS:
        b = P.apply_ops(a, [name])
        assert b.dtype == np.uint8 and b.ndim == 2 and b.shape == a.shape, name


def test_binarize_gives_two_levels_and_keeps_ink():
    b = P.binarize(synthetic_line())
    assert set(np.unique(b)) <= {0, 255}
    assert (b == 0).sum() > 0 and b[30, 100] == 0 and b[5, 5] == 255


def test_otsu_separates_two_modes():
    a = np.concatenate([np.full(500, 30), np.full(500, 220)]).astype(np.uint8).reshape(10, 100)
    assert 30 <= P.otsu_threshold(a) < 220


def test_stretch_maps_background_to_white_and_darkens_faint_ink():
    a = np.full((40, 200), 250, dtype=np.uint8)
    a[10:30, 50:60] = 150  # faint ink
    b = P.stretch(a)
    assert b[0, 0] == 255 and b[20, 55] < a[20, 55]


def test_stretch_leaves_flat_image_alone():
    a = np.full((10, 10), 255, dtype=np.uint8)
    assert np.array_equal(P.stretch(a), a)


@pytest.mark.parametrize("angle", [-3.0, 2.0, 4.0])
def test_deskew_recovers_rotation(angle):
    est = P.estimate_skew(synthetic_line(angle))
    assert abs(est + angle) <= 0.5  # applying `est` undoes the rotation


def test_deskew_noop_on_straight_line():
    a = synthetic_line()
    assert np.array_equal(P.deskew(a), a)


def test_resize_keeps_aspect_and_caps_width():
    a = np.zeros((120, 1200), dtype=np.uint8)
    assert P.resize_to_height(a, 60, 10_000).shape == (60, 600)
    assert P.resize_to_height(a, 60, 300).shape == (60, 300)


def test_unknown_operation_rejected():
    with pytest.raises(ValueError):
        P.apply_ops(synthetic_line(), ["sharpen"])
    with pytest.raises(ValueError):
        P.validate_ops(["median", "nope"])
