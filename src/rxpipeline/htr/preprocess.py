"""
Image preprocessing operations for handwritten text lines.

Every operation takes and returns a 2-D uint8 array (0 = black ink, 255 = white
paper), so operations can be switched on and off and combined in any order. They
are options to be tested in ablations, not assumed improvements: IAM line images
are already background-cleaned, and binarisation or denoising can erase faint
strokes.

Available operations (names used in configuration files):
    stretch   contrast stretch: ink level to 0, median (background) level to 255
    median    3x3 median filter (salt-and-pepper noise)
    binarize  Otsu threshold to pure black and white
    deskew    rotate to maximise horizontal projection-profile sharpness
"""

from typing import Callable, Dict, List, Sequence

import numpy as np
from PIL import Image, ImageFilter

IMAGE_RESAMPLE = Image.LANCZOS


def load_gray(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8).copy()


def stretch(a: np.ndarray, ink_percentile: float = 0.5) -> np.ndarray:
    """Map the ink level to 0 and the median (background) level to 255."""
    lo = float(np.percentile(a, ink_percentile))
    hi = float(np.percentile(a, 50))
    if hi - lo < 1.0:
        return a
    out = (a.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def median_denoise(a: np.ndarray, size: int = 3) -> np.ndarray:
    return np.asarray(Image.fromarray(a).filter(ImageFilter.MedianFilter(size)), dtype=np.uint8)


def otsu_threshold(a: np.ndarray) -> int:
    """Otsu's method on the 256-bin histogram; returns t, ink is a <= t."""
    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 127
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    w1 = total - w0
    sum_all = (hist * levels).sum()
    sum0 = np.cumsum(hist * levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = sum0 / w0
        m1 = (sum_all - sum0) / w1
        between = w0 * w1 * (m0 - m1) ** 2
    between = np.nan_to_num(between)
    return int(np.argmax(between))


def binarize(a: np.ndarray) -> np.ndarray:
    t = otsu_threshold(a)
    return np.where(a <= t, 0, 255).astype(np.uint8)


def _rotate(a: np.ndarray, angle: float, fill: int) -> np.ndarray:
    return np.asarray(Image.fromarray(a).rotate(angle, resample=Image.BILINEAR, fillcolor=fill), dtype=np.uint8)


def estimate_skew(a: np.ndarray, max_angle: float = 5.0, step: float = 0.5, work_width: int = 400) -> float:
    """
    Rotation angle in degrees (counter-clockwise, as PIL's rotate) that makes the
    horizontal projection profile sharpest. Evaluated on a downscaled ink mask.
    """
    h, w = a.shape
    scale = min(1.0, work_width / max(w, 1))
    small = np.asarray(
        Image.fromarray(a).resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR), dtype=np.uint8
    )
    ink = (255 - small).astype(np.float32)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-6, step):
        rot = _rotate(ink.astype(np.uint8), float(angle), 0).astype(np.float32)
        rows = rot.sum(axis=1)
        score = float(np.sum(np.diff(rows) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def deskew(a: np.ndarray, max_angle: float = 5.0, step: float = 0.5) -> np.ndarray:
    angle = estimate_skew(a, max_angle, step)
    if abs(angle) < 1e-6:
        return a
    return _rotate(a, angle, 255)


def resize_to_height(a: np.ndarray, height: int, max_width: int) -> np.ndarray:
    """Scale to a fixed height keeping the aspect ratio; width is capped at max_width."""
    h, w = a.shape
    new_w = max(1, int(round(w * height / h)))
    new_w = min(new_w, max_width)
    return np.array(Image.fromarray(a).resize((new_w, height), IMAGE_RESAMPLE), dtype=np.uint8)  # writable copy


OPERATIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "stretch": stretch,
    "median": median_denoise,
    "binarize": binarize,
    "deskew": deskew,
}


def apply_ops(a: np.ndarray, ops: Sequence[str]) -> np.ndarray:
    for name in ops:
        if name not in OPERATIONS:
            raise ValueError(f"Unknown preprocessing operation '{name}'. Available: {sorted(OPERATIONS)}")
        a = OPERATIONS[name](a)
    return a


def preprocess_line(path, ops: Sequence[str], height: int, max_width: int) -> np.ndarray:
    return resize_to_height(apply_ops(load_gray(path), ops), height, max_width)


def validate_ops(ops: List[str]) -> None:
    unknown = [o for o in ops if o not in OPERATIONS]
    if unknown:
        raise ValueError(f"Unknown preprocessing operation(s) {unknown}. Available: {sorted(OPERATIONS)}")
