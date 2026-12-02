"""
IAM line dataset driven by explicit split-ID files.

Labels can come from two sources that differ only in spacing and quote encoding
(verified in EXP-A003): "xml" (natural spacing, as in the XML text attribute) or
"lines_txt" (word-tokenised, spaces around punctuation). The choice changes CER and
especially WER, so it is a recorded setting, never an implicit default.
"""

import hashlib
import html
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from rxpipeline.htr.preprocess import preprocess_line, validate_ops
from rxpipeline.preprocessing.vocab import CTCVocab

LABEL_SOURCES = ("xml", "lines_txt")
PAD_VALUE = 255


def line_image_path(iam_root, line_id: str) -> Path:
    form = line_id.rsplit("-", 1)[0]
    return Path(iam_root) / "lines" / line_id.split("-")[0] / form / f"{line_id}.png"


def read_ids(path) -> List[str]:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def read_labels(iam_root, source: str) -> Dict[str, str]:
    if source not in LABEL_SOURCES:
        raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got '{source}'")
    iam_root = Path(iam_root)
    labels: Dict[str, str] = {}
    if source == "lines_txt":
        for raw in (iam_root / "ascii" / "lines.txt").read_text(encoding="utf-8").splitlines():
            if raw.startswith("#") or not raw.strip():
                continue
            parts = raw.split(" ", 8)
            labels[parts[0]] = parts[8].replace("|", " ")
    else:
        for f in sorted((iam_root / "xml").glob("*.xml")):
            for ln in ET.parse(f).getroot().iter("line"):
                # the XML escapes some characters twice (e.g. &amp;quot;), so unescape once more
                labels[ln.get("id")] = html.unescape(ln.get("text"))
    return labels


def build_vocab(train_ids: Sequence[str], labels: Dict[str, str]) -> CTCVocab:
    return CTCVocab.from_texts(labels[i] for i in train_ids)


def check_charset(ids: Sequence[str], labels: Dict[str, str], vocab: CTCVocab, name: str) -> None:
    unknown = {c for i in ids for c in labels[i] if c not in vocab.char2idx}
    if unknown:
        raise ValueError(f"{name} contains characters absent from the training vocabulary: {sorted(unknown)}")


def ctc_steps_needed(text: str) -> int:
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


class IamLineDataset(Dataset):
    """Preprocessed line images (uint8, fixed height) with their labels."""

    def __init__(
        self,
        iam_root,
        ids: Sequence[str],
        labels: Dict[str, str],
        vocab: CTCVocab,
        ops: Sequence[str] = (),
        height: int = 64,
        max_width: int = 1600,
        cache_dir: Optional[str] = None,
        num_threads: int = 8,
    ):
        validate_ops(list(ops))
        self.ids = list(ids)
        self.labels = [labels[i] for i in self.ids]
        self.vocab = vocab
        self.height = height
        self.max_width = max_width
        self.ops = list(ops)
        self.images = self._load(Path(iam_root), cache_dir, num_threads)
        self.widths = [im.shape[1] for im in self.images]

    def _load(self, iam_root: Path, cache_dir, num_threads) -> List[np.ndarray]:
        key = hashlib.sha1(
            "|".join([",".join(self.ids), ",".join(self.ops), str(self.height), str(self.max_width)]).encode()
        ).hexdigest()[:16]
        cache_file = Path(cache_dir) / f"iam_{key}.npz" if cache_dir else None
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file) as z:
                flat, widths = z["flat"], z["widths"]
            out, pos = [], 0
            for w in widths:
                out.append(flat[pos: pos + self.height * w].reshape(self.height, w).copy())
                pos += self.height * w
            return out

        def one(i):
            return preprocess_line(line_image_path(iam_root, i), self.ops, self.height, self.max_width)

        with ThreadPoolExecutor(num_threads) as pool:
            images = list(pool.map(one, self.ids))
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, flat=np.concatenate([im.ravel() for im in images]),
                     widths=np.array([im.shape[1] for im in images]))
        return images

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        text = self.labels[idx]
        return {
            "image": torch.from_numpy(self.images[idx]),
            "label_ids": torch.tensor(self.vocab.encode(text), dtype=torch.long),
            "text": text,
            "id": self.ids[idx],
        }


def collate(batch):
    """Right-pad images with white; labels are concatenated for CTC."""
    widths = torch.tensor([b["image"].shape[1] for b in batch], dtype=torch.long)
    h = batch[0]["image"].shape[0]
    images = torch.full((len(batch), 1, h, int(widths.max())), PAD_VALUE, dtype=torch.uint8)
    for i, b in enumerate(batch):
        images[i, 0, :, : b["image"].shape[1]] = b["image"]
    return {
        "images": images,
        "widths": widths,
        "labels": torch.cat([b["label_ids"] for b in batch]),
        "label_lengths": torch.tensor([len(b["label_ids"]) for b in batch], dtype=torch.long),
        "texts": [b["text"] for b in batch],
        "ids": [b["id"] for b in batch],
    }


def to_model_input(images_u8: torch.Tensor) -> torch.Tensor:
    """uint8 (B,1,H,W) -> float in [-1, 1]; white paper is +1, black ink is -1."""
    return (images_u8.float() / 255.0 - 0.5) / 0.5
