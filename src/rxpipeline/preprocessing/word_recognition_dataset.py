"""
PyTorch Dataset for CTC-based word recognition, reading records from the
unified manifest.jsonl produced by merge_datasets.py.

Images are resized to a fixed height, width scaled proportionally, capped
at max_width, and padded (white) to the batch's max width in the collate
function — so batches contain variable-width images, not one fixed size.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Optional

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from rxpipeline.preprocessing.vocab import CTCVocab


def load_manifest(manifest_path: str) -> List[Dict]:
    records = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def make_splits(records: List[Dict], val_fraction: float = 0.1, seed: int = 42):
    """
    RxHandBD ships only train/test (no val), so carve a fixed-seed
    val_fraction off its 'train' records. Doctor's BD already has its own
    'val' split, which is kept as-is. Returns (train, val, test).
    """
    rng = random.Random(seed)

    train, val, test = [], [], []
    rx_train_pool = [r for r in records if r["source_dataset"] == "RxHandBD" and r["official_split"] == "train"]
    rx_test = [r for r in records if r["source_dataset"] == "RxHandBD" and r["official_split"] == "test"]

    rx_train_pool = rx_train_pool[:]  # copy before shuffling
    rng.shuffle(rx_train_pool)
    n_val = int(len(rx_train_pool) * val_fraction)
    val.extend(rx_train_pool[:n_val])
    train.extend(rx_train_pool[n_val:])
    test.extend(rx_test)

    for split_name, bucket in [("train", train), ("val", val), ("test", test)]:
        bucket.extend(
            r for r in records
            if r["source_dataset"] == "DoctorPrescriptionBD" and r["official_split"] == split_name
        )

    return train, val, test


class WordRecognitionDataset(Dataset):
    def __init__(
        self,
        records: List[Dict],
        vocab: CTCVocab,
        img_height: int = 64,
        max_width: int = 512,
        augment: bool = False,
    ):
        self.records = records
        self.vocab = vocab
        self.img_height = img_height
        self.max_width = max_width
        self.augment = augment
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    def __len__(self):
        return len(self.records)

    def _resize_keep_aspect(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        new_w = max(1, int(w * (self.img_height / h)))
        new_w = min(new_w, self.max_width)
        return img.resize((new_w, self.img_height), Image.BILINEAR)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["image_path"]).convert("RGB")
        img = self._resize_keep_aspect(img)

        if self.augment:
            # mild augmentation only — heavy distortion risks changing
            # character identity, which corrupts the CTC label
            if random.random() < 0.3:
                img = ImageOps.autocontrast(img)

        img_tensor = self.normalize(self.to_tensor(img))
        label_ids = torch.tensor(self.vocab.encode(rec["transcription"]), dtype=torch.long)

        return {
            "image": img_tensor,          # (3, H, W) — W varies per-sample
            "label_ids": label_ids,       # (L,) — L varies per-sample
            "text": rec["transcription"],
            "sample_id": rec["sample_id"],
        }


def ctc_collate_fn(batch: List[Dict]):
    """
    Pads images to the batch's max width (right-padded with the normalized
    'white' value) and concatenates labels for CTC, which expects one flat
    target tensor plus per-sample lengths rather than a padded label tensor.
    """
    max_width = max(item["image"].shape[-1] for item in batch)
    img_height = batch[0]["image"].shape[1]

    padded_images = []
    for item in batch:
        img = item["image"]
        pad_width = max_width - img.shape[-1]
        if pad_width > 0:
            # pad value ~1.0 after normalization corresponds to white background
            img = torch.nn.functional.pad(img, (0, pad_width), value=1.0)
        padded_images.append(img)

    images = torch.stack(padded_images)  # (B, 3, H, max_width)

    labels = torch.cat([item["label_ids"] for item in batch])
    label_lengths = torch.tensor([len(item["label_ids"]) for item in batch], dtype=torch.long)
    texts = [item["text"] for item in batch]
    sample_ids = [item["sample_id"] for item in batch]

    return {
        "images": images,
        "labels": labels,
        "label_lengths": label_lengths,
        "texts": texts,
        "sample_ids": sample_ids,
    }