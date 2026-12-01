"""
Loader for RxHandBD (Handwritten Prescription Word Image Dataset).

CONFIRMED layout (from the actual downloaded folder):

    rxhandbd/
        Train_Set/
            P0001.jpg
            ...
        Test_Set/
            P0001.jpg
            ...
        Train_Label.csv     # note: singular "Label" (dataset's own naming, not a typo here)
        Test_Labels.csv

Column names in the CSVs weren't confirmed yet, so this loader auto-detects
the filename column and the text/label column from a list of common
candidates (case-insensitive). If it still raises a KeyError, the error
message will print the actual CSV headers — add the exact header to the
candidate lists below and re-run.
"""

import csv
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional

from PIL import Image
from torch.utils.data import Dataset


# Candidate column names, in priority order. Extend these if your CSV
# uses something not listed here.
FILENAME_COLUMN_CANDIDATES = ["images", "filename", "file_name", "image", "image_name", "img", "file"]
TEXT_COLUMN_CANDIDATES = ["text", "label", "word", "transcription", "word_text", "gt_text"]


@dataclass
class UnifiedRecord:
    sample_id: str
    source_dataset: str
    level: str
    image_path: str
    transcription: str
    generic_name: Optional[str]
    official_split: str
    image_sha1: Optional[str] = None


class RxHandBDDataset(Dataset):

    SOURCE_NAME = "RxHandBD"

    # (image_folder, labels_csv, split_label) — matches the confirmed download
    _SPLIT_CONFIG = [
        ("Train_Set", "Train_Label.csv", "train"),
        ("Test_Set", "Test_Labels.csv", "test"),
    ]

    def __init__(
        self,
        root_dir: str,
        split: Optional[str] = None,   # None = all, else "train"/"test"
        load_images: bool = False,
        transform=None,
    ):
        self.root_dir = Path(root_dir)
        self.load_images = load_images
        self.transform = transform

        records: List[UnifiedRecord] = []
        for image_folder, labels_filename, split_label in self._SPLIT_CONFIG:
            if split is not None and split != split_label:
                continue
            records.extend(
                self._load_split(
                    images_dir=self.root_dir / image_folder,
                    labels_csv=self.root_dir / labels_filename,
                    split_label=split_label,
                )
            )
        self.records = records

    def _find_column(self, fieldnames, candidates, role):
        lower_map = {name.strip().lower(): name for name in fieldnames}
        for candidate in candidates:
            if candidate in lower_map:
                return lower_map[candidate]
        raise KeyError(
            f"Could not find a {role} column. CSV headers were: {fieldnames}. "
            f"Add the correct header to the candidate list in rxhandbd.py."
        )

    def _load_split(self, images_dir: Path, labels_csv: Path, split_label: str) -> List[UnifiedRecord]:
        if not labels_csv.exists():
            raise FileNotFoundError(f"Expected label file at {labels_csv}")
        if not images_dir.exists():
            raise FileNotFoundError(f"Expected image folder at {images_dir}")

        records = []
        with open(labels_csv, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            filename_col = self._find_column(reader.fieldnames, FILENAME_COLUMN_CANDIDATES, "filename")
            text_col = self._find_column(reader.fieldnames, TEXT_COLUMN_CANDIDATES, "text")

            for row in reader:
                filename = row[filename_col].strip()
                text = row[text_col].strip()

                # some releases store the bare id (e.g. "P0001") without
                # the .jpg extension — handle both cases
                if not Path(filename).suffix:
                    filename = filename + ".jpg"

                image_path = images_dir / filename

                records.append(
                    UnifiedRecord(
                        sample_id=f"rxhandbd_{split_label}_{Path(filename).stem}",
                        source_dataset=self.SOURCE_NAME,
                        level="word",
                        image_path=str(image_path),
                        transcription=text,
                        generic_name=None,
                        official_split=split_label,
                    )
                )
        return records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        item = asdict(rec)

        if self.load_images:
            img = Image.open(rec.image_path).convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            item["image"] = img

        return item

    def compute_image_hashes(self):
        for rec in self.records:
            with open(rec.image_path, "rb") as f:
                rec.image_sha1 = hashlib.sha1(f.read()).hexdigest()