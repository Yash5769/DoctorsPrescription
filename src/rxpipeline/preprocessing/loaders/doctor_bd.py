"""
Loader for Doctor's Handwritten Prescription BD (medicine-name recognition,
78 medicine names -> generic names).

CONFIRMED layout (from the actual downloaded folder):

    doctor_bd/
        Training/
            training_words/
                0.png
                1.png
                ...
            training_labels.csv
        Validation/
            validation_words/
                ...
            validation_labels.csv
        Testing/
            testing_words/
                0.png
                ...
            testing_labels.csv

Note: the label CSV sits one level UP from the images subfolder
(e.g. Testing/testing_labels.csv, not Testing/testing_words/testing_labels.csv).

CSV column names weren't confirmed yet, so this loader auto-detects the
filename/medicine-name/generic-name columns from common candidates
(case-insensitive). If it raises a KeyError, the error message prints the
actual CSV headers — add the exact header to the candidate lists below.
"""

import csv
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional

from PIL import Image
from torch.utils.data import Dataset


FILENAME_COLUMN_CANDIDATES = ["image", "image_name", "filename", "file_name", "img"]
MEDICINE_COLUMN_CANDIDATES = ["medicine_name", "medicine", "drug_name", "label", "name"]
GENERIC_COLUMN_CANDIDATES = ["generic_name", "generic", "generic_drug"]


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


class DoctorPrescriptionBDDataset(Dataset):

    SOURCE_NAME = "DoctorPrescriptionBD"

    # (top_folder, words_subfolder, labels_filename, split_label) — confirmed layout
    _SPLIT_CONFIG = [
        ("Training", "training_words", "training_labels.csv", "train"),
        ("Validation", "validation_words", "validation_labels.csv", "val"),
        ("Testing", "testing_words", "testing_labels.csv", "test"),
    ]

    def __init__(
        self,
        root_dir: str,
        split: Optional[str] = None,   # None = all, else "train"/"val"/"test"
        load_images: bool = False,
        transform=None,
    ):
        self.root_dir = Path(root_dir)
        self.load_images = load_images
        self.transform = transform

        records: List[UnifiedRecord] = []
        for top_folder, words_subfolder, labels_filename, split_label in self._SPLIT_CONFIG:
            if split is not None and split != split_label:
                continue
            top = self.root_dir / top_folder
            records.extend(
                self._load_split(
                    images_dir=top / words_subfolder,
                    labels_csv=top / labels_filename,
                    split_label=split_label,
                )
            )
        self.records = records

    def _find_column(self, fieldnames, candidates, role, required=True):
        lower_map = {name.strip().lower(): name for name in fieldnames}
        for candidate in candidates:
            if candidate in lower_map:
                return lower_map[candidate]
        if required:
            raise KeyError(
                f"Could not find a {role} column. CSV headers were: {fieldnames}. "
                f"Add the correct header to the candidate list in doctor_bd.py."
            )
        return None

    def _load_split(self, images_dir: Path, labels_csv: Path, split_label: str) -> List[UnifiedRecord]:
        if not labels_csv.exists():
            raise FileNotFoundError(f"Expected label file at {labels_csv}")
        if not images_dir.exists():
            raise FileNotFoundError(f"Expected image folder at {images_dir}")

        records = []
        with open(labels_csv, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            filename_col = self._find_column(reader.fieldnames, FILENAME_COLUMN_CANDIDATES, "filename")
            medicine_col = self._find_column(reader.fieldnames, MEDICINE_COLUMN_CANDIDATES, "medicine_name")
            generic_col = self._find_column(
                reader.fieldnames, GENERIC_COLUMN_CANDIDATES, "generic_name", required=False
            )

            for row in reader:
                filename = row[filename_col].strip()
                medicine_name = row[medicine_col].strip()
                generic_name = row[generic_col].strip() if generic_col else None

                if not Path(filename).suffix:
                    filename = filename + ".png"

                image_path = images_dir / filename

                records.append(
                    UnifiedRecord(
                        sample_id=f"doctorbd_{split_label}_{Path(filename).stem}",
                        source_dataset=self.SOURCE_NAME,
                        level="word",
                        image_path=str(image_path),
                        transcription=medicine_name,
                        generic_name=generic_name,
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