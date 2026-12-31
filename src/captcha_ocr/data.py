"""Datasets that yield (PIL image, label). Neither needs torch."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from .generator import CaptchaGenerator


class FolderDataset:
    """A folder with labels.csv (columns: filename,label) and the images it points to.

    This is the format written by scripts/generate_dataset.py, and also the
    format to use for real captchas.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / "labels.csv", newline="", encoding="utf-8") as f:
            self.items = [(row["filename"], row["label"]) for row in csv.DictReader(f)]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[Image.Image, str]:
        name, label = self.items[i]
        with Image.open(self.root / name) as im:
            return im.copy(), label


class GeneratedDataset:
    """Samples rendered on demand. Index i is always the same image for a given config and seed."""

    def __init__(self, generator: CaptchaGenerator, num: int, start: int = 0):
        self.generator, self.num, self.start = generator, num, start

    def __len__(self) -> int:
        return self.num

    def __getitem__(self, i: int) -> tuple[Image.Image, str]:
        if not 0 <= i < self.num:
            raise IndexError(i)
        return self.generator.sample(self.start + i)
