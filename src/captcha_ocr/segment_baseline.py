"""Classical baseline: binarize, split into characters, classify each crop.

No deep learning. Characters that touch, noise lines and low-contrast text break
the splitting step, which is the point of keeping this as a reference.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

CROP = 16  # crops are resized to CROP x CROP


def otsu_threshold(gray: np.ndarray) -> float:
    hist, edges = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist.astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


def foreground_mask(image: Image.Image) -> np.ndarray:
    """Boolean mask of text pixels. Text is assumed to cover less area than background."""
    gray = np.asarray(image.convert("L"), dtype=float)
    mask = gray > otsu_threshold(gray)
    return ~mask if mask.mean() > 0.5 else mask


def segment(image: Image.Image, min_area: int = 20) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Split an image into character masks, left to right. Returns (mask, (x0, y0, x1, y1))."""
    fg = foreground_mask(image)
    labels, count = ndimage.label(fg, structure=np.ones((3, 3)))
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        comp = labels[sl] == i
        if comp.sum() >= min_area:
            boxes.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop])
    if not boxes:
        return []

    # Merge pieces that overlap horizontally (dots of i and j, rotated glyph parts).
    boxes.sort()
    merged = [boxes[0]]
    for x0, y0, x1, y1 in boxes[1:]:
        px0, py0, px1, py1 = merged[-1]
        overlap = min(px1, x1) - max(px0, x0)
        if overlap > 0.5 * min(px1 - px0, x1 - x0):
            merged[-1] = [min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1)]
        else:
            merged.append([x0, y0, x1, y1])

    # Drop leftover specks: boxes far smaller than the typical character.
    typical = float(np.median([(b[2] - b[0]) * (b[3] - b[1]) for b in merged]))
    merged = [b for b in merged if (b[2] - b[0]) * (b[3] - b[1]) >= 0.15 * typical] or merged

    # Split boxes that are much wider than a typical character into equal parts.
    char_w = float(np.median([b[2] - b[0] for b in merged]))
    pieces = []
    for x0, y0, x1, y1 in merged:
        k = max(1, int(round((x1 - x0) / char_w))) if (x1 - x0) > 1.7 * char_w else 1
        edges = np.linspace(x0, x1, k + 1).round().astype(int)
        pieces += [(edges[j], y0, edges[j + 1], y1) for j in range(k) if edges[j + 1] > edges[j]]

    return [(fg[y0:y1, x0:x1], (x0, y0, x1, y1)) for x0, y0, x1, y1 in pieces]


def crop_features(mask: np.ndarray, image_height: int) -> np.ndarray:
    h, w = mask.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.uint8)
    square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = mask * 255
    pixels = np.asarray(Image.fromarray(square).resize((CROP, CROP), Image.Resampling.BILINEAR), dtype=float) / 255
    return np.concatenate([pixels.ravel(), [min(w / h, 3.0) / 3.0, h / image_height]])


class SegmentBaseline:
    """Segmentation followed by a per-character classifier ("knn" or "svm")."""

    def __init__(self, classifier: str = "svm"):
        if classifier == "knn":
            self.clf = KNeighborsClassifier(n_neighbors=3, weights="distance")
        elif classifier == "svm":
            self.clf = SVC(C=10, kernel="rbf", gamma="scale")
        else:
            raise ValueError("classifier must be 'knn' or 'svm'")
        self.aligned_fraction = 0.0

    def fit(self, dataset, num: int | None = None) -> "SegmentBaseline":
        """Learn from captchas where segmentation found exactly one piece per label character.

        Only string labels are needed, no per-character annotation.
        """
        X, y, aligned = [], [], 0
        num = min(num or len(dataset), len(dataset))
        for i in range(num):
            image, label = dataset[i]
            pieces = segment(image)
            if len(pieces) == len(label):
                aligned += 1
                X += [crop_features(m, image.height) for m, _ in pieces]
                y += list(label)
        self.aligned_fraction = aligned / num
        self.clf.fit(np.array(X), np.array(y))
        return self

    def predict(self, images: Sequence[Image.Image]) -> list[str]:
        feats, owner = [], []
        for n, image in enumerate(images):
            for mask, _ in segment(image):
                feats.append(crop_features(mask, image.height))
                owner.append(n)
        out = [""] * len(images)
        if feats:
            for n, c in zip(owner, self.clf.predict(np.array(feats))):
                out[n] += c
        return out
