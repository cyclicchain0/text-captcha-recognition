"""Evaluation harness shared by every model, from OCR baselines to neural nets.

A model only has to provide predict(images) -> list of strings.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from PIL import Image

from .metrics import character_error_rate, wilson_interval


class Predictor(Protocol):
    def predict(self, images: Sequence[Image.Image]) -> list[str]: ...


@dataclass
class EvalResult:
    n: int
    accuracy: float  # exact match
    ci_low: float
    ci_high: float
    cer: float
    images_per_sec: float  # prediction time only, data loading excluded
    by_length: dict[int, tuple[float, int]] = field(default_factory=dict)  # length -> (accuracy, count)
    errors: list[tuple[int, str, str]] = field(default_factory=list)  # (index, label, prediction)

    def summary(self) -> str:
        lines = [
            f"samples        {self.n}",
            f"exact match    {self.accuracy:.2%}  (95% CI {self.ci_low:.2%} to {self.ci_high:.2%})",
            f"char error     {self.cer:.2%}",
            f"speed          {self.images_per_sec:.0f} images/s",
        ]
        if len(self.by_length) > 1:
            lines.append("by length      " + "  ".join(
                f"{k}: {acc:.1%} (n={cnt})" for k, (acc, cnt) in sorted(self.by_length.items())))
        return "\n".join(lines)


def evaluate(predictor: Predictor, dataset, batch_size: int = 64, max_errors: int = 50) -> EvalResult:
    labels: list[str] = []
    preds: list[str] = []
    predict_time = 0.0
    for start in range(0, len(dataset), batch_size):
        batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = [img for img, _ in batch]
        t0 = time.perf_counter()
        out = predictor.predict(images)
        predict_time += time.perf_counter() - t0
        if len(out) != len(batch):
            raise ValueError(f"predictor returned {len(out)} results for {len(batch)} images")
        preds += out
        labels += [label for _, label in batch]

    n = len(labels)
    correct = [p == l for p, l in zip(preds, labels)]
    hits = sum(correct)
    low, high = wilson_interval(hits, n)

    per_len: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for l, ok in zip(labels, correct):
        per_len[len(l)][0] += ok
        per_len[len(l)][1] += 1

    errors = [(i, l, p) for i, (l, p, ok) in enumerate(zip(labels, preds, correct)) if not ok][:max_errors]
    return EvalResult(
        n=n,
        accuracy=hits / n if n else 0.0,
        ci_low=low,
        ci_high=high,
        cer=character_error_rate(preds, labels),
        images_per_sec=n / predict_time if predict_time > 0 else float("inf"),
        by_length={k: (v[0] / v[1], v[1]) for k, v in per_len.items()},
        errors=errors,
    )
