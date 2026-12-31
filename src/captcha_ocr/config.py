"""Captcha style configuration, loaded from YAML.

One config describes a captcha style. The same file is used to generate data,
train and evaluate, so the model's classes always match the data.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CHARSETS = {
    "digits": "0123456789",
    "lower": "abcdefghijklmnopqrstuvwxyz",
    "upper": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "alpha": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "alnum": "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
}


@dataclass
class TextConfig:
    length: list[int] = field(default_factory=lambda: [4, 6])  # [min, max]; equal = fixed
    charset: str = "alnum"  # a name in CHARSETS, or a literal string of characters
    case_sensitive: bool = False
    exclude: str = ""  # characters to leave out (case-insensitive if case_sensitive is false)

    def alphabet(self) -> str:
        """Sorted label characters. This is what a model has to predict."""
        base = CHARSETS.get(self.charset, self.charset)
        excluded = set(self.exclude if self.case_sensitive else self.exclude.lower())
        chars = set()
        for c in base:
            key = c if self.case_sensitive else c.lower()
            if key not in excluded:
                chars.add(key)
        return "".join(sorted(chars))

    def to_label(self, text: str) -> str:
        return text if self.case_sensitive else text.lower()


@dataclass
class ImageConfig:
    width: int = 192
    height: int = 64
    color: bool = True  # false gives a grayscale image


@dataclass
class StyleConfig:
    fonts_dir: str | None = None  # None: look for common system fonts
    font_per_char: bool = False  # false: one font per image
    font_size: list[float] = field(default_factory=lambda: [28, 40])  # px, sampled per character
    rotation: float = 15.0  # max degrees either way, per character
    spacing: float = 0.0  # extra gap as a fraction of glyph width; negative overlaps
    spacing_jitter: float = 0.1  # random gap variation, same unit
    vertical_jitter: float = 0.1  # fraction of image height
    char_colors: str = "random"  # "mono" (one color per image) or "random" (per character)
    min_contrast: float = 0.35  # minimum luminance difference between text and background
    backgrounds: list[str] = field(default_factory=lambda: ["plain", "gradient"])
    dark_prob: float = 0.2  # chance of a dark background with light text
    dots: int = 0  # noise dots per image
    lines: int = 0  # noise lines per image
    blur: float = 0.0  # max gaussian blur radius


@dataclass
class Config:
    text: TextConfig = field(default_factory=TextConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    style: StyleConfig = field(default_factory=StyleConfig)
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict | None) -> "Config":
        data = data or {}
        unknown = set(data) - {"text", "image", "style", "seed"}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(
            text=_build(TextConfig, data.get("text"), "text"),
            image=_build(ImageConfig, data.get("image"), "image"),
            style=_build(StyleConfig, data.get("style"), "style"),
            seed=int(data.get("seed", 0)),
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def validate(self) -> None:
        lo, hi = self.text.length
        if not 1 <= lo <= hi:
            raise ValueError(f"text.length must be [min, max] with 1 <= min <= max, got {self.text.length}")
        if not self.text.alphabet():
            raise ValueError("text.charset minus text.exclude leaves no characters")
        flo, fhi = self.style.font_size
        if not 0 < flo <= fhi:
            raise ValueError(f"style.font_size must be [min, max] with 0 < min <= max, got {self.style.font_size}")
        if self.style.char_colors not in ("mono", "random"):
            raise ValueError("style.char_colors must be 'mono' or 'random'")
        bad = set(self.style.backgrounds) - {"plain", "gradient"}
        if bad or not self.style.backgrounds:
            raise ValueError("style.backgrounds must be a non-empty list of 'plain' / 'gradient'")


def _build(cls, data: dict | None, name: str):
    data = data or {}
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown keys in '{name}': {sorted(unknown)}")
    return cls(**data)
