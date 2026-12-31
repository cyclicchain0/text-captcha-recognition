"""Rule-based text-captcha renderer.

Every sample is a pure function of (config, seed, index), so datasets are
reproducible and any sample can be regenerated on its own.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import Config

_BICUBIC = Image.Resampling.BICUBIC

# Latin font families commonly present on Linux systems. Used only when
# style.fonts_dir is not set. Pass a fonts_dir for results that do not depend
# on the machine.
_SYSTEM_FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts", "~/.local/share/fonts"]
_SYSTEM_FONT_RE = re.compile(
    r"^(DejaVu(Sans|Serif)(Condensed)?(-Bold)?|Liberation(Sans|Serif|Mono)-(Regular|Bold)"
    r"|Nimbus(Sans|Roman)-(Regular|Bold)|URWGothic-(Book|Demi)|C059-(Roman|Bold)|P052-(Roman|Bold))\.(ttf|otf)$"
)


def find_fonts(fonts_dir: str | None) -> list[Path]:
    if fonts_dir:
        found = sorted(p for p in Path(fonts_dir).expanduser().rglob("*") if p.suffix.lower() in (".ttf", ".otf"))
        if not found:
            raise FileNotFoundError(f"no .ttf/.otf fonts in {fonts_dir}")
        return found
    found = []
    for d in _SYSTEM_FONT_DIRS:
        d = Path(d).expanduser()
        if d.is_dir():
            found += [p for p in d.rglob("*") if _SYSTEM_FONT_RE.match(p.name)]
    found = sorted(set(found))
    if not found:
        raise FileNotFoundError("no usable system fonts found; set style.fonts_dir to a folder of .ttf/.otf files")
    return found


def _luminance(rgb) -> float:
    r, g, b = (v / 255 for v in rgb)
    return 0.299 * r + 0.587 * g + 0.114 * b


class CaptchaGenerator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.alphabet = cfg.text.alphabet()
        self._render_chars = self.alphabet if cfg.text.case_sensitive else self.alphabet + self.alphabet.upper()
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.fonts = [p for p in find_fonts(cfg.style.fonts_dir) if self._covers(p)]
        if not self.fonts:
            raise RuntimeError("none of the available fonts can render the configured charset")

    def _font(self, path: Path, size: float) -> ImageFont.FreeTypeFont:
        key = (str(path), max(8, int(round(size))))
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(key[0], key[1])
        return self._font_cache[key]

    def _covers(self, path: Path) -> bool:
        try:
            font = ImageFont.truetype(str(path), 32)
            return all(font.getmask(c).getbbox() is not None for c in self._render_chars)
        except OSError:
            return False

    # ------------------------------------------------------------------ public

    def sample(self, index: int) -> tuple[Image.Image, str]:
        """Return (image, label) for a given index."""
        rng = np.random.default_rng([self.cfg.seed, index])
        s, W, H = self.cfg.style, self.cfg.image.width, self.cfg.image.height

        n = int(rng.integers(self.cfg.text.length[0], self.cfg.text.length[1] + 1))
        label = "".join(rng.choice(list(self.alphabet), n))
        shown = [c.upper() if (c.isalpha() and not self.cfg.text.case_sensitive and rng.random() < 0.5) else c
                 for c in label]

        dark = rng.random() < s.dark_prob
        canvas, bg_lum = self._background(rng, W, H, dark)

        sizes = np.minimum(rng.uniform(s.font_size[0], s.font_size[1], n), 0.85 * H)
        shared_font = self.fonts[int(rng.integers(len(self.fonts)))]
        font_paths = [self.fonts[int(rng.integers(len(self.fonts)))] if s.font_per_char else shared_font
                      for _ in range(n)]
        mono_color = self._text_color(rng, bg_lum, dark)
        colors = [self._text_color(rng, bg_lum, dark) if s.char_colors == "random" else mono_color
                  for _ in range(n)]

        # Layout: advances at the sampled sizes, shrink everything if too wide.
        adv = np.array([self._font(p, sz).getlength(c) for p, sz, c in zip(font_paths, sizes, shown)])
        gaps = adv * (s.spacing + rng.uniform(-s.spacing_jitter, s.spacing_jitter, n))
        margin = 0.04 * W
        total = float((adv + gaps).sum())
        scale = min(1.0, (W - 2 * margin) / total)
        sizes, adv, gaps = sizes * scale, adv * scale, gaps * scale
        slack = max(0.0, W - 2 * margin - total * scale)
        x = margin + rng.uniform(0, slack)

        for ch, path, size, a, g, color in zip(shown, font_paths, sizes, adv, gaps, colors):
            tile = self._glyph(ch, path, size, color, float(rng.uniform(-s.rotation, s.rotation)))
            cy = H / 2 + rng.uniform(-s.vertical_jitter, s.vertical_jitter) * H
            canvas.paste(tile, (int(round(x + a / 2 - tile.width / 2)), int(round(cy - tile.height / 2))), tile)
            x += a + g

        self._noise(rng, canvas)
        if s.blur > 0:
            canvas = canvas.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, s.blur))))
        if not self.cfg.image.color:
            canvas = canvas.convert("L")
        return canvas, self.cfg.text.to_label(label)

    # ----------------------------------------------------------------- helpers

    def _glyph(self, ch: str, path: Path, size: float, color, angle: float) -> Image.Image:
        font = self._font(path, size)
        asc, desc = font.getmetrics()
        pad = int(size * 0.3) + 2
        tile = Image.new("RGBA", (int(font.getlength(ch)) + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((pad, pad + asc), ch, font=font, fill=(*color, 255), anchor="ls")
        return tile.rotate(angle, resample=_BICUBIC, expand=True)

    def _base_color(self, rng, dark: bool):
        lo, hi = (0, 105) if dark else (150, 255)
        return tuple(int(v) for v in rng.integers(lo, hi + 1, 3))

    def _background(self, rng, W: int, H: int, dark: bool):
        kind = self.cfg.style.backgrounds[int(rng.integers(len(self.cfg.style.backgrounds)))]
        c1 = np.array(self._base_color(rng, dark), dtype=float)
        if kind == "plain":
            arr = np.broadcast_to(c1, (H, W, 3))
            lum = _luminance(c1)
        else:
            c2 = np.array(self._base_color(rng, dark), dtype=float)
            theta = rng.uniform(0, 2 * math.pi)
            yy, xx = np.mgrid[0:H, 0:W]
            t = xx * math.cos(theta) + yy * math.sin(theta)
            t = ((t - t.min()) / max(t.max() - t.min(), 1e-6))[..., None]
            arr = c1 * (1 - t) + c2 * t
            lum = _luminance((c1 + c2) / 2)
        return Image.fromarray(arr.astype(np.uint8), "RGB"), lum

    def _text_color(self, rng, bg_lum: float, dark_bg: bool):
        lo, hi = (105, 255) if dark_bg else (0, 150)
        for _ in range(30):
            color = tuple(int(v) for v in rng.integers(lo, hi + 1, 3))
            if abs(_luminance(color) - bg_lum) >= self.cfg.style.min_contrast:
                return color
        return (255, 255, 255) if dark_bg else (0, 0, 0)

    def _noise(self, rng, canvas: Image.Image) -> None:
        W, H = canvas.size
        draw = ImageDraw.Draw(canvas)
        for _ in range(self.cfg.style.lines):
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            draw.line([(float(rng.uniform(0, W)), float(rng.uniform(0, H))),
                       (float(rng.uniform(0, W)), float(rng.uniform(0, H)))],
                      fill=color, width=int(rng.integers(1, 3)))
        for _ in range(self.cfg.style.dots):
            cx, cy, r = float(rng.uniform(0, W)), float(rng.uniform(0, H)), float(rng.uniform(0.8, 2.2))
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
