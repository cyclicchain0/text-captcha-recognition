#!/usr/bin/env python
"""Generate a captcha dataset or a preview grid from a style config.

Examples:
  python scripts/generate_dataset.py --config configs/medium.yaml --num 10000 --out data/medium_val --seed 1
  python scripts/generate_dataset.py --config configs/hard.yaml --grid preview.png
"""

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from captcha_ocr.config import Config
from captcha_ocr.generator import CaptchaGenerator


def write_dataset(gen: CaptchaGenerator, cfg: Config, num: int, start: int, out: Path) -> None:
    labels_path = out / "labels.csv"
    if labels_path.exists():
        sys.exit(f"{labels_path} already exists; choose another --out")
    (out / "images").mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for i in range(start, start + num):
            image, label = gen.sample(i)
            name = f"images/{i:07d}.png"
            image.save(out / name)
            writer.writerow([name, label])
    cfg.save(out / "config.yaml")  # keeps the dataset self-describing
    print(f"wrote {num} samples to {out}")


def write_grid(gen: CaptchaGenerator, n: int, start: int, cols: int, path: Path) -> None:
    samples = [gen.sample(start + i) for i in range(n)]
    w, h = samples[0][0].size
    cell_h = h + 16
    rows = -(-n // cols)
    grid = Image.new("RGB", (cols * (w + 8) + 8, rows * (cell_h + 8) + 8), (235, 235, 235))
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    for i, (image, label) in enumerate(samples):
        x, y = 8 + (i % cols) * (w + 8), 8 + (i // cols) * (cell_h + 8)
        grid.paste(image.convert("RGB"), (x, y))
        draw.text((x, y + h + 2), label, fill=(0, 0, 0), font=font)
    grid.save(path)
    print(f"wrote preview grid to {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="style config (YAML)")
    p.add_argument("--seed", type=int, help="override the config seed")
    p.add_argument("--start", type=int, default=0, help="first sample index")
    p.add_argument("--num", type=int, help="number of samples to write (needs --out)")
    p.add_argument("--out", type=Path, help="output folder: images/ + labels.csv + config.yaml")
    p.add_argument("--grid", type=Path, help="write a preview grid image instead of / as well as a dataset")
    p.add_argument("--grid-n", type=int, default=24, help="samples in the preview grid")
    p.add_argument("--grid-cols", type=int, default=3)
    args = p.parse_args()

    if not args.grid and not (args.num and args.out):
        p.error("give --grid, or both --num and --out")

    cfg = Config.load(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    gen = CaptchaGenerator(cfg)
    print(f"alphabet ({len(gen.alphabet)}): {gen.alphabet} | fonts: {len(gen.fonts)}")

    if args.grid:
        write_grid(gen, args.grid_n, args.start, args.grid_cols, args.grid)
    if args.num and args.out:
        write_dataset(gen, cfg, args.num, args.start, args.out)


if __name__ == "__main__":
    main()
