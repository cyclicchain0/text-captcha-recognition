# Text Captcha Recognition

Lightweight text-captcha recognition: a configurable synthetic data generator, simple baselines, and small models that train in minutes.


## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run the tests with `pip install -e ".[dev]"` and `pytest`.

## Generating data

A captcha style is described by a YAML config (text length, charset, case sensitivity, image size, fonts, rotation, colors, noise). Presets are in `configs/`: `easy`, `medium`, `hard`. Copy one and edit it for your own style.

```bash
# preview grid with labels
python scripts/generate_dataset.py --config configs/medium.yaml --grid preview.png

# dataset: images/, labels.csv, and a copy of the config
python scripts/generate_dataset.py --config configs/medium.yaml --num 10000 --out data/medium_val --seed 1
```

Each sample is a function of (config, seed, index), so the same command always gives the same dataset. With `case_sensitive: false`, letters are drawn in random case and labelled in lowercase. Use `text.exclude` (for example `"0O1lI"`) to drop look-alike characters.

Splits: train on the fly with one seed and generate fixed validation and test folders with different seeds (for example `--seed 1` and `--seed 2`). Different seeds give different images, and the test set is never used for tuning.

Fonts: if `style.fonts_dir` is not set, common Linux system fonts are used, so output can differ between machines. Set `fonts_dir` to a folder of `.ttf`/`.otf` files for fully portable results.
