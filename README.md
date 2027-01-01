# Text Captcha Recognition

Lightweight text-captcha recognition: a configurable synthetic data generator, simple baselines, and small models that train in minutes.


## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Running the tests

With the virtual environment active:

```bash
pip install -e ".[dev]"
pytest
```

Without activating it, use `.venv/bin/python -m pytest`.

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

## Benchmarking

```bash
python scripts/benchmark.py --presets easy medium hard --models segment-knn segment-svm
```

Trains each model on generated captchas (config seed) and evaluates on a separate generated test set (`--test-seed`, default 2). Reports exact-match accuracy with a 95% confidence interval, character error rate and speed.

Models so far: `segment-knn` and `segment-svm`, a classical baseline that binarizes the image, splits it into characters and classifies each crop. It needs no deep learning and shows where simple methods break.

To keep the output, redirect it: `python scripts/benchmark.py > results.md`.

## Results

Defaults of `scripts/benchmark.py`: 3000 training and 1000 test captchas per preset, test seed 2, alphanumeric case-insensitive. Accuracy and error rate are deterministic and reproduce exactly on the same machine; speed varies by run.

| preset | model | exact match (95% CI) | CER | images/s |
|---|---|---|---|---|
| easy | segment-knn | 90.7% (88.7% to 92.3%) | 4.4% | ~1400 |
| easy | segment-svm | 88.6% (86.5% to 90.4%) | 4.8% | ~350 |
| medium | segment-knn | 65.0% (62.0% to 67.9%) | 25.7% | ~1500 |
| medium | segment-svm | 63.5% (60.5% to 66.4%) | 25.8% | ~200 |
| hard | segment-knn | 8.6% (7.0% to 10.5%) | 163.3% | ~1400 |
| hard | segment-svm | 8.0% (6.5% to 9.8%) | 164.9% | ~390 |

The segmentation step limits these baselines: it finds the right number of pieces for about 89% of easy, 61% of medium and 7% of hard captchas. CER above 100% means more characters were predicted than the label has. Results depend on the fonts installed on the machine (see Fonts above).
