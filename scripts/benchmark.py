#!/usr/bin/env python
"""Train and evaluate models on generated captchas, and print a comparison table.

Training data uses the config seed, the test set uses --test-seed, so they never overlap.

Example:
  python scripts/benchmark.py --presets easy medium hard --models segment-knn segment-svm
"""

import argparse
import time

from captcha_ocr.config import Config
from captcha_ocr.data import GeneratedDataset
from captcha_ocr.evaluate import evaluate
from captcha_ocr.generator import CaptchaGenerator
from captcha_ocr.segment_baseline import SegmentBaseline

MODELS = {
    "segment-knn": lambda: SegmentBaseline("knn"),
    "segment-svm": lambda: SegmentBaseline("svm"),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--presets", nargs="+", default=["easy", "medium", "hard"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--configs-dir", default="configs")
    p.add_argument("--train-num", type=int, default=3000)
    p.add_argument("--test-num", type=int, default=1000)
    p.add_argument("--test-seed", type=int, default=2)
    args = p.parse_args()

    rows = []
    for preset in args.presets:
        cfg = Config.load(f"{args.configs_dir}/{preset}.yaml")
        train = GeneratedDataset(CaptchaGenerator(cfg), args.train_num)
        cfg.seed = args.test_seed
        test = GeneratedDataset(CaptchaGenerator(cfg), args.test_num)
        for name in args.models:
            model = MODELS[name]()
            t0 = time.perf_counter()
            model.fit(train)
            fit_s = time.perf_counter() - t0
            res = evaluate(model, test)
            note = f"segmentation aligned on {model.aligned_fraction:.0%} of train captchas" \
                if hasattr(model, "aligned_fraction") else ""
            rows.append((preset, name, res, fit_s, note))
            print(f"[{preset} / {name}] {res.accuracy:.2%} exact, {res.cer:.2%} CER, trained in {fit_s:.0f}s. {note}", flush=True)

    print("\n| preset | model | exact match (95% CI) | CER | images/s | train time |")
    print("|---|---|---|---|---|---|")
    for preset, name, r, fit_s, _ in rows:
        print(f"| {preset} | {name} | {r.accuracy:.1%} ({r.ci_low:.1%} to {r.ci_high:.1%}) "
              f"| {r.cer:.1%} | {r.images_per_sec:.0f} | {fit_s:.0f}s |")


if __name__ == "__main__":
    main()
