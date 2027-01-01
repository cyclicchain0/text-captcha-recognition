import csv

import pytest
from PIL import Image

from captcha_ocr.config import Config
from captcha_ocr.data import FolderDataset, GeneratedDataset
from captcha_ocr.evaluate import evaluate
from captcha_ocr.generator import CaptchaGenerator
from captcha_ocr.metrics import character_error_rate, edit_distance, wilson_interval


def test_edit_distance():
    assert edit_distance("", "") == 0
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("abc", "") == 3
    assert edit_distance("kitten", "sitting") == 3


def test_cer():
    assert character_error_rate(["abc", "xy"], ["abc", "xz"]) == pytest.approx(1 / 5)


def test_wilson_interval():
    lo, hi = wilson_interval(100, 100)
    assert hi == pytest.approx(1.0) and 0.95 < lo < 0.98
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    assert wilson_interval(0, 0) == (0.0, 1.0)


def make_generator(**text):
    return CaptchaGenerator(Config.from_dict({"text": text, "seed": 5}))


def test_generator_is_reproducible():
    gen = make_generator()
    (img_a, label_a), (img_b, label_b) = gen.sample(3), gen.sample(3)
    assert label_a == label_b and img_a.tobytes() == img_b.tobytes()
    assert gen.sample(4)[0].tobytes() != img_a.tobytes()


def test_generator_respects_config():
    gen = make_generator(length=[3, 5], charset="digits", exclude="0")
    assert gen.alphabet == "123456789"
    for i in range(30):
        image, label = gen.sample(i)
        assert 3 <= len(label) <= 5 and set(label) <= set(gen.alphabet)
        assert image.size == (192, 64)


def test_case_insensitive_labels_are_lowercase():
    gen = make_generator(charset="alpha", case_sensitive=False)
    assert all(gen.sample(i)[1].islower() for i in range(30))


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        Config.from_dict({"text": {"lenght": [4, 5]}})
    with pytest.raises(ValueError):
        Config.from_dict({"text": {"charset": "digits", "exclude": "0123456789"}})


class Oracle:
    """Cheats by reading the labels it will be asked about."""

    def __init__(self, labels):
        self.labels, self.pos = labels, 0

    def predict(self, images):
        out = self.labels[self.pos:self.pos + len(images)]
        self.pos += len(images)
        return out


class Constant:
    def predict(self, images):
        return ["" for _ in images]


def test_evaluate():
    ds = GeneratedDataset(make_generator(), 20)
    labels = [ds[i][1] for i in range(len(ds))]
    perfect = evaluate(Oracle(labels), ds, batch_size=7)
    assert perfect.accuracy == 1.0 and perfect.cer == 0.0 and not perfect.errors
    wrong = evaluate(Constant(), ds)
    assert wrong.accuracy == 0.0 and wrong.cer == 1.0 and len(wrong.errors) == 20


def test_folder_dataset(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for i, label in enumerate(["ab1", "zz9"]):
        Image.new("RGB", (10, 5)).save(tmp_path / f"images/{i}.png")
        rows.append((f"images/{i}.png", label))
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label"])
        w.writerows(rows)
    ds = FolderDataset(tmp_path)
    assert len(ds) == 2 and ds[1][1] == "zz9" and ds[0][0].size == (10, 5)


def test_segment_baseline_smoke():
    from captcha_ocr.segment_baseline import SegmentBaseline

    gen = make_generator(length=[4, 4], charset="digits")
    train, test = GeneratedDataset(gen, 150), GeneratedDataset(gen, 20, start=1000)
    model = SegmentBaseline("knn").fit(train)
    assert model.aligned_fraction > 0.3
    preds = model.predict([test[i][0] for i in range(len(test))])
    assert len(preds) == 20 and all(isinstance(p, str) for p in preds)
