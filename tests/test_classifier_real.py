"""Regression test with the REAL classifier weights (skipped when the weights file is absent).

The expected predictions come from sample_data/classification_examples/README.txt, which was written by
build_tools/prepare_classifier.py in CI with the same weights. The test re-runs the application's own
loading + preprocessing path and checks that it reproduces those predictions.
"""
import re
from pathlib import Path

import pytest

from core.image_loader import load_image
from utils.paths import MODEL_FILENAME, app_dir

WEIGHTS = app_dir() / "models" / MODEL_FILENAME
SAMPLES = app_dir() / "sample_data" / "classification_examples"
LINE = re.compile(r"^(\S+): true=(\w+), model=(\w+) \(([\d.]+)%\)$")

pytestmark = pytest.mark.skipif(not WEIGHTS.is_file() or not (SAMPLES / "README.txt").is_file(),
                                reason="real classifier weights / samples not present")


def _expected():
    out = []
    for line in (SAMPLES / "README.txt").read_text(encoding="utf-8").splitlines():
        m = LINE.match(line.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3), float(m.group(4)) / 100))
    return out


@pytest.fixture(scope="module")
def model():
    from core.classification import ModelManager
    mm = ModelManager()
    mm.load(weights_path=WEIGHTS, device_pref="cpu")
    return mm


def test_samples_reproduce_ci_predictions(model):
    exp = _expected()
    assert len(exp) >= 8
    for name, _true, pred, conf in exp:
        r = model.predict(load_image(SAMPLES / name).array, with_cam=True)
        assert r.pred_class == pred, name
        assert abs(r.confidence - conf) < 0.01, (name, r.confidence, conf)
        assert r.cam is not None and 0.95 < r.cam.max() <= 1.0


def test_correct_samples_are_correct(model):
    for name, true, pred, _conf in _expected():
        if not name.startswith("misclassified_"):
            assert true == pred, name
