"""YOLO inference pipeline tests.

* test_brain_model_*: run ONLY when the real weights models/yolov11-seg-brain.pt exist
  (and BRAIN_MRI_TEST_IMAGE points to a real MRI slice for the inference test).
* test_pipeline_with_generic_weights: exercises the identical code path (load → predict →
  masks at original resolution → overlay) with any Ultralytics *-seg checkpoint given in
  YOLO_PIPELINE_TEST_WEIGHTS (e.g. yolo11n-seg.pt). This is a CODE-PATH test only; the
  application itself never uses a substitute model.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.segmentation import ModelManager, ModelState, binary_mask_image, render_overlay
from utils.paths import MODEL_FILENAME, app_dir

BRAIN = app_dir() / "models" / MODEL_FILENAME
GENERIC = os.environ.get("YOLO_PIPELINE_TEST_WEIGHTS", "")


def _sample_image() -> np.ndarray:
    import ultralytics
    p = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    return cv2.imread(str(p))


@pytest.mark.skipif(not GENERIC or not Path(GENERIC).is_file(), reason="YOLO_PIPELINE_TEST_WEIGHTS not set")
def test_pipeline_with_generic_weights():
    mm = ModelManager()
    info = mm.load(weights_path=GENERIC, device_pref="cpu")
    assert mm.state == ModelState.READY and info.task == "segment" and info.device == "cpu"
    img = _sample_image()
    h, w = img.shape[:2]
    res = mm.predict(img, conf=0.25)
    assert res.count > 0
    for d in res.detections:
        assert d.mask.shape == (h, w) and d.mask.dtype == bool and d.mask.any()
        assert 0.25 <= d.confidence <= 1.0
    assert res.inference_ms > 0
    # grayscale input is replicated to 3 channels and still works
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    res_g = mm.predict(gray, conf=0.25)
    assert res_g.image_shape == (h, w)
    ov = render_overlay(gray, res_g, 0.5)
    assert ov.shape == (h, w, 3)
    # higher threshold → filtering equals re-running (greedy NMS is top-down)
    hi = mm.predict(img, conf=0.6)
    filt = res.filtered(0.6)
    assert hi.count == filt.count
    # impossible threshold → no detections and no mask
    none = mm.predict(img, conf=0.999)
    assert none.count == 0 and not binary_mask_image(none).any()


@pytest.mark.skipif(not BRAIN.is_file(), reason="brain weights not installed in models/")
def test_brain_model_loads():
    mm = ModelManager()
    info = mm.load(device_pref="cpu")
    assert info.task == "segment"
    assert list(info.class_names.values()) == ["tumor"]


@pytest.mark.skipif(not BRAIN.is_file() or not os.environ.get("BRAIN_MRI_TEST_IMAGE"),
                    reason="brain weights or BRAIN_MRI_TEST_IMAGE not available")
def test_brain_model_inference():
    from core.image_loader import load_image
    mm = ModelManager()
    mm.load(device_pref="cpu")
    img = load_image(os.environ["BRAIN_MRI_TEST_IMAGE"]).array
    res = mm.predict(img, conf=0.25)
    assert res.image_shape == img.shape[:2]
    for d in res.detections:
        assert d.class_name == "tumor" and d.mask.shape == img.shape[:2]
