"""Image loading, history, metrics, classifier helpers and PDF report tests."""
import numpy as np
import pytest

from core.history import HistoryEntry, ProcessingHistory
from core.image_loader import load_image
from core.metrics import evaluate, load_reference_mask, mask_area
from core.report_generator import ReportData, ReportImage, generate_report, histogram_png
from core.classification import (CLASSES, ClassificationResult, ModelManager, ModelState, attention_mask,
                                  cam_to_original, heatmap_image, model_input, probability_chart, render_overlay,
                                  square_resize, to_gray_l)
from utils.file_manager import save_image
from utils.validators import ImageValidationError


# ---------- loading ----------
@pytest.mark.parametrize("ext", [".png", ".jpg", ".bmp", ".tif"])
def test_load_supported_formats(tmp_path, phantom, ext):
    p = save_image(tmp_path / f"scan{ext}", phantom)
    li = load_image(p)
    assert li.array.shape == phantom.shape
    assert not li.array.flags.writeable  # original is read-only
    assert "Dimensions" in li.info()


def test_load_unicode_path(tmp_path, phantom):
    p = save_image(tmp_path / "صورة_دماغ.png", phantom)
    assert load_image(p).width == 256


def test_load_16bit_tiff(tmp_path):
    img16 = (np.linspace(0, 4000, 64 * 64).reshape(64, 64)).astype(np.uint16)
    import cv2
    ok, buf = cv2.imencode(".tif", img16)
    p = tmp_path / "scan16.tif"
    buf.tofile(str(p))
    li = load_image(p)
    assert li.array.dtype == np.uint8 and li.source_dtype == "uint16" and li.notes


def test_invalid_inputs(tmp_path):
    with pytest.raises(ImageValidationError):
        load_image(tmp_path / "missing.png")
    bad = tmp_path / "fake.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageValidationError):
        load_image(bad)
    gif = tmp_path / "a.gif"
    gif.write_bytes(b"GIF89a")
    with pytest.raises(ImageValidationError, match="Unsupported"):
        load_image(gif)


# ---------- history ----------
def test_history_never_overwrites(phantom):
    h = ProcessingHistory()
    e1 = h.add(HistoryEntry(0, "a", "A", "s1", {}, -1, phantom.copy(), 1.0, "success"))
    e2 = h.add(HistoryEntry(0, "b", "B", "s2", {}, 0, phantom.copy(), 1.0, "success"))
    h.add(HistoryEntry(0, "c", "C", "s2", {}, 1, None, 1.0, "error", "boom"))
    assert [e.index for e in h.entries] == [0, 1, 2]
    assert h.current == 1  # failed entry does not become current
    h.select(0)
    assert h.current_entry() is e1
    h.reset()
    assert h.current == -1
    assert h.latest_for_stage("s2") is e2
    assert not e1.output.flags.writeable


# ---------- metrics ----------
def test_dice_iou_hand_computed():
    pred = np.zeros((10, 10), bool)
    pred[0:4, 0:5] = True        # 20 px
    truth = np.zeros((10, 10), bool)
    truth[2:6, 0:5] = True       # 20 px, overlap 10
    ev = evaluate(pred, truth)
    assert ev.tp == 10 and ev.fp == 10 and ev.fn == 10
    assert ev.dice == pytest.approx(0.5)
    assert ev.iou == pytest.approx(10 / 30)


def test_reference_mask_size_check():
    with pytest.raises(ValueError):
        load_reference_mask(np.zeros((5, 5), np.uint8), (10, 10))
    m, notes = load_reference_mask(np.zeros((5, 5), np.uint8), (10, 10), allow_resize=True)
    assert m.shape == (10, 10) and notes


def test_mask_area_percentage():
    m = np.zeros((10, 10), np.uint8)
    m[:5, :] = 255
    a = mask_area(m)
    assert a.pixels == 50 and a.percentage == pytest.approx(50.0)


# ---------- classifier helpers (no trained weights needed) ----------
def _fake_result(shape=(64, 80), cam=True):
    probs = np.array([0.7, 0.2, 0.05, 0.05])
    c = None
    if cam:
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        c = np.exp(-(((yy - shape[0] / 3) ** 2 + (xx - shape[1] / 2) ** 2) / (2 * 8.0 ** 2))).astype(np.float32)
    return ClassificationResult(probs, list(CLASSES), c, 0, shape, 12.0, 5.0, "CPU")


def test_result_properties():
    r = _fake_result()
    assert r.pred_class == "glioma" and r.pred_label == "Glioma" and r.is_tumour
    assert r.confidence == pytest.approx(0.7) and r.margin() == pytest.approx(0.5)
    assert r.ranked()[0] == ("Glioma", pytest.approx(0.7))


def test_gray_conversion_matches_pil(phantom_rgb):
    from PIL import Image
    rgb = phantom_rgb.copy()
    rgb[..., 0] //= 2                    # make it truly colour
    bgr = rgb[..., ::-1].copy()
    expected = np.asarray(Image.fromarray(rgb, "RGB").convert("L"))
    assert np.array_equal(to_gray_l(bgr), expected)


def test_square_padding_and_cam_mapping():
    img = np.full((100, 60), 200, np.uint8)            # portrait: padded left/right
    sq, (s, x0, y0) = square_resize(img)
    assert sq.shape == (256, 256) and s == 100 and (x0, y0) == (20, 0)
    assert sq[128, 2] == 0 and sq[128, 128] > 190         # black padding, bright centre
    x, geom, view = model_input(img)
    assert tuple(x.shape) == (1, 3, 224, 224) and view.shape == (224, 224)
    cam224 = np.zeros((224, 224), np.float32)
    cam224[:, 112:] = 1.0                                 # right half of the square
    cam = cam_to_original(cam224, geom, img.shape)
    assert cam.shape == (100, 60)
    assert cam[:, -5:].mean() > 0.9 and cam[:, :5].mean() < 0.1


def test_rendering(phantom):
    r = _fake_result(phantom.shape)
    ov = render_overlay(phantom, r, 0.5, outline=True)
    assert ov.shape == (256, 256, 3) and not np.array_equal(ov[..., 0], phantom)
    assert heatmap_image(r.cam).shape == (256, 256, 3)
    assert attention_mask(r, 0.5).any()
    assert probability_chart(r).shape[2] == 3
    nocam = _fake_result(phantom.shape, cam=False)
    assert attention_mask(nocam) is None
    assert render_overlay(phantom, nocam, draw_label=False)[..., 0].tolist() == phantom.tolist()


def test_missing_model_is_reported(tmp_path, monkeypatch):
    import core.classification as cls
    monkeypatch.setattr(cls, "candidate_model_paths", lambda custom=None: [tmp_path / "convnextv2_brain_tumor_fp16.pt"])
    mm = ModelManager()
    state = mm.quick_check(str(tmp_path))
    assert state == ModelState.MISSING_WEIGHTS
    assert "convnextv2_brain_tumor_fp16.pt" in mm.message
    with pytest.raises(FileNotFoundError):
        mm.load(str(tmp_path))
    assert not mm.ready
    with pytest.raises(RuntimeError):
        mm.predict(np.zeros((8, 8), np.uint8))


@pytest.fixture(scope="module")
def random_checkpoints(tmp_path_factory):
    """Untrained ConvNeXt V2 Tiny weights in both accepted file layouts (code-path test only)."""
    import torch
    from core.classification import build_model
    torch.manual_seed(0)
    sd = build_model(4).state_dict()
    d = tmp_path_factory.mktemp("ck")
    fp16 = d / "app_fp16.pt"
    torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in sd.items()},
                "classes": list(CLASSES), "img_size": 224}, fp16)
    train = d / "best.pt"
    torch.save({"model": sd, "classes": list(CLASSES), "img_size": 224, "epoch": 9,
                "val_metrics": {"acc": np.float64(0.5)}}, train)      # numpy value → needs the full unpickler
    return fp16, train


def test_load_both_checkpoint_layouts_and_predict(random_checkpoints, phantom):
    for path in random_checkpoints:
        mm = ModelManager()
        info = mm.load(weights_path=path, device_pref="cpu")
        assert mm.ready and info.params_m > 20
        r = mm.predict(phantom[:, :200])                  # non-square input
        assert r.probs.shape == (4,) and abs(r.probs.sum() - 1) < 1e-5
        assert r.cam is not None and r.cam.shape == (256, 200)
        assert 0.0 <= r.cam.min() and r.cam.max() <= 1.0
        r2 = mm.predict(phantom, with_cam=False)
        assert r2.cam is None and r2.cam_ms == 0.0
    # identical weights in both layouts → (almost) identical output
    a, b = ModelManager(), ModelManager()
    a.load(weights_path=random_checkpoints[0], device_pref="cpu")
    b.load(weights_path=random_checkpoints[1], device_pref="cpu")
    pa, pb = a.predict(phantom, False).probs, b.predict(phantom, False).probs
    assert np.abs(pa - pb).max() < 2e-3


def test_wrong_checkpoint_rejected(tmp_path):
    import torch
    p = tmp_path / "bad.pt"
    torch.save({"model": {"w": torch.zeros(3)}, "classes": list(CLASSES)}, p)
    mm = ModelManager()
    with pytest.raises(Exception):
        mm.load(weights_path=p, device_pref="cpu")
    assert mm.state == ModelState.ERROR and not mm.ready


# ---------- report ----------
def test_pdf_report(tmp_path, phantom):
    data = ReportData(
        image_info={"File name": "scan.png", "Dimensions": "256 × 256 px"},
        history_rows=[{"operation": "CLAHE", "params": "clip_limit=2.0, σ", "time": "3 ms", "status": "success"}],
        images=[ReportImage("Original", phantom), ReportImage("Overlay", render_overlay(phantom, _fake_result((256, 256)))),
                ReportImage("Probabilities", probability_chart(_fake_result()))],
        classification={"Predicted class": "Glioma", "Confidence (softmax probability)": "70.00 %"},
        probabilities=[{"class": "Glioma", "probability": "70.00 %"}, {"class": "Meningioma", "probability": "20.00 %"}],
        histogram_png=histogram_png(phantom, phantom // 2),
    )
    out = generate_report(tmp_path / "r.pdf", data)
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF") and len(raw) > 5000
    from pypdf import PdfReader  # noqa: optional dependency in tests
    text = "".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "Dice and IoU were not computed" in text
    assert "Classification result" in text and "Glioma" in text and "not a segmentation" in text
