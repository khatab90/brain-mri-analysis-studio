"""Image loading, history, metrics, segmentation helpers and PDF report tests."""
import numpy as np
import pytest

from core.history import HistoryEntry, ProcessingHistory
from core.image_loader import load_image
from core.metrics import evaluate, load_reference_mask, mask_area
from core.report_generator import ReportData, ReportImage, generate_report, histogram_png
from core.segmentation import (Detection, ModelManager, ModelState, SegmentationResult, binary_mask_image,
                               colored_mask, render_overlay)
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


# ---------- segmentation helpers (no model needed) ----------
def _fake_result(shape=(64, 64), n=1):
    dets = []
    for i in range(n):
        m = np.zeros(shape, bool)
        m[10 + i * 20:20 + i * 20, 10:30] = True
        dets.append(Detection(0, "tumor", 0.9 - 0.3 * i, (10, 10 + i * 20, 30, 20 + i * 20), m))
    return SegmentationResult(dets, shape, 12.0, {}, "CPU", 0.25, 0.7, 256)


def test_overlay_and_masks(phantom):
    res = _fake_result((256, 256), 2)
    ov = render_overlay(phantom, res, 0.5)
    assert ov.shape == (256, 256, 3)
    assert np.count_nonzero(binary_mask_image(res)) == 400
    assert colored_mask(res).any()
    assert res.filtered(0.8).count == 1


def test_empty_result_produces_no_mask(phantom):
    res = SegmentationResult([], (256, 256), 5.0, {}, "CPU", 0.25, 0.7, 256)
    assert not res.has_mask
    assert not binary_mask_image(res).any()
    ov = render_overlay(phantom, res)
    assert np.array_equal(ov[..., 0], phantom)


def test_missing_model_is_reported(tmp_path):
    mm = ModelManager()
    state = mm.quick_check(str(tmp_path))
    if state == ModelState.MISSING_WEIGHTS:
        assert "huggingface.co" in mm.message
        with pytest.raises(FileNotFoundError):
            mm.load(str(tmp_path))
    assert not mm.ready
    with pytest.raises(RuntimeError):
        mm.predict(np.zeros((8, 8), np.uint8))


# ---------- report ----------
def test_pdf_report(tmp_path, phantom):
    data = ReportData(
        image_info={"File name": "scan.png", "Dimensions": "256 × 256 px"},
        history_rows=[{"operation": "CLAHE", "params": "clip_limit=2.0, σ", "time": "3 ms", "status": "success"}],
        images=[ReportImage("Original", phantom), ReportImage("Overlay", render_overlay(phantom, _fake_result((256, 256))))],
        segmentation={"Detected regions": "1"},
        measurements={"Predicted Mask Area Percentage": "0.31 %"},
        histogram_png=histogram_png(phantom, phantom // 2),
    )
    out = generate_report(tmp_path / "r.pdf", data)
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF") and len(raw) > 5000
    from pypdf import PdfReader  # noqa: optional dependency in tests
    text = "".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "Dice and IoU were not computed" in text
    assert "Predicted Mask Area Percentage" in text
