"""Headless end-to-end GUI test: real widgets, real workers, real algorithms."""
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests.conftest import make_phantom  # noqa: E402
from tests.gui_helpers import make_window, wait, wait_pools, wait_until  # noqa: E402
from utils.file_manager import save_image  # noqa: E402


@pytest.fixture(scope="module")
def gui(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gui")
    win, state = make_window(tmp / "settings.json")
    wait_pools()
    yield win, state, tmp
    win.close()


def test_startup_and_navigation(gui):
    win, state, _ = gui
    for key in win.pages:
        win.navigate(key, animate=False)
        wait(30)
        assert win.stack.currentWidget() is win.pages[key]
        assert win.nav.buttons[key].isChecked()


def test_invalid_image_is_rejected(gui, monkeypatch):
    win, state, tmp = gui
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    bad = tmp / "broken.png"
    bad.write_bytes(b"nope")
    assert not win.open_image_path(str(bad))
    assert shown and "decoded" in shown[0]
    assert not win.open_image_path(str(tmp / "x.gif"))


def test_load_process_history_and_reset(gui):
    win, state, tmp = gui
    p = save_image(tmp / "phantom.png", make_phantom(256))
    assert win.open_image_path(str(p))
    original = state.original.copy()
    proc = win.pages["processing"]
    win.navigate("processing", animate=False)
    steps = [("enhancement", "clahe", {"clip_limit": 4.0}), ("noise", "gaussian", {"kernel_size": 7}),
             ("edges", "canny", {}), ("threshold", "otsu", {}), ("morphology", "closing", {}),
             ("components", "connected_components", {})]
    for stage, op, params in steps:
        proc.select_stage(stage)
        proc.select_operation(op)
        proc.params.set_values(params)
        proc.apply()
        wait_pools()
    ok = [e for e in state.history.entries if e.status == "success"]
    assert [e.op_id for e in ok] == [s[1] for s in steps]
    assert ok[0].params["clip_limit"] == 4.0
    assert np.array_equal(state.original, original)          # original never changed
    assert state.history.completed_stages() >= {"enhancement", "noise", "edges", "threshold", "morphology",
                                                "components"}
    # pipeline chaining: each op consumed the previous output
    assert [e.input_ref for e in ok] == [-1, 0, 1, 2, 3, 4]
    state.select_history(1)
    assert state.working_label().startswith("#2")
    state.reset_to_original()
    assert state.working_image() is state.original
    assert state.operations_run == len(steps)


def test_live_preview_is_not_recorded(gui):
    win, state, _ = gui
    proc = win.pages["processing"]
    n = len(state.history.entries)
    proc.live_cb.setChecked(True)
    proc.select_stage("threshold")
    proc.select_operation("binary_threshold")
    proc.params.set_values({"threshold": 90}, emit=True)
    assert wait_until(lambda: proc.preview is not None, 10)
    assert proc.preview[1]["threshold"] == 90
    assert len(state.history.entries) == n


def test_comparison_and_results_pages(gui):
    win, state, _ = gui
    win.navigate("comparison", animate=False)
    comp = win.pages["comparison"]
    labels = [l for l, _, _ in comp.items]
    assert labels[0] == "Original MRI" and any("Thresholded" in l for l in labels)
    assert not any(k == "ai" for _, k, _ in comp.items)      # no fake AI results
    comp.mode.set_current("Multi-stage grid")
    wait(100)
    win.navigate("results", animate=False)
    res = win.pages["results"]
    assert res.eval_btn.isEnabled() is False                  # no ground truth → no metrics
    assert state.evaluation is None


def test_ground_truth_evaluation(gui, monkeypatch):
    win, state, tmp = gui
    from PySide6.QtWidgets import QFileDialog
    res = win.pages["results"]
    gt = (make_phantom(256) > 150).astype(np.uint8) * 255
    gp = save_image(tmp / "gt.png", gt)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(gp), ""))
    res.load_gt()
    assert state.ground_truth is not None and res.eval_btn.isEnabled()
    idx = next(i for i, (n, _) in enumerate(res._sources) if "thresholding" in n)
    res.pred_source.setCurrentIndex(idx)
    res.compute_eval()
    assert state.evaluation and 0.0 <= float(state.evaluation["Dice coefficient"]) <= 1.0


def test_pdf_and_exports(gui, monkeypatch):
    win, state, tmp = gui
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from PySide6.QtGui import QDesktopServices
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda *a, **k: True)
    res = win.pages["results"]
    pdf = tmp / "report.pdf"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(pdf), ""))
    state.select_history(len(state.history.entries) - 1)
    res.export_pdf()
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    from pypdf import PdfReader
    text = "".join(pg.extract_text() for pg in PdfReader(str(pdf)).pages)
    assert "Dice coefficient" in text and "YOLO segmentation was not run" in text
    res._export_all()
    folders = [d for d in Path(state.settings.get("export_dir")).iterdir() if d.is_dir()]
    files = {f.name.split("_", 1)[-1] for f in folders[-1].iterdir()}
    assert {"processed.png", "comparison.png", "histogram.png", "report.pdf"} <= files


def test_missing_model_state_in_ui(gui):
    win, state, _ = gui
    from core.segmentation import ModelState
    if state.model.state == ModelState.MISSING_WEIGHTS:
        yolo = win.pages["yolo"]
        assert not yolo.run_btn.isEnabled()
        assert yolo.missing_banner.isVisibleTo(yolo)


@pytest.mark.skipif(not os.environ.get("YOLO_PIPELINE_TEST_WEIGHTS"), reason="no pipeline test weights")
def test_yolo_page_end_to_end_with_test_weights(gui):
    """Drives the YOLO page with a generic checkpoint (code-path test only)."""
    win, state, tmp = gui
    import cv2
    import ultralytics
    bus = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    assert win.open_image_path(str(bus))
    state.model.load(weights_path=os.environ["YOLO_PIPELINE_TEST_WEIGHTS"], device_pref="cpu")
    state.model_changed.emit()
    win.navigate("yolo", animate=False)
    yolo = win.pages["yolo"]
    assert yolo.run_btn.isEnabled()
    yolo.run_inference()
    assert wait_until(lambda: state.segmentation is not None, 60)
    seg = state.displayed_segmentation()
    assert seg.count > 0 and yolo.det_table.rowCount() == seg.count
    assert state.segmentations_run == 1
    # raising the threshold filters without re-running
    yolo.conf.setValue(90)
    wait(50)
    assert state.displayed_segmentation().count <= seg.count
    yolo.conf.setValue(1)    # lowering below the inference threshold triggers a real re-run
    assert wait_until(lambda: state.segmentations_run == 2, 60)
    win.navigate("results", animate=False)
    assert any(k == "ai" for _, k, _ in state.stage_results())
