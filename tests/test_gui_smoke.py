"""Headless end-to-end GUI test: real widgets, real workers, real algorithms."""
import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt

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
    win.navigate("comparison", animate=False)          # redirected to Results & Evaluation → Compare tab
    assert win.stack.currentWidget() is win.pages["results"]
    assert win.pages["results"].tabs.currentIndex() == 2
    comp = win.pages["results"].compare
    labels = [l for l, _, _ in comp.items]
    assert labels[0] == "Original MRI" and any("Thresholded" in l for l in labels)
    assert not any(k == "ai" for _, k, _ in comp.items)      # no fake AI results
    comp.mode.set_current("Multi-stage grid")
    wait(100)
    win.navigate("results", animate=False)
    res = win.pages["results"]
    assert res.eval_btn.isEnabled() is False                  # no ground truth → no metrics
    assert "ground-truth mask" in res.eval_btn.toolTip()      # the disabled action explains why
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
    assert "Dice coefficient" in text and ("classifier was not run" in text or "Classification result" in text)
    res._export_all()
    folders = [d for d in Path(state.settings.get("export_dir")).iterdir() if d.is_dir()]
    files = {f.name.split("_", 1)[-1] for f in folders[-1].iterdir()}
    assert {"processed.png", "comparison.png", "histogram.png", "report.pdf"} <= files


def test_missing_model_state_in_ui(gui):
    win, state, _ = gui
    from core.classification import ModelState
    if state.model.state == ModelState.MISSING_WEIGHTS:
        page = win.pages["ai"]
        assert not page.run_btn.isEnabled()
        assert page.missing_banner.isVisibleTo(page)


def _classifier_weights(tmp) -> Path:
    """The real application weights when present, otherwise untrained weights (code-path test only)."""
    from utils.paths import MODEL_FILENAME, app_dir
    real = app_dir() / "models" / MODEL_FILENAME
    if real.is_file():
        return real
    import torch
    from core.classification import CLASSES, build_model
    torch.manual_seed(0)
    p = tmp / "untrained_convnext.pt"
    torch.save({"model": build_model(4).state_dict(), "classes": list(CLASSES)}, p)
    return p


def test_classification_page_end_to_end(gui, monkeypatch):
    win, state, tmp = gui
    from PySide6.QtWidgets import QFileDialog
    from core.classification import ModelState
    if not state.model.ready:
        state.model.load(weights_path=_classifier_weights(tmp), device_pref="cpu")
        state.model_changed.emit()
    assert state.model.state == ModelState.READY
    win.navigate("ai", animate=False)
    page = win.pages["ai"]
    assert page.run_btn.isEnabled()
    page.run_inference()
    assert wait_until(lambda: state.classification is not None, 120)
    r = state.classification.result
    assert abs(r.probs.sum() - 1) < 1e-4 and r.cam is not None and r.cam.shape == state.original.shape[:2]
    assert page.s_pred.value.text() == r.pred_label
    assert state.classifications_run == 1
    for mode in ("Heatmap", "Overlay", "Original"):
        page.mode.set_current(mode)
        wait(30)
        assert page.viewer.view.has_image()
    # without Grad-CAM the heatmap views are disabled
    page.cb_cam.setChecked(False)
    page.run_inference()
    assert wait_until(lambda: state.classifications_run == 2, 120)
    assert state.classification.result.cam is None
    page.cb_cam.setChecked(True)
    page.run_inference()
    assert wait_until(lambda: state.classifications_run == 3, 120)
    # export
    out = tmp / "probs.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    page.save("probs")
    assert out.exists()
    # results: known label check
    win.navigate("results", animate=False)
    res = win.pages["results"]
    other = next(c for c in r.classes if c != state.classification.result.pred_class)
    state.set_true_label(state.classification.result.pred_class)
    wait(30)
    assert "Correct" in res.verdict.text()
    state.set_true_label(other)
    wait(30)
    assert "Incorrect" in res.verdict.text()
    state.set_true_label("")
    assert any(k == "ai" for _, k, _ in state.stage_results())
    from app.report_builder import build_report_data
    data = build_report_data(state, {"overlay": True, "heatmap": True, "probs": True})
    assert data.classification["Predicted class"] == state.classification.result.pred_label
    assert len([i for i in data.images if "Grad-CAM" in i.title or "probabilities" in i.title]) == 3


def test_six_sections_and_categories(gui):
    win, state, _ = gui
    assert list(win.pages) == ["dashboard", "image", "processing", "ai", "results", "settings"]
    from ui.processing_workspace import CATEGORIES
    assert [c[1] for c in CATEGORIES] == ["Brain MRI Tools", "Basic Processing", "Enhancement", "Noise Reduction",
                                          "Edge Detection", "Segmentation"]
    proc = win.pages["processing"]
    # accordion: only the open category's operations are listed
    proc.select_operation("nlmeans")
    listed = [proc.op_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(proc.op_list.count())]
    listed = [x for x in listed if x]
    assert "nlmeans" in listed and "skull_strip" not in listed and proc._open_cat == "D"
    proc.open_category("A")
    assert proc._open_cat == "A" and proc.op_id == "preset_mri"
    # selecting an operation shows only its own parameters
    proc.select_operation("gaussian")
    assert set(proc.params.controls) == {"kernel_size", "sigma"}
    proc.select_operation("clahe")
    assert set(proc.params.controls) == {"clip_limit", "tile_grid", "brain_only"}
    proc.select_entry("morphology")
    assert proc.op_id in ("erosion", "dilation", "opening", "closing") and proc.morph_row.isVisibleTo(proc)


def test_brain_tools_region_growing_metrics_and_clear(gui):
    win, state, _ = gui
    win.navigate("processing", animate=False)
    proc = win.pages["processing"]
    # grayscale entry is hidden for a grayscale image
    if state.original.ndim == 2:
        proc.open_category("B")
        listed = [proc.op_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(proc.op_list.count())]
        assert "grayscale" not in listed
    # quality metrics are added for enhancement steps
    proc.select_operation("nlmeans")
    proc.apply()
    wait_pools()
    e = state.history.current_entry()
    assert e.op_id == "nlmeans" and "SSIM vs input" in e.info and "PSNR vs input" in e.info
    if state.model.ready:          # AI check: classify before and after the step
        proc.controls_tabs.setCurrentIndex(1)
        proc.ai_check()
        assert wait_until(lambda: getattr(proc, "last_ai_check", None) is not None, 120)
        assert "%" in proc.ai_check_label.text()
        proc.controls_tabs.setCurrentIndex(0)
    # region growing seed from a click on the Before image
    proc.select_operation("region_growing")
    h, w = state.working_image().shape[:2]
    proc._image_clicked(w // 2, h // 2)
    assert proc.params.values()["seed_x"] == w // 2 and proc.params.values()["seed_y"] == h // 2
    proc.apply()
    wait_pools()
    assert state.history.current_entry().op_id == "region_growing"
    # the preset is one history entry listing its steps
    proc.select_operation("preset_mri")
    proc.apply()
    wait_pools()
    e = state.history.current_entry()
    assert e.op_id == "preset_mri" and "Step 4" in e.info
    # clear history keeps the original
    proc._clear_history(confirm=False)
    assert not state.history.entries and state.working_image() is state.original


def _resize(win, w, h):
    from PySide6.QtWidgets import QApplication
    win.resize(w, h)
    wait_until(lambda: (win.width(), win.height()) == (w, h), 5)
    for _ in range(3):
        QApplication.sendPostedEvents()
        wait(150)


def _diag(win, page) -> str:
    from PySide6.QtGui import QGuiApplication
    from ui.widgets.responsive import SidePanel
    scr = QGuiApplication.primaryScreen()
    parts = [f"platform={QGuiApplication.platformName()} screen={scr.geometry().getRect() if scr else None} "
             f"dpr={scr.devicePixelRatio() if scr else None} window={win.width()}x{win.height()} "
             f"page={page.width()}x{page.height()}"]
    for sp in page.findChildren(SidePanel):
        if sp.isVisible():
            parts.append(f"SidePanel {sp.width()}x{sp.height()} min={sp.minimumSizeHint().width()}x"
                         f"{sp.minimumSizeHint().height()}")
    from PySide6.QtWidgets import QWidget
    big = sorted(((c.minimumSizeHint().width(), c.minimumWidth(), type(c).__name__,
                   (c.text()[:25] if hasattr(c, "text") and callable(c.text) else ""), c.font().family(),
                   c.font().pointSizeF()) for c in page.findChildren(QWidget) if c.isVisibleTo(page)),
                 reverse=True)
    leafy = [b for b in big if b[2] not in ("QWidget", "Card", "ResponsivePane", "SidePanel", "FlowGrid",
                                             "QScrollArea", "QStackedWidget", "QTabWidget", "Collapsible")][:8]
    parts.append("largest min widths: " + "; ".join(f"{t}('{x}') min={m}/{mw} font={f} {sz}"
                                                     for m, mw, t, x, f, sz in leafy))
    return " | ".join(parts)


def test_responsive_behaviour(gui):
    win, state, _ = gui
    from tests.layout_audit import logical_size
    win.showNormal()
    win.navigate("results", animate=False)
    _resize(win, *logical_size(1920, 1080, 1.0))
    assert not win.nav.is_compact()
    assert win.pages["results"].grid.columns() == 4
    _resize(win, *logical_size(1280, 720, 1.25))       # 1024 × 497 logical
    assert win.nav.is_compact()
    win.navigate("results", animate=False)
    win.pages["results"].show_tab("summary")
    _resize(win, 800, 480)
    assert win.pages["results"].grid.columns() <= 3, _diag(win, win.pages["results"])
    _resize(win, *logical_size(1280, 720, 1.25))
    win.navigate("processing", animate=False)
    wait(300)
    proc = win.pages["processing"]
    # the accordion list fits here; exactly one of list / combos is shown
    assert proc.op_panel.isVisibleTo(proc) != proc.combo_row.isVisibleTo(proc)
    assert proc.apply_btn.isVisibleTo(proc)
    _resize(win, 800, 480)
    assert proc.combo_row.isVisibleTo(proc) and not proc.op_panel.isVisibleTo(proc)
    _resize(win, *logical_size(1280, 720, 1.25))
    win.navigate("image", animate=False)
    _resize(win, 800, 480)                             # minimum window: still side by side, panel at minimum width
    pane = win.pages["image"].pane
    assert not pane.is_stacked() and pane.side.width() <= 300
    win.resize(1500, 920)
    wait(100)


def test_layout_audit_zero_issues(gui):
    """No clipped text, cut-off widgets or horizontal scrolling on any page at the smallest and
    largest supported logical sizes."""
    win, state, tmp = gui
    from tests.layout_audit import audit_page, logical_size
    win.pages["results"].show_tab("compare")             # audit the Compare tab too
    for (w, h, sc) in ((1280, 720, 1.25), (1366, 768, 1.0), (1920, 1080, 1.5), (1920, 1080, 1.0), (0, 0, 0)):
        _resize(win, *(logical_size(w, h, sc) if w else (800, 480)))   # (0,0,0) = minimum window size
        for key in win.pages:
            win.navigate(key, animate=False)
            wait(300)
            issues = audit_page(win.pages[key], win)
            assert not issues, f"{w}x{h}@{int(sc * 100)} {key}: {issues[:3]} || {_diag(win, win.pages[key])}"
    win.resize(1500, 920)
    wait(100)


def test_fixed_screens_no_scrolling_no_zoom(gui):
    """The user asked for fixed screens: no scroll areas on any page and no image zoom."""
    win, state, _ = gui
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication, QScrollArea
    from ui.widgets.image_viewer import ImageView
    for key, page in win.pages.items():
        win.navigate(key, animate=False)
        wait(100)
        scrolls = [w for w in page.findChildren(QScrollArea) if w.isVisibleTo(page)]
        assert not scrolls, f"{key} has a scroll area"
    win.navigate("image", animate=False)
    wait(100)
    view = win.pages["image"].viewer.view
    assert isinstance(view, ImageView) and view.has_image()
    before = view.target_rect()
    ev = QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(0, 0), QPoint(0, 240), Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(view, ev)
    wait(50)
    assert view.target_rect() == before                 # the wheel does not zoom
    assert not win.pages["image"].viewer.tool_buttons    # no zoom buttons


def test_apply_shows_result_without_re_preview(gui):
    """After Apply, the view shows the applied result — live preview must not re-run the operation on it."""
    win, state, tmp = gui
    from tests.conftest import make_phantom
    from utils.file_manager import save_image
    win.open_image_path(str(save_image(tmp / "p2.png", make_phantom(128))))
    proc = win.pages["processing"]
    win.navigate("processing", animate=False)
    proc.live_cb.setChecked(True)
    proc.select_operation("otsu")
    wait_until(lambda: proc.preview is not None, 10)
    proc.apply()
    wait_pools()
    proc.select_operation("binary_threshold")   # select + immediately Apply (preview still scheduled)
    proc.apply()
    wait_pools()
    wait(400)
    assert proc.preview is None
    assert state.history.current_entry().op_id == "binary_threshold"
