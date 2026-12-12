"""AI Classification page — ConvNeXt V2 tumour-type classifier with Grad-CAM explanation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMenu, QMessageBox, QProgressBar, QRadioButton, QSizePolicy, QSlider,
                               QToolButton, QVBoxLayout, QWidget)

from app import theme
from app.state import AppState, ClassificationRun
from core.classification import (CLASS_COLORS_BGR, DISPLAY, REPORTED_TEST, ModelState, heatmap_image,
                                 probability_chart)
from ui.widgets.common import Banner, Segmented, StatCard, button, label, set_role
from ui.widgets.icons import set_icon
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.responsive import ElidedLabel, FlowGrid, ResponsivePane, SidePanel, on_resize
from utils.file_manager import safe_stem, save_image, timestamp
from workers.model_worker import classify_async

DISPLAY_MODES = ["Original", "Heatmap", "Overlay"]
DISPLAY_ICONS = {"Original": "image", "Heatmap": "layers", "Overlay": "eye"}
LOW_CONFIDENCE = 0.80     # confident predictions are ~90–94 % (trained with label smoothing 0.1)


class Step(QFrame):
    """Numbered step block used in the left workflow column."""

    def __init__(self, number: int, title: str) -> None:
        super().__init__()
        self.setObjectName("Card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(12, 10, 12, 12)
        self.lay.setSpacing(7)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.badge = QLabel(str(number))
        self.badge.setProperty("role", "step")
        head.addWidget(self.badge)
        head.addWidget(label(title, "h3"), 1)
        self.right = QHBoxLayout()
        head.addLayout(self.right)
        self.lay.addLayout(head)
        self.number = number

    def set_done(self, done: bool) -> None:
        set_role(self.badge, "step-done" if done else "step")
        self.badge.setText("✓" if done else str(self.number))


class ProbabilityBars(QWidget):
    """Four horizontal bars (one per class), painted — fixed height, never scrolls."""

    ROW = 21

    def __init__(self) -> None:
        super().__init__()
        self._rows: list[tuple[str, float, tuple[int, int, int], bool]] = []
        self.setFixedHeight(self.ROW * 4 + 4)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def set_result(self, result) -> None:
        if result is None:
            self._rows = [(DISPLAY[c], 0.0, CLASS_COLORS_BGR[c], False) for c in DISPLAY]
        else:
            self._rows = [(DISPLAY.get(c, c), float(result.probs[i]), CLASS_COLORS_BGR.get(c, (150, 150, 150)),
                           i == result.pred_index) for i, c in enumerate(result.classes)]
        self.setToolTip("\n".join(f"{n}: {p * 100:.2f} %" for n, p, _c, _b in self._rows) if result else "")
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(self.font())
        fm = p.fontMetrics()
        name_w = max(fm.horizontalAdvance("Pituitary Tumor") + 10, 90)
        pct_w = fm.horizontalAdvance("100.0 %") + 8
        bar_x = name_w
        bar_w = max(20, self.width() - name_w - pct_w)
        for i, (name, prob, bgr, best) in enumerate(self._rows):
            y = 2 + i * self.ROW
            f.setBold(best)
            p.setFont(f)
            p.setPen(QColor(t["text"] if best else t["text2"]))
            p.drawText(QRectF(0, y, name_w - 6, self.ROW), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       name)
            track = QRectF(bar_x, y + 5, bar_w, self.ROW - 10)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t["border"]))
            p.drawRoundedRect(track, 4, 4)
            if prob > 0:
                p.setBrush(QColor(bgr[2], bgr[1], bgr[0]))
                p.drawRoundedRect(QRectF(bar_x, y + 5, max(3.0, bar_w * prob), self.ROW - 10), 4, 4)
            p.setPen(QColor(t["text"] if best else t["text2"]))
            p.drawText(QRectF(bar_x + bar_w, y, pct_w, self.ROW),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       f"{prob * 100:.1f} %" if self._rows and (prob or best) else "—")
        p.end()


class ClassificationPage(QWidget):
    def __init__(self, state: AppState, navigate, load_model) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.load_model = state, navigate, load_model
        self._running = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(label("AI Classification", "h2"))
        top.addStretch(1)
        self.model_badge = label("", "badge-info")
        top.addWidget(self.model_badge)
        self.model_detail = ElidedLabel("", "hint")
        self.model_detail.setMinimumWidth(60)
        top.addWidget(self.model_detail, 2)
        self.load_btn = button("  Reload model", "reset")
        self.load_btn.clicked.connect(self.load_model)
        top.addWidget(self.load_btn)
        self.settings_btn = QToolButton()
        set_icon(self.settings_btn, "settings")
        self.settings_btn.setToolTip("Model settings (weights file, device)")
        self.settings_btn.clicked.connect(lambda: self.navigate("settings"))
        top.addWidget(self.settings_btn)
        root.addLayout(top)

        side = self._build_steps()
        main = self._build_results()
        self.pane = ResponsivePane(main, side, breakpoint=650, side_min=290, side_max=340, ratio=0.28,
                                   side_first=True, stacked_height_ratio=0.46)
        root.addWidget(self.pane, 1)
        on_resize(main, lambda w: self.mode.adapt(max(140, w - 280)))

        state.model_changed.connect(self.refresh_model)
        state.image_loaded.connect(self.refresh_all)
        state.classification_changed.connect(self.refresh_view)
        state.working_changed.connect(self._update_source_label)
        self._opacity_changed(self.opacity.value())
        self.refresh_all()

    # ---------- left: workflow steps ----------
    def _build_steps(self) -> QWidget:
        side = SidePanel(spacing=8)
        st = self.state.settings

        self.step1 = Step(1, "Input image")
        self.rb_original = QRadioButton("Original (recommended)")
        self.rb_working = QRadioButton("Current working image")
        self.rb_original.setChecked(True)
        self.rb_original.setToolTip("The classifier was trained on unprocessed MRI slices, so the original image is "
                                    "recommended. A processed image can be used to see how processing changes the "
                                    "prediction.")
        grp = QButtonGroup(self)
        grp.addButton(self.rb_original)
        grp.addButton(self.rb_working)
        self.step1.lay.addWidget(self.rb_original)
        self.step1.lay.addWidget(self.rb_working)
        self.working_hint = ElidedLabel("", "hint")
        self.step1.lay.addWidget(self.working_hint)
        side.add(self.step1)
        self.source = QComboBox()      # programmatic selector (tests / automation)
        self.source.addItems(["Original image", "Current working image"])
        self.source.hide()
        self.rb_original.toggled.connect(lambda on: self.source.setCurrentIndex(0 if on else 1))
        self.source.currentIndexChanged.connect(lambda i: (self.rb_original if i == 0 else self.rb_working)
                                                .setChecked(True))

        self.step2 = Step(2, "Explanation")
        self.cb_cam = QCheckBox("Grad-CAM heatmap")
        self.cb_cam.setChecked(bool(st.get("gradcam")))
        self.cb_cam.setToolTip("Shows which regions raised the score of the predicted class (adds one backward pass)")
        self.cb_cam.toggled.connect(lambda v: st.set("gradcam", bool(v)))
        self.step2.lay.addWidget(self.cb_cam)
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnStretch(1, 1)
        self.cb_outline = QCheckBox("Outline ≥")
        self.cb_outline.setChecked(bool(st.get("cam_outline")))
        self.cb_outline.setToolTip("Draw the border of the area whose Grad-CAM value is at least this level.\n"
                                   "This is the model's attention, not the tumour boundary.")
        self.cb_outline.toggled.connect(self._outline_changed)
        self.level = QSlider(Qt.Orientation.Horizontal)
        self.level.setRange(20, 90)
        self.level.setValue(int(round(float(st.get("cam_level")) * 100)))
        self.level.valueChanged.connect(self._level_changed)
        self.level_label = label(f"{self.level.value() / 100:.2f}", "value")
        g.addWidget(self.cb_outline, 0, 0)
        g.addWidget(self.level, 0, 1)
        g.addWidget(self.level_label, 0, 2)
        self.step2.lay.addLayout(g)
        side.add(self.step2)

        self.step3 = Step(3, "Run")
        self.run_btn = button("  Classify image", "play", "primary")
        self.run_btn.setMinimumHeight(42)
        self.run_btn.clicked.connect(self.run_inference)
        self.step3.lay.addWidget(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        self.step3.lay.addWidget(self.progress)
        self.run_status = label("", "hint", wrap=True)
        self.step3.lay.addWidget(self.run_status)
        side.add(self.step3)
        side.finish()
        return side

    # ---------- right: results ----------
    def _build_results(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        w.setMinimumWidth(320)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.mode = Segmented(DISPLAY_MODES, "Overlay", icons=DISPLAY_ICONS)
        self.mode.changed.connect(lambda _m: self.refresh_view())
        bar.addWidget(self.mode)
        bar.addStretch(1)
        self.op_label = label("", "hint")
        bar.addWidget(self.op_label)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setFixedWidth(90)
        self.opacity.setToolTip("Heatmap opacity")
        self.opacity.setValue(int(round(float(self.state.settings.get("cam_opacity")) * 100)))
        self.opacity.valueChanged.connect(self._opacity_changed)
        bar.addWidget(self.opacity)
        self.save_btn = QToolButton()
        self.save_btn.setText("Save")
        self.save_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        set_icon(self.save_btn, "export")
        self.save_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        menu = QMenu(self.save_btn)
        self.act_save_overlay = menu.addAction("Save overlay…", lambda: self.save("overlay"))
        self.act_save_heat = menu.addAction("Save heatmap…", lambda: self.save("heatmap"))
        self.act_save_probs = menu.addAction("Save probability chart…", lambda: self.save("probs"))
        self.save_btn.setMenu(menu)
        bar.addWidget(self.save_btn)
        lay.addLayout(bar)

        self.missing_banner = Banner("warning")
        lay.addWidget(self.missing_banner)
        self.low_banner = Banner("info")
        lay.addWidget(self.low_banner)
        self.viewer = ImageViewer("Classification", placeholder="Open an image, then press Classify image")
        self.viewer.setMinimumHeight(150)
        lay.addWidget(self.viewer, 1)

        self.s_pred = StatCard("Prediction", "ai", compact=True)
        self.s_conf = StatCard("Confidence", "results", compact=True)
        self.s_time = StatCard("Inference time", "history", compact=True)
        self.s_device = StatCard("Device", "cpu", compact=True)
        self.metrics = FlowGrid(min_item_width=150, max_cols=4, spacing=8)
        self.metrics.set_items([self.s_pred, self.s_conf, self.s_time, self.s_device])
        lay.addWidget(self.metrics)
        self.bars_card = QFrame()
        self.bars_card.setObjectName("Card")
        bl = QVBoxLayout(self.bars_card)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(4)
        self.bars = ProbabilityBars()
        bl.addWidget(self.bars)
        self.note = ElidedLabel("Whole-slice class prediction — not a diagnosis. Heatmap = model attention, not the "
                                "tumour outline. Slices unlike the training data (e.g. FLAIR) can be confidently "
                                "wrong.", "hint")
        bl.addWidget(self.note)
        lay.addWidget(self.bars_card)
        return w

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        h = self.height()
        # short windows: drop secondary rows instead of scrolling (the bars keep class + probability)
        self.note.setVisible(h >= 600)
        self.metrics.setVisible(h >= 560)

    # ---------- helpers ----------
    def _source_image(self) -> tuple[np.ndarray | None, str]:
        s = self.state
        if self.rb_original.isChecked():
            return s.original, "Original image"
        return s.working_image(), f"Working image ({s.working_label()})"

    def _update_source_label(self) -> None:
        self.rb_working.setToolTip(self.state.working_label())
        self.working_hint.setText(f"Working image: {self.state.working_label()}")
        self.working_hint.update()
        self.source.setItemText(1, f"Current working image — {self.state.working_label()}")

    def _opacity_changed(self, v: int) -> None:
        self.op_label.setText(f"Opacity {v} %")
        self.state.settings.set("cam_opacity", v / 100, save=False)
        self.refresh_view()

    def _outline_changed(self, on: bool) -> None:
        self.state.settings.set("cam_outline", bool(on))
        self.refresh_view()

    def _level_changed(self, v: int) -> None:
        self.level_label.setText(f"{v / 100:.2f}")
        self.state.settings.set("cam_level", v / 100, save=False)
        if self.cb_outline.isChecked():
            self.refresh_view()

    # ---------- model ----------
    def refresh_model(self) -> None:
        m = self.state.model
        role = {ModelState.READY: "badge-ok", ModelState.LOADING: "badge-info",
                ModelState.NOT_CHECKED: "badge-info"}.get(m.state, "badge-err")
        self.model_badge.setText({ModelState.READY: "Loaded", ModelState.LOADING: "Loading…",
                                  ModelState.NOT_CHECKED: "Not loaded"}.get(m.state, "Not loaded"))
        set_role(self.model_badge, role)
        missing = m.state in (ModelState.MISSING_WEIGHTS, ModelState.MISSING_LIBRARIES, ModelState.ERROR)
        if m.state == ModelState.READY:
            self.model_detail.setText(f"ConvNeXt V2 Tiny · 4 classes · {m.info.device_name} · reported test "
                                      f"accuracy {REPORTED_TEST['accuracy'] * 100:.1f} %")
            self.model_detail.setToolTip("\n".join(f"{k}: {v}" for k, v in m.info.as_dict().items()))
        elif m.state == ModelState.LOADING:
            self.model_detail.setText("Importing PyTorch and loading the weights…")
        elif missing:
            self.model_detail.setText({ModelState.MISSING_WEIGHTS: "Weights file not found — see Model settings.",
                                       ModelState.MISSING_LIBRARIES: "PyTorch / timm are not installed.",
                                       ModelState.ERROR: "The model could not be loaded."}[m.state])
        else:
            self.model_detail.setText("Weights found — press Load model.")
        self.model_detail.update()
        self.load_btn.setText("  Load model" if m.state != ModelState.READY else "  Reload model")
        self.missing_banner.set_text(m.message)
        self.missing_banner.setVisible(missing)
        self.load_btn.setEnabled(m.state != ModelState.LOADING)
        self._update_run_enabled()

    def _update_run_enabled(self) -> None:
        s = self.state
        ok = s.model.ready and s.has_image and not self._running
        self.run_btn.setEnabled(ok)
        if self._running:
            return
        if not s.has_image:
            reason = "Open an MRI image first."
        elif not s.model.ready:
            reason = "The model is not loaded yet."
        else:
            reason = ""
        self.run_btn.setToolTip(reason)
        if reason and (not self.run_status.text() or self.run_status.property("is_reason")):
            self.run_status.setText(reason)
            self.run_status.setProperty("is_reason", True)
        elif not reason and self.run_status.property("is_reason"):
            self.run_status.setText("Ready — press Classify image.")
            self.run_status.setProperty("is_reason", True)
        self.step1.set_done(s.has_image)

    # ---------- inference ----------
    def run_inference(self) -> None:
        if self._running:
            return
        s = self.state
        img, src_label = self._source_image()
        if img is None:
            self.run_status.setText("Open an MRI image first.")
            return
        if not s.model.ready:
            self.run_status.setText(s.model.message.splitlines()[0] if s.model.message else "The model is not loaded.")
            return
        self._running = True
        self.progress.show()
        self.run_status.setProperty("is_reason", False)
        self.run_status.setText(f"Classifying on {s.model.info.device_name}…")
        self.run_btn.setEnabled(False)
        src = img.copy()
        with_cam = self.cb_cam.isChecked()

        def done(result, _ms):
            self._running = False
            self.progress.hide()
            self.state.set_classification(ClassificationRun(result, src_label, src))
            extra = f" + Grad-CAM {result.cam_ms:.0f} ms" if result.cam is not None else ""
            self.run_status.setText(f"Done — {result.pred_label} ({result.confidence * 100:.1f} %) in "
                                    f"{result.inference_ms:.0f} ms{extra}. Next: Results & Evaluation.")
            self.state.status_message.emit(f"Classification: {result.pred_label}", 5000)
            self._update_run_enabled()

        def failed(msg, _tb):
            self._running = False
            self.progress.hide()
            self.run_status.setText(f"Inference failed: {msg}")
            self._update_run_enabled()
            QMessageBox.warning(self, "Inference failed", msg)

        classify_async(s.model, src, with_cam, done, failed)

    # ---------- display ----------
    def refresh_all(self) -> None:
        self._update_source_label()
        self.refresh_model()
        self.refresh_view()

    def _render(self, mode: str):
        run = self.state.classification
        if run is None:
            img, _ = self._source_image()
            return img
        if mode == "Original" or run.result.cam is None:
            return run.source_image
        if mode == "Heatmap":
            return heatmap_image(run.result.cam)
        return self.state.cam_overlay()

    def refresh_view(self) -> None:
        s = self.state
        run = s.classification
        mode = self.mode.current()
        has_cam = run is not None and run.result.cam is not None
        for m in ("Heatmap", "Overlay"):
            self.mode.set_enabled_option(m, run is None or has_cam)
        img = self._render(mode)
        if run is None:
            self.viewer.set_title("Input preview" if img is not None else "Classification")
        elif not has_cam:
            self.viewer.set_title(f"Input — {run.source_label.lower()} (Grad-CAM was off)")
        else:
            self.viewer.set_title(f"{mode} — {run.source_label.lower()}")
        self.viewer.set_image(img)
        self.act_save_overlay.setEnabled(has_cam)
        self.act_save_heat.setEnabled(has_cam)
        self.act_save_probs.setEnabled(run is not None)
        self.save_btn.setEnabled(run is not None)
        self.step3.set_done(run is not None)
        self.step2.set_done(has_cam)
        dev = s.model.info.device_name
        if run is None:
            self.low_banner.hide()
            self.s_pred.set("—", "Run the classifier")
            self.s_conf.set("—", "")
            self.s_time.set("—", "")
            self.s_device.set(dev.split(" – ")[0] if dev else "—", dev if " – " in dev else "")
            self.bars.set_result(None)
            self._update_run_enabled()
            return
        r = run.result
        if r.confidence < LOW_CONFIDENCE:
            self.low_banner.set_text(f"Low confidence: the top class has {r.confidence * 100:.1f} % (confident "
                                     "predictions of this model are about 90–94 %). Treat this result with caution.")
            self.low_banner.show()
        else:
            self.low_banner.hide()
        self.s_pred.set(r.pred_label, "tumour type" if r.is_tumour else "no tumour class")
        self.s_conf.set(f"{r.confidence * 100:.1f} %", f"margin {r.margin() * 100:.1f} pts")
        self.s_time.set(f"{r.inference_ms:.0f} ms", f"+ Grad-CAM {r.cam_ms:.0f} ms" if r.cam is not None else "")
        self.s_device.set(r.device.split(" – ")[0], "input 224 px")
        self.bars.set_result(r)
        self._update_run_enabled()

    def on_show(self) -> None:
        self.refresh_all()

    # ---------- export ----------
    def save(self, what: str) -> None:
        s = self.state
        run = s.classification
        if run is None:
            return
        r = run.result
        if what in ("overlay", "heatmap") and r.cam is None:
            return
        img = {"overlay": s.cam_overlay, "heatmap": lambda: heatmap_image(r.cam),
               "probs": lambda: probability_chart(r)}[what]()
        stem = safe_stem(s.image.name if s.image else "image")
        default = Path(s.settings.get("export_dir")) / f"{stem}_convnext_{what}_{timestamp()}.png"
        default.parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save image", str(default), "PNG (*.png);;TIFF (*.tif);;BMP (*.bmp)")
        if not path:
            return
        try:
            out = save_image(path, img)
        except Exception as exc:
            QMessageBox.warning(self, "Save failed", str(exc))
            return
        s.settings.add_recent_export(str(out))
        s.status_message.emit(f"Saved {out}", 6000)
