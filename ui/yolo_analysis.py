"""YOLO11 Segmentation page — step-by-step workflow, large result view, compact detections table."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox, QProgressBar, QRadioButton,
                               QSizePolicy, QSlider, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout,
                               QWidget)

from app.state import AppState, SegmentationRun
from core.segmentation import DEFAULT_IMGSZ, ModelState, binary_mask_image, colored_mask, render_overlay
from ui.widgets.common import Banner, Segmented, StatCard, button, label, set_role
from ui.widgets.icons import set_icon
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.responsive import Collapsible, ElidedLabel, FlowGrid, ResponsivePane, SidePanel, on_resize
from utils.file_manager import safe_stem, save_image, timestamp
from workers.yolo_worker import predict_async

DISPLAY_MODES = ["Original", "Mask only", "Coloured mask", "Overlay"]
DISPLAY_ICONS = {"Original": "image", "Mask only": "mask", "Coloured mask": "layers", "Overlay": "eye"}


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


class YoloPage(QWidget):
    def __init__(self, state: AppState, navigate, load_model) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.load_model = state, navigate, load_model
        self._running = False
        self._rerun_timer = QTimer(self)
        self._rerun_timer.setSingleShot(True)
        self._rerun_timer.setInterval(450)
        self._rerun_timer.timeout.connect(self.run_inference)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(label("YOLO Segmentation", "h2"))
        top.addWidget(label("pretrained YOLO11m-seg · inference only", "hint"), 1)
        root.addLayout(top)

        side = self._build_steps()
        main = self._build_results()
        self.pane = ResponsivePane(main, side, breakpoint=650, side_min=300, side_max=350, ratio=0.30,
                                   side_first=True, stacked_height_ratio=0.46)
        root.addWidget(self.pane, 1)
        on_resize(main, lambda w: self.mode.adapt(max(140, w - 280)))

        state.model_changed.connect(self.refresh_model)
        state.image_loaded.connect(self.refresh_all)
        state.segmentation_changed.connect(self.refresh_view)
        state.working_changed.connect(self._update_source_label)
        self._conf_changed(self.conf.value(), rerun=False)
        self._iou_changed(self.iou.value())
        self._opacity_changed(self.opacity.value())
        self.refresh_all()

    # ---------- left: workflow steps ----------
    def _build_steps(self) -> QWidget:
        side = SidePanel(spacing=10)
        st = self.state.settings

        self.step1 = Step(1, "Model")
        self.model_badge = label("", "badge-info")
        self.step1.right.addWidget(self.model_badge)
        self.model_line = label("Brain Scan AI – YOLO11m-seg (class: tumor)", "muted", wrap=True)
        self.step1.lay.addWidget(self.model_line)
        self.model_detail = label("", "hint", wrap=True)
        self.step1.lay.addWidget(self.model_detail)
        mrow = QHBoxLayout()
        self.load_btn = button("  Reload model", "reset")
        self.load_btn.clicked.connect(self.load_model)
        mrow.addWidget(self.load_btn, 1)
        self.settings_btn = QToolButton()
        set_icon(self.settings_btn, "settings")
        self.settings_btn.setToolTip("Model settings (weights folder, device)")
        self.settings_btn.clicked.connect(lambda: self.navigate("settings"))
        mrow.addWidget(self.settings_btn)
        self.step1.lay.addLayout(mrow)
        side.add(self.step1)

        self.step2 = Step(2, "Input image")
        self.rb_original = QRadioButton("Original (recommended)")
        self.rb_working = QRadioButton("Current working image")
        self.rb_original.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.rb_original)
        grp.addButton(self.rb_working)
        self.step2.lay.addWidget(self.rb_original)
        self.step2.lay.addWidget(self.rb_working)
        self.working_hint = label("", "hint", wrap=True)
        self.step2.lay.addWidget(self.working_hint)
        self.source_note = label("The model was trained on unprocessed MRI slices, so use the original. A processed "
                                 "image can be used for comparison.", "hint", wrap=True)
        self.step2.lay.addWidget(self.source_note)
        side.add(self.step2)
        # backwards-compatible combo used by older code/tests
        self.source = QComboBox()
        self.source.addItems(["Original image", "Current working image"])
        self.source.hide()
        self.rb_original.toggled.connect(lambda on: self.source.setCurrentIndex(0 if on else 1))
        self.source.currentIndexChanged.connect(lambda i: (self.rb_original if i == 0 else self.rb_working)
                                                .setChecked(True))

        self.step3 = Step(3, "Settings")
        self.conf_label = label("", "key")
        self.step3.lay.addWidget(self.conf_label)
        self.conf = QSlider(Qt.Orientation.Horizontal)
        self.conf.setRange(1, 95)
        self.conf.setValue(int(round(float(st.get("yolo_confidence")) * 100)))
        self.conf.valueChanged.connect(self._conf_changed)
        self.step3.lay.addWidget(self.conf)
        adv = Collapsible("Advanced", expanded=False)
        self.iou_label = label("", "key")
        adv.add(self.iou_label)
        self.iou = QSlider(Qt.Orientation.Horizontal)
        self.iou.setRange(30, 90)
        self.iou.setValue(int(round(float(st.get("yolo_iou")) * 100)))
        self.iou.valueChanged.connect(self._iou_changed)
        adv.add(self.iou)
        adv.add(label("Inference size (model trained at 256 × 256)", "key", wrap=True))
        self.imgsz = QComboBox()
        self.imgsz.addItems(["256", "320", "416", "512", "640"])
        self.imgsz.setCurrentText(str(st.get("yolo_imgsz") or DEFAULT_IMGSZ))
        adv.add(self.imgsz)
        self.step3.lay.addWidget(adv)
        side.add(self.step3)

        self.step4 = Step(4, "Run")
        self.run_btn = button("  Run Segmentation", "play", "primary")
        self.run_btn.setMinimumHeight(42)
        self.run_btn.clicked.connect(self.run_inference)
        self.step4.lay.addWidget(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        self.step4.lay.addWidget(self.progress)
        self.run_status = label("", "hint", wrap=True)
        self.step4.lay.addWidget(self.run_status)
        side.finish()
        holder = QWidget()                       # step 4 stays pinned below the scrolling steps
        holder.setObjectName("Transparent")
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(8)
        hl.addWidget(side, 100)          # takes the space first (capped at its content height)
        hl.addWidget(self.step4)
        hl.addStretch(1)
        self.steps_scroll = side
        adv.toggled.connect(lambda _on: QTimer.singleShot(0, side.fit_content))
        QTimer.singleShot(0, side.fit_content)
        return holder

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
        self.opacity.setToolTip("Mask opacity")
        self.opacity.setValue(int(round(float(self.state.settings.get("mask_opacity")) * 100)))
        self.opacity.valueChanged.connect(self._opacity_changed)
        bar.addWidget(self.opacity)
        self.display_btn = QToolButton()
        self.display_btn.setText("Options")
        self.display_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        set_icon(self.display_btn, "eye")
        self.display_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        menu = QMenu(self.display_btn)
        self.act_contours = menu.addAction("Draw contours")
        self.act_contours.setCheckable(True)
        self.act_contours.setChecked(True)
        self.act_labels = menu.addAction("Draw labels")
        self.act_labels.setCheckable(True)
        self.act_labels.setChecked(True)
        menu.addSeparator()
        self.act_save_mask = menu.addAction("Save mask…", lambda: self.save("mask"))
        self.act_save_color = menu.addAction("Save coloured mask…", lambda: self.save("colored"))
        self.act_save_overlay = menu.addAction("Save overlay…", lambda: self.save("overlay"))
        self.act_contours.toggled.connect(self.refresh_view)
        self.act_labels.toggled.connect(self.refresh_view)
        self.display_btn.setMenu(menu)
        bar.addWidget(self.display_btn)
        lay.addLayout(bar)
        # compatibility aliases (checkbox-like API used elsewhere)
        self.cb_contours, self.cb_labels = _ActionCheck(self.act_contours), _ActionCheck(self.act_labels)

        self.missing_banner = Banner("warning")
        lay.addWidget(self.missing_banner)
        self.none_banner = Banner("info")
        lay.addWidget(self.none_banner)
        self.viewer = ImageViewer("Segmentation", placeholder="Open an image, then press Run Segmentation")
        self.viewer.setMinimumHeight(150)
        lay.addWidget(self.viewer, 1)

        self.s_regions = StatCard("Detected regions", "components", compact=True)
        self.s_conf = StatCard("Highest confidence", "results", compact=True)
        self.s_time = StatCard("Inference time", "history", compact=True)
        self.s_device = StatCard("Device", "cpu", compact=True)
        self.metrics = FlowGrid(min_item_width=150, max_cols=4, spacing=8)
        self.metrics.set_items([self.s_regions, self.s_conf, self.s_time, self.s_device])
        lay.addWidget(self.metrics)
        self.det_table = QTableWidget(0, 5)
        self.det_table.setHorizontalHeaderLabels(["#", "Class", "Confidence", "Mask area", "Box (x1, y1, x2, y2)"])
        self.det_table.verticalHeader().hide()
        self.det_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.det_table.horizontalHeader().setMinimumSectionSize(30)
        self.det_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.det_table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.det_table.setFixedHeight(88)
        lay.addWidget(self.det_table)
        return w

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.det_table.setVisible(self.height() >= 560)

    # ---------- helpers ----------
    def _source_image(self) -> tuple[np.ndarray | None, str]:
        s = self.state
        if self.rb_original.isChecked():
            return s.original, "Original image"
        return s.working_image(), f"Working image ({s.working_label()})"

    def _update_source_label(self) -> None:
        self.rb_working.setToolTip(self.state.working_label())
        self.working_hint.setText(f"Working image: {self.state.working_label()}")
        self.source.setItemText(1, f"Current working image — {self.state.working_label()}")

    def _conf_changed(self, v: int, rerun: bool = True) -> None:
        c = v / 100
        self.conf_label.setText(f"Confidence threshold: {c:.2f}")
        self.state.display_conf = c
        run = self.state.segmentation
        if run is not None:
            if c >= run.result.conf_threshold:
                self.refresh_view()   # filtering an existing result is exact (no re-run needed)
            elif rerun:
                self.run_status.setText(f"Threshold lowered below {run.result.conf_threshold:.2f} — re-running "
                                        "inference to include weaker detections…")
                self._rerun_timer.start()

    def _iou_changed(self, v: int) -> None:
        self.iou_label.setText(f"NMS IoU threshold: {v / 100:.2f}")

    def _opacity_changed(self, v: int) -> None:
        self.op_label.setText(f"Opacity {v} %")
        self.state.settings.set("mask_opacity", v / 100, save=False)
        self.refresh_view()

    # ---------- model ----------
    def refresh_model(self) -> None:
        QTimer.singleShot(0, self.steps_scroll.fit_content)
        m = self.state.model
        role = {ModelState.READY: "badge-ok", ModelState.LOADING: "badge-info",
                ModelState.NOT_CHECKED: "badge-info"}.get(m.state, "badge-err")
        self.model_badge.setText({ModelState.READY: "Loaded", ModelState.LOADING: "Loading…",
                                  ModelState.NOT_CHECKED: "Not loaded"}.get(m.state, "Not loaded"))
        set_role(self.model_badge, role)
        missing = m.state in (ModelState.MISSING_WEIGHTS, ModelState.MISSING_LIBRARIES, ModelState.ERROR)
        if m.state == ModelState.READY:
            classes = ", ".join(m.info.class_names.values())
            self.model_detail.setText(f"Device: {m.info.device_name} · classes: {classes} · "
                                      f"{m.info.weights_path.name if m.info.weights_path else ''}")
        elif m.state == ModelState.LOADING:
            self.model_detail.setText("Importing PyTorch and loading the weights…")
        elif missing:
            self.model_detail.setText({ModelState.MISSING_WEIGHTS: "Weights file not found — see the message on "
                                       "the right or open Model settings.",
                                       ModelState.MISSING_LIBRARIES: "PyTorch / Ultralytics are not installed.",
                                       ModelState.ERROR: "The model could not be loaded."}[m.state])
        else:
            self.model_detail.setText("Weights found — press Reload model to load them.")
        self.step1.set_done(m.state == ModelState.READY)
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
            reason = "The model is not loaded yet (step 1)."
        else:
            reason = ""
        self.run_btn.setToolTip(reason)
        if reason and (not self.run_status.text() or self.run_status.property("is_reason")):
            self.run_status.setText(reason)
            self.run_status.setProperty("is_reason", True)
        elif not reason and self.run_status.property("is_reason"):
            self.run_status.setText("Ready — press Run Segmentation.")
            self.run_status.setProperty("is_reason", True)
        self.step2.set_done(s.has_image)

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
        conf = self.conf.value() / 100
        iou = self.iou.value() / 100
        imgsz = int(self.imgsz.currentText())
        self._running = True
        self.progress.show()
        self.run_status.setProperty("is_reason", False)
        self.run_status.setText(f"Running inference on {s.model.info.device_name}…")
        self.run_btn.setEnabled(False)
        src = img.copy()

        def done(result, _ms):
            self._running = False
            self.progress.hide()
            self.state.set_segmentation(SegmentationRun(result, src_label, src))
            self.run_status.setText(f"Done — {result.count} region(s) at confidence ≥ {conf:.2f} in "
                                    f"{result.inference_ms:.0f} ms. Next: Results & Evaluation.")
            self.state.status_message.emit("YOLO segmentation finished", 5000)
            self._update_run_enabled()

        def failed(msg, _tb):
            self._running = False
            self.progress.hide()
            self.run_status.setText(f"Inference failed: {msg}")
            self._update_run_enabled()
            QMessageBox.warning(self, "Inference failed", msg)

        predict_async(s.model, src, conf, iou, imgsz, done, failed)

    # ---------- display ----------
    def refresh_all(self) -> None:
        self._update_source_label()
        self.refresh_model()
        self.refresh_view()

    def _render(self, mode: str):
        s = self.state
        run = s.segmentation
        res = s.displayed_segmentation()
        if run is None or res is None:
            img, _ = self._source_image()
            return img
        opacity = self.opacity.value() / 100
        if mode == "Original":
            return run.source_image
        if mode == "Mask only":
            return binary_mask_image(res)
        if mode == "Coloured mask":
            return colored_mask(res)
        return render_overlay(run.source_image, res, opacity, self.act_contours.isChecked(),
                              self.act_labels.isChecked())

    def refresh_view(self) -> None:
        s = self.state
        run = s.segmentation
        res = s.displayed_segmentation()
        mode = self.mode.current()
        img = self._render(mode)
        if run is None:
            self.viewer.set_title("Input preview" if img is not None else "Segmentation")
        else:
            self.viewer.set_title(f"{mode} — prediction on {run.source_label.lower()}")
        self.viewer.set_image(img, keep_view=True)
        has_res = res is not None
        mask_ok = has_res and res.has_mask
        self.act_save_overlay.setEnabled(has_res)
        self.act_save_mask.setEnabled(mask_ok)
        self.act_save_color.setEnabled(mask_ok)
        self.step4.set_done(has_res)
        if not has_res:
            self.none_banner.hide()
            self.s_regions.set("—", "Run segmentation")
            self.s_conf.set("—", "")
            self.s_time.set("—", "")
            dev = s.model.info.device_name
            self.s_device.set(dev.split(" – ")[0] if dev else "—", dev if " – " in dev else "")
            self.det_table.setRowCount(0)
            self._update_run_enabled()
            return
        if res.count == 0:
            self.none_banner.set_text(
                f"No region was detected by the model at confidence ≥ {res.conf_threshold:.2f}. No mask has been "
                "generated. You can lower the confidence threshold to inspect weaker predictions.")
            self.none_banner.show()
        else:
            self.none_banner.hide()
        self.s_regions.set(str(res.count), f"confidence ≥ {res.conf_threshold:.2f}")
        mc = res.max_confidence()
        self.s_conf.set(f"{mc:.2f}" if mc is not None else "—", "class: tumor" if res.count else "")
        sp = res.speed
        cap = (f"model {sp.get('inference', 0):.0f} ms · total wall-clock") if sp else "wall-clock"
        self.s_time.set(f"{res.inference_ms:.0f} ms", cap)
        dev = res.device
        self.s_device.set(dev.split(" – ")[0], f"input {res.imgsz} px")
        total = res.image_shape[0] * res.image_shape[1]
        self.det_table.setRowCount(res.count)
        for r, d in enumerate(res.detections):
            vals = [r + 1, d.class_name, f"{d.confidence:.3f}", f"{d.area_px} px ({100 * d.area_px / total:.2f} %)",
                    ", ".join(f"{v:.0f}" for v in d.box)]
            for c, v in enumerate(vals):
                self.det_table.setItem(r, c, QTableWidgetItem(str(v)))
        self._update_run_enabled()

    def on_show(self) -> None:
        self.refresh_all()

    # ---------- export ----------
    def save(self, what: str) -> None:
        s = self.state
        res = s.displayed_segmentation()
        if res is None or s.segmentation is None:
            return
        if what in ("mask", "colored") and not res.has_mask:
            self.run_status.setText("The model detected no region, so there is no mask to save.")
            return
        img = {"mask": lambda: binary_mask_image(res), "colored": lambda: colored_mask(res),
               "overlay": lambda: render_overlay(s.segmentation.source_image, res, self.opacity.value() / 100,
                                                 self.act_contours.isChecked(), self.act_labels.isChecked())}[what]()
        stem = safe_stem(s.image.name if s.image else "image")
        default = Path(s.settings.get("export_dir")) / f"{stem}_yolo_{what}_{timestamp()}.png"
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


class _ActionCheck:
    """Tiny adapter so code can treat a checkable menu action like a check box."""

    def __init__(self, action) -> None:
        self.action = action

    def isChecked(self) -> bool:  # noqa: N802
        return self.action.isChecked()

    def setChecked(self, v: bool) -> None:  # noqa: N802
        self.action.setChecked(v)
