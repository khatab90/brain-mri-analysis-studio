"""YOLO11 Segmentation page — pretrained model inference, mask display and export."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QMessageBox, QProgressBar, QScrollArea, QSlider, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from app.state import AppState, SegmentationRun
from core.segmentation import (DEFAULT_IMGSZ, ModelState, binary_mask_image, colored_mask, render_overlay)
from ui.widgets.common import Banner, Card, KeyValueTable, Segmented, StatCard, button, label, set_role
from ui.widgets.image_viewer import ImageViewer
from utils.file_manager import safe_stem, save_image, timestamp
from workers.yolo_worker import predict_async

DISPLAY_MODES = ["Original", "Mask only", "Coloured mask", "Overlay"]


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

        root = QHBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        # ---------- left controls ----------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(370)
        body = QWidget()
        body.setObjectName("Transparent")
        scroll.setWidget(body)
        ll = QVBoxLayout(body)
        ll.setContentsMargins(0, 0, 6, 0)
        ll.setSpacing(12)
        ll.addWidget(label("YOLO11 Segmentation", "h2"))
        ll.addWidget(label("Pretrained Brain Scan AI – YOLO11m-seg. Inference only: no training, "
                           "no fine-tuning.", "muted", wrap=True))

        mc = Card("Model", icon_name="cpu")
        self.model_badge = label("", "badge-info")
        mc.header.addWidget(self.model_badge)
        self.model_msg = label("", "small", wrap=True, selectable=True)
        mc.add(self.model_msg)
        self.model_table = KeyValueTable(key_width=105)
        mc.add(self.model_table)
        mrow = QHBoxLayout()
        self.load_btn = button("  Load / reload model", "reset")
        self.load_btn.clicked.connect(self.load_model)
        settings_btn = button("Settings", "settings")
        settings_btn.clicked.connect(lambda: self.navigate("settings"))
        mrow.addWidget(self.load_btn, 1)
        mrow.addWidget(settings_btn)
        mc.add_layout(mrow)
        ll.addWidget(mc)

        ic = Card("Input", icon_name="image")
        self.source = QComboBox()
        self.source.addItems(["Original image", "Current working image"])
        self.source.currentIndexChanged.connect(self._source_changed)
        ic.add(self.source)
        self.source_note = label("The model was trained on unprocessed MRI slices, so the original image is "
                                 "the recommended input. Processed inputs are allowed for comparison.", "small", wrap=True)
        ic.add(self.source_note)
        ll.addWidget(ic)

        rc = Card("Inference", icon_name="play")
        self.conf_label = label("", "key")
        rc.add(self.conf_label)
        self.conf = QSlider(Qt.Orientation.Horizontal)
        self.conf.setRange(1, 95)
        self.conf.setValue(int(round(float(state.settings.get("yolo_confidence")) * 100)))
        self.conf.valueChanged.connect(self._conf_changed)
        rc.add(self.conf)
        self.iou_label = label("", "key")
        rc.add(self.iou_label)
        self.iou = QSlider(Qt.Orientation.Horizontal)
        self.iou.setRange(30, 90)
        self.iou.setValue(int(round(float(state.settings.get("yolo_iou")) * 100)))
        self.iou.valueChanged.connect(self._iou_changed)
        rc.add(self.iou)
        rc.add(label("Inference size (model trained at 256 × 256)", "key"))
        self.imgsz = QComboBox()
        self.imgsz.addItems(["256", "320", "416", "512", "640"])
        self.imgsz.setCurrentText(str(state.settings.get("yolo_imgsz") or DEFAULT_IMGSZ))
        rc.add(self.imgsz)
        self.run_btn = button("  Run segmentation", "play", "primary")
        self.run_btn.setMinimumHeight(38)
        self.run_btn.clicked.connect(self.run_inference)
        rc.add(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        rc.add(self.progress)
        self.run_status = label("", "small", wrap=True)
        rc.add(self.run_status)
        ll.addWidget(rc)

        dc = Card("Display", icon_name="eye")
        self.op_label = label("", "key")
        dc.add(self.op_label)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(int(round(float(state.settings.get("mask_opacity")) * 100)))
        self.opacity.valueChanged.connect(self._opacity_changed)
        dc.add(self.opacity)
        crow = QHBoxLayout()
        self.cb_contours = QCheckBox("Contours")
        self.cb_contours.setChecked(True)
        self.cb_labels = QCheckBox("Labels")
        self.cb_labels.setChecked(True)
        self.cb_contours.toggled.connect(self.refresh_view)
        self.cb_labels.toggled.connect(self.refresh_view)
        crow.addWidget(self.cb_contours)
        crow.addWidget(self.cb_labels)
        crow.addStretch(1)
        dc.add_layout(crow)
        ll.addWidget(dc)

        ec = Card("Export", icon_name="export")
        erow = QHBoxLayout()
        self.save_mask_btn = button("  Save mask", "save")
        self.save_mask_btn.clicked.connect(lambda: self.save("mask"))
        self.save_overlay_btn = button("  Save overlay", "save")
        self.save_overlay_btn.clicked.connect(lambda: self.save("overlay"))
        erow.addWidget(self.save_mask_btn)
        erow.addWidget(self.save_overlay_btn)
        ec.add_layout(erow)
        self.save_color_btn = button("  Save coloured mask", "save")
        self.save_color_btn.clicked.connect(lambda: self.save("colored"))
        ec.add(self.save_color_btn)
        ll.addWidget(ec)
        ll.addStretch(1)
        root.addWidget(scroll)

        # ---------- center ----------
        center = QVBoxLayout()
        center.setSpacing(10)
        top = QHBoxLayout()
        self.mode = Segmented(DISPLAY_MODES, "Overlay",
                              icons={"Original": "image", "Mask only": "mask", "Coloured mask": "layers",
                                     "Overlay": "eye"})
        self.mode.changed.connect(lambda _m: self.refresh_view())
        top.addWidget(self.mode)
        top.addStretch(1)
        center.addLayout(top)
        self.missing_banner = Banner("warning")
        center.addWidget(self.missing_banner)
        self.none_banner = Banner("info")
        center.addWidget(self.none_banner)
        self.viewer = ImageViewer("Segmentation", placeholder="Load an image, then run segmentation")
        center.addWidget(self.viewer, 1)

        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.s_regions = StatCard("Detected regions", "components")
        self.s_conf = StatCard("Detection confidence", "results")
        self.s_time = StatCard("Inference time", "history")
        self.s_device = StatCard("Inference device", "cpu")
        for w in (self.s_regions, self.s_conf, self.s_time, self.s_device):
            w.setMaximumHeight(118)
            stats.addWidget(w)
        center.addLayout(stats)
        self.det_table = QTableWidget(0, 6)
        self.det_table.setHorizontalHeaderLabels(["#", "Class", "Confidence", "Mask area (px)",
                                                  "Mask area (% of image)", "Box x1, y1, x2, y2"])
        self.det_table.verticalHeader().hide()
        self.det_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.det_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.det_table.setMaximumHeight(130)
        center.addWidget(self.det_table)
        root.addLayout(center, 1)

        state.model_changed.connect(self.refresh_model)
        state.image_loaded.connect(self.refresh_all)
        state.segmentation_changed.connect(self.refresh_view)
        state.working_changed.connect(self._update_source_label)
        self._conf_changed(self.conf.value(), rerun=False)
        self._iou_changed(self.iou.value())
        self._opacity_changed(self.opacity.value())
        self.refresh_all()

    # ---------- helpers ----------
    def _source_image(self) -> tuple[np.ndarray | None, str]:
        s = self.state
        if self.source.currentIndex() == 0:
            return s.original, "Original image"
        return s.working_image(), f"Working image ({s.working_label()})"

    def _update_source_label(self) -> None:
        self.source.setItemText(1, f"Current working image — {self.state.working_label()}")

    def _source_changed(self, _i: int) -> None:
        self._update_source_label()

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
                                        "inference to include lower-confidence detections…")
                self._rerun_timer.start()

    def _iou_changed(self, v: int) -> None:
        self.iou_label.setText(f"NMS IoU threshold: {v / 100:.2f}")

    def _opacity_changed(self, v: int) -> None:
        self.op_label.setText(f"Mask opacity: {v} %")
        self.state.settings.set("mask_opacity", v / 100, save=False)
        self.refresh_view()

    # ---------- model ----------
    def refresh_model(self) -> None:
        m = self.state.model
        role = {ModelState.READY: "badge-ok", ModelState.LOADING: "badge-info",
                ModelState.NOT_CHECKED: "badge-info"}.get(m.state, "badge-err")
        self.model_badge.setText(m.state.value)
        set_role(self.model_badge, role)
        missing = m.state in (ModelState.MISSING_WEIGHTS, ModelState.MISSING_LIBRARIES, ModelState.ERROR)
        self.model_msg.setText("" if missing else m.message)
        self.model_msg.setVisible(not missing and bool(m.message))
        info = m.info
        if m.state == ModelState.READY:
            self.model_table.set_data({
                "Classes": ", ".join(f"{k}: {v}" for k, v in info.class_names.items()),
                "Task": info.task, "Device": info.device_name,
                "Weights": info.weights_path.name if info.weights_path else "—",
                "Load time": f"{info.load_ms:.0f} ms",
            })
        else:
            self.model_table.set_data({"Weights": info.weights_path.name if info.weights_path else "not found"})
        self.missing_banner.set_text(m.message)
        self.missing_banner.setVisible(missing)
        self.load_btn.setEnabled(m.state != ModelState.LOADING)
        self._update_run_enabled()

    def _update_run_enabled(self) -> None:
        ok = self.state.model.ready and self.state.has_image and not self._running
        self.run_btn.setEnabled(ok)
        if not self.state.has_image:
            self.run_btn.setToolTip("Load an image first")
        elif not self.state.model.ready:
            self.run_btn.setToolTip("The model is not loaded")
        else:
            self.run_btn.setToolTip("")

    # ---------- inference ----------
    def run_inference(self) -> None:
        if self._running:
            return
        s = self.state
        img, src_label = self._source_image()
        if img is None:
            QMessageBox.information(self, "No image", "Load an MRI image first.")
            return
        if not s.model.ready:
            QMessageBox.information(self, "Model not ready", s.model.message or "The model is not loaded.")
            return
        conf = self.conf.value() / 100
        iou = self.iou.value() / 100
        imgsz = int(self.imgsz.currentText())
        self._running = True
        self.progress.show()
        self.run_status.setText(f"Running inference on {s.model.info.device_name}…")
        self._update_run_enabled()
        src = img.copy()

        def done(result, _ms):
            self._running = False
            self.progress.hide()
            self.state.set_segmentation(SegmentationRun(result, src_label, src))
            self.run_status.setText(f"Done — {result.count} region(s) at confidence ≥ {conf:.2f}, "
                                    f"{result.inference_ms:.0f} ms on {result.device}.")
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
        return render_overlay(run.source_image, res, opacity, self.cb_contours.isChecked(), self.cb_labels.isChecked())

    def refresh_view(self) -> None:
        s = self.state
        run = s.segmentation
        res = s.displayed_segmentation()
        mode = self.mode.current()
        img = self._render(mode)
        if run is None:
            self.viewer.set_title("Input preview" if img is not None else "Segmentation")
        else:
            self.viewer.set_title(f"{mode} — model prediction on: {run.source_label}")
        self.viewer.set_image(img, keep_view=True)
        has_res = res is not None
        for b in (self.save_overlay_btn,):
            b.setEnabled(has_res)
        mask_ok = has_res and res.has_mask
        self.save_mask_btn.setEnabled(mask_ok)
        self.save_color_btn.setEnabled(mask_ok)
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
                f"No region was detected by the model at confidence ≥ {res.conf_threshold:.2f}. "
                "No mask has been generated. You may lower the confidence threshold to inspect weaker predictions.")
            self.none_banner.show()
        else:
            self.none_banner.hide()
        self.s_regions.set(str(res.count), f"at confidence ≥ {res.conf_threshold:.2f}")
        mc = res.max_confidence()
        self.s_conf.set(f"{mc:.2f}" if mc is not None else "—",
                        "highest score" + (f" · {', '.join(f'{d.confidence:.2f}' for d in res.detections[1:4])}"
                                           if res.count > 1 else ""))
        sp = res.speed
        cap = (f"pre {sp.get('preprocess', 0):.0f} · infer {sp.get('inference', 0):.0f} · post "
               f"{sp.get('postprocess', 0):.0f} ms") if sp else "wall-clock"
        self.s_time.set(f"{res.inference_ms:.0f} ms", cap)
        dev = res.device
        self.s_device.set(dev.split(" – ")[0], dev if " – " in dev else "imgsz " + str(res.imgsz))
        total = res.image_shape[0] * res.image_shape[1]
        self.det_table.setRowCount(res.count)
        for r, d in enumerate(res.detections):
            vals = [r + 1, d.class_name, f"{d.confidence:.3f}", d.area_px, f"{100 * d.area_px / total:.2f} %",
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
            QMessageBox.information(self, "No mask", "The model detected no region, so there is no mask to save.")
            return
        img = {"mask": lambda: binary_mask_image(res), "colored": lambda: colored_mask(res),
               "overlay": lambda: render_overlay(s.segmentation.source_image, res, self.opacity.value() / 100,
                                                 self.cb_contours.isChecked(), self.cb_labels.isChecked())}[what]()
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
