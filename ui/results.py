"""Results & Evaluation page — measurements, ground-truth metrics, history, exports, PDF report."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QMessageBox, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from app.report_builder import IMAGE_CHOICES, build_report_data, segmentation_summary
from app.state import AppState
from core.compose import compose_grid
from core.metrics import binarize_mask, evaluate, load_reference_mask
from core.report_generator import generate_report, histogram_png
from core.segmentation import binary_mask_image, render_overlay
from ui.widgets.common import Banner, Card, KeyValueTable, button, label
from ui.widgets.image_viewer import ImageViewer
from utils.file_manager import ensure_dir, read_image_unicode, safe_stem, save_image, timestamp
from utils.validators import FILE_DIALOG_FILTER, is_binary


class ResultsPage(QWidget):
    def __init__(self, state: AppState, navigate) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate = state, navigate

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("Transparent")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(22, 18, 22, 22)
        lay.setSpacing(14)
        lay.addWidget(label("Results and Evaluation", "h2"))
        lay.addWidget(label("Summary of the processed image and the model prediction. Predictions are not "
                            "ground truth; Dice and IoU need a reference mask.", "muted", wrap=True))

        tiles = QGridLayout()
        tiles.setSpacing(10)
        self.t_orig = ImageViewer("Original image", toolbar=False, placeholder="No image")
        self.t_proc = ImageViewer("Final processed image", toolbar=False, placeholder="No processing applied")
        self.t_mask = ImageViewer("YOLO segmentation mask", toolbar=False, placeholder="No segmentation")
        self.t_over = ImageViewer("Overlay result", toolbar=False, placeholder="No segmentation")
        for i, t in enumerate((self.t_orig, self.t_proc, self.t_mask, self.t_over)):
            t.setMinimumHeight(260)
            tiles.addWidget(t, 0, i)
        lay.addLayout(tiles)

        row = QHBoxLayout()
        row.setSpacing(14)
        meas = Card("Segmentation results & measurements", icon_name="results")
        self.meas_table = KeyValueTable(key_width=200)
        meas.add(self.meas_table)
        self.meas_note = label("“Predicted Mask Area Percentage” = predicted mask pixels ÷ image pixels × 100. "
                               "It is not a tumour volume or a clinical measurement.", "small", wrap=True)
        meas.add(self.meas_note)
        meas.finish()
        row.addWidget(meas, 1)

        ev = Card("Evaluation against ground truth", icon_name="check")
        self.gt_label = label("No reference mask loaded.", "muted", wrap=True)
        ev.add(self.gt_label)
        grow = QHBoxLayout()
        self.gt_btn = button("  Load ground-truth mask…", "open")
        self.gt_btn.clicked.connect(self.load_gt)
        self.gt_clear = button("Clear")
        self.gt_clear.clicked.connect(self.clear_gt)
        grow.addWidget(self.gt_btn, 1)
        grow.addWidget(self.gt_clear)
        ev.add_layout(grow)
        self.gt_resize = QCheckBox("Allow nearest-neighbour resize if sizes differ")
        ev.add(self.gt_resize)
        ev.add(label("Prediction to evaluate", "key"))
        self.pred_source = QComboBox()
        ev.add(self.pred_source)
        self.eval_btn = button("  Compute Dice and IoU", "play", "primary")
        self.eval_btn.clicked.connect(self.compute_eval)
        ev.add(self.eval_btn)
        self.eval_table = KeyValueTable(key_width=170)
        ev.add(self.eval_table)
        self.eval_note = label("", "small", wrap=True)
        ev.add(self.eval_note)
        ev.finish()
        row.addWidget(ev, 1)
        lay.addLayout(row)

        hc = Card("Processing history", icon_name="history")
        self.hist_table = QTableWidget(0, 7)
        self.hist_table.setHorizontalHeaderLabels(["#", "Operation", "Stage", "Parameters", "Time (ms)", "Status",
                                                   "Executed"])
        self.hist_table.verticalHeader().hide()
        hh = self.hist_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.hist_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hist_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.hist_table.setMinimumHeight(200)
        self.hist_table.cellDoubleClicked.connect(self._history_double)
        hc.add(self.hist_table)
        hc.add(label("Double-click a successful entry to make it the working image.", "small"))
        lay.addWidget(hc)

        ex = Card("Export", icon_name="export")
        brow = QGridLayout()
        brow.setSpacing(8)
        self.export_buttons = {}
        specs = [("processed", "Processed image"), ("mask", "Binary mask"), ("overlay", "YOLO overlay"),
                 ("histogram", "Histogram plot"), ("comparison", "Comparison image"), ("all", "Export all to folder")]
        for i, (key, text) in enumerate(specs):
            b = button(f"  {text}", "export" if key == "all" else "save")
            b.clicked.connect(lambda _=False, k=key: self.export(k))
            brow.addWidget(b, i // 3, i % 3)
            self.export_buttons[key] = b
        ex.add_layout(brow)
        self.mask_source = QComboBox()
        msrow = QHBoxLayout()
        msrow.addWidget(label("Binary mask source:", "key"))
        msrow.addWidget(self.mask_source, 1)
        ex.add_layout(msrow)
        ex.add(label("PDF report — images to include", "h3"))
        cgrid = QGridLayout()
        self.include: dict[str, QCheckBox] = {}
        for i, (k, text) in enumerate(IMAGE_CHOICES.items()):
            cb = QCheckBox(text)
            cb.setChecked(k != "stages" and k != "colored")
            cgrid.addWidget(cb, i // 2, i % 2)
            self.include[k] = cb
        ex.add_layout(cgrid)
        prow = QHBoxLayout()
        self.pdf_btn = button("  Generate PDF report", "pdf", "primary")
        self.pdf_btn.clicked.connect(self.export_pdf)
        prow.addWidget(self.pdf_btn)
        prow.addStretch(1)
        ex.add_layout(prow)
        lay.addWidget(ex)
        lay.addStretch(1)

        for sig in (state.image_loaded, state.history_changed, state.segmentation_changed, state.working_changed):
            sig.connect(self.refresh)
        self.refresh()

    # ---------- refresh ----------
    def on_show(self) -> None:
        self.refresh()

    def _binary_sources(self) -> list[tuple[str, np.ndarray]]:
        s = self.state
        out: list[tuple[str, np.ndarray]] = []
        res = s.displayed_segmentation()
        if res is not None and s.segmentation is not None:
            out.append(("YOLO predicted mask (AI)", res.union_mask()))
        for stage, name in (("threshold", "Latest thresholding result (DIP)"),
                            ("morphology", "Latest morphology result (DIP)")):
            e = s.history.latest_for_stage(stage)
            if e is not None and e.output is not None and e.output.ndim == 2:
                out.append((f"{name} — {e.label}", e.output > 0))
        e = s.history.latest_for_stage("components")
        if e is not None and "binary_mask" in e.extra:
            out.append((f"Connected-component regions (DIP) — {e.label}", e.extra["binary_mask"] > 0))
        return out

    def refresh(self) -> None:
        s = self.state
        has = s.has_image
        self.t_orig.set_image(s.original)
        self.t_proc.set_image(s.working_image() if s.history.current >= 0 else None,
                              s.working_label() if s.history.current >= 0 else None)
        res = s.displayed_segmentation()
        if res is not None and s.segmentation is not None:
            self.t_mask.view.set_placeholder("No region detected — no mask")
            self.t_mask.set_image(binary_mask_image(res) if res.has_mask else None)
            self.t_over.set_image(render_overlay(s.segmentation.source_image, res,
                                                 float(s.settings.get("mask_opacity"))))
        else:
            self.t_mask.view.set_placeholder("No segmentation")
            self.t_mask.set_image(None)
            self.t_over.set_image(None)

        summary, dets, measurements = segmentation_summary(s)
        if summary is None:
            self.meas_table.set_data({"Status": "YOLO segmentation has not been run for this image."})
        else:
            data = dict(summary)
            if len(dets) > 1:
                data["All confidences"] = ", ".join(d["confidence"] for d in dets)
            data.update(measurements or {"Predicted mask area": "No valid mask — not calculated"})
            self.meas_table.set_data(data)

        # evaluation
        prev = self.pred_source.currentText()
        self.pred_source.blockSignals(True)
        self.pred_source.clear()
        self._sources = self._binary_sources()
        self.pred_source.addItems([n for n, _ in self._sources])
        if prev:
            self.pred_source.setCurrentText(prev)
        self.pred_source.blockSignals(False)
        prev_m = self.mask_source.currentText()
        self.mask_source.clear()
        self.mask_source.addItems([n for n, _ in self._sources])
        if prev_m:
            self.mask_source.setCurrentText(prev_m)
        self.gt_btn.setEnabled(has)
        self.gt_clear.setEnabled(s.ground_truth is not None)
        self.eval_btn.setEnabled(s.ground_truth is not None and bool(self._sources))
        if s.ground_truth is None:
            self.gt_label.setText("No reference mask loaded.")
            self.eval_table.set_data({"Dice": "not calculated", "IoU": "not calculated"})
            self.eval_note.setText("Dice and IoU are only computed when a valid ground-truth (reference) mask is "
                                   "supplied, e.g. an expert annotation from the dataset. Without one, the "
                                   "prediction cannot be scored.")
        else:
            self.gt_label.setText(f"Reference mask: {s.ground_truth_name}  "
                                  f"({s.ground_truth.shape[1]} × {s.ground_truth.shape[0]}, "
                                  f"{int(s.ground_truth.sum())} foreground px)")
            if s.evaluation:
                self.eval_table.set_data(s.evaluation)
                self.eval_note.setText(s.evaluation_note)
            else:
                self.eval_table.set_data({"Dice": "press Compute", "IoU": "press Compute"})
                self.eval_note.setText("")

        # history
        h = s.history.entries
        self.hist_table.setRowCount(len(h))
        for r, e in enumerate(h):
            vals = [e.index + 1, e.op_name, e.stage, e.params_text(), f"{e.exec_ms:.1f}",
                    e.status + (f" — {e.message}" if e.message else ""), f"{e.timestamp:%H:%M:%S}"]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if r == s.history.current:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.hist_table.setItem(r, c, it)

        self.export_buttons["processed"].setEnabled(s.history.current >= 0)
        self.export_buttons["mask"].setEnabled(bool(self._sources))
        self.export_buttons["overlay"].setEnabled(res is not None)
        for k in ("histogram", "comparison", "all"):
            self.export_buttons[k].setEnabled(has)
        self.pdf_btn.setEnabled(has)

    def _history_double(self, row: int, _col: int) -> None:
        if 0 <= row < len(self.state.history.entries) and self.state.history.entries[row].status == "success":
            self.state.select_history(row)

    # ---------- ground truth ----------
    def load_gt(self) -> None:
        s = self.state
        path, _ = QFileDialog.getOpenFileName(self, "Load ground-truth mask", "", FILE_DIALOG_FILTER)
        if not path:
            return
        raw = read_image_unicode(path)
        if raw is None:
            QMessageBox.warning(self, "Invalid mask", "The file could not be read as an image.")
            return
        target = s.original.shape[:2]
        try:
            mask, notes = load_reference_mask(raw if raw.dtype == np.uint8 else (raw > 0).astype(np.uint8) * 255,
                                              target, self.gt_resize.isChecked())
        except ValueError as exc:
            QMessageBox.warning(self, "Mask size mismatch", f"{exc}\n\nTick “Allow nearest-neighbour resize” "
                                "only if the mask belongs to this image.")
            return
        s.ground_truth = mask
        s.ground_truth_name = Path(path).name
        s.evaluation = None
        s.evaluation_note = "\n".join(notes)
        self.refresh()

    def clear_gt(self) -> None:
        s = self.state
        s.ground_truth, s.ground_truth_name, s.evaluation, s.evaluation_note = None, "", None, ""
        self.refresh()

    def compute_eval(self) -> None:
        s = self.state
        i = self.pred_source.currentIndex()
        if s.ground_truth is None or not (0 <= i < len(self._sources)):
            return
        name, pred = self._sources[i]
        if pred.shape != s.ground_truth.shape:
            QMessageBox.warning(self, "Size mismatch",
                                f"The prediction is {pred.shape[1]}×{pred.shape[0]} but the reference mask is "
                                f"{s.ground_truth.shape[1]}×{s.ground_truth.shape[0]}. Evaluate a prediction made at "
                                "the original resolution (e.g. no resizing).")
            return
        ev = evaluate(pred, s.ground_truth)
        fmt = lambda v: "undefined" if v != v else f"{v:.4f}"  # noqa: E731 (NaN check)
        s.evaluation = {
            "Prediction evaluated": name,
            "Reference mask": s.ground_truth_name,
            "Dice coefficient": f"{ev.dice:.4f}",
            "IoU (Jaccard index)": f"{ev.iou:.4f}",
            "Precision": fmt(ev.precision),
            "Recall (sensitivity)": fmt(ev.recall),
            "TP / FP / FN (px)": f"{ev.tp} / {ev.fp} / {ev.fn}",
        }
        note = "Dice = 2|P∩G| / (|P|+|G|),  IoU = |P∩G| / |P∪G|, computed pixel-wise against the supplied reference."
        if not pred.any() and not s.ground_truth.any():
            note += " Both masks are empty: scores are 1.0 by convention."
        s.evaluation_note = note
        self.refresh()

    # ---------- exports ----------
    def _default_dir(self) -> Path:
        return ensure_dir(self.state.settings.get("export_dir"))

    def _stem(self) -> str:
        return safe_stem(self.state.image.name if self.state.image else "image")

    def _save_dialog(self, kind: str, ext: str = ".png", flt: str = "PNG (*.png);;TIFF (*.tif);;BMP (*.bmp)") -> str:
        default = self._default_dir() / f"{self._stem()}_{kind}_{timestamp()}{ext}"
        path, _ = QFileDialog.getSaveFileName(self, f"Save {kind}", str(default), flt)
        return path

    def _record(self, path: Path) -> None:
        self.state.settings.add_recent_export(str(path))
        self.state.status_message.emit(f"Saved {path}", 6000)

    def _images_for(self, key: str) -> np.ndarray | None:
        s = self.state
        if key == "processed":
            return s.working_image() if s.history.current >= 0 else None
        if key == "mask":
            i = self.mask_source.currentIndex()
            return (self._sources[i][1].astype(np.uint8) * 255) if 0 <= i < len(self._sources) else None
        if key == "overlay":
            res = s.displayed_segmentation()
            return render_overlay(s.segmentation.source_image, res, float(s.settings.get("mask_opacity"))) \
                if res is not None else None
        if key == "comparison":
            items = s.stage_results()
            if s.history.current >= 0:
                items.insert(1, (f"Final processed — {s.working_label()}", "dip", s.working_image()))
            return compose_grid(items[:9])
        return None

    def export(self, key: str) -> None:
        s = self.state
        if not s.has_image:
            return
        try:
            if key == "all":
                self._export_all()
                return
            if key == "histogram":
                path = self._save_dialog("histogram", ".png", "PNG (*.png)")
                if not path:
                    return
                data = histogram_png(s.original, s.working_image() if s.history.current >= 0 else None)
                p = Path(path)
                p.write_bytes(data)
                self._record(p)
                return
            img = self._images_for(key)
            if img is None:
                QMessageBox.information(self, "Nothing to export", "This result is not available yet.")
                return
            if key == "mask" and not img.any() and self.mask_source.currentText().startswith("YOLO"):
                QMessageBox.information(self, "No mask", "The model detected no region, so there is no mask to save.")
                return
            path = self._save_dialog(key)
            if path:
                self._record(save_image(path, img))
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _export_all(self) -> None:
        s = self.state
        folder = ensure_dir(self._default_dir() / f"{self._stem()}_{timestamp()}")
        written = []
        for key in ("processed", "mask", "overlay", "comparison"):
            img = self._images_for(key)
            if key == "mask" and img is not None and not img.any() and self.mask_source.currentText().startswith("YOLO"):
                continue  # the model detected nothing: no mask file is written
            if img is not None:
                written.append(save_image(folder / f"{self._stem()}_{key}.png", img))
        (folder / f"{self._stem()}_histogram.png").write_bytes(
            histogram_png(s.original, s.working_image() if s.history.current >= 0 else None))
        written.append(folder / f"{self._stem()}_histogram.png")
        pdf = generate_report(folder / f"{self._stem()}_report.pdf", build_report_data(s, self._include()))
        written.append(pdf)
        for p in written:
            s.settings.add_recent_export(str(p))
        QMessageBox.information(self, "Export complete", f"{len(written)} files written to:\n{folder}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _include(self) -> dict[str, bool]:
        return {k: cb.isChecked() for k, cb in self.include.items()}

    def export_pdf(self) -> None:
        s = self.state
        if not s.has_image:
            return
        default = self._default_dir() / f"{self._stem()}_report_{timestamp()}.pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", str(default), "PDF (*.pdf)")
        if not path:
            return
        try:
            out = generate_report(path, build_report_data(s, self._include()))
        except Exception as exc:
            QMessageBox.warning(self, "Report failed", str(exc))
            return
        self._record(out)
        if QMessageBox.question(self, "Report created", f"Report saved to:\n{out}\n\nOpen it now?") == \
                QMessageBox.StandardButton.Yes:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
