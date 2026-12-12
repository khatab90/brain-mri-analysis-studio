"""Results & Evaluation — summary grid, ground-truth evaluation, comparison, history and export."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout,
                               QHeaderView, QMenu, QMessageBox, QSizePolicy, QTableWidget,
                               QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from app.report_builder import IMAGE_CHOICES, build_report_data, classification_summary
from app.state import AppState
from core.compose import compose_grid
from core.metrics import evaluate, load_reference_mask
from core.report_generator import generate_report, histogram_png
from core.classification import CLASSES, DISPLAY, heatmap_image
from ui.comparison import ComparisonPage
from ui.widgets.common import Card, KeyValueTable, button, label, set_role
from ui.widgets.icons import set_icon
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.responsive import ElidedCombo, FlowGrid
from utils.file_manager import ensure_dir, read_image_unicode, safe_stem, save_image, timestamp
from utils.validators import FILE_DIALOG_FILTER


class ResultsPage(QWidget):
    def __init__(self, state: AppState, navigate) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate = state, navigate
        self._sources: list[tuple[str, np.ndarray]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(6)
        self.head = QHBoxLayout()
        self.head.setSpacing(8)
        self.head.addWidget(label("Results & Evaluation", "h2"))
        self.head.addStretch(1)
        root.addLayout(self.head)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_images(), "Images")
        self.tabs.addTab(self._build_evaluation(), "Evaluation")
        self.compare = ComparisonPage(state, navigate)
        self.compare.layout().setContentsMargins(0, 10, 0, 0)
        self.tabs.addTab(self.compare, "Compare")
        self.tabs.addTab(self._build_history(), "History")
        self.tabs.currentChanged.connect(lambda i: self.compare.refresh() if i == 2 else None)
        self._build_export_bar()

        for sig in (state.image_loaded, state.history_changed, state.classification_changed, state.working_changed):
            sig.connect(self.refresh)
        self.refresh()

    def show_tab(self, name: str) -> None:
        self.tabs.setCurrentIndex({"summary": 0, "images": 0, "evaluation": 1, "compare": 2,
                                   "history": 3}.get(name, 0))

    # ================= layout =================
    def _build_images(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 10, 0, 0)
        lay.setSpacing(8)
        self.t_orig = ImageViewer("Original image", placeholder="No image")
        self.t_proc = ImageViewer("Processed image", placeholder="No processing applied")
        self.t_mask = ImageViewer("Grad-CAM heatmap", placeholder="Classifier not run yet")
        self.t_over = ImageViewer("ConvNeXt overlay", placeholder="Classifier not run yet")
        self.tiles = [self.t_orig, self.t_proc, self.t_mask, self.t_over]
        self.grid = FlowGrid(min_item_width=200, max_cols=4, spacing=10)
        self.grid.set_items(self.tiles)
        lay.addWidget(self.grid, 1)
        return w

    def _build_evaluation(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 10, 0, 0)
        row.setSpacing(12)
        # --- analysis summary ---
        summ = Card("AI classification", icon_name="ai", margins=12, spacing=6)
        self.meas_table = KeyValueTable(key_width=130)
        summ.add(self.meas_table)
        krow = QHBoxLayout()
        krow.addWidget(label("Known label", "key"))
        self.true_combo = ElidedCombo()
        self.true_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.true_combo.addItem("Unknown", "")
        for c in CLASSES:
            self.true_combo.addItem(DISPLAY[c], c)
        self.true_combo.setToolTip("If you know the image's real class (e.g. from the dataset folder), choose it to "
                                   "check the prediction.")
        self.true_combo.activated.connect(lambda i: self.state.set_true_label(self.true_combo.itemData(i) or ""))
        krow.addWidget(self.true_combo, 1)
        summ.add_layout(krow)
        self.verdict = label("", "badge-ok")
        vrow = QHBoxLayout()
        vrow.addWidget(self.verdict)
        vrow.addStretch(1)
        summ.add_layout(vrow)
        from ui.ai_classification import ProbabilityBars
        self.prob_bars = ProbabilityBars()
        summ.add(self.prob_bars)
        self.area_note = label("One class for the whole slice — not a diagnosis. Probabilities are the model's "
                               "softmax output, not clinical likelihoods.", "hint", wrap=True)
        summ.add(self.area_note)
        summ.finish()
        row.addWidget(summ, 1)
        # --- ground-truth evaluation ---
        ev = Card("Ground-truth evaluation (DIP masks)", icon_name="check", margins=12, spacing=6)
        self.gt_label = label("", "muted", wrap=True)
        ev.add(self.gt_label)
        grow = QHBoxLayout()
        self.gt_btn = button("  Load ground-truth mask…", "open")
        self.gt_btn.clicked.connect(self.load_gt)
        self.gt_clear = button("Clear")
        self.gt_clear.clicked.connect(self.clear_gt)
        grow.addWidget(self.gt_btn, 1)
        grow.addWidget(self.gt_clear)
        ev.add_layout(grow)
        self.gt_resize = QCheckBox("Allow resizing a mask of a different size")
        ev.add(self.gt_resize)
        prow = QHBoxLayout()
        prow.addWidget(label("Prediction", "key"))
        self.pred_source = ElidedCombo()
        self.pred_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.pred_source.currentIndexChanged.connect(lambda _i: self._update_mask_previews())
        self._pred_user_choice = ""
        self.pred_source.activated.connect(lambda _i: setattr(self, "_pred_user_choice",
                                                              self.pred_source.currentText()))
        prow.addWidget(self.pred_source, 1)
        ev.add_layout(prow)
        self.mask_source = self.pred_source           # export of the binary mask uses the same choice
        prev = QHBoxLayout()
        prev.setSpacing(8)
        self.v_pred = ImageViewer("Predicted mask", placeholder="—")
        self.v_gt = ImageViewer("Ground truth mask", placeholder="Load a mask")
        for v in (self.v_pred, self.v_gt):
            v.setMinimumHeight(70)
            prev.addWidget(v)
        ev.add_layout(prev, 1)
        self.eval_btn = button("  Calculate Dice and IoU", "play", "primary")
        self.eval_btn.clicked.connect(self.compute_eval)
        scores = QHBoxLayout()
        scores.setSpacing(16)
        scores.addWidget(self.eval_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.dice_value = label("—", "score")
        self.iou_value = label("—", "score")
        for name, val in (("Dice score", self.dice_value), ("IoU score", self.iou_value)):
            col = QVBoxLayout()
            col.setSpacing(0)
            col.addWidget(label(name, "key"))
            col.addWidget(val)
            scores.addLayout(col)
        scores.addStretch(1)
        ev.add_layout(scores)
        self.eval_table = KeyValueTable(key_width=110)
        self.eval_table.hide()                         # details go into one compact line below
        self.eval_note = label("", "hint", wrap=True)
        ev.add(self.eval_note)
        row.addWidget(ev, 1)
        return w

    def _build_export_bar(self) -> None:
        self.pdf_btn = button("  Generate PDF report", "pdf", "primary")
        self.pdf_btn.clicked.connect(self.export_pdf)
        self.export_tool = QToolButton()
        self.export_tool.setText("Export")
        set_icon(self.export_tool, "export")
        self.export_tool.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.export_tool.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.export_tool.setToolTip("Save images (processed, DIP mask, Grad-CAM, histogram, comparison)")
        menu = QMenu(self.export_tool)
        self.export_actions = {}
        for key, text in (("processed", "Processed image…"), ("mask", "Binary mask (selected DIP result)…"),
                          ("overlay", "ConvNeXt overlay…"), ("heatmap", "Grad-CAM heatmap…"),
                          ("histogram", "Histogram plot…"),
                          ("comparison", "Comparison image…"), ("all", "Export everything to a folder")):
            if key == "all":
                menu.addSeparator()
            self.export_actions[key] = menu.addAction(text, lambda k=key: self.export(k))
        self.export_tool.setMenu(menu)
        self.report_tool = QToolButton()
        set_icon(self.report_tool, "layers")
        self.report_tool.setToolTip("Choose which images the PDF report contains")
        self.report_tool.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        rmenu = QMenu(self.report_tool)
        self.include = {}
        for k, text in IMAGE_CHOICES.items():
            a = rmenu.addAction(text)
            a.setCheckable(True)
            a.setChecked(k not in ("stages", "heatmap"))
            self.include[k] = a
        self.report_tool.setMenu(rmenu)
        self.head.addWidget(self.export_tool)
        self.head.addWidget(self.report_tool)
        self.head.addWidget(self.pdf_btn)

    def _build_history(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 10, 0, 0)
        lay.setSpacing(6)
        self.hist_table = QTableWidget(0, 6)
        self.hist_table.setHorizontalHeaderLabels(["#", "Operation", "Parameters", "Time (ms)", "Status", "Executed"])
        self.hist_table.verticalHeader().hide()
        hh = self.hist_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.hist_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hist_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.hist_table.setWordWrap(False)
        self.hist_table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.hist_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.hist_table.cellDoubleClicked.connect(self._history_double)
        self.hist_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.hist_table, 1)
        self.hist_note = label("", "hint", wrap=True)
        lay.addWidget(self.hist_note)
        lay.addWidget(label("Double-click a successful entry to make it the working image.", "hint", wrap=True))
        from ui.widgets.responsive import on_resize
        on_resize(self.hist_table, lambda _w: self.refresh() if self.isVisible() else None)
        return w

    # ================= refresh =================
    def on_show(self) -> None:
        self.refresh()
        if self.tabs.currentIndex() == 1:
            self.compare.refresh()

    def _binary_sources(self) -> list[tuple[str, np.ndarray]]:
        s = self.state
        out: list[tuple[str, np.ndarray]] = []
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
        run = s.classification
        proc = s.working_image() if s.history.current >= 0 else None
        mask = heatmap_image(run.result.cam) if run is not None and run.result.cam is not None else None
        over = s.cam_overlay() if run is not None else None
        self._tile_images = {id(self.t_orig): s.original, id(self.t_proc): proc, id(self.t_mask): mask,
                             id(self.t_over): over}
        self.t_orig.set_image(s.original)
        self.t_proc.set_title(f"Processed — {s.working_label()}" if proc is not None else "Processed image")
        self.t_proc.set_image(proc)
        self.t_mask.view.set_placeholder("Grad-CAM was off for this run" if run is not None else "Classifier not run yet")
        self.t_over.set_title(f"ConvNeXt — {run.result.pred_label} {run.result.confidence * 100:.1f} %"
                              if run is not None else "ConvNeXt overlay")
        self.t_mask.set_image(mask)
        self.t_over.set_image(over)

        summary, probs = classification_summary(s)
        if summary is None:
            self.meas_table.set_data({"Status": "Run the AI classifier to see its result here."})
            self.verdict.setText("")
            self.verdict.hide()
        else:
            data = {"Predicted class": summary["Predicted class"],
                    "Confidence": summary["Confidence (softmax probability)"],
                    "Second class": f"{probs[1]['class']} {probs[1]['probability']}" if len(probs) > 1 else "—",
                    "Model input": summary["Model input"],
                    "Inference time": summary["Inference time"],
                    "Device": summary["Inference device"]}
            self.meas_table.set_data(data)
            if s.true_label:
                ok = s.true_label == s.classification.result.pred_class
                self.verdict.setText("✓ Correct" if ok else "✗ Incorrect")
                set_role(self.verdict, "badge-ok" if ok else "badge-err")
                self.verdict.setToolTip(f"Known label {DISPLAY[s.true_label]}, prediction "
                                        f"{s.classification.result.pred_label}")
            else:
                self.verdict.setText("")
        self.verdict.setVisible(bool(self.verdict.text()))
        self.prob_bars.set_result(s.classification.result if s.classification is not None else None)
        self.prob_bars.setVisible(s.classification is not None and self.height() >= 520)
        idx = self.true_combo.findData(s.true_label)
        self.true_combo.setCurrentIndex(max(0, idx))
        self.true_combo.setEnabled(has)

        # evaluation
        self.pred_source.blockSignals(True)
        self.pred_source.clear()
        self._sources = self._binary_sources()
        self.pred_source.addItems([n for n, _ in self._sources])
        choice = self._pred_user_choice
        if choice and self.pred_source.findText(choice) >= 0:
            self.pred_source.setCurrentText(choice)
        self.pred_source.blockSignals(False)
        self.gt_btn.setEnabled(has)
        self.gt_btn.setToolTip("" if has else "Open an MRI image first")
        self.gt_clear.setEnabled(s.ground_truth is not None)
        can_eval = s.ground_truth is not None and bool(self._sources)
        self.eval_btn.setEnabled(can_eval)
        if s.ground_truth is None:
            self.eval_btn.setToolTip("Load a ground-truth mask first")
            self.gt_label.setText("Load the expert (reference) mask that belongs to this image, e.g. the _mask.tif "
                                  "file from the LGG dataset.")
        elif not self._sources:
            self.eval_btn.setToolTip("Apply a thresholding, morphology or connected-components step first")
            self.gt_label.setText(f"Ground truth: {s.ground_truth_name}. Now create a binary mask in Image "
                                  "Processing (thresholding / morphology).")
        else:
            self.eval_btn.setToolTip("")
            self.gt_label.setText(f"Ground truth: {s.ground_truth_name}  ({int(s.ground_truth.sum())} foreground px)")
        if s.evaluation:
            self.dice_value.setText(s.evaluation["Dice coefficient"])
            self.iou_value.setText(s.evaluation["IoU (Jaccard index)"])
            ev = s.evaluation
            self.eval_table.set_data({k: v for k, v in ev.items()
                                      if k in ("Prediction evaluated", "Precision", "Recall (sensitivity)",
                                               "TP / FP / FN (px)")})
            self.eval_note.setText(f"Precision {ev['Precision']} · Recall {ev['Recall (sensitivity)']} · "
                                   f"TP/FP/FN {ev['TP / FP / FN (px)']}")
            self.eval_note.setToolTip(s.evaluation_note)
        else:
            self.dice_value.setText("—")
            self.iou_value.setText("—")
            self.eval_table.set_data([])
            self.eval_note.setText("Dice and IoU are calculated only against a valid ground-truth mask. Without one "
                                   "the prediction cannot be scored." if s.ground_truth is None else
                                   "Press Calculate Dice and IoU.")
        self._update_mask_previews()

        # history — latest entries that fit (the table never scrolls)
        allh = s.history.entries
        fit = max(1, (self.hist_table.height() - self.hist_table.horizontalHeader().height() - 4) //
                  max(22, self.hist_table.verticalHeader().defaultSectionSize()))
        h = allh[-fit:] if self.hist_table.height() > 60 else allh
        self.hist_note.setText(f"Showing the latest {len(h)} of {len(allh)} operations." if len(h) < len(allh)
                               else "Every operation is kept; nothing is overwritten.")
        self.hist_table.setRowCount(len(h))
        for r, e in enumerate(h):
            vals = [e.index + 1, e.op_name, e.params_text(), f"{e.exec_ms:.1f}",
                    e.status + (f" — {e.message}" if e.message else ""), f"{e.timestamp:%H:%M:%S}"]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if e.index == s.history.current:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.hist_table.setItem(r, c, it)

        self.export_actions["processed"].setEnabled(proc is not None)
        self.export_actions["mask"].setEnabled(bool(self._sources))
        self.export_actions["overlay"].setEnabled(run is not None and run.result.cam is not None)
        self.export_actions["heatmap"].setEnabled(run is not None and run.result.cam is not None)
        for k in ("histogram", "comparison", "all"):
            self.export_actions[k].setEnabled(has)
        self.export_tool.setEnabled(has)
        self.pdf_btn.setEnabled(has)
        self.pdf_btn.setToolTip("" if has else "Open an MRI image first")

    def _update_mask_previews(self) -> None:
        s = self.state
        i = self.pred_source.currentIndex()
        pred = self._sources[i][1] if 0 <= i < len(self._sources) else None
        self.v_pred.set_image(pred.astype(np.uint8) * 255 if pred is not None else None)
        self.v_gt.set_image(s.ground_truth.astype(np.uint8) * 255 if s.ground_truth is not None else None)

    def _history_double(self, row: int, _col: int) -> None:
        item = self.hist_table.item(row, 0)
        idx = int(item.text()) - 1 if item is not None else -1
        if 0 <= idx < len(self.state.history.entries) and self.state.history.entries[idx].status == "success":
            self.state.select_history(idx)

    # ================= ground truth =================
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
            QMessageBox.warning(self, "Mask size mismatch", f"{exc}\n\nTick “Allow resizing a mask of a different "
                                "size” only if the mask belongs to this image.")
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
        s.stats_changed.emit()

    # ================= exports =================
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
        self.state.stats_changed.emit()

    def _images_for(self, key: str) -> np.ndarray | None:
        s = self.state
        if key == "processed":
            return s.working_image() if s.history.current >= 0 else None
        if key == "mask":
            i = self.pred_source.currentIndex()
            return (self._sources[i][1].astype(np.uint8) * 255) if 0 <= i < len(self._sources) else None
        if key == "overlay":
            run = s.classification
            return s.cam_overlay() if run is not None and run.result.cam is not None else None
        if key == "heatmap":
            run = s.classification
            return heatmap_image(run.result.cam) if run is not None and run.result.cam is not None else None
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
            path = self._save_dialog(key)
            if path:
                self._record(save_image(path, img))
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))

    def _export_all(self) -> None:
        s = self.state
        folder = ensure_dir(self._default_dir() / f"{self._stem()}_{timestamp()}")
        written = []
        for key in ("processed", "mask", "overlay", "heatmap", "comparison"):
            img = self._images_for(key)
            if img is not None:
                written.append(save_image(folder / f"{self._stem()}_{key}.png", img))
        (folder / f"{self._stem()}_histogram.png").write_bytes(
            histogram_png(s.original, s.working_image() if s.history.current >= 0 else None))
        written.append(folder / f"{self._stem()}_histogram.png")
        pdf = generate_report(folder / f"{self._stem()}_report.pdf", build_report_data(s, self._include()))
        written.append(pdf)
        for p in written:
            s.settings.add_recent_export(str(p))
        s.stats_changed.emit()
        s.status_message.emit(f"{len(written)} files written to {folder}", 8000)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _include(self) -> dict[str, bool]:
        return {k: a.isChecked() for k, a in self.include.items()}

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
        s.status_message.emit(f"PDF report saved: {out}", 8000)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
