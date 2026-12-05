"""Image Processing Workspace — 10-stage pipeline, live preview, history, education."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QScrollArea,
                               QSizePolicy, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from app import theme
from app.state import AppState
from core.education import STAGE_NOTES, explanation_for
from core.history import HistoryEntry
from core.op_result import OpResult
from core.operations import OPERATIONS, STAGE_BY_ID, STAGES, Operation, coerce_params
from ui.widgets.common import Card, KeyValueTable, Segmented, button, clear_layout, label, separator
from ui.widgets.compare_slider import SliderCompare
from ui.widgets.histogram_widget import HistogramWidget
from ui.widgets.icons import icon
from ui.widgets.image_viewer import ImageViewer, link_group, link_views
from ui.widgets.param_panel import ParamPanel
from workers.processing_worker import processing_pool, run_async

VIEW_MODES = ["Original", "Processed", "Side by side", "Slider"]


def _run_op(op: Operation, img: np.ndarray, params: dict[str, Any]) -> tuple[OpResult, float]:
    t0 = time.perf_counter()
    res = op.run(img, params)
    return res, (time.perf_counter() - t0) * 1000


class ProcessingPage(QWidget):
    def __init__(self, state: AppState, navigate) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate = state, navigate
        self.stage_id = "acquisition"
        self.op_id = "acquisition"
        self.op_params: dict[str, dict[str, Any]] = {k: op.defaults() for k, op in OPERATIONS.items()}
        self.preview: tuple[str, dict, OpResult, float] | None = None
        self._preview_req = 0
        self._busy = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._run_preview)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(6)
        root.addWidget(split)
        split.addWidget(self._build_left())
        split.addWidget(self._build_center())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([260, 860, 410])
        split.setCollapsible(1, False)

        state.image_loaded.connect(self._on_image_loaded)
        state.history_changed.connect(self._refresh_history)
        state.working_changed.connect(self._on_working_changed)
        self.select_stage("acquisition")
        self._on_image_loaded()

    # ================= layout =================
    def _build_left(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        w.setMinimumWidth(255)
        w.setMaximumWidth(330)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 16, 4, 14)
        lay.setSpacing(8)
        lay.addWidget(label("Processing pipeline", "h3"))
        self.stage_list = QListWidget()
        self.stage_list.setObjectName("StageList")
        self.stage_list.setIconSize(QSize(18, 18))
        self.stage_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for s in STAGES:
            it = QListWidgetItem(f"{s.number:>2}   {s.name}")
            it.setData(Qt.ItemDataRole.UserRole, s.id)
            it.setIcon(icon(s.icon))
            self.stage_list.addItem(it)
        self.stage_list.setFixedHeight(10 * 38 + 6)
        self.stage_list.currentItemChanged.connect(self._stage_clicked)
        lay.addWidget(self.stage_list)
        lay.addWidget(separator())
        hrow = QHBoxLayout()
        hrow.addWidget(label("Processing history", "h3"))
        hrow.addStretch(1)
        lay.addLayout(hrow)
        self.history_list = QListWidget()
        self.history_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_list.itemClicked.connect(self._history_clicked)
        self.history_list.setToolTip("Click an entry to use its output as the working image")
        lay.addWidget(self.history_list, 1)
        self.reset_btn = button("  Reset to Original", "reset")
        self.reset_btn.clicked.connect(self._reset_original)
        lay.addWidget(self.reset_btn)
        return w

    def _build_center(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 16, 8, 12)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.view_mode = Segmented(VIEW_MODES, self.state.settings.get("display_mode"),
                                   icons={"Original": "image", "Processed": "layers", "Side by side": "compare",
                                          "Slider": "eye"})
        self.view_mode.changed.connect(lambda _m: self._update_views())
        top.addWidget(self.view_mode)
        self.input_label = label("", "small")
        self.input_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.input_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.input_label, 1)
        lay.addLayout(top)

        self.view_stack = QStackedWidget()
        self.single = ImageViewer("Original", placeholder="Load an image in the Image Workspace")
        sbs = QWidget()
        sbs.setObjectName("Transparent")
        sl = QHBoxLayout(sbs)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.before = ImageViewer("Before")
        self.after = ImageViewer("After", placeholder="Apply an operation to see the result")
        link_views(self.before.view, self.after.view)
        sl.addWidget(self.before)
        sl.addWidget(self.after)
        self.slider = SliderCompare()
        slider_frame = QWidget()
        slider_frame.setObjectName("Transparent")
        sfl = QVBoxLayout(slider_frame)
        sfl.setContentsMargins(0, 0, 0, 0)
        sfl.addWidget(self.slider)
        sfl.addWidget(label("Drag the divider to compare the input (left) with the result (right).", "small"))
        self.view_stack.addWidget(self.single)
        self.view_stack.addWidget(sbs)
        self.view_stack.addWidget(slider_frame)
        lay.addWidget(self.view_stack, 1)

        hist_card = Card(None, margins=10, spacing=4)
        hrow = QHBoxLayout()
        hrow.addWidget(label("Histogram — before vs. after", "h3"))
        hrow.addStretch(1)
        self.hist_toggle = QCheckBox("Show")
        self.hist_toggle.setChecked(True)
        hrow.addWidget(self.hist_toggle)
        hist_card.add_layout(hrow)
        self.hist = HistogramWidget(height=1.9)
        self.hist.setFixedHeight(175)
        hist_card.add(self.hist)
        self.hist_toggle.toggled.connect(self.hist.setVisible)
        lay.addWidget(hist_card)
        return w

    def _build_right(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(390)
        scroll.setMaximumWidth(520)
        body = QWidget()
        body.setObjectName("Transparent")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 16, 14, 14)
        lay.setSpacing(10)

        self.stage_title = label("", "h2")
        lay.addWidget(self.stage_title)
        self.op_selector_holder = QVBoxLayout()
        lay.addLayout(self.op_selector_holder)
        self.op_selector: Segmented | None = None
        self.op_short = label("", "muted", wrap=True)
        lay.addWidget(self.op_short)

        self.param_card = Card("Parameters", icon_name="process")
        self.params = ParamPanel()
        self.params.changed.connect(self._params_changed)
        self.param_card.add(self.params)
        self.live_cb = QCheckBox("Live preview while adjusting")
        self.live_cb.setChecked(bool(self.state.settings.get("live_preview")))
        self.live_cb.toggled.connect(lambda v: self.state.settings.set("live_preview", v))
        self.param_card.add(self.live_cb)
        brow = QHBoxLayout()
        self.apply_btn = button("  Apply", "play", "primary", "Run on the working image and record in history")
        self.apply_btn.clicked.connect(self.apply)
        self.reset_params_btn = button("  Reset parameters", "reset")
        self.reset_params_btn.clicked.connect(self.params.reset)
        brow.addWidget(self.apply_btn, 1)
        brow.addWidget(self.reset_params_btn)
        self.param_card.add_layout(brow)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedHeight(6)
        self.busy.hide()
        self.param_card.add(self.busy)
        self.extra_holder = QVBoxLayout()
        self.param_card.add_layout(self.extra_holder)
        lay.addWidget(self.param_card)

        self.stage_note = label("", "small", wrap=True)
        lay.addWidget(self.stage_note)

        self.result_card = Card("Result information", icon_name="info")
        self.result_state = label("", "badge-info")
        srow = QHBoxLayout()
        srow.addWidget(self.result_state)
        srow.addStretch(1)
        self.result_card.add_layout(srow)
        self.result_table = KeyValueTable(key_width=150)
        self.result_card.add(self.result_table)
        self.result_notes = label("", "small", wrap=True)
        self.result_card.add(self.result_notes)
        self.comp_table = QTableWidget(0, 6)
        self.comp_table.setHorizontalHeaderLabels(["#", "Area (px)", "x", "y", "w × h", "Centroid"])
        self.comp_table.verticalHeader().hide()
        self.comp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.comp_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.comp_table.setMinimumHeight(180)
        self.comp_table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.comp_table.horizontalHeader().setMinimumSectionSize(24)
        self.comp_table.hide()
        self.result_card.add(self.comp_table)
        lay.addWidget(self.result_card)

        self.learn_card = Card("Learn — how it works", icon_name="learn")
        self.learn_toggle = QCheckBox("Educational mode")
        self.learn_toggle.setChecked(bool(self.state.settings.get("show_education")))
        self.learn_card.header.addWidget(self.learn_toggle)
        self.learn_body = QWidget()
        self.learn_body.setObjectName("Transparent")
        self.learn_layout = QVBoxLayout(self.learn_body)
        self.learn_layout.setContentsMargins(0, 0, 0, 0)
        self.learn_layout.setSpacing(6)
        self.learn_card.add(self.learn_body)
        self.learn_toggle.toggled.connect(self._toggle_learn)
        self.learn_body.setVisible(self.learn_toggle.isChecked())
        lay.addWidget(self.learn_card)
        lay.addStretch(1)
        return scroll

    # ================= stage / operation selection =================
    def _stage_clicked(self, cur: QListWidgetItem, _prev) -> None:
        if cur is None:
            return
        sid = cur.data(Qt.ItemDataRole.UserRole)
        stage = STAGE_BY_ID[sid]
        if stage.page:
            self.navigate(stage.page)
            QTimer.singleShot(0, lambda: self._select_list_row(self.stage_id))
            return
        self.select_stage(sid)

    def _select_list_row(self, sid: str) -> None:
        for i in range(self.stage_list.count()):
            if self.stage_list.item(i).data(Qt.ItemDataRole.UserRole) == sid:
                self.stage_list.blockSignals(True)
                self.stage_list.setCurrentRow(i)
                self.stage_list.blockSignals(False)

    def select_stage(self, sid: str) -> None:
        stage = STAGE_BY_ID[sid]
        self.stage_id = sid
        self._select_list_row(sid)
        self.stage_title.setText(f"Stage {stage.number} · {stage.name}")
        if self.op_selector is not None:
            self.op_selector.hide()
            self.op_selector.setParent(None)
            self.op_selector.deleteLater()
            self.op_selector = None
        self._selector_ops: dict[str, str] = {}
        ops = list(stage.operations)
        if len(ops) > 1:
            self.op_selector = Segmented([OPERATIONS[o].name.replace(" Edge Detection", "").replace(" Operator", "")
                                          .replace(" Filter", "").replace(" Threshold", "") for o in ops])
            names = dict(zip(self.op_selector.buttons.keys(), ops))
            self._selector_ops = {v: k for k, v in names.items()}
            self.op_selector.changed.connect(lambda n: self.select_operation(names[n]))
            self.op_selector_holder.addWidget(self.op_selector)
        self.stage_note.setText(STAGE_NOTES.get(sid, ""))
        self.stage_note.setVisible(sid in STAGE_NOTES)
        # stage-specific extras
        clear_layout(self.extra_holder)
        if sid == "noise":
            b = button("  Compare all three filters", "grid")
            b.clicked.connect(self.compare_filters)
            self.extra_holder.addWidget(b)
        self.select_operation(ops[0])

    def select_operation(self, op_id: str) -> None:
        if self.op_id in OPERATIONS and self.params.params:
            self.op_params[self.op_id] = self.params.values()
        self.op_id = op_id
        op = OPERATIONS[op_id]
        if self.op_selector is not None and op_id in getattr(self, "_selector_ops", {}):
            self.op_selector.set_current(self._selector_ops[op_id], emit=False)
        self.op_short.setText(op.short)
        self.params.set_params(op.params)
        self.params.set_values(self.op_params.get(op_id, op.defaults()))
        self.reset_params_btn.setEnabled(bool(op.params))
        self.apply_btn.setText("  Apply" if op_id != "acquisition" else "  Record original in pipeline")
        self.comp_table.setVisible(op_id == "connected_components")
        self.preview = None
        self._fill_education(op_id)
        self._update_views()
        if self.live_cb.isChecked() and self.state.has_image and op.params:
            self._preview_timer.start()

    # ================= education =================
    def _toggle_learn(self, on: bool) -> None:
        self.learn_body.setVisible(on)
        self.state.settings.set("show_education", on)

    def _fill_education(self, op_id: str) -> None:
        clear_layout(self.learn_layout)
        e = explanation_for(op_id)
        if e is None:
            self.learn_layout.addWidget(label("No explanation available.", "muted"))
            return
        self.learn_layout.addWidget(label(e.name, "accent"))

        def section(title: str, text: str, role: str = "muted") -> None:
            self.learn_layout.addWidget(label(title, "h3"))
            self.learn_layout.addWidget(label(text, role, wrap=True, selectable=True))

        section("Definition", e.definition)
        section("Mathematical concept", e.formula, "formula")
        section("Why it is used", e.why)
        section("How it affects the image", e.effect)
        self.learn_layout.addWidget(label("Parameters and their effects", "h3"))
        params_text = "\n".join(f"• {k}: {v}" for k, v in e.parameters)
        self.learn_layout.addWidget(label(params_text, "muted", wrap=True, selectable=True))
        section("Expected output", e.expected)

    # ================= processing =================
    def _input_image(self) -> np.ndarray | None:
        if self.op_id == "acquisition":
            return self.state.original
        return self.state.working_image()

    def _params_changed(self, values: dict) -> None:
        self.op_params[self.op_id] = values
        if self.live_cb.isChecked() and self.state.has_image and OPERATIONS[self.op_id].live_preview:
            self._preview_timer.start()

    def _run_preview(self) -> None:
        img = self._input_image()
        if img is None:
            return
        op = OPERATIONS[self.op_id]
        params = coerce_params(op, self.params.values())
        self._preview_req += 1
        req, op_id = self._preview_req, self.op_id

        def done(payload, _ms):
            if req != self._preview_req or op_id != self.op_id:
                return  # stale result — parameters changed meanwhile
            res, exec_ms = payload
            self.preview = (op_id, params, res, exec_ms)
            self._update_views()

        def failed(msg, _tb):
            if req == self._preview_req:
                self.preview = None
                self.result_state.setText("Preview failed")
                self.result_notes.setText(msg)

        run_async(_run_op, op, img, params, on_done=done, on_error=failed, pool=processing_pool())

    def apply(self) -> None:
        if self._busy:
            return
        img = self._input_image()
        if img is None:
            QMessageBox.information(self, "No image", "Load an MRI image first (Image Workspace or Dashboard).")
            return
        op = OPERATIONS[self.op_id]
        params = coerce_params(op, self.params.values())
        input_ref = -1 if self.op_id == "acquisition" else self.state.history.current
        self._set_busy(True)
        self._preview_req += 1  # invalidate pending previews

        def done(payload, _ms):
            self._set_busy(False)
            res, exec_ms = payload
            entry = HistoryEntry(0, op.id, op.name, op.stage, params, input_ref, res.image, exec_ms, "success",
                                 info=dict(res.info), notes=list(res.notes), extra=dict(res.extra))
            self.preview = None
            self.state.add_history(entry)
            self.state.status_message.emit(f"{op.name} applied in {exec_ms:.1f} ms", 5000)

        def failed(msg, tb):
            self._set_busy(False)
            entry = HistoryEntry(0, op.id, op.name, op.stage, params, input_ref, None, 0.0, "error", msg)
            self.state.add_history(entry)
            QMessageBox.warning(self, f"{op.name} failed", msg)

        run_async(_run_op, op, img, params, on_done=done, on_error=failed, pool=processing_pool())

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.busy.setVisible(busy)
        self.apply_btn.setEnabled(not busy and self.state.has_image)

    # ================= history =================
    def _history_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is None:
            return
        self.preview = None
        self.state.select_history(int(idx))

    def _reset_original(self) -> None:
        self.preview = None
        self.state.reset_to_original()

    def _refresh_history(self) -> None:
        h = self.state.history
        self.history_list.clear()
        orig = QListWidgetItem("◆  Original image")
        orig.setData(Qt.ItemDataRole.UserRole, -1)
        self.history_list.addItem(orig)
        t = theme.tokens()
        for e in h.entries:
            mark = "✓" if e.status == "success" else "✕"
            it = QListWidgetItem(f"{mark}  #{e.index + 1}  {e.op_name}   ·  {e.exec_ms:.1f} ms")
            it.setToolTip(f"{e.op_name}\nParameters: {e.params_text()}\nInput: "
                          f"{'original' if e.input_ref < 0 else '#' + str(e.input_ref + 1)}\n"
                          f"Time: {e.timestamp:%H:%M:%S}\nStatus: {e.status}"
                          + (f"\n{e.message}" if e.message else ""))
            if e.status == "success":
                it.setData(Qt.ItemDataRole.UserRole, e.index)
            else:
                it.setData(Qt.ItemDataRole.UserRole, None)
                it.setForeground(Qt.GlobalColor.red)
            self.history_list.addItem(it)
        row = h.current + 1
        self.history_list.setCurrentRow(row)
        # stage completion marks
        done = h.completed_stages()
        if self.state.segmentation is not None:
            done.add("yolo")
        for i in range(self.stage_list.count()):
            item = self.stage_list.item(i)
            sid = item.data(Qt.ItemDataRole.UserRole)
            st = STAGE_BY_ID[sid]
            item.setText(f"{st.number:>2}   {st.name}" + ("   ✓" if sid in done else ""))
            item.setIcon(icon("check", t["success"]) if sid in done else icon(st.icon))
        self.reset_btn.setEnabled(self.state.has_image and h.current != -1)

    # ================= view updates =================
    def _on_image_loaded(self) -> None:
        self.preview = None
        has = self.state.has_image
        self.apply_btn.setEnabled(has)
        self._refresh_history()
        self._update_views(reset_view=True)

    def _on_working_changed(self) -> None:
        self._update_views()
        if self.live_cb.isChecked() and self.state.has_image and OPERATIONS[self.op_id].params:
            self._preview_timer.start()

    def _pair(self) -> tuple[np.ndarray | None, np.ndarray | None, str, str, OpResult | None, str]:
        """Returns (before, after, before_label, after_label, result, status)."""
        s = self.state
        if not s.has_image:
            return None, None, "Before", "After", None, ""
        if self.preview is not None and self.preview[0] == self.op_id:
            _, _, res, ms = self.preview
            return (self._input_image(), res.image, f"Input: {s.working_label() if self.op_id != 'acquisition' else 'Original'}",
                    f"Preview: {OPERATIONS[self.op_id].name}", res, f"Preview · {ms:.1f} ms · not applied")
        e = s.history.current_entry()
        if e is not None:
            before = s.original if e.input_ref < 0 else s.history.entries[e.input_ref].output
            blabel = "Original" if e.input_ref < 0 else s.history.entries[e.input_ref].label
            res = OpResult(e.output, e.info, e.notes, e.extra)
            return before, e.output, f"Input: {blabel}", f"Result: {e.label}", res, f"Applied · {e.exec_ms:.1f} ms"
        return s.original, None, "Original", "After", None, ""

    def _update_views(self, reset_view: bool = False) -> None:
        s = self.state
        before, after, bl, al, res, status = self._pair()
        mode = self.view_mode.current()
        self.input_label.setText(f"Working image: {s.working_label()}" if s.has_image else "")
        keep = not reset_view
        if mode in ("Original", "Processed"):
            self.view_stack.setCurrentIndex(0)
            if mode == "Original":
                self.single.set_title("Original (read-only)")
                self.single.set_image(s.original, keep_view=keep)
            else:
                self.single.set_title(al if after is not None else "Processed")
                self.single.view.set_placeholder("Apply an operation (or enable live preview) to see the result"
                                                 if s.has_image else "Load an image in the Image Workspace")
                self.single.set_image(after, keep_view=keep)
        elif mode == "Side by side":
            self.view_stack.setCurrentIndex(1)
            self.before.set_title(bl)
            self.after.set_title(al)
            self.before.set_image(before, keep_view=keep)
            self.after.set_image(after, keep_view=keep)
        else:
            self.view_stack.setCurrentIndex(2)
            self.slider.set_images(before, after if after is not None else before, bl.replace("Input: ", ""),
                                   al.replace("Result: ", "").replace("Preview: ", "Preview "))
        # histogram
        thr = res.extra.get("threshold") if res is not None else None
        if before is None:
            self.hist.show_message("Load an image to see its histogram")
        else:
            self.hist.set_images(before, after, "Before", "After", thr)
        # result card
        if res is None:
            self.result_state.setText("No result yet")
            self.result_table.set_data({"Status": "Adjust parameters and press Apply." if s.has_image
                                        else "No image loaded."})
            self.result_notes.setText("")
            self.comp_table.setRowCount(0)
        else:
            self.result_state.setText(status)
            out = res.image
            data = {"Output size": f"{out.shape[1]} × {out.shape[0]} px",
                    "Output channels": 1 if out.ndim == 2 else out.shape[2]}
            data.update({k: v for k, v in res.info.items()})
            self.result_table.set_data(data)
            self.result_notes.setText("\n".join(f"• {n}" for n in res.notes))
            comps = res.extra.get("components")
            if comps is not None and self.op_id == "connected_components":
                self.comp_table.setRowCount(len(comps))
                for r, c in enumerate(comps):
                    vals = [c["display_id"], c["area"], c["x"], c["y"], f"{c['w']} × {c['h']}",
                            f"({c['cx']:.1f}, {c['cy']:.1f})"]
                    for col, v in enumerate(vals):
                        self.comp_table.setItem(r, col, QTableWidgetItem(str(v)))
            else:
                self.comp_table.setRowCount(0)

    def refresh_theme(self) -> None:
        self.hist.refresh_theme()
        self._refresh_history()
        self._update_views()

    def on_show(self) -> None:
        self._refresh_history()
        self._update_views()

    # ================= filter comparison =================
    def compare_filters(self) -> None:
        img = self._input_image()
        if img is None:
            QMessageBox.information(self, "No image", "Load an MRI image first.")
            return
        self.op_params[self.op_id] = self.params.values()
        ops = [OPERATIONS[k] for k in ("gaussian", "median", "bilateral")]
        jobs = [(op, coerce_params(op, self.op_params.get(op.id, op.defaults()))) for op in ops]

        def work():
            return [(op, p, *_run_op(op, img, p)) for op, p in jobs]

        self._set_busy(True)

        def done(results, _ms):
            self._set_busy(False)
            dlg = FilterCompareDialog(self, img, results)
            dlg.exec()

        def failed(msg, _tb):
            self._set_busy(False)
            QMessageBox.warning(self, "Comparison failed", msg)

        run_async(work, on_done=done, on_error=failed, pool=processing_pool())


class FilterCompareDialog(QDialog):
    def __init__(self, parent, img: np.ndarray, results) -> None:
        super().__init__(parent)
        self.setWindowTitle("Noise reduction — filter comparison")
        self.resize(1200, 820)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.addWidget(label("Gaussian vs. median vs. bilateral (current parameters, same input)", "h2"))
        grid = QGridLayout()
        grid.setSpacing(10)
        views = []
        v0 = ImageViewer("Input")
        v0.set_image(img)
        grid.addWidget(v0, 0, 0)
        views.append(v0)
        for i, (op, params, res, ms) in enumerate(results, start=1):
            v = ImageViewer(op.name)
            v.set_image(res.image, f"{ms:.1f} ms · " + ", ".join(f"{k}={val}" for k, val in params.items()))
            grid.addWidget(v, i // 2, i % 2)
            views.append(v)
        link_group([v.view for v in views])
        lay.addLayout(grid, 1)
        lay.addWidget(label("Zoom and pan are synchronised. Watch edges (bilateral, median keep them) and "
                            "flat tissue (Gaussian smooths everything equally). Nothing here is added to "
                            "history — select a filter and press Apply to record it.", "muted", wrap=True))
        close = button("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
