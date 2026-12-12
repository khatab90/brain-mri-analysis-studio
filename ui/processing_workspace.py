"""Image Processing workspace — operations grouped by category, before/after view, focused controls."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QSizePolicy,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout,
                               QWidget)

from app import theme
from app.state import AppState
from core.education import explanation_for
from core.history import HistoryEntry
from core.op_result import OpResult
from core.operations import OPERATIONS, Operation, coerce_params
from ui.widgets.common import KeyValueTable, Segmented, button, clear_layout, label, separator
from ui.widgets.compare_slider import SliderCompare
from ui.widgets.histogram_widget import HistogramWidget
from ui.widgets.icons import icon, set_icon
from ui.widgets.image_viewer import ImageViewer, link_group, link_views
from ui.widgets.param_panel import ParamPanel
from ui.widgets.responsive import Collapsible, ElidedCombo, ElidedLabel, ResponsivePane, SidePanel, on_resize
from workers.processing_worker import processing_pool, run_async

MORPH_OPS = ("erosion", "dilation", "opening", "closing")
# (letter, category, [(entry id, display name)]) — "morphology" groups the four morphological operators
CATEGORIES = [
    ("A", "Brain MRI Tools", [("preset_mri", "MRI Enhancement Preset"), ("skull_strip", "Skull Stripping"),
                              ("bias_correction", "Bias Field Correction"), ("window_level", "Window / Level"),
                              ("tophat", "Top-hat Contrast"), ("asymmetry", "Asymmetry Map")]),
    ("B", "Basic Processing", [("grayscale", "Grayscale"), ("normalize", "Normalization"), ("resize", "Resize")]),
    ("C", "Enhancement", [("hist_eq", "Histogram Equalization"), ("clahe", "CLAHE"), ("gamma", "Gamma Correction"),
                          ("log", "Log Transform"), ("unsharp", "Unsharp Mask / High-boost"),
                          ("laplacian_sharpen", "Laplacian Sharpening"), ("frequency", "Frequency-Domain Filter")]),
    ("D", "Noise Reduction", [("gaussian", "Gaussian Filter"), ("median", "Median Filter"),
                              ("bilateral", "Bilateral Filter"), ("nlmeans", "Non-Local Means"),
                              ("anisotropic", "Anisotropic Diffusion")]),
    ("E", "Edge Detection", [("sobel", "Sobel"), ("canny", "Canny"), ("log_edges", "Laplacian of Gaussian")]),
    ("F", "Segmentation", [("binary_threshold", "Binary Thresholding"), ("otsu", "Otsu Thresholding"),
                           ("morphology", "Morphological Operations"),
                           ("connected_components", "Connected Components"), ("region_growing", "Region Growing"),
                           ("kmeans", "K-means Clustering")]),
]
CATEGORY_OF = {eid: letter for letter, _, items in CATEGORIES for eid, _ in items}
QUALITY_STAGES = ("preprocessing", "enhancement", "noise")
COMPARE_FILTERS = ("gaussian", "median", "bilateral", "nlmeans", "anisotropic")
ENTRY_NAMES = {eid: name for _, _, items in CATEGORIES for eid, name in items}
SHORT_HELP = {
    "preset_mri": "One click: skull stripping → bias-field correction → non-local means → CLAHE inside the brain.",
    "skull_strip": "Removes skull, scalp and background so the next steps measure brain tissue only. "
                   "Check the outline — it is a classical approximation.",
    "bias_correction": "Homomorphic filter: flattens the smooth bright/dark shading of MRI coils while keeping "
                       "tissue contrast.",
    "window_level": "Radiology windowing: spends all grey levels on the brain intensity range.",
    "tophat": "Morphological top-hat: boosts small bright lesions and dark sulci / ventricles.",
    "asymmetry": "Mirrors the slice around the midline; a tumour breaks left–right symmetry. Axial slices only.",
    "grayscale": "Converts a colour image to one intensity channel (Y = 0.299R + 0.587G + 0.114B). "
                 "Grayscale MRI is kept unchanged.",
    "normalize": "Stretches the 1–99 % intensity range of the brain to [a, b] — robust to bright skull pixels.",
    "gamma": "Power-law curve: γ < 1 brightens dark tissue, γ > 1 stretches bright tissue.",
    "log": "Expands dark intensities, compresses bright ones.",
    "unsharp": "Adds back fine detail (image − blur) to sharpen tumour borders and gyri. Denoise first.",
    "laplacian_sharpen": "Subtracts the Laplacian (second derivative) to sharpen edges.",
    "frequency": "FFT → filter (ideal / Butterworth / Gaussian, low or high pass) → inverse FFT. "
                 "Can show the filtered spectrum.",
    "nlmeans": "Averages pixels with similar surrounding patches — strong MRI noise removal with sharp borders.",
    "anisotropic": "Perona–Malik diffusion: smooths inside tissues and stops at edges.",
    "log_edges": "Gaussian smoothing + Laplacian; edges at the zero crossings.",
    "region_growing": "Click the tumour in the Before image: the region grows to connected pixels of similar "
                      "intensity. Compare it with the expert mask in Results.",
    "kmeans": "Clusters brain pixels into k intensity classes (CSF, grey/white matter, lesion).",
    "resize": "Resamples the image to a new size, e.g. 224 × 224 like the ConvNeXt classifier's input size.",
    "hist_eq": "Spreads intensities using the cumulative histogram to raise global contrast. No parameters.",
    "clahe": "Equalizes contrast in small tiles with a clip limit, revealing local detail without boosting "
             "noise too much.",
    "gaussian": "Weighted-average smoothing that removes Gaussian noise; larger σ blurs more (edges too).",
    "median": "Replaces each pixel by the neighbourhood median — best for salt-and-pepper noise, keeps edges.",
    "bilateral": "Edge-preserving smoothing: averages only pixels that are close in position and intensity.",
    "sobel": "First-derivative gradients: bright where intensity changes quickly (tissue boundaries).",
    "canny": "Thin, connected edges using gradient, non-maximum suppression and two thresholds.",
    "binary_threshold": "Pixels above T become white, the rest black. A bright region is not necessarily a tumour.",
    "otsu": "Chooses the threshold automatically by maximizing the between-class variance.",
    "morphology": "Shape operators for binary masks: erosion shrinks, dilation grows, opening removes specks, "
                  "closing fills holes. Threshold the image first.",
    "connected_components": "Labels each connected white region and measures its area and bounding box. "
                            "These are regions, not tumour detections.",
}
VIEW_MODES = ["Before / After", "Slider", "Original", "Result"]
VIEW_ICONS = {"Before / After": "compare", "Slider": "eye", "Original": "image", "Result": "layers"}


def _run_op(op: Operation, img: np.ndarray, params: dict[str, Any],
            roi: np.ndarray | None = None) -> tuple[OpResult, float]:
    t0 = time.perf_counter()
    res = op.run(img, params)
    ms = (time.perf_counter() - t0) * 1000
    if op.stage in QUALITY_STAGES and res.image.ndim == 2:
        from core.quality import quality_info
        from utils.image_conversion import to_gray
        before = img if img.ndim == 2 else to_gray(img)
        try:
            q = quality_info(before, res.image, roi)
        except Exception:  # noqa: BLE001 — metrics must never break an operation
            q = {}
        if q:
            res.info = {**res.info, **q}
    return res, ms


def entry_for(op_id: str) -> str:
    return "morphology" if op_id in MORPH_OPS else op_id


class ProcessingPage(QWidget):
    def __init__(self, state: AppState, navigate) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate = state, navigate
        self.op_id = "skull_strip"
        self.morph_op = "opening"
        self.op_params: dict[str, dict[str, Any]] = {k: op.defaults() for k, op in OPERATIONS.items()}
        self.preview: tuple[str, dict, OpResult, float] | None = None
        self._preview_req = 0
        self._busy = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._run_preview)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)
        root.addLayout(self._build_topbar())
        body = QHBoxLayout()
        body.setSpacing(12)
        self.op_panel = self._build_op_list()
        body.addWidget(self.op_panel)
        self.center = self._build_center()
        self.controls = self._build_controls()
        self.pane = ResponsivePane(self.center, self.controls, breakpoint=640, side_min=310, side_max=380,
                                   ratio=0.34, stacked_height_ratio=0.48)
        body.addWidget(self.pane, 1)
        on_resize(self.center, lambda w: self.view_mode.adapt(max(120, w - 10)))
        on_resize(self.comp_table, lambda _w: QTimer.singleShot(0, self._refill_components))
        root.addLayout(body, 1)

        state.image_loaded.connect(self._on_image_loaded)
        state.history_changed.connect(self._refresh_history)
        state.working_changed.connect(self._on_working_changed)
        self.select_operation("skull_strip")
        self._on_image_loaded()

    # ================= layout =================
    def _build_topbar(self) -> QHBoxLayout:
        top = QHBoxLayout()
        top.setSpacing(8)
        title = label("Image Processing", "h2")
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(label("Working image:", "key"))
        self.history_combo = ElidedCombo()
        self.history_combo.setMinimumWidth(150)
        self.history_combo.setMaximumWidth(320)
        self.history_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.history_combo.setToolTip("Processing history — choose which result the next operation uses")
        self.history_combo.activated.connect(self._history_selected)
        top.addWidget(self.history_combo, 1)
        self.reset_btn = button("Reset to Original", "reset", tooltip="Use the unmodified original image again")
        self.reset_btn.clicked.connect(self._reset_original)
        top.addWidget(self.reset_btn)
        self.clear_btn = QToolButton()
        set_icon(self.clear_btn, "history")
        self.clear_btn.setToolTip("Clear history — delete all processing steps (the original is kept)")
        self.clear_btn.clicked.connect(self._clear_history)
        top.addWidget(self.clear_btn)
        return top

    def _clear_history(self, confirm: bool = True) -> None:
        n = len(self.state.history.entries)
        if not n:
            return
        if confirm and QMessageBox.question(self, "Clear history", f"Delete all {n} processing steps? The original "
                                            "image is kept.") != QMessageBox.StandardButton.Yes:
            return
        self.preview = None
        self.state.clear_history()
        self._set_status("History cleared — working on the original image.")

    def _build_op_list(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        w.setFixedWidth(226)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.op_list = QListWidget()
        self.op_list.setObjectName("OpList")
        self.op_list.setIconSize(QSize(14, 14))
        self.op_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.op_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._entry_rows: dict[str, int] = {}
        self._open_cat = "A"
        self.op_list.currentItemChanged.connect(self._entry_clicked)
        self.op_list.itemClicked.connect(self._item_clicked)
        self._rebuild_op_list()
        lay.addWidget(self.op_list, 1)
        return w

    def _visible_items(self, items):
        color = self.state.original is not None and self.state.original.ndim == 3
        return [(eid, n) for eid, n in items if eid != "grayscale" or color]

    def _rebuild_op_list(self) -> None:
        """Accordion: every category header, but only the open category's operations (never scrolls)."""
        self.op_list.blockSignals(True)
        self.op_list.clear()
        self._entry_rows = {}
        dark = theme.current_name().startswith("Dark")
        for letter, cat, items in CATEGORIES:
            vis = self._visible_items(items)
            head = QListWidgetItem(f"{'▾' if letter == self._open_cat else '▸'}  {letter}.  {cat}  ({len(vis)})")
            head.setData(Qt.ItemDataRole.UserRole + 1, letter)
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            f = head.font()
            f.setBold(True)
            head.setFont(f)
            head.setForeground(Qt.GlobalColor.white if dark else Qt.GlobalColor.black)
            self.op_list.addItem(head)
            if letter != self._open_cat:
                continue
            for eid, name in vis:
                it = QListWidgetItem(f"    {name}")
                it.setData(Qt.ItemDataRole.UserRole, eid)
                self._entry_rows[eid] = self.op_list.count()
                self.op_list.addItem(it)
        row = self._entry_rows.get(entry_for(self.op_id)) if hasattr(self, "op_id") else None
        if row is not None:
            self.op_list.setCurrentRow(row)
        self.op_list.blockSignals(False)
        if hasattr(self, "history_combo"):
            self._mark_done()

    def _item_clicked(self, it: QListWidgetItem) -> None:
        letter = it.data(Qt.ItemDataRole.UserRole + 1)
        if letter:
            self.open_category(letter)

    def open_category(self, letter: str) -> None:
        if letter == self._open_cat:
            return
        self._open_cat = letter
        items = self._visible_items(next(i for l, _c, i in CATEGORIES if l == letter))
        if items and CATEGORY_OF.get(entry_for(self.op_id)) != letter:
            self.select_entry(items[0][0])
        self._rebuild_op_list()

    def _build_center(self) -> QWidget:
        w = QWidget()
        w.setObjectName("Transparent")
        w.setMinimumWidth(300)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.view_mode = Segmented(VIEW_MODES, "Before / After", icons=VIEW_ICONS)
        self.view_mode.changed.connect(lambda _m: self._update_views())
        top.addWidget(self.view_mode)
        top.addStretch(1)
        lay.addLayout(top)

        self.view_stack = QStackedWidget()
        sbs = QWidget()
        sbs.setObjectName("Transparent")
        sl = QHBoxLayout(sbs)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.before = ImageViewer("Before")
        self.after = ImageViewer("After", placeholder="Press Apply (or adjust a slider)\nto see the result")
        link_views(self.before.view, self.after.view)
        self.before.view.image_clicked.connect(self._image_clicked)
        sl.addWidget(self.before)
        sl.addWidget(self.after)
        self.slider = SliderCompare()
        self.single = ImageViewer("Original", placeholder="Open an MRI image first")
        self.single.view.image_clicked.connect(lambda x, y: self._image_clicked(x, y)
                                               if self.view_mode.current() == "Original" else None)
        self.view_stack.addWidget(sbs)
        self.view_stack.addWidget(self.slider)
        self.view_stack.addWidget(self.single)
        lay.addWidget(self.view_stack, 1)

        self.hist_section = Collapsible("Histogram — before vs. after", expanded=True)
        self.hist = HistogramWidget(height=1.7)
        self.hist.setFixedHeight(150)
        self.hist_section.add(self.hist)
        self.hist_section.button.clicked.connect(lambda: setattr(self, "_hist_user_set", True))
        lay.addWidget(self.hist_section)
        return w

    def _build_controls(self) -> QWidget:
        """Right panel: tabs "Operation" (controls) and "Result" (details). Nothing scrolls."""
        self.controls_tabs = QTabWidget()
        self.controls_tabs.setDocumentMode(True)

        # ---------- Operation tab ----------
        op = QWidget()
        op.setObjectName("Transparent")
        ol = QVBoxLayout(op)
        ol.setContentsMargins(0, 8, 0, 0)
        ol.setSpacing(8)
        # category + operation selectors replace the list when it does not fit (short popups, no scrolling)
        self.combo_row = QWidget()
        self.combo_row.setObjectName("Transparent")
        cr = QHBoxLayout(self.combo_row)
        cr.setContentsMargins(0, 0, 0, 0)
        cr.setSpacing(6)
        self.cat_combo = ElidedCombo()
        for letter, cat, _items in CATEGORIES:
            self.cat_combo.addItem(f"{letter}. {cat}", letter)
        self.cat_combo.activated.connect(lambda i: self.open_category(self.cat_combo.itemData(i)))
        self.op_combo = ElidedCombo()
        self.op_combo.activated.connect(lambda i: self.select_entry(self.op_combo.itemData(i)))
        cr.addWidget(self.cat_combo, 2)
        cr.addWidget(self.op_combo, 3)
        self.combo_row.hide()
        ol.addWidget(self.combo_row)
        trow = QHBoxLayout()
        trow.setSpacing(6)
        self.op_title = ElidedLabel("", "h2")
        trow.addWidget(self.op_title, 1)
        self.learn_btn = QToolButton()
        set_icon(self.learn_btn, "learn")
        self.learn_btn.setText(" Learn")
        self.learn_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.learn_btn.setToolTip("Theory, formula and parameter effects")
        self.learn_btn.clicked.connect(self.show_learn)
        trow.addWidget(self.learn_btn)
        ol.addLayout(trow)
        self.op_help = label("", "muted", wrap=True)
        ol.addWidget(self.op_help)
        self.morph_row = QWidget()
        self.morph_row.setObjectName("Transparent")
        mr = QHBoxLayout(self.morph_row)
        mr.setContentsMargins(0, 0, 0, 0)
        mr.addWidget(label("Operator", "key"))
        self.morph_selector = QComboBox()
        self.morph_selector.addItems(["Erosion", "Dilation", "Opening", "Closing"])
        self.morph_selector.setCurrentText("Opening")
        self.morph_selector.currentTextChanged.connect(lambda n: self.select_operation(n.lower()))
        mr.addWidget(self.morph_selector, 1)
        ol.addWidget(self.morph_row)
        self.params = ParamPanel()
        self.params.changed.connect(self._params_changed)
        ol.addWidget(self.params)
        self.compare_btn = button("  Compare noise filters", "grid",
                                  tooltip="Gaussian, median, bilateral, non-local means and anisotropic diffusion")
        self.compare_btn.clicked.connect(self.compare_filters)
        ol.addWidget(self.compare_btn)
        ol.addStretch(1)
        self.live_cb = QCheckBox("Live preview while adjusting")
        self.live_cb.setChecked(bool(self.state.settings.get("live_preview")))
        self.live_cb.toggled.connect(lambda v: self.state.settings.set("live_preview", v))
        ol.addWidget(self.live_cb)
        brow = QHBoxLayout()
        brow.setSpacing(8)
        self.apply_btn = button("  Apply", "play", "primary", "Run on the working image and add it to the history")
        self.apply_btn.setMinimumHeight(36)
        self.apply_btn.clicked.connect(self.apply)
        self.reset_params_btn = button("  Reset", "reset", tooltip="Restore the default parameters")
        self.reset_params_btn.clicked.connect(self.params.reset)
        brow.addWidget(self.apply_btn, 2)
        brow.addWidget(self.reset_params_btn, 1)
        ol.addLayout(brow)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedHeight(6)
        self.busy.hide()
        ol.addWidget(self.busy)
        self.status = ElidedLabel("", "hint")         # one line; full text in the tooltip
        ol.addWidget(self.status)
        self.controls_tabs.addTab(op, "Operation")

        # ---------- Result tab ----------
        res = QWidget()
        res.setObjectName("Transparent")
        rl = QVBoxLayout(res)
        rl.setContentsMargins(0, 8, 0, 0)
        rl.setSpacing(8)
        self.result_state = label("", "badge-info")
        srow = QHBoxLayout()
        srow.addWidget(self.result_state)
        srow.addStretch(1)
        rl.addLayout(srow)
        self.result_table = KeyValueTable(key_width=110)
        rl.addWidget(self.result_table)
        self.result_notes = label("", "hint", wrap=True)
        rl.addWidget(self.result_notes)
        arow = QHBoxLayout()
        arow.setSpacing(6)
        self.ai_check_btn = button("  AI check", "ai", tooltip="Classify the image before and after this step with "
                                                              "ConvNeXt and compare the probabilities")
        self.ai_check_btn.clicked.connect(self.ai_check)
        arow.addWidget(self.ai_check_btn)
        self.ai_check_label = ElidedLabel("", "hint")
        arow.addWidget(self.ai_check_label, 1)
        rl.addLayout(arow)
        self.comp_info = label("", "hint", wrap=True)
        rl.addWidget(self.comp_info)
        self.comp_table = QTableWidget(0, 4)
        self.comp_table.setHorizontalHeaderLabels(["#", "Area (px)", "Box x, y, w × h", "Centroid"])
        self.comp_table.verticalHeader().hide()
        self.comp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.comp_table.horizontalHeader().setMinimumSectionSize(24)
        self.comp_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.comp_table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.comp_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.comp_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.comp_table.setMinimumHeight(60)
        rl.addWidget(self.comp_table, 1)
        rl.addStretch(0)
        self.controls_tabs.addTab(res, "Result")
        # compatibility attributes used elsewhere
        self.controls_scroll = SidePanel()
        self.learn_layout = QVBoxLayout()
        return self.controls_tabs

    def _set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.update()

    def show_learn(self) -> None:
        e = explanation_for(self.op_id)
        if e is not None:
            LearnDialog(self, e).exec()

    # ================= responsive behaviour =================
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        list_fits = self.width() >= 980 and self._op_list_height() <= self.height() - 70
        self.op_panel.setVisible(list_fits)
        self.combo_row.setVisible(not list_fits)
        self.op_help.setVisible(self.height() >= 560)
        # the histogram is collapsed automatically on short windows (user can re-open it)
        if not getattr(self, "_hist_user_set", False):
            self.hist_section.set_expanded(self.height() >= 600)

    def _op_list_height(self) -> int:
        rh = max(22, self.op_list.sizeHintForRow(0))
        return rh * self.op_list.count() + 8

    def _refill_components(self) -> None:
        if self.op_id == "connected_components" and getattr(self, "_comps", None) is not None:
            self._update_views()

    def _comp_rows_fitting(self) -> int:
        h = self.comp_table.height() - self.comp_table.horizontalHeader().height() - 4
        rh = max(20, self.comp_table.verticalHeader().defaultSectionSize())
        return max(1, h // rh)

    # ================= operation selection =================
    def _entry_clicked(self, cur: QListWidgetItem, _prev) -> None:
        if cur is None:
            return
        eid = cur.data(Qt.ItemDataRole.UserRole)
        if eid:
            self.select_entry(eid)

    def select_entry(self, eid: str) -> None:
        self.select_operation(self.morph_op if eid == "morphology" else eid)

    def select_stage(self, stage_id: str) -> None:
        """Compatibility helper: select the first operation of a core pipeline stage."""
        first = next((op.id for op in OPERATIONS.values() if op.stage == stage_id), None)
        if first:
            self.select_operation(first)

    def select_operation(self, op_id: str) -> None:
        if op_id not in OPERATIONS or op_id == "acquisition":
            return
        if self.op_id in OPERATIONS and self.params.params:
            self.op_params[self.op_id] = self.params.values()
        self.op_id = op_id
        if op_id in MORPH_OPS:
            self.morph_op = op_id
            self.morph_selector.blockSignals(True)
            self.morph_selector.setCurrentText(op_id.capitalize())
            self.morph_selector.blockSignals(False)
        eid = entry_for(op_id)
        letter = CATEGORY_OF.get(eid, self._open_cat)
        if letter != self._open_cat:
            self._open_cat = letter
            self._rebuild_op_list()
        row = self._entry_rows.get(eid)
        if row is not None:
            self.op_list.blockSignals(True)
            self.op_list.setCurrentRow(row)
            self.op_list.blockSignals(False)
        self._fill_op_combo()
        op = OPERATIONS[op_id]
        self.op_title.setText(ENTRY_NAMES.get(eid, op.name))
        self.op_title.update()
        self.op_help.setText(SHORT_HELP.get(eid, op.short))
        self.op_title.setToolTip(SHORT_HELP.get(eid, op.short))
        self.morph_row.setVisible(op_id in MORPH_OPS)
        self.compare_btn.setVisible(op.stage == "noise")
        self.ai_check_btn.setEnabled(True)
        self.ai_check_label.setText("")
        self.params.set_params(op.params)
        self.params.set_values(self.op_params.get(op_id, op.defaults()))
        self.reset_params_btn.setEnabled(bool(op.params))
        self.live_cb.setVisible(bool(op.params))
        self.comp_table.setVisible(op_id == "connected_components")
        self.comp_info.setVisible(op_id == "connected_components")
        self.preview = None
        self._fill_education(op_id)
        self._update_views()
        if self.live_cb.isChecked() and self.state.has_image:
            self._preview_timer.start()

    def _fill_op_combo(self) -> None:
        self.cat_combo.setCurrentIndex(max(0, self.cat_combo.findData(self._open_cat)))
        self.op_combo.blockSignals(True)
        self.op_combo.clear()
        items = next(i for l, _c, i in CATEGORIES if l == self._open_cat)
        for eid, name in self._visible_items(items):
            self.op_combo.addItem(name, eid)
        self.op_combo.setCurrentIndex(max(0, self.op_combo.findData(entry_for(self.op_id))))
        self.op_combo.blockSignals(False)

    # ================= education =================
    def _fill_education(self, op_id: str) -> None:  # noqa: ARG002 — shown in LearnDialog on demand
        return

    # ================= processing =================
    def _input_image(self) -> np.ndarray | None:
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
                self._set_status(f"Preview failed: {msg}")

        run_async(_run_op, op, img, params, self._roi(img), on_done=done, on_error=failed, pool=processing_pool())

    def _roi(self, img: np.ndarray) -> np.ndarray | None:
        gt = self.state.ground_truth
        return gt.astype(bool) if gt is not None and gt.shape == img.shape[:2] else None

    def apply(self) -> None:
        if self._busy:
            return
        img = self._input_image()
        if img is None:
            self._set_status("Open an MRI image first (Dashboard or Image Workspace).")
            return
        op = OPERATIONS[self.op_id]
        params = coerce_params(op, self.params.values())
        input_ref = self.state.history.current
        self._set_busy(True)
        self._preview_timer.stop()   # a preview scheduled just before Apply must not run on the new result
        self._preview_req += 1       # invalidate previews already running

        def done(payload, _ms):
            self._set_busy(False)
            res, exec_ms = payload
            entry = HistoryEntry(0, op.id, op.name, op.stage, params, input_ref, res.image, exec_ms, "success",
                                 info=dict(res.info), notes=list(res.notes), extra=dict(res.extra))
            self.preview = None
            self._skip_preview_once = True      # show the applied result, do not re-preview it on itself
            self.state.add_history(entry)
            self._set_status(f"{op.name} applied in {exec_ms:.1f} ms — now the working image "
                                "(details in the Result tab).")
            self.state.status_message.emit(f"{op.name} applied in {exec_ms:.1f} ms", 5000)

        def failed(msg, tb):
            self._set_busy(False)
            entry = HistoryEntry(0, op.id, op.name, op.stage, params, input_ref, None, 0.0, "error", msg)
            self.state.add_history(entry)
            self._set_status(f"{op.name} failed: {msg}")
            QMessageBox.warning(self, f"{op.name} failed", msg)

        run_async(_run_op, op, img, params, self._roi(img), on_done=done, on_error=failed, pool=processing_pool())

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.busy.setVisible(busy)
        self.apply_btn.setEnabled(not busy and self.state.has_image)

    def _image_clicked(self, x: int, y: int) -> None:
        if self.op_id != "region_growing":
            return
        vals = self.params.values()
        vals.update(seed_x=int(x), seed_y=int(y))
        self.params.set_values(vals)
        self.op_params[self.op_id] = self.params.values()
        self._set_status(f"Seed set to ({x}, {y}).")
        if self.state.has_image:
            self._preview_timer.start()

    # ================= AI check =================
    def ai_check(self) -> None:
        s = self.state
        if not s.model.ready:
            self.ai_check_label.setText("The AI model is not loaded.")
            return
        before, after, _bl, _al, res, _st = self._pair()
        if before is None or after is None:
            self.ai_check_label.setText("Apply or preview an operation first.")
            return
        from workers.model_worker import model_pool
        b, a = before.copy(), after.copy()

        def work():
            return s.model.predict(b, with_cam=False), s.model.predict(a, with_cam=False)

        self.ai_check_btn.setEnabled(False)
        self.ai_check_label.setText("Classifying before and after…")

        def done(pair, _ms):
            self.ai_check_btn.setEnabled(True)
            rb, ra = pair
            i = rb.pred_index
            same = rb.pred_index == ra.pred_index
            txt = (f"{rb.pred_label} {rb.confidence * 100:.1f} % → {ra.probs[i] * 100:.1f} %"
                   + ("" if same else f" · now {ra.pred_label} {ra.confidence * 100:.1f} %"))
            self.ai_check_label.setText(txt)
            self.ai_check_label.setToolTip("Before: " + ", ".join(f"{n} {p * 100:.1f} %" for n, p in rb.ranked())
                                           + "\nAfter: " + ", ".join(f"{n} {p * 100:.1f} %" for n, p in ra.ranked())
                                           + "\nThe classifier was trained on unprocessed slices; processing that "
                                             "changes the prediction is not necessarily better.")
            self.last_ai_check = (rb, ra)

        def failed(msg, _tb):
            self.ai_check_btn.setEnabled(True)
            self.ai_check_label.setText(f"AI check failed: {msg}")

        run_async(work, on_done=done, on_error=failed, pool=model_pool())

    # ================= history =================
    def _history_selected(self, index: int) -> None:
        ref = self.history_combo.itemData(index)
        if ref is None:
            return
        self.preview = None
        self.state.select_history(int(ref))

    def _reset_original(self) -> None:
        self.preview = None
        self.state.reset_to_original()

    def _refresh_history(self) -> None:
        h = self.state.history
        self.history_combo.blockSignals(True)
        self.history_combo.clear()
        self.history_combo.addItem("Original image", -1)
        for e in h.entries:
            if e.status == "success":
                self.history_combo.addItem(f"#{e.index + 1}  {e.op_name}", e.index)
                self.history_combo.setItemData(self.history_combo.count() - 1,
                                               f"{e.op_name} · {e.params_text()} · {e.exec_ms:.1f} ms",
                                               Qt.ItemDataRole.ToolTipRole)
            else:
                self.history_combo.addItem(f"#{e.index + 1}  {e.op_name} — failed", None)
                self.history_combo.model().item(self.history_combo.count() - 1).setEnabled(False)
        self.history_combo.setCurrentIndex(max(0, self.history_combo.findData(h.current)))
        self.history_combo.blockSignals(False)
        self.history_combo.setEnabled(self.state.has_image)
        self.reset_btn.setEnabled(self.state.has_image and h.current != -1)
        self.clear_btn.setEnabled(bool(h.entries))
        self._mark_done()

    def _mark_done(self) -> None:
        h = self.state.history
        done_ops = {e.op_id for e in h.successful()}
        done_entries = {entry_for(o) for o in done_ops}
        t = theme.tokens()
        for eid, row in self._entry_rows.items():
            it = self.op_list.item(row)
            it.setIcon(icon("check", t["success"]) if eid in done_entries else icon("chevron_right"))

    # ================= view updates =================
    def _on_image_loaded(self) -> None:
        self.preview = None
        self._rebuild_op_list()        # Grayscale is listed only for colour images
        self._fill_op_combo()
        self.apply_btn.setEnabled(self.state.has_image)
        self.apply_btn.setToolTip("" if self.state.has_image else "Open an MRI image first")
        self._set_status("" if self.state.has_image else "Open an MRI image to start (Dashboard → Open MRI Image).")
        self._refresh_history()
        self._update_views(reset_view=True)

    def _on_working_changed(self) -> None:
        self._update_views()
        if getattr(self, "_skip_preview_once", False):
            self._skip_preview_once = False
            return
        if self.live_cb.isChecked() and self.state.has_image and OPERATIONS[self.op_id].params:
            self._preview_timer.start()

    def _pair(self) -> tuple[np.ndarray | None, np.ndarray | None, str, str, OpResult | None, str]:
        """Returns (before, after, before_label, after_label, result, status)."""
        s = self.state
        if not s.has_image:
            return None, None, "Before", "After", None, ""
        if self.preview is not None and self.preview[0] == self.op_id:
            _, _, res, ms = self.preview
            return (self._input_image(), res.image, f"Before: {s.working_label()}",
                    f"Preview: {OPERATIONS[self.op_id].name}", res, f"Preview · {ms:.1f} ms · not applied yet")
        e = s.history.current_entry()
        if e is not None:
            before = s.original if e.input_ref < 0 else s.history.entries[e.input_ref].output
            blabel = "Original" if e.input_ref < 0 else s.history.entries[e.input_ref].label
            res = OpResult(e.output, e.info, e.notes, e.extra)
            return before, e.output, f"Before: {blabel}", f"After: {e.label}", res, f"Applied · {e.exec_ms:.1f} ms"
        return s.original, None, "Before: Original", "After", None, ""

    def _update_views(self, reset_view: bool = False) -> None:
        s = self.state
        before, after, bl, al, res, status = self._pair()
        mode = self.view_mode.current()
        keep = not reset_view
        if mode == "Before / After":
            self.view_stack.setCurrentIndex(0)
            self.before.set_title(bl)
            self.after.set_title(al)
            self.before.set_image(before, keep_view=keep)
            self.after.set_image(after, keep_view=keep)
        elif mode == "Slider":
            self.view_stack.setCurrentIndex(1)
            self.slider.set_images(before, after if after is not None else before, bl.replace("Before: ", ""),
                                   al.replace("After: ", "").replace("Preview: ", "Preview "))
        else:
            self.view_stack.setCurrentIndex(2)
            if mode == "Original":
                self.single.set_title("Original (read-only)")
                self.single.set_image(s.original, keep_view=keep)
            else:
                self.single.set_title(al if after is not None else "Result")
                self.single.view.set_placeholder("Press Apply (or adjust a slider) to see the result"
                                                 if s.has_image else "Open an MRI image first")
                self.single.set_image(after, keep_view=keep)
        thr = res.extra.get("threshold") if res is not None else None
        if before is None:
            self.hist.show_message("Open an image to see its histogram")
        else:
            self.hist.set_images(before, after, "Before", "After", thr)
        if res is None:
            self.result_state.setText("No result yet")
            self.result_table.set_data({"Status": "Adjust the parameters and press Apply." if s.has_image
                                        else "No image loaded."})
            self.result_notes.setText("")
            self.comp_table.setRowCount(0)
            return
        self.result_state.setText(status)
        out = res.image
        data = {"Output size": f"{out.shape[1]} × {out.shape[0]} px",
                "Channels": 1 if out.ndim == 2 else out.shape[2]}
        data.update(res.info)
        self.result_table.set_data(data)
        self.result_notes.setText("\n".join(f"• {n}" for n in res.notes))
        comps = res.extra.get("components")
        if comps is not None and self.op_id == "connected_components":
            self._comps = comps
            rows = self._comp_rows_fitting()
            shown = comps[:rows]
            self.comp_info.setText(f"Largest {len(shown)} of {len(comps)} regions (sorted by area)."
                                   if len(comps) > len(shown) else f"{len(comps)} region(s).")
            self.comp_table.setRowCount(len(shown))
            for r, c in enumerate(shown):
                vals = [c["display_id"], c["area"], f"{c['x']}, {c['y']}, {c['w']} × {c['h']}",
                        f"({c['cx']:.0f}, {c['cy']:.0f})"]
                for col, v in enumerate(vals):
                    self.comp_table.setItem(r, col, QTableWidgetItem(str(v)))
        else:
            self.comp_table.setRowCount(0)

    def refresh_theme(self) -> None:
        self.hist.refresh_theme()
        dark = theme.current_name().startswith("Dark")
        for i in range(self.op_list.count()):
            it = self.op_list.item(i)
            if not it.data(Qt.ItemDataRole.UserRole):
                it.setForeground(Qt.GlobalColor.white if dark else Qt.GlobalColor.black)
        self._refresh_history()
        self._update_views()

    def on_show(self) -> None:
        self._refresh_history()
        self._update_views()

    # ================= filter comparison =================
    def compare_filters(self) -> None:
        img = self._input_image()
        if img is None:
            self._set_status("Open an MRI image first.")
            return
        self.op_params[self.op_id] = self.params.values()
        ops = [OPERATIONS[k] for k in COMPARE_FILTERS]
        jobs = [(op, coerce_params(op, self.op_params.get(op.id, op.defaults()))) for op in ops]

        def work():
            return [(op, p, *_run_op(op, img, p)) for op, p in jobs]

        self._set_busy(True)

        def done(results, _ms):
            self._set_busy(False)
            FilterCompareDialog(self, img, results).exec()

        def failed(msg, _tb):
            self._set_busy(False)
            QMessageBox.warning(self, "Comparison failed", msg)

        run_async(work, on_done=done, on_error=failed, pool=processing_pool())


class FilterCompareDialog(QDialog):
    def __init__(self, parent, img: np.ndarray, results) -> None:
        super().__init__(parent)
        self.setWindowTitle("Noise reduction — filter comparison")
        scr = parent.screen().availableGeometry() if parent.screen() else None
        self.resize(min(1200, scr.width() - 80) if scr else 1100, min(820, scr.height() - 80) if scr else 760)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.addWidget(label("Noise filters compared (current parameters, same input)", "h2", wrap=True))
        grid = QGridLayout()
        grid.setSpacing(8)
        views = []
        v0 = ImageViewer("Input")
        v0.set_image(img)
        grid.addWidget(v0, 0, 0)
        views.append(v0)
        for i, (op, params, res, ms) in enumerate(results, start=1):
            v = ImageViewer(op.name)
            v.set_image(res.image, f"{ms:.1f} ms · " + ", ".join(f"{k}={val}" for k, val in params.items()))
            v.setToolTip(res.info.get("Estimated noise σ before / after", ""))
            grid.addWidget(v, i // 3, i % 3)
            views.append(v)
        link_group([v.view for v in views])
        for v in views:                      # equal tiles regardless of title length
            v.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        for r in range(2):
            grid.setRowStretch(r, 1)
        lay.addLayout(grid, 1)
        lay.addWidget(label("Non-local means, anisotropic diffusion, bilateral and median keep edges; Gaussian smooths "
                            "everything equally. Nothing here is added to the history — choose a filter and press "
                            "Apply.", "hint", wrap=True))
        close = button("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)


class LearnDialog(QDialog):
    """Educational content, one short tab per section (no scrolling)."""

    def __init__(self, parent, e) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Learn — {e.name}")
        self.resize(640, 400)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        lay.addWidget(label(e.name, "h2", wrap=True))
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        sections = [("Definition", e.definition, "muted"), ("Formula", e.formula, "formula"),
                    ("Why it is used", e.why + "\n\n" + e.effect, "muted"),
                    ("Parameters", "\n".join(f"• {k}: {v}" for k, v in e.parameters), "muted"),
                    ("Expected output", e.expected, "muted")]
        for title, text, role in sections:
            w = QWidget()
            w.setObjectName("Transparent")
            wl = QVBoxLayout(w)
            wl.setContentsMargins(4, 12, 4, 4)
            wl.addWidget(label(text, role, wrap=True, selectable=True))
            wl.addStretch(1)
            tabs.addTab(w, title)
        lay.addWidget(tabs, 1)
        close = button("Close")
        close.clicked.connect(self.accept)
        lay.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
