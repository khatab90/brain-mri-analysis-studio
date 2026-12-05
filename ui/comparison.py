"""Comparison module — side by side, slider and multi-stage grid."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem,
                               QMessageBox, QStackedWidget, QVBoxLayout, QWidget)

from app.state import AppState
from core.compose import compose_grid
from ui.widgets.common import Card, Segmented, button, clear_layout, label
from ui.widgets.compare_slider import SliderCompare
from ui.widgets.image_viewer import ImageViewer, link_group, link_views
from utils.file_manager import safe_stem, save_image, timestamp

KIND_TAG = {"original": "Original", "dip": "Traditional DIP", "ai": "AI prediction"}


class ComparisonPage(QWidget):
    def __init__(self, state: AppState, navigate) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate = state, navigate
        self.items: list[tuple[str, str, np.ndarray]] = []
        self._unticked: set[str] = set()   # results the user explicitly removed from the grid

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(10)
        head = QHBoxLayout()
        tl = QVBoxLayout()
        tl.setSpacing(2)
        tl.addWidget(label("Comparison", "h2"))
        tl.addWidget(label("Compare the original, traditional DIP results and the YOLO prediction. "
                           "Labels state whether a result comes from conventional processing or from the AI "
                           "model — a thresholded image is not a segmentation by the model.", "muted", wrap=True))
        head.addLayout(tl, 1)
        self.mode = Segmented(["Side by side", "Slider", "Multi-stage grid"],
                              icons={"Side by side": "compare", "Slider": "eye", "Multi-stage grid": "grid"})
        self.mode.changed.connect(self._mode_changed)
        head.addWidget(self.mode, 0, Qt.AlignmentFlag.AlignBottom)
        self.export_btn = button("  Save comparison image", "save")
        self.export_btn.clicked.connect(self.export)
        head.addWidget(self.export_btn, 0, Qt.AlignmentFlag.AlignBottom)
        lay.addLayout(head)

        self.selectors = QWidget()
        self.selectors.setObjectName("Transparent")
        srow = QHBoxLayout(self.selectors)
        srow.setContentsMargins(0, 0, 0, 0)
        srow.addWidget(label("Left / A:", "key"))
        self.combo_a = QComboBox()
        self.combo_a.setMinimumWidth(320)
        srow.addWidget(self.combo_a, 1)
        srow.addSpacing(12)
        srow.addWidget(label("Right / B:", "key"))
        self.combo_b = QComboBox()
        self.combo_b.setMinimumWidth(320)
        srow.addWidget(self.combo_b, 1)
        self.combo_a.currentIndexChanged.connect(self._update_pair)
        self.combo_b.currentIndexChanged.connect(self._update_pair)
        lay.addWidget(self.selectors)

        self.stack = QStackedWidget()
        # side by side
        sbs = QWidget()
        sbs.setObjectName("Transparent")
        sl = QHBoxLayout(sbs)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.va = ImageViewer("A", placeholder="Load an image first")
        self.vb = ImageViewer("B", placeholder="Load an image first")
        link_views(self.va.view, self.vb.view)
        sl.addWidget(self.va)
        sl.addWidget(self.vb)
        self.stack.addWidget(sbs)
        # slider
        self.slider = SliderCompare()
        self.stack.addWidget(self.slider)
        # grid
        gw = QWidget()
        gw.setObjectName("Transparent")
        gl = QHBoxLayout(gw)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(10)
        pick = Card("Results to show", icon_name="layers")
        pick.setFixedWidth(300)
        self.pick_list = QListWidget()
        self.pick_list.itemChanged.connect(self._pick_changed)
        pick.add(self.pick_list, 1)
        pick.add(label("Tick results to include. Grid views are linked for zoom and pan.", "small", wrap=True))
        gl.addWidget(pick)
        self.grid_holder = QWidget()
        self.grid_holder.setObjectName("Transparent")
        self.grid = QGridLayout(self.grid_holder)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        gl.addWidget(self.grid_holder, 1)
        self.stack.addWidget(gw)
        lay.addWidget(self.stack, 1)

        state.history_changed.connect(self.refresh)
        state.segmentation_changed.connect(self.refresh)
        state.image_loaded.connect(lambda: (self._unticked.clear(), self.refresh()))
        self.refresh()

    def on_show(self) -> None:
        self.refresh()

    def _pick_changed(self, item: QListWidgetItem) -> None:
        if item.checkState() == Qt.CheckState.Checked:
            self._unticked.discard(item.text())
        else:
            self._unticked.add(item.text())
        self._rebuild_grid()

    def _mode_changed(self, mode: str) -> None:
        idx = {"Side by side": 0, "Slider": 1, "Multi-stage grid": 2}[mode]
        self.stack.setCurrentIndex(idx)
        self.selectors.setVisible(idx != 2)
        if idx == 2:
            self._rebuild_grid()
        else:
            self._update_pair()

    def _collect(self) -> list[tuple[str, str, np.ndarray]]:
        s = self.state
        items = s.stage_results()
        seen = {id(img) for _, _, img in items}
        for lbl, kind, img in s.all_history_results():
            if id(img) not in seen:
                items.append((f"History {lbl}", kind, img))
        return items

    def refresh(self) -> None:
        prev_a, prev_b = self.combo_a.currentText(), self.combo_b.currentText()
        self.items = self._collect()
        names = [f"[{KIND_TAG[k]}]  {lbl}" for lbl, k, _ in self.items]
        for combo, prev, default in ((self.combo_a, prev_a, 0), (self.combo_b, prev_b, len(names) - 1)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if prev in names:
                combo.setCurrentText(prev)
            elif names:
                combo.setCurrentIndex(max(0, default))
            combo.blockSignals(False)
        self.pick_list.blockSignals(True)
        self.pick_list.clear()
        for i, n in enumerate(names):
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            default_on = n not in self._unticked and not n.startswith("[Traditional DIP]  History") and i < 9
            it.setCheckState(Qt.CheckState.Checked if default_on else Qt.CheckState.Unchecked)
            self.pick_list.addItem(it)
        self.pick_list.blockSignals(False)
        self.export_btn.setEnabled(bool(self.items))
        self._mode_changed(self.mode.current())

    def _item(self, combo: QComboBox):
        i = combo.currentIndex()
        return self.items[i] if 0 <= i < len(self.items) else None

    def _update_pair(self) -> None:
        a, b = self._item(self.combo_a), self._item(self.combo_b)
        for viewer, it in ((self.va, a), (self.vb, b)):
            if it is None:
                viewer.set_title("—")
                viewer.set_image(None)
            else:
                viewer.set_title(f"{it[0]}  ·  {KIND_TAG[it[1]]}")
                viewer.set_image(it[2], keep_view=True)
        self.slider.set_images(a[2] if a else None, b[2] if b else None,
                               a[0] if a else "", b[0] if b else "")

    def _checked_items(self):
        return [self.items[i] for i in range(self.pick_list.count())
                if self.pick_list.item(i).checkState() == Qt.CheckState.Checked and i < len(self.items)]

    def _rebuild_grid(self) -> None:
        clear_layout(self.grid)
        chosen = self._checked_items()
        if not chosen:
            self.grid.addWidget(label("No results selected." if self.items else "Load an image first.", "muted"),
                                0, 0, Qt.AlignmentFlag.AlignCenter)
            return
        cols = 2 if len(chosen) <= 4 else 3
        viewers = []
        for i, (lbl, kind, img) in enumerate(chosen):
            v = ImageViewer(lbl, toolbar=False)
            v.set_image(img, KIND_TAG[kind])
            self.grid.addWidget(v, i // cols, i % cols)
            viewers.append(v)
        link_group([v.view for v in viewers])

    def export(self) -> None:
        mode = self.mode.current()
        if mode == "Multi-stage grid":
            chosen = self._checked_items()
        else:
            chosen = [x for x in (self._item(self.combo_a), self._item(self.combo_b)) if x is not None]
        if not chosen:
            return
        img = compose_grid([(f"{l} [{KIND_TAG[k]}]", k, im) for l, k, im in chosen])
        s = self.state
        stem = safe_stem(s.image.name if s.image else "image")
        default = Path(s.settings.get("export_dir")) / f"{stem}_comparison_{timestamp()}.png"
        default.parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save comparison image", str(default), "PNG (*.png)")
        if not path:
            return
        try:
            out = save_image(path, img)
        except Exception as exc:
            QMessageBox.warning(self, "Save failed", str(exc))
            return
        s.settings.add_recent_export(str(out))
        s.status_message.emit(f"Saved {out}", 6000)
