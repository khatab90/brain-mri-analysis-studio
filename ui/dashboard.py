"""Dashboard — first screen."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QScrollArea,
                               QVBoxLayout, QWidget)

from app.state import AppState
from core.segmentation import ModelState
from ui.widgets.common import Banner, Card, KeyValueTable, StatCard, button, label
from ui.widgets.icons import logo_pixmap
from utils.file_manager import ensure_dir


class DashboardPage(QWidget):
    def __init__(self, state: AppState, navigate, open_dialog) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.open_dialog = state, navigate, open_dialog

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("Transparent")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)

        # header
        head = QHBoxLayout()
        head.setSpacing(16)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(64))
        head.addWidget(logo, 0, Qt.AlignmentFlag.AlignTop)
        tl = QVBoxLayout()
        tl.setSpacing(4)
        tl.addWidget(label("Brain MRI Analysis Studio", "h1"))
        tl.addWidget(label(
            "An academic Digital Image Processing workstation for brain MRI: interactive preprocessing, "
            "enhancement, filtering, edge detection, thresholding, morphology and connected components — "
            "compared with tumour-region segmentation from a pretrained YOLO11m-seg model.", "muted", wrap=True))
        head.addLayout(tl, 1)
        lay.addLayout(head)

        # model banner
        self.banner = Banner("warning")
        b_settings = button("Model settings", "settings")
        b_settings.clicked.connect(lambda: self.navigate("settings"))
        self.banner.actions.addWidget(b_settings)
        lay.addWidget(self.banner)

        # stats
        grid = QGridLayout()
        grid.setSpacing(14)
        self.st_images = StatCard("Images loaded (this session)", "image")
        self.st_ops = StatCard("Processing operations applied", "process")
        self.st_seg = StatCard("Segmentation runs completed", "ai")
        self.st_model = StatCard("YOLO model status", "cpu")
        for i, w in enumerate((self.st_images, self.st_ops, self.st_seg, self.st_model)):
            grid.addWidget(w, 0, i)
        lay.addLayout(grid)

        row = QHBoxLayout()
        row.setSpacing(14)
        # quick actions
        qa = Card("Quick actions", icon_name="play")
        actions = [
            ("Open MRI Image", "open", self.open_dialog, "Load PNG, JPG, BMP or TIFF"),
            ("Start Image Processing", "process", lambda: self.navigate("processing"), "10-stage DIP pipeline"),
            ("Run YOLO Segmentation", "ai", lambda: self.navigate("yolo"), "Pretrained YOLO11m-seg"),
            ("Open Previous Results", "folder", self.open_results_folder, "Exported images and reports"),
        ]
        qgrid = QGridLayout()
        qgrid.setSpacing(10)
        self.quick_buttons = {}
        for i, (text, ic, fn, tip) in enumerate(actions):
            b = button(f"  {text}", ic, "primary" if i == 0 else "quick", tip)
            b.setMinimumHeight(48)
            b.clicked.connect(fn)
            qgrid.addWidget(b, i // 2, i % 2)
            self.quick_buttons[text] = b
        qa.add_layout(qgrid)
        qa.finish()
        row.addWidget(qa, 3)

        sess = Card("Session", icon_name="history")
        self.session_table = KeyValueTable(key_width=130)
        sess.add(self.session_table)
        self.reopen_btn = button("Reopen last image", "open")
        self.reopen_btn.clicked.connect(self.reopen_last)
        sess.add(self.reopen_btn)
        sess.finish()
        row.addWidget(sess, 2)
        lay.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(14)
        rec = Card("Recent exports", icon_name="export")
        self.recent = QListWidget()
        self.recent.setMinimumHeight(140)
        self.recent.itemDoubleClicked.connect(self._open_recent)
        rec.add(self.recent)
        rec.add(label("Double-click to open a file.", "small"))
        row2.addWidget(rec, 3)

        about = Card("About this project", icon_name="learn")
        about.add(label(
            "Every operation runs a real algorithm on a copy of the loaded image — the original is never "
            "modified. The AI module only loads the published pretrained weights (single class: tumor); "
            "it does not train or fine-tune anything.\n\n"
            "Outputs are for education and research. Model predictions are not ground truth and not a "
            "medical diagnosis.", "muted", wrap=True))
        about.finish()
        row2.addWidget(about, 2)
        lay.addLayout(row2)
        lay.addStretch(1)

        state.stats_changed.connect(self.refresh)
        state.model_changed.connect(self.refresh)
        state.image_loaded.connect(self.refresh)
        state.settings_changed.connect(lambda _k: self.refresh())
        self.refresh()

    def on_show(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        s = self.state
        self.st_images.set(str(s.images_loaded), "Counted since the application started")
        self.st_ops.set(str(s.operations_run), "Successful operations recorded in history")
        self.st_seg.set(str(s.segmentations_run), "YOLO inference runs this session")
        m = s.model
        caption = {
            ModelState.READY: m.info.device_name,
            ModelState.LOADING: "Importing PyTorch and loading weights…",
            ModelState.MISSING_WEIGHTS: "Place yolov11-seg-brain.pt in models/",
            ModelState.MISSING_LIBRARIES: "PyTorch / Ultralytics not installed",
            ModelState.ERROR: "See Settings for details",
            ModelState.NOT_CHECKED: "Weights found — not loaded",
        }[m.state]
        self.st_model.set(m.state.value, caption)

        if m.state in (ModelState.MISSING_WEIGHTS, ModelState.MISSING_LIBRARIES, ModelState.ERROR):
            self.banner.set_text(m.message)
            self.banner.show()
        else:
            self.banner.hide()

        last = s.settings.get("last_image") or ""
        current = f"{s.image.name} ({s.image.width}×{s.image.height})" if s.image else "None"
        self.session_table.set_data({
            "Current image": current,
            "Last opened image": Path(last).name if last else "—",
            "Location": str(Path(last).parent) if last else "—",
            "History entries": str(len(s.history.entries)),
            "Export folder": s.settings.get("export_dir"),
        })
        self.reopen_btn.setEnabled(bool(last) and Path(last).is_file())

        self.recent.clear()
        items = [p for p in s.settings.get("recent_exports", []) if Path(p).exists()]
        if not items:
            it = QListWidgetItem("No exports yet — results you save will appear here.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent.addItem(it)
        for p in items:
            it = QListWidgetItem(f"{Path(p).name}    —    {Path(p).parent}")
            it.setData(Qt.ItemDataRole.UserRole, p)
            it.setToolTip(p)
            self.recent.addItem(it)

    def reopen_last(self) -> None:
        last = self.state.settings.get("last_image")
        if last:
            self.window().open_image_path(last)

    def open_results_folder(self) -> None:
        d = ensure_dir(self.state.settings.get("export_dir"))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _open_recent(self, item: QListWidgetItem) -> None:
        p = item.data(Qt.ItemDataRole.UserRole)
        if p:
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))
