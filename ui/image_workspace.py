"""Image Workspace — load, inspect and view the original MRI image."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from app.state import AppState
from ui.widgets.common import Card, KeyValueTable, button, label
from ui.widgets.histogram_widget import HistogramWidget
from ui.widgets.image_viewer import ImageViewer
from utils.validators import SUPPORTED_EXTENSIONS


class ImageWorkspacePage(QWidget):
    def __init__(self, state: AppState, navigate, open_dialog, open_path) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.open_dialog, self.open_path = state, navigate, open_dialog, open_path

        lay = QHBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(16)

        center = QVBoxLayout()
        center.setSpacing(10)
        top = QHBoxLayout()
        tl = QVBoxLayout()
        tl.setSpacing(2)
        tl.addWidget(label("Image Workspace", "h2"))
        tl.addWidget(label("Drag and drop an MRI image onto the viewer, or browse. "
                           "Mouse wheel zooms, drag pans. The original is kept read-only.", "muted"))
        top.addLayout(tl, 1)
        b = button("  Browse…", "open", "primary")
        b.clicked.connect(self.open_dialog)
        top.addWidget(b, 0, Qt.AlignmentFlag.AlignBottom)
        center.addLayout(top)
        exts = ", ".join(e.upper().lstrip(".") for e in SUPPORTED_EXTENSIONS)
        self.viewer = ImageViewer("Original image", placeholder=f"Drop an MRI image here\n\nSupported: {exts}")
        self.viewer.view.files_dropped.connect(self._dropped)
        center.addWidget(self.viewer, 1)
        lay.addLayout(center, 1)

        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(370)
        side = QWidget()
        side.setObjectName("Transparent")
        side_scroll.setWidget(side)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 6, 0)
        sl.setSpacing(12)
        info = Card("Image information", icon_name="info")
        self.info_table = KeyValueTable(key_width=120)
        info.add(self.info_table)
        self.notes = label("", "small", wrap=True)
        info.add(self.notes)
        sl.addWidget(info)
        hist = Card("Intensity histogram", icon_name="results")
        self.hist = HistogramWidget(height=2.4)
        self.hist.setMinimumHeight(190)
        hist.add(self.hist)
        sl.addWidget(hist)
        nxt = Card("Next steps", icon_name="play")
        b1 = button("  Start image processing", "process", "primary")
        b1.clicked.connect(lambda: self.navigate("processing"))
        b2 = button("  Run YOLO segmentation", "ai")
        b2.clicked.connect(lambda: self.navigate("yolo"))
        self.next_buttons = (b1, b2)
        nxt.add(b1)
        nxt.add(b2)
        sl.addWidget(nxt)
        sl.addStretch(1)
        lay.addWidget(side_scroll)

        state.image_loaded.connect(self.refresh)
        self.refresh()

    def refresh_theme(self) -> None:
        self.hist.refresh_theme()
        self.refresh()

    def _dropped(self, files: list) -> None:
        if files:
            self.open_path(files[0])

    def refresh(self) -> None:
        img = self.state.image
        for b in self.next_buttons:
            b.setEnabled(img is not None)
        if img is None:
            self.viewer.set_image(None)
            self.info_table.set_data({"Status": "No image loaded"})
            self.notes.setText("")
            self.hist.show_message("Load an image to see its histogram")
            return
        self.viewer.set_image(img.array)
        self.info_table.set_data({**img.info(), "Path": str(img.path)})
        self.notes.setText("\n".join(img.notes))
        self.hist.set_images(img.array, None, "Original")
