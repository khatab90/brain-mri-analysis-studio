"""Image Workspace — load, inspect and view the original MRI image."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from app.state import AppState
from ui.widgets.common import Card, KeyValueTable, button, label
from ui.widgets.histogram_widget import HistogramWidget
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.responsive import ResponsivePane, SidePanel
from utils.validators import SUPPORTED_EXTENSIONS


class ImageWorkspacePage(QWidget):
    def __init__(self, state: AppState, navigate, open_dialog, open_path) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.open_dialog, self.open_path = state, navigate, open_dialog, open_path

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)
        top = QHBoxLayout()
        tl = QVBoxLayout()
        tl.setSpacing(1)
        tl.addWidget(label("Image Workspace", "h2"))
        tl.addWidget(label("Drop an image on the viewer or browse. Wheel = zoom, drag = pan. "
                           "The original is kept read-only.", "hint", wrap=True))
        top.addLayout(tl, 1)
        b = button("  Browse…", "open", "primary")
        b.clicked.connect(self.open_dialog)
        top.addWidget(b, 0, Qt.AlignmentFlag.AlignBottom)
        root.addLayout(top)

        exts = ", ".join(e.upper().lstrip(".") for e in SUPPORTED_EXTENSIONS)
        self.viewer = ImageViewer("Original image", placeholder=f"Drop an MRI image here\n\nSupported: {exts}")
        self.viewer.setMinimumSize(260, 170)
        self.viewer.view.files_dropped.connect(self._dropped)

        side = SidePanel()
        info = Card("Image information", icon_name="info", margins=12, spacing=6)
        self.info_table = KeyValueTable(key_width=96)
        info.add(self.info_table)
        self.notes = label("", "hint", wrap=True)
        info.add(self.notes)
        side.add(info)
        hist = Card("Intensity histogram", icon_name="results", margins=12, spacing=6)
        self.hist = HistogramWidget(height=2.0)
        self.hist.setMinimumHeight(150)
        self.hist.setMaximumHeight(220)
        hist.add(self.hist)
        side.add(hist)
        nxt = QHBoxLayout()
        nxt.setSpacing(8)
        self.b_proc = button("  Process", "process", "primary", "Open the image-processing workspace")
        self.b_proc.clicked.connect(lambda: self.navigate("processing"))
        self.b_yolo = button("  Segment", "ai", None, "Run YOLO segmentation on this image")
        self.b_yolo.clicked.connect(lambda: self.navigate("yolo"))
        nxt.addWidget(self.b_proc, 1)
        nxt.addWidget(self.b_yolo, 1)
        holder = QWidget()
        holder.setObjectName("Transparent")
        holder.setLayout(nxt)
        side.add(holder)
        side.finish()

        self.pane = ResponsivePane(self.viewer, side, breakpoint=760, side_min=280, side_max=360, ratio=0.30)
        root.addWidget(self.pane, 1)

        state.image_loaded.connect(self.refresh)
        state.working_changed.connect(self.refresh)
        self.refresh()

    def refresh_theme(self) -> None:
        self.hist.refresh_theme()
        self.refresh()

    def _dropped(self, files: list) -> None:
        if files:
            self.open_path(files[0])

    def refresh(self) -> None:
        img = self.state.image
        for b in (self.b_proc, self.b_yolo):
            b.setEnabled(img is not None)
            b.setToolTip("" if img is not None else "Open an MRI image first")
        if img is None:
            self.viewer.set_image(None)
            self.info_table.set_data({"Status": "No image loaded"})
            self.notes.setText("")
            self.hist.show_message("Load an image to see its histogram")
            return
        if self.viewer.view.has_image() is False or self.viewer.title.text() != "Original image":
            self.viewer.set_title("Original image")
        self.viewer.set_image(img.array, keep_view=True)
        a = img.array
        self.info_table.set_data({
            "File": img.name,
            "Format": img.format,
            "Dimensions": f"{img.width} × {img.height} px",
            "Channels": img.channel_description,
            "File size": img.info()["File size"],
            "Bit depth": img.source_dtype,
            "Intensity": f"{int(a.min())} – {int(a.max())}  (mean {float(a.mean()):.1f})",
            "Working image": self.state.working_label(),
        })
        self.info_table.setToolTip(str(img.path))
        self.notes.setText("\n".join(img.notes))
        self.notes.setVisible(bool(img.notes))
        self.hist.set_images(img.array, None, "Original")
