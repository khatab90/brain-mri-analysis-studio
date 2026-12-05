"""Left navigation bar."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ui.widgets.icons import logo_pixmap, set_icon
from utils.paths import APP_VERSION

PAGES = [
    ("dashboard", "Dashboard", "dashboard"),
    ("image", "Image Workspace", "image"),
    ("processing", "Image Processing", "process"),
    ("yolo", "YOLO Segmentation", "ai"),
    ("comparison", "Comparison", "compare"),
    ("results", "Results && Report", "results"),
    ("settings", "Settings", "settings"),
]


class NavBar(QFrame):
    page_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("NavBar")
        self.setFixedWidth(228)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 16, 14, 12)
        lay.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(40))
        head.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t1 = QLabel("Brain MRI")
        t1.setObjectName("NavTitle")
        t2 = QLabel("Analysis Studio")
        t2.setObjectName("NavSubtitle")
        titles.addWidget(t1)
        titles.addWidget(t2)
        head.addLayout(titles)
        head.addStretch(1)
        lay.addLayout(head)
        lay.addSpacing(18)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        for key, text, ic in PAGES:
            if key == "settings":
                lay.addStretch(1)
            b = QPushButton(f"  {text}")
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            set_icon(b, ic, QSize(18, 18))
            b.clicked.connect(lambda _=False, k=key: self.page_requested.emit(k))
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)

        lay.addSpacing(10)
        self.model_label = QLabel("Model: checking…")
        self.model_label.setObjectName("NavFooter")
        self.model_label.setWordWrap(True)
        lay.addWidget(self.model_label)
        foot = QLabel(f"v{APP_VERSION} · Offline · Academic use")
        foot.setObjectName("NavFooter")
        lay.addWidget(foot)

    def set_current(self, key: str) -> None:
        if key in self.buttons:
            self.buttons[key].setChecked(True)

    def set_model_status(self, text: str) -> None:
        self.model_label.setText(text)
