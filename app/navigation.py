"""Left navigation bar (collapses to icons on narrow windows)."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ui.widgets.icons import logo_pixmap, set_icon
from utils.paths import APP_VERSION

PAGES = [
    ("dashboard", "Dashboard", "dashboard"),
    ("image", "Image Workspace", "image"),
    ("processing", "Image Processing", "process"),
    ("yolo", "YOLO Segmentation", "ai"),
    ("results", "Results && Evaluation", "results"),
    ("settings", "Settings", "settings"),
]
FULL_WIDTH, COMPACT_WIDTH = 212, 64


class NavBar(QFrame):
    page_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("NavBar")
        self.setFixedWidth(FULL_WIDTH)
        self._compact = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 16, 12, 12)
        lay.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(10)
        self.logo = QLabel()
        self.logo.setPixmap(logo_pixmap(38))
        self.logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head.addWidget(self.logo)
        self.titles = QWidget()
        self.titles.setObjectName("Transparent")
        tl = QVBoxLayout(self.titles)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        t1 = QLabel("Brain MRI")
        t1.setObjectName("NavTitle")
        t2 = QLabel("Analysis Studio")
        t2.setObjectName("NavSubtitle")
        tl.addWidget(t1)
        tl.addWidget(t2)
        head.addWidget(self.titles)
        head.addStretch(1)
        lay.addLayout(head)
        lay.addSpacing(16)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        self.texts: dict[str, str] = {}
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
            self.texts[key] = text.replace("&&", "&")
            lay.addWidget(b)

        lay.addSpacing(8)
        self.model_label = QLabel("Model: checking…")
        self.model_label.setObjectName("NavFooter")
        self.model_label.setWordWrap(True)
        lay.addWidget(self.model_label)
        self.foot = QLabel(f"v{APP_VERSION} · Offline")
        self.foot.setObjectName("NavFooter")
        lay.addWidget(self.foot)

    def set_compact(self, on: bool) -> None:
        """Icon-only navigation for narrow windows (labels move to tooltips)."""
        if on == self._compact:
            return
        self._compact = on
        self.setFixedWidth(COMPACT_WIDTH if on else FULL_WIDTH)
        self.layout().setContentsMargins(8 if on else 12, 16, 8 if on else 12, 12)
        self.titles.setVisible(not on)
        self.foot.setVisible(not on)
        self.logo.setPixmap(logo_pixmap(34 if on else 38))
        for key, b in self.buttons.items():
            b.setText("" if on else f"  {self.texts[key].replace('&', '&&')}")
            b.setToolTip(self.texts[key] if on else "")
            b.setProperty("compact", on)
            b.style().unpolish(b)
            b.style().polish(b)
        self._apply_model_label()

    def is_compact(self) -> bool:
        return self._compact

    def set_current(self, key: str) -> None:
        if key in self.buttons:
            self.buttons[key].setChecked(True)

    def set_model_status(self, text: str) -> None:
        self._model_text = text
        self._apply_model_label()

    def _apply_model_label(self) -> None:
        text = getattr(self, "_model_text", "")
        if self._compact:
            self.model_label.setText(text[:1])         # status symbol only
            self.model_label.setToolTip(text)
            self.model_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        else:
            self.model_label.setText(text)
            self.model_label.setToolTip("")
            self.model_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
