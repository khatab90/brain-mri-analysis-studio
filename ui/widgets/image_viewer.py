"""Fixed image display: the image always fits its frame (no zoom, no panning, no scroll bars)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from app import theme
from utils.image_conversion import numpy_to_qimage


class ImageView(QWidget):
    """Paints the image scaled to fit (aspect ratio kept, centred)."""
    files_dropped = Signal(list)
    clicked = Signal()
    image_clicked = Signal(int, int)   # pixel (x, y) in image coordinates
    double_clicked = Signal()
    zoom_changed = Signal(float)     # kept for API compatibility; emitted with the fit scale
    user_changed = Signal()

    def __init__(self, parent: QWidget | None = None, placeholder: str = "No image") -> None:
        super().__init__(parent)
        self._pix: QPixmap | None = None
        self._placeholder = placeholder
        self.setAcceptDrops(True)
        self.setMinimumSize(80, 60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # ---------- content ----------
    def set_image(self, img: np.ndarray | None, keep_view: bool = False) -> None:  # noqa: ARG002
        self._pix = QPixmap.fromImage(numpy_to_qimage(img)) if img is not None else None
        self.update()

    def has_image(self) -> bool:
        return self._pix is not None

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def image_size(self) -> QSize | None:
        return self._pix.size() if self._pix is not None else None

    def target_rect(self) -> QRectF:
        if self._pix is None:
            return QRectF()
        w, h = self.width() - 8, self.height() - 8
        s = min(w / self._pix.width(), h / self._pix.height())
        tw, th = self._pix.width() * s, self._pix.height() * s
        return QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)

    def zoom(self) -> float:
        if self._pix is None:
            return 1.0
        return self.target_rect().width() / max(1, self._pix.width())

    # no-op methods kept so older call sites keep working
    def fit(self) -> None:
        self.update()

    def sync_from(self, other: "ImageView") -> None:  # noqa: ARG002
        return

    # ---------- painting ----------
    def paintEvent(self, _event) -> None:  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(t["viewer"]))
        if self._pix is None:
            p.setPen(QColor(t["text2"]))
            p.drawText(self.rect().adjusted(8, 8, -8, -8), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self._placeholder)
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(self.target_rect(), self._pix, QRectF(self._pix.rect()))

    # ---------- mouse / drag & drop ----------
    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            r = self.target_rect()
            pos = e.position()
            if self._pix is not None and r.contains(pos):
                x = int((pos.x() - r.x()) / r.width() * self._pix.width())
                y = int((pos.y() - r.y()) / r.height() * self._pix.height())
                self.image_clicked.emit(min(x, self._pix.width() - 1), min(y, self._pix.height() - 1))
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(e)

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if files:
            self.files_dropped.emit(files)


class ImageViewer(QFrame):
    """Image display with a one-line caption (title · size)."""
    double_clicked = Signal()

    def __init__(self, title: str = "", parent: QWidget | None = None, placeholder: str = "No image",
                 toolbar: bool = False) -> None:  # noqa: ARG002 — zoom toolbar removed
        super().__init__(parent)
        from ui.widgets.responsive import ElidedLabel
        self.setObjectName("ViewerFrame")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 6, 10, 4)
        bar.setSpacing(8)
        self.title = ElidedLabel(title, "h3")
        self.title.setStyleSheet("background: transparent;")
        bar.addWidget(self.title, 3)
        self.subtitle = ElidedLabel("", "small")
        self.subtitle.setStyleSheet("background: transparent;")
        self.subtitle.setAlignment(Qt.AlignmentFlag.AlignRight)
        bar.addWidget(self.subtitle, 1)
        lay.addLayout(bar)
        self.view = ImageView(self, placeholder)
        lay.addWidget(self.view, 1)
        self.view.double_clicked.connect(self.double_clicked.emit)
        self.tool_buttons: list = []
        self.setMinimumSize(120, 100)

    def set_image(self, img: np.ndarray | None, subtitle: str | None = None, keep_view: bool = False) -> None:
        self.view.set_image(img, keep_view=keep_view)
        if subtitle is not None:
            text = subtitle
        elif img is not None:
            text = f"{img.shape[1]} × {img.shape[0]} px"
        else:
            text = ""
        self.subtitle.setText(text)
        self.subtitle.update()

    def set_title(self, text: str) -> None:
        self.title.setText(text)
        self.title.update()


def link_views(a: ImageView, b: ImageView) -> None:  # noqa: ARG001
    """Kept for compatibility: views are fixed (fit to frame), so there is nothing to synchronise."""
    return


def link_group(views: list[ImageView]) -> None:  # noqa: ARG001
    return
