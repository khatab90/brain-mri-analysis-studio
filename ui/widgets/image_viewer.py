"""Zoomable / pannable image viewer based on QGraphicsView."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout,
                               QLabel, QToolButton, QVBoxLayout, QWidget)

from app import theme
from ui.widgets.icons import set_icon
from utils.image_conversion import numpy_to_qimage


class ImageView(QGraphicsView):
    zoom_changed = Signal(float)     # any zoom change (for labels)
    files_dropped = Signal(list)
    user_changed = Signal()          # zoom/pan caused by the user (for linked views)
    double_clicked = Signal()
    clicked = Signal()               # press + release without dragging
    MIN_ZOOM, MAX_ZOOM = 0.05, 40.0

    def __init__(self, parent: QWidget | None = None, placeholder: str = "No image") -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._item)
        self._placeholder = placeholder
        self._has_image = False
        self._zoom = 1.0
        self._fit_mode = True
        self._syncing = False
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAcceptDrops(True)
        self.setBackgroundBrush(QColor(theme.tokens()["viewer"]))
        self._panning = False
        for sb in (self.horizontalScrollBar(), self.verticalScrollBar()):
            sb.actionTriggered.connect(lambda _a: self.user_changed.emit())   # user scrollbar use only
            sb.valueChanged.connect(lambda _v: self._panning and self.user_changed.emit())

    # ---------- content ----------
    def set_image(self, img: np.ndarray | None, keep_view: bool = False) -> None:
        self.setBackgroundBrush(QColor(theme.tokens()["viewer"]))
        if img is None:
            self._item.setPixmap(QPixmap())
            self._has_image = False
            self.viewport().update()
            return
        same_size = self._has_image and self._item.pixmap().size().width() == img.shape[1] and \
            self._item.pixmap().size().height() == img.shape[0]
        self._item.setPixmap(QPixmap.fromImage(numpy_to_qimage(img)))
        self._scene.setSceneRect(QRectF(0, 0, img.shape[1], img.shape[0]))
        self._has_image = True
        # nearest-neighbour when zoomed in a lot, so pixels are visible for teaching
        if not (keep_view and same_size):
            self.fit()
        self.viewport().update()

    def has_image(self) -> bool:
        return self._has_image

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.viewport().update()

    # ---------- zoom ----------
    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, z: float, emit: bool = True) -> None:
        z = max(self.MIN_ZOOM, min(self.MAX_ZOOM, z))
        self.resetTransform()
        self.scale(z, z)
        self._zoom = z
        self._item.setTransformationMode(Qt.TransformationMode.FastTransformation if z >= 3
                                         else Qt.TransformationMode.SmoothTransformation)
        if emit:
            self.zoom_changed.emit(z)

    def zoom_by(self, factor: float) -> None:
        if not self._has_image:
            return
        self._fit_mode = False
        self.set_zoom(self._zoom * factor)
        self.user_changed.emit()

    def zoom_in(self) -> None:
        self.zoom_by(1.25)

    def zoom_out(self) -> None:
        self.zoom_by(0.8)

    def actual_size(self) -> None:
        if self._has_image:
            self._fit_mode = False
            self.set_zoom(1.0)
            self.user_changed.emit()

    def user_fit(self) -> None:
        self.fit()
        self.user_changed.emit()

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(e)

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self._panning = True
        self._press_pos = e.position()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        self._panning = False
        p0 = getattr(self, "_press_pos", None)
        if p0 is not None and (e.position() - p0).manhattanLength() < 4:
            self.clicked.emit()
        super().mouseReleaseEvent(e)

    def fit(self) -> None:
        if not self._has_image:
            return
        self._fit_mode = True
        r = self._scene.sceneRect()
        vp = self.viewport().rect()
        if r.width() <= 0 or vp.width() <= 0:
            return
        z = min((vp.width() - 8) / r.width(), (vp.height() - 8) / r.height())
        self.set_zoom(max(z, self.MIN_ZOOM))
        self.centerOn(r.center())

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self._has_image:
            return
        self.zoom_by(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit()

    # ---------- sync (side-by-side comparison) ----------
    def sync_from(self, other: "ImageView") -> None:
        if self._syncing or not self._has_image:
            return
        self._syncing = True
        if other._fit_mode:
            self.fit()
        else:
            self._fit_mode = False
            self.set_zoom(other.zoom())
            self.horizontalScrollBar().setValue(other.horizontalScrollBar().value())
            self.verticalScrollBar().setValue(other.verticalScrollBar().value())
        self._syncing = False

    # ---------- placeholder / drag & drop ----------
    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        if self._has_image:
            return
        painter.save()
        painter.resetTransform()
        painter.setPen(QColor(theme.tokens()["text2"]))
        painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
        painter.restore()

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
    """ImageView + caption + zoom toolbar."""
    double_clicked = Signal()

    def __init__(self, title: str = "", parent: QWidget | None = None, placeholder: str = "No image",
                 toolbar: bool = True) -> None:
        super().__init__(parent)
        self.setObjectName("ViewerFrame")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        self.view = ImageView(self, placeholder)
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 6, 6, 6)
        bar.setSpacing(4)
        from ui.widgets.responsive import ElidedLabel
        self.title = ElidedLabel(title, "h3")
        self.title.setStyleSheet("background: transparent;")
        bar.addWidget(self.title, 3)
        self.subtitle = ElidedLabel("", "small")
        self.subtitle.setStyleSheet("background: transparent;")
        bar.addWidget(self.subtitle, 2)
        self.zoom_label = QLabel("")
        self.zoom_label.setProperty("role", "small")
        self.zoom_label.setStyleSheet("background: transparent;")
        bar.addWidget(self.zoom_label)
        self.tool_buttons = []
        if toolbar:
            for name, tip, fn in (("zoom_out", "Zoom out", self.view.zoom_out),
                                  ("zoom_in", "Zoom in", self.view.zoom_in),
                                  ("fit", "Fit to window", self.view.user_fit),
                                  ("actual", "Reset view to 100 %", self.view.actual_size)):
                b = QToolButton()
                set_icon(b, name)
                b.setToolTip(tip)
                b.setAutoRaise(True)
                b.clicked.connect(fn)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                bar.addWidget(b)
                self.tool_buttons.append(b)
        lay.addLayout(bar)
        lay.addWidget(self.view, 1)
        self.view.double_clicked.connect(self.double_clicked.emit)
        self.zoom_label.hide()
        self._sub_text = ""
        self.view.zoom_changed.connect(lambda _z: self._render_subtitle())

    def _render_subtitle(self) -> None:
        z = f"{self.view.zoom() * 100:.0f} %" if self.view.has_image() else ""
        self.subtitle.setText("  ·  ".join(t for t in (self._sub_text, z) if t))
        self.subtitle.update()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        narrow = self.width() < 260
        for b in self.tool_buttons:   # wheel zoom and drag-pan keep working without the buttons
            b.setVisible(not narrow)

    def set_image(self, img: np.ndarray | None, subtitle: str | None = None, keep_view: bool = False) -> None:
        self.view.set_image(img, keep_view=keep_view)
        if subtitle is not None:
            self._sub_text = subtitle
        elif img is not None:
            self._sub_text = f"{img.shape[1]} × {img.shape[0]} px"
        else:
            self._sub_text = ""
        self._render_subtitle()

    def set_title(self, text: str) -> None:
        self.title.setText(text)
        self.title.update()


def link_views(a: ImageView, b: ImageView) -> None:
    """Mirror user zoom/pan between two views (programmatic fits are not echoed)."""
    a.user_changed.connect(lambda: b.sync_from(a))
    b.user_changed.connect(lambda: a.sync_from(b))


def link_group(views: list[ImageView]) -> None:
    """Link every pair so zooming/panning any view updates all others."""
    for i, a in enumerate(views):
        for b in views[i + 1:]:
            link_views(a, b)
