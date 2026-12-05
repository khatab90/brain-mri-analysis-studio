"""Before/after slider comparison: drag the vertical divider to reveal either image."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from app import theme
from utils.image_conversion import numpy_to_qimage


class SliderCompare(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._left: QPixmap | None = None
        self._right: QPixmap | None = None
        self._left_label = "Before"
        self._right_label = "After"
        self._pos = 0.5
        self._drag = False
        self.setMouseTracking(True)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.SplitHCursor)

    def set_images(self, left: np.ndarray | None, right: np.ndarray | None,
                   left_label: str = "Before", right_label: str = "After") -> None:
        self._left = QPixmap.fromImage(numpy_to_qimage(left)) if left is not None else None
        self._right = QPixmap.fromImage(numpy_to_qimage(right)) if right is not None else None
        self._left_label, self._right_label = left_label, right_label
        self.update()

    def position(self) -> float:
        return self._pos

    def set_position(self, p: float) -> None:
        self._pos = min(1.0, max(0.0, p))
        self.update()

    def _target(self) -> QRectF:
        ref = self._left or self._right
        if ref is None:
            return QRectF()
        w, h = self.width() - 16, self.height() - 16
        s = min(w / ref.width(), h / ref.height())
        tw, th = ref.width() * s, ref.height() * s
        return QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)

    def paintEvent(self, _event) -> None:  # noqa: N802
        t = theme.tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(t["viewer"]))
        rect = self._target()
        if rect.isNull():
            p.setPen(QColor(t["text2"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select two images to compare")
            return
        split_x = rect.left() + rect.width() * self._pos
        if self._right is not None:
            p.drawPixmap(rect, self._right, QRectF(self._right.rect()))
        if self._left is not None:
            p.save()
            p.setClipRect(QRectF(rect.left(), rect.top(), split_x - rect.left(), rect.height()))
            p.drawPixmap(rect, self._left, QRectF(self._left.rect()))
            p.restore()
        # divider + handle
        p.setPen(QPen(QColor(t["accent2"]), 2))
        p.drawLine(QPointF(split_x, rect.top()), QPointF(split_x, rect.bottom()))
        cy = rect.center().y()
        p.setBrush(QColor(t["accent2"]))
        p.drawEllipse(QPointF(split_x, cy), 11, 11)
        p.setPen(QPen(QColor("#0B1220"), 2))
        path = QPainterPath()
        path.moveTo(split_x - 3, cy - 5); path.lineTo(split_x - 7, cy); path.lineTo(split_x - 3, cy + 5)
        path.moveTo(split_x + 3, cy - 5); path.lineTo(split_x + 7, cy); path.lineTo(split_x + 3, cy + 5)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        # labels
        f = QFont(self.font())
        f.setPointSizeF(9)
        f.setBold(True)
        p.setFont(f)
        for text, left_side in ((self._left_label, True), (self._right_label, False)):
            fm = p.fontMetrics()
            w = fm.horizontalAdvance(text) + 16
            x = rect.left() + 8 if left_side else rect.right() - w - 8
            box = QRectF(x, rect.top() + 8, w, 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(11, 18, 32, 200))
            p.drawRoundedRect(box, 6, 6)
            p.setPen(QColor("#F1F5F9"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _update_from_mouse(self, x: float) -> None:
        rect = self._target()
        if rect.width() > 0:
            self.set_position((x - rect.left()) / rect.width())

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self._drag = True
        self._update_from_mouse(e.position().x())

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag:
            self._update_from_mouse(e.position().x())

    def mouseReleaseEvent(self, _e) -> None:  # noqa: N802
        self._drag = False
