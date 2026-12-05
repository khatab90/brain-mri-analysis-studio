"""Responsive layout building blocks.

* ResponsivePane — main area + side panel; the side panel width follows the window and the
  panel moves below the main area when the page becomes narrow.
* FlowGrid — grid whose column count follows the available width.
* ElidedLabel — single-line label that elides ("…") instead of being clipped (full text in tooltip).
* Collapsible — section with a header button that shows/hides its body.
* SidePanel — vertically scrolling side column that never scrolls horizontally.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import (QBoxLayout, QComboBox, QFrame, QGridLayout, QLabel, QScrollArea, QSizePolicy,
                               QStyle, QStyleOptionComboBox, QStylePainter, QToolButton, QVBoxLayout, QWidget)

QWIDGETSIZE_MAX = 16777215


class ElidedLabel(QLabel):
    """One-line label that shows "…" when space is short; the full text is in the tooltip."""

    def __init__(self, text: str = "", role: str | None = None,
                 mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight) -> None:
        super().__init__(text)
        self._mode = mode
        if role:
            self.setProperty("role", role)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setWordWrap(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        s = super().minimumSizeHint()
        return QSize(min(s.width(), 30), s.height())

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        r = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), self._mode, r.width())
        self.setToolTip(self.text() if text != self.text() else "")
        p.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        p.setFont(self.font())
        p.drawText(r, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), text)


class SidePanel(QScrollArea):
    """Scrollable side column: vertical scrolling only, content always fits the width."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 12, margins=(0, 0, 6, 0)) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.body = QWidget()
        self.body.setObjectName("Transparent")
        self.setWidget(self.body)
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(*margins)
        self.lay.setSpacing(spacing)

    def add(self, w: QWidget, stretch: int = 0) -> None:
        self.lay.addWidget(w, stretch)

    def finish(self) -> None:
        self.lay.addStretch(1)

    def fit_content(self) -> None:
        """Let the panel be only as tall as its content, so widgets placed after it (e.g. an action
        bar) sit directly below the content — and still scroll when space runs out."""
        lay = self.body.layout()
        lay.activate()
        width = self.viewport().width() if self.viewport().width() > 50 else self.width()
        h = lay.heightForWidth(width) if lay.hasHeightForWidth() else lay.sizeHint().height()
        h = max(h, lay.sizeHint().height() if not lay.hasHeightForWidth() else 0)
        h += self.frameWidth() * 2 + 2
        if self.maximumHeight() != max(60, h):
            self.setMaximumHeight(max(60, h))
        if not getattr(self, "_watching", False):   # refit when the panel width changes
            self._watching = True
            self._last_w = self.width()
            on_resize(self, self._refit_on_width)

    def _refit_on_width(self, w: int) -> None:
        if w != getattr(self, "_last_w", w):
            self._last_w = w
            self.fit_content()


class ResponsivePane(QWidget):
    """Main widget + side panel. Wide: side panel on the right with a width proportional to the
    page (clamped). Narrow: side panel moves below the main widget with a capped height."""
    layout_changed = Signal(bool)   # True = stacked (narrow)

    def __init__(self, main: QWidget, side: QWidget, breakpoint: int = 820, side_min: int = 290,
                 side_max: int = 390, ratio: float = 0.30, side_first: bool = False,
                 stacked_height_ratio: float = 0.45, spacing: int = 14, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Transparent")
        self.main, self.side = main, side
        self.breakpoint, self.side_min, self.side_max, self.ratio = breakpoint, side_min, side_max, ratio
        self.stacked_height_ratio = stacked_height_ratio
        self.side_first = side_first
        self.box = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(spacing)
        self._stacked: bool | None = None
        self._place(False)

    def _place(self, stacked: bool) -> None:
        while self.box.count():
            self.box.takeAt(0)
        if stacked:
            self.box.setDirection(QBoxLayout.Direction.TopToBottom)
            self.box.addWidget(self.main, 1)
            self.box.addWidget(self.side, 0)
        else:
            self.box.setDirection(QBoxLayout.Direction.LeftToRight)
            if self.side_first:
                self.box.addWidget(self.side, 0)
                self.box.addWidget(self.main, 1)
            else:
                self.box.addWidget(self.main, 1)
                self.box.addWidget(self.side, 0)

    def is_stacked(self) -> bool:
        return bool(self._stacked)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        w, h = self.width(), self.height()
        stacked = w < self.breakpoint
        if stacked != self._stacked:
            self._stacked = stacked
            self._place(stacked)
            self.layout_changed.emit(stacked)
        if stacked:
            self.side.setMinimumWidth(0)
            self.side.setMaximumWidth(QWIDGETSIZE_MAX)
            self.side.setFixedHeight(max(160, int(h * self.stacked_height_ratio)))
        else:
            self.side.setMinimumHeight(0)
            self.side.setMaximumHeight(QWIDGETSIZE_MAX)
            self.side.setFixedWidth(int(min(self.side_max, max(self.side_min, w * self.ratio))))


class FlowGrid(QWidget):
    """Grid that re-flows its items into as many columns as fit (between 1 and max_cols)."""

    def __init__(self, min_item_width: int = 240, max_cols: int = 4, spacing: int = 10,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Transparent")
        self.min_item_width, self.max_cols = min_item_width, max_cols
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(spacing)
        self.items: list[QWidget] = []
        self._cols = 0

    def set_items(self, widgets: list[QWidget]) -> None:
        for w in self.items:
            self.grid.removeWidget(w)
            if w not in widgets:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.items = list(widgets)
        self._cols = 0
        self._reflow()

    def columns(self) -> int:
        return self._cols

    def _reflow(self) -> None:
        if not self.items:
            return
        width = max(1, self.width())
        cols = max(1, min(self.max_cols, len(self.items), width // max(1, self.min_item_width)))
        if cols == self._cols:
            return
        self._cols = cols
        for w in self.items:
            self.grid.removeWidget(w)
        for c in range(self.grid.columnCount()):
            self.grid.setColumnStretch(c, 0)
        for i, w in enumerate(self.items):
            self.grid.addWidget(w, i // cols, i % cols)
            w.show()
        for c in range(cols):
            self.grid.setColumnStretch(c, 1)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._reflow()


class Collapsible(QWidget):
    """Header button + body. Collapsed bodies take no space."""
    toggled = Signal(bool)

    def __init__(self, title: str, expanded: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Transparent")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.button = QToolButton()
        self.button.setObjectName("CollapseHeader")
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setChecked(expanded)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.toggled.connect(self._toggle)
        lay.addWidget(self.button)
        self.body = QWidget()
        self.body.setObjectName("Transparent")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        lay.addWidget(self.body)
        self._toggle(expanded)

    def _toggle(self, on: bool) -> None:
        from ui.widgets.icons import set_icon
        set_icon(self.button, "chevron_down" if on else "chevron_right", QSize(14, 14))
        self.body.setVisible(on)
        self.toggled.emit(on)

    def add(self, w: QWidget) -> None:
        self.body_layout.addWidget(w)

    def add_layout(self, lay) -> None:
        self.body_layout.addLayout(lay)

    def set_expanded(self, on: bool) -> None:
        self.button.setChecked(on)


class _ResizeWatcher(QObject):
    def __init__(self, target: QWidget, callback) -> None:
        super().__init__(target)
        self._cb = callback
        target.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._cb(obj.width())
        return False


def on_resize(widget: QWidget, callback) -> None:
    """Call callback(width) whenever widget is resized or shown (uses its final geometry)."""
    _ResizeWatcher(widget, callback)


class ElidedCombo(QComboBox):
    """Combo box whose displayed text is elided ("…") when narrow; full text in the tooltip."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        self.currentTextChanged.connect(lambda t: self.setToolTip(t))

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        rect = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt,
                                           QStyle.SubControl.SC_ComboBoxEditField, self)
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, Qt.TextElideMode.ElideRight,
                                                        max(10, rect.width() - 4))
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)
