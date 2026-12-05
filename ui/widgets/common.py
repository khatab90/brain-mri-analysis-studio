"""Small reusable widgets: cards, labels, key/value tables, segmented controls."""
from __future__ import annotations

from typing import Any, Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from ui.widgets.icons import set_icon


def clear_layout(layout) -> None:
    """Remove every item immediately (detach from parent, then delete later) so nothing overlaps."""
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def breakable(text: str) -> str:
    """Insert invisible break opportunities into long unbroken tokens (file names, paths) so a
    word-wrapped label can wrap them instead of being clipped."""
    out = []
    for tok in text.split(" "):
        if len(tok) > 16:
            for ch in ("_", "/", "\\", ".", "-"):
                tok = tok.replace(ch, ch + "\u200b")
        out.append(tok)
    return " ".join(out)


def label(text: str = "", role: str | None = None, wrap: bool = False, selectable: bool = False) -> QLabel:
    lbl = QLabel(text)
    if role:
        lbl.setProperty("role", role)
    lbl.setWordWrap(wrap)
    if selectable:
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


def set_role(lbl: QLabel, role: str) -> None:
    lbl.setProperty("role", role)
    lbl.style().unpolish(lbl)
    lbl.style().polish(lbl)


def button(text: str, icon_name: str | None = None, variant: str | None = None, tooltip: str = "",
           checkable: bool = False) -> QPushButton:
    b = QPushButton(text)
    if icon_name:
        set_icon(b, icon_name, color="#FFFFFF" if variant == "primary" else None)
    if variant:
        b.setProperty("variant", variant)
    if tooltip:
        b.setToolTip(tooltip)
    b.setCheckable(checkable)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


class Card(QFrame):
    def __init__(self, title: str | None = None, parent: QWidget | None = None, margins: int = 14,
                 spacing: int = 8, icon_name: str | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(margins, margins, margins, margins)
        self.body.setSpacing(spacing)
        self.title_label: QLabel | None = None
        if title:
            row = QHBoxLayout()
            row.setSpacing(8)
            if icon_name:
                from ui.widgets.icons import pixmap
                ic = QLabel()
                ic.setPixmap(pixmap(icon_name, None, 18))
                row.addWidget(ic)
            self.title_label = label(title, "h3")
            row.addWidget(self.title_label)
            row.addStretch(1)
            self.header = row
            self.body.addLayout(row)

    def add(self, w: QWidget | None = None, stretch: int = 0) -> None:
        if w is not None:
            self.body.addWidget(w, stretch)

    def add_layout(self, lay, stretch: int = 0) -> None:
        self.body.addLayout(lay, stretch)

    def finish(self) -> None:
        """Keep content top-aligned when the card is taller than its content."""
        self.body.addStretch(1)


def separator() -> QFrame:
    f = QFrame()
    f.setObjectName("Separator")
    return f


class KeyValueTable(QWidget):
    """Two-column key/value grid that can be refreshed."""

    def __init__(self, parent: QWidget | None = None, key_width: int = 0) -> None:
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(5)
        self.grid.setColumnStretch(1, 1)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.key_width = key_width
        # keys get a preferred share, never a hard minimum that could overflow narrow panels
        self.grid.setColumnMinimumWidth(0, min(key_width or 90, 110))
        self.grid.setColumnStretch(0, 2)
        self.grid.setColumnStretch(1, 3)

    def set_data(self, data: dict[str, Any] | Iterable[tuple[str, Any]]) -> None:
        """Update in place: existing label pairs are reused, extra ones removed (no flicker)."""
        items = list(data.items() if isinstance(data, dict) else data)
        if not hasattr(self, "_pairs"):
            self._pairs: list[tuple[QLabel, QLabel]] = []
        while len(self._pairs) < len(items):
            r = len(self._pairs)
            kl = label("", "key", wrap=True)
            kl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            vl = label("", "value", wrap=True, selectable=True)
            vl.setMinimumWidth(40)
            self.grid.addWidget(kl, r, 0)
            self.grid.addWidget(vl, r, 1)
            self._pairs.append((kl, vl))
        while len(self._pairs) > len(items):
            kl, vl = self._pairs.pop()
            for w in (kl, vl):
                self.grid.removeWidget(w)
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for (kl, vl), (k, v) in zip(self._pairs, items):
            kl.setText(str(k))
            vl.setText(breakable(str(v)))


class Segmented(QFrame):
    """Segmented button group (exclusive)."""
    changed = Signal(str)

    def __init__(self, options: list[str], current: str | None = None, icons: dict[str, str] | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Segmented")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        for opt in options:
            b = QPushButton(opt)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if icons and opt in icons:
                set_icon(b, icons[opt])
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[opt] = b
            b.toggled.connect(lambda on, o=opt: on and self.changed.emit(o))
        self.set_current(current or options[0], emit=False)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def full_width(self) -> int:
        compact = getattr(self, "_compact", False)
        if compact:
            self.set_compact(False)
        w = self.sizeHint().width()
        if compact:
            self.set_compact(True)
        return w

    def set_compact(self, on: bool) -> None:
        """Icon-only buttons (text moves to the tooltip) when space is short."""
        if getattr(self, "_compact", False) == on:
            return
        self._compact = on
        for text, b in self.buttons.items():
            has_icon = not b.icon().isNull()
            b.setText("" if (on and has_icon) else text)
            b.setToolTip(text if on else "")
        self.adjustSize()

    def adapt(self, available: int) -> None:
        self.set_compact(self.full_width() > available)

    def set_current(self, opt: str, emit: bool = True) -> None:
        if opt in self.buttons:
            b = self.buttons[opt]
            if not emit:
                b.blockSignals(True)
            b.setChecked(True)
            b.blockSignals(False)

    def current(self) -> str:
        for k, b in self.buttons.items():
            if b.isChecked():
                return k
        return ""

    def set_enabled_option(self, opt: str, enabled: bool) -> None:
        if opt in self.buttons:
            self.buttons[opt].setEnabled(enabled)


class StatCard(QFrame):
    """Compact metric: small title, large value, one-line caption (elided, never clipped)."""

    def __init__(self, title: str, icon_name: str, parent: QWidget | None = None, compact: bool = False) -> None:
        super().__init__(parent)
        from ui.widgets.responsive import ElidedLabel
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        m = 10 if compact else 14
        lay.setContentsMargins(m + 2, m, m + 2, m)
        lay.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(6)
        from ui.widgets.icons import pixmap
        ic = QLabel()
        ic.setPixmap(pixmap(icon_name, None, 16))
        top.addWidget(ic)
        self.title = ElidedLabel(title, "muted")
        top.addWidget(self.title, 1)
        lay.addLayout(top)
        self.value = ElidedLabel("0", "metric" if compact else "stat")
        lay.addWidget(self.value)
        self.caption = ElidedLabel("", "small")
        lay.addWidget(self.caption)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def set(self, value: str, caption: str = "") -> None:
        self.value.setText(value)
        self.caption.setText(caption)
        self.value.update()
        self.caption.update()


class Banner(QFrame):
    def __init__(self, kind: str = "warning", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName({"warning": "Banner", "error": "BannerError", "info": "BannerInfo"}[kind])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)
        from ui.widgets.icons import pixmap
        from app import theme
        t = theme.tokens()
        self.icon = QLabel()
        self.icon.setPixmap(pixmap({"warning": "alert", "error": "alert", "info": "info"}[kind],
                                   {"warning": t["warning"], "error": t["error"], "info": t["accent2"]}[kind], 20))
        self.icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.icon)
        self.text = label("", None, wrap=True, selectable=True)
        lay.addWidget(self.text, 1)
        self.actions = QVBoxLayout()
        lay.addLayout(self.actions)

    def set_text(self, text: str) -> None:
        self.text.setText(text)
