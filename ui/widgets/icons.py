"""Theme-coloured SVG icons."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from app import theme
from utils.paths import asset_path


@lru_cache(maxsize=512)
def _pixmap(name: str, color: str, size: int) -> QPixmap:
    path = asset_path("icons", f"{name}.svg")
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    if not path.exists():
        return pm
    data = path.read_text(encoding="utf-8").replace("CURRENT", color)
    renderer = QSvgRenderer(QByteArray(data.encode("utf-8")))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p, QRectF(0, 0, size, size))
    p.end()
    return pm


def icon(name: str, color: str | None = None, size: int = 40, active_color: str | None = None) -> QIcon:
    t = theme.tokens()
    ic = QIcon()
    ic.addPixmap(_pixmap(name, color or t["text2"], size), QIcon.Mode.Normal, QIcon.State.Off)
    ic.addPixmap(_pixmap(name, active_color or color or t["text"], size), QIcon.Mode.Normal, QIcon.State.On)
    ic.addPixmap(_pixmap(name, active_color or t["text"], size), QIcon.Mode.Active, QIcon.State.Off)
    ic.addPixmap(_pixmap(name, t["disabled"], size), QIcon.Mode.Disabled, QIcon.State.Off)
    return ic


def pixmap(name: str, color: str | None = None, size: int = 20) -> QPixmap:
    return _pixmap(name, color or theme.tokens()["text2"], size)


def logo_pixmap(size: int = 48) -> QPixmap:
    renderer = QSvgRenderer(str(asset_path("icons", "logo.svg")))
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p, QRectF(0, 0, size, size))
    p.end()
    return pm


ICON_SIZE = QSize(18, 18)


def set_icon(widget, name: str, size: QSize | None = None, color: str | None = None) -> None:
    """Assign a themed icon and remember its name so it can be re-coloured on theme change."""
    widget.setProperty("icon_name", name)
    widget.setProperty("icon_color", color or "")
    widget.setIcon(icon(name, color))
    widget.setIconSize(size or ICON_SIZE)


def refresh_icons(root) -> None:
    from PySide6.QtWidgets import QAbstractButton

    for w in root.findChildren(QAbstractButton):
        name = w.property("icon_name")
        if name:
            w.setIcon(icon(name, w.property("icon_color") or None))
