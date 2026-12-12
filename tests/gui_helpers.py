"""Helpers to drive the real GUI headlessly (Qt offscreen platform)."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def app() -> QApplication:
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
        from app import theme
        theme.apply_app_font(inst)        # same font choice as the real application
    return inst


def wait(ms: int = 50) -> None:
    end = time.time() + ms / 1000
    while time.time() < end:
        QApplication.processEvents()
        time.sleep(0.005)


def wait_until(cond, timeout: float = 30.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def wait_pools(timeout: float = 60.0) -> None:
    from workers.processing_worker import processing_pool
    from workers.model_worker import model_pool
    end = time.time() + timeout
    while time.time() < end:
        QApplication.processEvents()
        if all(p.activeThreadCount() == 0 for p in (QThreadPool.globalInstance(), processing_pool(), model_pool())):
            wait(80)
            return
        time.sleep(0.01)


def make_window(settings_path: Path):
    from app import theme
    from app.settings import AppSettings
    from app.state import AppState
    from app.main_window import MainWindow

    a = app()
    settings = AppSettings(settings_path)
    settings.set("export_dir", str(settings_path.parent / "exports"))
    theme.apply_theme(a, settings.get("theme"))
    state = AppState(settings)
    win = MainWindow(state)
    win.resize(1500, 920)
    win.show()
    wait(300)
    return win, state


def grab(widget, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    widget.grab().save(str(path))
