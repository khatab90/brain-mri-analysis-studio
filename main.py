"""Brain MRI Analysis Studio — application entry point."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

# Offline / quiet configuration must be set before Ultralytics is imported anywhere.
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("MPLBACKEND", "QtAgg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

# In a windowed (no-console) PyInstaller build sys.stdout / sys.stderr are None; libraries that
# print (Ultralytics, tqdm) would crash. Redirect them to a null stream.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QFont, QFontDatabase  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from app import theme  # noqa: E402
from app.settings import AppSettings  # noqa: E402
from app.state import AppState  # noqa: E402
from utils.paths import APP_DISPLAY_NAME, APP_NAME, APP_VERSION, user_data_dir  # noqa: E402


def _install_excepthook(app: QApplication) -> None:
    """Show unexpected errors to the user instead of failing silently (no console in the EXE)."""
    log = user_data_dir() / "error.log"

    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except OSError:
            pass
        QMessageBox.critical(None, "Unexpected error",
                             f"{exc_type.__name__}: {exc}\n\nDetails were written to:\n{log}")

    sys.excepthook = hook


def main() -> int:
    if "--self-test" in sys.argv:
        from core.self_test import run
        args = [a for a in sys.argv[1:] if a != "--self-test"]
        return run(args[0] if args else None)
    if sys.platform.startswith("win"):
        try:  # own taskbar icon instead of python.exe's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_NAME}.{APP_VERSION}")
        except Exception:
            pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_DISPLAY_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_NAME)
    app.setStyle("Fusion")
    families = set(QFontDatabase.families())
    for fam in ("Segoe UI", "Inter", "Noto Sans", "DejaVu Sans"):
        if fam in families:
            app.setFont(QFont(fam, 10))
            break
    _install_excepthook(app)

    settings = AppSettings()
    theme.apply_theme(app, settings.get("theme"))
    state = AppState(settings)

    from app.main_window import MainWindow  # imported after QApplication exists

    win = MainWindow(state)
    screen = app.primaryScreen().availableGeometry() if app.primaryScreen() else None
    if screen is not None and (screen.width() < 1500 or screen.height() < 900):
        win.showMaximized()                      # small / high-scaling screens: use all space
    else:
        win.resize(min(1500, screen.width() - 80) if screen else 1440,
                   min(920, screen.height() - 60) if screen else 900)
        win.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        win.open_image_path(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
