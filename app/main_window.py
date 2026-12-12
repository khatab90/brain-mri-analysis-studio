"""Main application window: navigation + page stack + status bar."""
from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QApplication, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QStackedWidget, QWidget)

from app import theme
from app.navigation import NavBar
from app.state import AppState
from core.classification import ModelState
from ui.dashboard import DashboardPage
from ui.image_workspace import ImageWorkspacePage
from ui.processing_workspace import ProcessingPage
from ui.ai_classification import ClassificationPage
from ui.results import ResultsPage
from ui.settings_page import SettingsPage
from ui.widgets.icons import refresh_icons
from utils.paths import APP_DISPLAY_NAME, asset_path
from utils.validators import FILE_DIALOG_FILTER
from workers.model_worker import load_model_async


class MainWindow(QMainWindow):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.setWindowTitle(APP_DISPLAY_NAME)
        ico = asset_path("icons", "app.ico")
        if ico.exists():
            self.setWindowIcon(QIcon(str(ico)))
        self.setMinimumSize(800, 480)

        root = QWidget()
        root.setObjectName("Root")
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.nav = NavBar()
        lay.addWidget(self.nav)
        self.stack = QStackedWidget()
        self.stack.setObjectName("Pages")
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        self.pages: dict[str, QWidget] = {
            "dashboard": DashboardPage(state, self.navigate, self.open_image_dialog),
            "image": ImageWorkspacePage(state, self.navigate, self.open_image_dialog, self.open_image_path),
            "processing": ProcessingPage(state, self.navigate),
            "ai": ClassificationPage(state, self.navigate, self.load_model),
            "results": ResultsPage(state, self.navigate),
            "settings": SettingsPage(state, self.navigate, self.load_model, self.change_theme),
        }
        for p in self.pages.values():
            self.stack.addWidget(p)
        self.nav.page_requested.connect(self.navigate)

        sb = self.statusBar()
        self.sb_image = QLabel("No image loaded")
        self.sb_working = QLabel("")
        self.sb_model = QLabel("")
        self.sb_device = QLabel("")
        sb.addWidget(self.sb_image)
        sb.addWidget(self.sb_working)
        sb.addPermanentWidget(self.sb_model)
        sb.addPermanentWidget(self.sb_device)

        state.image_loaded.connect(self._update_status)
        state.working_changed.connect(self._update_status)
        state.model_changed.connect(self._update_status)
        state.status_message.connect(lambda m, t: sb.showMessage(m, t))
        self._anim: QPropertyAnimation | None = None
        self.navigate("dashboard", animate=False)
        self._update_status()
        QTimer.singleShot(250, self.startup_model_check)

    COMPACT_NAV_BELOW = 1180   # logical px: icon-only navigation on smaller windows

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.nav.set_compact(self.width() < self.COMPACT_NAV_BELOW)

    # ---------- navigation ----------
    def navigate(self, key: str, animate: bool = True) -> None:
        if key == "comparison":           # comparison now lives inside Results & Evaluation
            self.navigate("results", animate)
            self.pages["results"].show_tab("compare")
            return
        page = self.pages.get(key)
        if page is None:
            return
        self.nav.set_current(key)
        if self.stack.currentWidget() is page:
            return
        self.stack.setCurrentWidget(page)
        if hasattr(page, "on_show"):
            page.on_show()
        if animate:
            effect = QGraphicsOpacityEffect(page)
            page.setGraphicsEffect(effect)
            anim = QPropertyAnimation(effect, b"opacity", self)
            anim.setDuration(160)
            anim.setStartValue(0.35)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.finished.connect(lambda: page.setGraphicsEffect(None))
            anim.start()
            self._anim = anim

    # ---------- image loading ----------
    def open_image_dialog(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        from pathlib import Path

        last = self.state.settings.get("last_image")
        start = str(Path(last).parent) if last and Path(last).parent.exists() else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open MRI image", start, FILE_DIALOG_FILTER)
        if path:
            self.open_image_path(path)

    def open_image_path(self, path: str) -> bool:
        try:
            img = self.state.open_image(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open image", str(exc))
            return False
        msg = f"Loaded {img.name} ({img.width} × {img.height})"
        if img.notes:
            msg += " — " + " ".join(img.notes)
        self.statusBar().showMessage(msg, 8000)
        self.navigate("image")
        return True

    # ---------- model ----------
    def startup_model_check(self) -> None:
        s = self.state
        state = s.model.quick_check(s.settings.get("model_dir") or None)
        s.model_changed.emit()
        if state == ModelState.NOT_CHECKED:   # weights + libraries present → load in background
            self.load_model()

    def load_model(self) -> None:
        s = self.state
        state = s.model.quick_check(s.settings.get("model_dir") or None)
        if state in (ModelState.MISSING_WEIGHTS, ModelState.MISSING_LIBRARIES):
            s.model_changed.emit()
            return
        s.model.state = ModelState.LOADING
        s.model.message = "Loading model (importing PyTorch / timm)…"
        s.model_changed.emit()

        def done(_info, _ms):
            s.model_changed.emit()
            s.status_message.emit(s.model.message, 6000)

        def failed(msg, tb):
            s.model_changed.emit()
            s.status_message.emit(s.model.message or msg, 10000)

        load_model_async(s.model, s.settings.get("model_dir") or None, s.settings.get("device"), done, failed)

    # ---------- theme ----------
    def change_theme(self, name: str) -> None:
        theme.apply_theme(QApplication.instance(), name)
        refresh_icons(self)
        for p in self.pages.values():
            if hasattr(p, "refresh_theme"):
                p.refresh_theme()

    # ---------- status ----------
    def _update_status(self) -> None:
        s = self.state
        if s.image:
            self.sb_image.setText(f"Image: {s.image.name}  ({s.image.width}×{s.image.height})")
            self.sb_working.setText(f"Working image: {s.working_label()}")
        else:
            self.sb_image.setText("No image loaded")
            self.sb_working.setText("")
        m = s.model
        self.sb_model.setText(f"ConvNeXt: {m.state.value}")
        self.sb_device.setText(f"Device: {m.info.device_name}" if m.info.device_name else "")
        txt = {
            ModelState.READY: f"● Model ready ({m.info.device_name})",
            ModelState.LOADING: "◌ Model loading…",
            ModelState.MISSING_WEIGHTS: "▲ Model weights missing",
            ModelState.MISSING_LIBRARIES: "▲ AI libraries missing",
            ModelState.ERROR: "✕ Model error",
            ModelState.NOT_CHECKED: "○ Model not loaded",
        }[m.state]
        self.nav.set_model_status(txt)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.state.settings.save()
        super().closeEvent(event)
