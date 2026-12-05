"""Settings page."""
from __future__ import annotations

import importlib.metadata as md
import platform
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLineEdit,
                               QMessageBox, QScrollArea, QVBoxLayout, QWidget)

from app import theme
from app.state import AppState
from core.segmentation import ModelState, check_libraries
from ui.widgets.common import Card, KeyValueTable, button, label
from utils.paths import (APP_DISPLAY_NAME, APP_VERSION, MODEL_FILENAME, MODEL_REPO_URL, candidate_model_paths,
                         user_data_dir)


def _ver(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "not installed"


class SettingsPage(QWidget):
    def __init__(self, state: AppState, navigate, load_model, change_theme) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.load_model, self.change_theme = state, navigate, load_model, change_theme
        st = state.settings

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("Transparent")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(24, 18, 24, 24)
        lay.setSpacing(14)
        lay.addWidget(label("Settings", "h2"))
        lay.addWidget(label(f"Stored locally in {user_data_dir() / 'settings.json'} — the application works offline.",
                            "muted", wrap=True))

        grid = QGridLayout()
        grid.setSpacing(14)

        ap = Card("Appearance & display", icon_name="eye")
        form = QGridLayout()
        form.setVerticalSpacing(10)
        form.addWidget(label("Theme", "key"), 0, 0)
        self.theme = QComboBox()
        self.theme.addItems(list(theme.THEMES.keys()))
        self.theme.setCurrentText(st.get("theme"))
        self.theme.currentTextChanged.connect(self._theme_changed)
        form.addWidget(self.theme, 0, 1)
        form.addWidget(label("Default image display mode", "key"), 1, 0)
        self.display = QComboBox()
        self.display.addItems(["Original", "Processed", "Side by side", "Slider"])
        self.display.setCurrentText(st.get("display_mode"))
        self.display.currentTextChanged.connect(lambda v: st.set("display_mode", v))
        form.addWidget(self.display, 1, 1)
        form.setColumnStretch(1, 1)
        ap.add_layout(form)
        ap.add(label("The display mode applies the next time the processing workspace opens.", "small", wrap=True))
        grid.addWidget(ap, 0, 0)

        yc = Card("YOLO defaults", icon_name="ai")
        f2 = QGridLayout()
        f2.setVerticalSpacing(10)
        f2.addWidget(label("Default confidence threshold", "key"), 0, 0)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.95)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(float(st.get("yolo_confidence")))
        self.conf.valueChanged.connect(lambda v: st.set("yolo_confidence", round(v, 2)))
        f2.addWidget(self.conf, 0, 1)
        f2.addWidget(label("Default mask opacity", "key"), 1, 0)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.0, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(float(st.get("mask_opacity")))
        self.opacity.valueChanged.connect(lambda v: st.set("mask_opacity", round(v, 2)))
        f2.addWidget(self.opacity, 1, 1)
        f2.addWidget(label("Processing device", "key"), 2, 0)
        self.device = QComboBox()
        self.device.addItems(["Automatic (GPU if CUDA is available)", "CPU only"])
        self.device.setCurrentIndex(0 if st.get("device") == "auto" else 1)
        self.device.currentIndexChanged.connect(self._device_changed)
        f2.addWidget(self.device, 2, 1)
        f2.setColumnStretch(1, 1)
        yc.add_layout(f2)
        grid.addWidget(yc, 0, 1)

        mc = Card("Model directory", icon_name="folder")
        mc.add(label(f"Expected weights file: {MODEL_FILENAME}  (source: {MODEL_REPO_URL})", "small", wrap=True,
                     selectable=True))
        mrow = QHBoxLayout()
        self.model_dir = QLineEdit(st.get("model_dir"))
        self.model_dir.setPlaceholderText("Default: models folder next to the application")
        self.model_dir.setReadOnly(True)
        mrow.addWidget(self.model_dir, 1)
        b = button("Browse…", "open")
        b.clicked.connect(self._pick_model_dir)
        mrow.addWidget(b)
        b2 = button("Default")
        b2.clicked.connect(lambda: self._set_model_dir(""))
        mrow.addWidget(b2)
        mc.add_layout(mrow)
        self.model_table = KeyValueTable(key_width=150)
        mc.add(self.model_table)
        r2 = QHBoxLayout()
        self.reload_btn = button("  Reload model", "reset", "primary")
        self.reload_btn.clicked.connect(self.load_model)
        r2.addWidget(self.reload_btn)
        ob = button("  Open models folder", "folder")
        ob.clicked.connect(self._open_models_folder)
        r2.addWidget(ob)
        r2.addStretch(1)
        mc.add_layout(r2)
        grid.addWidget(mc, 1, 0, 1, 2)

        ec = Card("Export directory", icon_name="export")
        erow = QHBoxLayout()
        self.export_dir = QLineEdit(st.get("export_dir"))
        self.export_dir.setReadOnly(True)
        erow.addWidget(self.export_dir, 1)
        eb = button("Browse…", "open")
        eb.clicked.connect(self._pick_export)
        erow.addWidget(eb)
        ec.add_layout(erow)
        grid.addWidget(ec, 2, 0, 1, 2)

        dc = Card("Processing device information", icon_name="cpu")
        self.device_table = KeyValueTable(key_width=150)
        dc.add(self.device_table)
        grid.addWidget(dc, 3, 0)

        ac = Card("Application information", icon_name="info")
        info = KeyValueTable(key_width=120)
        info.set_data({
            "Application": f"{APP_DISPLAY_NAME} {APP_VERSION}",
            "Python": platform.python_version(),
            "OS": f"{platform.system()} {platform.release()}",
            "PySide6": _ver("PySide6"), "OpenCV": _ver("opencv-python") if _ver("opencv-python") != "not installed"
            else _ver("opencv-python-headless"),
            "NumPy": _ver("numpy"), "scikit-image": _ver("scikit-image"), "Matplotlib": _ver("matplotlib"),
            "ReportLab": _ver("reportlab"), "Ultralytics": _ver("ultralytics"), "PyTorch": _ver("torch"),
            "Licences": "Ultralytics and the pretrained model are AGPL-3.0. Academic/educational use; "
                        "not a medical device.",
        })
        ac.add(info)
        grid.addWidget(ac, 3, 1)
        lay.addLayout(grid)
        rrow = QHBoxLayout()
        rrow.addStretch(1)
        rb = button("Restore default settings")
        rb.clicked.connect(self._restore)
        rrow.addWidget(rb)
        lay.addLayout(rrow)
        lay.addStretch(1)

        state.model_changed.connect(self.refresh)
        self.refresh()

    def on_show(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        s = self.state
        m = s.model
        found = m.locate(s.settings.get("model_dir") or None)
        searched = "\n".join(str(p) for p in candidate_model_paths(s.settings.get("model_dir") or None))
        self.model_table.set_data({
            "Status": m.state.value,
            "Message": m.message.splitlines()[0] if m.message else "—",
            "Weights found at": str(found) if found else "not found",
            "Search locations": searched,
            "Classes": ", ".join(f"{k}: {v}" for k, v in m.info.class_names.items()) or "—",
        })
        self.reload_btn.setEnabled(m.state != ModelState.LOADING)
        libs_ok, libs_msg = check_libraries()
        cuda = "unknown until the model is loaded"
        if m.state == ModelState.READY:
            cuda = "Yes" if m.info.cuda_available else "No — CPU inference"
        self.device_table.set_data({
            "Preference": "Automatic" if s.settings.get("device") == "auto" else "CPU only",
            "Active inference device": m.info.device_name or "—",
            "CUDA available": cuda,
            "AI libraries": libs_msg,
            "CPU": platform.processor() or platform.machine(),
        })

    def _theme_changed(self, name: str) -> None:
        self.state.settings.set("theme", name)
        self.change_theme(name)

    def _device_changed(self, idx: int) -> None:
        self.state.settings.set("device", "auto" if idx == 0 else "cpu")
        if self.state.model.ready or self.state.model.state == ModelState.ERROR:
            if QMessageBox.question(self, "Reload model", "Reload the model now on the selected device?") == \
                    QMessageBox.StandardButton.Yes:
                self.load_model()
        self.refresh()

    def _pick_model_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Folder containing " + MODEL_FILENAME, self.model_dir.text())
        if d:
            self._set_model_dir(d)

    def _set_model_dir(self, d: str) -> None:
        self.model_dir.setText(d)
        self.state.settings.set("model_dir", d)
        self.load_model()
        self.refresh()

    def _open_models_folder(self) -> None:
        from utils.paths import app_dir
        d = Path(self.state.settings.get("model_dir") or (app_dir() / "models"))
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _pick_export(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Export directory", self.export_dir.text())
        if d:
            self.export_dir.setText(d)
            self.state.settings.set("export_dir", d)
            self.state.settings_changed.emit("export_dir")

    def _restore(self) -> None:
        if QMessageBox.question(self, "Restore defaults", "Restore all settings to their defaults?") != \
                QMessageBox.StandardButton.Yes:
            return
        self.state.settings.reset()
        st = self.state.settings
        self.theme.setCurrentText(st.get("theme"))
        self.display.setCurrentText(st.get("display_mode"))
        self.conf.setValue(float(st.get("yolo_confidence")))
        self.opacity.setValue(float(st.get("mask_opacity")))
        self.device.setCurrentIndex(0)
        self.model_dir.setText("")
        self.export_dir.setText(st.get("export_dir"))
        self.state.settings_changed.emit("all")
        self.refresh()
