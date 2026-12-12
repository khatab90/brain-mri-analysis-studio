"""Settings — only the options that matter: theme, model, device, output folder, defaults."""
from __future__ import annotations

import importlib.metadata as md
import platform
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
                               QMessageBox, QSizePolicy, QVBoxLayout, QWidget)

from app import theme
from app.state import AppState
from core.classification import REPORTED_TEST, ModelState
from ui.widgets.common import Card, button, label, set_role
from utils.paths import APP_DISPLAY_NAME, APP_VERSION, MODEL_FILENAME, MODEL_SOURCE, candidate_model_paths, \
    user_data_dir


def _ver(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "—"


def _form() -> QFormLayout:
    f = QFormLayout()
    f.setHorizontalSpacing(14)
    f.setVerticalSpacing(10)
    f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return f


class SettingsPage(QWidget):
    def __init__(self, state: AppState, navigate, load_model, change_theme) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.load_model, self.change_theme = state, navigate, load_model, change_theme
        st = state.settings

        col = QVBoxLayout(self)              # fixed page: no scrolling
        col.setContentsMargins(20, 14, 20, 16)
        col.setSpacing(12)

        col.addWidget(label("Settings", "h2"))
        col.addWidget(label("Saved automatically on this computer. The application works offline.", "hint", wrap=True))

        # --- model ---
        mc = Card("AI model — ConvNeXt V2 Tiny", icon_name="cpu", margins=14, spacing=8)
        self.model_badge = label("", "badge-info")
        mc.header.addWidget(self.model_badge)
        from ui.widgets.responsive import ElidedLabel
        self.model_msg = ElidedLabel("", "muted")          # one line each — never grows the card
        self.model_path = ElidedLabel("", "hint", mode=Qt.TextElideMode.ElideMiddle)
        mc.add(self.model_msg)
        mc.add(self.model_path)
        f = _form()
        prow = QHBoxLayout()
        self.model_dir = QLineEdit(st.get("model_dir"))
        self.model_dir.setPlaceholderText("Default: models folder next to the application")
        self.model_dir.setReadOnly(True)
        self.model_dir.setMinimumWidth(120)
        prow.addWidget(self.model_dir, 1)
        b = button("Browse…", "open")
        b.clicked.connect(self._pick_model_file)
        prow.addWidget(b)
        b2 = button("Default")
        b2.clicked.connect(lambda: self._set_model_dir(""))
        prow.addWidget(b2)
        f.addRow(label("Weights file", "key"), prow)
        self.device = QComboBox()
        self.device.addItems(["Automatic (GPU if CUDA is available)", "CPU only"])
        self.device.setCurrentIndex(0 if st.get("device") == "auto" else 1)
        self.device.currentIndexChanged.connect(self._device_changed)
        self.device.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        f.addRow(label("Inference device", "key"), self.device)
        mc.add_layout(f)
        r2 = QHBoxLayout()
        self.reload_btn = button("  Reload model", "reset", "primary")
        self.reload_btn.clicked.connect(self.load_model)
        r2.addWidget(self.reload_btn)
        ob = button("  Open models folder", "folder")
        ob.clicked.connect(self._open_models_folder)
        r2.addWidget(ob)
        r2.addStretch(1)
        mc.add_layout(r2)
        cards = QHBoxLayout()               # the two cards sit side by side
        cards.setSpacing(12)
        cards.addWidget(mc, 1)

        # --- application preferences ---
        pc = Card("Preferences", icon_name="settings", margins=14, spacing=8)
        f2 = _form()
        self.theme = QComboBox()
        self.theme.addItems(list(theme.THEMES.keys()))
        self.theme.setCurrentText(st.get("theme"))
        self.theme.currentTextChanged.connect(self._theme_changed)
        f2.addRow(label("Theme", "key"), self.theme)
        erow = QHBoxLayout()
        self.export_dir = QLineEdit(st.get("export_dir"))
        self.export_dir.setReadOnly(True)
        self.export_dir.setMinimumWidth(120)
        erow.addWidget(self.export_dir, 1)
        eb = button("Browse…", "open")
        eb.clicked.connect(self._pick_export)
        erow.addWidget(eb)
        f2.addRow(label("Output folder", "key"), erow)
        self.cam = QCheckBox("Explain predictions with Grad-CAM")
        self.cam.setChecked(bool(st.get("gradcam")))
        self.cam.toggled.connect(lambda v: st.set("gradcam", bool(v)))
        f2.addRow(label("Explanation", "key"), self.cam)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.0, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(float(st.get("cam_opacity")))
        self.opacity.valueChanged.connect(lambda v: st.set("cam_opacity", round(v, 2)))
        f2.addRow(label("Heatmap opacity", "key"), self.opacity)
        pc.add_layout(f2)
        pc.finish()
        mc.finish()
        cards.addWidget(pc, 1)
        col.addLayout(cards)

        about = label(f"{APP_DISPLAY_NAME} {APP_VERSION} · Python {platform.python_version()} · PySide6 {_ver('PySide6')} · "
                      f"PyTorch {_ver('torch')} · timm {_ver('timm')}. Classifier: {MODEL_SOURCE}. Academic use — "
                      "not a medical device.", "hint", wrap=True, selectable=True)
        about.setToolTip(f"Settings file: {user_data_dir() / 'settings.json'}")
        col.addWidget(about)
        rrow = QHBoxLayout()
        rrow.addStretch(1)
        rb = button("Restore default settings")
        rb.clicked.connect(self._restore)
        rrow.addWidget(rb)
        col.addLayout(rrow)
        col.addStretch(1)

        state.model_changed.connect(self.refresh)
        self.refresh()

    def on_show(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        s = self.state
        m = s.model
        role = {ModelState.READY: "badge-ok", ModelState.LOADING: "badge-info",
                ModelState.NOT_CHECKED: "badge-info"}.get(m.state, "badge-err")
        self.model_badge.setText(m.state.value)
        set_role(self.model_badge, role)
        found = m.locate(s.settings.get("model_dir") or None)
        if m.state == ModelState.READY:
            msg = (f"Loaded on {m.info.device_name} — 4 classes, {m.info.params_m:.1f} M parameters, reported test "
                   f"accuracy {REPORTED_TEST['accuracy'] * 100:.1f} %")
            path = str(found or m.info.weights_path or "")
        elif found:
            msg, path = (m.message.splitlines()[0] if m.message else "Weights found."), str(found)
        else:
            msg, path = f"{MODEL_FILENAME} not found — choose the weights file below.", "Any ConvNeXt V2 best.pt from the training run also works."
        self.model_msg.setText(msg)
        self.model_path.setText(path)
        for lbl in (self.model_msg, self.model_path):
            lbl.update()
        self.model_msg.setToolTip("Searched:\n" + "\n".join(str(p) for p in
                                                             candidate_model_paths(s.settings.get("model_dir") or None)))
        self.reload_btn.setEnabled(m.state != ModelState.LOADING)

    def _theme_changed(self, name: str) -> None:
        self.state.settings.set("theme", name)
        self.change_theme(name)

    def _device_changed(self, idx: int) -> None:
        self.state.settings.set("device", "auto" if idx == 0 else "cpu")
        if self.state.model.ready or self.state.model.state == ModelState.ERROR:
            self.load_model()          # apply the new device immediately (no confirmation needed)
        self.refresh()

    def _pick_model_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "ConvNeXt V2 weights file", self.model_dir.text(),
                                           "PyTorch checkpoint (*.pt *.pth)")
        if f:
            self._set_model_dir(f)

    def _set_model_dir(self, d: str) -> None:
        self.model_dir.setText(d)
        self.state.settings.set("model_dir", d)
        self.load_model()
        self.refresh()

    def _open_models_folder(self) -> None:
        from utils.paths import app_dir
        md = self.state.settings.get("model_dir")
        d = Path(md).parent if md and Path(md).suffix.lower() in (".pt", ".pth") else Path(md or (app_dir() / "models"))
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _pick_export(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.export_dir.text())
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
        self.cam.setChecked(bool(st.get("gradcam")))
        self.opacity.setValue(float(st.get("cam_opacity")))
        self.device.setCurrentIndex(0)
        self.model_dir.setText("")
        self.export_dir.setText(st.get("export_dir"))
        self.state.settings_changed.emit("all")
        self.refresh()
