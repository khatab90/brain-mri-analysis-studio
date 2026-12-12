"""Dashboard — first screen: open an image, see the workflow and the session status."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QSizePolicy, QVBoxLayout, QWidget)

from app.state import AppState
from core.classification import ModelState
from ui.widgets.common import Banner, Card, StatCard, button, label, set_role
from ui.widgets.icons import logo_pixmap
from ui.widgets.responsive import ElidedLabel, FlowGrid
from utils.file_manager import ensure_dir
from utils.validators import SUPPORTED_EXTENSIONS

WORKFLOW = [
    ("open", "Open an MRI image", "image", "Load PNG, JPG, BMP or TIFF"),
    ("process", "Process (optional)", "processing", "Enhance, filter, threshold"),
    ("classify", "Classify with AI", "ai", "ConvNeXt V2 · 4 classes"),
    ("evaluate", "Evaluate", "results", "Known label, Dice / IoU, compare"),
    ("export", "Export results", "results", "Images and PDF report"),
]


class WorkflowStep(QFrame):
    def __init__(self, number: int, title: str, hint: str, on_click) -> None:
        super().__init__()
        self.setObjectName("WorkflowStep")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._on_click = on_click
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 9, 10, 9)
        lay.setSpacing(9)
        self.badge = QLabel(str(number))
        self.badge.setProperty("role", "step-idle")
        lay.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(1)
        self.title = ElidedLabel(title, "h3")
        self.hint = ElidedLabel(hint, "hint")
        col.addWidget(self.title)
        col.addWidget(self.hint)
        lay.addLayout(col, 1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.number = number

    def set_state(self, done: bool, is_next: bool) -> None:
        self.setProperty("done", done)
        self.setProperty("next", is_next)
        set_role(self.badge, "step-done" if done else ("step" if is_next else "step-idle"))
        self.badge.setText("✓" if done else str(self.number))
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._on_click()
        super().mouseReleaseEvent(event)


class DashboardPage(QWidget):
    def __init__(self, state: AppState, navigate, open_dialog) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.state, self.navigate, self.open_dialog = state, navigate, open_dialog

        lay = QVBoxLayout(self)              # fixed page: no scrolling
        lay.setContentsMargins(24, 16, 24, 14)
        lay.setSpacing(12)
        self._lay = lay

        # header
        head = QHBoxLayout()
        head.setSpacing(14)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(54))
        head.addWidget(logo, 0, Qt.AlignmentFlag.AlignTop)
        tl = QVBoxLayout()
        tl.setSpacing(3)
        tl.addWidget(label("Brain MRI Analysis Studio", "h1", wrap=True))
        self.description = label("Digital Image Processing and ConvNeXt V2 brain-tumour classification (glioma, "
                                 "meningioma, pituitary, no tumour) — an academic, offline workstation.", "muted", wrap=True)
        tl.addWidget(self.description)
        head.addLayout(tl, 1)
        lay.addLayout(head)

        self.banner = Banner("warning")
        b_settings = button("Open Settings", "settings")
        b_settings.clicked.connect(lambda: self.navigate("settings"))
        self.banner.actions.addWidget(b_settings)
        lay.addWidget(self.banner)

        # primary actions
        act = QHBoxLayout()
        act.setSpacing(10)
        self.open_btn = button("  Open MRI Image", "open", "primary")
        self.open_btn.setMinimumHeight(44)
        self.open_btn.clicked.connect(self.open_dialog)
        act.addWidget(self.open_btn)
        self.start_btn = button("  Start Analysis", "play")
        self.start_btn.setMinimumHeight(44)
        self.start_btn.clicked.connect(lambda: self.navigate("processing"))
        act.addWidget(self.start_btn)
        exts = ", ".join(e.upper().lstrip(".") for e in SUPPORTED_EXTENSIONS)
        self.action_hint = label(f"Supported formats: {exts}. You can also drag an image onto the Image "
                                 "Workspace.", "hint", wrap=True)
        act.addWidget(self.action_hint, 1)
        lay.addLayout(act)

        # session statistics (real counters)
        self.st_images = StatCard("Images loaded this session", "image", compact=True)
        self.st_ops = StatCard("Processing operations applied", "process", compact=True)
        self.st_model = StatCard("AI model (ConvNeXt V2)", "cpu", compact=True)
        stats = FlowGrid(min_item_width=210, max_cols=3)
        stats.set_items([self.st_images, self.st_ops, self.st_model])
        lay.addWidget(stats)

        # workflow guide
        lay.addWidget(label("Workflow", "h2"))
        self.steps: dict[str, WorkflowStep] = {}
        tiles = []
        for i, (key, title, page, hint) in enumerate(WORKFLOW, start=1):
            st = WorkflowStep(i, title, hint, lambda p=page, k=key: self._step_clicked(k, p))
            self.steps[key] = st
            tiles.append(st)
        flow = FlowGrid(min_item_width=125, max_cols=5, spacing=8)
        flow.set_items(tiles)
        lay.addWidget(flow)

        # recent activity
        rec = Card("Recent activity", icon_name="history")
        row = QHBoxLayout()
        row.setSpacing(10)
        self.last_label = label("", "muted", wrap=True)
        row.addWidget(self.last_label, 1)
        self.reopen_btn = button("Reopen", "open")
        self.reopen_btn.clicked.connect(self.reopen_last)
        row.addWidget(self.reopen_btn, 0, Qt.AlignmentFlag.AlignTop)
        rec.add_layout(row)
        self.recent = QListWidget()
        self.recent.setFixedHeight(4 * 26 + 6)            # at most 4 entries — the list never scrolls
        self.recent.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent.itemDoubleClicked.connect(self._open_recent)
        rec.add(self.recent)
        frow = QHBoxLayout()
        self.recent_hint = label("Double-click an export to open it.", "hint")
        frow.addWidget(self.recent_hint, 1)
        folder_btn = button("Open output folder", "folder")
        folder_btn.clicked.connect(self.open_results_folder)
        frow.addWidget(folder_btn)
        rec.add_layout(frow)
        lay.addWidget(rec)
        self.disclaimer = label("Educational and research use. Model predictions are not ground truth and not a "
                                "medical diagnosis.", "hint", wrap=True)
        lay.addWidget(self.disclaimer)
        lay.addStretch(1)

        for sig in (state.stats_changed, state.model_changed, state.image_loaded, state.classification_changed,
                    state.history_changed):
            sig.connect(self.refresh)
        state.settings_changed.connect(lambda _k: self.refresh())
        self.refresh()

    def on_show(self) -> None:
        self.refresh()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        h = self.height()
        # short windows: drop secondary text instead of scrolling
        self.description.setVisible(h >= 560)
        self.action_hint.setVisible(h >= 520)
        self.disclaimer.setVisible(h >= 640)
        self.recent.setVisible(h >= 600)
        self.recent_hint.setVisible(h >= 600)
        self._lay.setSpacing(12 if h >= 600 else 8)

    def _step_clicked(self, key: str, page: str) -> None:
        if key == "open" and not self.state.has_image:
            self.open_dialog()
        else:
            self.navigate(page)

    def refresh(self) -> None:
        s = self.state
        self.st_images.set(str(s.images_loaded), "Counted since the application started")
        self.st_ops.set(str(s.operations_run), "Successful operations in the history")
        m = s.model
        caption = {
            ModelState.READY: f"Loaded · {m.info.device_name}",
            ModelState.LOADING: "Loading weights…",
            ModelState.MISSING_WEIGHTS: "Weights file missing",
            ModelState.MISSING_LIBRARIES: "PyTorch / timm missing",
            ModelState.ERROR: "Could not be loaded",
            ModelState.NOT_CHECKED: "Not loaded yet",
        }[m.state]
        self.st_model.set(m.state.value, caption)
        missing = m.state in (ModelState.MISSING_WEIGHTS, ModelState.MISSING_LIBRARIES, ModelState.ERROR)
        self.banner.set_text(m.message)
        self.banner.setVisible(missing)

        has = s.has_image
        self.start_btn.setEnabled(has)
        self.start_btn.setToolTip("" if has else "Open an MRI image first")
        done = {
            "open": has,
            "process": s.operations_run > 0 and has,
            "classify": s.classification is not None,
            "evaluate": s.evaluation is not None or bool(s.true_label and s.classification),
            "export": s.settings.session_exports > 0,
        }
        nxt = next((k for k in ("open", "classify", "evaluate", "export") if not done[k]), None)
        for k, st in self.steps.items():
            st.set_state(done[k], k == nxt)

        last = s.settings.get("last_image") or ""
        if s.image:
            self.last_label.setText(f"Current image: {s.image.name}  ({s.image.width} × {s.image.height} px)")
        elif last:
            self.last_label.setText(f"Last opened: {Path(last).name}\n{Path(last).parent}")
        else:
            self.last_label.setText("No image opened yet.")
        self.reopen_btn.setVisible(bool(last) and Path(last).is_file() and not s.has_image)

        self.recent.clear()
        items = [p for p in s.settings.get("recent_exports", []) if Path(p).exists()][:4]
        if not items:
            it = QListWidgetItem("No exports yet — saved images and reports will appear here.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent.addItem(it)
        for p in items:
            it = QListWidgetItem(Path(p).name)
            it.setData(Qt.ItemDataRole.UserRole, p)
            it.setToolTip(p)
            self.recent.addItem(it)

    def reopen_last(self) -> None:
        last = self.state.settings.get("last_image")
        if last:
            self.window().open_image_path(last)

    def open_results_folder(self) -> None:
        d = ensure_dir(self.state.settings.get("export_dir"))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _open_recent(self, item: QListWidgetItem) -> None:
        p = item.data(Qt.ItemDataRole.UserRole)
        if p:
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))
