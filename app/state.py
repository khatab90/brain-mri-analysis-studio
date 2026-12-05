"""Central session state shared by all pages (single source of truth)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from app.settings import AppSettings
from core.history import HistoryEntry, ProcessingHistory
from core.image_loader import LoadedImage, load_image
from core.segmentation import ModelManager, ModelState, SegmentationResult


@dataclass
class SegmentationRun:
    result: SegmentationResult          # raw inference (at inference confidence)
    source_label: str                   # which image was given to the model
    source_image: np.ndarray            # that image (for overlay rendering)


class AppState(QObject):
    image_loaded = Signal()
    history_changed = Signal()
    working_changed = Signal()
    segmentation_changed = Signal()
    stats_changed = Signal()
    model_changed = Signal()
    settings_changed = Signal(str)
    status_message = Signal(str, int)

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.settings = settings
        self.image: LoadedImage | None = None
        self.history = ProcessingHistory()
        self.model = ModelManager()
        self.segmentation: SegmentationRun | None = None
        self.display_conf: float = float(settings.get("yolo_confidence"))
        self.ground_truth: np.ndarray | None = None
        self.ground_truth_name: str = ""
        self.evaluation: dict[str, str] | None = None   # only set when a ground-truth mask was used
        self.evaluation_note: str = ""
        # session statistics (real counters, start at zero each session)
        self.images_loaded = 0
        self.operations_run = 0
        self.segmentations_run = 0

    # ---------- image ----------
    def open_image(self, path: str) -> LoadedImage:
        img = load_image(path)            # raises ImageValidationError with a clear message
        self.image = img
        self.history.clear()
        self.segmentation = None
        self.ground_truth = None
        self.ground_truth_name = ""
        self.evaluation = None
        self.evaluation_note = ""
        self.images_loaded += 1
        self.settings.set("last_image", str(img.path))
        self.image_loaded.emit()
        self.history_changed.emit()
        self.working_changed.emit()
        self.segmentation_changed.emit()
        self.stats_changed.emit()
        return img

    @property
    def has_image(self) -> bool:
        return self.image is not None

    @property
    def original(self) -> np.ndarray | None:
        return self.image.array if self.image else None

    def working_image(self) -> np.ndarray | None:
        e = self.history.current_entry()
        return e.output if e is not None else self.original

    def working_label(self) -> str:
        e = self.history.current_entry()
        return e.label if e is not None else "Original image"

    # ---------- history ----------
    def add_history(self, entry: HistoryEntry) -> HistoryEntry:
        self.history.add(entry)
        if entry.status == "success":
            self.operations_run += 1
        self.history_changed.emit()
        self.working_changed.emit()
        self.stats_changed.emit()
        return entry

    def select_history(self, index: int) -> None:
        self.history.select(index)
        self.history_changed.emit()
        self.working_changed.emit()

    def reset_to_original(self) -> None:
        self.history.reset()
        self.history_changed.emit()
        self.working_changed.emit()

    # ---------- segmentation ----------
    def set_segmentation(self, run: SegmentationRun) -> None:
        self.segmentation = run
        self.segmentations_run += 1
        self.evaluation = None   # a new prediction invalidates a previous evaluation
        self.evaluation_note = ""
        self.segmentation_changed.emit()
        self.stats_changed.emit()

    def displayed_segmentation(self) -> SegmentationResult | None:
        if not self.segmentation:
            return None
        r = self.segmentation.result
        return r.filtered(self.display_conf) if self.display_conf > r.conf_threshold else r

    def model_state(self) -> ModelState:
        return self.model.state

    # ---------- named results for comparison / report ----------
    def stage_results(self) -> list[tuple[str, str, np.ndarray]]:
        """(label, kind, image) — kind is 'original', 'dip' or 'ai'."""
        out: list[tuple[str, str, np.ndarray]] = []
        if self.original is None:
            return out
        out.append(("Original MRI", "original", self.original))
        names = [("preprocessing", "Preprocessed"), ("enhancement", "Enhanced"), ("noise", "Filtered"),
                 ("edges", "Edge map"), ("threshold", "Thresholded"), ("morphology", "Morphological result"),
                 ("components", "Connected components")]
        for stage, label in names:
            e = self.history.latest_for_stage(stage)
            if e is not None and e.output is not None:
                out.append((f"{label} — {e.op_name}", "dip", e.output))
        seg = self.displayed_segmentation()
        if seg is not None and self.segmentation is not None:
            from core.segmentation import binary_mask_image, render_overlay
            opacity = float(self.settings.get("mask_opacity"))
            out.append(("YOLO11 predicted mask (AI)", "ai", binary_mask_image(seg)))
            out.append(("YOLO11 overlay (AI)", "ai", render_overlay(self.segmentation.source_image, seg, opacity)))
        return out

    def all_history_results(self) -> list[tuple[str, str, np.ndarray]]:
        res: list[tuple[str, str, Any]] = []
        for e in self.history.successful():
            res.append((e.label, "dip", e.output))
        return res
