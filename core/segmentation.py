"""YOLO11 segmentation: model management, inference and mask rendering.

Rules:
* the pretrained weights are only loaded, never trained or modified;
* nothing is downloaded automatically;
* class names are read from the checkpoint, not hard-coded;
* when the model returns no detection, no mask is produced.
"""
from __future__ import annotations

import importlib.util
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.image_conversion import to_bgr
from utils.paths import MODEL_FILENAME, MODEL_REPO_URL, candidate_model_paths

os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")

DEFAULT_IMGSZ = 256      # training resolution documented on the model card
MASK_COLORS_BGR = [(246, 130, 59), (238, 211, 34), (94, 197, 34), (11, 158, 245), (68, 68, 239),
                   (247, 85, 168), (166, 184, 20)]


class ModelState(str, Enum):
    NOT_CHECKED = "Not checked"
    MISSING_WEIGHTS = "Weights missing"
    MISSING_LIBRARIES = "Libraries missing"
    LOADING = "Loading…"
    READY = "Ready"
    ERROR = "Error"


@dataclass
class ModelInfo:
    weights_path: Path | None = None
    weights_size: int = 0
    task: str = ""
    class_names: dict[int, str] = field(default_factory=dict)
    device: str = ""
    device_name: str = ""
    torch_version: str = ""
    ultralytics_version: str = ""
    cuda_available: bool = False
    load_ms: float = 0.0
    architecture: str = "YOLO11m-seg"

    def as_dict(self) -> dict[str, str]:
        return {
            "Model": f"Brain Scan AI – {self.architecture}",
            "Weights file": str(self.weights_path) if self.weights_path else "—",
            "Weights size": f"{self.weights_size / 1e6:.1f} MB" if self.weights_size else "—",
            "Task": self.task or "—",
            "Classes": ", ".join(f"{k}: {v}" for k, v in self.class_names.items()) or "—",
            "Inference device": self.device_name or self.device or "—",
            "CUDA available": "Yes" if self.cuda_available else "No",
            "PyTorch": self.torch_version or "—",
            "Ultralytics": self.ultralytics_version or "—",
            "Load time (incl. warm-up)": f"{self.load_ms:.0f} ms" if self.load_ms else "—",
            "Source": MODEL_REPO_URL,
        }


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]       # x1, y1, x2, y2 in original pixels
    mask: np.ndarray                             # bool (H, W) at original resolution

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass
class SegmentationResult:
    detections: list[Detection]
    image_shape: tuple[int, int]
    inference_ms: float
    speed: dict[str, float]
    device: str
    conf_threshold: float
    iou_threshold: float
    imgsz: int

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def has_mask(self) -> bool:
        return self.count > 0 and bool(self.union_mask().any())

    def union_mask(self) -> np.ndarray:
        m = np.zeros(self.image_shape, bool)
        for d in self.detections:
            m |= d.mask
        return m

    def max_confidence(self) -> float | None:
        return max((d.confidence for d in self.detections), default=None)

    def filtered(self, conf: float) -> "SegmentationResult":
        """Same inference, display filtered at a higher confidence (no re-run needed)."""
        return SegmentationResult([d for d in self.detections if d.confidence >= conf], self.image_shape,
                                  self.inference_ms, self.speed, self.device, conf, self.iou_threshold,
                                  self.imgsz)


def color_for(i: int) -> tuple[int, int, int]:
    return MASK_COLORS_BGR[i % len(MASK_COLORS_BGR)]


def binary_mask_image(result: SegmentationResult) -> np.ndarray:
    return result.union_mask().astype(np.uint8) * 255


def colored_mask(result: SegmentationResult) -> np.ndarray:
    out = np.zeros((*result.image_shape, 3), np.uint8)
    for i, d in enumerate(result.detections):
        out[d.mask] = color_for(i)
    return out


def render_overlay(image: np.ndarray, result: SegmentationResult, opacity: float = 0.45,
                   draw_contours: bool = True, draw_labels: bool = True) -> np.ndarray:
    base = to_bgr(image).copy()
    if result.count == 0:
        return base
    opacity = float(np.clip(opacity, 0.0, 1.0))
    color_layer = base.copy()
    for i, d in enumerate(result.detections):
        color_layer[d.mask] = color_for(i)
    union = result.union_mask()
    blended = cv2.addWeighted(base, 1 - opacity, color_layer, opacity, 0)
    base[union] = blended[union]
    h, w = image.shape[:2]
    thick = max(1, round(min(h, w) / 300))
    scale = max(0.4, min(h, w) / 600)
    for i, d in enumerate(result.detections):
        c = color_for(i)
        if draw_contours:
            contours, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(base, contours, -1, c, thick, cv2.LINE_AA)
        if draw_labels:
            x1, y1 = int(d.box[0]), int(d.box[1])
            text = f"{d.class_name} {d.confidence:.2f}"
            (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            y_top = max(0, y1 - th - bl - 4)
            cv2.rectangle(base, (x1, y_top), (x1 + tw + 6, y_top + th + bl + 4), c, -1)
            cv2.putText(base, text, (x1 + 3, y_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (255, 255, 255), thick, cv2.LINE_AA)
    return base


def check_libraries() -> tuple[bool, str]:
    missing = [m for m in ("torch", "ultralytics") if importlib.util.find_spec(m) is None]
    if missing:
        return False, f"Missing Python packages: {', '.join(missing)}. Install them with requirements.txt."
    return True, "PyTorch and Ultralytics are available."


def setup_instructions() -> str:
    paths = "\n".join(f"  • {p}" for p in candidate_model_paths()[:2])
    return (
        f"The pretrained weights file '{MODEL_FILENAME}' was not found.\n\n"
        f"1. Download it once from:\n   {MODEL_REPO_URL}\n   (Files and versions → {MODEL_FILENAME})\n"
        f"2. Place it in the 'models' folder next to the application:\n{paths}\n"
        f"   or choose its folder in Settings → Model directory.\n"
        f"3. Restart the application or press “Reload model”.\n\n"
        "The application never downloads the model automatically and works offline afterwards."
    )


class ModelManager:
    """Owns the YOLO model. load() and predict() are blocking — call them from a worker thread."""

    def __init__(self) -> None:
        self.state = ModelState.NOT_CHECKED
        self.message = ""
        self.info = ModelInfo()
        self._model: Any = None

    # ---------- discovery ----------
    def locate(self, custom_dir: str | None = None) -> Path | None:
        for p in candidate_model_paths(custom_dir):
            if p.is_file():
                return p
        return None

    def quick_check(self, custom_dir: str | None = None) -> ModelState:
        """Fast, import-free check used at startup before the real load."""
        path = self.locate(custom_dir)
        if path is None:
            self.state, self.message = ModelState.MISSING_WEIGHTS, setup_instructions()
            self.info = ModelInfo()
            return self.state
        ok, msg = check_libraries()
        if not ok:
            self.state, self.message = ModelState.MISSING_LIBRARIES, msg
            return self.state
        self.info.weights_path, self.info.weights_size = path, path.stat().st_size
        self.state, self.message = ModelState.NOT_CHECKED, "Weights found. Model not loaded yet."
        return self.state

    @property
    def ready(self) -> bool:
        return self.state == ModelState.READY and self._model is not None

    # ---------- loading ----------
    def load(self, custom_dir: str | None = None, device_pref: str = "auto",
             weights_path: str | Path | None = None) -> ModelInfo:
        self._model = None
        path = Path(weights_path) if weights_path else self.locate(custom_dir)
        if path is None or not path.is_file():
            self.state, self.message = ModelState.MISSING_WEIGHTS, setup_instructions()
            raise FileNotFoundError(self.message)
        ok, msg = check_libraries()
        if not ok:
            self.state, self.message = ModelState.MISSING_LIBRARIES, msg
            raise ImportError(msg)
        self.state = ModelState.LOADING
        t0 = time.perf_counter()
        try:
            import torch
            import ultralytics
            from ultralytics import YOLO

            cuda = bool(torch.cuda.is_available())
            if device_pref == "cpu" or not cuda:
                device, device_name = "cpu", "CPU"
            else:
                device, device_name = "cuda:0", f"GPU – {torch.cuda.get_device_name(0)}"
            model = YOLO(str(path), task="segment")
            task = getattr(model, "task", "")
            if task != "segment":
                raise ValueError(f"The checkpoint is a '{task}' model, not a segmentation model.")
            names = getattr(model, "names", {}) or {}
            if isinstance(names, list):
                names = dict(enumerate(names))
            # warm-up pass on a blank image so the first reported inference time is representative
            model.predict(source=np.zeros((DEFAULT_IMGSZ, DEFAULT_IMGSZ, 3), np.uint8), imgsz=DEFAULT_IMGSZ,
                          device=device, verbose=False)
            self._model = model
            self.info = ModelInfo(
                weights_path=path, weights_size=path.stat().st_size, task=task,
                class_names={int(k): str(v) for k, v in names.items()}, device=device,
                device_name=device_name, torch_version=torch.__version__,
                ultralytics_version=ultralytics.__version__, cuda_available=cuda,
                load_ms=(time.perf_counter() - t0) * 1000,
            )
            self.state, self.message = ModelState.READY, f"Model loaded on {device_name}."
            return self.info
        except Exception as exc:
            self._model = None
            self.state, self.message = ModelState.ERROR, f"Model could not be loaded: {exc}"
            raise

    # ---------- inference ----------
    def predict(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.7,
                imgsz: int = DEFAULT_IMGSZ) -> SegmentationResult:
        if not self.ready:
            raise RuntimeError("The model is not loaded.")
        bgr = np.ascontiguousarray(to_bgr(image))  # grayscale replicated to 3 channels (values unchanged)
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        results = self._model.predict(source=bgr, conf=float(conf), iou=float(iou), imgsz=int(imgsz),
                                      device=self.info.device, retina_masks=True, verbose=False)
        total_ms = (time.perf_counter() - t0) * 1000
        r = results[0]
        speed = {k: float(v) for k, v in (getattr(r, "speed", {}) or {}).items()}
        detections: list[Detection] = []
        if r.boxes is not None and len(r.boxes) > 0 and r.masks is not None:
            masks = r.masks.data.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            boxes = r.boxes.xyxy.cpu().numpy()
            for m, c, k, b in zip(masks, confs, classes, boxes):
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                mask = m > 0.5
                if not mask.any():
                    continue
                detections.append(Detection(int(k), self.info.class_names.get(int(k), str(k)), float(c),
                                            tuple(float(v) for v in b), mask))
        detections.sort(key=lambda d: -d.confidence)
        return SegmentationResult(detections, (h, w), total_ms, speed, self.info.device_name or self.info.device,
                                  float(conf), float(iou), int(imgsz))
