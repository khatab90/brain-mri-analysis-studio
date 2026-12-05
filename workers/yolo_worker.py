"""Workers for YOLO model loading and inference (serialized on a single thread)."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QThreadPool

from core.segmentation import ModelManager
from workers.processing_worker import Worker, run_async

_yolo_pool: QThreadPool | None = None


def yolo_pool() -> QThreadPool:
    """One thread: model loading and inference must never run concurrently."""
    global _yolo_pool
    if _yolo_pool is None:
        _yolo_pool = QThreadPool()
        _yolo_pool.setMaxThreadCount(1)
        _yolo_pool.setExpiryTimeout(-1)
    return _yolo_pool


def load_model_async(manager: ModelManager, custom_dir: str | None, device: str,
                     on_done: Callable[[Any, float], None], on_error: Callable[[str, str], None]) -> Worker:
    return run_async(manager.load, custom_dir, device, on_done=on_done, on_error=on_error, pool=yolo_pool())


def predict_async(manager: ModelManager, image: np.ndarray, conf: float, iou: float, imgsz: int,
                  on_done: Callable[[Any, float], None], on_error: Callable[[str, str], None]) -> Worker:
    return run_async(manager.predict, image, conf, iou, imgsz, on_done=on_done, on_error=on_error,
                     pool=yolo_pool())
