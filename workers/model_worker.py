"""Workers for classifier loading and inference (serialized on a single thread)."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QThreadPool

from core.classification import ModelManager
from workers.processing_worker import Worker, run_async

_model_pool: QThreadPool | None = None


def model_pool() -> QThreadPool:
    """One thread: model loading and inference must never run concurrently."""
    global _model_pool
    if _model_pool is None:
        _model_pool = QThreadPool()
        _model_pool.setMaxThreadCount(1)
        _model_pool.setExpiryTimeout(-1)
    return _model_pool


def load_model_async(manager: ModelManager, custom: str | None, device: str,
                     on_done: Callable[[Any, float], None], on_error: Callable[[str, str], None]) -> Worker:
    return run_async(manager.load, custom, device, on_done=on_done, on_error=on_error, pool=model_pool())


def classify_async(manager: ModelManager, image: np.ndarray, with_cam: bool,
                   on_done: Callable[[Any, float], None], on_error: Callable[[str, str], None]) -> Worker:
    return run_async(manager.predict, image, with_cam, on_done=on_done, on_error=on_error, pool=model_pool())
