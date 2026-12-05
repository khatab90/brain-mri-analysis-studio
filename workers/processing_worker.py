"""Generic QRunnable worker so heavy work never runs on the GUI thread."""
from __future__ import annotations

import time
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

_ACTIVE: set["Worker"] = set()   # keep Python references alive until finished


class WorkerSignals(QObject):
    finished = Signal(object, float)     # result, elapsed ms
    failed = Signal(str, str)            # message, traceback


class Worker(QRunnable):
    def __init__(self, fn: Callable[..., Any], *args, **kwargs) -> None:
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = WorkerSignals()
        self.setAutoDelete(False)

    def run(self) -> None:  # executed in a pool thread
        t0 = time.perf_counter()
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # report every failure to the GUI — no silent errors
            self.signals.failed.emit(str(exc) or exc.__class__.__name__, traceback.format_exc())
        else:
            self.signals.finished.emit(result, (time.perf_counter() - t0) * 1000)
        finally:
            _ACTIVE.discard(self)


def run_async(fn: Callable[..., Any], *args, on_done: Callable[[Any, float], None] | None = None,
              on_error: Callable[[str, str], None] | None = None, pool: QThreadPool | None = None,
              **kwargs) -> Worker:
    w = Worker(fn, *args, **kwargs)
    if on_done:
        w.signals.finished.connect(on_done)
    if on_error:
        w.signals.failed.connect(on_error)
    _ACTIVE.add(w)
    (pool or QThreadPool.globalInstance()).start(w)
    return w


_processing_pool: QThreadPool | None = None


def processing_pool() -> QThreadPool:
    global _processing_pool
    if _processing_pool is None:
        _processing_pool = QThreadPool()
        _processing_pool.setMaxThreadCount(2)
    return _processing_pool
