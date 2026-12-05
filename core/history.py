"""Processing history: every executed operation is recorded and never overwritten."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class HistoryEntry:
    index: int
    op_id: str
    op_name: str
    stage: str
    params: dict[str, Any]
    input_ref: int                 # -1 = original image, otherwise history index
    output: np.ndarray | None
    exec_ms: float
    status: str                    # "success" | "error"
    message: str = ""
    info: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    timestamp: _dt.datetime = field(default_factory=_dt.datetime.now)

    @property
    def label(self) -> str:
        return f"#{self.index + 1} {self.op_name}"

    def params_text(self) -> str:
        if not self.params:
            return "—"
        return ", ".join(f"{k}={v}" for k, v in self.params.items())


class ProcessingHistory:
    def __init__(self) -> None:
        self.entries: list[HistoryEntry] = []
        self.current: int = -1     # -1 → working image is the original

    def clear(self) -> None:
        self.entries.clear()
        self.current = -1

    def add(self, entry: HistoryEntry, make_current: bool = True) -> HistoryEntry:
        entry.index = len(self.entries)
        if entry.output is not None:
            entry.output.flags.writeable = False
        self.entries.append(entry)
        if make_current and entry.status == "success":
            self.current = entry.index
        return entry

    def select(self, index: int) -> None:
        if index == -1 or (0 <= index < len(self.entries) and self.entries[index].status == "success"):
            self.current = index

    def reset(self) -> None:
        self.current = -1

    def current_entry(self) -> HistoryEntry | None:
        return self.entries[self.current] if self.current >= 0 else None

    def successful(self) -> list[HistoryEntry]:
        return [e for e in self.entries if e.status == "success"]

    def latest_for_stage(self, stage: str) -> HistoryEntry | None:
        for e in reversed(self.entries):
            if e.stage == stage and e.status == "success":
                return e
        return None

    def completed_stages(self) -> set[str]:
        return {e.stage for e in self.entries if e.status == "success"}
