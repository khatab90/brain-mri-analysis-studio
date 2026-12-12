"""Local JSON settings store (per user, offline)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.paths import default_export_dir, user_data_dir

DEFAULTS: dict[str, Any] = {
    "theme": "Dark Medical Studio",
    "display_mode": "Side by side",          # kept for compatibility (no longer shown in Settings)
    "gradcam": True,                          # explain predictions with Grad-CAM
    "cam_opacity": 0.45,
    "cam_outline": False,                     # outline the high-attention area
    "cam_level": 0.5,
    "device": "auto",                         # auto | cpu
    "model_dir": "",                          # a .pt file or a folder containing it
    "export_dir": str(default_export_dir()),
    "live_preview": True,
    "show_education": True,
    "last_image": "",
    "recent_exports": [],
}


class AppSettings:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (user_data_dir() / "settings.json")
        self._data: dict[str, Any] = dict(DEFAULTS)
        self.session_exports = 0          # files exported since the application started
        self.load()

    def load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._data.update({k: v for k, v in data.items() if k in DEFAULTS})
        except (OSError, ValueError):
            pass  # corrupted settings → defaults

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any, save: bool = True) -> None:
        self._data[key] = value
        if save:
            self.save()

    def add_recent_export(self, path: str) -> None:
        self.session_exports += 1
        items = [p for p in self.get("recent_exports", []) if p != path]
        items.insert(0, path)
        self.set("recent_exports", items[:12])

    def reset(self) -> None:
        self._data = dict(DEFAULTS)
        self.save()
