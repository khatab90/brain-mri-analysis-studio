"""Path helpers that work both from source and inside a PyInstaller bundle."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "BrainMRIAnalysisStudio"
APP_DISPLAY_NAME = "Brain MRI Analysis Studio"
APP_VERSION = "2.0.0"
MODEL_FILENAME = "convnextv2_brain_tumor_fp16.pt"
MODEL_SOURCE = "ConvNeXt V2 Tiny fine-tuned by the project owner (Google Colab, 3 Kaggle datasets)"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_dir() -> Path:
    """Folder that holds bundled read-only resources (assets, bundled models)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def app_dir() -> Path:
    """Folder that contains the executable (or the project root from source)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def asset_path(*parts: str) -> Path:
    return resource_dir().joinpath("assets", *parts)


def user_data_dir() -> Path:
    """Per-user writable folder for settings."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path = base / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_export_dir() -> Path:
    docs = Path.home() / "Documents"
    base = docs if docs.exists() else Path.home()
    return base / APP_NAME / "outputs"


def candidate_model_paths(custom_dir: str | None = None) -> list[Path]:
    """Ordered list of locations where the weights file is searched for."""
    paths: list[Path] = []
    if custom_dir:
        p = Path(custom_dir)
        paths.append(p if p.suffix.lower() in (".pt", ".pth") else p / MODEL_FILENAME)
    paths.append(app_dir() / "models" / MODEL_FILENAME)
    paths.append(resource_dir() / "models" / MODEL_FILENAME)
    # de-duplicate while preserving order
    seen, unique = set(), []
    for p in paths:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique
