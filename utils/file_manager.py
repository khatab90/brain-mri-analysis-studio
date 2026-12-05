"""File I/O that is safe for non-ASCII Windows paths (e.g. Arabic user names).

cv2.imread / cv2.imwrite cannot open Unicode paths on Windows, so all I/O goes
through np.fromfile / cv2.imdecode and cv2.imencode / ndarray.tofile.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import cv2
import numpy as np

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_stem(name: str) -> str:
    stem = _SAFE.sub("_", Path(name).stem).strip("_")
    return stem or "image"


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def read_image_unicode(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def save_image(path: str | Path, img: np.ndarray) -> Path:
    """Save an image; format chosen from the extension (default PNG)."""
    p = Path(path)
    ext = p.suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        ext = ".png"
        p = p.with_suffix(ext)
    ensure_dir(p.parent)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"OpenCV could not encode image as {ext}.")
    buf.tofile(str(p))
    return p


def unique_path(directory: str | Path, stem: str, ext: str = ".png") -> Path:
    directory = ensure_dir(directory)
    candidate = directory / f"{stem}{ext}"
    i = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{i}{ext}"
        i += 1
    return candidate
