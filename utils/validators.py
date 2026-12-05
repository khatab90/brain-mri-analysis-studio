"""Input validation helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
FILE_DIALOG_FILTER = "MRI images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)"


class ImageValidationError(ValueError):
    """Raised when an image cannot be used."""


def is_supported_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def validate_image_array(img: np.ndarray | None) -> np.ndarray:
    if img is None:
        raise ImageValidationError("No image data.")
    if not isinstance(img, np.ndarray):
        raise ImageValidationError("Image data is not a NumPy array.")
    if img.size == 0:
        raise ImageValidationError("Image is empty.")
    if img.ndim not in (2, 3):
        raise ImageValidationError(f"Unsupported image shape {img.shape}.")
    if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
        raise ImageValidationError(f"Unsupported channel count {img.shape[2]}.")
    return img


def is_binary(img: np.ndarray) -> bool:
    """True when a single-channel image holds at most two values, one of them 0."""
    if img.ndim == 3:
        return False
    vals = np.unique(img)
    return len(vals) <= 2 and (0 in vals or len(vals) == 1)


def odd(value: int, minimum: int = 1) -> int:
    value = max(int(value), minimum)
    return value if value % 2 == 1 else value + 1
