"""Image type / channel conversion helpers (Qt imported lazily)."""
from __future__ import annotations

import cv2
import numpy as np


def channels(img: np.ndarray) -> int:
    return 1 if img.ndim == 2 else img.shape[2]


def is_gray_content(img: np.ndarray) -> bool:
    """True if the image is single-channel or a 3-channel image whose channels are identical."""
    if img.ndim == 2:
        return True
    if img.shape[2] == 1:
        return True
    if img.shape[2] >= 3:
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        return bool(np.array_equal(b, g) and np.array_equal(g, r))
    return False


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert to single-channel uint8 grayscale (ITU-R BT.601 weights, as used by OpenCV)."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[..., 0]
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if is_gray_content(img):
        return img[..., 0].copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Return a 3-channel BGR uint8 image (grayscale values are replicated, not altered)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 1:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def to_uint8(img: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Convert any numeric image to uint8. Returns (image, note-or-None)."""
    if img.dtype == np.uint8:
        return img, None
    if img.dtype == np.bool_:
        return img.astype(np.uint8) * 255, "Boolean image mapped to {0, 255}."
    data = img.astype(np.float64)
    lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
    if hi <= lo:
        return np.zeros(img.shape, np.uint8), f"Constant {img.dtype} image mapped to 0."
    out = ((data - lo) / (hi - lo) * 255.0).round().clip(0, 255).astype(np.uint8)
    return out, f"{img.dtype} data (range {lo:g}–{hi:g}) linearly rescaled to 0–255 for display/processing."


def describe_channels(img: np.ndarray) -> str:
    if img.ndim == 2 or img.shape[2] == 1:
        return "Grayscale (1 channel)"
    if img.shape[2] == 4:
        return "BGRA (4 channels)"
    if is_gray_content(img):
        return "RGB (3 channels, identical — grayscale content)"
    return "RGB colour (3 channels)"


def numpy_to_qimage(img: np.ndarray):
    """Convert a uint8 NumPy image (gray, BGR or BGRA) to a deep-copied QImage."""
    from PySide6.QtGui import QImage

    if img.dtype != np.uint8:
        img, _ = to_uint8(img)
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        q = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_Grayscale8)
    elif img.shape[2] == 3:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        q = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
        return q.copy()
    elif img.shape[2] == 4:
        rgba = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
        q = QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888)
        return q.copy()
    else:
        q = QImage(img[..., 0].copy().data, w, h, w, QImage.Format.Format_Grayscale8)
    return q.copy()
