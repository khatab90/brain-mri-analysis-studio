"""Stage 5 — Edge detection: Sobel gradients and Canny."""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import to_gray


def _gray(img: np.ndarray, notes: list[str]) -> np.ndarray:
    if img.ndim == 3:
        notes.append("Colour input converted to grayscale before edge detection.")
        return to_gray(img)
    return img


def sobel(img: np.ndarray, direction: str = "Combined (magnitude)", kernel_size: int = 3) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    k = int(kernel_size) if int(kernel_size) in (1, 3, 5, 7) else 3
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    if direction.startswith("Horizontal"):
        g = np.abs(gx)
    elif direction.startswith("Vertical"):
        g = np.abs(gy)
    else:
        g = np.sqrt(gx ** 2 + gy ** 2)
    gmax = float(g.max())
    out = np.zeros_like(gray) if gmax == 0 else np.round(g / gmax * 255).astype(np.uint8)
    notes.append("Gradient magnitude linearly scaled to 0–255 for display (divided by its maximum).")
    return OpResult(out, info={
        "Direction": direction,
        "Kernel": f"{k} × {k}",
        "Max raw gradient": f"{gmax:.1f}",
        "Mean raw gradient": f"{float(g.mean()):.2f}",
    }, notes=notes)


def canny(img: np.ndarray, lower: int = 50, upper: int = 150, aperture: int = 3,
          l2_gradient: bool = False) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    lower, upper = int(lower), int(upper)
    if lower > upper:
        lower, upper = upper, lower
        notes.append("Lower threshold was above the upper threshold — values swapped.")
    ap = int(aperture) if int(aperture) in (3, 5, 7) else 3
    out = cv2.Canny(gray, lower, upper, apertureSize=ap, L2gradient=bool(l2_gradient))
    edge_px = int(np.count_nonzero(out))
    return OpResult(out, info={
        "Thresholds (low / high)": f"{lower} / {upper}",
        "Aperture": ap,
        "Gradient norm": "L2" if l2_gradient else "L1",
        "Edge pixels": f"{edge_px} ({100 * edge_px / out.size:.2f} %)",
    }, notes=notes)
