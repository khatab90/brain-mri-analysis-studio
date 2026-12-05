"""Stage 7 — Morphological operations."""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import to_gray
from utils.validators import is_binary

KERNEL_SHAPES = {
    "Rectangle": cv2.MORPH_RECT,
    "Ellipse": cv2.MORPH_ELLIPSE,
    "Cross": cv2.MORPH_CROSS,
}
OPERATIONS = {
    "erosion": cv2.MORPH_ERODE,
    "dilation": cv2.MORPH_DILATE,
    "opening": cv2.MORPH_OPEN,
    "closing": cv2.MORPH_CLOSE,
}


def morphology(img: np.ndarray, operation: str, kernel_shape: str = "Ellipse",
               kernel_size: int = 5, iterations: int = 1) -> OpResult:
    notes: list[str] = []
    if img.ndim == 3:
        img = to_gray(img)
        notes.append("Colour input converted to grayscale.")
    binary = is_binary(img)
    if not binary:
        notes.append("Input is not binary — grayscale morphology applied (min/max filters). "
                     "Apply a threshold first for binary morphology.")
    k = max(1, int(kernel_size))
    kernel = cv2.getStructuringElement(KERNEL_SHAPES.get(kernel_shape, cv2.MORPH_ELLIPSE), (k, k))
    out = cv2.morphologyEx(img, OPERATIONS[operation], kernel, iterations=max(1, int(iterations)))
    info = {
        "Operation": operation.capitalize(),
        "Structuring element": f"{kernel_shape} {k} × {k}",
        "Iterations": int(iterations),
        "Mode": "Binary" if binary else "Grayscale",
    }
    if binary:
        b, a = int(np.count_nonzero(img)), int(np.count_nonzero(out))
        info["Foreground before → after"] = f"{b} → {a} px ({a - b:+d})"
    return OpResult(out, info=info, notes=notes)


def erosion(img, kernel_shape="Ellipse", kernel_size=5, iterations=1):
    return morphology(img, "erosion", kernel_shape, kernel_size, iterations)


def dilation(img, kernel_shape="Ellipse", kernel_size=5, iterations=1):
    return morphology(img, "dilation", kernel_shape, kernel_size, iterations)


def opening(img, kernel_shape="Ellipse", kernel_size=5, iterations=1):
    return morphology(img, "opening", kernel_shape, kernel_size, iterations)


def closing(img, kernel_shape="Ellipse", kernel_size=5, iterations=1):
    return morphology(img, "closing", kernel_shape, kernel_size, iterations)
