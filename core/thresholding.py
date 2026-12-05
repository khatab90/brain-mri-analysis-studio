"""Stage 6 — Thresholding: manual binary and Otsu's automatic threshold."""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import to_gray


def _gray(img: np.ndarray, notes: list[str]) -> np.ndarray:
    if img.ndim == 3:
        notes.append("Colour input converted to grayscale before thresholding.")
        return to_gray(img)
    return img


def _fg_info(out: np.ndarray) -> dict:
    fg = int(np.count_nonzero(out))
    return {"Foreground pixels": f"{fg} ({100 * fg / out.size:.2f} %)"}


def binary_threshold(img: np.ndarray, threshold: int = 127, invert: bool = False) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    t, out = cv2.threshold(gray, int(threshold), 255, mode)
    info = {"Threshold T": int(t), "Rule": "I ≤ T → 255" if invert else "I > T → 255"}
    info.update(_fg_info(out))
    return OpResult(out, info=info, notes=notes, extra={"threshold": int(t), "histogram_input": gray})


def otsu_threshold(img: np.ndarray, invert: bool = False) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    mode = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
    t, out = cv2.threshold(gray, 0, 255, mode)
    # between-class variance at the selected threshold (for teaching)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    k = int(t)
    w0, w1 = p[: k + 1].sum(), p[k + 1:].sum()
    levels = np.arange(256)
    mu0 = (levels[: k + 1] * p[: k + 1]).sum() / w0 if w0 > 0 else 0.0
    mu1 = (levels[k + 1:] * p[k + 1:]).sum() / w1 if w1 > 0 else 0.0
    sigma_b = w0 * w1 * (mu0 - mu1) ** 2
    info = {
        "Otsu threshold T*": int(t),
        "Class weights ω₀ / ω₁": f"{w0:.3f} / {w1:.3f}",
        "Class means μ₀ / μ₁": f"{mu0:.1f} / {mu1:.1f}",
        "Between-class variance σ²_B": f"{sigma_b:.1f}",
    }
    info.update(_fg_info(out))
    return OpResult(out, info=info, notes=notes, extra={"threshold": int(t), "histogram_input": gray})
