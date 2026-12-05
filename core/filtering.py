"""Stage 4 — Noise reduction: Gaussian, median and bilateral filters."""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.validators import odd


def _diff_stats(before: np.ndarray, after: np.ndarray) -> dict:
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16))
    lap_before = cv2.Laplacian(before, cv2.CV_64F).var()
    lap_after = cv2.Laplacian(after, cv2.CV_64F).var()
    return {
        "Mean absolute change": f"{diff.mean():.2f}",
        "Max absolute change": int(diff.max()),
        "Laplacian variance (detail) before": f"{lap_before:.1f}",
        "Laplacian variance (detail) after": f"{lap_after:.1f}",
    }


def gaussian(img: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> OpResult:
    notes = []
    k = odd(kernel_size, 1)
    if k != int(kernel_size):
        notes.append(f"Kernel size must be odd — {kernel_size} rounded to {k}.")
    out = cv2.GaussianBlur(img, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))
    info = {"Kernel": f"{k} × {k}", "σ": f"{float(sigma):.2f}"}
    info.update(_diff_stats(img, out))
    return OpResult(out, info=info, notes=notes)


def median(img: np.ndarray, kernel_size: int = 5) -> OpResult:
    notes = []
    k = odd(kernel_size, 3)
    if k != int(kernel_size):
        notes.append(f"Kernel size must be odd and ≥ 3 — {kernel_size} changed to {k}.")
    out = cv2.medianBlur(img, k)
    info = {"Kernel": f"{k} × {k}"}
    info.update(_diff_stats(img, out))
    return OpResult(out, info=info, notes=notes)


def bilateral(img: np.ndarray, diameter: int = 9, sigma_color: float = 75.0,
              sigma_space: float = 75.0) -> OpResult:
    d = max(1, int(diameter))
    out = cv2.bilateralFilter(img, d, float(sigma_color), float(sigma_space))
    info = {"Diameter": d, "σ colour": f"{float(sigma_color):.1f}", "σ space": f"{float(sigma_space):.1f}"}
    info.update(_diff_stats(img, out))
    return OpResult(out, info=info)
