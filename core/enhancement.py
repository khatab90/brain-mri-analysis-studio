"""Stage 3 — Image enhancement: global histogram equalization and CLAHE."""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import to_gray


def _gray_with_note(img: np.ndarray) -> tuple[np.ndarray, list[str]]:
    if img.ndim == 3:
        return to_gray(img), ["Colour input converted to grayscale (BT.601) — enhancement acts on intensity."]
    return img, []


def _contrast_stats(before: np.ndarray, after: np.ndarray) -> dict:
    return {
        "Std. dev. (contrast) before": f"{before.std():.2f}",
        "Std. dev. (contrast) after": f"{after.std():.2f}",
        "Range before": f"{int(before.min())} – {int(before.max())}",
        "Range after": f"{int(after.min())} – {int(after.max())}",
    }


def histogram_equalization(img: np.ndarray) -> OpResult:
    gray, notes = _gray_with_note(img)
    out = cv2.equalizeHist(gray)
    return OpResult(out, info=_contrast_stats(gray, out), notes=notes,
                    extra={"histogram_input": gray})


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> OpResult:
    gray, notes = _gray_with_note(img)
    tile_grid = max(1, int(tile_grid))
    engine = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid, tile_grid))
    out = engine.apply(gray)
    info = {"Clip limit": f"{float(clip_limit):.1f}", "Tile grid": f"{tile_grid} × {tile_grid}"}
    info.update(_contrast_stats(gray, out))
    return OpResult(out, info=info, notes=notes, extra={"histogram_input": gray})
