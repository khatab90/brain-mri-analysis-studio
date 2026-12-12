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


def histogram_equalization(img: np.ndarray, brain_only: bool = False) -> OpResult:
    gray, notes = _gray_with_note(img)
    if brain_only:
        from core.brain import auto_mask, masked_equalize
        m = auto_mask(gray)
        out = masked_equalize(gray, m)
        notes.append(f"Equalized inside the brain region only ({100 * m.mean():.1f} % of the image); the black "
                     "background no longer dominates the histogram.")
    else:
        out = cv2.equalizeHist(gray)
    return OpResult(out, info=_contrast_stats(gray, out), notes=notes,
                    extra={"histogram_input": gray})


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8, brain_only: bool = False) -> OpResult:
    gray, notes = _gray_with_note(img)
    tile_grid = max(1, int(tile_grid))
    if brain_only:
        from core.brain import auto_mask, masked_clahe
        m = auto_mask(gray)
        out = masked_clahe(gray, m, clip_limit, tile_grid)
        notes.append("CLAHE applied inside the brain region only; background left unchanged.")
    else:
        engine = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid, tile_grid))
        out = engine.apply(gray)
    info = {"Clip limit": f"{float(clip_limit):.1f}", "Tile grid": f"{tile_grid} × {tile_grid}"}
    info.update(_contrast_stats(gray, out))
    return OpResult(out, info=info, notes=notes, extra={"histogram_input": gray})
