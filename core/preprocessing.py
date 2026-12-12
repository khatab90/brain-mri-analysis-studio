"""Stage 2 — Preprocessing: grayscale conversion, normalization, resizing."""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import is_gray_content, to_gray

INTERPOLATIONS = {
    "Bilinear": cv2.INTER_LINEAR,
    "Bicubic": cv2.INTER_CUBIC,
    "Area (best for shrinking)": cv2.INTER_AREA,
    "Nearest neighbour": cv2.INTER_NEAREST,
    "Lanczos (8×8)": cv2.INTER_LANCZOS4,
}


def acquisition(img: np.ndarray) -> OpResult:
    """Identity step: returns a copy of the original and its statistics."""
    out = img.copy()
    return OpResult(out, info={
        "Dimensions": f"{img.shape[1]} × {img.shape[0]} px",
        "Channels": 1 if img.ndim == 2 else img.shape[2],
        "Min / Max": f"{int(img.min())} / {int(img.max())}",
        "Mean ± Std": f"{img.mean():.2f} ± {img.std():.2f}",
    })


def grayscale(img: np.ndarray, method: str = "Luminance (BT.601)") -> OpResult:
    notes = []
    if img.ndim == 2:
        notes.append("Input is already single-channel grayscale — preserved unchanged.")
        out = img.copy()
    elif is_gray_content(img):
        notes.append("All three channels are identical (grayscale content) — one channel kept, values unchanged.")
        out = img[..., 0].copy()
    elif method == "Average (R+G+B)/3":
        out = np.round(img.astype(np.float32).mean(axis=2)).astype(np.uint8)
    else:
        out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return OpResult(out, info={
        "Method": method if not notes else "None needed",
        "Output channels": 1,
        "Intensity range": f"{int(out.min())} – {int(out.max())}",
    }, notes=notes)


def normalize(img: np.ndarray, out_min: int = 0, out_max: int = 255, method: str = "Min–max",
              brain_only: bool = False) -> OpResult:
    """Linear contrast stretch I' = (I − lo)/(hi − lo)·(b − a) + a.

    Min–max: lo/hi = image minimum/maximum. Percentile: lo/hi = 1st/99th percentile (robust to a few very
    bright skull or artefact pixels), optionally measured inside the brain region only."""
    out_min, out_max = int(out_min), int(out_max)
    notes = []
    if out_max <= out_min:
        out_min, out_max = min(out_min, out_max), max(out_min, out_max)
        if out_max == out_min:
            out_max = min(255, out_min + 1)
        notes.append("Output range was invalid and has been reordered.")
    gray = to_gray(img)
    if img.ndim == 3:
        notes.append("Colour input converted to grayscale before normalization.")
    region = gray
    if brain_only:
        from core.brain import auto_mask
        m = auto_mask(gray)
        if m.any():
            region = gray[m]
            notes.append(f"Range measured inside the brain region ({100 * m.mean():.1f} % of the image).")
    if method.startswith("Percentile"):
        lo, hi = (int(round(v)) for v in np.percentile(region, [1, 99]))
        clipped = 100 * ((gray < lo) | (gray > hi)).mean()
        notes.append(f"Percentile 1–99 %: {clipped:.1f} % of the pixels were outside and are clipped.")
    else:
        lo, hi = int(region.min()), int(region.max())
    if hi == lo:
        out = np.full_like(gray, out_min)
        notes.append("Image is constant — every pixel set to the lower bound.")
    else:
        f = (gray.astype(np.float32) - lo) / (hi - lo)
        out = np.round(f * (out_max - out_min) + out_min).clip(0, 255).astype(np.uint8)
    return OpResult(out, info={
        "Method": method,
        "Input range used": f"{lo} – {hi}",
        "Output range": f"{int(out.min())} – {int(out.max())}",
        "Target range": f"{out_min} – {out_max}",
    }, notes=notes)


def resize(img: np.ndarray, width: int = 256, height: int = 256, keep_aspect: bool = True,
           interpolation: str = "Area (best for shrinking)") -> OpResult:
    h0, w0 = img.shape[:2]
    width, height = max(1, int(width)), max(1, int(height))
    notes = []
    if keep_aspect:
        scale = min(width / w0, height / h0)
        new_w, new_h = max(1, round(w0 * scale)), max(1, round(h0 * scale))
        notes.append(f"Aspect ratio kept: image fitted inside {width} × {height}.")
    else:
        new_w, new_h = width, height
    interp = INTERPOLATIONS.get(interpolation, cv2.INTER_LINEAR)
    out = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return OpResult(out, info={
        "Original size": f"{w0} × {h0} px",
        "New size": f"{new_w} × {new_h} px",
        "Scale (x, y)": f"{new_w / w0:.3f}, {new_h / h0:.3f}",
        "Interpolation": interpolation,
    }, notes=notes)
