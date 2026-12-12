"""Image-quality measurements used to judge an enhancement / denoising step.

* PSNR and SSIM compare the output with the operation's input (how much the image changed —
  high SSIM = structure kept). They are not "better image" scores on their own.
* Entropy and brain-region contrast (std. dev.) describe the output itself.
* CNR (contrast-to-noise ratio) between a reference region (e.g. the expert tumour mask) and the
  surrounding brain: |μ_ROI − μ_brain| / σ_brain. Higher = the region stands out more.
"""
from __future__ import annotations

import cv2
import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM (Wang et al. 2004), Gaussian window σ = 1.5, K1 = 0.01, K2 = 0.03."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)  # noqa: E731
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def entropy(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    vals = img[mask] if mask is not None else img.ravel()
    if vals.size == 0:
        return 0.0
    p = np.bincount(vals.astype(np.uint8), minlength=256).astype(np.float64)
    p = p[p > 0] / vals.size
    return float(-(p * np.log2(p)).sum())


def cnr(img: np.ndarray, roi: np.ndarray, brain: np.ndarray) -> float | None:
    ref = brain & ~roi
    if roi.sum() < 10 or ref.sum() < 10:
        return None
    s = float(img[ref].std())
    if s < 1e-6:
        return None
    return abs(float(img[roi].mean()) - float(img[ref].mean())) / s


def quality_info(before: np.ndarray, after: np.ndarray, roi: np.ndarray | None = None) -> dict[str, str]:
    """Metrics for a grayscale → grayscale step of the same size (empty dict otherwise)."""
    if before is None or after is None or before.ndim != 2 or after.ndim != 2 or before.shape != after.shape:
        return {}
    from core.brain import auto_mask
    brain = auto_mask(before)
    p = psnr(before, after)
    out = {
        "PSNR vs input": "∞ (identical)" if p == float("inf") else f"{p:.2f} dB",
        "SSIM vs input": f"{ssim(before, after):.4f}",
        "Entropy (brain)": f"{entropy(before, brain):.3f} → {entropy(after, brain):.3f} bits",
        "Contrast σ (brain)": f"{before[brain].std():.1f} → {after[brain].std():.1f}",
    }
    if roi is not None and roi.shape == before.shape:
        c0, c1 = cnr(before, roi, brain | roi), cnr(after, roi, brain | roi)
        if c0 is not None and c1 is not None:
            out["CNR (GT tumour)"] = f"{c0:.3f} → {c1:.3f} ({'+' if c1 >= c0 else ''}{(c1 - c0) / max(1e-9, c0) * 100:.1f} %)"
    return out
