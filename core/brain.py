"""Brain-MRI-specific processing: brain extraction, bias-field correction, MRI denoising, intensity
windowing, contrast and sharpening filters, frequency-domain filtering, hemispheric asymmetry and
classical tumour-region segmentation (region growing, K-means).

All functions take an 8-bit image (grayscale or BGR) and return an OpResult. Nothing here is a
diagnosis: masks are image regions found by classical rules.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import to_gray


# ---------------------------------------------------------------- helpers
def _gray(img: np.ndarray, notes: list[str]) -> np.ndarray:
    if img.ndim == 3:
        notes.append("Colour input converted to grayscale (BT.601).")
        return to_gray(img)
    return img


def _to_u8(f: np.ndarray) -> np.ndarray:
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def _stretch(f: np.ndarray, mask: np.ndarray | None = None, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Percentile stretch to 0–255 (percentiles taken inside mask if given)."""
    vals = f[mask] if mask is not None and mask.any() else f.ravel()
    a, b = np.percentile(vals, [lo, hi])
    if b - a < 1e-6:
        return _to_u8(f)
    return _to_u8((f - a) / (b - a) * 255.0)


def _ellipse(k: int) -> np.ndarray:
    k = max(1, int(k))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _largest_component(mask: np.ndarray, prefer_center: bool = True) -> np.ndarray:
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    if prefer_center:
        h, w = mask.shape
        d = np.hypot(cent[1:, 0] - w / 2, cent[1:, 1] - h / 2) / (0.5 * np.hypot(w, h))
        score = areas * (1.0 - 0.5 * np.clip(d, 0, 1))
    else:
        score = areas
    return lab == (1 + int(np.argmax(score)))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8) * 255
    h, w = m.shape
    flood = np.pad(m, 1)
    ff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    holes = flood[1:-1, 1:-1] == 0
    return mask.astype(bool) | holes


def head_mask(gray: np.ndarray) -> np.ndarray:
    """Everything that is not dark background (head incl. skull), holes filled."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    nz = g[g > 5]
    if nz.size < 50:
        return np.ones_like(gray, dtype=bool)
    t = max(8.0, 0.4 * float(cv2.threshold(nz.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]))
    m = g > t
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(3)).astype(bool)
    m = _largest_component(m, prefer_center=False)
    return _fill_holes(m)


def brain_mask(gray: np.ndarray, erosion_pct: float = 4.0, threshold_scale: float = 1.0) -> np.ndarray:
    """Approximate brain mask of one 2-D slice (classical skull stripping).

    1. Otsu threshold of the head region (scaled), 2. erode to cut the thin skull/scalp links,
    3. keep the largest, most central component, 4. dilate back, 5. fill holes, 6. smooth.
    """
    if gray.ndim == 3:
        gray = to_gray(gray)
    h, w = gray.shape
    head = head_mask(gray)
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    vals = g[head]
    if vals.size < 100:
        return head
    otsu = float(cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    t = max(5.0, 0.5 * otsu * float(threshold_scale))
    fg = (g > t) & head
    k = max(3, int(round(min(h, w) * float(erosion_pct) / 100.0)) | 1)
    core = cv2.erode(fg.astype(np.uint8), _ellipse(k)).astype(bool)
    core = _largest_component(core, prefer_center=True)
    if not core.any():
        return head
    m = cv2.dilate(core.astype(np.uint8), _ellipse(k)).astype(bool) & head
    m = _fill_holes(m)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(max(3, k // 2 | 1))).astype(bool)
    return _fill_holes(m)


def auto_mask(gray: np.ndarray) -> np.ndarray:
    """Brain mask; if the slice is already skull-stripped, the non-zero region."""
    nz = gray > 0
    if 0.05 < nz.mean() < 0.9 and _border_is_zero(gray):
        bm = _fill_holes(_largest_component(nz, prefer_center=False))
        if bm.mean() > 0.05:
            return bm
    return brain_mask(gray)


def _border_is_zero(gray: np.ndarray) -> bool:
    b = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    return bool((b == 0).mean() > 0.98)


def _mask_info(mask: np.ndarray) -> dict:
    return {"Brain region": f"{int(mask.sum())} px ({100 * mask.mean():.1f} % of the image)"}


# ---------------------------------------------------------------- F. brain MRI
def skull_strip(img: np.ndarray, erosion_pct: float = 4.0, threshold_scale: float = 1.0,
                output: str = "Brain only (skull removed)") -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    m = brain_mask(gray, erosion_pct, threshold_scale)
    if output == "Brain mask":
        out = m.astype(np.uint8) * 255
    elif output == "Outline on image":
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (60, 220, 60), max(1, round(min(gray.shape) / 256)), cv2.LINE_AA)
    else:
        out = np.where(m, gray, 0).astype(np.uint8)
    notes.append("Classical 2-D approximation (threshold → erosion → largest central component → dilation → "
                 "hole filling). Check the outline — it can include some skull or miss brain on unusual slices.")
    info = {"Erosion": f"{erosion_pct:.1f} % of the image size", "Threshold scale": f"{threshold_scale:.2f}"}
    info.update(_mask_info(m))
    return OpResult(out, info=info, notes=notes, extra={"brain_mask": m.astype(np.uint8) * 255})


def bias_correction(img: np.ndarray, gamma_low: float = 0.5, gamma_high: float = 1.4, cutoff: float = 6.0,
                    keep_background: bool = True) -> OpResult:
    """Homomorphic filtering: log → FFT → high-emphasis Gaussian filter → IFFT → exp.

    The slow multiplicative bias field lives in the low frequencies of log(I); attenuating them
    (γL < 1) flattens the shading while γH > 1 keeps/boosts tissue contrast.
    """
    notes: list[str] = []
    gray = _gray(img, notes)
    mask = auto_mask(gray) if keep_background else np.ones_like(gray, dtype=bool)
    f = gray.astype(np.float64)
    # fill the background with the brain mean so the black border does not ring into the brain
    fill = f[mask].mean() if mask.any() else f.mean()
    f = np.where(mask, f, fill)
    lg = np.log1p(f)
    h, w = lg.shape
    F = np.fft.fftshift(np.fft.fft2(lg))
    yy, xx = np.ogrid[:h, :w]
    d2 = (yy - h / 2) ** 2 + (xx - w / 2) ** 2
    d0 = max(1.0, float(cutoff) / 100.0 * min(h, w))
    H = (gamma_high - gamma_low) * (1.0 - np.exp(-d2 / (2.0 * d0 ** 2))) + gamma_low
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))
    out = np.expm1(g)
    out = _stretch(out, mask)
    out = np.where(mask, out, 0).astype(np.uint8) if keep_background else out
    # how uneven was the intensity? coefficient of variation of a heavy low-pass inside the brain
    def _shading(a):
        lp = cv2.GaussianBlur(a.astype(np.float64), (0, 0), max(2.0, min(h, w) / 12))
        v = lp[mask]
        return 100 * v.std() / max(1e-6, v.mean())
    info = {"γL / γH": f"{gamma_low:.2f} / {gamma_high:.2f}", "Cut-off D0": f"{d0:.1f} px ({cutoff:.1f} %)",
            "Low-frequency shading before": f"{_shading(gray):.1f} % (CV)",
            "Low-frequency shading after": f"{_shading(out):.1f} % (CV)"}
    return OpResult(out, info=info, notes=notes, extra={"histogram_input": gray})


def window_level(img: np.ndarray, auto: bool = True, level: int = 110, width: int = 160) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    if auto:
        m = auto_mask(gray)
        lo, hi = np.percentile(gray[m] if m.any() else gray, [1, 99])
        level, width = int(round((lo + hi) / 2)), max(2, int(round(hi - lo)))
        notes.append("Auto: window set to the 1st–99th percentile of the brain region.")
    lo = level - width / 2.0
    out = _to_u8((gray.astype(np.float64) - lo) / max(1.0, float(width)) * 255.0)
    info = {"Level (centre)": int(level), "Width": int(width), "Shown range": f"{int(lo)} – {int(lo + width)}",
            "Clipped below / above": f"{100 * (gray < lo).mean():.1f} % / {100 * (gray > lo + width).mean():.1f} %"}
    return OpResult(out, info=info, notes=notes, extra={"histogram_input": gray})


def tophat_contrast(img: np.ndarray, mode: str = "Contrast (I + white − black)", kernel_size: int = 15) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    k = _ellipse(int(kernel_size) | 1)
    white = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    if mode == "White top-hat (bright details)":
        out = cv2.normalize(white, None, 0, 255, cv2.NORM_MINMAX)
    elif mode == "Black top-hat (dark details)":
        out = cv2.normalize(black, None, 0, 255, cv2.NORM_MINMAX)
    else:
        out = _to_u8(gray.astype(np.int32) + white.astype(np.int32) - black.astype(np.int32))
    info = {"Structuring element": f"ellipse {int(kernel_size) | 1} px",
            "Mean bright detail": f"{white.mean():.2f}", "Mean dark detail": f"{black.mean():.2f}"}
    return OpResult(out, info=info, notes=notes, extra={"histogram_input": gray})


def asymmetry_map(img: np.ndarray, midline: str = "Brain centre", smoothing: float = 3.0,
                  output: str = "Overlay") -> OpResult:
    """|I − mirror(I)| around the vertical midline, inside the brain. Axial slices only."""
    notes: list[str] = ["Meaningful only for axial slices with the head upright; normal anatomy and head tilt "
                        "also cause asymmetry."]
    gray = _gray(img, notes)
    m = auto_mask(gray)
    h, w = gray.shape
    if midline == "Brain centre" and m.any():
        cx = float(np.nonzero(m)[1].mean())
    else:
        cx = (w - 1) / 2.0
    # reflect around x = cx: x' = 2cx − x
    mapx = (2 * cx - np.arange(w, dtype=np.float32))[None, :].repeat(h, 0)
    mapy = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
    s = cv2.GaussianBlur(gray, (0, 0), max(0.1, float(smoothing)))
    mir = cv2.remap(s, mapx, mapy, cv2.INTER_LINEAR, borderValue=0)
    mm = cv2.remap(m.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST, borderValue=0).astype(bool)
    both = m & mm
    d = np.abs(s.astype(np.float32) - mir.astype(np.float32))
    d[~both] = 0
    hi = np.percentile(d[both], 99.5) if both.any() else 1.0
    dn = np.clip(d / max(1.0, hi), 0, 1)
    idx = float(d[both].mean() / max(1.0, s[both].mean()) * 100) if both.any() else 0.0
    if output == "Asymmetry map":
        out = _to_u8(dn * 255)
    else:
        heat = cv2.applyColorMap(_to_u8(dn * 255), cv2.COLORMAP_INFERNO)
        base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
        a = (dn[..., None] ** 0.7) * 0.75
        out = _to_u8(base * (1 - a) + heat.astype(np.float32) * a)
        x = int(round(cx))
        cv2.line(out, (x, 0), (x, h - 1), (80, 200, 255), 1, cv2.LINE_AA)
    info = {"Midline x": f"{cx:.1f} px ({midline.lower()})", "Asymmetry index": f"{idx:.2f} % (mean |I − mirror| / mean I)",
            "Strongly asymmetric area": f"{100 * (dn[both] > 0.5).mean():.2f} % of the brain" if both.any() else "—"}
    return OpResult(out, info=info, notes=notes)


# ---------------------------------------------------------------- B. enhancement
def gamma_correction(img: np.ndarray, gamma: float = 0.8) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    lut = _to_u8(255.0 * (np.arange(256) / 255.0) ** float(gamma))
    out = cv2.LUT(gray, lut)
    info = {"γ": f"{gamma:.2f}", "Effect": "brightens dark tissue" if gamma < 1 else
            ("darkens, stretches bright tissue" if gamma > 1 else "identity"),
            "Mean before / after": f"{gray.mean():.1f} / {out.mean():.1f}"}
    return OpResult(out, info=info, notes=notes, extra={"histogram_input": gray})


def log_transform(img: np.ndarray) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    c = 255.0 / np.log1p(max(1, int(gray.max())))
    out = _to_u8(c * np.log1p(gray.astype(np.float64)))
    return OpResult(out, info={"c": f"{c:.2f}", "Mean before / after": f"{gray.mean():.1f} / {out.mean():.1f}"},
                    notes=notes, extra={"histogram_input": gray})


def unsharp_mask(img: np.ndarray, sigma: float = 2.0, amount: float = 1.0, brain_only: bool = True) -> OpResult:
    """g = I + k (I − G_σ * I); k = 1 unsharp masking, k > 1 high-boost filtering."""
    notes: list[str] = []
    gray = _gray(img, notes)
    f = gray.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), max(0.1, float(sigma)))
    out = _to_u8(f + float(amount) * (f - blur))
    if brain_only:
        m = auto_mask(gray)
        out = np.where(m, out, gray).astype(np.uint8)
    lap = lambda a: cv2.Laplacian(a, cv2.CV_64F).var()  # noqa: E731
    info = {"σ": f"{sigma:.1f}", "k": f"{amount:.2f} ({'high-boost' if amount > 1 else 'unsharp mask'})",
            "Detail (Laplacian var.) before / after": f"{lap(gray):.0f} / {lap(out):.0f}"}
    return OpResult(out, info=info, notes=notes)


def laplacian_sharpen(img: np.ndarray, neighbours: str = "8-neighbour", strength: float = 0.5) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    k4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    k8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)
    lap = cv2.filter2D(gray.astype(np.float32), -1, k8 if neighbours.startswith("8") else k4)
    out = _to_u8(gray.astype(np.float32) - float(strength) * lap)
    return OpResult(out, info={"Kernel": neighbours, "Strength c": f"{strength:.2f}", "Rule": "g = I − c ∇²I"},
                    notes=notes)


def frequency_filter(img: np.ndarray, filter_type: str = "Butterworth", band: str = "Low-pass",
                     cutoff: float = 15.0, show: str = "Filtered image") -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    h, w = gray.shape
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    d0 = max(1.0, float(cutoff) / 100.0 * min(h, w))
    if filter_type == "Ideal":
        H = (d <= d0).astype(np.float64)
    elif filter_type == "Gaussian":
        H = np.exp(-(d ** 2) / (2 * d0 ** 2))
    else:
        H = 1.0 / (1.0 + (d / d0) ** (2 * 2))     # order n = 2
    if band == "High-pass":
        H = 1.0 - H
    G = F * H
    if show == "Fourier spectrum":
        out = _stretch(np.log1p(np.abs(G)), None, 0, 100)
    else:
        g = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
        out = _stretch(g, None, 0.5, 99.5) if band == "High-pass" else _to_u8(g)
    energy = float((np.abs(G) ** 2).sum() / max(1e-9, (np.abs(F) ** 2).sum()) * 100)
    if filter_type == "Ideal" and band == "Low-pass":
        notes.append("The ideal filter's sharp cut-off causes ringing (Gibbs) artefacts — compare with Butterworth.")
    info = {"Filter": f"{filter_type} {band.lower()}" + (" (n = 2)" if filter_type == "Butterworth" else ""),
            "Cut-off D0": f"{d0:.1f} px ({cutoff:.1f} %)", "Spectral energy kept": f"{energy:.2f} %"}
    return OpResult(out, info=info, notes=notes)


# ---------------------------------------------------------------- C. MRI denoising
def nl_means(img: np.ndarray, strength: float = 10.0, template: int = 7, search: int = 21) -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    t, s = int(template) | 1, int(search) | 1
    out = cv2.fastNlMeansDenoising(gray, None, h=float(strength), templateWindowSize=t, searchWindowSize=s)
    diff = np.abs(gray.astype(np.int16) - out.astype(np.int16))
    info = {"h (strength)": f"{strength:.1f}", "Patch / search": f"{t} × {t} / {s} × {s}",
            "Mean absolute change": f"{diff.mean():.2f}",
            "Estimated noise σ before / after": f"{_noise_sigma(gray):.2f} / {_noise_sigma(out):.2f}"}
    return OpResult(out, info=info, notes=notes)


def anisotropic_diffusion(img: np.ndarray, iterations: int = 15, kappa: float = 20.0, lam: float = 0.2,
                          function: str = "Exponential (keeps edges)") -> OpResult:
    """Perona–Malik diffusion: I ← I + λ Σ c(|∇I|) ∇I over the 4 neighbours."""
    notes: list[str] = []
    gray = _gray(img, notes)
    f = gray.astype(np.float32)
    k = max(1e-3, float(kappa))
    lam = float(np.clip(lam, 0.01, 0.25))
    exp_fn = function.startswith("Exponential")
    for _ in range(max(1, int(iterations))):
        p = np.pad(f, 1, mode="edge")
        dn, ds = p[:-2, 1:-1] - f, p[2:, 1:-1] - f
        de, dw = p[1:-1, 2:] - f, p[1:-1, :-2] - f
        if exp_fn:
            c = lambda g: np.exp(-(g / k) ** 2)  # noqa: E731
        else:
            c = lambda g: 1.0 / (1.0 + (g / k) ** 2)  # noqa: E731
        f = f + lam * (c(dn) * dn + c(ds) * ds + c(de) * de + c(dw) * dw)
    out = _to_u8(f)
    info = {"Iterations": int(iterations), "κ (edge threshold)": f"{kappa:.1f}", "λ (step)": f"{lam:.2f}",
            "Conduction": function, "Estimated noise σ before / after": f"{_noise_sigma(gray):.2f} / {_noise_sigma(out):.2f}"}
    return OpResult(out, info=info, notes=notes)


def _noise_sigma(gray: np.ndarray) -> float:
    """Immerkær's fast noise estimate (Laplacian-difference kernel)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    r = cv2.filter2D(gray.astype(np.float64), -1, k)[1:-1, 1:-1]
    h, w = gray.shape
    return float(np.sqrt(np.pi / 2) * np.abs(r).sum() / (6 * max(1, (w - 2) * (h - 2))))


# ---------------------------------------------------------------- D. edges
def log_edges(img: np.ndarray, sigma: float = 2.0, output: str = "Zero crossings") -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    b = cv2.GaussianBlur(gray.astype(np.float64), (0, 0), max(0.3, float(sigma)))
    lap = cv2.Laplacian(b, cv2.CV_64F, ksize=3)
    if output == "LoG response":
        out = _stretch(np.abs(lap), None, 0, 99.5)
    else:
        thr = 0.05 * np.abs(lap).max()
        pos = lap > 0
        zc = np.zeros_like(pos)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            sh = np.roll(np.roll(pos, dy, 0), dx, 1)
            shl = np.roll(np.roll(lap, dy, 0), dx, 1)
            zc |= (pos != sh) & (np.abs(lap - shl) > thr)
        zc[0, :] = zc[-1, :] = zc[:, 0] = zc[:, -1] = False
        out = zc.astype(np.uint8) * 255
    return OpResult(out, info={"σ": f"{sigma:.1f}", "Edge pixels": f"{100 * (out > 0).mean():.2f} %"
                               if output != "LoG response" else "—"}, notes=notes)


# ---------------------------------------------------------------- E. segmentation
def region_growing(img: np.ndarray, seed_x: int = 128, seed_y: int = 128, tolerance: int = 20,
                   connectivity: str = "8-connected") -> OpResult:
    """Flood fill from a seed: neighbours join while |I − I(seed)| ≤ tolerance (on a lightly smoothed image)."""
    notes: list[str] = ["Click the tumour in the Before image to place the seed."]
    gray = _gray(img, notes)
    h, w = gray.shape
    x = int(np.clip(seed_x, 0, w - 1))
    y = int(np.clip(seed_y, 0, h - 1))
    if (x, y) != (int(seed_x), int(seed_y)):
        notes.append(f"Seed moved inside the image: ({x}, {y}).")
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    ffmask = np.zeros((h + 2, w + 2), np.uint8)
    flags = (8 if connectivity.startswith("8") else 4) | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    tol = int(tolerance)
    cv2.floodFill(g.copy(), ffmask, (x, y), 255, (tol,), (tol,), flags)
    m = ffmask[1:-1, 1:-1] > 0
    m = _fill_holes(m)
    out = m.astype(np.uint8) * 255
    vals = gray[m]
    info = {"Seed (x, y)": f"({x}, {y}), intensity {int(gray[y, x])}", "Tolerance": f"± {tol}",
            "Region area": f"{int(m.sum())} px ({100 * m.mean():.2f} %)",
            "Region mean ± std": f"{vals.mean():.1f} ± {vals.std():.1f}" if vals.size else "—"}
    if m.mean() > 0.5:
        notes.append("The region leaked into most of the image — lower the tolerance or move the seed.")
    return OpResult(out, info=info, notes=notes, extra={"binary_mask": out, "seed": (x, y)})


def kmeans_segmentation(img: np.ndarray, clusters: int = 4, brain_only: bool = True,
                        output: str = "Colour label map") -> OpResult:
    notes: list[str] = []
    gray = _gray(img, notes)
    k = int(np.clip(clusters, 2, 8))
    m = auto_mask(gray) if brain_only else np.ones_like(gray, dtype=bool)
    vals = gray[m].reshape(-1, 1).astype(np.float32)
    if vals.size < k:
        raise ValueError("Not enough pixels in the region to cluster.")
    cv2.setRNGSeed(42)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _c, labels, centers = cv2.kmeans(vals, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(centers.ravel())               # 0 = darkest cluster
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    lab = np.full(gray.shape, -1, int)
    lab[m] = rank[labels.ravel()]
    centers_sorted = centers.ravel()[order]
    if output == "Brightest cluster (mask)":
        out = (lab == k - 1).astype(np.uint8) * 255
    elif output == "Darkest cluster (mask)":
        out = (lab == 0).astype(np.uint8) * 255
    else:
        cmap = cv2.applyColorMap(np.linspace(0, 255, k).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS)[:, 0]
        out = np.zeros((*gray.shape, 3), np.uint8)
        for i in range(k):
            out[lab == i] = cmap[i]
    sizes = [int((lab == i).sum()) for i in range(k)]
    info = {"Clusters k": k, "Region": "brain only" if brain_only else "whole image",
            "Cluster centres (dark → bright)": ", ".join(f"{c:.0f}" for c in centers_sorted),
            "Cluster sizes (px)": ", ".join(str(s) for s in sizes)}
    extra = {}
    if out.ndim == 2:
        extra["binary_mask"] = out
    notes.append("Clusters group similar intensities; the brightest cluster is not necessarily tumour.")
    return OpResult(out, info=info, notes=notes, extra=extra)


# ---------------------------------------------------------------- brain-only equalization
def masked_equalize(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = gray[mask]
    if vals.size == 0:
        return gray.copy()
    hist = np.bincount(vals, minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cmin = cdf[cdf > 0][0]
    lut = _to_u8((cdf - cmin) / max(1.0, cdf[-1] - cmin) * 255)
    out = gray.copy()
    out[mask] = lut[gray[mask]]
    return out


def masked_clahe(gray: np.ndarray, mask: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """CLAHE with the background replaced by the brain median, then the background restored."""
    med = int(np.median(gray[mask])) if mask.any() else 0
    filled = np.where(mask, gray, med).astype(np.uint8)
    eng = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return np.where(mask, eng.apply(filled), gray).astype(np.uint8)


# ---------------------------------------------------------------- preset
def mri_enhancement_preset(img: np.ndarray, skull_strip_first: bool = True, denoise_strength: float = 8.0,
                           clahe_clip: float = 2.0) -> OpResult:
    """Skull stripping → bias-field correction → non-local means → CLAHE inside the brain."""
    import time

    from core.enhancement import clahe
    notes: list[str] = []
    gray = _gray(img, notes)
    steps = []
    cur = gray
    chain = []
    if skull_strip_first:
        chain.append(("Skull stripping", lambda a: skull_strip(a)))
    chain += [("Bias field correction", lambda a: bias_correction(a)),
              ("Non-local means", lambda a: nl_means(a, strength=float(denoise_strength))),
              ("CLAHE (brain only)", lambda a: clahe(a, float(clahe_clip), 8, brain_only=True))]
    for name, fn in chain:
        t0 = time.perf_counter()
        cur = fn(cur).image
        steps.append(f"{name} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    info = {f"Step {i}": s for i, s in enumerate(steps, 1)}
    notes.append("One history entry for the whole chain; apply the single operations to tune each step.")
    return OpResult(cur, info=info, notes=notes, extra={"histogram_input": gray})
