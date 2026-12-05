"""Compose labelled comparison images (for export)."""
from __future__ import annotations

import math
import unicodedata

import cv2
import numpy as np

from utils.image_conversion import to_bgr

_REPL = {"—": "-", "–": "-", "×": "x", "σ": "sigma", "→": "->", "≥": ">=", "≤": "<=", "·": "."}


def ascii_label(text: str) -> str:
    for k, v in _REPL.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return text


def labelled_tile(img: np.ndarray, label: str, size: int = 384, kind: str = "dip") -> np.ndarray:
    bgr = to_bgr(img)
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    resized = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    tile = np.full((size + 34, size, 3), (32, 18, 11), np.uint8)
    y0 = 34 + (size - resized.shape[0]) // 2
    x0 = (size - resized.shape[1]) // 2
    tile[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    bar_color = {"ai": (120, 90, 10), "original": (70, 50, 30), "dip": (90, 55, 25)}.get(kind, (90, 55, 25))
    tile[:34] = bar_color
    text = ascii_label(label)
    scale = 0.5
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > size - 12 and scale > 0.3:
        scale -= 0.04
    cv2.putText(tile, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 241, 241), 1, cv2.LINE_AA)
    return tile


def compose_grid(items: list[tuple[str, str, np.ndarray]], cols: int | None = None, size: int = 384) -> np.ndarray:
    """items: (label, kind, image). Returns one BGR image."""
    if not items:
        raise ValueError("Nothing to compose.")
    n = len(items)
    cols = cols or min(n, 3 if n > 4 else n)
    rows = math.ceil(n / cols)
    gap = 8
    tiles = [labelled_tile(img, lbl, size, kind) for lbl, kind, img in items]
    th, tw = tiles[0].shape[:2]
    canvas = np.full((rows * th + (rows + 1) * gap, cols * tw + (cols + 1) * gap, 3), (32, 18, 11), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = gap + r * (th + gap), gap + c * (tw + gap)
        canvas[y:y + th, x:x + tw] = t
    return canvas
