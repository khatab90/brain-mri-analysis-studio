"""Stage 8 — Connected-component labelling.

These are connected regions of a binary image. They are NOT tumour detections.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.op_result import OpResult
from utils.image_conversion import to_gray
from utils.validators import is_binary


def _label_colors(n: int) -> np.ndarray:
    """Deterministic, well-separated colours (golden-ratio hue spacing)."""
    colors = np.zeros((n + 1, 3), np.uint8)
    for i in range(1, n + 1):
        hue = int((i * 0.618033988749895 % 1.0) * 179)
        hsv = np.uint8([[[hue, 200, 255]]])
        colors[i] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return colors


def connected_components(img: np.ndarray, connectivity: str = "8-connected", min_area: int = 20,
                         draw_boxes: bool = True, draw_labels: bool = True) -> OpResult:
    notes: list[str] = []
    gray = to_gray(img) if img.ndim == 3 else img
    if is_binary(gray):
        binary = (gray > 0).astype(np.uint8)
    else:
        t, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        binary = (b > 0).astype(np.uint8)
        notes.append(f"Input was not binary — Otsu threshold (T = {int(t)}) applied first. "
                     "For full control, run Thresholding / Morphology before this stage.")
    conn = 4 if connectivity.startswith("4") else 8
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=conn)

    components = []
    for lbl in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[lbl])
        if area < int(min_area):
            continue
        components.append({
            "label": lbl, "area": area, "x": x, "y": y, "w": w, "h": h,
            "cx": float(centroids[lbl][0]), "cy": float(centroids[lbl][1]),
        })
    removed = (n - 1) - len(components)

    colors = _label_colors(max(n - 1, 1))
    vis = np.zeros((*binary.shape, 3), np.uint8)
    kept = np.zeros(n, bool)
    for c in components:
        kept[c["label"]] = True
    mask_kept = kept[labels]
    vis[mask_kept] = colors[labels[mask_kept]]
    # renumber shown labels 1..K for readability
    scale = max(0.35, min(binary.shape) / 700)
    thick = max(1, int(round(scale * 2)))
    for i, c in enumerate(sorted(components, key=lambda d: -d["area"]), start=1):
        c["display_id"] = i
        if draw_boxes:
            cv2.rectangle(vis, (c["x"], c["y"]), (c["x"] + c["w"] - 1, c["y"] + c["h"] - 1),
                          (255, 255, 255), thick)
        if draw_labels:
            org = (c["x"], max(12, c["y"] - 4))
            cv2.putText(vis, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(vis, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    components.sort(key=lambda d: d["display_id"])

    areas = [c["area"] for c in components]
    info = {
        "Connectivity": f"{conn}-connected",
        "Regions found (after area filter)": len(components),
        "Regions removed (< min area)": removed,
        "Largest region": f"{max(areas)} px" if areas else "—",
        "Total region area": f"{sum(areas)} px" if areas else "0 px",
    }
    notes.append("These are connected regions of the binary image, not tumour detections.")
    kept_mask = (mask_kept.astype(np.uint8) * 255)
    return OpResult(vis, info=info, notes=notes,
                    extra={"components": components, "binary_mask": kept_mask})
