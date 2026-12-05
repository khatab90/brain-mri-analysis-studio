"""Mask measurements and ground-truth based evaluation metrics.

Dice and IoU are computed ONLY when a reference (ground-truth) mask is supplied.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from utils.image_conversion import to_gray


def binarize_mask(mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask. Any non-zero pixel is foreground."""
    m = to_gray(mask) if mask.ndim == 3 else mask
    return m > 0


def load_reference_mask(img: np.ndarray, target_shape: tuple[int, int],
                        allow_resize: bool = False) -> tuple[np.ndarray, list[str]]:
    """Validate a ground-truth mask against the prediction size."""
    notes: list[str] = []
    m = to_gray(img) if img.ndim == 3 else img
    if m.shape != tuple(target_shape):
        if not allow_resize:
            raise ValueError(
                f"Ground-truth mask size {m.shape[1]}×{m.shape[0]} does not match the image size "
                f"{target_shape[1]}×{target_shape[0]}."
            )
        m = cv2.resize(m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
        notes.append("Ground-truth mask resized with nearest-neighbour interpolation to match the image.")
    uniq = np.unique(m)
    if len(uniq) > 2:
        notes.append(f"Ground-truth mask had {len(uniq)} grey levels — binarized with threshold > 127.")
        return m > 127, notes
    return m > 0, notes


@dataclass
class MaskArea:
    pixels: int
    total: int

    @property
    def percentage(self) -> float:
        return 100.0 * self.pixels / self.total if self.total else 0.0


def mask_area(mask: np.ndarray) -> MaskArea:
    b = binarize_mask(mask) if mask.dtype != np.bool_ else mask
    return MaskArea(int(np.count_nonzero(b)), int(b.size))


@dataclass
class Evaluation:
    dice: float
    iou: float
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else float("nan")


def evaluate(pred: np.ndarray, truth: np.ndarray) -> Evaluation:
    """Dice = 2|A∩B| / (|A|+|B|),  IoU = |A∩B| / |A∪B|.

    When both masks are empty the prediction is perfect by convention (1.0).
    """
    p = pred.astype(bool)
    t = truth.astype(bool)
    if p.shape != t.shape:
        raise ValueError(f"Mask shapes differ: {p.shape} vs {t.shape}")
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(p.size - tp - fp - fn)
    denom_d = 2 * tp + fp + fn
    denom_i = tp + fp + fn
    dice = 1.0 if denom_d == 0 else 2 * tp / denom_d
    iou = 1.0 if denom_i == 0 else tp / denom_i
    return Evaluation(dice, iou, tp, fp, fn, tn)
