"""Reusable Matplotlib histogram embedded in PySide6."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QSizePolicy

from app import theme
from utils.image_conversion import to_gray


class HistogramWidget(FigureCanvasQTAgg):
    def __init__(self, parent=None, height: float = 2.2) -> None:
        self.fig = Figure(figsize=(5, height), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(150)
        self._last: tuple = (None, None, "", "", None)
        self.show_message("Load an image to see its histogram")

    def _style(self) -> dict:
        t = theme.tokens()
        self.fig.set_facecolor(t["mpl_bg"])
        ax = self.ax
        ax.set_facecolor(t["mpl_bg"])
        for s in ax.spines.values():
            s.set_color(t["mpl_grid"])
        ax.tick_params(colors=t["text2"], labelsize=7.5)
        ax.xaxis.label.set_color(t["text2"])
        ax.yaxis.label.set_color(t["text2"])
        ax.grid(color=t["mpl_grid"], alpha=0.6, lw=0.6)
        return t

    def show_message(self, text: str) -> None:
        self.ax.clear()
        t = self._style()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.text(0.5, 0.5, text, ha="center", va="center", color=t["text2"], fontsize=9,
                     transform=self.ax.transAxes)
        self.draw_idle()

    def set_images(self, before: np.ndarray | None, after: np.ndarray | None = None,
                   before_label: str = "Original", after_label: str = "Processed",
                   threshold: int | None = None) -> None:
        self._last = (before, after, before_label, after_label, threshold)
        if before is None and after is None:
            self.show_message("No image")
            return
        self.ax.clear()
        t = self._style()
        x = np.arange(256)
        stats = []
        mask = self._brain_mask(before if before is not None else after)
        for img, lbl, col in ((before, before_label, t["accent"]), (after, after_label, t["accent2"])):
            if img is None:
                continue
            g = to_gray(img)
            if mask is not None and mask.shape == g.shape:
                g = g[mask]          # brain region only: the black background no longer hides the tissue
            h = np.bincount(g.ravel(), minlength=256)[:256]
            self.ax.fill_between(x, h, step="mid", alpha=0.30, color=col, lw=0)
            self.ax.plot(x, h, drawstyle="steps-mid", color=col, lw=1.0, label=lbl)
            stats.append(f"{lbl}: {int(g.min())}–{int(g.max())}, μ={g.mean():.1f}")
        if threshold is not None:
            self.ax.axvline(threshold, color=t["warning"], lw=1.2, ls="--", label=f"T = {threshold}")
        self.ax.set_xlim(0, 255)
        self.ax.set_xlabel("Intensity level (0–255)", fontsize=8)
        self.ax.set_ylabel("Pixel count", fontsize=8)
        leg = self.ax.legend(fontsize=7.5, frameon=False, loc="upper right")
        for txt in leg.get_texts():
            txt.set_color(t["text"])
        if mask is not None:
            stats.append("brain region only")
        self.ax.set_title("   ·   ".join(stats), fontsize=7.5, color=t["text2"], loc="left")
        self.fig.tight_layout(pad=0.6)
        self.draw_idle()

    brain_only = True

    def _brain_mask(self, img: np.ndarray | None) -> np.ndarray | None:
        if img is None or not self.brain_only:
            return None
        key = (id(img), img.shape, int(img.ravel()[::997].sum()))
        if getattr(self, "_mask_key", None) != key:
            from core.brain import auto_mask
            g = to_gray(img)
            m = auto_mask(g)
            self._mask_key, self._mask = key, (m if 0.02 < m.mean() < 0.98 else None)
        return self._mask

    def refresh_theme(self) -> None:
        b, a, bl, al, th = self._last
        if b is None and a is None:
            self.show_message("Load an image to see its histogram")
        else:
            self.set_images(b, a, bl, al, th)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        try:
            self.fig.tight_layout(pad=0.6)
        except Exception:
            pass
