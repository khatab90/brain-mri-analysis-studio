"""Layout audit: opens the real app at Windows screen sizes / scaling and checks every page.

Logical (device-independent) window size = physical resolution / scale, minus the Windows
taskbar (48 px) and title bar (31 px). Qt lays out in logical pixels, so these sizes reproduce
what a maximised window looks like at each resolution and scale factor.

Checks on every visible widget of every page:
  * text clipped on buttons / non-wrapping labels / combo boxes
  * widgets cut off horizontally by an ancestor (never acceptable)
  * widgets cut off vertically without a scroll area that can reveal them
  * horizontal scroll bars shown
  * page minimum size larger than the space available (causes overlap)

Usage: python tests/layout_audit.py [out_dir] [--pages a,b] [--sizes all|min]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPoint, QRect, Qt  # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea, QComboBox, QLabel, QScrollArea,  # noqa: E402
                               QWidget)

TASKBAR, TITLEBAR = 48, 31

# (name, physical W, physical H, scale) — scale options Windows offers for each resolution
CONFIGS = [
    ("1280x720@100", 1280, 720, 1.00), ("1280x720@125", 1280, 720, 1.25),
    ("1366x768@100", 1366, 768, 1.00), ("1366x768@125", 1366, 768, 1.25),
    ("1600x900@100", 1600, 900, 1.00), ("1600x900@125", 1600, 900, 1.25), ("1600x900@150", 1600, 900, 1.50),
    ("1920x1080@100", 1920, 1080, 1.00), ("1920x1080@125", 1920, 1080, 1.25),
    ("1920x1080@150", 1920, 1080, 1.50),
]


def logical_size(w: int, h: int, s: float) -> tuple[int, int]:
    return int(w / s), int(h / s) - TASKBAR - TITLEBAR


def _visible_rect(w: QWidget, top: QWidget) -> QRect:
    r = QRect(w.mapTo(top, QPoint(0, 0)), w.size())
    p = w.parentWidget()
    while p is not None and p is not top:
        pr = QRect(p.mapTo(top, QPoint(0, 0)), p.size())
        r = r.intersected(pr)
        p = p.parentWidget()
    return r.intersected(QRect(QPoint(0, 0), top.size()))


def _in_scroll(w: QWidget) -> bool:
    p = w.parentWidget()
    while p is not None:
        if isinstance(p, QAbstractScrollArea):
            return True
        p = p.parentWidget()
    return False


def _text_width(w: QWidget, text: str) -> int:
    return w.fontMetrics().horizontalAdvance(text)


def audit_page(page: QWidget, top: QWidget) -> list[str]:
    issues: list[str] = []
    avail = page.size()
    msh = page.minimumSizeHint()
    if msh.width() > avail.width() + 1:
        issues.append(f"page needs min width {msh.width()} > available {avail.width()} (overlap/cut-off)")
    if msh.height() > avail.height() + 1:
        issues.append(f"page needs min height {msh.height()} > available {avail.height()}")
    for w in page.findChildren(QWidget):
        if not w.isVisibleTo(page) or w.width() <= 2 or w.height() <= 2:
            continue
        name = f"{type(w).__name__}"
        # --- text clipping ---
        if isinstance(w, QAbstractButton) and w.text():
            need = w.sizeHint().width()
            if need > w.width() + 2:
                issues.append(f"button text clipped: '{w.text().strip()[:40]}' needs {need}px has {w.width()}px")
        elif isinstance(w, QLabel) and type(w).__name__ != "ElidedLabel" and w.text() and not w.wordWrap() \
                and w.pixmap().isNull():
            txt = w.text()
            if "<" not in txt:   # plain text only
                lines = txt.split("\n")
                need = max(_text_width(w, ln) for ln in lines) + w.contentsMargins().left() + \
                    w.contentsMargins().right()
                if need > w.width() + 3:
                    issues.append(f"label clipped: '{txt.strip()[:40]}' needs {need}px has {w.width()}px")
        elif isinstance(w, QLabel) and w.wordWrap() and w.text() and w.pixmap().isNull():
            if w.minimumSizeHint().width() > w.width() + 3:
                issues.append(f"wrapped label has an unbreakable word wider than the label: "
                              f"'{w.text().strip()[:40]}' needs {w.minimumSizeHint().width()}px has {w.width()}px")
        elif isinstance(w, QComboBox) and type(w).__name__ != "ElidedCombo" and w.currentText():
            if _text_width(w, w.currentText()) + 34 > w.width() + 3:
                issues.append(f"combo text clipped: '{w.currentText()[:40]}' ({w.width()}px)")
        # --- cut off by ancestors ---
        vis = _visible_rect(w, top)
        if vis.width() < w.width() - 2 and vis.width() > 0 or (vis.width() <= 0 and not _in_scroll(w)):
            if not _in_scroll(w) or vis.width() < w.width() - 2:
                issues.append(f"{name} cut off horizontally ({vis.width()}/{w.width()}px) "
                              f"{getattr(w, 'text', lambda: '')()[:30] if hasattr(w, 'text') else ''}")
        if vis.height() < w.height() - 2 and not _in_scroll(w):
            issues.append(f"{name} cut off vertically ({vis.height()}/{w.height()}px)")
        if type(w).__name__ == "SidePanel" and w.widget() is not None:
            needs_scroll = w.widget().height() > w.viewport().height() + 4
            par = w.parentWidget()
            kids = [c for c in par.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)
                    if c.isVisible()] if par is not None else []
            lay = par.layout() if par is not None else None
            used = sum(c.height() for c in kids) + (lay.spacing() * max(0, len(kids) - 1) if lay else 0) + \
                (lay.contentsMargins().top() + lay.contentsMargins().bottom() if lay else 0)
            free = (par.height() - used) if par is not None else 0
            if needs_scroll and free > 8 and w.maximumHeight() > w.height() + 8:
                issues.append(f"side panel scrolls ({w.height()}px shown, content {w.widget().height()}px) "
                              "although more space is allowed")
        if isinstance(w, QAbstractScrollArea) and w.horizontalScrollBar().isVisible() and \
                not type(w).__name__.endswith("View") and not hasattr(w, "zoom"):
            issues.append(f"horizontal scroll bar visible on {name}")
    # de-duplicate
    seen, out = set(), []
    for i in issues:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def run(out_dir: Path, configs=CONFIGS, pages: list[str] | None = None, image: str | None = None,
        with_model: bool = True) -> dict:
    from tests.gui_helpers import app, make_window, wait, wait_pools, wait_until, grab
    from core.segmentation import ModelState

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_settings"
    tmp.mkdir(exist_ok=True)
    win, state = make_window(tmp / "settings.json")
    if with_model:
        wait_until(lambda: state.model.state not in (ModelState.LOADING, ModelState.NOT_CHECKED), 120)
    if image:
        win.open_image_path(image)
        wait(200)
        populate(win, state)
    report: dict = {}
    keys = pages or list(win.pages.keys())
    for name, W, H, s in configs:
        lw, lh = logical_size(W, H, s)
        win.showNormal()
        win.resize(lw, lh)
        wait(150)
        for key in keys:
            win.navigate(key, animate=False)
            wait(220)
            page = win.pages[key]
            issues = audit_page(page, win)
            issues += [f"window: {i}" for i in audit_nav(win)]
            report[(name, key)] = issues
            grab(win, out_dir / f"{name}_{key}.png")
    return report


def audit_nav(win) -> list[str]:
    return audit_page(win.nav, win) if hasattr(win, "nav") else []


def populate(win, state) -> None:
    """Run a typical workflow so every page shows real content."""
    from tests.gui_helpers import wait, wait_pools, wait_until
    proc = win.pages.get("processing")
    if proc is not None and hasattr(proc, "run_operation_for_test"):
        for op, params in (("clahe", {"clip_limit": 2.5}), ("gaussian", {}), ("otsu", {}), ("opening", {})):
            proc.run_operation_for_test(op, params)
            wait_pools()
    elif proc is not None:
        for st, op, pr in (("enhancement", "clahe", {"clip_limit": 2.5}), ("noise", "gaussian", {}),
                           ("threshold", "otsu", {}), ("morphology", "opening", {})):
            proc.select_stage(st)
            proc.select_operation(op)
            proc.params.set_values(pr)
            proc.apply()
            wait_pools()
    if state.model.ready:
        y = win.pages["yolo"]
        y.run_inference()
        wait_until(lambda: state.segmentation is not None, 60)
    wait(200)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path("layout_audit")
    img = os.environ.get("AUDIT_IMAGE")
    rep = run(out, image=img)
    total = 0
    for (cfg, page), issues in rep.items():
        if issues:
            total += len(issues)
            print(f"\n[{cfg}] {page}: {len(issues)} issue(s)")
            for i in issues[:12]:
                print("   -", i)
    print(f"\nTOTAL ISSUES: {total} across {len(rep)} page/size combinations")
