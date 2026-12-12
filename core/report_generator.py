"""PDF report generation (ReportLab).

The report separates three kinds of information clearly:
  1. traditional image-processing results,
  2. model predictions (ConvNeXt V2 classifier) — never presented as ground truth or diagnosis,
  3. ground-truth-based evaluation of DIP masks (only if a reference mask was supplied).
"""
from __future__ import annotations

import datetime as _dt
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from utils.image_conversion import to_bgr
from utils.paths import APP_DISPLAY_NAME, APP_VERSION, asset_path

ACCENT = colors.HexColor("#1D4ED8")
MUTED = colors.HexColor("#475569")
LIGHT = colors.HexColor("#E2E8F0")

_FONT, _FONT_BOLD = "Helvetica", "Helvetica-Bold"


def _register_fonts() -> None:
    global _FONT, _FONT_BOLD
    try:
        reg = asset_path("fonts", "DejaVuSans.ttf")
        bold = asset_path("fonts", "DejaVuSans-Bold.ttf")
        if reg.exists() and bold.exists():
            if "DejaVuSans" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("DejaVuSans", str(reg)))
                pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold)))
            _FONT, _FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"
    except Exception:
        _FONT, _FONT_BOLD = "Helvetica", "Helvetica-Bold"


@dataclass
class ReportImage:
    title: str
    image: np.ndarray
    caption: str = ""


@dataclass
class ReportData:
    image_info: dict[str, str]
    history_rows: list[dict[str, str]]                 # operation, params, time, status
    images: list[ReportImage] = field(default_factory=list)
    model_info: dict[str, str] | None = None
    model_state: str = ""
    classification: dict[str, str] | None = None       # summary values
    probabilities: list[dict[str, str]] = field(default_factory=list)
    evaluation: dict[str, str] | None = None           # only with a ground-truth mask
    evaluation_note: str = ""
    histogram_png: bytes | None = None
    generated: _dt.datetime = field(default_factory=_dt.datetime.now)


def _esc(text: Any) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _png_flowable(img: np.ndarray, max_w: float, max_h: float) -> Image:
    bgr = to_bgr(img) if img.ndim == 3 else img
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise IOError("Could not encode image for the report.")
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h)
    return Image(io.BytesIO(buf.tobytes()), width=w * scale, height=h * scale)


def generate_report(path: str | Path, data: ReportData) -> Path:
    _register_fonts()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=styles["Normal"], fontName=_FONT, fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=base, fontSize=8, leading=10.5, textColor=MUTED)
    h1 = ParagraphStyle("h1", parent=base, fontName=_FONT_BOLD, fontSize=20, leading=24, textColor=ACCENT)
    h2 = ParagraphStyle("h2", parent=base, fontName=_FONT_BOLD, fontSize=13, leading=17, textColor=ACCENT,
                        spaceBefore=10, spaceAfter=5)
    cap = ParagraphStyle("cap", parent=small, alignment=TA_CENTER)
    cell = ParagraphStyle("cell", parent=base, fontSize=8.5, leading=11)
    cell_b = ParagraphStyle("cellb", parent=cell, fontName=_FONT_BOLD)

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                            title=f"{APP_DISPLAY_NAME} – Analysis Report", author=APP_DISPLAY_NAME)
    width = A4[0] - doc.leftMargin - doc.rightMargin

    def kv_table(d: dict[str, Any], col1: float = 0.36) -> Table:
        rows = [[Paragraph(_esc(k), cell_b), Paragraph(_esc(v), cell)] for k, v in d.items()]
        t = Table(rows, colWidths=[width * col1, width * (1 - col1)])
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, LIGHT),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return t

    def grid_table(header: list[str], rows: list[list[Any]], widths: list[float]) -> Table:
        body = [[Paragraph(_esc(h), cell_b) for h in header]]
        body += [[Paragraph(_esc(c), cell) for c in r] for r in rows]
        t = Table(body, colWidths=[width * w for w in widths], repeatRows=1)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, LIGHT),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DBEAFE")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return t

    story: list[Any] = []
    story.append(Paragraph(APP_DISPLAY_NAME, h1))
    story.append(Paragraph("Digital Image Processing &amp; ConvNeXt V2 Tumour Classification — Analysis Report", base))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"Generated: {data.generated:%Y-%m-%d %H:%M:%S} · Application version {APP_VERSION}", small))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Notice:</b> Academic/educational output. Model predictions are not ground truth and are not a "
        "medical diagnosis. No clinical interpretation is provided.", small))

    story.append(Paragraph("1. Image information", h2))
    story.append(kv_table(data.image_info))

    story.append(Paragraph("2. Processing operations applied", h2))
    if data.history_rows:
        rows = [[str(i + 1), r.get("operation", ""), r.get("params", ""), r.get("time", ""), r.get("status", "")]
                for i, r in enumerate(data.history_rows)]
        story.append(grid_table(["#", "Operation", "Parameters", "Time", "Status"], rows,
                                [0.05, 0.22, 0.47, 0.12, 0.14]))
    else:
        story.append(Paragraph("No traditional processing operation was applied.", base))

    if data.histogram_png:
        story.append(Spacer(1, 6))
        img = Image(io.BytesIO(data.histogram_png))
        ratio = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight = width * 0.85, width * 0.85 * ratio
        story.append(KeepTogether([img, Paragraph("Grayscale histogram: original vs. final processed image", cap)]))

    story.append(Paragraph("3. AI model information", h2))
    if data.model_info:
        story.append(kv_table(data.model_info))
        story.append(Paragraph("The classifier was fine-tuned on three public Kaggle brain-MRI datasets "
                               "(4 classes). It assigns ONE class to the whole slice; it does not outline the "
                               "tumour. Images unlike its training data (other MRI sequences, other scanners) may "
                               "be classified unreliably.", small))
    else:
        story.append(Paragraph(f"Model not available: {_esc(data.model_state or 'not loaded')}.", base))

    story.append(Paragraph("4. Classification result (model prediction)", h2))
    if data.classification:
        story.append(kv_table(data.classification))
        if data.probabilities:
            story.append(Spacer(1, 4))
            rows = [[p["class"], p["probability"]] for p in data.probabilities]
            story.append(grid_table(["Class", "Probability"], rows, [0.5, 0.5]))
        story.append(Paragraph("Probabilities are the model's softmax output, not a clinical likelihood. The Grad-CAM "
                               "map shows which regions increased the score of the predicted class; it is an "
                               "explanation aid, not a segmentation.", small))
    else:
        story.append(Paragraph("The classifier was not run for this image.", base))

    story.append(Paragraph("5. Ground-truth-based evaluation (DIP segmentation)", h2))
    if data.evaluation:
        story.append(kv_table(data.evaluation))
    story.append(Paragraph(_esc(data.evaluation_note) if data.evaluation_note else
                           "No reference (ground-truth) mask was supplied, so Dice and IoU were not computed. "
                           "These metrics require expert reference annotations.", base))

    if data.images:
        story.append(PageBreak())
        story.append(Paragraph("6. Selected output images", h2))
        col_w = (width - 0.6 * cm) / 2
        cells, row = [], []
        for ri in data.images:
            block = [_png_flowable(ri.image, col_w, 7.2 * cm),
                     Paragraph(f"<b>{_esc(ri.title)}</b>" + (f"<br/>{_esc(ri.caption)}" if ri.caption else ""), cap)]
            row.append(block)
            if len(row) == 2:
                cells.append(row)
                row = []
        if row:
            row.append("")
            cells.append(row)
        t = Table(cells, colWidths=[col_w + 0.3 * cm] * 2)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
        story.append(t)

    def on_page(canvas, doc_):
        canvas.saveState()
        canvas.setFont(_FONT, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(doc.leftMargin, 1.0 * cm, f"{APP_DISPLAY_NAME} — {data.generated:%Y-%m-%d %H:%M}")
        canvas.drawRightString(A4[0] - doc.rightMargin, 1.0 * cm, f"Page {doc_.page}")
        canvas.setStrokeColor(ACCENT)
        canvas.setLineWidth(1.2)
        canvas.line(doc.leftMargin, A4[1] - 1.2 * cm, A4[0] - doc.rightMargin, A4[1] - 1.2 * cm)
        canvas.restoreState()

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return path


def histogram_png(original: np.ndarray, processed: np.ndarray | None, light: bool = True) -> bytes:
    """Render a before/after grayscale histogram with Matplotlib (Agg) and return PNG bytes."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from utils.image_conversion import to_gray

    fig = Figure(figsize=(8, 3), dpi=130)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    x = np.arange(256)
    h0 = np.bincount(to_gray(original).ravel(), minlength=256)
    ax.fill_between(x, h0, step="mid", alpha=0.35, color="#3B82F6", label="Original")
    ax.plot(x, h0, color="#1D4ED8", lw=0.8, drawstyle="steps-mid")
    if processed is not None:
        h1 = np.bincount(to_gray(processed).ravel(), minlength=256)
        ax.fill_between(x, h1, step="mid", alpha=0.35, color="#06B6D4", label="Processed")
        ax.plot(x, h1, color="#0E7490", lw=0.8, drawstyle="steps-mid")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity level (0–255)")
    ax.set_ylabel("Pixel count")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
