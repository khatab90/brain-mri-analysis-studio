"""Registry of processing stages and operations.

Every operation declares its parameters so the UI can build controls automatically,
and so the processing history / PDF report record exactly what was run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from core import (
    connected_components as cc,
    edge_detection as edge,
    enhancement as enh,
    filtering as filt,
    morphology as morph,
    preprocessing as pre,
    thresholding as thr,
)


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str                      # "int" | "float" | "choice" | "bool"
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    odd_only: bool = False
    suffix: str = ""
    help: str = ""


@dataclass(frozen=True)
class Operation:
    id: str
    name: str
    stage: str
    func: Callable
    params: tuple[Param, ...] = ()
    live_preview: bool = True      # fast enough to preview while dragging sliders
    short: str = ""

    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}

    def run(self, img, params: dict[str, Any] | None = None):
        kwargs = self.defaults()
        if params:
            kwargs.update({k: v for k, v in params.items() if k in kwargs})
        return self.func(img, **kwargs)


@dataclass(frozen=True)
class Stage:
    id: str
    number: int
    name: str
    icon: str
    operations: tuple[str, ...] = field(default_factory=tuple)
    page: str | None = None        # navigates to another page instead of local operations


_KSHAPES = ("Ellipse", "Rectangle", "Cross")


def _morph_params() -> tuple[Param, ...]:
    return (
        Param("kernel_shape", "Kernel shape", "choice", "Ellipse", choices=_KSHAPES),
        Param("kernel_size", "Kernel size", "int", 5, 1, 31, 1, suffix=" px"),
        Param("iterations", "Iterations", "int", 1, 1, 10, 1),
    )


OPERATIONS: dict[str, Operation] = {op.id: op for op in [
    Operation("acquisition", "Inspect Original", "acquisition", pre.acquisition,
              short="Copy of the original with its statistics"),
    Operation("grayscale", "Grayscale Conversion", "preprocessing", pre.grayscale, (
        Param("method", "Method", "choice", "Luminance (BT.601)",
              choices=("Luminance (BT.601)", "Average (R+G+B)/3")),
    ), short="RGB → single channel"),
    Operation("normalize", "Normalization", "preprocessing", pre.normalize, (
        Param("out_min", "Output minimum (a)", "int", 0, 0, 254, 1),
        Param("out_max", "Output maximum (b)", "int", 255, 1, 255, 1),
    ), short="Min–max intensity stretch"),
    Operation("resize", "Resizing", "preprocessing", pre.resize, (
        Param("width", "Width", "int", 256, 16, 4096, 1, suffix=" px"),
        Param("height", "Height", "int", 256, 16, 4096, 1, suffix=" px"),
        Param("keep_aspect", "Maintain aspect ratio", "bool", True),
        Param("interpolation", "Interpolation", "choice", "Area (best for shrinking)",
              choices=tuple(pre.INTERPOLATIONS.keys())),
    ), short="Resample to a new size"),
    Operation("hist_eq", "Histogram Equalization", "enhancement", enh.histogram_equalization,
              short="Global CDF mapping"),
    Operation("clahe", "CLAHE", "enhancement", enh.clahe, (
        Param("clip_limit", "Clip limit", "float", 2.0, 0.5, 10.0, 0.1),
        Param("tile_grid", "Tile grid size", "int", 8, 1, 32, 1, suffix=" × n"),
    ), short="Adaptive, contrast-limited equalization"),
    Operation("gaussian", "Gaussian Filter", "noise", filt.gaussian, (
        Param("kernel_size", "Kernel size", "int", 5, 1, 31, 2, odd_only=True, suffix=" px"),
        Param("sigma", "Sigma σ", "float", 1.0, 0.1, 10.0, 0.1),
    ), short="Linear weighted smoothing"),
    Operation("median", "Median Filter", "noise", filt.median, (
        Param("kernel_size", "Kernel size", "int", 5, 3, 31, 2, odd_only=True, suffix=" px"),
    ), short="Rank filter, removes impulse noise"),
    Operation("bilateral", "Bilateral Filter", "noise", filt.bilateral, (
        Param("diameter", "Diameter", "int", 9, 1, 25, 1, suffix=" px"),
        Param("sigma_color", "Sigma colour", "float", 75.0, 1.0, 250.0, 1.0),
        Param("sigma_space", "Sigma space", "float", 75.0, 1.0, 250.0, 1.0),
    ), short="Edge-preserving smoothing"),
    Operation("sobel", "Sobel Operator", "edges", edge.sobel, (
        Param("direction", "Gradient", "choice", "Combined (magnitude)",
              choices=("Combined (magnitude)", "Horizontal (Gx)", "Vertical (Gy)")),
        Param("kernel_size", "Kernel size", "choice", "3", choices=("1", "3", "5", "7")),
    ), short="First-derivative gradients"),
    Operation("canny", "Canny Edge Detection", "edges", edge.canny, (
        Param("lower", "Lower threshold", "int", 50, 0, 500, 1),
        Param("upper", "Upper threshold", "int", 150, 0, 500, 1),
        Param("aperture", "Aperture", "choice", "3", choices=("3", "5", "7")),
        Param("l2_gradient", "L2 gradient norm", "bool", False),
    ), short="Thin edges with hysteresis"),
    Operation("binary_threshold", "Binary Threshold", "threshold", thr.binary_threshold, (
        Param("threshold", "Threshold T", "int", 127, 0, 255, 1),
        Param("invert", "Invert", "bool", False),
    ), short="Manual global threshold"),
    Operation("otsu", "Otsu Threshold", "threshold", thr.otsu_threshold, (
        Param("invert", "Invert", "bool", False),
    ), short="Automatic threshold"),
    Operation("erosion", "Erosion", "morphology", morph.erosion, _morph_params(), short="Shrink"),
    Operation("dilation", "Dilation", "morphology", morph.dilation, _morph_params(), short="Grow"),
    Operation("opening", "Opening", "morphology", morph.opening, _morph_params(), short="Erode → dilate"),
    Operation("closing", "Closing", "morphology", morph.closing, _morph_params(), short="Dilate → erode"),
    Operation("connected_components", "Connected Components", "components", cc.connected_components, (
        Param("connectivity", "Connectivity", "choice", "8-connected", choices=("8-connected", "4-connected")),
        Param("min_area", "Minimum area", "int", 20, 0, 100000, 1, suffix=" px"),
        Param("draw_boxes", "Draw bounding boxes", "bool", True),
        Param("draw_labels", "Draw labels", "bool", True),
    ), short="Label connected regions"),
]}

STAGES: tuple[Stage, ...] = (
    Stage("acquisition", 1, "Image Acquisition", "acquisition", ("acquisition",)),
    Stage("preprocessing", 2, "Preprocessing", "preprocess", ("grayscale", "normalize", "resize")),
    Stage("enhancement", 3, "Image Enhancement", "enhance", ("hist_eq", "clahe")),
    Stage("noise", 4, "Noise Reduction", "filter", ("gaussian", "median", "bilateral")),
    Stage("edges", 5, "Edge Detection", "edges", ("sobel", "canny")),
    Stage("threshold", 6, "Thresholding", "threshold", ("binary_threshold", "otsu")),
    Stage("morphology", 7, "Morphological Operations", "morphology", ("erosion", "dilation", "opening", "closing")),
    Stage("components", 8, "Connected Components", "components", ("connected_components",)),
    Stage("yolo", 9, "YOLO Segmentation", "ai", page="yolo"),
    Stage("results", 10, "Results and Evaluation", "results", page="results"),
)
STAGE_BY_ID = {s.id: s for s in STAGES}


def coerce_params(op: Operation, values: dict[str, Any]) -> dict[str, Any]:
    """Convert UI values to the types the algorithm functions expect."""
    out: dict[str, Any] = {}
    for p in op.params:
        v = values.get(p.key, p.default)
        if p.kind == "int":
            v = int(v)
            if p.odd_only and v % 2 == 0:
                v += 1
        elif p.kind == "float":
            v = float(v)
        elif p.kind == "bool":
            v = bool(v)
        elif p.kind == "choice":
            v = str(v)
            if p.key in ("kernel_size", "aperture"):
                v = int(v)  # numeric choices
        out[p.key] = v
    return out
