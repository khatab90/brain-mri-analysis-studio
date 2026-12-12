"""Registry of processing stages and operations.

Every operation declares its parameters so the UI can build controls automatically,
and so the processing history / PDF report record exactly what was run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from core import (
    brain,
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
        Param("method", "Method", "choice", "Percentile 1–99 % (robust)",
              choices=("Percentile 1–99 % (robust)", "Min–max")),
        Param("brain_only", "Measure in brain only", "bool", True),
        Param("out_min", "Output minimum (a)", "int", 0, 0, 254, 1),
        Param("out_max", "Output maximum (b)", "int", 255, 1, 255, 1),
    ), short="Robust intensity stretch"),
    Operation("resize", "Resizing", "preprocessing", pre.resize, (
        Param("width", "Width", "int", 256, 16, 4096, 1, suffix=" px"),
        Param("height", "Height", "int", 256, 16, 4096, 1, suffix=" px"),
        Param("keep_aspect", "Maintain aspect ratio", "bool", True),
        Param("interpolation", "Interpolation", "choice", "Area (best for shrinking)",
              choices=tuple(pre.INTERPOLATIONS.keys())),
    ), short="Resample to a new size"),
    Operation("hist_eq", "Histogram Equalization", "enhancement", enh.histogram_equalization, (
        Param("brain_only", "Brain region only", "bool", True),
    ), short="CDF mapping"),
    Operation("clahe", "CLAHE", "enhancement", enh.clahe, (
        Param("clip_limit", "Clip limit", "float", 2.0, 0.5, 10.0, 0.1),
        Param("tile_grid", "Tile grid size", "int", 8, 1, 32, 1, suffix=" × n"),
        Param("brain_only", "Brain region only", "bool", True),
    ), short="Adaptive, contrast-limited equalization"),
    Operation("gamma", "Gamma Correction", "enhancement", brain.gamma_correction, (
        Param("gamma", "Gamma γ", "float", 0.8, 0.2, 3.0, 0.05),
    ), short="Power-law transform"),
    Operation("log", "Log Transform", "enhancement", brain.log_transform, short="Expands dark intensities"),
    Operation("unsharp", "Unsharp Mask / High-boost", "enhancement", brain.unsharp_mask, (
        Param("sigma", "Blur σ", "float", 2.0, 0.3, 10.0, 0.1),
        Param("amount", "Amount k", "float", 1.0, 0.1, 4.0, 0.1),
        Param("brain_only", "Brain region only", "bool", True),
    ), short="Sharpens tissue boundaries"),
    Operation("laplacian_sharpen", "Laplacian Sharpening", "enhancement", brain.laplacian_sharpen, (
        Param("neighbours", "Kernel", "choice", "8-neighbour", choices=("8-neighbour", "4-neighbour")),
        Param("strength", "Strength c", "float", 0.5, 0.1, 2.0, 0.05),
    ), short="g = I − c∇²I"),
    Operation("frequency", "Frequency-Domain Filter", "enhancement", brain.frequency_filter, (
        Param("filter_type", "Filter", "choice", "Butterworth", choices=("Butterworth", "Gaussian", "Ideal")),
        Param("band", "Type", "choice", "Low-pass", choices=("Low-pass", "High-pass")),
        Param("cutoff", "Cut-off D0", "float", 15.0, 1.0, 50.0, 0.5, suffix=" %"),
        Param("show", "Show", "choice", "Filtered image", choices=("Filtered image", "Fourier spectrum")),
    ), short="FFT filtering with spectrum"),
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
    Operation("nlmeans", "Non-Local Means", "noise", brain.nl_means, (
        Param("strength", "Strength h", "float", 10.0, 1.0, 40.0, 0.5),
        Param("template", "Patch size", "int", 7, 3, 15, 2, odd_only=True, suffix=" px"),
        Param("search", "Search window", "int", 21, 7, 41, 2, odd_only=True, suffix=" px"),
    ), short="Patch-based MRI denoising"),
    Operation("anisotropic", "Anisotropic Diffusion", "noise", brain.anisotropic_diffusion, (
        Param("iterations", "Iterations", "int", 15, 1, 60, 1),
        Param("kappa", "Edge threshold κ", "float", 20.0, 2.0, 100.0, 1.0),
        Param("lam", "Step λ", "float", 0.2, 0.05, 0.25, 0.01),
        Param("function", "Conduction", "choice", "Exponential (keeps edges)",
              choices=("Exponential (keeps edges)", "Rational (wide regions)")),
    ), short="Perona–Malik, edge-preserving"),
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
    Operation("log_edges", "Laplacian of Gaussian", "edges", brain.log_edges, (
        Param("sigma", "Gaussian σ", "float", 2.0, 0.5, 8.0, 0.1),
        Param("output", "Output", "choice", "Zero crossings", choices=("Zero crossings", "LoG response")),
    ), short="Second-derivative edges"),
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
    Operation("region_growing", "Region Growing", "components", brain.region_growing, (
        Param("seed_x", "Seed x", "int", 128, 0, 8192, 1, suffix=" px"),
        Param("seed_y", "Seed y", "int", 128, 0, 8192, 1, suffix=" px"),
        Param("tolerance", "Tolerance ±", "int", 12, 1, 120, 1),
        Param("connectivity", "Connectivity", "choice", "8-connected", choices=("8-connected", "4-connected")),
    ), short="Grow a region from a clicked seed"),
    Operation("kmeans", "K-means Clustering", "components", brain.kmeans_segmentation, (
        Param("clusters", "Clusters k", "int", 4, 2, 8, 1),
        Param("brain_only", "Brain region only", "bool", True),
        Param("output", "Output", "choice", "Colour label map",
              choices=("Colour label map", "Brightest cluster (mask)", "Darkest cluster (mask)")),
    ), short="Intensity clustering of tissues"),
    Operation("skull_strip", "Skull Stripping", "preprocessing", brain.skull_strip, (
        Param("erosion_pct", "Erosion", "float", 4.0, 1.0, 10.0, 0.5, suffix=" %"),
        Param("threshold_scale", "Threshold scale", "float", 1.0, 0.4, 1.8, 0.05),
        Param("output", "Output", "choice", "Brain only (skull removed)",
              choices=("Brain only (skull removed)", "Outline on image", "Brain mask")),
    ), short="Remove skull and background"),
    Operation("bias_correction", "Bias Field Correction", "preprocessing", brain.bias_correction, (
        Param("gamma_low", "γL (low freq.)", "float", 0.5, 0.1, 1.0, 0.05),
        Param("gamma_high", "γH (high freq.)", "float", 1.4, 1.0, 3.0, 0.05),
        Param("cutoff", "Cut-off D0", "float", 6.0, 1.0, 30.0, 0.5, suffix=" %"),
        Param("keep_background", "Keep background black", "bool", True),
    ), short="Homomorphic intensity-inhomogeneity correction"),
    Operation("window_level", "Window / Level", "preprocessing", brain.window_level, (
        Param("auto", "Auto (brain 1–99 %)", "bool", True),
        Param("level", "Level (centre)", "int", 110, 0, 255, 1),
        Param("width", "Width", "int", 160, 2, 255, 1),
    ), short="Radiology intensity windowing"),
    Operation("tophat", "Top-hat Contrast", "enhancement", brain.tophat_contrast, (
        Param("mode", "Mode", "choice", "Contrast (I + white − black)",
              choices=("Contrast (I + white − black)", "White top-hat (bright details)",
                       "Black top-hat (dark details)")),
        Param("kernel_size", "Element size", "int", 15, 3, 61, 2, odd_only=True, suffix=" px"),
    ), short="Morphological contrast enhancement"),
    Operation("preset_mri", "MRI Enhancement Preset", "enhancement", brain.mri_enhancement_preset, (
        Param("skull_strip_first", "Skull stripping first", "bool", True),
        Param("denoise_strength", "Denoise strength h", "float", 8.0, 1.0, 30.0, 0.5),
        Param("clahe_clip", "CLAHE clip limit", "float", 2.0, 0.5, 8.0, 0.1),
    ), short="Skull strip → bias correction → NLM → CLAHE"),
    Operation("asymmetry", "Asymmetry Map", "components", brain.asymmetry_map, (
        Param("midline", "Midline", "choice", "Brain centre", choices=("Brain centre", "Image centre")),
        Param("smoothing", "Smoothing σ", "float", 3.0, 0.5, 10.0, 0.5),
        Param("output", "Output", "choice", "Overlay", choices=("Overlay", "Asymmetry map")),
    ), short="Left–right difference (axial slices)"),
]}

STAGES: tuple[Stage, ...] = (
    Stage("acquisition", 1, "Image Acquisition", "acquisition", ("acquisition",)),
    Stage("preprocessing", 2, "Preprocessing", "preprocess", ("grayscale", "normalize", "resize", "skull_strip",
                                                                 "bias_correction", "window_level")),
    Stage("enhancement", 3, "Image Enhancement", "enhance", ("hist_eq", "clahe", "gamma", "log", "unsharp",
                                                              "laplacian_sharpen", "frequency", "tophat",
                                                              "preset_mri")),
    Stage("noise", 4, "Noise Reduction", "filter", ("gaussian", "median", "bilateral", "nlmeans", "anisotropic")),
    Stage("edges", 5, "Edge Detection", "edges", ("sobel", "canny", "log_edges")),
    Stage("threshold", 6, "Thresholding", "threshold", ("binary_threshold", "otsu")),
    Stage("morphology", 7, "Morphological Operations", "morphology", ("erosion", "dilation", "opening", "closing")),
    Stage("components", 8, "Connected Components", "components", ("connected_components", "region_growing",
                                                                   "kmeans", "asymmetry")),
    Stage("ai", 9, "AI Classification", "ai", page="ai"),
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
