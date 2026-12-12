"""ConvNeXt V2 Tiny brain-tumour classification with Grad-CAM.

Model: ConvNeXt V2 Tiny (timm ``convnextv2_tiny``, ImageNet-22k/1k pretrained) fine-tuned by the
project owner in Google Colab on three public Kaggle brain-MRI datasets, 4 classes:
glioma, meningioma, no tumour, pituitary tumour. Best epoch chosen on validation macro-F1.

Rules:
* the trained weights are only loaded, never trained or modified;
* nothing is downloaded automatically (the network is created with pretrained=False);
* preprocessing reproduces the training pipeline exactly:
  8-bit grayscale -> zero-pad to a square (centred) -> 256 x 256 Lanczos -> 224 x 224
  antialiased bilinear -> /255 -> 3 identical channels -> ImageNet mean/std;
* the model is a classifier: it predicts the tumour TYPE of the whole slice. It does not outline
  the tumour. Grad-CAM shows which image regions drove the decision — it is not a segmentation.
"""
from __future__ import annotations

import hashlib
import importlib.util
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.image_conversion import to_bgr
from utils.paths import MODEL_FILENAME, candidate_model_paths

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No Tumor",
           "pituitary": "Pituitary Tumor"}
CLASS_COLORS_BGR = {"glioma": (68, 68, 239), "meningioma": (11, 158, 245), "notumor": (94, 197, 34),
                    "pituitary": (247, 85, 168)}
TIMM_ARCH = "convnextv2_tiny"
CACHE_SIZE = 256
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Test-set results reported by the training run (1,042 unique images, de-duplicated split).
REPORTED_TEST = {"accuracy": 0.9808, "macro_f1": 0.9808, "roc_auc": 0.9962, "n": 1042,
                 "accuracy_ci95": (0.9722, 0.9894), "best_epoch": 9}
TRAINING_DATASETS = ["masoudnickparvar/brain-tumor-mri-dataset",
                     "iashiqul/mri-image-based-brain-tumor-classification",
                     "iashiqul/brain-tumor-mri-image-classification"]


class ModelState(str, Enum):
    NOT_CHECKED = "Not checked"
    MISSING_WEIGHTS = "Weights missing"
    MISSING_LIBRARIES = "Libraries missing"
    LOADING = "Loading…"
    READY = "Ready"
    ERROR = "Error"


@dataclass
class ModelInfo:
    weights_path: Path | None = None
    weights_size: int = 0
    weights_sha256: str = ""
    classes: list[str] = field(default_factory=list)
    device: str = ""
    device_name: str = ""
    torch_version: str = ""
    timm_version: str = ""
    cuda_available: bool = False
    load_ms: float = 0.0
    params_m: float = 0.0
    stored_precision: str = ""
    architecture: str = "ConvNeXt V2 Tiny"

    def as_dict(self) -> dict[str, str]:
        return {
            "Model": f"{self.architecture} (4-class tumour classifier)",
            "Weights file": str(self.weights_path) if self.weights_path else "—",
            "Weights size": f"{self.weights_size / 1e6:.1f} MB" if self.weights_size else "—",
            "Stored precision": self.stored_precision or "—",
            "Parameters": f"{self.params_m:.1f} M" if self.params_m else "—",
            "Classes": ", ".join(DISPLAY.get(c, c) for c in self.classes) or "—",
            "Input": f"{IMG_SIZE} × {IMG_SIZE}, grayscale → 3 channels",
            "Inference device": self.device_name or self.device or "—",
            "CUDA available": "Yes" if self.cuda_available else "No",
            "PyTorch": self.torch_version or "—",
            "timm": self.timm_version or "—",
            "Load time (incl. warm-up)": f"{self.load_ms:.0f} ms" if self.load_ms else "—",
            "Reported test accuracy": f"{REPORTED_TEST['accuracy'] * 100:.2f} % "
                                      f"(n = {REPORTED_TEST['n']}, training run)",
        }


@dataclass
class ClassificationResult:
    probs: np.ndarray                    # (4,) softmax probabilities, order = classes
    classes: list[str]
    cam: np.ndarray | None               # float32 (H, W) in [0, 1] at original resolution, or None
    cam_class: int                       # class index the Grad-CAM explains
    image_shape: tuple[int, int]
    inference_ms: float
    cam_ms: float
    device: str

    @property
    def pred_index(self) -> int:
        return int(np.argmax(self.probs))

    @property
    def pred_class(self) -> str:
        return self.classes[self.pred_index]

    @property
    def pred_label(self) -> str:
        return DISPLAY.get(self.pred_class, self.pred_class)

    @property
    def confidence(self) -> float:
        return float(self.probs[self.pred_index])

    @property
    def is_tumour(self) -> bool:
        return self.pred_class != "notumor"

    def ranked(self) -> list[tuple[str, float]]:
        order = np.argsort(-self.probs)
        return [(DISPLAY.get(self.classes[i], self.classes[i]), float(self.probs[i])) for i in order]

    def margin(self) -> float:
        s = np.sort(self.probs)[::-1]
        return float(s[0] - s[1]) if len(s) > 1 else float(s[0])


# ---------------------------------------------------------------- preprocessing
def to_gray_l(image: np.ndarray) -> np.ndarray:
    """8-bit grayscale exactly like PIL ``convert('L')`` (used in training)."""
    from PIL import Image
    if image.ndim == 2:
        return np.ascontiguousarray(image.astype(np.uint8))
    bgr = to_bgr(image)
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    return np.asarray(Image.fromarray(rgb, "RGB").convert("L"))


def square_resize(gray: np.ndarray, size: int = CACHE_SIZE) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Centre the image on a black square canvas, then Lanczos-resize. Returns (img, (s, x0, y0))."""
    from PIL import Image
    h, w = gray.shape
    s = max(h, w)
    canvas = Image.new("L", (s, s), 0)
    x0, y0 = (s - w) // 2, (s - h) // 2
    canvas.paste(Image.fromarray(gray, "L"), (x0, y0))
    return np.asarray(canvas.resize((size, size), Image.Resampling.LANCZOS)), (s, x0, y0)


def model_input(image: np.ndarray):
    """Image -> normalised float tensor (1, 3, 224, 224) plus padding geometry and the 224 view."""
    import torch
    from torchvision.transforms.v2 import functional as TF
    gray = to_gray_l(image)
    g256, geom = square_resize(gray)
    x = torch.from_numpy(np.array(g256, dtype=np.uint8)).unsqueeze(0).unsqueeze(0)      # uint8 (1,1,256,256)
    x = TF.resize(x, [IMG_SIZE], antialias=True)                                       # uint8 (1,1,224,224)
    view = x[0, 0].numpy().copy()
    xf = x.float().div(255.0).expand(-1, 3, -1, -1)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return ((xf - mean) / std).contiguous(), geom, view


def cam_to_original(cam224: np.ndarray, geom: tuple[int, int, int], shape: tuple[int, int]) -> np.ndarray:
    s, x0, y0 = geom
    h, w = shape
    big = cv2.resize(cam224.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)
    return np.clip(big[y0:y0 + h, x0:x0 + w], 0.0, 1.0)


# ---------------------------------------------------------------- rendering
def heatmap_image(cam: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(np.clip(cam * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)


def render_overlay(image: np.ndarray, result: ClassificationResult, opacity: float = 0.45,
                   outline: bool = False, outline_level: float = 0.5, draw_label: bool = True) -> np.ndarray:
    base = to_bgr(image).copy()
    h, w = base.shape[:2]
    if result.cam is not None:
        heat = heatmap_image(result.cam)
        a = float(np.clip(opacity, 0.0, 1.0))
        weight = (result.cam[..., None] ** 0.5) * a          # stronger where attention is high
        base = (base.astype(np.float32) * (1 - weight) + heat.astype(np.float32) * weight).astype(np.uint8)
        if outline:
            m = (result.cam >= float(outline_level)).astype(np.uint8)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(base, contours, -1, (255, 255, 255), max(1, round(min(h, w) / 300)), cv2.LINE_AA)
    if draw_label:
        c = CLASS_COLORS_BGR.get(result.pred_class, (200, 200, 200))
        thick = max(1, round(min(h, w) / 500))
        scale = max(0.3, min(h, w) / 1100)
        text = f"{result.pred_label} {result.confidence * 100:.1f}%"
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.rectangle(base, (4, 4), (4 + tw + 8, 4 + th + bl + 6), c, -1)
        cv2.putText(base, text, (8, 4 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)
    return base


def attention_mask(result: ClassificationResult, level: float = 0.5) -> np.ndarray | None:
    if result.cam is None:
        return None
    return ((result.cam >= float(level)).astype(np.uint8)) * 255


def probability_chart(result: ClassificationResult, width: int = 640, height: int = 300) -> np.ndarray:
    """Simple horizontal bar chart of the four probabilities as a BGR image (for export / report)."""
    img = np.full((height, width, 3), 255, np.uint8)
    n = len(result.classes)
    top, row = 20, (height - 30) // n
    left = 190
    for i, c in enumerate(result.classes):
        y = top + i * row
        p = float(result.probs[i])
        cv2.putText(img, DISPLAY.get(c, c), (10, y + row // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (40, 40, 40), 1, cv2.LINE_AA)
        cv2.rectangle(img, (left, y + 6), (width - 90, y + row - 6), (235, 235, 235), -1)
        x1 = left + int((width - 90 - left) * p)
        cv2.rectangle(img, (left, y + 6), (max(left + 1, x1), y + row - 6), CLASS_COLORS_BGR.get(c, (150, 150, 150)), -1)
        cv2.putText(img, f"{p * 100:.1f}%", (width - 82, y + row // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (40, 40, 40), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- environment
def check_libraries() -> tuple[bool, str]:
    missing = [m for m in ("torch", "torchvision", "timm") if importlib.util.find_spec(m) is None]
    if missing:
        return False, f"Missing Python packages: {', '.join(missing)}. Install them with requirements.txt."
    return True, "PyTorch, torchvision and timm are available."


def setup_instructions() -> str:
    paths = "\n".join(f"  • {p}" for p in candidate_model_paths()[:2])
    return (
        f"The trained weights file '{MODEL_FILENAME}' was not found.\n\n"
        "1. Put the ConvNeXt V2 checkpoint (the bundled file, or the training run's best.pt)\n"
        f"   in the 'models' folder next to the application:\n{paths}\n"
        "   or choose the file / its folder in Settings → Model.\n"
        "2. Press “Reload model”.\n\n"
        "The application never downloads anything and works offline."
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path: Path) -> tuple[dict, dict]:
    """Return (state_dict, metadata). Accepts the bundled fp16 file or the training run's best.pt."""
    import torch
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 — best.pt from training also stores numpy metric values
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict):
        sd, meta = ck["model"], {k: v for k, v in ck.items() if k != "model"}
    elif isinstance(ck, dict) and all(hasattr(v, "shape") for v in ck.values()):
        sd, meta = ck, {}
    else:
        raise ValueError("The file is not a ConvNeXt V2 classification checkpoint (no 'model' state dict).")
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    return sd, meta


def build_model(num_classes: int = 4):
    import timm
    return timm.create_model(TIMM_ARCH, num_classes=num_classes, pretrained=False)


class GradCAM:
    """Grad-CAM on the last ConvNeXt stage (the same layer used in the training project)."""

    def __init__(self, model) -> None:
        self.model = model
        self.acts = None
        self.grads = None
        model.stages[-1].register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, class_idx: int | None = None):
        import torch
        import torch.nn.functional as F
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            idx = int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
            logits[0, idx].backward()
        acts, grads = self.acts.detach(), self.grads.detach()
        w = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        mx = float(cam.max())
        cam = cam / (mx + 1e-8) if mx > 0 else cam
        self.acts = self.grads = None
        return cam.detach().cpu().numpy().astype(np.float32), torch.softmax(logits.detach(), 1)[0].cpu().numpy(), idx


class ModelManager:
    """Owns the classifier. load() and predict() are blocking — call them from a worker thread."""

    def __init__(self) -> None:
        self.state = ModelState.NOT_CHECKED
        self.message = ""
        self.info = ModelInfo()
        self._model: Any = None
        self._cam: GradCAM | None = None
        self._classes: list[str] = list(CLASSES)

    def locate(self, custom: str | None = None) -> Path | None:
        for p in candidate_model_paths(custom):
            if p.is_file():
                return p
        return None

    def quick_check(self, custom: str | None = None) -> ModelState:
        path = self.locate(custom)
        if path is None:
            self.state, self.message = ModelState.MISSING_WEIGHTS, setup_instructions()
            self.info = ModelInfo()
            return self.state
        ok, msg = check_libraries()
        if not ok:
            self.state, self.message = ModelState.MISSING_LIBRARIES, msg
            return self.state
        self.info.weights_path, self.info.weights_size = path, path.stat().st_size
        self.state, self.message = ModelState.NOT_CHECKED, "Weights found. Model not loaded yet."
        return self.state

    @property
    def ready(self) -> bool:
        return self.state == ModelState.READY and self._model is not None

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    def load(self, custom: str | None = None, device_pref: str = "auto",
             weights_path: str | Path | None = None) -> ModelInfo:
        self._model = None
        self._cam = None
        path = Path(weights_path) if weights_path else self.locate(custom)
        if path is None or not path.is_file():
            self.state, self.message = ModelState.MISSING_WEIGHTS, setup_instructions()
            raise FileNotFoundError(self.message)
        ok, msg = check_libraries()
        if not ok:
            self.state, self.message = ModelState.MISSING_LIBRARIES, msg
            raise ImportError(msg)
        self.state = ModelState.LOADING
        t0 = time.perf_counter()
        try:
            import timm
            import torch

            sd, meta = load_checkpoint(path)
            classes = [str(c) for c in meta.get("classes", CLASSES)]
            if len(classes) != 4 or set(classes) != set(CLASSES):
                raise ValueError(f"Unexpected class list in checkpoint: {classes}")
            precision = str(next(iter(sd.values())).dtype).replace("torch.", "")
            model = build_model(len(classes))
            model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
            cuda = bool(torch.cuda.is_available())
            if device_pref == "cpu" or not cuda:
                device, device_name = "cpu", "CPU"
            else:
                device, device_name = "cuda:0", f"GPU – {torch.cuda.get_device_name(0)}"
            model = model.to(device).eval()
            with torch.no_grad():   # warm-up so the first reported time is representative
                model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device))
            self._model = model
            self._cam = GradCAM(model)
            self._classes = classes
            self.info = ModelInfo(
                weights_path=path, weights_size=path.stat().st_size, weights_sha256=sha256_file(path),
                classes=classes, device=device, device_name=device_name, torch_version=torch.__version__,
                timm_version=timm.__version__, cuda_available=cuda, load_ms=(time.perf_counter() - t0) * 1000,
                params_m=sum(p.numel() for p in model.parameters()) / 1e6, stored_precision=precision,
            )
            self.state, self.message = ModelState.READY, f"Model loaded on {device_name}."
            return self.info
        except Exception as exc:
            self._model = None
            self.state, self.message = ModelState.ERROR, f"Model could not be loaded: {exc}"
            raise

    def predict(self, image: np.ndarray, with_cam: bool = True) -> ClassificationResult:
        if not self.ready:
            raise RuntimeError("The model is not loaded.")
        import torch
        x, geom, _ = model_input(image)
        x = x.to(self.info.device)
        h, w = image.shape[:2]
        t0 = time.perf_counter()
        with torch.no_grad():
            probs = torch.softmax(self._model(x), 1)[0].cpu().numpy().astype(np.float64)
        inf_ms = (time.perf_counter() - t0) * 1000
        cam, cam_ms, idx = None, 0.0, int(np.argmax(probs))
        if with_cam and self._cam is not None:
            t1 = time.perf_counter()
            cam224, _, idx = self._cam(x, idx)
            cam = cam_to_original(cam224, geom, (h, w))
            cam_ms = (time.perf_counter() - t1) * 1000
        return ClassificationResult(probs, self.classes, cam, idx, (h, w), inf_ms, cam_ms,
                                    self.info.device_name or self.info.device)

    def predict_batch_probs(self, images: list[np.ndarray]) -> np.ndarray:
        """Probabilities only (no Grad-CAM) — used by the evaluation tools."""
        import torch
        xs = torch.cat([model_input(im)[0] for im in images]).to(self.info.device)
        with torch.no_grad():
            return torch.softmax(self._model(xs), 1).cpu().numpy()
