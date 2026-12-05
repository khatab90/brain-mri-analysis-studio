"""Stage 1 — Image acquisition: load an MRI image and describe it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from utils.file_manager import read_image_unicode
from utils.image_conversion import describe_channels, to_uint8
from utils.validators import (
    SUPPORTED_EXTENSIONS,
    ImageValidationError,
    is_supported_file,
    validate_image_array,
)


@dataclass
class LoadedImage:
    path: Path
    array: np.ndarray                 # uint8, gray (H,W) or BGR (H,W,3); read-only
    file_size: int
    source_dtype: str
    source_channels: int
    format: str
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def channel_description(self) -> str:
        return describe_channels(self.array)

    def info(self) -> dict[str, str]:
        a = self.array
        return {
            "File name": self.name,
            "Format": self.format,
            "File size": human_size(self.file_size),
            "Dimensions": f"{self.width} × {self.height} px",
            "Channels": self.channel_description,
            "Source bit depth": self.source_dtype,
            "Working type": f"{a.dtype} (0–255)",
            "Intensity range": f"{int(a.min())} – {int(a.max())}",
            "Mean intensity": f"{float(a.mean()):.2f}",
        }


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def load_image(path: str | Path) -> LoadedImage:
    p = Path(path)
    if not p.exists():
        raise ImageValidationError(f"File not found:\n{p}")
    if not p.is_file():
        raise ImageValidationError(f"Not a file:\n{p}")
    if not is_supported_file(p):
        raise ImageValidationError(
            f"Unsupported format '{p.suffix or '(none)'}'.\n"
            f"Supported formats: {', '.join(e.upper().lstrip('.') for e in SUPPORTED_EXTENSIONS)}"
        )
    raw = read_image_unicode(p, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ImageValidationError(
            "The file could not be decoded as an image. It may be corrupted or not a real image file."
        )
    validate_image_array(raw)
    notes: list[str] = []
    src_dtype = str(raw.dtype)
    src_ch = 1 if raw.ndim == 2 else raw.shape[2]

    img, note = to_uint8(raw)
    if note:
        notes.append(note)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        notes.append("Alpha channel removed (transparency is not used in MRI analysis).")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]

    if p.suffix.lower() in (".tif", ".tiff"):
        try:
            ok, pages = cv2.imreadmulti(str(p))
            if ok and len(pages) > 1:
                notes.append(f"Multi-page TIFF: {len(pages)} pages found, page 1 loaded.")
        except Exception:  # pragma: no cover - informative only
            pass

    img = np.ascontiguousarray(img)
    img.flags.writeable = False  # the original must never be modified
    return LoadedImage(
        path=p,
        array=img,
        file_size=p.stat().st_size,
        source_dtype=src_dtype,
        source_channels=src_ch,
        format=p.suffix.upper().lstrip("."),
        notes=notes,
    )
