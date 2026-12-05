import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def make_phantom(size: int = 256, seed: int = 0) -> np.ndarray:
    """Synthetic brain-like phantom (NOT a real MRI): ellipse 'head', darker ventricles,
    a bright blob, plus Gaussian noise. Used only for automated testing."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = size / 2
    img = np.zeros((size, size), np.float32)
    head = ((xx - c) / (0.42 * size)) ** 2 + ((yy - c) / (0.47 * size)) ** 2 <= 1
    img[head] = 110
    skull = (((xx - c) / (0.45 * size)) ** 2 + ((yy - c) / (0.50 * size)) ** 2 <= 1) & ~head
    img[skull] = 200
    vent = ((xx - c) / (0.08 * size)) ** 2 + ((yy - c * 0.95) / (0.15 * size)) ** 2 <= 1
    img[vent] = 40
    blob = ((xx - c * 1.35) ** 2 + (yy - c * 0.75) ** 2) <= (0.08 * size) ** 2
    img[blob] = 180
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture
def phantom() -> np.ndarray:
    return make_phantom()


@pytest.fixture
def phantom_rgb(phantom) -> np.ndarray:
    return np.dstack([phantom] * 3)
