"""Common return type for every processing operation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OpResult:
    image: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)   # shown in "Result information"
    notes: list[str] = field(default_factory=list)       # automatic conversions etc.
    extra: dict[str, Any] = field(default_factory=dict)  # structured data (tables, thresholds)
