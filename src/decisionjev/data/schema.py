from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Example:
    """Simulated example. Only history and context_text may enter inference."""

    id: str
    dataset: str
    group_id: str
    split: str  # "train" | "dev" | "test"
    origin_ts: str  # ISO-8601 timestamp at forecast origin
    history: np.ndarray  # [L, D]
    context_text: str
    context_available_ts: str  # ISO-8601, MUST be <= origin_ts
    future_covariates: np.ndarray | None = None  # [H, C]
    horizon_mask: np.ndarray | None = None  # [H] bool/float (1=valid, 0=pad)
    target: np.ndarray | None = None  # [H, D] - NEVER exposed at inference
    task_constraints: dict[str, Any] = field(default_factory=dict)
    scale_metadata: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
