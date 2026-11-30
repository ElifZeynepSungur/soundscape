"""Preprocessing applied identically during training and prediction.

Owner: Person 1.
"""

from __future__ import annotations

import numpy as np

from soundscape import config


def normalize(y: np.ndarray) -> np.ndarray:
    """Peak-normalise to [-1, 1]. Silent input is returned unchanged."""
    peak = np.max(np.abs(y)) if y.size else 0.0
    return y / peak if peak > 0 else y


def fix_length(y: np.ndarray, sr: int, duration: float = config.CLIP_DURATION) -> np.ndarray:
    """Cut or zero-pad the signal to exactly `duration` seconds (centre crop)."""
    target = int(round(sr * duration))
    if y.size > target:
        start = (y.size - target) // 2
        return y[start : start + target]
    if y.size < target:
        return np.pad(y, (0, target - y.size))
    return y


def preprocess(y: np.ndarray, sr: int) -> np.ndarray:
    """Full preprocessing chain used before feature extraction."""
    return fix_length(normalize(y), sr)
