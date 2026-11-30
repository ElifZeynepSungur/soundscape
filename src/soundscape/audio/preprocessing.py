"""Eğitim ve tahmin sırasında aynı şekilde uygulanan ön işleme adımları.

Sorumlu: 1. Kişi.
"""

from __future__ import annotations

import numpy as np

from soundscape import config


def normalize(y: np.ndarray) -> np.ndarray:
    """Sinyali tepe değerine göre [-1, 1] aralığına ölçekler. Sessiz sinyal değişmeden döner."""
    peak = np.max(np.abs(y)) if y.size else 0.0
    return y / peak if peak > 0 else y


def fix_length(y: np.ndarray, sr: int, duration: float = config.CLIP_DURATION) -> np.ndarray:
    """Sinyali tam olarak `duration` saniyeye getirir: uzunsa ortadan kırpar, kısaysa sıfırla doldurur."""
    target = int(round(sr * duration))
    if y.size > target:
        start = (y.size - target) // 2
        return y[start : start + target]
    if y.size < target:
        return np.pad(y, (0, target - y.size))
    return y


def preprocess(y: np.ndarray, sr: int) -> np.ndarray:
    """Özellik çıkarımından önce uygulanan ön işleme zinciri."""
    return fix_length(normalize(y), sr)
