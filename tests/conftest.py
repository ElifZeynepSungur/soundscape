import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soundscape import config  # noqa: E402


def make_wav_bytes(duration: float = 3.0, sr: int = 16_000, freq: float = 440.0) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * freq * t) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    buf = io.BytesIO()
    sf.write(buf, y.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    return make_wav_bytes()


@pytest.fixture
def short_wav_bytes() -> bytes:
    return make_wav_bytes(duration=0.3)


@pytest.fixture
def signal():
    sr = config.SAMPLE_RATE
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    return np.sin(2 * np.pi * 300 * t).astype(np.float32), sr
