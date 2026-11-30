"""Loading and validating audio files.

Owner: Person 1. The app (Person 3) calls `validate_upload` before anything else.
"""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np

from soundscape import config


class AudioValidationError(ValueError):
    """Raised when an uploaded file cannot be used. The message is shown to the user."""


def validate_upload(filename: str, data: bytes) -> str:
    """Check name, size and emptiness of an uploaded file. Returns the lower-case extension."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in config.SUPPORTED_FORMATS:
        supported = ", ".join(config.SUPPORTED_FORMATS)
        raise AudioValidationError(f"Unsupported format '.{ext}'. Supported formats: {supported}.")
    if not data:
        raise AudioValidationError("The file is empty.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > config.MAX_FILE_SIZE_MB:
        raise AudioValidationError(
            f"The file is {size_mb:.1f} MB; the limit is {config.MAX_FILE_SIZE_MB} MB."
        )
    return ext


def load_audio(source: str | Path | bytes, sr: int = config.SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load audio as a mono float32 array resampled to `sr`.

    `source` may be a file path or the raw bytes of an uploaded file.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            y, sr_out = librosa.load(io.BytesIO(source), sr=sr, mono=True)
        else:
            y, sr_out = librosa.load(str(source), sr=sr, mono=True)
    except Exception as exc:  # librosa/soundfile raise many different types
        raise AudioValidationError(f"The audio could not be decoded ({type(exc).__name__}).") from exc

    if y.size == 0:
        raise AudioValidationError("The file contains no audio samples.")
    duration = y.size / sr_out
    if duration < config.MIN_DURATION_SEC:
        raise AudioValidationError(
            f"The recording is {duration:.2f} s long; at least {config.MIN_DURATION_SEC:.0f} s is needed."
        )
    return y.astype(np.float32), sr_out
