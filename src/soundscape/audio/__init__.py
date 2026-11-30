"""Audio loading, preprocessing and feature extraction.

Owner: Person 1 (Audio Processing & System Architecture).
"""

from .features import compute_mel_spectrogram, compute_mfcc, extract_feature_vector
from .loader import AudioValidationError, load_audio, validate_upload
from .preprocessing import preprocess

__all__ = [
    "AudioValidationError",
    "compute_mel_spectrogram",
    "compute_mfcc",
    "extract_feature_vector",
    "load_audio",
    "preprocess",
    "validate_upload",
]
