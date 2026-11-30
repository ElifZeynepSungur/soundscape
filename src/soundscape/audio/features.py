"""Feature extraction.

Owner: Person 1. Person 2's models are trained on the output of
`extract_feature_vector`, so its length and order must stay stable; if you
change it, retrain the model and bump FEATURE_VERSION.
"""

from __future__ import annotations

import librosa
import numpy as np

from soundscape import config

FEATURE_VERSION = 1


def compute_mfcc(y: np.ndarray, sr: int, n_mfcc: int = config.N_MFCC) -> np.ndarray:
    """MFCC matrix of shape (n_mfcc, frames)."""
    return librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH
    )


def compute_mel_spectrogram(y: np.ndarray, sr: int) -> np.ndarray:
    """Mel spectrogram in dB, shape (n_mels, frames)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH, n_mels=config.N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)


def extract_feature_vector(y: np.ndarray, sr: int) -> np.ndarray:
    """Fixed-length 1-D feature vector for classical models (RF, SVM).

    Layout: MFCC mean (40) + MFCC std (40) + spectral centroid, bandwidth,
    rolloff, zero-crossing rate and RMS, each as mean and std (10) = 90 values.
    """
    mfcc = compute_mfcc(y, sr)
    kwargs = {"n_fft": config.N_FFT, "hop_length": config.HOP_LENGTH}
    spectral = [
        librosa.feature.spectral_centroid(y=y, sr=sr, **kwargs),
        librosa.feature.spectral_bandwidth(y=y, sr=sr, **kwargs),
        librosa.feature.spectral_rolloff(y=y, sr=sr, **kwargs),
        librosa.feature.zero_crossing_rate(y, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH),
        librosa.feature.rms(y=y, frame_length=config.N_FFT, hop_length=config.HOP_LENGTH),
    ]
    parts = [mfcc.mean(axis=1), mfcc.std(axis=1)]
    for feat in spectral:
        parts.append(np.array([feat.mean(), feat.std()]))
    return np.concatenate(parts).astype(np.float32)


FEATURE_SIZE = 2 * config.N_MFCC + 10
