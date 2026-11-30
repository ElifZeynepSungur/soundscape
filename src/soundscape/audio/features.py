"""Özellik çıkarımı.

Sorumlu: 1. Kişi. 2. Kişinin modelleri `extract_feature_vector` çıktısıyla
eğitilir; bu yüzden vektörün uzunluğu ve sırası sabit kalmalıdır. Değiştirirseniz
FEATURE_VERSION değerini artırın ve modeli yeniden eğitin.
"""

from __future__ import annotations

import librosa
import numpy as np

from soundscape import config

FEATURE_VERSION = 1


def compute_mfcc(y: np.ndarray, sr: int, n_mfcc: int = config.N_MFCC) -> np.ndarray:
    """(n_mfcc, çerçeve sayısı) boyutunda MFCC matrisi."""
    return librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH
    )


def compute_mel_spectrogram(y: np.ndarray, sr: int) -> np.ndarray:
    """dB cinsinden mel spektrogram, (n_mels, çerçeve sayısı) boyutunda."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH, n_mels=config.N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)


def extract_feature_vector(y: np.ndarray, sr: int) -> np.ndarray:
    """Klasik modeller (Random Forest, SVM) için sabit uzunlukta tek boyutlu özellik vektörü.

    Yapısı: MFCC ortalaması (40) + MFCC standart sapması (40) + spektral merkez,
    bant genişliği, rolloff, sıfır geçiş oranı ve RMS için ortalama ve standart
    sapma (10) = toplam 90 değer.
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
