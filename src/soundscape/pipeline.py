"""Uçtan uca analiz: tüm modüllerin tek entegrasyon noktası.

Uygulama yalnızca `analyse()` fonksiyonunu çağırır, modüllere doğrudan
erişmez. Bu sayede arayüz sade kalır ve tüm akış Streamlit olmadan test edilebilir.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from soundscape.audio import compute_mel_spectrogram, compute_mfcc, load_audio, validate_upload
from soundscape.forensics import AudioMetadata, compute_hashes, extract_metadata
from soundscape.models import Prediction, Predictor


@dataclass
class AnalysisResult:
    signal: np.ndarray
    sr: int
    metadata: AudioMetadata
    hashes: dict[str, str]
    mel_db: np.ndarray
    mfcc: np.ndarray
    prediction: Prediction


def analyse(filename: str, data: bytes, predictor: Predictor) -> AnalysisResult:
    """Yüklenen bir dosyayı doğrular, yükler, inceler ve sınıflandırır.

    Dosya kullanılamıyorsa kullanıcıya gösterilecek mesajla `AudioValidationError` fırlatır.
    """
    ext = validate_upload(filename, data)
    hashes = compute_hashes(data)          # özetler her şeyden önce, orijinal baytlar üzerinden alınır
    metadata = extract_metadata(filename, data, ext)
    signal, sr = load_audio(data)
    if metadata.duration_sec is None:
        metadata.duration_sec = signal.size / sr
    return AnalysisResult(
        signal=signal,
        sr=sr,
        metadata=metadata,
        hashes=hashes,
        mel_db=compute_mel_spectrogram(signal, sr),
        mfcc=compute_mfcc(signal, sr),
        prediction=predictor.predict(signal, sr),
    )
