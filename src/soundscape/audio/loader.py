"""Ses dosyalarının yüklenmesi ve doğrulanması.

Sorumlu: 1. Kişi. Uygulama (3. Kişi) her şeyden önce `validate_upload` fonksiyonunu çağırır.
"""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np

from soundscape import config


class AudioValidationError(ValueError):
    """Yüklenen dosya kullanılamadığında fırlatılır. Mesajı kullanıcıya olduğu gibi gösterilir."""


def validate_upload(filename: str, data: bytes) -> str:
    """Yüklenen dosyanın uzantısını, boyutunu ve boş olup olmadığını kontrol eder.

    Küçük harfli dosya uzantısını döndürür.
    """
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in config.SUPPORTED_FORMATS:
        supported = ", ".join(config.SUPPORTED_FORMATS)
        shown = f"'.{ext}'" if ext else "uzantısız dosya"
        raise AudioValidationError(f"Desteklenmeyen dosya biçimi: {shown}. Desteklenen biçimler: {supported}.")
    if not data:
        raise AudioValidationError("Dosya boş.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > config.MAX_FILE_SIZE_MB:
        raise AudioValidationError(
            f"Dosya boyutu {size_mb:.1f} MB; en fazla {config.MAX_FILE_SIZE_MB} MB yüklenebilir."
        )
    return ext


def load_audio(source: str | Path | bytes, sr: int = config.SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Sesi tek kanallı (mono) float32 dizi olarak yükler ve `sr` örnekleme hızına dönüştürür.

    `source` bir dosya yolu ya da yüklenen dosyanın ham baytları olabilir.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            y, sr_out = librosa.load(io.BytesIO(source), sr=sr, mono=True)
        else:
            y, sr_out = librosa.load(str(source), sr=sr, mono=True)
    except Exception as exc:  # librosa/soundfile çok farklı türde hatalar fırlatabiliyor
        raise AudioValidationError(f"Ses dosyası çözümlenemedi ({type(exc).__name__}).") from exc

    if y.size == 0:
        raise AudioValidationError("Dosyada ses verisi bulunamadı.")
    duration = y.size / sr_out
    if duration < config.MIN_DURATION_SEC:
        raise AudioValidationError(
            f"Kayıt {duration:.2f} saniye; analiz için en az {config.MIN_DURATION_SEC:.0f} saniye gerekiyor."
        )
    return y.astype(np.float32), sr_out
