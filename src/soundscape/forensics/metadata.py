"""Orijinal (yeniden örneklenmemiş) dosyanın teknik metadata bilgileri."""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import soundfile as sf


@dataclass
class AudioMetadata:
    filename: str
    file_format: str
    size_bytes: int
    analysed_at_utc: str
    sample_rate: int | None = None
    channels: int | None = None
    duration_sec: float | None = None
    subtype: str | None = None

    def as_rows(self) -> list[tuple[str, str]]:
        """Tablo ve raporlar için okunabilir (etiket, değer) çiftleri."""
        labels = {
            "filename": "Dosya adı",
            "file_format": "Biçim",
            "size_bytes": "Boyut",
            "sample_rate": "Orijinal örnekleme hızı",
            "channels": "Kanal sayısı",
            "duration_sec": "Süre",
            "subtype": "Kodlama",
            "analysed_at_utc": "Analiz zamanı (UTC)",
        }
        rows = []
        for key, value in asdict(self).items():
            if value is None:
                value = "bilinmiyor"
            elif key == "size_bytes":
                count = f"{value:,}".replace(",", ".")
                mb = f"{value / 1024 / 1024:.2f}".replace(".", ",")
                value = f"{count} bayt ({mb} MB)"
            elif key == "sample_rate":
                value = f"{value} Hz"
            elif key == "duration_sec":
                value = f"{value:.2f} sn".replace(".", ",")
            rows.append((labels[key], str(value)))
        return rows


def extract_metadata(filename: str, data: bytes, ext: str) -> AudioMetadata:
    """Dosya başlığındaki bilgileri okur. soundfile'ın çözemediği biçimlerde (ör. m4a) alanlar boş kalır."""
    meta = AudioMetadata(
        filename=filename,
        file_format=ext.upper(),
        size_bytes=len(data),
        analysed_at_utc=datetime.now(timezone.utc).strftime("%d.%m.%Y %H:%M:%S"),
    )
    try:
        info = sf.info(io.BytesIO(data))
        meta.sample_rate = int(info.samplerate)
        meta.channels = int(info.channels)
        meta.duration_sec = float(info.duration)
        meta.subtype = info.subtype
    except Exception:
        pass
    return meta
