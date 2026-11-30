"""Technical metadata of the original (not resampled) file."""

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
        """Human-readable (label, value) pairs for tables and reports."""
        labels = {
            "filename": "File name",
            "file_format": "Format",
            "size_bytes": "Size",
            "sample_rate": "Original sample rate",
            "channels": "Channels",
            "duration_sec": "Duration",
            "subtype": "Encoding",
            "analysed_at_utc": "Analysed at (UTC)",
        }
        rows = []
        for key, value in asdict(self).items():
            if value is None:
                value = "unknown"
            elif key == "size_bytes":
                value = f"{value:,} bytes ({value / 1024 / 1024:.2f} MB)"
            elif key == "sample_rate":
                value = f"{value} Hz"
            elif key == "duration_sec":
                value = f"{value:.2f} s"
            rows.append((labels[key], str(value)))
        return rows


def extract_metadata(filename: str, data: bytes, ext: str) -> AudioMetadata:
    """Read header information. Formats soundfile cannot parse (e.g. m4a) keep None fields."""
    meta = AudioMetadata(
        filename=filename,
        file_format=ext.upper(),
        size_bytes=len(data),
        analysed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    )
    try:
        info = sf.info(io.BytesIO(data))
        meta.sample_rate = int(info.samplerate)
        meta.channels = int(info.channels)
        meta.duration_sec = float(info.duration)
        meta.subtype = info.subtype_info or info.subtype
    except Exception:
        pass
    return meta
