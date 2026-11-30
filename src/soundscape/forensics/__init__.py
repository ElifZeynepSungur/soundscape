"""Forensic helpers: file integrity hashes and audio metadata."""

from .integrity import compute_hashes
from .metadata import AudioMetadata, extract_metadata

__all__ = ["AudioMetadata", "compute_hashes", "extract_metadata"]
