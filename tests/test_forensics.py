import hashlib

from soundscape.forensics import compute_hashes, extract_metadata


def test_hashes_match_hashlib():
    data = b"soundscape"
    hashes = compute_hashes(data)
    assert hashes["SHA-256"] == hashlib.sha256(data).hexdigest()
    assert hashes["MD5"] == hashlib.md5(data).hexdigest()
    assert set(hashes) == {"MD5", "SHA-1", "SHA-256"}


def test_hash_changes_when_one_byte_changes(wav_bytes):
    tampered = bytearray(wav_bytes)
    tampered[-1] ^= 0xFF
    assert compute_hashes(wav_bytes)["SHA-256"] != compute_hashes(bytes(tampered))["SHA-256"]


def test_metadata_from_wav(wav_bytes):
    meta = extract_metadata("test.wav", wav_bytes, "wav")
    assert meta.sample_rate == 16_000
    assert meta.channels == 1
    assert abs(meta.duration_sec - 3.0) < 0.01
    assert meta.size_bytes == len(wav_bytes)
    assert len(meta.as_rows()) == 8


def test_metadata_unknown_format_does_not_crash():
    meta = extract_metadata("x.m4a", b"\x00" * 100, "m4a")
    assert meta.sample_rate is None
    assert ("Kanal sayısı", "bilinmiyor") in meta.as_rows()
