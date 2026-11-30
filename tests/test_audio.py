import numpy as np
import pytest

from soundscape import config
from soundscape.audio import AudioValidationError, extract_feature_vector, load_audio, preprocess, validate_upload
from soundscape.audio.features import FEATURE_SIZE
from soundscape.audio.preprocessing import fix_length, normalize


def test_validate_upload_accepts_supported_format(wav_bytes):
    assert validate_upload("Kayıt.WAV", wav_bytes) == "wav"


@pytest.mark.parametrize("name", ["notes.txt", "video.mp4", "noextension"])
def test_validate_upload_rejects_unsupported_format(name, wav_bytes):
    with pytest.raises(AudioValidationError, match="Desteklenmeyen"):
        validate_upload(name, wav_bytes)


def test_validate_upload_rejects_empty_file():
    with pytest.raises(AudioValidationError, match="boş"):
        validate_upload("a.wav", b"")


def test_load_audio_resamples_to_project_rate(wav_bytes):
    y, sr = load_audio(wav_bytes)
    assert sr == config.SAMPLE_RATE
    assert y.ndim == 1
    assert abs(y.size / sr - 3.0) < 0.05


def test_load_audio_rejects_too_short(short_wav_bytes):
    with pytest.raises(AudioValidationError, match="en az"):
        load_audio(short_wav_bytes)


def test_load_audio_rejects_garbage():
    with pytest.raises(AudioValidationError, match="çözümlenemedi"):
        load_audio(b"this is not audio" * 100)


def test_normalize_peak_is_one():
    assert np.isclose(np.max(np.abs(normalize(np.array([0.1, -0.4, 0.2])))), 1.0)


def test_normalize_silence_is_unchanged():
    assert np.all(normalize(np.zeros(10)) == 0)


@pytest.mark.parametrize("seconds", [1.0, 5.0, 9.0])
def test_fix_length(seconds):
    sr = 1000
    out = fix_length(np.ones(int(sr * seconds)), sr, duration=5.0)
    assert out.size == 5000


def test_feature_vector_shape(signal):
    y, sr = signal
    vec = extract_feature_vector(preprocess(y, sr), sr)
    assert vec.shape == (FEATURE_SIZE,)
    assert np.all(np.isfinite(vec))
