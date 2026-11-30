"""Tests for Person 3's modules: pipeline integration, plots, PDF report and the Streamlit UI."""

from pathlib import Path

import pytest

from soundscape.app.plots import mfcc_figure, prediction_figure, spectrogram_figure, waveform_figure
from soundscape.app.report import build_pdf_report
from soundscape.audio import AudioValidationError
from soundscape.models import DemoPredictor
from soundscape.pipeline import analyse

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def result(wav_bytes):
    return analyse("örnek kayıt.wav", wav_bytes, DemoPredictor())


def test_pipeline_end_to_end(result, wav_bytes):
    assert result.metadata.size_bytes == len(wav_bytes)
    assert len(result.hashes["SHA-256"]) == 64
    assert result.mel_db.ndim == 2 and result.mfcc.ndim == 2
    assert result.prediction.is_demo


def test_pipeline_rejects_bad_extension(wav_bytes):
    with pytest.raises(AudioValidationError):
        analyse("file.exe", wav_bytes, DemoPredictor())


def test_figures_build(result):
    assert len(waveform_figure(result.signal, result.sr).data) >= 1
    assert spectrogram_figure(result.mel_db, result.sr).data[0].type == "heatmap"
    assert mfcc_figure(result.mfcc, result.sr).data[0].type == "heatmap"
    bars = prediction_figure(result.prediction).data[0]
    assert len(bars.y) == 5


def test_pdf_report_with_turkish_filename(result):
    pdf = build_pdf_report(result.metadata, result.hashes, result.prediction)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000


def test_streamlit_app_starts_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not at.exception
    assert at.header[0].value == "Analyse a recording"
