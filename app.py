"""SoundScape AI - Streamlit entry point.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from soundscape import __version__, config  # noqa: E402
from soundscape.app.plots import mfcc_figure, prediction_figure, spectrogram_figure, waveform_figure  # noqa: E402
from soundscape.app.report import build_pdf_report  # noqa: E402
from soundscape.audio import AudioValidationError  # noqa: E402
from soundscape.models import load_predictor  # noqa: E402
from soundscape.pipeline import AnalysisResult, analyse  # noqa: E402

st.set_page_config(page_title="SoundScape AI", page_icon="🎧", layout="wide")


@st.cache_resource
def get_predictor():
    return load_predictor()


@st.cache_data(show_spinner=False, max_entries=8)
def run_analysis(filename: str, data: bytes) -> AnalysisResult:
    return analyse(filename, data, get_predictor())


# --- Sidebar -----------------------------------------------------------------
predictor = get_predictor()
with st.sidebar:
    st.title("🎧 SoundScape AI")
    st.caption(f"v{__version__}")
    st.markdown("Estimates which **type of environment** an audio recording was captured in.")
    st.markdown("**Environments**")
    for label in config.CLASSES.values():
        st.markdown(f"- {label}")
    st.divider()
    st.markdown(f"**Model:** {predictor.name}")
    st.markdown(f"**Confidence threshold:** {config.CONFIDENCE_THRESHOLD:.0%}")
    st.caption(
        "The system does not identify a geographic location or address; "
        "it estimates the type of acoustic environment only."
    )

# --- Input -------------------------------------------------------------------
st.header("Analyse a recording")
if getattr(predictor, "name", "").startswith("Demo"):
    st.info(
        "No trained model found in `models/`, so the app is running in **demo mode**. "
        "Scores are placeholders until a model is trained (`python scripts/train_baseline.py`).",
        icon="ℹ️",
    )

tab_upload, tab_record = st.tabs(["📁 Upload a file", "🎙️ Record with microphone"])
filename, data = None, None
with tab_upload:
    uploaded = st.file_uploader(
        "Audio file",
        type=list(config.SUPPORTED_FORMATS),
        help=f"Supported: {', '.join(config.SUPPORTED_FORMATS)} - max {config.MAX_FILE_SIZE_MB} MB",
    )
    if uploaded is not None:
        filename, data = uploaded.name, uploaded.getvalue()
with tab_record:
    recorded = st.audio_input("Record at least a few seconds of ambient sound")
    if recorded is not None and data is None:
        filename, data = "microphone_recording.wav", recorded.getvalue()

if data is None:
    st.stop()

st.audio(data)

try:
    with st.spinner("Analysing audio..."):
        result = run_analysis(filename, data)
except AudioValidationError as exc:
    st.error(str(exc), icon="🚫")
    st.stop()
except Exception as exc:  # last-resort guard so the UI never shows a raw traceback
    st.error(f"Unexpected error during analysis: {type(exc).__name__}. Please try another file.", icon="🚫")
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()

pred = result.prediction

# --- Result summary ------------------------------------------------------------
st.subheader("Result")
col1, col2, col3 = st.columns(3)
col1.metric("Most likely environment", pred.display_label)
col2.metric("Confidence", f"{pred.confidence:.1%}")
col3.metric("Inference time", f"{pred.inference_ms:.0f} ms")

for note in pred.notes:
    st.warning(note, icon="⚠️")
if pred.is_uncertain:
    runner_up = pred.ranked()[1]
    st.warning(
        f"**Uncertain prediction.** The top score is below the {config.CONFIDENCE_THRESHOLD:.0%} threshold; "
        f"the second most likely environment is *{config.CLASSES[runner_up[0]]}* ({runner_up[1]:.1%}). "
        "Treat this result as indicative only.",
        icon="⚠️",
    )

st.plotly_chart(prediction_figure(pred))

# --- Detail tabs -----------------------------------------------------------------
t_wave, t_spec, t_mfcc, t_meta = st.tabs(["Waveform", "Spectrogram", "MFCC", "Metadata & integrity"])
with t_wave:
    st.plotly_chart(waveform_figure(result.signal, result.sr))
with t_spec:
    st.plotly_chart(spectrogram_figure(result.mel_db, result.sr))
with t_mfcc:
    st.plotly_chart(mfcc_figure(result.mfcc, result.sr))
with t_meta:
    left, right = st.columns(2)
    with left:
        st.markdown("**File metadata**")
        st.table(pd.DataFrame(result.metadata.as_rows(), columns=["Field", "Value"]).set_index("Field"))
    with right:
        st.markdown("**Integrity hashes** (of the original uploaded bytes)")
        for algo, digest in result.hashes.items():
            st.markdown(f"`{algo}`")
            st.code(digest, language=None, wrap_lines=True)

# --- Report ------------------------------------------------------------------------
st.divider()
stem = Path(filename).stem
st.download_button(
    "📄 Download PDF report",
    data=build_pdf_report(result.metadata, result.hashes, pred),
    file_name=f"soundscape_report_{stem}.pdf",
    mime="application/pdf",
    type="primary",
)
