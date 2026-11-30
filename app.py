"""SoundScape AI - Streamlit giriş noktası.

Çalıştırmak için:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from soundscape import __version__, config  # noqa: E402
from soundscape.app.plots import mfcc_figure, prediction_figure, spectrogram_figure, waveform_figure  # noqa: E402
from soundscape.app.report import build_pdf_report, pct  # noqa: E402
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


# --- Kenar çubuğu --------------------------------------------------------------------
predictor = get_predictor()
with st.sidebar:
    st.title("🎧 SoundScape AI")
    st.caption(f"v{__version__}")
    st.markdown("Bir ses kaydının **hangi tür ortamda** alınmış olabileceğini tahmin eder.")
    st.markdown("**Ortamlar**")
    for label in config.CLASSES.values():
        st.markdown(f"- {label}")
    st.divider()
    st.markdown(f"**Model:** {predictor.name}")
    st.markdown(f"**Güven eşiği:** {pct(config.CONFIDENCE_THRESHOLD, 0)}")
    st.caption(
        "Sistem coğrafi konum veya adres tespiti yapmaz; "
        "yalnızca akustik ortamın türünü tahmin eder."
    )

# --- Girdi ---------------------------------------------------------------------------
st.header("Ses kaydı analizi")
if getattr(predictor, "name", "").startswith("Demo"):
    st.info(
        "`models/` klasöründe eğitilmiş model bulunamadı, bu yüzden uygulama **demo modunda** çalışıyor. "
        "Model eğitilene kadar skorlar gerçek tahmin değildir (`python scripts/train_baseline.py`).",
        icon="ℹ️",
    )

tab_upload, tab_record = st.tabs(["📁 Dosya yükle", "🎙️ Mikrofonla kaydet"])
filename, data = None, None
with tab_upload:
    uploaded = st.file_uploader(
        "Ses dosyası",
        type=list(config.SUPPORTED_FORMATS),
        help=f"Desteklenen biçimler: {', '.join(config.SUPPORTED_FORMATS)} - en fazla {config.MAX_FILE_SIZE_MB} MB",
    )
    if uploaded is not None:
        filename, data = uploaded.name, uploaded.getvalue()
with tab_record:
    recorded = st.audio_input("Ortam sesinden birkaç saniyelik kayıt alın")
    if recorded is not None and data is None:
        filename, data = "mikrofon_kaydi.wav", recorded.getvalue()

if data is None:
    st.stop()

st.audio(data)

try:
    with st.spinner("Ses analiz ediliyor..."):
        result = run_analysis(filename, data)
except AudioValidationError as exc:
    st.error(str(exc), icon="🚫")
    st.stop()
except Exception as exc:  # arayüzde hiçbir zaman ham hata çıktısı görünmemesi için son güvenlik ağı
    st.error(f"Analiz sırasında beklenmeyen bir hata oluştu ({type(exc).__name__}). Lütfen başka bir dosya deneyin.",
             icon="🚫")
    with st.expander("Teknik ayrıntılar"):
        st.exception(exc)
    st.stop()

pred = result.prediction

# --- Sonuç özeti ---------------------------------------------------------------------
st.subheader("Sonuç")
col1, col2, col3 = st.columns(3)
col1.metric("En olası ortam", pred.display_label)
col2.metric("Güven", pct(pred.confidence))
col3.metric("Tahmin süresi", f"{pred.inference_ms:.0f} ms")

for note in pred.notes:
    st.warning(note, icon="⚠️")
if pred.is_uncertain:
    runner_up = pred.ranked()[1]
    st.warning(
        f"**Belirsiz tahmin.** En yüksek skor {pct(config.CONFIDENCE_THRESHOLD, 0)} eşiğinin altında; "
        f"ikinci olası ortam *{config.CLASSES[runner_up[0]]}* ({pct(runner_up[1])}). "
        "Bu sonucu yalnızca fikir verme amaçlı değerlendirin.",
        icon="⚠️",
    )

st.plotly_chart(prediction_figure(pred))

# --- Ayrıntı sekmeleri ---------------------------------------------------------------
t_wave, t_spec, t_mfcc, t_meta = st.tabs(["Dalga formu", "Spektrogram", "MFCC", "Metadata ve bütünlük"])
with t_wave:
    st.plotly_chart(waveform_figure(result.signal, result.sr))
with t_spec:
    st.plotly_chart(spectrogram_figure(result.mel_db, result.sr))
with t_mfcc:
    st.plotly_chart(mfcc_figure(result.mfcc, result.sr))
with t_meta:
    left, right = st.columns(2)
    with left:
        st.markdown("**Dosya bilgileri**")
        st.table(pd.DataFrame(result.metadata.as_rows(), columns=["Alan", "Değer"]).set_index("Alan"))
    with right:
        st.markdown("**Bütünlük özetleri** (yüklenen orijinal dosyanın baytları üzerinden)")
        for algo, digest in result.hashes.items():
            st.markdown(f"`{algo}`")
            st.code(digest, language=None, wrap_lines=True)

# --- Rapor ---------------------------------------------------------------------------
st.divider()
stem = Path(filename).stem
st.download_button(
    "📄 PDF raporu indir",
    data=build_pdf_report(result.metadata, result.hashes, pred),
    file_name=f"soundscape_rapor_{stem}.pdf",
    mime="application/pdf",
    type="primary",
)
