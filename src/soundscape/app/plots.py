"""Uygulamada kullanılan etkileşimli Plotly grafikleri.

Tüm fonksiyonlar saftır (dizi girer, grafik çıkar); bu sayede Streamlit
çalıştırmadan birim testleri yazılabilir.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from soundscape import config
from soundscape.models.predictor import Prediction

ACCENT = "#4F6BED"
UNCERTAIN = "#E8A33D"
MUTED = "#B8BFCC"
MAX_WAVEFORM_POINTS = 6000


def _layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 280) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 15}},
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        margin={"l": 50, "r": 20, "t": 45, "b": 45},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        separators=",.",
    )
    return fig


def waveform_figure(y: np.ndarray, sr: int) -> go.Figure:
    """Zamana göre genlik. Uzun sinyaller min/maks zarfı ile seyreltilerek çizilir."""
    if y.size > MAX_WAVEFORM_POINTS:
        bins = MAX_WAVEFORM_POINTS // 2
        chunks = np.array_split(y, bins)
        mins = np.array([c.min() for c in chunks])
        maxs = np.array([c.max() for c in chunks])
        t = np.linspace(0, y.size / sr, bins)
        fig = go.Figure(
            [
                go.Scatter(x=t, y=maxs, mode="lines", line={"width": 0.8, "color": ACCENT}),
                go.Scatter(x=t, y=mins, mode="lines", line={"width": 0.8, "color": ACCENT},
                           fill="tonexty", fillcolor="rgba(79,107,237,0.35)"),
            ]
        )
    else:
        t = np.arange(y.size) / sr
        fig = go.Figure(go.Scatter(x=t, y=y, mode="lines", line={"width": 0.8, "color": ACCENT}))
    return _layout(fig, "Dalga formu", "Zaman (sn)", "Genlik")


def _heatmap(matrix: np.ndarray, sr: int, title: str, y_title: str, y_values, colorbar: str) -> go.Figure:
    frames = matrix.shape[1]
    t = np.arange(frames) * config.HOP_LENGTH / sr
    fig = go.Figure(
        go.Heatmap(z=matrix, x=t, y=y_values, colorscale="Viridis", colorbar={"title": colorbar})
    )
    return _layout(fig, title, "Zaman (sn)", y_title, height=320)


def spectrogram_figure(mel_db: np.ndarray, sr: int) -> go.Figure:
    import librosa

    mel_freqs = librosa.mel_frequencies(n_mels=mel_db.shape[0], fmax=sr / 2)
    return _heatmap(mel_db, sr, "Mel spektrogram", "Frekans (Hz)", mel_freqs, "dB")


def mfcc_figure(mfcc: np.ndarray, sr: int) -> go.Figure:
    return _heatmap(mfcc, sr, "MFCC", "Katsayı", np.arange(1, mfcc.shape[0] + 1), "Değer")


def prediction_figure(pred: Prediction) -> go.Figure:
    """Sınıf olasılıklarının yatay çubuk grafiği; en olası sınıf vurgulanır."""
    ranked = pred.ranked()[::-1]  # en düşük önce, böylece en olası sınıf en üstte kalır
    labels = [config.CLASSES.get(k, k) for k, _ in ranked]
    values = [v * 100 for _, v in ranked]
    top_colour = UNCERTAIN if pred.is_uncertain else ACCENT
    colours = [top_colour if k == pred.label else MUTED for k, _ in ranked]
    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h", marker_color=colours,
            text=[f"%{v:.1f}".replace(".", ",") for v in values], textposition="outside", cliponaxis=False,
        )
    )
    fig.add_vline(
        x=config.CONFIDENCE_THRESHOLD * 100, line_dash="dot", line_color=UNCERTAIN,
        annotation_text="güven eşiği", annotation_position="top",
    )
    fig.update_xaxes(range=[0, 110])
    return _layout(fig, "Ortam olasılıkları", "Olasılık (%)", "", height=300)
