"""PDF analysis report."""

from __future__ import annotations

from fpdf import FPDF

from soundscape import __version__, config
from soundscape.forensics.metadata import AudioMetadata
from soundscape.models.predictor import Prediction

# The built-in PDF fonts only cover Latin-1; map characters that would break.
_TRANSLIT = str.maketrans({
    "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
    "—": "-", "–": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...",
})


def _safe(text: str) -> str:
    return str(text).translate(_TRANSLIT).encode("latin-1", "replace").decode("latin-1")


class _Report(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "SoundScape AI - Audio Analysis Report", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(79, 107, 237)
        self.set_line_width(0.6)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 10, f"SoundScape AI v{__version__}  |  page {self.page_no()}", align="C")

    def section(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(0)
        self.cell(0, 8, _safe(title), new_x="LMARGIN", new_y="NEXT")

    def kv_table(self, rows: list[tuple[str, str]], key_width: float = 50) -> None:
        for key, value in rows:
            self.set_font("Helvetica", "B", 9)
            self.cell(key_width, 6, _safe(key))
            self.set_font("Courier" if len(value) > 30 and " " not in value else "Helvetica", "", 9)
            self.multi_cell(0, 6, _safe(value), new_x="LMARGIN", new_y="NEXT")


def build_pdf_report(metadata: AudioMetadata, hashes: dict[str, str], prediction: Prediction) -> bytes:
    pdf = _Report()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.section("1. Result")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0, 6,
        _safe(f"Most likely environment: {prediction.display_label} ({prediction.confidence:.1%} confidence)"),
        new_x="LMARGIN", new_y="NEXT",
    )
    warnings = list(prediction.notes)
    if prediction.is_uncertain:
        warnings.append(
            f"Low confidence: the top score is below the {config.CONFIDENCE_THRESHOLD:.0%} threshold. "
            "Treat this result as indicative only."
        )
    for note in warnings:
        pdf.set_text_color(170, 100, 0)
        pdf.multi_cell(0, 6, _safe(f"Warning: {note}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    pdf.section("2. Class probabilities")
    for key, score in prediction.ranked():
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(50, 6, _safe(config.CLASSES.get(key, key)))
        bar_w = 100 * score
        pdf.set_fill_color(79, 107, 237) if key == prediction.label else pdf.set_fill_color(184, 191, 204)
        pdf.cell(bar_w, 5, "", fill=True)
        pdf.cell(0, 6, f"  {score:.1%}", new_x="LMARGIN", new_y="NEXT")

    pdf.section("3. File metadata")
    pdf.kv_table(metadata.as_rows())

    pdf.section("4. Integrity hashes")
    pdf.kv_table(list(hashes.items()), key_width=25)

    pdf.section("5. Analysis details")
    pdf.kv_table([
        ("Model", prediction.model_name),
        ("Inference time", f"{prediction.inference_ms:.1f} ms"),
        ("Analysis sample rate", f"{config.SAMPLE_RATE} Hz"),
        ("Confidence threshold", f"{config.CONFIDENCE_THRESHOLD:.0%}"),
    ])

    pdf.section("Scope")
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0, 5,
        "This system estimates the TYPE of acoustic environment a recording may come from. "
        "It does not determine a geographic location or address, and its output should be "
        "corroborated by other evidence before being relied upon.",
        new_x="LMARGIN", new_y="NEXT",
    )
    return bytes(pdf.output())
