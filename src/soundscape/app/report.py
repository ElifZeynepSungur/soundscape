"""PDF analiz raporu.

Türkçe karakterlerin doğru görünmesi için fonts/ klasöründeki DejaVu Sans
yazı tipi kullanılır (lisansı: fonts/LICENSE.txt).
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

from soundscape import __version__, config
from soundscape.forensics.metadata import AudioMetadata
from soundscape.models.predictor import Prediction

FONT_DIR = Path(__file__).resolve().parent / "fonts"


def pct(value: float, digits: int = 1) -> str:
    """0.628 -> '%62,8' (Türkçe yazım)."""
    return f"%{value * 100:.{digits}f}".replace(".", ",")


class _Report(FPDF):
    def __init__(self) -> None:
        super().__init__()
        self.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
        self.add_font("DejaVu", "I", str(FONT_DIR / "DejaVuSans-Oblique.ttf"))
        self.add_font("DejaVuMono", "", str(FONT_DIR / "DejaVuSansMono.ttf"))

    def header(self) -> None:
        self.set_font("DejaVu", "B", 15)
        self.cell(0, 10, "SoundScape AI - Ses Analiz Raporu", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(79, 107, 237)
        self.set_line_width(0.6)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(120)
        self.cell(0, 10, f"SoundScape AI v{__version__}  |  sayfa {self.page_no()}", align="C")

    def section(self, title: str) -> None:
        self.ln(3)
        self.set_font("DejaVu", "B", 12)
        self.set_text_color(0)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")

    def kv_table(self, rows: list[tuple[str, str]], key_width: float = 55, mono: bool = False) -> None:
        for key, value in rows:
            self.set_font("DejaVu", "B", 9)
            self.cell(key_width, 6, key)
            if mono:
                self.set_font("DejaVuMono", "", 8.5)
            else:
                self.set_font("DejaVu", "", 9)
            self.multi_cell(0, 6, value, new_x="LMARGIN", new_y="NEXT")


def build_pdf_report(metadata: AudioMetadata, hashes: dict[str, str], prediction: Prediction) -> bytes:
    pdf = _Report()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.section("1. Sonuç")
    pdf.set_font("DejaVu", "", 11)
    pdf.multi_cell(
        0, 6,
        f"En olası ortam: {prediction.display_label} (güven: {pct(prediction.confidence)})",
        new_x="LMARGIN", new_y="NEXT",
    )
    warnings = list(prediction.notes)
    if prediction.is_uncertain:
        warnings.append(
            f"Düşük güven: en yüksek skor {pct(config.CONFIDENCE_THRESHOLD, 0)} eşiğinin altında. "
            "Bu sonuç yalnızca fikir verme amaçlı değerlendirilmelidir."
        )
    for note in warnings:
        pdf.set_font("DejaVu", "", 9.5)
        pdf.set_text_color(170, 100, 0)
        pdf.multi_cell(0, 6, f"Uyarı: {note}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    pdf.section("2. Sınıf olasılıkları")
    for key, score in prediction.ranked():
        pdf.set_font("DejaVu", "", 9)
        pdf.cell(50, 6, config.CLASSES.get(key, key))
        if key == prediction.label:
            pdf.set_fill_color(79, 107, 237)
        else:
            pdf.set_fill_color(184, 191, 204)
        pdf.cell(100 * score, 5, "", fill=True)
        pdf.cell(0, 6, f"  {pct(score)}", new_x="LMARGIN", new_y="NEXT")

    pdf.section("3. Dosya bilgileri")
    pdf.kv_table(metadata.as_rows())

    pdf.section("4. Bütünlük özetleri (hash)")
    pdf.kv_table(list(hashes.items()), key_width=25, mono=True)

    pdf.section("5. Analiz ayrıntıları")
    pdf.kv_table([
        ("Model", prediction.model_name),
        ("Tahmin süresi", f"{prediction.inference_ms:.1f} ms".replace(".", ",")),
        ("Analiz örnekleme hızı", f"{config.SAMPLE_RATE} Hz"),
        ("Güven eşiği", pct(config.CONFIDENCE_THRESHOLD, 0)),
    ])

    pdf.section("Kapsam")
    pdf.set_font("DejaVu", "I", 9)
    pdf.multi_cell(
        0, 5,
        "Bu sistem, kaydın alınmış olabileceği akustik ortamın TÜRÜNÜ tahmin eder. "
        "Coğrafi konum veya adres tespiti yapmaz. Sonuçlar, üzerine karar verilmeden "
        "önce başka delillerle desteklenmelidir.",
        new_x="LMARGIN", new_y="NEXT",
    )
    return bytes(pdf.output())
