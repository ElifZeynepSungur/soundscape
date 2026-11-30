"""Ortak proje ayarları.

Tüm modüller sabit değerleri buradan okur. Böylece ses işleme (1. Kişi),
modeller (2. Kişi) ve uygulama (3. Kişi) her zaman aynı değerleri kullanır.
Bir değeri değiştirmek gerekirse modüllerin içinde değil, burada değiştirin.
"""

from pathlib import Path

# --- Dosya yolları ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "soundscape_model.joblib"

# --- Hedef sınıflar ----------------------------------------------------------------
# data/raw/ altındaki klasör adları bu anahtarlarla birebir aynı olmalıdır.
CLASSES: dict[str, str] = {
    "street": "Şehir merkezi / cadde",
    "forest": "Orman / doğa",
    "office": "Ofis",
    "home": "Ev",
    "metro": "Metro istasyonu",
}
CLASS_NAMES: list[str] = list(CLASSES.keys())

# --- Ses ayarları ------------------------------------------------------------------
SAMPLE_RATE = 22_050          # Hz, tüm dosyalar bu örnekleme hızına dönüştürülür
CLIP_DURATION = 5.0           # saniye, kayıtlar bu uzunluğa kırpılır veya doldurulur
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# --- Girdi doğrulama -----------------------------------------------------------------
SUPPORTED_FORMATS = ("wav", "mp3", "flac", "ogg", "m4a")
MAX_FILE_SIZE_MB = 50
MIN_DURATION_SEC = 1.0

# --- Tahmin ---------------------------------------------------------------------------
# En yüksek sınıf olasılığı bu değerin altındaysa "belirsiz tahmin" uyarısı gösterilir.
CONFIDENCE_THRESHOLD = 0.60
