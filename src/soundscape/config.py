"""Shared project settings.

Every module reads its constants from here so the audio pipeline (Person 1),
the models (Person 2) and the app (Person 3) always agree on the same values.
Change a value here, not in individual modules.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "soundscape_model.joblib"

# --- Target classes ----------------------------------------------------------
# Folder names under data/raw/ must match these keys exactly.
CLASSES: dict[str, str] = {
    "street": "City centre / street",
    "forest": "Forest / nature",
    "office": "Office",
    "home": "Home",
    "metro": "Metro station",
}
CLASS_NAMES: list[str] = list(CLASSES.keys())

# --- Audio settings ----------------------------------------------------------
SAMPLE_RATE = 22_050          # Hz, every file is resampled to this
CLIP_DURATION = 5.0           # seconds, clips are padded / cut to this length
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# --- Input validation ----------------------------------------------------------
SUPPORTED_FORMATS = ("wav", "mp3", "flac", "ogg", "m4a")
MAX_FILE_SIZE_MB = 50
MIN_DURATION_SEC = 1.0

# --- Prediction ------------------------------------------------------------------
# Below this top-class probability the app shows an "uncertain prediction" warning.
CONFIDENCE_THRESHOLD = 0.60
