"""Baseline training script: Random Forest on hand-crafted features.

Owner: Person 2. This is a starting point that produces a model file the app
can load right away; replace/extend it with SVM, tuning, CNN and evaluation.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --data data/raw --out models/soundscape_model.joblib

Expected data layout (folder names = class keys in src/soundscape/config.py):
    data/raw/street/*.wav
    data/raw/forest/*.wav
    ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from soundscape import config  # noqa: E402
from soundscape.audio import extract_feature_vector, load_audio, preprocess  # noqa: E402
from soundscape.audio.features import FEATURE_VERSION  # noqa: E402

AUDIO_EXTS = {f".{e}" for e in config.SUPPORTED_FORMATS}


def build_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for label in config.CLASS_NAMES:
        files = [p for p in sorted((data_dir / label).glob("*")) if p.suffix.lower() in AUDIO_EXTS]
        print(f"{label:>8}: {len(files)} files")
        for path in files:
            try:
                signal, sr = load_audio(path)
            except Exception as exc:
                print(f"  skipped {path.name}: {exc}")
                continue
            X.append(extract_feature_vector(preprocess(signal, sr), sr))
            y.append(label)
    if not X:
        raise SystemExit(f"No audio files found under {data_dir}. See data/README.md.")
    return np.stack(X), np.array(y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=config.RAW_DATA_DIR)
    parser.add_argument("--out", type=Path, default=config.DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    X, y = build_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=42))
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "classes": list(model.classes_),
            "feature_version": FEATURE_VERSION,
            "name": "Random Forest (baseline)",
        },
        args.out,
    )
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
