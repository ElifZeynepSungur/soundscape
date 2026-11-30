# 🎧 SoundScape AI

[![Tests](https://github.com/ElifZeynepSungur/soundscape/actions/workflows/tests.yml/badge.svg)](https://github.com/ElifZeynepSungur/soundscape/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

**SoundScape AI** analyses an audio recording and estimates what **type of
environment** it was recorded in, with forensic features such as file
integrity hashes, metadata extraction and a downloadable PDF report.

| Class | Description |
|---|---|
| `street` | City centre / street |
| `forest` | Forest / nature |
| `office` | Office |
| `home` | Home |
| `metro` | Metro station |

> **Scope:** the system does **not** determine a geographic location or address.
> It only estimates the *type* of acoustic environment.

## Features

- Upload audio (WAV, MP3, FLAC, OGG, M4A) or record directly from the microphone
- In-browser playback, waveform, mel spectrogram and MFCC visualisation
- Environment prediction with per-class probabilities
- Warning for low-confidence (uncertain) predictions
- File metadata and MD5 / SHA-1 / SHA-256 integrity hashes of the original bytes
- One-click PDF analysis report
- Modular, tested code with CI on every push

## Quick start

```bash
git clone https://github.com/ElifZeynepSungur/soundscape.git
cd soundscape
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

streamlit run app.py               # open http://localhost:8501
```

Without a trained model the app runs in **demo mode** (clearly labelled,
placeholder scores) so the interface can be used before training is done.

### Train the baseline model

Put the dataset under `data/raw/<class>/` (see [data/README.md](data/README.md)), then:

```bash
python scripts/train_baseline.py   # writes models/soundscape_model.joblib
```

The app picks up the model automatically on the next start.

### Run the tests

```bash
pytest
```

## Architecture

```
upload / microphone
        │
        ▼
 audio.loader ──► forensics (hashes, metadata)
        │
        ▼
 audio.preprocessing ──► audio.features (MFCC + spectral)
        │
        ▼
 models.predictor  ──►  Prediction (label, scores, confidence)
        │
        ▼
 app (Streamlit UI, Plotly charts, PDF report)
```

`src/soundscape/pipeline.py` is the single integration point: the UI calls
`analyse()` and never talks to the individual modules directly. More detail in
[docs/architecture.md](docs/architecture.md).

```
soundscape/
├── app.py                     # Streamlit entry point
├── src/soundscape/
│   ├── config.py              # shared constants (classes, sample rate, thresholds)
│   ├── pipeline.py            # end-to-end analysis
│   ├── audio/                 # loading, preprocessing, features      (Person 1)
│   ├── forensics/             # hashes, metadata                       (Person 1)
│   ├── models/                # predictor interface, models            (Person 2)
│   └── app/                   # plots, PDF report                      (Person 3)
├── scripts/train_baseline.py  # baseline training                      (Person 2)
├── tests/                     # pytest suite
├── data/  models/  notebooks/  docs/
└── .github/                   # CI, issue and PR templates
```

## Team

| Role | Responsibility | GitHub |
|---|---|---|
| Audio Processing & System Architecture | data, preprocessing, feature extraction | @TBD |
| Machine Learning Engineering | models, evaluation, prediction engine | @TBD |
| Application Development & System Integration | UI, visualisation, integration, reporting | @TBD |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow.

## Tech stack

Python · NumPy · Pandas · SciPy · Librosa · scikit-learn · (PyTorch, optional CNN) ·
Plotly · Matplotlib · Streamlit · fpdf2 · hashlib · pytest · GitHub Actions

## Roadmap

- [x] Project structure, shared config, CI
- [x] Streamlit UI: upload, microphone, playback, format checks
- [x] Waveform, spectrogram, MFCC and probability charts
- [x] Metadata, SHA-256 integrity, uncertainty warning, PDF report
- [ ] Dataset selection and preparation
- [ ] Random Forest and SVM models, hyperparameter tuning
- [ ] Model comparison (accuracy, precision, recall, F1, confusion matrix)
- [ ] Optional CNN model
- [ ] Docker support and online demo
