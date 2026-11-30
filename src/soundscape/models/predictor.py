"""Prediction engine: the contract between the models (Person 2) and the app (Person 3).

The app only ever calls `load_predictor()` and `Predictor.predict(y, sr)`.
As long as a new model implements `Predictor`, the app needs no changes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from soundscape import config
from soundscape.audio.features import FEATURE_VERSION, extract_feature_vector
from soundscape.audio.preprocessing import preprocess


@dataclass
class Prediction:
    """Result of one prediction. `scores` maps every class key to a probability (sum = 1)."""

    label: str
    confidence: float
    scores: dict[str, float]
    model_name: str
    inference_ms: float
    is_demo: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def is_uncertain(self) -> bool:
        return self.confidence < config.CONFIDENCE_THRESHOLD

    @property
    def display_label(self) -> str:
        return config.CLASSES.get(self.label, self.label)

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)


class Predictor(Protocol):
    name: str

    def predict(self, y: np.ndarray, sr: int) -> Prediction: ...


def _build_prediction(probs: np.ndarray, classes: list[str], name: str, started: float, is_demo: bool) -> Prediction:
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    scores = {c: float(p) for c, p in zip(classes, probs, strict=True)}
    best = max(scores, key=scores.get)
    return Prediction(
        label=best,
        confidence=scores[best],
        scores=scores,
        model_name=name,
        inference_ms=(time.perf_counter() - started) * 1000,
        is_demo=is_demo,
    )


class SklearnPredictor:
    """Wraps a scikit-learn pipeline saved with joblib by `scripts/train_baseline.py`.

    Expected file content: {"model": estimator_with_predict_proba, "classes": [...],
    "feature_version": int, "name": str}.
    """

    def __init__(self, path: Path):
        import joblib

        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.classes: list[str] = list(bundle["classes"])
        self.name: str = bundle.get("name", type(self.model).__name__)
        if bundle.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                f"Model was trained with feature version {bundle.get('feature_version')}, "
                f"current version is {FEATURE_VERSION}. Retrain the model."
            )

    def predict(self, y: np.ndarray, sr: int) -> Prediction:
        started = time.perf_counter()
        features = extract_feature_vector(preprocess(y, sr), sr).reshape(1, -1)
        probs = self.model.predict_proba(features)[0]
        return _build_prediction(probs, self.classes, self.name, started, is_demo=False)


class DemoPredictor:
    """Placeholder used until a trained model exists in models/.

    It does NOT classify anything: scores are derived from simple signal
    statistics so the interface can be developed and demonstrated end to end.
    Every result is marked `is_demo=True` and the app says so clearly.
    """

    name = "Demo (no trained model)"

    def predict(self, y: np.ndarray, sr: int) -> Prediction:
        started = time.perf_counter()
        features = extract_feature_vector(preprocess(y, sr), sr)
        seed = int(abs(features[:5].sum()) * 1000) % (2**32)
        rng = np.random.default_rng(seed)
        probs = rng.dirichlet(np.ones(len(config.CLASS_NAMES)))
        pred = _build_prediction(probs, config.CLASS_NAMES, self.name, started, is_demo=True)
        pred.notes.append("Demo mode: no trained model was found, so these scores are not real predictions.")
        return pred


def load_predictor(path: Path = config.DEFAULT_MODEL_PATH) -> Predictor:
    """Load the trained model if present, otherwise fall back to the demo predictor."""
    if Path(path).exists():
        return SklearnPredictor(Path(path))
    return DemoPredictor()
