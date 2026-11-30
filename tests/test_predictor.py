import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from soundscape import config
from soundscape.audio.features import FEATURE_SIZE, FEATURE_VERSION
from soundscape.models import DemoPredictor, Prediction, SklearnPredictor, load_predictor


def _check_prediction(pred: Prediction):
    assert set(pred.scores) == set(config.CLASS_NAMES)
    assert np.isclose(sum(pred.scores.values()), 1.0)
    assert pred.label == max(pred.scores, key=pred.scores.get)
    assert pred.confidence == pred.scores[pred.label]
    assert pred.inference_ms >= 0


def test_demo_predictor_is_marked_and_valid(signal):
    pred = DemoPredictor().predict(*signal)
    _check_prediction(pred)
    assert pred.is_demo
    assert pred.notes


def test_demo_predictor_is_deterministic(signal):
    assert DemoPredictor().predict(*signal).scores == DemoPredictor().predict(*signal).scores


def test_load_predictor_falls_back_to_demo(tmp_path):
    assert isinstance(load_predictor(tmp_path / "missing.joblib"), DemoPredictor)


@pytest.fixture
def model_file(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, FEATURE_SIZE))
    y = np.array(config.CLASS_NAMES * 10)
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "classes": list(model.classes_), "feature_version": FEATURE_VERSION,
                 "name": "test RF"}, path)
    return path


def test_sklearn_predictor(model_file, signal):
    predictor = load_predictor(model_file)
    assert isinstance(predictor, SklearnPredictor)
    pred = predictor.predict(*signal)
    _check_prediction(pred)
    assert not pred.is_demo
    assert pred.model_name == "test RF"


def test_sklearn_predictor_rejects_old_feature_version(model_file):
    bundle = joblib.load(model_file)
    bundle["feature_version"] = -1
    joblib.dump(bundle, model_file)
    with pytest.raises(ValueError, match="feature version"):
        SklearnPredictor(model_file)


def test_uncertainty_flag():
    low = Prediction("office", 0.3, {"office": 0.3}, "m", 1.0)
    high = Prediction("office", 0.9, {"office": 0.9}, "m", 1.0)
    assert low.is_uncertain and not high.is_uncertain
