# Architecture

## Module contracts

The three parts of the team meet at a few small, stable interfaces. As long as
these signatures stay the same, each person can change their own module freely.

| Interface | Owner | Used by |
|---|---|---|
| `audio.validate_upload(filename, data) -> ext` | Person 1 | pipeline |
| `audio.load_audio(path_or_bytes) -> (y, sr)` | Person 1 | pipeline, training |
| `audio.preprocess(y, sr) -> y` | Person 1 | models |
| `audio.extract_feature_vector(y, sr) -> np.ndarray` (length `FEATURE_SIZE`) | Person 1 | models, training |
| `models.load_predictor() -> Predictor` | Person 2 | app |
| `Predictor.predict(y, sr) -> Prediction` | Person 2 | pipeline |
| `pipeline.analyse(filename, data, predictor) -> AnalysisResult` | Person 3 | app |

### Rules

1. **Constants live in `config.py`.** Sample rate, clip length, class list and the
   confidence threshold are never hard-coded elsewhere.
2. **Feature changes need a version bump.** If `extract_feature_vector` changes
   length or order, increment `FEATURE_VERSION`; old models then refuse to load
   instead of silently giving wrong results.
3. **Models are saved as a bundle**: `{"model", "classes", "feature_version", "name"}`
   via joblib at `models/soundscape_model.joblib`.
4. **User-facing errors** are raised as `AudioValidationError` with a readable message;
   the app shows the message as-is.
5. **Hashes are computed on the original uploaded bytes**, before decoding or resampling.

## Adding a new model (Person 2)

Implement a class with a `name` attribute and a `predict(y, sr) -> Prediction`
method (see `SklearnPredictor`), then return it from `load_predictor()`.
For a CNN, the predictor can call `audio.compute_mel_spectrogram` itself.
No UI changes are needed.

## Prediction flow

1. `validate_upload` checks extension, size and emptiness
2. `compute_hashes` and `extract_metadata` read the original bytes
3. `load_audio` decodes to mono at `SAMPLE_RATE` and checks the minimum duration
4. Mel spectrogram and MFCC are computed for display
5. The predictor preprocesses, extracts features and returns class probabilities
6. If the top probability is below `CONFIDENCE_THRESHOLD`, the UI and report show a warning
