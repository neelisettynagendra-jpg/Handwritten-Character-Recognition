"""Inference utilities for single handwritten character recognition."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import config
from src.model import ModelLoadError, ModelNotFoundError, load_trained_model
from src.preprocessing import PreprocessResult, preprocess_character

MODEL_INPUT_SHAPE = (config.IMG_SIZE, config.IMG_SIZE, 1)


class PredictionError(RuntimeError):
    """Raised when a prediction cannot be produced from the supplied input."""


@dataclass
class PredictionResult:
    """A single character prediction with confidence and ranked alternatives."""

    character: str
    class_index: int
    confidence: float
    probabilities: np.ndarray
    top_k: list[tuple[str, int, float]]

    @property
    def confidence_percent(self) -> float:
        return self.confidence * 100.0


def is_model_available(model_path: Path = config.MODEL_PATH) -> bool:
    """Return True when a trained model file exists on disk."""
    return Path(model_path).is_file() and Path(model_path).stat().st_size > 0


def load_class_names(class_names_path: Path = config.CLASS_NAMES_PATH) -> list[str]:
    """Load the ordered class names saved during training.

    Falls back to the canonical 62-character list in config.py if the JSON
    file has not been written yet. The result is validated before use.
    """
    path = Path(class_names_path)
    if path.exists():
        try:
            names = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PredictionError(f"Could not read class names from {path}: {exc}") from exc
    else:
        names = list(config.CLASS_NAMES)
    if not isinstance(names, list) or len(names) != config.NUM_CLASSES:
        raise PredictionError(
            f"Expected {config.NUM_CLASSES} class names, found {len(names) if isinstance(names, list) else 'invalid data'}."
        )
    if any(not isinstance(name, str) or len(name) != 1 for name in names) or len(set(names)) != len(names):
        raise PredictionError("Class names must be 62 unique single characters.")
    return names


@lru_cache(maxsize=4)
def _load_model_cached(model_path_string: str):
    """Cache the loaded Keras model so UI reruns do not reload it every time."""
    return load_trained_model(Path(model_path_string))


def get_model(model_path: Path = config.MODEL_PATH):
    """Return the cached trained model or raise ModelNotFoundError/ModelLoadError."""
    path = Path(model_path).resolve()
    if not is_model_available(path):
        raise ModelNotFoundError(
            f"Trained model not found at {path}. Run 'python train.py' to create it."
        )
    return _load_model_cached(str(path))


def predict_preprocessed(
    normalized_image: np.ndarray,
    model=None,
    class_names: list[str] | None = None,
    model_path: Path = config.MODEL_PATH,
    top_k: int = 5,
) -> PredictionResult:
    """Predict a character from a normalized (28, 28, 1) float image in [0, 1]."""
    if normalized_image is None:
        raise PredictionError("No preprocessed image was provided.")

    array = np.asarray(normalized_image, dtype=np.float32)
    if array.ndim == 2:
        array = array[..., np.newaxis]
    if array.shape != MODEL_INPUT_SHAPE:
        raise PredictionError(
            f"Expected a preprocessed image of shape {MODEL_INPUT_SHAPE}, got {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise PredictionError("Preprocessed image contains invalid values.")
    if float(array.min()) < -1e-4 or float(array.max()) > 1.0 + 1e-4:
        raise PredictionError("Preprocessed image values must lie in the range [0, 1].")

    if model is None:
        model = get_model(model_path)
    names = list(class_names) if class_names is not None else load_class_names()

    try:
        batch = np.expand_dims(array, axis=0)  # (1, 28, 28, 1)
        raw_probabilities = model(batch, training=False)
        probabilities = np.asarray(raw_probabilities, dtype=np.float64).reshape(-1)
    except Exception as exc:
        raise PredictionError(f"Model inference failed: {exc}") from exc

    if probabilities.size != len(names) or not np.all(np.isfinite(probabilities)):
        raise PredictionError(
            "Model output is incompatible with the configured class names. "
            "Retrain the model with 'python train.py'."
        )
    total = float(probabilities.sum())
    if total <= 0:
        raise PredictionError("Model returned an invalid probability distribution.")
    probabilities = probabilities / total  # guard against tiny rounding drift

    class_index = int(np.argmax(probabilities))
    order = np.argsort(-probabilities)
    k = max(1, min(int(top_k), len(names)))
    ranked = [
        (names[int(i)], int(i), float(probabilities[int(i)]))
        for i in order[:k]
    ]
    return PredictionResult(
        character=names[class_index],
        class_index=class_index,
        confidence=float(probabilities[class_index]),
        probabilities=probabilities,
        top_k=ranked,
    )


def predict_from_image(
    image: np.ndarray,
    model=None,
    class_names: list[str] | None = None,
    model_path: Path = config.MODEL_PATH,
    top_k: int = 5,
) -> tuple[PredictionResult, PreprocessResult]:
    """Preprocess a raw image and classify it.

    Returns both the prediction and the preprocessing details so the caller
    can display intermediate images.
    """
    preprocessing = preprocess_character(image)
    names = list(class_names) if class_names is not None else load_class_names()
    if model is None:
        model = get_model(model_path)
    result = predict_preprocessed(
        preprocessing.normalized,
        model=model,
        class_names=names,
        top_k=top_k,
    )
    return result, preprocessing


def format_prediction_text(result: PredictionResult) -> str:
    """Format a prediction for command-line output."""
    lines = [
        f"Predicted character : {result.character}",
        f"Confidence          : {result.confidence_percent:.2f}%",
    ]
    if result.top_k:
        lines.append("Top predictions     :")
        for name, _, probability in result.top_k:
            lines.append(f"  {name}  {probability * 100:6.2f}%")
    return "\n".join(lines)
