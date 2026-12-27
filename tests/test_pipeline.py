"""Tests for the dataset helpers, CNN model, prediction logic and evaluation outputs.

These tests are fast and self-contained: they use synthetic images/arrays and a
fake probability model, so they do not need the full 700 MB dataset or a fully
trained model.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras import layers

import config
from src.dataset import (
    class_distribution,
    limit_per_class,
    make_tf_dataset,
    stratified_train_val_split,
)
from src.evaluation import (
    build_classification_report,
    compute_confusion,
    load_training_history,
    plot_confusion_matrix,
    plot_sample_predictions,
    plot_training_history,
    save_classification_report,
    save_training_history,
)
from src.model import (
    ModelNotFoundError,
    build_cnn_model,
    load_trained_model,
    save_model,
)
from src.prediction import (
    PredictionError,
    format_prediction_text,
    is_model_available,
    load_class_names,
    predict_from_image,
    predict_preprocessed,
)
from src.preprocessing import PreprocessingError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class FakeProbabilityModel:
    """Deterministic stand-in for the Keras model that returns chosen probabilities."""

    def __init__(self, index: int, probability: float = 0.90):
        self.index = index
        self.probability = probability
        self.calls = 0

    def __call__(self, batch, training=False):
        self.calls += 1
        batch_size = int(np.asarray(batch).shape[0])
        probabilities = np.full((batch_size, config.NUM_CLASSES), 0.0, dtype=np.float32)
        probabilities[:, self.index] = self.probability
        # Spread the remaining probability over all other classes.
        remaining = (1.0 - self.probability) / (config.NUM_CLASSES - 1)
        probabilities += remaining
        probabilities[:, self.index] = self.probability
        return tf.constant(probabilities, dtype=tf.float32)


def draw_character_image(text: str = "A") -> np.ndarray:
    image = np.full((300, 300), 255, dtype=np.uint8)
    cv2.putText(image, text, (65, 230), cv2.FONT_HERSHEY_SIMPLEX, 6.8, 0, 18, cv2.LINE_AA)
    return image


# ---------------------------------------------------------------------------
# Dataset utilities
# ---------------------------------------------------------------------------
def test_limit_per_class_keeps_every_class_and_is_deterministic():
    # 62 classes with 20 samples each; each image stores its own class label.
    y = np.repeat(np.arange(config.NUM_CLASSES), 20)
    x = y.astype(np.uint8).reshape(len(y), 1, 1)

    x_capped, y_capped = limit_per_class(x, y, max_per_class=5, seed=7)
    counts = class_distribution(y_capped)

    assert len(x_capped) == len(y_capped) == config.NUM_CLASSES * 5
    assert all(count == 5 for count in counts.values())
    np.testing.assert_array_equal(x_capped[:, 0, 0].astype(np.int64), y_capped)

    # Same seed -> identical subset; disabling the cap returns the original data.
    x_capped_again, y_capped_again = limit_per_class(x, y, max_per_class=5, seed=7)
    np.testing.assert_array_equal(x_capped, x_capped_again)
    np.testing.assert_array_equal(y_capped, y_capped_again)

    x_all, y_all = limit_per_class(x, y, max_per_class=0)
    assert len(x_all) == len(x) and len(y_all) == len(y)


def test_limit_per_class_validates_lengths():
    with pytest.raises(ValueError):
        limit_per_class(np.zeros((10, 1)), np.zeros(9, dtype=int), max_per_class=2)


def test_stratified_split_is_disjoint_stratified_and_preserves_totals():
    samples_per_class = 20
    y = np.repeat(np.arange(config.NUM_CLASSES), samples_per_class)
    x = np.arange(len(y), dtype=np.int64).reshape(len(y), 1, 1)

    x_train, y_train, x_val, y_val = stratified_train_val_split(
        x, y, val_fraction=0.1, seed=42
    )

    assert len(x_train) + len(x_val) == len(x)
    assert set(x_train.ravel().tolist()).isdisjoint(set(x_val.ravel().tolist()))
    assert len(x_train) == config.NUM_CLASSES * 18
    assert len(x_val) == config.NUM_CLASSES * 2
    # Every class has exactly 18 train and 2 validation samples.
    np.testing.assert_array_equal(np.bincount(y_train, minlength=62), np.full(62, 18))
    np.testing.assert_array_equal(np.bincount(y_val, minlength=62), np.full(62, 2))


def test_stratified_split_validation_errors():
    with pytest.raises(ValueError):
        stratified_train_val_split(np.zeros((10, 1)), np.zeros(10), val_fraction=0.0)
    with pytest.raises(ValueError):
        stratified_train_val_split(np.zeros((10, 1)), np.zeros(9), val_fraction=0.1)


def test_make_tf_dataset_normalizes_and_batches():
    x = np.stack([np.full((28, 28), 255, dtype=np.uint8), np.full((28, 28), 0, dtype=np.uint8)])
    y = np.array([3, 5], dtype=np.int64)
    dataset = make_tf_dataset(x, y, batch_size=2, training=False)

    batches = list(dataset.as_numpy_iterator())
    assert len(batches) == 1
    images, labels = batches[0]
    assert images.shape == (2, 28, 28, 1)
    assert images.dtype == np.float32
    assert float(images[0].max()) == pytest.approx(1.0)
    assert float(images[0].min()) == pytest.approx(1.0)
    assert float(images[1].max()) == pytest.approx(0.0)
    np.testing.assert_array_equal(labels, y)


# ---------------------------------------------------------------------------
# CNN architecture
# ---------------------------------------------------------------------------
def test_cnn_architecture_contains_required_layers_and_softmax_output():
    model = build_cnn_model(num_classes=config.NUM_CLASSES, augmentation=True)

    conv_layers = [layer for layer in model.layers if isinstance(layer, layers.Conv2D)]
    pool_layers = [layer for layer in model.layers if isinstance(layer, layers.MaxPooling2D)]
    dense_layers = [layer for layer in model.layers if isinstance(layer, layers.Dense)]
    dropout_layers = [layer for layer in model.layers if isinstance(layer, layers.Dropout)]
    flatten_layers = [layer for layer in model.layers if isinstance(layer, layers.Flatten)]
    relu_layers = [
        layer
        for layer in model.layers
        if isinstance(layer, layers.Activation) and layer.activation.__name__ == "relu"
    ]

    assert len(conv_layers) == 3
    assert len(pool_layers) == 3
    assert len(flatten_layers) == 1
    assert len(dense_layers) == 2
    assert len(dropout_layers) == 2
    assert len(relu_layers) >= 3
    assert dense_layers[-1].units == 62
    assert dense_layers[-1].activation.__name__ == "softmax"
    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 62)

    dummy = np.zeros((2, 28, 28, 1), dtype=np.float32)
    probabilities = model(dummy, training=False).numpy()
    assert probabilities.shape == (2, 62)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2), atol=1e-5)
    assert float(probabilities.min()) >= 0.0


def test_model_save_and_load_roundtrip(tmp_path):
    model = build_cnn_model(num_classes=10, learning_rate=1e-3, augmentation=False)
    sample = np.zeros((1, 28, 28, 1), dtype=np.float32)
    sample[0, 8:20, 10:18, 0] = 1.0
    before = model(sample, training=False).numpy()

    path = tmp_path / "test_model.keras"
    save_model(model, path)
    assert path.exists() and path.stat().st_size > 0

    loaded = load_trained_model(path)
    after = loaded(sample, training=False).numpy()
    np.testing.assert_allclose(before, after, atol=1e-6)


def test_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="Trained model not found"):
        load_trained_model(tmp_path / "does_not_exist.keras")


# ---------------------------------------------------------------------------
# Prediction logic
# ---------------------------------------------------------------------------
def test_prediction_uses_model_probabilities_not_hardcoded_values():
    image = np.zeros((28, 28, 1), dtype=np.float32)
    image[6:22, 9:19, 0] = 1.0

    model_a = FakeProbabilityModel(config.CLASS_NAMES.index("A"), 0.82)
    result_a = predict_preprocessed(
        image, model=model_a, class_names=config.CLASS_NAMES, top_k=5
    )
    assert result_a.character == "A"
    assert result_a.class_index == config.CLASS_NAMES.index("A")
    assert result_a.confidence == pytest.approx(0.82, abs=1e-5)
    assert len(result_a.top_k) == 5
    assert result_a.top_k[0][0] == "A"
    probabilities = [item[2] for item in result_a.top_k]
    assert probabilities == sorted(probabilities, reverse=True)
    assert model_a.calls == 1

    # Changing the model output changes the predicted character.
    model_b = FakeProbabilityModel(config.CLASS_NAMES.index("a"), 0.71)
    result_b = predict_preprocessed(
        image, model=model_b, class_names=config.CLASS_NAMES, top_k=3
    )
    assert result_b.character == "a"
    assert result_b.confidence == pytest.approx(0.71, abs=1e-5)
    assert len(result_b.top_k) == 3

    text = format_prediction_text(result_a)
    assert "Predicted character : A" in text
    assert "82.00%" in text


@pytest.mark.parametrize(
    "bad_image",
    [
        None,
        np.zeros((27, 28, 1), dtype=np.float32),
        np.zeros((28, 28, 2), dtype=np.float32),
        np.full((28, 28, 1), 1.5, dtype=np.float32),
        np.full((28, 28, 1), np.nan, dtype=np.float32),
    ],
)
def test_predict_preprocessed_rejects_invalid_inputs(bad_image):
    model = FakeProbabilityModel(0)
    with pytest.raises(PredictionError):
        predict_preprocessed(
            bad_image, model=model, class_names=config.CLASS_NAMES, top_k=3
        )


def test_predict_from_image_runs_preprocessing_then_prediction():
    model = FakeProbabilityModel(config.CLASS_NAMES.index("7"), 0.93)
    result, preprocessing = predict_from_image(
        draw_character_image("7"),
        model=model,
        class_names=config.CLASS_NAMES,
        top_k=3,
    )
    assert result.character == "7"
    assert result.confidence == pytest.approx(0.93, abs=1e-5)
    assert preprocessing.normalized.shape == (28, 28, 1)
    assert preprocessing.normalized.dtype == np.float32
    assert model.calls == 1

    with pytest.raises(PreprocessingError):
        predict_from_image(
            np.full((50, 50), 255, dtype=np.uint8),
            model=model,
            class_names=config.CLASS_NAMES,
        )


def test_class_names_loading_and_validation(tmp_path):
    names = load_class_names(config.CLASS_NAMES_PATH if config.CLASS_NAMES_PATH.exists() else tmp_path / "missing.json")
    assert names == config.CLASS_NAMES
    assert len(names) == 62
    assert names[:10] == list("0123456789")
    assert names[10:36] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert names[36:] == list("abcdefghijklmnopqrstuvwxyz")

    invalid_path = tmp_path / "class_names.json"
    invalid_path.write_text(json.dumps(["A", "B"]), encoding="utf-8")
    with pytest.raises(PredictionError, match="class names"):
        load_class_names(invalid_path)


def test_is_model_available_checks_existence_and_size(tmp_path):
    path = tmp_path / "model.keras"
    assert is_model_available(path) is False
    path.write_bytes(b"")  # zero-byte file is not a usable model
    assert is_model_available(path) is False
    path.write_bytes(b"content")
    assert is_model_available(path) is True


# ---------------------------------------------------------------------------
# Evaluation artifacts
# ---------------------------------------------------------------------------
def _synthetic_predictions() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    num_samples = 320
    y_true = rng.integers(0, config.NUM_CLASSES, size=num_samples)
    y_pred = y_true.copy()
    # Introduce a few realistic mistakes so off-diagonal cells are exercised.
    mistake_positions = rng.choice(num_samples, size=24, replace=False)
    y_pred[mistake_positions] = (y_pred[mistake_positions] + 1) % config.NUM_CLASSES
    x_test = rng.integers(0, 255, size=(num_samples, 28, 28), dtype=np.uint8)
    probabilities = np.full((num_samples, config.NUM_CLASSES), 0.001, dtype=np.float32)
    probabilities[np.arange(num_samples), y_pred] = 0.9
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return y_true, y_pred, x_test, probabilities


def test_training_history_json_csv_and_curves(tmp_path):
    history = {
        "accuracy": [0.50, 0.72, 0.83, 0.88],
        "val_accuracy": [0.52, 0.70, 0.81, 0.86],
        "loss": [2.1, 1.2, 0.8, 0.6],
        "val_loss": [2.0, 1.3, 0.9, 0.7],
    }
    json_path = tmp_path / "history.json"
    csv_path = tmp_path / "history.csv"
    save_training_history(history, json_path=json_path, csv_path=csv_path)
    assert json_path.exists() and csv_path.exists()
    loaded = load_training_history(json_path)
    assert loaded["accuracy"] == history["accuracy"]

    accuracy_path, loss_path = plot_training_history(history, outputs_dir=tmp_path)
    assert accuracy_path.exists() and accuracy_path.stat().st_size > 5000
    assert loss_path.exists() and loss_path.stat().st_size > 5000


def test_confusion_matrix_report_and_sample_gallery(tmp_path):
    y_true, y_pred, x_test, probabilities = _synthetic_predictions()

    counts, normalized = compute_confusion(y_true, y_pred)
    assert counts.shape == (62, 62)
    np.testing.assert_array_equal(counts.sum(axis=1), np.bincount(y_true, minlength=62))
    rows_with_data = counts.sum(axis=1) > 0
    np.testing.assert_allclose(normalized[rows_with_data].sum(axis=1), 1.0)

    cm_path = tmp_path / "confusion_matrix.png"
    counts_path = tmp_path / "confusion_matrix_counts.csv"
    plot_confusion_matrix(y_true, y_pred, output_path=cm_path, counts_path=counts_path)
    assert cm_path.exists() and cm_path.stat().st_size > 20000
    assert counts_path.exists()

    report_path = tmp_path / "classification_report.csv"
    report = save_classification_report(y_true, y_pred, output_path=report_path)
    assert report_path.exists()
    assert report.shape[0] == config.NUM_CLASSES + 3  # classes + accuracy + 2 averages
    assert 0.0 <= float(report.loc["macro avg", "f1-score"]) <= 1.0

    frame = build_classification_report(y_true, y_pred)
    assert list(frame.columns) == ["precision", "recall", "f1-score", "support"]

    sample_path = tmp_path / "sample_predictions.png"
    plot_sample_predictions(
        x_test, y_true, probabilities, output_path=sample_path, num_samples=12
    )
    assert sample_path.exists() and sample_path.stat().st_size > 10000


def test_confusion_computation_with_small_sample():
    y_true = np.array([0, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 1])
    counts, normalized = compute_confusion(y_true, y_pred, num_classes=4)
    assert counts[0, 0] == 1 and counts[0, 1] == 1 and counts[1, 1] == 1 and counts[2, 1] == 1
    assert normalized[0, 0] == pytest.approx(0.5)
    assert normalized[1, 1] == pytest.approx(1.0)
    assert normalized[3, :].sum() == 0.0
