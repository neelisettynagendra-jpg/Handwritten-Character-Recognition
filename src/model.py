"""Convolutional Neural Network architecture for handwritten characters.

The model is trained from scratch (no pretrained weights) on MNIST + EMNIST
ByClass and classifies 62 classes: 0-9, A-Z and a-z.

Architecture
------------
Input (28x28x1)
  -> light on-the-fly affine augmentation (training only)
  -> Conv2D(24) + BatchNorm + ReLU -> MaxPool        (14x14)
  -> Conv2D(48) + BatchNorm + ReLU -> MaxPool        (7x7)
  -> Conv2D(96) + BatchNorm + ReLU -> MaxPool        (3x3)
  -> Flatten (864 features)
  -> Dropout(0.35) -> Dense(128, ReLU) -> Dropout(0.35)
  -> Dense(62, Softmax)

The compact channel widths keep CPU training practical while still providing
three learned feature-extraction stages and about 171k parameters.
"""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model file does not exist."""


class ModelLoadError(RuntimeError):
    """Raised when the saved model exists but cannot be loaded."""


def _conv_block(
    inputs: tf.Tensor,
    filters: int,
    name: str,
    pool: bool = True,
) -> tf.Tensor:
    """Convolution -> BatchNorm -> ReLU (-> MaxPool) feature-extraction block.

    Convolutions use 3x3 kernels with 'same' padding so spatial size is only
    reduced by pooling. BatchNorm stabilizes and speeds up training; ReLU adds
    the non-linearity needed to learn stroke combinations.
    """
    x = layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,  # BatchNorm supplies the learnable bias.
        kernel_initializer="he_normal",
        name=f"{name}_conv",
    )(inputs)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    if pool:
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"{name}_pool")(x)
    return x


def build_cnn_model(
    num_classes: int = config.NUM_CLASSES,
    input_shape: tuple[int, int, int] = (config.IMG_SIZE, config.IMG_SIZE, 1),
    learning_rate: float = config.LEARNING_RATE,
    augmentation: bool = True,
) -> keras.Model:
    """Build and compile the CNN classifier.

    Parameters
    ----------
    num_classes:
        Number of output classes (62).
    input_shape:
        Shape of one normalized sample, (28, 28, 1).
    learning_rate:
        Initial Adam learning rate.
    augmentation:
        When True, small rotations/translations/zooms are applied during
        training to improve robustness to differently positioned inputs.
        These layers are automatically disabled during inference.
    """
    inputs = keras.Input(shape=input_shape, name="character_image")

    x = inputs
    if augmentation:
        # Training-only data augmentation. ``fill_value=0.0`` keeps the
        # background black after rotation/shift (foreground is white = 1.0).
        x = layers.RandomRotation(
            factor=0.04, fill_mode="constant", fill_value=0.0, name="aug_rotation"
        )(x)
        x = layers.RandomTranslation(
            height_factor=0.06,
            width_factor=0.06,
            fill_mode="constant",
            fill_value=0.0,
            name="aug_translation",
        )(x)
        x = layers.RandomZoom(
            height_factor=0.06,
            width_factor=0.06,
            fill_mode="constant",
            fill_value=0.0,
            name="aug_zoom",
        )(x)

    # Feature extraction: three convolutional + max-pooling stages.
    x = _conv_block(x, 24, name="block1")   # 28x28 -> 14x14
    x = _conv_block(x, 48, name="block2")   # 14x14 -> 7x7
    x = _conv_block(x, 96, name="block3")   # 7x7   -> 3x3

    # Classification head.
    x = layers.Flatten(name="flatten")(x)          # 3 * 3 * 96 = 864 features
    x = layers.Dropout(0.35, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.35, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="character_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="handwritten_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_model(model: keras.Model, path: str | Path = config.MODEL_PATH) -> Path:
    """Save the complete Keras model (architecture + trained weights)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


def load_trained_model(path: str | Path = config.MODEL_PATH) -> keras.Model:
    """Load the saved CNN for inference without recompiling training state.

    Raises
    ------
    ModelNotFoundError
        If the model file has not been trained/saved yet.
    ModelLoadError
        If the file is corrupt or incompatible with the current environment.
    """
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model not found at {path}. Run 'python train.py' first."
        )
    try:
        return keras.models.load_model(path, compile=False)
    except Exception as exc:  # Keras raises several exception types.
        raise ModelLoadError(
            f"Could not load the trained model from {path}: {exc}"
        ) from exc
