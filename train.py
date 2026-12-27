"""Train the handwritten character CNN from scratch on MNIST + EMNIST ByClass.

Usage (run from the project root):
    python train.py
    python train.py --epochs 10 --batch-size 256

The best model (highest validation accuracy) is saved to
``models/character_model.keras``. After training, the untouched test set is
evaluated and all graphs, reports and metrics are written to ``outputs/``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

# Keep TensorFlow's C++ logging quiet unless a real error occurs.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

import config
from src.dataset import (
    class_distribution,
    limit_per_class,
    load_combined_dataset,
    make_tf_dataset,
    stratified_train_val_split,
)
from src.evaluation import evaluate_and_save
from src.model import build_cnn_model, load_trained_model, save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the handwritten character recognition CNN."
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS,
                        help=f"Maximum training epochs (default: {config.EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE,
                        help=f"Mini-batch size (default: {config.BATCH_SIZE})")
    parser.add_argument("--val-fraction", type=float, default=config.VAL_FRACTION,
                        help=f"Fraction of training data used for validation (default: {config.VAL_FRACTION})")
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE,
                        help=f"Initial Adam learning rate (default: {config.LEARNING_RATE})")
    parser.add_argument("--seed", type=int, default=config.SEED,
                        help=f"Random seed (default: {config.SEED})")
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE,
                        help="Early-stopping patience in epochs (default: 3)")
    parser.add_argument("--max-per-class", type=int, default=config.MAX_TRAIN_PER_CLASS,
                        help=("Maximum training-pool samples kept per class before the "
                              f"train/validation split; 0 = use all data (default: {config.MAX_TRAIN_PER_CLASS})"))
    parser.add_argument("--no-augmentation", action="store_true",
                        help="Disable random rotation/translation/zoom augmentation layers")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if not 0.0 < args.val_fraction < 0.5:
        raise ValueError("--val-fraction must be between 0 and 0.5")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1")
    if args.max_per_class < 0:
        raise ValueError("--max-per-class must be 0 (no cap) or a positive integer")


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible training runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)


def write_dataset_outputs(
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    distribution_path: Path = config.CLASS_DISTRIBUTION_PATH,
) -> pd.DataFrame:
    """Save per-character sample counts for train/validation/test splits."""
    train_counts = class_distribution(y_train)
    val_counts = class_distribution(y_val)
    test_counts = class_distribution(y_test)
    frame = pd.DataFrame(
        {
            "class_index": list(range(config.NUM_CLASSES)),
            "character": config.CLASS_NAMES,
            "train_samples": [train_counts[c] for c in config.CLASS_NAMES],
            "validation_samples": [val_counts[c] for c in config.CLASS_NAMES],
            "test_samples": [test_counts[c] for c in config.CLASS_NAMES],
        }
    )
    frame.to_csv(distribution_path, index=False)
    return frame


def main() -> int:
    args = parse_args()
    validate_args(args)
    set_global_seed(args.seed)

    # Import TensorFlow after seeding the environment.
    import tensorflow as tf
    from tensorflow import keras

    start_time = time.time()
    print("=" * 72)
    print("Handwritten Character Recognition - CNN Training")
    print("=" * 72)
    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__} | NumPy {np.__version__}")
    print(f"Outputs: {config.OUTPUTS_DIR}")
    print(f"Model  : {config.MODEL_PATH}")
    print(
        f"Config : epochs={args.epochs}, batch_size={args.batch_size}, "
        f"val_fraction={args.val_fraction}, lr={args.learning_rate}, "
        f"max_per_class={args.max_per_class or 'unlimited'}, "
        f"augmentation={not args.no_augmentation}, seed={args.seed}"
    )

    # ------------------------------------------------------------------
    # 1. Load datasets (downloads automatically on first run)
    # ------------------------------------------------------------------
    print("\n[1/5] Loading MNIST and EMNIST ByClass datasets...")
    x_all, y_all, x_test, y_test = load_combined_dataset()
    print(f"  Combined training pool : {x_all.shape[0]:,} images")
    print(f"  Held-out test set      : {x_test.shape[0]:,} images")
    total_pool_before_cap = int(x_all.shape[0])

    if len(np.unique(y_all)) != config.NUM_CLASSES:
        raise RuntimeError(
            f"Expected all {config.NUM_CLASSES} classes in training data, "
            f"found {len(np.unique(y_all))}."
        )

    if args.max_per_class > 0:
        x_all, y_all = limit_per_class(
            x_all, y_all, max_per_class=args.max_per_class, seed=args.seed
        )
        print(
            f"  Stratified cap         : <= {args.max_per_class:,} per class -> "
            f"{x_all.shape[0]:,} training-pool images (test set untouched)"
        )

    # ------------------------------------------------------------------
    # 2. Stratified train/validation split (test set stays untouched)
    # ------------------------------------------------------------------
    print(f"\n[2/5] Splitting training data (validation fraction={args.val_fraction})...")
    x_train, y_train, x_val, y_val = stratified_train_val_split(
        x_all, y_all, val_fraction=args.val_fraction, seed=args.seed
    )
    del x_all, y_all
    gc.collect()
    print(f"  Training               : {x_train.shape[0]:,} images")
    print(f"  Validation             : {x_val.shape[0]:,} images")
    print(f"  Test                   : {x_test.shape[0]:,} images")

    distribution = write_dataset_outputs(y_train, y_val, y_test)
    rarest = distribution.loc[distribution["train_samples"].idxmin()]
    print(
        f"  Rarest training class  : '{rarest['character']}' "
        f"({int(rarest['train_samples'])} images); per-class counts saved to "
        f"{config.CLASS_DISTRIBUTION_PATH.name}"
    )

    # ------------------------------------------------------------------
    # 3. Build TensorFlow input pipelines and the CNN
    # ------------------------------------------------------------------
    print("\n[3/5] Building tf.data pipelines and CNN model...")
    train_ds = make_tf_dataset(
        x_train, y_train, batch_size=args.batch_size, training=True, seed=args.seed
    )
    val_ds = make_tf_dataset(x_val, y_val, batch_size=args.batch_size, training=False)

    model = build_cnn_model(
        num_classes=config.NUM_CLASSES,
        input_shape=(config.IMG_SIZE, config.IMG_SIZE, 1),
        learning_rate=args.learning_rate,
        augmentation=not args.no_augmentation,
    )
    model.summary(print_fn=lambda line: print(f"  {line}"))

    # ------------------------------------------------------------------
    # 4. Train with callbacks
    # ------------------------------------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=args.patience,
            min_delta=1e-4,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(filename=str(config.HISTORY_CSV_PATH), append=False),
        keras.callbacks.TerminateOnNaN(),
    ]

    print(f"\n[4/5] Training for up to {args.epochs} epochs...")
    training_start = time.time()
    fit_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
        # The tf.data pipeline already shuffles; disabling Keras' unused
        # shuffle flag avoids a harmless but noisy warning in Keras 3.
        shuffle=False,
    )
    training_seconds = time.time() - training_start
    history = {
        key: [float(value) for value in values]
        for key, values in fit_history.history.items()
    }
    print(
        f"\nTraining finished in {training_seconds / 60.0:.2f} minutes "
        f"({len(history.get('loss', []))} epoch(s) completed)."
    )

    # ------------------------------------------------------------------
    # 5. Save metadata, reload the best checkpoint and evaluate on test
    # ------------------------------------------------------------------
    print("\n[5/5] Saving artifacts and evaluating on the held-out test set...")
    config.CLASS_NAMES_PATH.write_text(
        json.dumps(config.CLASS_NAMES, indent=2), encoding="utf-8"
    )

    # Prefer the best checkpoint written by ModelCheckpoint. If training was
    # interrupted before any checkpoint, fall back to the in-memory model.
    if not config.MODEL_PATH.exists():
        save_model(model, config.MODEL_PATH)
        print(f"  Saved current model to {config.MODEL_PATH}")
        best_model = model
    else:
        print(f"  Loading best validation checkpoint from {config.MODEL_PATH}")
        best_model = load_trained_model(config.MODEL_PATH)

    metadata = {
        "model_name": "handwritten_cnn",
        "architecture": (
            "Input(28,28,1) -> [RandomRotation, RandomTranslation, RandomZoom] -> "
            "Conv2D(24,3,same)+BN+ReLU+MaxPool -> Conv2D(48,3,same)+BN+ReLU+MaxPool -> "
            "Conv2D(96,3,same)+BN+ReLU+MaxPool -> Flatten(864) -> Dropout(0.35) -> "
            "Dense(128,ReLU) -> Dropout(0.35) -> Dense(62,Softmax)"
        ),
        "input_shape": [config.IMG_SIZE, config.IMG_SIZE, 1],
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
        "datasets": [
            "MNIST (digits 0-9)",
            "EMNIST ByClass (0-9, A-Z, a-z; 62 classes)",
        ],
        "training_pool_before_cap": total_pool_before_cap,
        "max_train_per_class": int(args.max_per_class),
        "training_pool_after_cap": int(len(x_train) + len(x_val)),
        "train_samples": int(len(x_train)),
        "validation_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(len(history.get("loss", []))),
        "batch_size": int(args.batch_size),
        "initial_learning_rate": float(args.learning_rate),
        "augmentation": bool(not args.no_augmentation),
        "seed": int(args.seed),
        "training_seconds": round(training_seconds, 2),
        "best_validation_accuracy": float(max(history.get("val_accuracy", [0.0]))),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tensorflow_version": tf.__version__,
    }
    config.MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics, _ = evaluate_and_save(
        best_model,
        x_test,
        y_test,
        class_names=config.CLASS_NAMES,
        history=history,
        outputs_dir=config.OUTPUTS_DIR,
        batch_size=512,
        verbose=1,
    )

    total_minutes = (time.time() - start_time) / 60.0
    print("\n" + "=" * 72)
    print("TRAINING & EVALUATION SUMMARY")
    print("=" * 72)
    print(f"  Best validation accuracy : {metrics['best_val_accuracy'] * 100:.2f}%")
    print(f"  Test accuracy            : {metrics['test_accuracy'] * 100:.2f}%")
    print(f"  Test loss                : {metrics['test_loss']:.4f}")
    print(f"  Macro F1 (62 classes)    : {metrics['macro_f1']:.4f}")
    print(f"  Total time               : {total_minutes:.2f} minutes")
    print("\nArtifacts:")
    for artifact in (
        config.MODEL_PATH,
        config.MODEL_METADATA_PATH,
        config.CLASS_NAMES_PATH,
        config.ACCURACY_PLOT_PATH,
        config.LOSS_PLOT_PATH,
        config.CONFUSION_MATRIX_PATH,
        config.CLASSIFICATION_REPORT_PATH,
        config.SAMPLE_PREDICTIONS_PATH,
        config.METRICS_JSON_PATH,
        config.HISTORY_JSON_PATH,
    ):
        print(f"  - {artifact.relative_to(config.BASE_DIR)}")
    print("\nNext step: streamlit run app.py")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        raise
