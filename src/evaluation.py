"""Evaluation, metrics and visualization for the handwritten CNN.

Produces the artifacts saved in ``outputs/``:

* ``accuracy.png``                 - training vs validation accuracy curves
* ``loss.png``                     - training vs validation loss curves
* ``confusion_matrix.png``         - row-normalized 62x62 confusion matrix
* ``confusion_matrix_counts.csv``  - raw confusion-matrix counts
* ``classification_report.csv``    - precision / recall / F1 per character
* ``sample_predictions.png``       - example test predictions
* ``metrics.json``                 - headline metrics consumed by the UI
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless backend: works in scripts and on servers.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import classification_report, confusion_matrix

import config


# ---------------------------------------------------------------------------
# Training history helpers
# ---------------------------------------------------------------------------
def _history_value(history: dict, *keys: str) -> list[float] | None:
    """Return the first matching metric list from a Keras history dict."""
    for key in keys:
        if key in history and history[key] is not None:
            return [float(value) for value in history[key]]
    return None


def save_training_history(
    history: dict,
    json_path: Path = config.HISTORY_JSON_PATH,
    csv_path: Path | None = None,
) -> Path:
    """Persist the Keras training history as JSON (and optionally CSV)."""
    clean_history = {
        str(key): [float(value) for value in values]
        for key, values in history.items()
    }
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(clean_history, indent=2), encoding="utf-8")

    if csv_path is not None:
        frame = pd.DataFrame(clean_history)
        frame.index = np.arange(1, len(frame) + 1)
        frame.index.name = "epoch"
        frame.to_csv(csv_path)
    return json_path


def load_training_history(json_path: Path = config.HISTORY_JSON_PATH) -> dict[str, list[float]]:
    """Load a saved training history, raising a helpful error if missing."""
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Training history not found: {json_path}")
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read training history {json_path}: {exc}") from exc


def plot_training_history(
    history: dict,
    outputs_dir: Path = config.OUTPUTS_DIR,
) -> tuple[Path, Path]:
    """Create the accuracy and loss curves from a Keras history dictionary."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    accuracy = _history_value(history, "accuracy", "acc")
    val_accuracy = _history_value(history, "val_accuracy", "val_acc")
    loss = _history_value(history, "loss")
    val_loss = _history_value(history, "val_loss")
    if accuracy is None or loss is None:
        raise ValueError("History must contain at least 'accuracy' and 'loss'.")

    epochs = np.arange(1, len(accuracy) + 1)

    # --- Accuracy curve -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(epochs, accuracy, marker="o", linewidth=2.2, color="#2563eb",
            label="Training accuracy")
    if val_accuracy is not None:
        ax.plot(epochs, val_accuracy, marker="s", linewidth=2.2, color="#16a34a",
                label="Validation accuracy")
        best_epoch = int(np.argmax(val_accuracy)) + 1
        best_value = max(val_accuracy)
        ax.scatter([best_epoch], [best_value], s=110, facecolors="none",
                   edgecolors="#16a34a", linewidths=2, zorder=5)
        ax.annotate(
            f"Best validation: {best_value * 100:.2f}% (epoch {best_epoch})",
            xy=(best_epoch, best_value),
            xytext=(0, -28),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#166534",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#86efac"),
        )
    ax.set_title("Model Accuracy per Epoch", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    ax.set_xticks(epochs)
    fig.tight_layout()
    accuracy_path = outputs_dir / "accuracy.png"
    fig.savefig(accuracy_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Loss curve ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(epochs, loss, marker="o", linewidth=2.2, color="#dc2626",
            label="Training loss")
    if val_loss is not None:
        ax.plot(epochs, val_loss, marker="s", linewidth=2.2, color="#7c3aed",
                label="Validation loss")
        best_epoch = int(np.argmin(val_loss)) + 1
        best_value = min(val_loss)
        ax.scatter([best_epoch], [best_value], s=110, facecolors="none",
                   edgecolors="#7c3aed", linewidths=2, zorder=5)
        ax.annotate(
            f"Lowest validation loss: {best_value:.4f} (epoch {best_epoch})",
            xy=(best_epoch, best_value),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#4c1d95",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f5f3ff", ec="#c4b5fd"),
        )
    ax.set_title("Model Loss per Epoch", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparse Categorical Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    ax.set_xticks(epochs)
    fig.tight_layout()
    loss_path = outputs_dir / "loss.png"
    fig.savefig(loss_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return accuracy_path, loss_path


# ---------------------------------------------------------------------------
# Confusion matrix and classification report
# ---------------------------------------------------------------------------
def compute_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = config.NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw and row-normalized confusion matrices."""
    labels = list(range(num_classes))
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts.astype(np.float64),
        row_sums,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_sums != 0,
    )
    return counts, normalized


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
    output_path: Path = config.CONFUSION_MATRIX_PATH,
    counts_path: Path = config.CONFUSION_MATRIX_COUNTS_PATH,
) -> np.ndarray:
    """Plot and save a row-normalized confusion matrix heatmap.

    With 62 classes a full 62x62 grid is dense, so colours encode every cell
    while text labels are shown on the diagonal and for off-diagonal errors of
    at least 5%. Exact counts are always available in the CSV file.
    """
    names = list(class_names or config.CLASS_NAMES)
    num_classes = len(names)
    counts, normalized = compute_confusion(y_true, y_pred, num_classes=num_classes)

    output_path = Path(output_path)
    counts_path = Path(counts_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts_path.parent.mkdir(parents=True, exist_ok=True)

    # Save raw counts with readable row/column labels.
    pd.DataFrame(counts, index=names, columns=names).to_csv(
        counts_path, index_label="true\\predicted"
    )

    fig_size = (22, 19) if num_classes > 20 else (9, 8)
    fig, ax = plt.subplots(figsize=fig_size)
    image = ax.imshow(normalized, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("Proportion of true class (recall)", fontsize=10)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    tick_size = 7 if num_classes > 20 else 10
    ax.set_xticklabels(names, fontsize=tick_size)
    ax.set_yticklabels(names, fontsize=tick_size)
    ax.set_xlabel("Predicted character", fontsize=12)
    ax.set_ylabel("True character", fontsize=12)
    ax.set_title(
        "Normalized Confusion Matrix - Held-Out Test Set\n"
        "Diagonal = per-class recall; off-diagonal cells >= 0.05 are labelled",
        fontsize=14,
        pad=14,
    )

    # Draw thin grid lines to keep dense cells readable.
    ax.set_xticks(np.arange(-0.5, num_classes, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_classes, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)

    annotation_size = 4.2 if num_classes > 20 else 8
    for row in range(num_classes):
        for col in range(num_classes):
            value = normalized[row, col]
            if row == col or value >= 0.05:
                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=annotation_size,
                    color="white" if value > 0.55 else "black",
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return normalized


def build_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
) -> pd.DataFrame:
    """Return the per-class precision/recall/F1/support report as a DataFrame."""
    names = list(class_names or config.CLASS_NAMES)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(names))),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    frame = pd.DataFrame(report).transpose()
    frame.index.name = "character"
    return frame


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
    output_path: Path = config.CLASSIFICATION_REPORT_PATH,
) -> pd.DataFrame:
    """Save per-character precision/recall/F1 to CSV and return the DataFrame."""
    frame = build_classification_report(y_true, y_pred, class_names)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path)
    return frame


# ---------------------------------------------------------------------------
# Sample prediction gallery
# ---------------------------------------------------------------------------
def plot_sample_predictions(
    x_test: np.ndarray,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str] | None = None,
    output_path: Path = config.SAMPLE_PREDICTIONS_PATH,
    num_samples: int = 16,
    seed: int = config.SEED,
) -> Path:
    """Save a grid of held-out test images with predicted vs true labels."""
    names = list(class_names or config.CLASS_NAMES)
    if len(x_test) == 0:
        raise ValueError("x_test is empty")
    num_samples = min(num_samples, len(x_test))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x_test), size=num_samples, replace=False)
    y_pred = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)

    columns = 4
    rows = int(np.ceil(num_samples / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 2.9))
    axes = np.atleast_1d(axes).ravel()

    for position, index in enumerate(indices):
        ax = axes[position]
        ax.imshow(x_test[index], cmap="gray_r", vmin=0, vmax=255)
        predicted = names[int(y_pred[index])]
        actual = names[int(y_true[index])]
        confidence = float(confidences[index]) * 100.0
        correct = predicted == actual
        title_color = "#15803d" if correct else "#b91c1c"
        ax.set_title(
            f"Pred: {predicted}  ({confidence:.1f}%)\nTrue: {actual}",
            fontsize=10,
            color=title_color,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(title_color)
            spine.set_linewidth(2.0)

    for position in range(num_samples, len(axes)):
        axes[position].axis("off")

    fig.suptitle(
        "Sample Predictions on Held-Out Test Images (green = correct, red = incorrect)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# End-to-end evaluation used by train.py and evaluate.py
# ---------------------------------------------------------------------------
def evaluate_and_save(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
    history: dict | None = None,
    outputs_dir: Path | None = None,
    batch_size: int = 512,
    verbose: int = 1,
) -> tuple[dict, np.ndarray]:
    """Evaluate a trained model on the test set and write every report artifact.

    Returns
    -------
    metrics:
        JSON-serializable headline metrics dictionary.
    probabilities:
        Softmax probabilities for all test samples, shape (N, num_classes).
    """
    from src.dataset import make_tf_dataset

    outputs_dir = Path(outputs_dir or config.OUTPUTS_DIR)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    names = list(class_names or config.CLASS_NAMES)
    num_classes = len(names)
    y_true = np.asarray(y_test, dtype=np.int64)
    if len(x_test) == 0 or len(x_test) != len(y_true):
        raise ValueError("x_test and y_test must be non-empty and the same length")

    # Batched inference keeps memory usage low even for 126k test images.
    test_ds = make_tf_dataset(x_test, y_true, batch_size=batch_size, training=False)
    probabilities = np.asarray(model.predict(test_ds, batch_size=batch_size, verbose=verbose))
    y_pred = probabilities.argmax(axis=1).astype(np.int64)

    # Cross-entropy of the true class (numerically stable clipping).
    true_probabilities = probabilities[np.arange(len(y_true)), y_true]
    test_loss = float(-np.mean(np.log(np.clip(true_probabilities, 1e-7, 1.0))))
    test_accuracy = float(np.mean(y_pred == y_true))

    report_frame = save_classification_report(
        y_true, y_pred, names, output_path=outputs_dir / "classification_report.csv"
    )
    macro = report_frame.loc["macro avg"]
    weighted = report_frame.loc["weighted avg"]

    if history:
        plot_training_history(history, outputs_dir=outputs_dir)
        save_training_history(history, json_path=outputs_dir / "training_history.json")
        accuracy_curve = _history_value(history, "accuracy", "acc") or []
        val_curve = _history_value(history, "val_accuracy", "val_acc") or []
        loss_curve = _history_value(history, "loss") or []
        val_loss_curve = _history_value(history, "val_loss") or []
        epochs_trained = len(accuracy_curve)
        best_train_accuracy = max(accuracy_curve) if accuracy_curve else None
        best_val_accuracy = max(val_curve) if val_curve else None
        final_train_accuracy = accuracy_curve[-1] if accuracy_curve else None
        final_val_accuracy = val_curve[-1] if val_curve else None
        final_train_loss = loss_curve[-1] if loss_curve else None
        final_val_loss = val_loss_curve[-1] if val_loss_curve else None
    else:
        epochs_trained = None
        best_train_accuracy = best_val_accuracy = None
        final_train_accuracy = final_val_accuracy = None
        final_train_loss = final_val_loss = None

    plot_confusion_matrix(
        y_true,
        y_pred,
        names,
        output_path=outputs_dir / "confusion_matrix.png",
        counts_path=outputs_dir / "confusion_matrix_counts.csv",
    )
    plot_sample_predictions(
        x_test,
        y_true,
        probabilities,
        names,
        output_path=outputs_dir / "sample_predictions.png",
    )

    metrics = {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_error_rate": 1.0 - test_accuracy,
        "macro_precision": float(macro["precision"]),
        "macro_recall": float(macro["recall"]),
        "macro_f1": float(macro["f1-score"]),
        "weighted_precision": float(weighted["precision"]),
        "weighted_recall": float(weighted["recall"]),
        "weighted_f1": float(weighted["f1-score"]),
        "num_test_samples": int(len(y_true)),
        "num_classes": int(num_classes),
        "epochs_trained": epochs_trained,
        "final_train_accuracy": final_train_accuracy,
        "final_val_accuracy": final_val_accuracy,
        "best_train_accuracy": best_train_accuracy,
        "best_val_accuracy": best_val_accuracy,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tensorflow_version": tf.__version__,
    }
    # Include the full history in metrics.json too so one file tells the story.
    if history:
        metrics["history"] = {
            str(key): [float(value) for value in values]
            for key, values in history.items()
        }
    metrics_path = outputs_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics, probabilities
