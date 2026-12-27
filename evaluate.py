"""Re-evaluate the saved CNN on the held-out test set without retraining.

Usage:
    python evaluate.py
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import config
from src.dataset import load_combined_dataset
from src.evaluation import evaluate_and_save, load_training_history
from src.model import ModelLoadError, ModelNotFoundError, load_trained_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the saved handwritten CNN.")
    parser.add_argument("--batch-size", type=int, default=512, help="Inference batch size")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    if not config.MODEL_PATH.exists():
        print(
            f"ERROR: Trained model not found at {config.MODEL_PATH}.\n"
            "Run 'python train.py' first."
        )
        return 1

    print(f"Loading model from {config.MODEL_PATH} ...")
    model = load_trained_model(config.MODEL_PATH)

    history = None
    if config.HISTORY_JSON_PATH.exists():
        try:
            history = load_training_history(config.HISTORY_JSON_PATH)
        except RuntimeError as exc:
            print(f"WARNING: {exc}. Training curves will not be regenerated.")

    start = time.time()
    print("Loading MNIST + EMNIST ByClass test data ...")
    _, _, x_test, y_test = load_combined_dataset()

    metrics, _ = evaluate_and_save(
        model,
        x_test,
        y_test,
        class_names=config.CLASS_NAMES,
        history=history,
        outputs_dir=config.OUTPUTS_DIR,
        batch_size=args.batch_size,
        verbose=1,
    )

    print("\nEvaluation complete in %.1f seconds" % (time.time() - start))
    print(f"  Test accuracy : {metrics['test_accuracy'] * 100:.2f}%")
    print(f"  Test loss     : {metrics['test_loss']:.4f}")
    print(f"  Macro F1      : {metrics['macro_f1']:.4f}")
    print(f"  Artifacts     : {config.OUTPUTS_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ModelNotFoundError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
    except ModelLoadError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        raise
