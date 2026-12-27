"""Predict a handwritten character from an image file using the trained CNN.

Usage:
    python predict.py path\\to\\character.png
    python predict.py path\\to\\character.png --top-k 3
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import config
from src.model import ModelLoadError, ModelNotFoundError
from src.prediction import (
    PredictionError,
    format_prediction_text,
    get_model,
    is_model_available,
    load_class_names,
    predict_from_image,
)
from src.preprocessing import PreprocessingError, decode_image_bytes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize a handwritten digit or English letter from an image."
    )
    parser.add_argument("image", type=Path, help="Path to a PNG, JPG or JPEG image")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of ranked predictions to display (default: 5)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=config.MODEL_PATH,
        help=f"Path to the trained .keras model (default: {config.MODEL_PATH})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not is_model_available(args.model):
        print(
            f"ERROR: Trained model not found at {args.model}\n"
            "Train it first with: python train.py",
            file=sys.stderr,
        )
        return 1

    if not args.image.exists() or not args.image.is_file():
        print(f"ERROR: Image file not found: {args.image}", file=sys.stderr)
        return 1

    suffix = args.image.suffix.lower().lstrip(".")
    if suffix not in (*config.ALLOWED_UPLOAD_EXTENSIONS, "bmp", "webp"):
        print(
            f"ERROR: Unsupported image extension '.{suffix}'. "
            "Use PNG, JPG or JPEG.",
            file=sys.stderr,
        )
        return 1

    try:
        image = decode_image_bytes(args.image.read_bytes())
        model = get_model(args.model)
        class_names = load_class_names()
        result, preprocess = predict_from_image(
            image,
            model=model,
            class_names=class_names,
            top_k=args.top_k,
        )
    except (PreprocessingError, PredictionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (ModelNotFoundError, ModelLoadError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR: Could not read image: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # Defensive: never dump an unfriendly traceback for users.
        print(f"ERROR: Unexpected failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Image: {args.image}")
    print(
        f"Detected bounding box: {preprocess.bounding_box}, "
        f"background inverted: {preprocess.inverted}"
    )
    print(format_prediction_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
