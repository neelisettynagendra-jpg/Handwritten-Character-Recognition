"""Central configuration for the Handwritten Character Recognition project.

All paths are derived from this file's location so the application can be
launched from any working directory (IDEs, Windows CMD, tests, etc.).
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
EMNIST_DIR = DATASET_DIR / "emnist_byclass"
DOWNLOAD_DIR = DATASET_DIR / "downloads"
MNIST_PATH = DATASET_DIR / "mnist.npz"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "character_model.keras"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

OUTPUTS_DIR = BASE_DIR / "outputs"
CLASS_DISTRIBUTION_PATH = OUTPUTS_DIR / "class_distribution.csv"
ACCURACY_PLOT_PATH = OUTPUTS_DIR / "accuracy.png"
LOSS_PLOT_PATH = OUTPUTS_DIR / "loss.png"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
CONFUSION_MATRIX_COUNTS_PATH = OUTPUTS_DIR / "confusion_matrix_counts.csv"
CLASSIFICATION_REPORT_PATH = OUTPUTS_DIR / "classification_report.csv"
HISTORY_JSON_PATH = OUTPUTS_DIR / "training_history.json"
HISTORY_CSV_PATH = OUTPUTS_DIR / "training_log.csv"
METRICS_JSON_PATH = OUTPUTS_DIR / "metrics.json"
SAMPLE_PREDICTIONS_PATH = OUTPUTS_DIR / "sample_predictions.png"

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------
# EMNIST ByClass contains 62 classes: 0-9, A-Z, a-z.  EMNIST Balanced only
# contains 47 classes (it is missing most lowercase letters), so ByClass is
# required to meet the 62-character requirement.
EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

EMNIST_FILES = (
    "emnist-byclass-train-images-idx3-ubyte.gz",
    "emnist-byclass-train-labels-idx1-ubyte.gz",
    "emnist-byclass-test-images-idx3-ubyte.gz",
    "emnist-byclass-test-labels-idx1-ubyte.gz",
)

# ---------------------------------------------------------------------------
# Model / training configuration
# ---------------------------------------------------------------------------
IMG_SIZE = 28
NUM_CLASSES = 62
CLASS_NAMES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

SEED = 42
BATCH_SIZE = 256
EPOCHS = 10
VAL_FRACTION = 0.10
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 3
REDUCE_LR_PATIENCE = 2

# CPU-friendly stratified cap on the training pool: every class keeps at most
# this many samples before the train/validation split.  Without the cap the
# combined pool is heavily dominated by digit images (about 405k of 758k);
# capping at 10k keeps every one of the 62 classes, retains all rare lowercase
# samples and cuts one CPU epoch from ~7 minutes to ~3.5 minutes.  The test set
# is never subsampled.  Set to 0 (or pass --max-per-class 0) to train on all
# 757,932 training images.
MAX_TRAIN_PER_CLASS = 10_000

# Accepted upload formats for the Streamlit application.
ALLOWED_UPLOAD_EXTENSIONS = ("png", "jpg", "jpeg")
MAX_UPLOAD_SIZE_MB = 10

# Ensure the standard output directories exist when this module is imported.
for _directory in (MODELS_DIR, OUTPUTS_DIR, EMNIST_DIR, DOWNLOAD_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
