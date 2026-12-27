"""Dataset download, loading and TensorFlow input pipelines.

Two public datasets are combined:

* MNIST       - 70,000 handwritten digits (60,000 train / 10,000 test).
* EMNIST ByClass - 814,255 handwritten characters in 62 classes
  (697,932 train / 116,323 test): digits 0-9, uppercase A-Z and lowercase a-z.

EMNIST ByClass labels already follow the exact order used by this project, so
MNIST digits (labels 0-9) can be appended directly without remapping.
"""

from __future__ import annotations

import gzip
import shutil
import struct
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

import config


# ---------------------------------------------------------------------------
# Generic download helper
# ---------------------------------------------------------------------------
def download_file(url: str, destination: Path, description: str = "file") -> Path:
    """Download ``url`` to ``destination`` with progress output.

    The download is written to a temporary ``.part`` file first and only
    renamed after completion, so an interrupted download never leaves a
    corrupt file at the final path.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[data] Using existing {description}: {destination}")
        return destination

    temp_path = destination.with_suffix(destination.suffix + ".part")
    headers = {"User-Agent": "Mozilla/5.0 (handwritten-character-recognition/1.0)"}
    print(f"[data] Downloading {description} from {url}")
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            last_report = time.time()
            with open(temp_path, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if time.time() - last_report >= 10:
                        if total:
                            pct = downloaded / total * 100
                            print(
                                f"[data]   {downloaded / 1e6:7.1f} / {total / 1e6:.1f} MB "
                                f"({pct:5.1f}%)",
                                flush=True,
                            )
                        else:
                            print(f"[data]   {downloaded / 1e6:7.1f} MB", flush=True)
                        last_report = time.time()
        if total and downloaded != total:
            raise IOError(
                f"Incomplete download: received {downloaded} of {total} bytes from {url}"
            )
        temp_path.replace(destination)
    except Exception:
        # Remove an incomplete temporary file so the next run starts cleanly.
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    print(f"[data] Saved {downloaded / 1e6:.1f} MB to {destination}")
    return destination


# ---------------------------------------------------------------------------
# EMNIST ByClass
# ---------------------------------------------------------------------------
def ensure_emnist_byclass(
    raw_dir: Path = config.EMNIST_DIR,
    download_dir: Path = config.DOWNLOAD_DIR,
) -> Path:
    """Ensure the four EMNIST ByClass IDX gzip files exist locally.

    The official NIST archive is a 562 MB zip containing many EMNIST splits.
    Only the four ByClass files needed by this project are extracted, which
    keeps the local dataset directory small. The archive itself is deleted
    after a successful extraction.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in config.EMNIST_FILES if not (raw_dir / name).exists()]
    if not missing:
        return raw_dir

    archive = Path(download_dir) / "emnist-gzip.zip"
    if not archive.exists() or archive.stat().st_size == 0:
        download_file(config.EMNIST_URL, archive, description="EMNIST archive (562 MB)")

    print(f"[data] Extracting {len(missing)} EMNIST ByClass file(s) to {raw_dir}")
    extracted = 0
    try:
        with zipfile.ZipFile(archive) as zf:
            members = {Path(info.filename).name: info for info in zf.infolist()}
            for name in config.EMNIST_FILES:
                if name not in members:
                    raise FileNotFoundError(
                        f"{name} was not found inside {archive}. "
                        "The downloaded archive may be corrupt or have changed."
                    )
                target = raw_dir / name
                if target.exists():
                    continue
                with zf.open(members[name]) as source, open(target, "wb") as dest:
                    shutil.copyfileobj(source, dest)
                extracted += 1
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Corrupt EMNIST archive: {archive}") from exc

    # Verify every file is now present before removing the large archive.
    still_missing = [name for name in config.EMNIST_FILES if not (raw_dir / name).exists()]
    if still_missing:
        raise RuntimeError(f"EMNIST extraction failed; missing: {still_missing}")
    if extracted:
        print(f"[data] Extracted {extracted} EMNIST file(s)")
    archive.unlink(missing_ok=True)
    return raw_dir


def _read_idx_images(path: Path) -> np.ndarray:
    """Read an IDX3 image file (possibly gzipped) into a uint8 array."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        magic = struct.unpack(">I", handle.read(4))[0]
        if magic != 2051:  # 0x00000803
            raise ValueError(f"Invalid IDX image magic number {magic} in {path}")
        num_images, rows, cols = struct.unpack(">III", handle.read(12))
        buffer = handle.read()
    expected = num_images * rows * cols
    if len(buffer) != expected:
        raise ValueError(
            f"Corrupt IDX image file {path}: expected {expected} bytes, got {len(buffer)}"
        )
    return np.frombuffer(buffer, dtype=np.uint8).reshape(num_images, rows, cols).copy()


def _read_idx_labels(path: Path) -> np.ndarray:
    """Read an IDX1 label file (possibly gzipped) into a int64 array."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        magic = struct.unpack(">I", handle.read(4))[0]
        if magic != 2049:  # 0x00000801
            raise ValueError(f"Invalid IDX label magic number {magic} in {path}")
        num_items = struct.unpack(">I", handle.read(4))[0]
        buffer = handle.read()
    if len(buffer) != num_items:
        raise ValueError(
            f"Corrupt IDX label file {path}: expected {num_items} bytes, got {len(buffer)}"
        )
    return np.frombuffer(buffer, dtype=np.uint8).astype(np.int64)


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    """Return EMNIST images in the same upright orientation as MNIST.

    The raw IDX files store EMNIST images transposed relative to MNIST (the
    NIST files were written in column-major image order).  Transposing each
    28x28 image restores normal reading orientation.
    """
    return np.transpose(images, (0, 2, 1))


def load_emnist_byclass(
    raw_dir: Path = config.EMNIST_DIR,
    download_dir: Path = config.DOWNLOAD_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load EMNIST ByClass as uint8 (N, 28, 28) images and int64 labels."""
    raw_dir = ensure_emnist_byclass(raw_dir, download_dir)

    train_images = _read_idx_images(raw_dir / config.EMNIST_FILES[0])
    train_labels = _read_idx_labels(raw_dir / config.EMNIST_FILES[1])
    test_images = _read_idx_images(raw_dir / config.EMNIST_FILES[2])
    test_labels = _read_idx_labels(raw_dir / config.EMNIST_FILES[3])

    if len(train_images) != len(train_labels) or len(test_images) != len(test_labels):
        raise ValueError("EMNIST image and label counts do not match")
    if train_labels.max() >= config.NUM_CLASSES or test_labels.max() >= config.NUM_CLASSES:
        raise ValueError("EMNIST labels exceed the 62-class range")

    train_images = fix_emnist_orientation(train_images)
    test_images = fix_emnist_orientation(test_images)
    return train_images, train_labels, test_images, test_labels


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------
def ensure_mnist(path: Path = config.MNIST_PATH) -> Path:
    """Download the MNIST npz file into the project's dataset directory."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        download_file(config.MNIST_URL, path, description="MNIST (11 MB)")
    return path


def load_mnist(path: Path = config.MNIST_PATH) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST as uint8 (N, 28, 28) images and int64 labels."""
    path = ensure_mnist(path)
    try:
        with np.load(path, allow_pickle=True) as data:
            x_train = data["x_train"].astype(np.uint8, copy=False)
            y_train = data["y_train"].astype(np.int64, copy=False)
            x_test = data["x_test"].astype(np.uint8, copy=False)
            y_test = data["y_test"].astype(np.int64, copy=False)
    except (OSError, KeyError, ValueError) as exc:
        raise RuntimeError(
            f"Could not read MNIST data from {path}. Delete the file and run again."
        ) from exc
    return x_train, y_train, x_test, y_test


# ---------------------------------------------------------------------------
# Combined data and training/validation split
# ---------------------------------------------------------------------------
def load_combined_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and combine MNIST + EMNIST ByClass.

    Returns
    -------
    x_train, y_train, x_test, y_test
        uint8 arrays shaped (N, 28, 28) and int64 label arrays in [0, 61].
    """
    e_train_x, e_train_y, e_test_x, e_test_y = load_emnist_byclass()
    m_train_x, m_train_y, m_test_x, m_test_y = load_mnist()

    # Shuffle the MNIST samples into the EMNIST stream at load time by simply
    # concatenating; the training pipeline shuffles batches every epoch.
    x_train = np.concatenate([e_train_x, m_train_x], axis=0)
    y_train = np.concatenate([e_train_y, m_train_y], axis=0)
    x_test = np.concatenate([e_test_x, m_test_x], axis=0)
    y_test = np.concatenate([e_test_y, m_test_y], axis=0)

    if x_train.shape[1:] != (config.IMG_SIZE, config.IMG_SIZE):
        raise ValueError(f"Unexpected image shape: {x_train.shape[1:]}")
    return x_train, y_train, x_test, y_test


def limit_per_class(
    x: np.ndarray,
    y: np.ndarray,
    max_per_class: int = config.MAX_TRAIN_PER_CLASS,
    seed: int = config.SEED,
    num_classes: int = config.NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified subsample: keep at most ``max_per_class`` samples per class.

    A value of 0 (or negative) disables the cap and returns the arrays as-is.
    Every class keeps ``min(count, max_per_class)`` randomly selected samples,
    so no character is dropped. This is only applied to the training/validation
    pool; the held-out test set is always evaluated in full.
    """
    if max_per_class is None or max_per_class <= 0:
        return x, y
    if len(x) != len(y):
        raise ValueError("x and y must have the same number of samples")

    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for class_index in range(num_classes):
        indices = np.flatnonzero(y == class_index)
        if len(indices) == 0:
            continue
        if len(indices) > max_per_class:
            indices = rng.choice(indices, size=max_per_class, replace=False)
        selected.append(indices)
    if not selected:
        raise ValueError("No samples available for the requested classes")
    selected_indices = np.concatenate(selected)
    rng.shuffle(selected_indices)
    return x[selected_indices], y[selected_indices]


def stratified_train_val_split(
    x: np.ndarray,
    y: np.ndarray,
    val_fraction: float = config.VAL_FRACTION,
    seed: int = config.SEED,
    num_classes: int = config.NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carve a class-balanced validation set out of the training data.

    The test set is never touched here, so the final evaluation remains an
    unbiased held-out estimate.  Sampling is done per class so rare lowercase
    letters are represented in validation in proportion to their frequency.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if len(x) != len(y):
        raise ValueError("x and y must have the same number of samples")

    rng = np.random.default_rng(seed)
    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []

    for class_index in range(num_classes):
        indices = np.flatnonzero(y == class_index)
        if len(indices) == 0:
            continue  # A class may legitimately be absent in small unit-test data.
        rng.shuffle(indices)
        n_val = int(round(len(indices) * val_fraction))
        if len(indices) > 1:
            n_val = max(1, min(n_val, len(indices) - 1))
        else:
            n_val = 0
        val_indices.append(indices[:n_val])
        train_indices.append(indices[n_val:])

    if not train_indices:
        raise ValueError("No training samples found")
    train_idx = np.concatenate(train_indices)
    val_idx = np.concatenate(val_indices) if val_indices else np.array([], dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def class_distribution(y: np.ndarray, class_names: list[str] | None = None) -> dict[str, int]:
    """Return a character -> sample count mapping for a label array."""
    names = class_names or config.CLASS_NAMES
    counts = np.bincount(y.astype(np.int64), minlength=len(names))
    return {name: int(counts[i]) for i, name in enumerate(names)}


def make_tf_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    training: bool = False,
    seed: int = config.SEED,
    shuffle_buffer: int = 50_000,
):
    """Create an optimized ``tf.data.Dataset`` of normalized image batches.

    Images are expanded to (28, 28, 1) and scaled from uint8 [0, 255] to
    float32 [0, 1] on the fly.  Keeping the source arrays as uint8 avoids
    holding a multi-gigabyte float32 copy of the full dataset in RAM.
    """
    import tensorflow as tf

    if len(x) != len(y):
        raise ValueError("x and y must have the same number of samples")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(shuffle_buffer, len(x)),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _normalize(image, label):
        image = tf.expand_dims(image, axis=-1)  # (28, 28) -> (28, 28, 1)
        image = tf.cast(image, tf.float32) / 255.0  # normalize to [0, 1]
        return image, label

    dataset = dataset.map(_normalize, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset
