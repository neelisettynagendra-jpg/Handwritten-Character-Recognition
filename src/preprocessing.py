"""OpenCV preprocessing pipeline for handwritten character images.

The preprocessing mirrors the way MNIST / EMNIST characters are normalized:

1. Decode the uploaded image (PNG/JPG/JPEG) and convert it to grayscale.
2. Remove noise with a light Gaussian blur and correct uneven lighting.
3. Detect the background polarity (dark-on-light or light-on-dark) and apply
   Otsu thresholding so the strokes become white foreground on black.
4. Remove tiny connected-component specks while keeping dots on letters such
   as ``i`` and ``j``.
5. Crop the character to its bounding box.
6. Resize the character (preserving aspect ratio) into a 20x20 box, pad it to
   28x28 and centre it by centre of mass, matching the MNIST layout.
7. Normalize pixel intensities to float32 in [0, 1].

All functions raise :class:`PreprocessingError` with a user-friendly message
for invalid, corrupt, blank or unusable images, so the UI never crashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import config


class PreprocessingError(ValueError):
    """Raised when an image cannot be decoded or contains no character."""


@dataclass
class PreprocessResult:
    """Detailed output of the preprocessing pipeline (also used by the UI)."""

    grayscale: np.ndarray          # uint8 (H, W) original grayscale
    thresholded: np.ndarray        # uint8 (H, W) cleaned binary, 255 = foreground
    cropped: np.ndarray            # uint8 (h, w) bounding-box crop, 255 = foreground
    padded: np.ndarray             # uint8 (28, 28) centred character, 255 = foreground
    normalized: np.ndarray         # float32 (28, 28, 1) scaled to [0, 1]
    bounding_box: tuple[int, int, int, int]  # (x, y, w, h) in thresholded image
    inverted: bool                 # True when a light-on-dark image was inverted
    foreground_ratio: float        # fraction of foreground pixels after cleaning


# ---------------------------------------------------------------------------
# Image loading / colour conversion
# ---------------------------------------------------------------------------
def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode PNG/JPG/JPEG bytes into an OpenCV image (BGR, BGRA or gray).

    Raises
    ------
    PreprocessingError
        If the bytes are empty, corrupt or not a supported image format.
    """
    if not image_bytes:
        raise PreprocessingError("The uploaded file is empty.")
    try:
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    except (ValueError, cv2.error) as exc:
        raise PreprocessingError("The file could not be decoded as an image.") from exc
    if image is None or image.size == 0:
        raise PreprocessingError(
            "Unsupported or corrupt image. Please upload a valid PNG, JPG or JPEG file."
        )
    return image


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk, including paths containing non-ASCII characters."""
    path = Path(path)
    if not path.exists() or not path.is_file():
        raise PreprocessingError(f"Image file not found: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PreprocessingError(f"Could not read image file: {path}") from exc
    return decode_image_bytes(data)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale/BGR/BGRA image to an 8-bit single-channel image.

    Transparent PNGs are composited onto white (for dark ink) or black (for
    light ink) before grayscale conversion, depending on the brightness of the
    opaque pixels. This prevents transparent backgrounds from turning black
    or losing the strokes.
    """
    if image is None:
        raise PreprocessingError("No image was provided.")
    array = np.asarray(image)
    if array.size == 0:
        raise PreprocessingError("The image is empty.")

    # Accept float images in [0, 1] or [0, 255] as well as integer images.
    if np.issubdtype(array.dtype, np.floating):
        if not np.all(np.isfinite(array)):
            raise PreprocessingError("The image contains invalid (NaN/Inf) pixels.")
        scale = 255.0 if array.max() <= 1.0 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        if array.dtype == np.uint16:
            array = (array / 257.0).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)

    if array.ndim == 2:
        return np.ascontiguousarray(array)

    if array.ndim != 3:
        raise PreprocessingError("Unsupported image dimensions.")

    channels = array.shape[2]
    if channels == 1:
        return np.ascontiguousarray(array[:, :, 0])

    if channels == 4:
        alpha = array[:, :, 3].astype(np.float32) / 255.0
        opaque = alpha > 0.5
        if not np.any(opaque):
            raise PreprocessingError("The PNG image is fully transparent.")
        bgr = array[:, :, :3]
        opaque_luma = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[opaque].mean())
        background = 0.0 if opaque_luma > 127.0 else 255.0
        composited = bgr.astype(np.float32) * alpha[..., None] + background * (
            1.0 - alpha[..., None]
        )
        array = np.clip(composited, 0, 255).astype(np.uint8)

    if array.shape[2] == 1:
        return np.ascontiguousarray(array[:, :, 0])
    if array.shape[2] >= 3:
        return cv2.cvtColor(array[:, :, :3], cv2.COLOR_BGR2GRAY)

    raise PreprocessingError("Unsupported number of image channels.")


# ---------------------------------------------------------------------------
# Thresholding and character isolation
# ---------------------------------------------------------------------------
def _estimate_background(gray: np.ndarray) -> float:
    """Estimate background intensity from a thin frame around the image."""
    border = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    ).astype(np.float32)
    return float(np.median(border))


def _remove_small_components(
    binary: np.ndarray,
    min_component_ratio: float = 0.01,
    min_pixels: int = 4,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Discard tiny noise blobs and return the cleaned mask and union bbox.

    A component is kept when its area is at least ``min_pixels`` and at least
    ``min_component_ratio`` of the largest component. Keeping the ratio small
    (1%) preserves the dot of an ``i`` or ``j`` while removing speckle noise.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        raise PreprocessingError(
            "No handwritten character was detected. The image appears blank."
        )

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = int(areas.max())
    if largest_area < min_pixels:
        raise PreprocessingError(
            "No handwritten character was detected (only tiny noise was found)."
        )

    threshold = max(float(min_pixels), min_component_ratio * largest_area)
    kept_indices = np.flatnonzero(areas >= threshold) + 1  # +1 skips background
    kept_stats = stats[kept_indices]

    cleaned = np.zeros_like(binary)
    for label_index in kept_indices:
        cleaned[labels == label_index] = 255

    x = int(kept_stats[:, cv2.CC_STAT_LEFT].min())
    y = int(kept_stats[:, cv2.CC_STAT_TOP].min())
    right = int((kept_stats[:, cv2.CC_STAT_LEFT] + kept_stats[:, cv2.CC_STAT_WIDTH]).max())
    bottom = int((kept_stats[:, cv2.CC_STAT_TOP] + kept_stats[:, cv2.CC_STAT_HEIGHT]).max())
    return cleaned, (x, y, right - x, bottom - y)


def _threshold(denoised: np.ndarray, invert: bool) -> np.ndarray:
    """Apply Otsu thresholding to produce white strokes on a black background."""
    work = cv2.bitwise_not(denoised) if invert else denoised.copy()

    # Large images (photos/scans) often have shadows. Dividing by a heavily
    # blurred estimate of the page removes low-frequency illumination changes
    # while preserving the handwriting. It is skipped for small icons because
    # the blur kernel would cover the whole character.
    if min(work.shape) >= 64:
        sigma = max(10.0, min(work.shape) / 12.0)
        background = cv2.GaussianBlur(work, (0, 0), sigmaX=sigma)
        work = cv2.divide(work, background, scale=255)
        # Re-blur after the division so antialiased stroke edges survive Otsu
        # thresholding (the background becomes uniformly white otherwise).
        work = cv2.GaussianBlur(work, (3, 3), 0)

    # Otsu finds the threshold that minimizes intra-class intensity variance.
    # THRESH_BINARY_INV makes darker strokes foreground (255) on black (0).
    _, binary = cv2.threshold(
        work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary


# ---------------------------------------------------------------------------
# Centering / normalization (MNIST-style layout)
# ---------------------------------------------------------------------------
def _resize_and_center(cropped: np.ndarray, size: int, fill_box: int) -> np.ndarray:
    """Scale a cropped character into ``fill_box`` and centre it in ``size``."""
    height, width = cropped.shape
    scale = fill_box / float(max(height, width))
    new_width = max(1, min(fill_box, int(round(width * scale))))
    new_height = max(1, min(fill_box, int(round(height * scale))))

    # INTER_AREA avoids aliasing when shrinking large photos; INTER_CUBIC
    # gives smoother edges when enlarging small drawings.
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_width, new_height), interpolation=interpolation)
    resized = np.clip(resized, 0, 255).astype(np.uint8)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x_offset = (size - new_width) // 2
    y_offset = (size - new_height) // 2
    canvas[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized

    # Shift by the centre of mass (as in MNIST) so asymmetric glyphs such as
    # "L", "7" or "P" are aligned consistently with the training data.
    weights = canvas.astype(np.float32)
    total = float(weights.sum())
    if total > 0.0:
        ys, xs = np.indices((size, size), dtype=np.float32)
        centre_x = float((xs * weights).sum() / total)
        centre_y = float((ys * weights).sum() / total)
        target = (size - 1) / 2.0
        max_shift = max(0.0, (size - fill_box) / 2.0)
        dx = float(np.clip(target - centre_x, -max_shift, max_shift))
        dy = float(np.clip(target - centre_y, -max_shift, max_shift))
        if abs(dx) > 0.05 or abs(dy) > 0.05:
            matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            shifted = cv2.warpAffine(
                weights,
                matrix,
                (size, size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            canvas = np.clip(shifted, 0, 255).astype(np.uint8)

    return canvas


def preprocess_character(
    image: np.ndarray,
    size: int = config.IMG_SIZE,
    min_component_ratio: float = 0.01,
) -> PreprocessResult:
    """Run the complete OpenCV preprocessing pipeline on one character image.

    Parameters
    ----------
    image:
        Grayscale, BGR or BGRA NumPy image (OpenCV channel order).
    size:
        Output image size; the trained CNN expects 28.
    min_component_ratio:
        Components smaller than this fraction of the largest component are
        treated as noise.

    Returns
    -------
    PreprocessResult
        Detailed intermediate images plus the normalized (size, size, 1)
        float32 array ready for the CNN.
    """
    if size < 8:
        raise PreprocessingError("Output size must be at least 8 pixels.")
    if not 0.0 <= min_component_ratio < 0.5:
        raise PreprocessingError("min_component_ratio must be in [0, 0.5).")

    gray = to_grayscale(image)
    if min(gray.shape) < 2:
        raise PreprocessingError("The image is too small to contain a character.")

    # 1) Light denoising: removes sensor noise without destroying thin strokes.
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # 2) Detect polarity from the border. If the background is dark, invert so
    #    the pipeline always works on dark strokes over a light background.
    background = _estimate_background(denoised)
    inverted = bool(background < 127.0)

    # 3) Threshold and 4) clean noise components.
    binary = _threshold(denoised, invert=inverted)
    cleaned, (x, y, w, h) = _remove_small_components(
        binary,
        min_component_ratio=min_component_ratio,
        min_pixels=4,
    )
    cropped = cleaned[y : y + h, x : x + w].copy()

    # 5) Fit inside ~71% of the canvas (20x20 for a 28x28 image), matching the
    #    margin used by MNIST/EMNIST, then centre by centre of mass.
    fill_box = max(4, int(round(size * 20 / 28)))
    padded = _resize_and_center(cropped, size=size, fill_box=fill_box)
    normalized = (padded.astype(np.float32) / 255.0)[..., np.newaxis]

    foreground_ratio = float(np.count_nonzero(padded)) / float(size * size)
    if foreground_ratio == 0.0:
        raise PreprocessingError("No visible strokes remained after preprocessing.")

    return PreprocessResult(
        grayscale=gray,
        thresholded=cleaned,
        cropped=cropped,
        padded=padded,
        normalized=normalized,
        bounding_box=(x, y, w, h),
        inverted=inverted,
        foreground_ratio=foreground_ratio,
    )


def preprocess_image(image: np.ndarray, size: int = config.IMG_SIZE) -> np.ndarray:
    """Convenience wrapper returning only the normalized (size, size, 1) array."""
    return preprocess_character(image, size=size).normalized


def preprocess_file(path: str | Path) -> PreprocessResult:
    """Load an image file from disk and preprocess it."""
    return preprocess_character(load_image(path))
