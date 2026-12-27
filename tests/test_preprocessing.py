"""Unit tests for the OpenCV preprocessing pipeline.

Run from the project root with:
    python -m pytest tests/test_preprocessing.py -v
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.preprocessing import (
    PreprocessingError,
    decode_image_bytes,
    load_image,
    preprocess_character,
    preprocess_file,
    preprocess_image,
    to_grayscale,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def draw_text_image(
    text: str = "A",
    size: int = 280,
    bg: int = 255,
    fg: int = 0,
    thickness: int = 16,
    origin: tuple[int, int] = (70, 210),
    scale: float = 6.0,
) -> np.ndarray:
    """Create a synthetic grayscale image of a character on a plain background."""
    image = np.full((size, size), bg, dtype=np.uint8)
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        fg,
        thickness,
        cv2.LINE_AA,
    )
    return image


def center_of_mass(image: np.ndarray) -> tuple[float, float]:
    """Return (row, column) centre of mass of a 2-D intensity image."""
    weights = image.astype(np.float64)
    ys, xs = np.indices(weights.shape)
    total = weights.sum()
    return float((ys * weights).sum() / total), float((xs * weights).sum() / total)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_output_shape_dtype_and_range():
    result = preprocess_character(draw_text_image("A"))

    assert result.normalized.shape == (28, 28, 1)
    assert result.normalized.dtype == np.float32
    assert 0.0 <= float(result.normalized.min())
    assert float(result.normalized.max()) <= 1.0
    assert result.padded.shape == (28, 28)
    assert result.padded.dtype == np.uint8
    assert result.foreground_ratio > 0.0
    assert result.foreground_ratio < 0.6
    np.testing.assert_allclose(
        result.normalized[..., 0], result.padded.astype(np.float32) / 255.0
    )


def test_preprocess_image_convenience_wrapper():
    normalized = preprocess_image(draw_text_image("7"))
    assert normalized.shape == (28, 28, 1)
    assert normalized.dtype == np.float32


def test_dark_on_light_and_light_on_dark_are_equivalent():
    dark_on_light = draw_text_image("A", bg=255, fg=0)
    light_on_dark = draw_text_image("A", bg=0, fg=255)

    normal_result = preprocess_character(dark_on_light)
    inverted_result = preprocess_character(light_on_dark)

    assert normal_result.inverted is False
    assert inverted_result.inverted is True
    # The polarity correction should make both inputs equivalent for the model
    # (tiny +/- 1 intensity-level differences can remain from inverse blur).
    np.testing.assert_allclose(
        normal_result.normalized, inverted_result.normalized, atol=0.03
    )


def test_character_is_cropped_scaled_and_centred():
    # Character drawn far from the centre of a large canvas.
    image = np.full((520, 640), 255, dtype=np.uint8)
    cv2.putText(
        image, "A", (40, 470), cv2.FONT_HERSHEY_SIMPLEX, 7.0, 0, 20, cv2.LINE_AA
    )

    result = preprocess_character(image)
    x, y, w, h = result.bounding_box
    assert 0 <= x < 640 and 0 <= y < 520
    assert w < 250 and h < 250  # cropped, not the whole canvas
    assert result.thresholded.shape == image.shape
    assert result.cropped.shape == (h, w)

    # The resized character is initially placed in a 20x20 box; the subsequent
    # centre-of-mass shift may move it by a few pixels while keeping a margin.
    ys, xs = np.nonzero(result.padded > 0)
    assert xs.max() - xs.min() + 1 <= 24
    assert ys.max() - ys.min() + 1 <= 24
    assert xs.min() >= 2 and ys.min() >= 2
    assert xs.max() <= 25 and ys.max() <= 25

    # Centre of mass should be close to the centre of the 28x28 canvas.
    row, col = center_of_mass(result.padded)
    assert abs(row - 13.5) <= 0.8
    assert abs(col - 13.5) <= 0.8

    # No foreground pixels should remain in the outer 3-pixel border.
    assert np.count_nonzero(result.padded[:3, :]) == 0
    assert np.count_nonzero(result.padded[-3:, :]) == 0
    assert np.count_nonzero(result.padded[:, :3]) == 0
    assert np.count_nonzero(result.padded[:, -3:]) == 0


def test_tiny_noise_components_are_removed():
    clean = draw_text_image("7")
    noisy = clean.copy()
    # Scatter tiny specks far away from the character.
    noisy[3:5, 3:5] = 0
    noisy[4, 260] = 0
    noisy[270:273, 250:253] = 0
    noisy[15, 100:103] = 0

    clean_result = preprocess_character(clean)
    noisy_result = preprocess_character(noisy)

    assert noisy_result.bounding_box == clean_result.bounding_box
    np.testing.assert_array_equal(noisy_result.normalized, clean_result.normalized)


def test_dot_of_lowercase_i_is_preserved():
    image = np.full((240, 240), 255, dtype=np.uint8)
    # Dot (small component ~4% of the stem area, above the 1% keep threshold).
    cv2.rectangle(image, (108, 30), (132, 54), 0, thickness=-1)
    # Vertical stem.
    cv2.rectangle(image, (108, 85), (132, 205), 0, thickness=-1)

    result = preprocess_character(image)
    x, y, w, h = result.bounding_box
    assert y <= 35  # bounding box starts at the dot
    assert y + h >= 200  # and extends to the bottom of the stem
    assert 20 <= w <= 40  # sanity: width is just the stroke width plus margin
    assert result.foreground_ratio > 0.05


def test_illumination_gradient_is_handled():
    height, width = 400, 500
    gradient = np.tile(np.linspace(130, 255, width), (height, 1)).astype(np.uint8)
    image = gradient.copy()
    cv2.putText(
        image, "B", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 8.0, 15, 22, cv2.LINE_AA
    )

    result = preprocess_character(image)
    assert result.foreground_ratio > 0.03
    row, col = center_of_mass(result.padded)
    assert abs(row - 13.5) <= 1.0
    assert abs(col - 13.5) <= 1.0


def test_colored_bgr_image_is_supported():
    image = np.full((300, 300, 3), 240, dtype=np.uint8)
    cv2.putText(
        image, "2", (70, 230), cv2.FONT_HERSHEY_SIMPLEX, 7.0, (30, 40, 190), 20, cv2.LINE_AA
    )
    result = preprocess_character(image)
    assert result.grayscale.shape == (300, 300)
    assert result.normalized.shape == (28, 28, 1)
    assert result.foreground_ratio > 0.05


def test_transparent_png_dark_ink_is_composited_on_white():
    alpha = np.zeros((240, 240), dtype=np.uint8)
    cv2.putText(alpha, "A", (50, 190), cv2.FONT_HERSHEY_SIMPLEX, 5.6, 255, 14, cv2.LINE_AA)
    # Black ink (BGR = 0) with the drawn alpha mask.
    bgra = np.zeros((240, 240, 4), dtype=np.uint8)
    bgra[..., 3] = alpha

    gray = to_grayscale(bgra)
    # Transparent background -> white, ink -> dark.
    assert gray[0, 0] == 255
    assert gray[alpha > 200].mean() < 30

    result = preprocess_character(bgra)
    assert result.foreground_ratio > 0.05


def test_alpha_channel_with_opaque_white_ink_uses_dark_background():
    alpha = np.zeros((200, 200), dtype=np.uint8)
    cv2.putText(alpha, "T", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 5.0, 255, 12, cv2.LINE_AA)
    bgra = np.full((200, 200, 4), 255, dtype=np.uint8)
    bgra[..., 3] = alpha

    gray = to_grayscale(bgra)
    assert gray[0, 0] == 0  # transparent background composited to black
    result = preprocess_character(bgra)
    assert result.foreground_ratio > 0.05


def test_fully_transparent_png_is_rejected():
    transparent = np.zeros((64, 64, 4), dtype=np.uint8)
    with pytest.raises(PreprocessingError, match="transparent"):
        to_grayscale(transparent)


def test_blank_and_constant_images_raise_clear_errors():
    with pytest.raises(PreprocessingError):
        preprocess_character(np.full((100, 100), 255, dtype=np.uint8))
    with pytest.raises(PreprocessingError):
        preprocess_character(np.zeros((100, 100), dtype=np.uint8))


def test_empty_and_invalid_inputs_raise_clear_errors():
    with pytest.raises(PreprocessingError):
        preprocess_character(np.array([], dtype=np.uint8))
    with pytest.raises(PreprocessingError):
        preprocess_character(None)  # type: ignore[arg-type]
    with pytest.raises(PreprocessingError):
        preprocess_character(np.zeros((4, 4, 2), dtype=np.uint8))


def test_decode_valid_and_invalid_image_bytes():
    image = draw_text_image("3")
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    decoded = decode_image_bytes(encoded.tobytes())
    assert decoded.shape == image.shape
    np.testing.assert_array_equal(decoded, image)

    with pytest.raises(PreprocessingError):
        decode_image_bytes(b"")
    with pytest.raises(PreprocessingError):
        decode_image_bytes(b"this is definitely not an image")


def test_decode_fake_extension_payload_is_rejected():
    # A text file renamed to .png should be caught by the decoder.
    with pytest.raises(PreprocessingError):
        decode_image_bytes(b"%PDF-1.4 not a png")


def test_file_loading_png_and_jpeg(tmp_path):
    image = draw_text_image("K")
    png_path = tmp_path / "sample_K.png"
    jpg_path = tmp_path / "sample_K.jpg"
    cv2.imwrite(str(png_path), image)
    cv2.imwrite(str(jpg_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    png_result = preprocess_file(png_path)
    jpg_result = preprocess_file(jpg_path)

    assert png_result.normalized.shape == (28, 28, 1)
    assert jpg_result.normalized.shape == (28, 28, 1)
    assert png_result.foreground_ratio > 0.05
    assert jpg_result.foreground_ratio > 0.05

    loaded = load_image(png_path)
    np.testing.assert_array_equal(loaded, image)


def test_missing_and_corrupt_files_raise_clear_errors(tmp_path):
    with pytest.raises(PreprocessingError, match="not found"):
        load_image(tmp_path / "missing.png")

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(PreprocessingError, match="Unsupported or corrupt"):
        load_image(corrupt)


def test_custom_output_size_and_float_input():
    normalized_float = draw_text_image("L").astype(np.float32) / 255.0
    result = preprocess_character(normalized_float, size=32)

    assert result.normalized.shape == (32, 32, 1)
    assert result.padded.shape == (32, 32)
    assert result.normalized.dtype == np.float32
    # 20/28 of 32 pixels -> 23x23 starting box, plus a small centre-of-mass
    # shift, still leaving a clean border around the glyph.
    ys, xs = np.nonzero(result.padded > 0)
    assert xs.max() - xs.min() + 1 <= 27
    assert ys.max() - ys.min() + 1 <= 27
    assert xs.min() >= 1 and ys.min() >= 1
    assert xs.max() <= 30 and ys.max() <= 30
    assert 0.0 <= float(result.normalized.min())
    assert float(result.normalized.max()) <= 1.0


def test_invalid_preprocessing_parameters():
    image = draw_text_image("A")
    with pytest.raises(PreprocessingError):
        preprocess_character(image, size=4)
    with pytest.raises(PreprocessingError):
        preprocess_character(image, min_component_ratio=0.8)
