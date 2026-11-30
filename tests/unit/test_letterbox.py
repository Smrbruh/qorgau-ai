"""Letterbox preprocessing and coordinate restoration.

These tests pin down the geometry contract: whatever the detector does inside the
416x416 canvas, boxes returned to the pipeline must land back on the original
frame with at most sub-pixel error.
"""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.vision.detector import letterbox, preprocess, restore_boxes


def test_output_canvas_has_requested_size_and_dtype():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas, transform = letterbox(image, (416, 416))
    assert canvas.shape == (416, 416, 3)
    assert canvas.dtype == np.uint8
    assert transform.input_size == (416, 416)
    assert transform.original_size == (1920, 1080)


def test_aspect_ratio_is_preserved_and_padding_uses_letterbox_value():
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    canvas, transform = letterbox(image, (416, 416), pad_value=7)
    assert transform.scale_x == pytest.approx(transform.scale_y, abs=1e-3)
    # Content occupies the top-left; the remainder is padding.
    assert canvas[0, 0, 0] == 255
    assert canvas[415, 415, 0] == 7
    assert int(round(200 * transform.scale_x)) == 416


def test_scale_is_limited_by_the_shorter_side():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    _, transform = letterbox(image, (416, 416))
    assert transform.scale_x == pytest.approx(416 / 640)
    assert transform.scale_y == pytest.approx(416 / 640)


def test_restoration_round_trip_matches_forward_geometry():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    _, transform = letterbox(image, (416, 416))
    source = np.array([[10.0, 20.0, 110.0, 220.0], [0.0, 0.0, 640.0, 480.0]])
    model_space = np.column_stack(
        [
            source[:, 0] * transform.scale_x + transform.pad_x,
            source[:, 1] * transform.scale_y + transform.pad_y,
            source[:, 2] * transform.scale_x + transform.pad_x,
            source[:, 3] * transform.scale_y + transform.pad_y,
        ]
    )
    restored = restore_boxes(model_space, transform)
    assert np.allclose(restored, source, atol=1e-6)


def test_restoration_clips_boxes_to_the_frame():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    _, transform = letterbox(image, (416, 416))
    restored = restore_boxes(np.array([[-50.0, -50.0, 500.0, 500.0]]), transform)
    assert restored[0, 0] >= 0 and restored[0, 1] >= 0
    assert restored[0, 2] <= 100 and restored[0, 3] <= 100


def test_centered_mode_offsets_padding():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, centered = letterbox(image, (416, 416), center=True)
    _, top_left = letterbox(image, (416, 416), center=False)
    assert centered.pad_y > 0 and top_left.pad_y == 0
    assert centered.pad_x == pytest.approx(top_left.pad_x)


def test_preprocess_returns_chw_float32_tensor():
    frame = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    tensor, transform = preprocess(frame, (416, 416))
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    # YOLOX does not normalise to 0..1: values stay in the 0..255 range.
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 255.0
    assert transform.original_size == (320, 240)


def test_preprocess_swaps_bgr_to_rgb():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[..., 2] = 200  # pure red in BGR
    tensor, _ = preprocess(frame, (64, 64))
    assert tensor[0, 0].max() == pytest.approx(200.0)
    assert tensor[0, 1].max() == pytest.approx(0.0)
    assert tensor[0, 2].max() == pytest.approx(0.0)


def test_empty_image_is_rejected():
    with pytest.raises(ValueError):
        letterbox(np.zeros((0, 10, 3), dtype=np.uint8), (416, 416))
