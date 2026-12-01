"""Letterbox/color variants used by the V1.3.3 preprocessing experiment."""

from __future__ import annotations

import cv2
import numpy as np

from qorgau.vision.detector import LetterboxTransform

INPUT = 416
VARIANTS = {
    "A_rgb_centered": ("rgb", "center"),
    "B_bgr_centered": ("bgr", "center"),
    "C_rgb_topleft": ("rgb", "topleft"),
    "D_bgr_topleft": ("bgr", "topleft"),
}

__all__ = ["INPUT", "VARIANTS", "preprocess_variant"]


def preprocess_variant(image: np.ndarray, color: str, padding: str):
    """Return ``(tensor[1,3,H,W] float32, LetterboxTransform)`` for a variant."""
    if color not in ("rgb", "bgr"):
        raise ValueError(f"unsupported color order: {color}")
    if padding not in ("center", "topleft"):
        raise ValueError(f"unsupported padding: {padding}")
    height, width = image.shape[:2]
    scale = min(INPUT / width, INPUT / height)
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((INPUT, INPUT, 3), 114, dtype=np.uint8)
    if padding == "center":
        dx, dy = (INPUT - new_w) // 2, (INPUT - new_h) // 2
    else:
        dx = dy = 0
    canvas[dy : dy + new_h, dx : dx + new_w] = resized
    if color == "rgb":
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    transform = LetterboxTransform(
        scale_x=scale,
        scale_y=scale,
        pad_x=float(dx),
        pad_y=float(dy),
        input_size=(INPUT, INPUT),
        original_size=(width, height),
    )
    return tensor, transform
