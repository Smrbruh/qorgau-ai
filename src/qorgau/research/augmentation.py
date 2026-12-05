"""Deterministic training-only image, box and ignore-region augmentation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from qorgau.training.augment import scale_boxes


@dataclass(frozen=True)
class Augmentation:
    flip: float = 0
    scale: float = 0
    translate: float = 0
    exposure: float = 0
    contrast: float = 0
    motion_blur: float = 0
    jpeg: float = 0
    low_light: float = 0
    fog: float = 0
    mosaic: float = 0
    mixup: float = 0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            maximum = 0.5 if name in {"scale", "translate", "contrast"} else 1
            if type(value) not in {float, int} or not 0 <= value <= maximum:
                raise ValueError(f"augmentation.{name} must be in [0, {maximum}]")
        if self.mosaic and self.mixup:
            raise ValueError("Evaluate Mosaic and MixUp as separate ablations")


@dataclass(frozen=True)
class Sample:
    image: np.ndarray
    boxes: np.ndarray  # Nx4 xyxy
    classes: np.ndarray  # 0–3 positives and -1 for class-agnostic ignore regions


def make_sample(image: np.ndarray, labels: list[dict], ignored: list[dict]) -> Sample:
    boxes = np.asarray([row["bbox"] for row in labels + ignored], dtype=np.float64).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    classes = np.asarray(
        [row["category_id"] - 1 for row in labels] + [-1] * len(ignored), dtype=int
    )
    return Sample(image, boxes, classes)


def _geometry(sample: Sample, config: Augmentation, rng: np.random.Generator) -> Sample:
    image, boxes = sample.image, sample.boxes.copy()
    height, width = image.shape[:2]
    if config.flip and rng.random() < config.flip:
        image = np.ascontiguousarray(image[:, ::-1])
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    if config.scale or config.translate:
        scale = rng.uniform(1 - config.scale, 1 + config.scale)
        dx, dy = rng.uniform(-config.translate, config.translate, size=2) * (width, height)
        transform = np.array([[scale, 0, dx], [0, scale, dy]])
        image = cv2.warpAffine(image, transform, (width, height), borderValue=(114, 114, 114))
        boxes = scale_boxes(boxes, scale, scale, dx, dy)
    boxes[:, ::2] = boxes[:, ::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
    keep = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    return Sample(image, boxes[keep], sample.classes[keep])


def _appearance(image: np.ndarray, config: Augmentation, rng: np.random.Generator) -> np.ndarray:
    if config.exposure or config.contrast:
        gain = 2 ** rng.uniform(-config.exposure, config.exposure)
        contrast = rng.uniform(1 - config.contrast, 1 + config.contrast)
        image = ((image.astype(np.float32) - 127.5) * contrast + 127.5).clip(0, 255)
        image = (image * gain).clip(0, 255).astype(np.uint8)
    if config.motion_blur and rng.random() < config.motion_blur:
        kernel = np.zeros((5, 5), dtype=np.float32)
        kernel[2, :] = 0.2
        image = cv2.filter2D(image, -1, kernel if rng.random() < 0.5 else kernel.T)
    if config.jpeg and rng.random() < config.jpeg:
        ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 80))]
        )
        if not ok:
            raise ValueError("JPEG augmentation encoder failed")
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if config.low_light and rng.random() < config.low_light:
        dark = image.astype(np.float32) * rng.uniform(0.25, 0.55)
        image = (dark + rng.normal(0, 6, size=image.shape)).clip(0, 255).astype(np.uint8)
    if config.fog and rng.random() < config.fog:
        image = cv2.addWeighted(image, 0.7, np.full_like(image, 210), 0.3, 0)
    return image


def augment(sample: Sample, config: Augmentation, rng: np.random.Generator) -> Sample:
    transformed = _geometry(sample, config, rng)
    return Sample(
        _appearance(transformed.image, config, rng), transformed.boxes, transformed.classes
    )


def combine(samples: list[Sample], size: int, *, mosaic: bool) -> Sample:
    """Fixed-quadrant Mosaic or equal-weight MixUp on the common square canvas."""
    expected = 4 if mosaic else 2
    if len(samples) != expected:
        raise ValueError(f"Expected {expected} training-only samples for this ablation")
    tile = size // 2 if mosaic else size
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    boxes, classes = [], []
    for index, sample in enumerate(samples):
        height, width = sample.image.shape[:2]
        scale = min(tile / width, tile / height)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        resized = cv2.resize(sample.image, (w, h))
        x, y = ((index % 2) * tile, (index // 2) * tile) if mosaic else (0, 0)
        if mosaic or index == 0:
            canvas[y : y + h, x : x + w] = resized
        else:
            back = np.full_like(canvas, 114)
            back[:h, :w] = resized
            canvas = cv2.addWeighted(canvas, 0.5, back, 0.5, 0)
        boxes.append(scale_boxes(sample.boxes, w / width, h / height, x, y))
        classes.append(sample.classes)
    return Sample(canvas, np.concatenate(boxes), np.concatenate(classes))


def mask_ignored(sample: Sample) -> np.ndarray:
    """Neutralize ignored pixels while preserving any overlapping positive pixels."""
    ignored = sample.classes < 0
    if not ignored.any():
        return sample.image
    output = sample.image.copy()
    for coords, ignore in zip(sample.boxes, ignored, strict=True):
        if ignore:
            x1, y1, x2, y2 = coords
            output[math.floor(y1) : math.ceil(y2), math.floor(x1) : math.ceil(x2)] = 114
    for x1, y1, x2, y2 in sample.boxes[~ignored]:
        ys, xs = slice(math.floor(y1), math.ceil(y2)), slice(math.floor(x1), math.ceil(x2))
        output[ys, xs] = sample.image[ys, xs]
    return output
