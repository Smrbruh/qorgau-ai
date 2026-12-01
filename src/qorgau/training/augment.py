"""Torch-free augmentation pipeline for QORGAU-Vision-Nano training.

Operates on BGR uint8 images and absolute xyxy boxes so it can be unit-tested without
PyTorch. The training loader converts the result to tensors.

Augmentations: horizontal flip, scale/translate crop, small-object downscale+paste,
occlusion rectangles, perspective warp, low-light (gamma/brightness/noise).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["AugmentConfig", "augment_sample", "letterbox_image", "scale_boxes"]


@dataclass(frozen=True)
class AugmentConfig:
    horizontal_flip: float = 0.5
    scale_jitter: float = 0.2  # +/- fraction around 1.0
    translate: float = 0.08  # fraction of width/height
    small_object_prob: float = 0.25
    small_object_scale: tuple[float, float] = (0.45, 0.7)
    occlusion_prob: float = 0.35
    occlusion_boxes: tuple[int, int] = (1, 3)
    occlusion_area: tuple[float, float] = (0.04, 0.25)
    perspective_prob: float = 0.2
    low_light_prob: float = 0.25
    low_light_gamma: tuple[float, float] = (1.5, 2.4)
    noise_sigma: float = 6.0
    min_box_px: float = 2.0


def _clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, width)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, height)
    return clipped


def _valid_mask(boxes: np.ndarray, min_px: float) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=bool)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    return (widths >= min_px) & (heights >= min_px)


def scale_boxes(
    boxes: np.ndarray, scale_x: float, scale_y: float, offset_x: float = 0.0, offset_y: float = 0.0
) -> np.ndarray:
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    scaled = boxes.copy().astype(np.float64)
    scaled[:, [0, 2]] = scaled[:, [0, 2]] * scale_x + offset_x
    scaled[:, [1, 3]] = scaled[:, [1, 3]] * scale_y + offset_y
    return scaled


def _flip(image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = image.shape[1]
    flipped = np.ascontiguousarray(image[:, ::-1])
    out = boxes.copy()
    out[:, [0, 2]] = width - boxes[:, [2, 0]]
    return flipped, out


def _affine_crop(
    image: np.ndarray, boxes: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = 1.0 + rng.uniform(-config.scale_jitter, config.scale_jitter)
    new_w, new_h = max(16, int(round(width * scale))), max(16, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    scaled_boxes = scale_boxes(boxes, new_w / width, new_h / height)
    dx = int(round(rng.uniform(-config.translate, config.translate) * width))
    dy = int(round(rng.uniform(-config.translate, config.translate) * height))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    src_x0, src_y0 = max(0, -dx), max(0, -dy)
    dst_x0, dst_y0 = max(0, dx), max(0, dy)
    copy_w = min(new_w - src_x0, width - dst_x0)
    copy_h = min(new_h - src_y0, height - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return image, boxes
    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = resized[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    out = scale_boxes(scaled_boxes, 1.0, 1.0, dx, dy)
    return canvas, out


def _small_object(
    image: np.ndarray, boxes: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> tuple[np.ndarray, np.ndarray]:
    scale = rng.uniform(*config.small_object_scale)
    height, width = image.shape[:2]
    small = cv2.resize(
        image,
        (max(8, int(width * scale)), max(8, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros_like(image)
    # Paste the downscaled scene into a random corner/center-ish position.
    ox = int(rng.integers(0, max(1, width - small.shape[1] + 1)))
    oy = int(rng.integers(0, max(1, height - small.shape[0] + 1)))
    canvas[oy : oy + small.shape[0], ox : ox + small.shape[1]] = small
    out = scale_boxes(boxes, scale, scale, ox, oy)
    return canvas, out


def _occlude(image: np.ndarray, rng: np.random.Generator, config: AugmentConfig) -> np.ndarray:
    height, width = image.shape[:2]
    out = image.copy()
    mean = image.reshape(-1, 3).mean(axis=0)
    for _ in range(int(rng.integers(config.occlusion_boxes[0], config.occlusion_boxes[1] + 1))):
        area = rng.uniform(*config.occlusion_area) * width * height
        aspect = rng.uniform(0.5, 2.0)
        box_w = int(min(width, max(8, np.sqrt(area * aspect))))
        box_h = int(min(height, max(8, np.sqrt(area / aspect))))
        x = int(rng.integers(0, max(1, width - box_w)))
        y = int(rng.integers(0, max(1, height - box_h)))
        colour = tuple(int(c) for c in mean)
        cv2.rectangle(out, (x, y), (x + box_w, y + box_h), colour, thickness=-1)
    return out


def _perspective(
    image: np.ndarray, boxes: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    jitter = 0.06
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    dst = src.copy()
    for index in range(4):
        dst[index, 0] += rng.uniform(-jitter, jitter) * width
        dst[index, 1] += rng.uniform(-jitter, jitter) * height
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
    if boxes.size == 0:
        return warped, boxes
    corners = np.stack(
        [
            boxes[:, [0, 1]],
            boxes[:, [2, 1]],
            boxes[:, [0, 3]],
            boxes[:, [2, 3]],
        ],
        axis=1,
    ).astype(np.float32)
    transformed = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), matrix).reshape(-1, 4, 2)
    out = np.stack(
        [
            transformed[:, :, 0].min(axis=1),
            transformed[:, :, 1].min(axis=1),
            transformed[:, :, 0].max(axis=1),
            transformed[:, :, 1].max(axis=1),
        ],
        axis=1,
    )
    return warped, out


def _low_light(image: np.ndarray, rng: np.random.Generator, config: AugmentConfig) -> np.ndarray:
    gamma = rng.uniform(*config.low_light_gamma)
    table = np.array([((value / 255.0) ** gamma) * 255 for value in range(256)], dtype=np.uint8)
    out = cv2.LUT(image, table)
    noise = rng.normal(0.0, config.noise_sigma, out.shape).astype(np.float32)
    return np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def augment_sample(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    config: AugmentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a random augmentation chain; boxes are absolute xyxy, filtered to >=1 px."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    labels = np.asarray(labels, dtype=np.int64).reshape(-1).copy()
    if boxes.size:
        boxes = _clip_boxes(boxes, image.shape[1], image.shape[0])

    if rng.random() < config.horizontal_flip:
        image, boxes = _flip(image, boxes)
    if rng.random() < config.small_object_prob:
        image, boxes = _small_object(image, boxes, rng, config)
    else:
        image, boxes = _affine_crop(image, boxes, rng, config)
    if rng.random() < config.perspective_prob:
        image, boxes = _perspective(image, boxes, rng, config)
    if rng.random() < config.occlusion_prob:
        image = _occlude(image, rng, config)
    if rng.random() < config.low_light_prob:
        image = _low_light(image, rng, config)

    boxes = _clip_boxes(boxes, image.shape[1], image.shape[0])
    mask = _valid_mask(boxes, config.min_box_px)
    return image, boxes[mask], labels[mask]


def letterbox_image(
    image: np.ndarray, size: tuple[int, int] = (416, 416), pad_value: int = 114
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox for inference/training; returns the canvas and the scale/offsets."""
    target_w, target_h = size
    height, width = image.shape[:2]
    scale = min(target_w / width, target_h / height)
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    dx, dy = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas[dy : dy + new_h, dx : dx + new_w] = resized
    return canvas, scale, dx, dy
