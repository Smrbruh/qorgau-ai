"""Adapter from YOLOX four-class decoded output to QORGAU runtime detections.

YOLOX's exported inference graph (``decode_in_inference=True``) returns
``[x1, y1, x2, y2, obj, class_scores(4)]`` with boxes in input pixels and class
scores already multiplied by objectness. The runtime uses COCO indices
(car 2, motorcycle 3, bus 5, truck 7), so the four model indices must be mapped.
"""

from __future__ import annotations

import numpy as np

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")
RUNTIME_COCO_IDS = (2, 3, 5, 7)

__all__ = [
    "VEHICLE_CLASSES",
    "RUNTIME_COCO_IDS",
    "decoded_to_detections",
    "map_class",
    "preprocess_yolox",
]


def preprocess_yolox(image, input_size: tuple[int, int] = (416, 416), pad_value: int = 114):
    """Match official YOLOX ``preproc``: top-left pad, BGR kept, 0-255, CHW.

    The production QORGAU detector uses a centered letterbox and BGR→RGB conversion.
    The 4-class YOLOX model must use this function instead; the difference is
    documented in the audit report and is not a production default change.
    """
    import cv2

    target_h, target_w = input_size
    height, width = image.shape[:2]
    padded = np.ones((target_h, target_w, 3), dtype=np.uint8) * pad_value
    scale = min(target_h / height, target_w / width)
    resized = cv2.resize(
        image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_LINEAR
    ).astype(np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)
    return tensor[None], float(scale)


def map_class(model_index: int) -> int:
    if not 0 <= model_index < len(RUNTIME_COCO_IDS):
        raise ValueError(f"model class index out of range: {model_index}")
    return RUNTIME_COCO_IDS[model_index]


def decoded_to_detections(
    output, threshold: float = 0.25, iou: float = 0.45, max_rows: int = 20000
) -> list[dict]:
    from qorgau.vision.detector import nms

    rows = np.asarray(output, dtype=np.float64).reshape(-1, np.asarray(output).shape[-1])
    if rows.shape[0] > max_rows:
        rows = rows[np.argsort(rows[:, 4:].max(axis=1))[-max_rows:]]
    # Upstream decode_outputs leaves centre/width/height (cx, cy, w, h): it adds the
    # grid and exponentiates w/h but does not convert to xyxy. Convert explicitly.
    cx, cy, width, height = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    boxes = np.stack(
        [cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0],
        axis=1,
    )
    class_scores = rows[:, 5:9]
    scores = class_scores.max(axis=1)
    class_indices = class_scores.argmax(axis=1)
    mask = scores >= threshold
    boxes, scores, class_indices = boxes[mask], scores[mask], class_indices[mask]
    if len(boxes) == 0:
        return []
    keep = nms(boxes, scores, iou)
    return [
        {
            "box": [float(value) for value in boxes[index]],
            "score": float(scores[index]),
            "class_index": int(class_indices[index]),
            "runtime_class_id": map_class(int(class_indices[index])),
        }
        for index in keep
    ]
