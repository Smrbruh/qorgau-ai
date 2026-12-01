"""Target assignment for the anchor-free head.

Each ground-truth box is assigned to the cell containing its centre. When two or more
objects fall in the same cell (overlapping/occluded vehicles), the *smallest* box wins:
small objects are the scarce, safety-relevant case, and the head has one prediction
per cell. Collisions and drops are counted so training summaries expose the ambiguity
instead of silently losing objects.
"""

from __future__ import annotations

__all__ = ["assign_targets"]


def assign_targets(boxes, labels, height: int, width: int, stride: int, num_classes: int):
    import torch

    objectness = torch.zeros((height, width), dtype=torch.float32)
    ltrb = torch.zeros((4, height, width), dtype=torch.float32)
    classes = torch.zeros((num_classes, height, width), dtype=torch.float32)
    positive = torch.zeros((height, width), dtype=torch.bool)

    cells: dict[tuple[int, int], list[tuple[float, list[float], int]]] = {}
    for box, label in zip(boxes.tolist(), labels.tolist(), strict=True):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        col, row = int(cx // stride), int(cy // stride)
        if not (0 <= row < height and 0 <= col < width):
            continue
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        cells.setdefault((row, col), []).append((area, [x1, y1, x2, y2], label))

    collisions = sum(len(items) - 1 for items in cells.values())
    for (row, col), items in cells.items():
        _area, (x1, y1, x2, y2), label = min(items, key=lambda item: item[0])
        positive[row, col] = True
        objectness[row, col] = 1.0
        px, py = (col + 0.5) * stride, (row + 0.5) * stride
        ltrb[0, row, col] = max(0.0, (px - x1) / stride)
        ltrb[1, row, col] = max(0.0, (py - y1) / stride)
        ltrb[2, row, col] = max(0.0, (x2 - px) / stride)
        ltrb[3, row, col] = max(0.0, (y2 - py) / stride)
        classes[int(label), row, col] = 1.0
    stats = {
        "objects": int(len(labels)),
        "assigned": int(positive.sum().item()),
        "collisions": collisions,
        "dropped": collisions,
    }
    return objectness, ltrb, classes, positive, stats
