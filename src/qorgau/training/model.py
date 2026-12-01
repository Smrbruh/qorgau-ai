"""QORGAU-Vision-Nano: lightweight vehicle detector (training-side definition).

Design: ImageNet-pretrained MobileNetV3-Small backbone (torchvision, BSD-3) with a
single stride-16 anchor-free head. The head predicts objectness, ltrb distances and
4 vehicle classes. This is deliberately small enough for CPU inference and ONNX
export; it is a fine-tuning foundation, not a new SOTA architecture.

PyTorch is an optional dependency. Importing this module does not import torch; the
factory raises a clear error if it is missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = ["NanoConfig", "build_model", "raw_to_detections"]


@dataclass(frozen=True)
class NanoConfig:
    input_size: int = 416
    num_classes: int = 4
    stride: int = 16  # 8, 16 or 32; smaller strides help small vehicles
    width: int = 128
    pretrained_backbone: bool = True


def _require_torch():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "PyTorch/torchvision are not installed. Install the pinned training "
            "requirements (see docs/v1_3-gpu-runbook.md) before training."
        ) from exc
    return __import__("torch"), __import__("torchvision")


def build_model(config: NanoConfig = NanoConfig()):
    """Create the model (ImageNet backbone + fresh detection head)."""
    # Cache downloaded weights inside the repository: user-level caches are often
    # read-only in sandboxes, and weights must stay out of Git (artifacts ignored).
    os.environ.setdefault(
        "TORCH_HOME",
        str(
            __import__("pathlib").Path(__file__).resolve().parents[3] / "artifacts" / "torch-cache"
        ),
    )
    torch, torchvision = _require_torch()
    nn = torch.nn

    class QorgauVisionNano(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            weights = (
                torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
                if config.pretrained_backbone
                else None
            )
            backbone = torchvision.models.mobilenet_v3_small(weights=weights)
            self.features = backbone.features
            self.lateral = nn.Sequential(
                nn.Conv2d(576, config.width, kernel_size=1, bias=False),
                nn.BatchNorm2d(config.width),
                nn.Hardswish(inplace=True),
            )
            self.upsamples = nn.ModuleList()
            current_stride = 32
            while current_stride > config.stride:
                self.upsamples.append(
                    nn.Sequential(
                        nn.Conv2d(config.width, config.width, 3, padding=1, bias=False),
                        nn.BatchNorm2d(config.width),
                        nn.Hardswish(inplace=True),
                    )
                )
                current_stride //= 2
            self.neck = nn.Sequential(
                nn.Conv2d(config.width, config.width, 3, padding=1, bias=False),
                nn.BatchNorm2d(config.width),
                nn.Hardswish(inplace=True),
                nn.Conv2d(config.width, config.width, 3, padding=1, bias=False),
                nn.BatchNorm2d(config.width),
                nn.Hardswish(inplace=True),
            )
            self.pred = nn.Conv2d(config.width, 9, kernel_size=1)
            # Initialise the head conservatively (objectness prior ~0.01).
            nn.init.normal_(self.pred.weight, std=0.01)
            nn.init.constant_(self.pred.bias, 0.0)
            with torch.no_grad():
                self.pred.bias[0] = -4.0

        def forward(self, images):
            features = self.features(images)
            x = self.lateral(features)
            for block in self.upsamples:
                x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
                x = block(x)
            x = self.neck(x)
            return self.pred(x)

    model = QorgauVisionNano()
    return model


def decode_head(output, config: NanoConfig = NanoConfig()) -> dict:
    """Decode raw ``(B, 9, H, W)`` head output to boxes/scores in input pixels."""
    import numpy as np

    tensor = output.detach().float().cpu().numpy() if hasattr(output, "detach") else output
    batch, channels, height, width = tensor.shape
    if channels != 9:
        raise ValueError(f"expected 9 head channels, got {channels}")
    objectness = 1.0 / (1.0 + np.exp(-tensor[:, 0]))
    ltrb = np.maximum(tensor[:, 1:5], 0.0) * config.stride
    classes = 1.0 / (1.0 + np.exp(-tensor[:, 5:9]))
    results = []
    for index in range(batch):
        rows = []
        for y in range(height):
            for x in range(width):
                score = float(objectness[index, y, x])
                if score < 0.05:
                    continue
                cx = (x + 0.5) * config.stride
                cy = (y + 0.5) * config.stride
                left, top, right, bottom = ltrb[index, :, y, x]
                rows.append(
                    {
                        "score": score,
                        "box": [cx - left, cy - top, cx + right, cy + bottom],
                        "classes": classes[index, :, y, x].tolist(),
                    }
                )
        results.append(rows)
    return {"detections": results}


def raw_to_detections(
    output, config: NanoConfig = NanoConfig(), threshold: float = 0.3, iou_threshold: float = 0.45
):
    """Numpy NMS over decoded head output; returns per-image detection lists."""
    import numpy as np

    decoded = decode_head(output, config)["detections"]
    from qorgau.vision.detector import nms

    results = []
    for rows in decoded:
        filtered = [row for row in rows if row["score"] >= threshold]
        if not filtered:
            results.append([])
            continue
        boxes = np.asarray([row["box"] for row in filtered], dtype=np.float64)
        scores = np.asarray([row["score"] for row in filtered], dtype=np.float64)
        keep = nms(boxes, scores, iou_threshold)
        results.append(
            [
                {
                    "box": filtered[index]["box"],
                    "score": filtered[index]["score"],
                    "class_id": int(np.argmax(filtered[index]["classes"])),
                }
                for index in keep
            ]
        )
    return results
