"""V1.3.3 ONNX output-contract evidence.

Reproduces and records, against upstream YOLOX 0.3.0 semantics:

* production ``models/yolox_nano.onnx`` emits **raw** centre offsets and log-wh
  (no grid, no exp, no xyxy), so grid+exp+sigmoid decoding is required;
* official decoded export (V1.3.2) emits ``(cx, cy, w, h, obj, cls...)``; it is
  **cxcywh**, not xyxy, and must be converted before NMS.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qorgau.vision.detector import decode_yolox_output  # noqa: E402

OUT = ROOT / "reports" / "v1_3_3-contract.json"
PRODUCTION = ROOT / "models" / "yolox_nano.onnx"
EXPORT = ROOT / "artifacts" / "v1_3_2" / "yolox_nano_4cls_smoke.onnx"


def stats(session, input_name: str) -> dict:
    output = session.run(None, {input_name: np.zeros((1, 3, 416, 416), np.float32)})[0]
    rows = output.reshape(-1, output.shape[-1])
    raw = rows[:, :4]
    return {
        "shape": list(output.shape),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "fraction_x2_lt_x1_if_xyxy": float((raw[:, 2] < raw[:, 0]).mean()),
        "fraction_y2_lt_y1_if_xyxy": float((raw[:, 3] < raw[:, 1]).mean()),
        "objectness_range": [float(rows[:, 4].min()), float(rows[:, 4].max())],
        "first_row": [round(float(value), 6) for value in rows[0, :9]],
    }


def main() -> int:
    import onnxruntime as ort

    result = {
        "upstream": {
            "commit": "419778480ab6ec0590e5d3831b3afb3b46ab2aa3",
            "decode_outputs": "yolox/models/yolo_head.py: outputs[..., :2] = "
            "(outputs[..., :2] + grids) * strides; "
            "outputs[..., 2:4] = exp(outputs[..., 2:4]) * strides",
            "semantics": "raw head = centre offsets and log-wh; decoded export = "
            "cxcywh in pixels; xyxy conversion is a separate step",
        },
        "production": {},
        "v1_3_2_export": {},
    }
    if PRODUCTION.is_file():
        session = ort.InferenceSession(str(PRODUCTION), providers=["CPUExecutionProvider"])
        result["production"] = stats(session, session.get_inputs()[0].name)
        result["production"]["interpretation"] = (
            "raw centre/log-wh: grid+exp decoding + sigmoid scores required"
        )
        output = session.run(
            None, {session.get_inputs()[0].name: np.zeros((1, 3, 416, 416), np.float32)}
        )[0]
        boxes, _scores = decode_yolox_output(
            output, (416, 416), num_classes=80, strides=(8, 16, 32)
        )
        valid = np.isfinite(boxes).all(axis=1)
        in_frame = (
            (boxes[:, 0] >= -1)
            & (boxes[:, 1] >= -1)
            & (boxes[:, 2] <= 417)
            & (boxes[:, 3] <= 417)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        result["production"]["decoded_boxes"] = int(len(boxes))
        result["production"]["decoded_finite"] = int(valid.sum())
        result["production"]["decoded_in_frame_fraction"] = float(in_frame.mean())
    if EXPORT.is_file():
        session = ort.InferenceSession(str(EXPORT), providers=["CPUExecutionProvider"])
        result["v1_3_2_export"] = stats(session, session.get_inputs()[0].name)
        result["v1_3_2_export"]["interpretation"] = (
            "decoded cxcywh: columns 0..3 are centre/width/height; convert with the "
            "adapter before NMS (a raw-xyxy assumption is wrong)"
        )
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
