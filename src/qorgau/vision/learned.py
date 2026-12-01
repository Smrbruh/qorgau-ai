"""Decoded four-class YOLOX detector for the V2.2/V2.3 research models.

Contract (verified against the exported graphs):
``1 x 3 x {416,640,768}`` NCHW **BGR**, float32, pixels 0..255, top-left letterbox
pad 114; output ``1 x N x 9`` with ``cx, cy, w, h`` already in input pixels,
objectness, then four class probabilities in order car, motorcycle, bus, truck.
The score is ``objectness * class_probability`` (the exported head does not apply
that product itself). No grid/stride decoding is performed here.

Boxes are mapped back through the top-left letterbox, clipped to the source frame
and filtered with per-class NMS. Model classes map to the runtime COCO ids the
tracker/engine already use: car=2, motorcycle=3, bus=5, truck=7.
"""

from __future__ import annotations

import time

import numpy as np

from ..contracts import BoundingBox, Detection, FramePacket
from .detector import (
    DEFAULT_STRIDES,
    DetectorDiagnostics,
    DetectorError,
    LetterboxTransform,
    YOLOXOnnxDetector,
    multiclass_nms,
    preprocess,
)

__all__ = [
    "LEARNED_CLASS_NAMES",
    "LEARNED_RUNTIME_IDS",
    "decode_learned_output",
    "QorgauLearnedDetector",
]

LEARNED_CLASS_NAMES: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")
LEARNED_RUNTIME_IDS: tuple[int, ...] = (2, 3, 5, 7)


def decode_learned_output(
    output: np.ndarray,
    threshold: float = 0.25,
    iou: float = 0.45,
) -> list[dict]:
    """Decode the exported ``(1,N,9)`` tensor.

    Raises :class:`DetectorError` on a structurally wrong tensor. Rows containing
    non-finite values are dropped; an empty or fully invalid tensor returns ``[]``.
    """
    preds = np.asarray(output, dtype=np.float32)
    if preds.ndim == 3:
        if preds.shape[0] != 1:
            raise DetectorError(f"expected batch size 1, got output shape {preds.shape}")
        preds = preds[0]
    if preds.ndim != 2 or preds.shape[1] != 9:
        raise DetectorError(
            f"unexpected decoded output shape {np.shape(output)}; expected (1, N, 9) "
            "with cx,cy,w,h,objectness,car,motorcycle,bus,truck"
        )
    if preds.size == 0:
        return []
    finite = np.isfinite(preds).all(axis=1)
    if not finite.any():
        return []
    preds = preds[finite]

    class_scores = preds[:, 5:9]
    scores = preds[:, 4] * class_scores.max(axis=1)
    class_indices = class_scores.argmax(axis=1)
    keep = scores >= float(threshold)
    if not keep.any():
        return []
    cx, cy, width, height = preds[keep, 0], preds[keep, 1], preds[keep, 2], preds[keep, 3]
    boxes = np.stack(
        [cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0],
        axis=1,
    )
    class_indices = class_indices[keep]
    scores = np.clip(scores[keep], 0.0, 1.0)
    kept = multiclass_nms(boxes, class_indices, scores, float(iou))
    return [
        {
            "box": [float(value) for value in boxes[index]],
            "score": float(scores[index]),
            "class_index": int(class_indices[index]),
            "runtime_class_id": int(LEARNED_RUNTIME_IDS[class_indices[index]]),
        }
        for index, _class_id, _score in kept
    ]


class QorgauLearnedDetector(YOLOXOnnxDetector):
    """ONNX Runtime CPU detector for the decoded four-class QORGAU models."""

    def _validate_graph(self) -> tuple[str, str, tuple[int, ...]]:
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise DetectorError(
                f"expected one input/output, got {len(inputs)} input(s) and "
                f"{len(outputs)} output(s)"
            )
        input_meta, output_meta = inputs[0], outputs[0]
        shape = tuple(input_meta.shape)
        if len(shape) != 4 or shape[1] != 3:
            raise DetectorError(f"expected NCHW 3-channel input, got {shape}")
        static_h, static_w = shape[2], shape[3]
        if (static_w, static_h) != self._config.input_size:
            raise DetectorError(
                f"configured input_size {self._config.input_size} does not match graph "
                f"input {static_w}x{static_h}"
            )
        if self._entry.input_size != self._config.input_size:
            raise DetectorError(
                f"manifest input_size {self._entry.input_size} disagrees with configured "
                f"{self._config.input_size} for '{self._entry.name}'"
            )
        if self._config.input_color != "bgr":
            raise DetectorError(
                "decoded QORGAU models require model.input_color: bgr "
                f"(got {self._config.input_color!r})"
            )
        out_shape = tuple(output_meta.shape)
        if len(out_shape) != 3 or out_shape[2] != 9:
            raise DetectorError(
                f"unexpected output shape {out_shape}; expected (1, N, 9) decoded output"
            )
        anchors = out_shape[1]
        expected = sum(
            (self._config.input_size[1] // stride) * (self._config.input_size[0] // stride)
            for stride in DEFAULT_STRIDES
        )
        if not isinstance(anchors, int) or anchors != expected:
            raise DetectorError(
                f"output anchors {anchors} do not match the {self._config.input_size} "
                f"grid ({expected}) for strides {DEFAULT_STRIDES}"
            )
        self._expected_anchors = anchors
        self.diagnostics = DetectorDiagnostics(
            input_name=input_meta.name,
            input_shape=shape,
            output_shape=out_shape,
            num_anchors=anchors,
            providers=tuple(self._session.get_providers()),
            strides=DEFAULT_STRIDES,
        )
        return input_meta.name, output_meta.name, DEFAULT_STRIDES

    def detect(self, frame: FramePacket) -> list[Detection]:
        started = time.perf_counter()
        offset_x = offset_y = 0
        image = frame.image
        roi = self._roi_pixels(frame)
        if roi is not None:
            offset_x, offset_y, roi_x1, roi_y1 = roi
            image = image[offset_y:roi_y1, offset_x:roi_x1]
            self.roi_crops += 1
        if self._canvas is None:
            width, height = self._config.input_size
            self._canvas = np.full((height, width, 3), self._config.letterbox_value, dtype=np.uint8)
        tensor, transform = preprocess(
            image,
            self._config.input_size,
            pad_value=self._config.letterbox_value,
            canvas=self._canvas,
            color="bgr",
        )
        after_preprocess = time.perf_counter()
        try:
            raw = self._session.run([self._output_name], {self._input_name: tensor})[0]
        except Exception as exc:  # pragma: no cover - backend-specific failures
            raise DetectorError(f"ONNX Runtime inference failed: {exc}") from exc
        after_inference = time.perf_counter()

        decoded = decode_learned_output(
            raw,
            threshold=self._config.low_confidence_threshold,
            iou=self._config.nms_threshold,
        )
        detections = self._to_detections(decoded, transform, frame, (offset_x, offset_y))
        finished = time.perf_counter()
        self.last_timings = {
            "preprocess_ms": (after_preprocess - started) * 1000.0,
            "inference_ms": (after_inference - after_preprocess) * 1000.0,
            "postprocess_ms": (finished - after_inference) * 1000.0,
        }
        self.inference_count += 1
        return detections

    def _to_detections(
        self,
        decoded: list[dict],
        transform: LetterboxTransform,
        frame: FramePacket,
        offset: tuple[int, int],
    ) -> list[Detection]:
        if not decoded:
            return []
        allowed = set(self._config.class_filter)
        boxes = transform.to_source(np.asarray([row["box"] for row in decoded], dtype=np.float64))
        offset_x, offset_y = float(offset[0]), float(offset[1])
        detections: list[Detection] = []
        for row, (x1, y1, x2, y2) in zip(decoded, boxes, strict=True):
            if row["runtime_class_id"] not in allowed:
                continue
            box = BoundingBox.from_xyxy(
                x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y
            ).clip(frame.width, frame.height)
            if not box.is_valid(min_size=self._config.min_box_size):
                continue
            detections.append(
                Detection(
                    frame_id=frame.frame_id,
                    source_id=frame.source_id,
                    timestamp_s=frame.timestamp_s,
                    bbox=box,
                    class_id=int(row["runtime_class_id"]),
                    class_name=LEARNED_CLASS_NAMES[int(row["class_index"])],
                    confidence=float(np.clip(row["score"], 0.0, 1.0)),
                )
            )
        return detections
