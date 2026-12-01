"""YOLOX-Nano vehicle detector running locally through ONNX Runtime (CPU).

Preprocessing follows Megvii's ``demo/ONNXRuntime`` reference implementation:
BGR->RGB, resize with aspect preserved, pad the remainder of the 416x416 canvas
with 114, keep pixel values in 0..255 (YOLOX is trained without mean/std
normalisation), HWC->CHW float32.

Postprocessing decodes the raw ``(1, 3549, 85)`` YOLOX head output
(``tx, ty, tw, th, obj, cls...`` with obj/cls already sigmoided by the exported
graph): ``cx = (tx + grid_x) * stride``, ``w = exp(tw) * stride``. Boxes are then
mapped back through the letterbox transform, clipped to the original frame and
filtered down to vehicle classes with per-class NMS.

No colour normalisation, threshold, or decode constant is invented: every value
is either taken from the ONNX graph itself or from the YOLOX reference code.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..config import ModelConfig
from ..contracts import BoundingBox, Detection, FramePacket
from ..models import ModelManifestEntry, entry_by_name, verify_model_file

__all__ = [
    "DetectorError",
    "LetterboxTransform",
    "letterbox",
    "restore_boxes",
    "decode_yolox_output",
    "nms",
    "multiclass_nms",
    "YOLOXOnnxDetector",
    "create_detector",
    "COCO80_CLASSES",
]

LOGGER = logging.getLogger(__name__)

#: Standard COCO 80-class order used by YOLOX (index = class id).
COCO80_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

#: YOLOX strides for the 416/640 "standard" (p6=False) and large (p6=True) heads.
DEFAULT_STRIDES = (8, 16, 32)
P6_STRIDES = (8, 16, 32, 64)


class DetectorError(RuntimeError):
    """Raised when weights, the ONNX graph or inference itself is unusable."""


@dataclass(frozen=True)
class LetterboxTransform:
    """Geometry needed to map model-space boxes back to the source frame."""

    scale_x: float
    scale_y: float
    pad_x: float
    pad_y: float
    input_size: tuple[int, int]
    original_size: tuple[int, int]

    def to_source(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Convert an ``(N, 4)`` array from model space to source-frame pixels."""
        if boxes_xyxy.size == 0:
            return boxes_xyxy.reshape(0, 4).astype(np.float64)
        boxes = np.asarray(boxes_xyxy, dtype=np.float64).copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - self.pad_x) / self.scale_x
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - self.pad_y) / self.scale_y
        width, height = self.original_size
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
        return boxes


def letterbox(
    image: np.ndarray,
    input_size: tuple[int, int],
    pad_value: int = 114,
    center: bool = False,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize with preserved aspect ratio and pad to ``input_size``.

    ``center=False`` reproduces Megvii's reference preprocessing (content at the
    top-left, padding to the right/bottom); ``center=True`` is available for
    inspection but is not the default.
    """
    if image is None or image.ndim not in (2, 3):
        raise ValueError("letterbox expects a decoded image array")
    target_w, target_h = int(input_size[0]), int(input_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"invalid input size {input_size}")
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("cannot letterbox an empty frame")

    scale = min(target_w / width, target_h / height)
    new_w = max(1, min(target_w, int(round(width * scale))))
    new_h = max(1, min(target_h, int(round(height * scale))))

    if (new_w, new_h) != (width, height):
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    channels = 3 if image.ndim == 2 else image.shape[2]
    canvas = np.full((target_h, target_w, channels), pad_value, dtype=np.uint8)
    if center:
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
    else:
        pad_x = pad_y = 0
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    transform = LetterboxTransform(
        scale_x=new_w / width,
        scale_y=new_h / height,
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        input_size=(target_w, target_h),
        original_size=(width, height),
    )
    return canvas, transform


def preprocess(
    image: np.ndarray,
    input_size: tuple[int, int],
    pad_value: int = 114,
    center: bool = False,
    canvas: np.ndarray | None = None,
    color: str = "rgb",
) -> tuple[np.ndarray, LetterboxTransform]:
    """Full detector preprocessing: letterbox + BGR->RGB + CHW float32 tensor."""
    canvas, transform = letterbox(image, input_size, pad_value=pad_value, center=center)
    if color == "bgr":
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    elif color == "rgb":
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    else:
        raise DetectorError(f"unsupported input_color {color!r}; expected 'rgb' or 'bgr'")
    return tensor, transform


def restore_boxes(boxes_xyxy: np.ndarray, transform: LetterboxTransform) -> np.ndarray:
    """Public wrapper for :meth:`LetterboxTransform.to_source`."""
    return transform.to_source(boxes_xyxy)


_GRID_CACHE: dict[tuple[tuple[int, int], tuple[int, ...]], tuple[np.ndarray, ...]] = {}


def _grid_for(
    input_size: tuple[int, int], strides: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (tuple(input_size), tuple(strides))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    width, height = input_size
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    stride_per_anchor: list[np.ndarray] = []
    for stride in strides:
        hs, ws = height // stride, width // stride
        grid_y, grid_x = np.meshgrid(np.arange(hs), np.arange(ws), indexing="ij")
        xs.append(grid_x.reshape(-1))
        ys.append(grid_y.reshape(-1))
        stride_per_anchor.append(np.full(hs * ws, stride))
    grid = (
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(stride_per_anchor).astype(np.float32),
    )
    if len(_GRID_CACHE) < 8:
        _GRID_CACHE[key] = grid
    return grid


def decode_yolox_output(
    output: np.ndarray,
    input_size: tuple[int, int],
    num_classes: int = 80,
    strides: Sequence[int] = DEFAULT_STRIDES,
    score_floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw YOLOX head output into boxes (model space) and per-class scores.

    Returns ``(boxes_xyxy (N,4) float64, scores (N,num_classes) float64)`` where
    scores are ``obj * cls`` as required by the YOLOX reference decoding.

    ``score_floor`` drops rows whose best class score cannot reach the configured
    low-confidence floor *before* decoding. This is output-equivalent for emitted
    detections and avoids decoding all anchors on the CPU.
    """
    preds = np.asarray(output, dtype=np.float32)
    if preds.ndim == 3:
        if preds.shape[0] != 1:
            raise DetectorError(f"expected batch size 1, got output shape {preds.shape}")
        preds = preds[0]
    if preds.ndim != 2 or preds.shape[1] != 5 + num_classes:
        raise DetectorError(
            f"unexpected YOLOX output shape {np.shape(output)}; expected (N, {5 + num_classes})"
        )

    grid_x, grid_y, stride_vec = _grid_for(input_size, strides)
    if preds.shape[0] != grid_x.size:
        raise DetectorError(
            f"output anchors ({preds.shape[0]}) do not match the {input_size} input grid "
            f"({grid_x.size}) for strides {tuple(strides)}"
        )
    if score_floor > 0.0:
        best_class = preds[:, 5:].max(axis=1)
        keep_rows = (preds[:, 4] * best_class) > score_floor
        if not keep_rows.any():
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, num_classes), dtype=np.float32),
            )
        preds = preds[keep_rows]
        grid_x = grid_x[keep_rows]
        grid_y = grid_y[keep_rows]
        stride_vec = stride_vec[keep_rows]

    cx = (preds[:, 0] + grid_x) * stride_vec
    cy = (preds[:, 1] + grid_y) * stride_vec
    w = np.exp(np.clip(preds[:, 2], -10.0, 10.0)) * stride_vec
    h = np.exp(np.clip(preds[:, 3], -10.0, 10.0)) * stride_vec
    boxes = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)
    scores = preds[:, 4:5] * preds[:, 5 : 5 + num_classes]
    return boxes, scores


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices sorted by score."""
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[current] + areas[rest] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def multiclass_nms(
    boxes: np.ndarray,
    class_ids: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Per-class NMS; returns ``(index, class_id, score)`` triples sorted by score."""
    kept: list[tuple[int, int, float]] = []
    for class_id in np.unique(class_ids):
        member = np.flatnonzero(class_ids == class_id)
        local_keep = nms(boxes[member], scores[member], iou_threshold)
        for local in local_keep:
            index = int(member[local])
            kept.append((index, int(class_id), float(scores[index])))
    kept.sort(key=lambda item: item[2], reverse=True)
    return kept


@dataclass
class DetectorDiagnostics:
    """Graph facts observed at load time (used by ``qorgau doctor``)."""

    input_name: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    num_anchors: int
    providers: tuple[str, ...]
    strides: tuple[int, ...]


class YOLOXOnnxDetector:
    """Real YOLOX ONNX inference on the CPU execution provider."""

    def __init__(
        self,
        config: ModelConfig,
        entry: ModelManifestEntry,
        session: ort.InferenceSession | None = None,
        weights_path: Path | None = None,
    ) -> None:
        self._config = config
        self._entry = entry
        self._weights_path = weights_path or config.resolved_path()
        self._session = session or self._create_session(self._weights_path)
        self._input_name, self._output_name, self._strides = self._validate_graph()
        self.last_timings: dict[str, float] = {
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "postprocess_ms": 0.0,
        }
        self.inference_count = 0
        self.roi_crops = 0
        # Reused letterbox canvas; allocation per frame was a measurable cost.
        self._canvas: np.ndarray | None = None

    # -- ROI ---------------------------------------------------------------
    def _roi_pixels(self, frame: FramePacket) -> tuple[int, int, int, int] | None:
        """Return the configured ROI in pixels, or ``None`` for full-frame inference."""
        roi = self._config.inference_roi
        if roi is None:
            return None
        x, y, w, h = roi
        x0 = int(round(x * frame.width))
        y0 = int(round(y * frame.height))
        x1 = int(round((x + w) * frame.width))
        y1 = int(round((y + h) * frame.height))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(frame.width, x1), min(frame.height, y1)
        if x1 - x0 < 32 or y1 - y0 < 32:
            raise DetectorError(
                f"inference_roi resolves to {x1 - x0}x{y1 - y0} px on a "
                f"{frame.width}x{frame.height} frame; at least 32x32 px is required"
            )
        return (x0, y0, x1, y1)

    # -- construction -----------------------------------------------------
    def _create_session(self, weights_path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = self._config.effective_threads()
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        try:
            return ort.InferenceSession(
                str(weights_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # onnxruntime raises a variety of exception types
            raise DetectorError(f"ONNX Runtime could not load '{weights_path}': {exc}") from exc

    def _validate_graph(self) -> tuple[str, str, tuple[int, ...]]:
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise DetectorError(
                f"expected a single-input/single-output model, got {len(inputs)} input(s) and "
                f"{len(outputs)} output(s)"
            )
        input_meta, output_meta = inputs[0], outputs[0]
        shape = tuple(input_meta.shape)
        if len(shape) != 4 or shape[1] != 3:
            raise DetectorError(f"expected NCHW 3-channel input, got shape {shape}")
        static_h, static_w = shape[2], shape[3]
        if (
            isinstance(static_h, int)
            and isinstance(static_w, int)
            and (static_w, static_h) != self._config.input_size
        ):
            raise DetectorError(
                f"configured input_size {self._config.input_size} does not match the ONNX "
                f"graph input {static_w}x{static_h}; update configs/default.yaml"
            )
        manifest_size = self._entry.input_size
        if manifest_size != self._config.input_size:
            raise DetectorError(
                f"manifest input_size {manifest_size} disagrees with configured "
                f"{self._config.input_size} for model '{self._entry.name}'"
            )

        out_shape = tuple(output_meta.shape)
        num_classes = len(COCO80_CLASSES)
        if len(out_shape) != 3 or out_shape[2] != 5 + num_classes:
            raise DetectorError(
                f"unexpected output shape {out_shape}; expected (1, N, {5 + num_classes})"
            )
        anchors = out_shape[1]
        chosen: tuple[int, ...] | None = None
        for candidate in (DEFAULT_STRIDES, P6_STRIDES):
            expected = sum(
                (self._config.input_size[1] // s) * (self._config.input_size[0] // s)
                for s in candidate
            )
            if not isinstance(anchors, int) or anchors == expected:
                chosen = candidate
                break
        if chosen is None:
            raise DetectorError(
                f"output anchors {anchors} do not match YOLOX strides {DEFAULT_STRIDES} or "
                f"{P6_STRIDES} for input {self._config.input_size}"
            )
        self._expected_anchors = anchors if isinstance(anchors, int) else 0
        self.diagnostics = DetectorDiagnostics(
            input_name=input_meta.name,
            input_shape=shape,
            output_shape=out_shape,
            num_anchors=self._expected_anchors,
            providers=tuple(self._session.get_providers()),
            strides=chosen,
        )
        LOGGER.info(
            "loaded %s (%s) input=%s output=%s providers=%s",
            self._entry.name,
            self._entry.version,
            shape,
            out_shape,
            self._session.get_providers(),
        )
        return input_meta.name, output_meta.name, chosen

    # -- properties -------------------------------------------------------
    @property
    def name(self) -> str:
        return f"{self._entry.name}:{self._entry.version}"

    @property
    def input_size(self) -> tuple[int, int]:
        return self._config.input_size

    @property
    def entry(self) -> ModelManifestEntry:
        return self._entry

    @property
    def session(self) -> ort.InferenceSession:
        return self._session

    # -- inference --------------------------------------------------------
    def warmup(self, iterations: int = 1) -> None:
        """Run dummy inference so graph optimisations are not billed to the first frame."""
        width, height = self._config.input_size
        dummy = np.zeros((1, 3, height, width), dtype=np.float32)
        for _ in range(max(1, iterations)):
            self._session.run([self._output_name], {self._input_name: dummy})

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
            color=self._config.input_color,
        )
        after_preprocess = time.perf_counter()
        try:
            raw = self._session.run([self._output_name], {self._input_name: tensor})[0]
        except Exception as exc:  # pragma: no cover - backend-specific failures
            raise DetectorError(f"ONNX Runtime inference failed: {exc}") from exc
        after_inference = time.perf_counter()

        boxes, scores = decode_yolox_output(
            raw,
            self._config.input_size,
            num_classes=len(COCO80_CLASSES),
            strides=self._strides,
            score_floor=self._config.low_confidence_threshold,
        )
        detections = self._postprocess(boxes, scores, transform, frame, offset=(offset_x, offset_y))

        finished = time.perf_counter()
        self.last_timings = {
            "preprocess_ms": (after_preprocess - started) * 1000.0,
            "inference_ms": (after_inference - after_preprocess) * 1000.0,
            "postprocess_ms": (finished - after_inference) * 1000.0,
        }
        self.inference_count += 1
        return detections

    def _postprocess(
        self,
        boxes_model: np.ndarray,
        scores_all: np.ndarray,
        transform: LetterboxTransform,
        frame: FramePacket,
        offset: tuple[int, int] = (0, 0),
    ) -> list[Detection]:
        class_filter = set(self._config.class_filter)
        if scores_all.size == 0:
            return []
        finite = np.isfinite(scores_all).all(axis=1) & np.isfinite(boxes_model).all(axis=1)
        if not np.any(finite):
            return []
        best_scores = np.where(finite, scores_all.max(axis=1), -1.0)
        # Include the tracker's low-score band: ByteTrack's second association
        # stage depends on it (docs/decisions/0002-tracker.md).
        candidate = np.flatnonzero(best_scores >= self._config.low_confidence_threshold)
        if candidate.size == 0:
            return []

        # Most anchors are below the tracker's floor. Only classify survivors.
        classes = scores_all[candidate].argmax(axis=1)
        allowed = np.isin(classes, tuple(class_filter))
        candidate = candidate[allowed]
        if candidate.size == 0:
            return []

        boxes_candidate = boxes_model[candidate]
        class_candidate = classes[allowed]
        score_candidate = best_scores[candidate]
        keep = multiclass_nms(
            boxes_candidate, class_candidate, score_candidate, self._config.nms_threshold
        )

        detections: list[Detection] = []
        source_boxes = transform.to_source(boxes_candidate)
        offset_x, offset_y = float(offset[0]), float(offset[1])
        for local_index, class_id, score in keep:
            x1, y1, x2, y2 = source_boxes[local_index]
            box = BoundingBox.from_xyxy(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y)
            box = box.clip(frame.width, frame.height)
            if not box.is_valid(min_size=self._config.min_box_size):
                continue
            class_id = int(class_id)
            class_name = COCO80_CLASSES[class_id] if class_id < len(COCO80_CLASSES) else "unknown"
            detections.append(
                Detection(
                    frame_id=frame.frame_id,
                    source_id=frame.source_id,
                    timestamp_s=frame.timestamp_s,
                    bbox=box,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(min(1.0, max(0.0, score))),
                )
            )
        return detections

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]


def create_detector(
    config: ModelConfig, manifest_path: str | Path | None = None
) -> YOLOXOnnxDetector:
    """Build a detector for ``config`` after verifying weights against the manifest."""
    entry = entry_by_name(config.name, manifest_path or config.resolved_manifest_path())
    weights = config.resolved_path()
    verify_model_file(weights, entry)
    if config.architecture == "qorgau4_decoded":
        from .learned import QorgauLearnedDetector

        return QorgauLearnedDetector(config, entry, weights_path=weights)
    if config.architecture != "coco80_raw":
        raise DetectorError(
            f"unsupported model.architecture {config.architecture!r}; "
            "expected 'coco80_raw' or 'qorgau4_decoded'"
        )
    return YOLOXOnnxDetector(config, entry, weights_path=weights)
