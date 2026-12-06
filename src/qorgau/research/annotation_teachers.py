"""Local teacher contracts and original-frame vehicle predictions."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from ..vision.detector import decode_yolox_output, multiclass_nms, preprocess
from .adapters import CLASS_IDS
from .io import local_file, read_json, require_digest

CLASSES = tuple(CLASS_IDS)
COCO_INDICES = (2, 3, 5, 7)
EXISTING_DIAGNOSTIC_MODELS = {
    "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    "6fa7b4d2f63a1342d4af8f58fd441ee63ab89e18e89c4e088f3a7ea3da9c4e85",
    "d8ad08b0cb00c6579c1d0b1c8817e18b706e61c1486f116a27e8560367746360",
    "d18861c1ed3b07e335b56380719d131ea78de5ddf34c3ffdc827129ea1c096c2",
}


class Teacher(Protocol):
    provenance: dict

    def predict(self, image: np.ndarray) -> list[dict]: ...


def vehicle_rows(
    boxes: np.ndarray,
    scores: np.ndarray,
    winners: np.ndarray,
    width: int,
    height: int,
    floor: float,
    nms_iou: float,
) -> list[dict]:
    """Clip before class-aware NMS and retain all available target scores."""
    finite = np.isfinite(boxes).all(axis=1)
    boxes = np.clip(boxes, 0, [width, height, width, height])
    safe = (
        finite
        & np.isfinite(scores).all(axis=1)
        & (scores >= 0).all(axis=1)
        & (scores <= 1).all(axis=1)
        & (winners >= 0)
        & ((boxes[:, 2:] - boxes[:, :2]) >= 2).all(axis=1)
    )
    boxes, scores, winners = boxes[safe], scores[safe], winners[safe]
    confidence = scores[np.arange(len(scores)), winners]
    keep = confidence >= floor
    boxes, scores, winners, confidence = boxes[keep], scores[keep], winners[keep], confidence[keep]
    return [
        {
            "label": CLASSES[category],
            "xyxy": boxes[index].tolist(),
            "score": float(score),
            "class_scores": dict(zip(CLASSES, scores[index].tolist(), strict=True)),
        }
        for index, category, score in multiclass_nms(boxes, winners, confidence, nms_iou)
    ]


def decode_teacher(
    output: np.ndarray, contract: str, size: tuple[int, int], floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boxes, target scores and target indices (-1 for other COCO classes)."""
    if contract == "yolox-coco-raw":
        boxes, scores = decode_yolox_output(output, size, score_floor=floor)
    else:
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 9:
            raise ValueError("Expected YOLOX decoded output (1, N, 9)")
        raw = output[0]
        centers, half = raw[:, :2], raw[:, 2:4] / 2
        boxes = np.concatenate((centers - half, centers + half), axis=1)
        scores = raw[:, 4:5] * raw[:, 5:]
    if contract == "yolox-coco-raw":
        winning_coco = scores.argmax(axis=1)
        lookup = np.full(80, -1)
        lookup[list(COCO_INDICES)] = np.arange(4)
        return boxes, scores[:, COCO_INDICES], lookup[winning_coco]
    return boxes, scores, scores.argmax(axis=1)


class OnnxTeacher:
    """Single-frame ONNX contract with CPU or explicitly requested CUDA."""

    def __init__(self, root: Path, entry: dict, provider: str, floor: float, nms_iou: float):
        path = local_file(root, entry["file"])
        require_digest(path, entry["sha256"])
        self.contract = {
            "coco80-yolox": "yolox-coco-raw",
            "qorgau4-decoded": "yolox-four-decoded",
            "rtdetr-coco80-logits": "rtdetr-coco80-logits",
        }[entry["class_mapping"]]
        self.size = tuple(entry["input_size"])
        self.floor, self.nms_iou = floor, nms_iou
        ep = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[provider]
        if ep not in ort.get_available_providers():
            raise ValueError(f"{ep} is unavailable in the installed ONNX Runtime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        ort.disable_telemetry_events()
        # Feed the exact verified bytes and disallow graph-relative external data.
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Model changed while opening {path.name}")
        self.session = ort.InferenceSession(payload, sess_options=options, providers=[ep])
        if self.session.get_providers()[0] != ep:
            raise ValueError(f"ONNX Runtime could not initialize {ep}")
        self.session.disable_fallback()
        inputs = self.session.get_inputs()
        width, height = self.size
        if (
            len(inputs) != 1
            or inputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 4
            or any(
                isinstance(dim, int) and dim != expected_dim
                for dim, expected_dim in zip(inputs[0].shape, (1, 3, height, width), strict=True)
            )
        ):
            raise ValueError(
                f"{path.name}: expected float32 NCHW input compatible with {self.size}"
            )
        self.input_name = inputs[0].name
        expected = ["logits", "pred_boxes"] if self.contract.startswith("rtdetr") else None
        if expected and not set(expected).issubset(out.name for out in self.session.get_outputs()):
            raise ValueError("Expected RT-DETR outputs logits and pred_boxes")
        self.outputs = expected
        self.provenance = {
            "name": entry["name"],
            "sha256": entry["sha256"],
            "license": entry["license"],
            "license_url": entry["license_url"],
            "code_license_evidence": entry.get("code_license_evidence"),
            "weights_license_evidence": entry.get("weights_license_evidence"),
            "version": entry["version"],
            "source": entry.get("source_project"),
            "contract": self.contract,
            "input_size": self.size,
            "providers": self.session.get_providers(),
            "score_floor": floor,
            "nms_iou": nms_iou,
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "intra_op_threads": 4,
            "decode_revision": 2,
            "preprocessing": (
                "RGB resize, 0–1"
                if expected
                else "BGR 0–255, pad 114, "
                + ("centered" if self.contract.endswith("raw") else "top-left")
            ),
        }

    def predict(self, image: np.ndarray) -> list[dict]:
        height, width = image.shape[:2]
        if self.outputs:
            rgb = cv2.resize(image, self.size)[:, :, ::-1]
            tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
            logits, boxes = self.session.run(self.outputs, {self.input_name: tensor})
            boxes, scores, winners = decode_rtdetr(logits, boxes, width, height)
        elif self.contract == "yolox-coco-raw":
            tensor, transform = preprocess(image, self.size, pad_value=114, color="bgr")
            raw = self.session.run(None, {self.input_name: tensor})[0]
            boxes, scores, winners = decode_teacher(raw, self.contract, self.size, self.floor)
            boxes = transform.to_source(boxes)
        else:
            from ..training.yolox_adapter import preprocess_yolox

            tensor, scale = preprocess_yolox(image, self.size[::-1])
            raw = self.session.run(None, {self.input_name: tensor})[0]
            boxes, scores, winners = decode_teacher(raw, self.contract, self.size, self.floor)
            boxes = boxes / scale
        return vehicle_rows(boxes, scores, winners, width, height, self.floor, self.nms_iou)


def decode_rtdetr(
    logits: np.ndarray, boxes: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ONNX Community RT-DETRv2 normalized cxcywh and dense COCO indices."""
    if (
        logits.ndim != 3
        or logits.shape[0] != 1
        or logits.shape[2] != 80
        or boxes.shape != (1, logits.shape[1], 4)
    ):
        raise ValueError("Expected RT-DETRv2 logits (1, N, 80) and pred_boxes (1, N, 4)")
    coords = boxes[0]
    centers, half = coords[:, :2], coords[:, 2:] / 2
    xyxy = np.concatenate((centers - half, centers + half), axis=1) * [width, height, width, height]
    scores = 1 / (1 + np.exp(-np.clip(logits[0], -80, 80)))
    lookup = np.full(80, -1)
    lookup[list(COCO_INDICES)] = np.arange(4)
    return xyxy, scores[:, COCO_INDICES], lookup[scores.argmax(axis=1)]


def open_teachers(
    manifests: list[Path], names: list[str], provider: str, floor: float | None, nms_iou: float
) -> list[Teacher]:
    if not names or len(names) != len(set(names)):
        raise ValueError("Select one or more distinct teacher names")
    if not 0 < nms_iou < 1:
        raise ValueError("Use score and NMS thresholds between zero and one")
    entries = {}
    for manifest in manifests:
        for entry in read_json(manifest)["models"]:
            name = entry["name"]
            if name in entries:
                raise ValueError(f"Duplicate teacher name in model manifests: {name}")
            entries[name] = (manifest.resolve().parent.parent, entry)
    selected = []
    for name in names:
        if name not in entries:
            raise ValueError(f"Teacher {name} is missing from the model manifests")
        root, entry = entries[name]
        if entry["sha256"] not in EXISTING_DIAGNOSTIC_MODELS and (
            entry.get("license") not in {"Apache-2.0", "MIT", "BSD-3-Clause"}
            or not all(
                entry.get(key) for key in ("code_license_evidence", "weights_license_evidence")
            )
        ):
            raise ValueError(f"{name}: record code and checkpoint-specific license evidence")
        score = floor if floor is not None else entry.get("annotation_score_floor", 0.15)
        if type(score) not in (int, float) or not 0 < score < 1:
            raise ValueError(f"{name}: use a score threshold between zero and one")
        selected.append((root, entry, score))
    if len({entry["sha256"] for _, entry, _ in selected}) != len(selected):
        raise ValueError("Teacher agreement requires distinct model bytes")
    return [OnnxTeacher(root, entry, provider, score, nms_iou) for root, entry, score in selected]
