"""Research-only detector adapters. The production registry is unchanged."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from diagnose_v1_1 import NormalizedSession
from fetch_v1_svmot import ROOT
from qorgau.contracts import BoundingBox, Detection
from qorgau.models import entry_by_name
from qorgau.vision.detector import (
    COCO80_CLASSES,
    YOLOXOnnxDetector,
    letterbox,
    multiclass_nms,
    preprocess,
)

MODELS = json.loads((ROOT / "reports/v1_2-models.json").read_text(encoding="utf-8"))
CLASSES = (2, 3, 5, 7)


class OpenVINOSession:
    def __init__(self, path):
        import openvino as ov

        self.compiled = ov.Core().compile_model(
            str(path),
            "CPU",
            {
                "INFERENCE_NUM_THREADS": 4,
                "PERFORMANCE_HINT": "LATENCY",
                "INFERENCE_PRECISION_HINT": "f32",
            },
        )
        self.inputs, self.outputs = (
            [SimpleNamespace(name=str(i), shape=list(port.shape)) for i, port in enumerate(ports)]
            for ports in (self.compiled.inputs, self.compiled.outputs)
        )

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_providers(self):
        return ["OpenVINO CPU (FP32 hint)"]

    def run(self, _names, inputs):
        outputs = self.compiled({int(k): v for k, v in inputs.items()})
        return [outputs[port] for port in self.compiled.outputs]


def session(path, backend):
    if backend == "openvino":
        return OpenVINOSession(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class OtherDetector:
    """Independently decoded NanoDet or YOLOv10 publisher export."""

    def __init__(self, runtime, spec):
        self.runtime, self.spec = runtime, spec
        n = spec["size"]
        if runtime.get_inputs()[0].shape != [1, 3, n, n]:
            raise ValueError("unexpected static input shape")
        self.names = [port.name for port in runtime.get_outputs()]
        self.anchors = []
        if spec["family"] == "nanodet":
            shape = [port.shape for port in runtime.get_outputs()]
            counts = [(n // stride) ** 2 for stride in (8, 16, 32)]
            if shape != [[1, c, width] for width in (80, 32) for c in counts]:
                raise ValueError("unexpected NanoDet head contract")
            for stride in (8, 16, 32):
                xy = np.stack(np.meshgrid(np.arange(n // stride), np.arange(n // stride)), axis=-1)
                self.anchors.append((stride, xy.reshape(-1, 2) * stride + 0.5 * (stride - 1)))
        elif [port.shape for port in runtime.get_outputs()] != [[1, 300, 6]]:
            raise ValueError("unexpected YOLOv10 head contract")

    def detect(self, frame):
        n = self.spec["size"]
        if self.spec["family"] == "yolov10":
            tensor, transform = preprocess(frame.image, (n, n), center=True)
            output = self.runtime.run(
                self.names, {self.runtime.get_inputs()[0].name: tensor / 255}
            )[0][0]
            boxes, scores, labels = output[:, :4], output[:, 4], output[:, 5].astype(int)
        else:
            image, transform = letterbox(frame.image, (n, n), pad_value=0, center=True)
            values = (image.astype(np.float32) - [103.53, 116.28, 123.675]) / [
                57.375,
                57.12,
                58.395,
            ]
            tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None], dtype=np.float32)
            outputs = self.runtime.run(self.names, {self.runtime.get_inputs()[0].name: tensor})
            heads, regions, groups, ratings = outputs[:3], outputs[3:], [], []
            for cls, reg, (stride, anchors) in zip(heads, regions, self.anchors, strict=True):
                scores_level = cls[0].max(axis=1)
                labels_level = cls[0].argmax(axis=1)
                selected = (scores_level >= 0.10) & np.isin(labels_level, CLASSES)
                side = reg[0][selected].reshape(-1, 4, 8)
                prob = np.exp(side - side.max(axis=2, keepdims=True))
                distance = (prob @ np.arange(8)) / prob.sum(axis=2) * stride
                xy = anchors[selected]
                groups.append(np.column_stack((xy - distance[:, :2], xy + distance[:, 2:])))
                ratings.append(np.column_stack((scores_level[selected], labels_level[selected])))
            boxes = np.concatenate(groups)
            scores, labels = np.concatenate(ratings).T
        valid = (scores >= 0.10) & np.isin(labels, CLASSES) & np.isfinite(boxes).all(axis=1)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid].astype(int)
        keep = (
            range(len(scores))
            if self.spec["family"] == "yolov10"
            else [index for index, _, _ in multiclass_nms(boxes, labels, scores, 0.6)]
        )
        restored = transform.to_source(boxes)
        observations = []
        for i in keep:
            box = BoundingBox.from_xyxy(*restored[i]).clip(frame.width, frame.height)
            if box.is_valid(min_size=2):
                observations.append(
                    Detection(
                        frame.frame_id,
                        frame.source_id,
                        frame.timestamp_s,
                        box,
                        int(labels[i]),
                        COCO80_CLASSES[labels[i]],
                        float(scores[i]),
                    )
                )
        return observations

    def close(self):
        self.runtime = None


def build(name, root, cfg, backend, normalize=False):
    spec = MODELS[name]
    path = cfg.model.resolved_path() if name == "nano" else root / spec["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"model digest mismatch: {name}")
    runtime = session(path, backend)
    if spec["family"] == "yolox":
        model = replace(cfg.model, input_size=(spec["size"], spec["size"]))
        entry = replace(entry_by_name(cfg.model.name), input_size=model.input_size)
        detector = YOLOXOnnxDetector(model, entry, session=runtime, weights_path=path)
        if normalize:
            detector._session = NormalizedSession(detector._session)
        return detector
    return OtherDetector(runtime, spec)
