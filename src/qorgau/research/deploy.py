"""Validation-bound export, parity, CPU profiling and locked test evaluation."""

from __future__ import annotations

import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qorgau.models import entry_by_name
from qorgau.research.data import load_partition, pixels
from qorgau.research.evaluation import detection_report
from qorgau.research.experiment import (
    Experiment,
    build_model,
    decoded_rows,
    prediction_rows,
    selected_rows,
)
from qorgau.research.io import (
    canonical,
    fingerprint,
    local_file,
    publish,
    read_json,
    require_digest,
    sha256,
)
from qorgau.training.yolox_adapter import RUNTIME_COCO_IDS, VEHICLE_CLASSES, preprocess_yolox
from qorgau.vision.detector import decode_yolox_output, preprocess
from qorgau.vision.metrics import hardware_info, read_process_ram_mb


def _session(path: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def evaluate_baseline(
    spec: dict, models_root: Path, lock: Path, digest: str, root: Path, draws: int, seed: int
) -> dict:
    """Evaluate known historical ONNX models on the common development validation."""
    if spec.get("version") != 1 or not spec.get("models"):
        raise ValueError("Use a version 1 baseline evaluation matrix")
    payload = load_partition(lock, digest, "validation")
    result = {}
    for name in spec["models"]:
        entry = entry_by_name(name, models_root / "models" / "manifest.json")
        path = local_file(models_root, entry.file)
        require_digest(path, entry.sha256)
        session = _session(path, spec["threads"])
        input_name = session.get_inputs()[0].name
        if entry.class_mapping == "coco80-yolox":
            predictions = []
            for row in payload["images"]:
                image, _ = pixels(local_file(root, row["file_name"]), row["sha256"])
                tensor, transform = preprocess(image, entry.input_size, color="rgb")
                raw = session.run(None, {input_name: tensor})[0]
                boxes, scores = decode_yolox_output(raw, entry.input_size)
                predictions.extend(
                    prediction_rows(
                        transform.to_source(boxes),
                        scores[:, RUNTIME_COCO_IDS],
                        row["id"],
                        spec["nms_iou"],
                    )
                )
        elif (
            entry.class_mapping == "qorgau4-decoded" and entry.input_size[0] == entry.input_size[1]
        ):
            predictions = []
            for row, tensor, scale in selected_rows(payload, root, entry.input_size[0]):
                raw = session.run(None, {input_name: tensor})[0]
                predictions.extend(decoded_rows(raw, row, scale, spec["nms_iou"]))
        else:
            raise ValueError(f"Unsupported E0 inference contract: {entry.class_mapping}")
        result[name] = {
            **detection_report(payload, predictions, spec["operating_score"], draws, seed),
            "onnx_sha256": entry.sha256,
            "input_size": entry.input_size,
        }
    return {
        "validation_manifest_sha256": sha256(lock.with_name("validation.json")),
        "dataset_lock_sha256": digest,
        "evaluation_spec_sha256": fingerprint(spec),
        "synthetic": payload["info"]["synthetic"],
        "validation_images": len(payload["images"]),
        "nms_iou": spec["nms_iou"],
        "onnxruntime_version": version("onnxruntime"),
        "pycocotools_version": version("pycocotools"),
        "models": result,
    }


def _parity(model, session, validation: dict, root: Path, config: Experiment, samples: int) -> dict:
    import torch

    ordered = sorted(
        validation["images"],
        key=lambda row: (row["width"] == row["height"], row["group"], row["id"]),
    )
    # Choose one sample per group before repeating a group.
    representatives = {}
    for row in ordered:
        representatives.setdefault(row["group"], row)
    rows = (
        list(representatives.values())
        + [row for row in ordered if row != representatives[row["group"]]]
    )[:samples]
    observed = []
    with torch.inference_mode():
        for row, tensor, scale in selected_rows({"images": rows}, root, config.size):
            reference = model(torch.from_numpy(tensor)).numpy()
            actual = session.run(["output"], {"images": tensor})[0]
            if reference.shape != actual.shape or reference.ndim != 3 or reference.shape[2] != 9:
                raise ValueError("ONNX export shape differs from the [1, N, 9] PyTorch contract")
            delta = np.abs(reference - actual)
            ref_boxes = decoded_rows(reference, row, scale, config.nms_iou)
            ort_boxes = decoded_rows(actual, row, scale, config.nms_iou)
            ref_boxes = [box for box in ref_boxes if box["score"] >= config.operating_score]
            ort_boxes = [box for box in ort_boxes if box["score"] >= config.operating_score]
            outputs_match = len(ref_boxes) == len(ort_boxes) and all(
                left["category_id"] == right["category_id"]
                and abs(left["score"] - right["score"]) <= 1e-4
                and np.allclose(left["bbox"], right["bbox"], atol=0.25, rtol=0)
                for left, right in zip(ref_boxes, ort_boxes, strict=True)
            )
            observed.append(
                {
                    "image_sha256": row["sha256"],
                    "shape": list(actual.shape),
                    "max_input_pixel_delta": float(delta[:, :, :4].max()),
                    "max_probability_delta": float(delta[:, :, 4:].max()),
                    "operating_detections_pytorch": len(ref_boxes),
                    "operating_detections_onnx": len(ort_boxes),
                    "passed": bool(
                        np.isfinite(delta).all()
                        and delta[:, :, :4].max() <= 0.1
                        and delta[:, :, 4:].max() <= 1e-4
                        and outputs_match
                    ),
                }
            )
    return {
        "samples": observed,
        "passed": bool(observed) and all(row["passed"] for row in observed),
    }


def _export_graph(model, config: Experiment, graph: Path) -> None:
    import onnx
    import torch

    model.head.decode_in_inference = True
    torch.set_num_threads(config.threads)
    torch.onnx.export(
        model,
        torch.zeros(1, 3, config.size, config.size),
        str(graph),
        opset_version=17,
        input_names=["images"],
        output_names=["output"],
    )
    onnx.checker.check_model(str(graph))


def export_engineering(checkpoint: Path, lock: Path, upstream: Path, output: Path) -> dict:
    """Export the latest complete engineering epoch with generated tensor parity."""
    import torch

    digest = sha256(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Experiment(**state["identity"]["config"])
    if config.mode != "engineering" or not state["history"] or sha256(checkpoint) != digest:
        raise ValueError("Engineering export requires a stable checkpoint with a completed epoch")
    payload = load_partition(lock, config.dataset_lock_sha256, "train", engineering=True)
    model = build_model(config.architecture, upstream).eval()
    model.load_state_dict(state["ema"] if state["ema"] is not None else state["model"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        graph = Path(tmp) / "detector.onnx"
        _export_graph(model, config, graph)
        tensor = (
            np.random.default_rng(0)
            .uniform(0, 255, (1, 3, config.size, config.size))
            .astype(np.float32)
        )
        with torch.inference_mode():
            reference = model(torch.from_numpy(tensor)).numpy()
        observed = _session(graph, config.threads).run(["output"], {"images": tensor})[0]
        if observed.shape != reference.shape or observed.ndim != 3 or observed.shape[2] != 9:
            raise ValueError("Engineering ONNX shape differs from the [1, N, 9] PyTorch contract")
        delta = np.abs(observed - reference)
        coords, scores = float(delta[:, :, :4].max()), float(delta[:, :, 4:].max())
        if not np.isfinite(delta).all() or coords > 0.1 or scores > 1e-4:
            raise ValueError("Engineering ONNX failed generated-input numerical parity")
        report = {
            "version": 1,
            "mode": "engineering",
            "eligible_for_evaluation": False,
            "synthetic_training_data": payload["info"]["synthetic"],
            "epoch": len(state["history"]),
            "checkpoint_sha256": digest,
            "onnx_sha256": sha256(graph),
            "onnx_bytes": graph.stat().st_size,
            "generated_input_parity": {
                "max_input_pixel_delta": coords,
                "max_probability_delta": scores,
            },
        }
        publish(output / "detector.onnx", graph.read_bytes(), replace=True)
        publish(output / "engineering-export.json", canonical(report), replace=True)
    return report


def export(
    checkpoint: Path, lock: Path, root: Path, upstream: Path, output: Path, samples: int
) -> dict:
    import torch

    if samples < 1:
        raise ValueError("Export requires at least one validation image for parity")
    checkpoint_digest = sha256(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = Experiment(**state["identity"]["config"])
    if config.mode != "scientific":
        raise ValueError("Use export-engineering for training-only checkpoints")
    validation = load_partition(lock, config.dataset_lock_sha256, "validation")
    if state["best"] is None or sha256(checkpoint) != checkpoint_digest:
        raise ValueError("Export requires a stable checkpoint with a selected validation epoch")
    model = build_model(config.architecture, upstream).eval()
    model.load_state_dict(state["best"])
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as tmp:
        graph = Path(tmp) / "detector.onnx"
        _export_graph(model, config, graph)
        parity = _parity(model, _session(graph, config.threads), validation, root, config, samples)
        report = {
            "version": 1,
            "synthetic": validation["info"]["synthetic"],
            "config": state["identity"]["config"],
            "validation_checkpoint_epoch": state["best_epoch"],
            "checkpoint_sha256": checkpoint_digest,
            "onnx_sha256": sha256(graph),
            "onnx_bytes": graph.stat().st_size,
            "opset": 17,
            "onnxruntime_version": version("onnxruntime"),
            "torch_version": str(torch.__version__),
            "classes": list(VEHICLE_CLASSES),
            "preprocess": "BGR 0–255 top-left letterbox with pad 114",
            "output": "decoded cxcywh, objectness, conditional class probabilities",
            "parity": parity,
        }
        publish(output / "export.json", canonical(report))
        if not parity["passed"]:
            raise ValueError(
                f"Parity failed. Inspect {output / 'export.json'} before exporting again."
            )
        publish(output / "detector.onnx", graph.read_bytes())
    return report


def _load_export(directory: Path) -> tuple[dict, Experiment, Path]:
    report = read_json(directory / "export.json")
    model = directory / "detector.onnx"
    require_digest(model, report["onnx_sha256"])
    if report.get("version") != 1 or not report["parity"]["passed"]:
        raise ValueError("Evaluation requires a passed V3 export receipt")
    config = Experiment(**report["config"])
    if config.mode != "scientific":
        raise ValueError("Evaluation requires a scientific export")
    return report, config, model


def seal(directory: Path, lock: Path, recipe: str, output: Path) -> dict:
    report, config, _ = _load_export(directory)
    require_digest(lock, config.dataset_lock_sha256)
    dataset = read_json(lock)
    if "test" not in dataset["partitions"] or not recipe.strip():
        raise ValueError("Seal requires a reserved test partition and a selection rationale")
    receipt = {
        "version": 1,
        "lock_sha256": config.dataset_lock_sha256,
        "export_sha256": sha256(directory / "export.json"),
        "model_sha256": report["onnx_sha256"],
        "selection_rationale": recipe,
        "nms_iou": config.nms_iou,
        "score": config.operating_score,
    }
    publish(output, canonical(receipt))
    return receipt


def evaluate(
    directory: Path,
    lock: Path,
    root: Path,
    role: str,
    output: Path,
    *,
    selection: Path | None = None,
    draws: int = 1000,
    seed: int = 20261205,
) -> dict:
    report, config, model = _load_export(directory)
    if role not in {"validation", "test"} or (role == "test" and selection is None):
        raise ValueError("Evaluate validation directly. Test requires a sealed selection receipt.")
    if role == "test":
        actual = read_json(selection)
        expected = {
            "version": 1,
            "lock_sha256": config.dataset_lock_sha256,
            "export_sha256": sha256(directory / "export.json"),
            "model_sha256": report["onnx_sha256"],
            "nms_iou": config.nms_iou,
            "score": config.operating_score,
        }
        if any(actual.get(key) != value for key, value in expected.items()) or not actual.get(
            "selection_rationale"
        ):
            raise ValueError(
                "Selection receipt does not bind this model and frozen evaluation parameters"
            )
    if output.exists():
        raise FileExistsError(f"Evaluation receipt already exists: {output}")
    payload = load_partition(lock, config.dataset_lock_sha256, role)
    session = _session(model, config.threads)
    predictions = []
    for row, tensor, scale in selected_rows(payload, root, config.size):
        predictions.extend(
            decoded_rows(session.run(["output"], {"images": tensor})[0], row, scale, config.nms_iou)
        )
    result = detection_report(payload, predictions, config.operating_score, draws, seed)
    result.update(
        {
            "onnx_sha256": report["onnx_sha256"],
            "dataset_lock_sha256": config.dataset_lock_sha256,
            "selection_sha256": sha256(selection) if role == "test" else None,
        }
    )
    publish(output, canonical(result))
    return result


def benchmark(directory: Path, lock: Path, root: Path, warmup: int, limit: int) -> dict:
    if warmup < 1 or limit < 1:
        raise ValueError("CPU benchmark requires positive warmup and image limits")
    report, config, model = _load_export(directory)
    payload = load_partition(lock, config.dataset_lock_sha256, "validation")
    session = _session(model, config.threads)
    rows = payload["images"][:limit]

    def detect(row: dict, image: np.ndarray) -> None:
        tensor, scale = preprocess_yolox(image, (config.size, config.size))
        decoded_rows(session.run(["output"], {"images": tensor})[0], row, scale, config.nms_iou)

    first, _ = pixels(local_file(root, rows[0]["file_name"]), rows[0]["sha256"])
    for _ in range(warmup):
        detect(rows[0], first)
    latencies = []
    for row in rows:
        image, _ = pixels(local_file(root, row["file_name"]), row["sha256"])
        start = time.perf_counter()
        detect(row, image)
        latencies.append(time.perf_counter() - start)
    return {
        "synthetic": payload["info"]["synthetic"],
        "scope": "preprocess + CPU ONNX + NMS",
        "hardware": hardware_info(),
        "onnxruntime_version": version("onnxruntime"),
        "threads": config.threads,
        "warmup": warmup,
        "images": len(rows),
        "image_sha256": [row["sha256"] for row in rows],
        "onnx_sha256": report["onnx_sha256"],
        "model_bytes": model.stat().st_size,
        "fps": len(rows) / sum(latencies),
        "peak_process_rss_mib": read_process_ram_mb(peak=True),
        "latency_ms": {f"p{p}": float(np.percentile(latencies, p) * 1000) for p in (50, 95, 99)},
    }
