"""Small P5.1 annotated box checks and optional CPU runtime comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from qorgau.config import PROJECT_ROOT, ModelConfig, load_config
from qorgau.contracts import BoundingBox, FramePacket, QualityFlag, TimestampOrigin
from qorgau.vision.detector import YOLOXOnnxDetector, create_detector, preprocess
from qorgau.vision.pipeline import VisionPipeline
from qorgau.vision.quality import assess_frame_quality, enhance_frame


def samples(path: Path, indices: set[int]):
    """Read selected frames in order, including immediate predecessors for flow."""
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        previous = None
        for index in range(max(indices) + 1):
            if not capture.grab():
                raise ValueError(f"{path} ended before frame {index}")
            if index not in indices and index + 1 not in indices:
                continue
            ok, image = capture.retrieve()
            if not ok or fps <= 0:
                raise ValueError(f"could not decode a timestamped frame {index} from {path}")
            if index in indices:
                yield index, index / fps, image, previous
            previous = image
    finally:
        capture.release()


def score(detections, window, targets: list[BoundingBox], min_height: float):
    x1, y1, x2, y2 = window
    hits = false_positives = 0
    unmatched = list(targets)
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        bbox = detection.bbox
        x = (bbox.x1 + bbox.x2) / 2
        y = (bbox.y1 + bbox.y2) / 2
        if bbox.height < min_height or not (x1 <= x < x2 and y1 <= y < y2):
            continue
        best = max(unmatched, key=bbox.iou, default=None)
        if best is not None and bbox.iou(best) >= 0.5:
            hits += 1
            unmatched.remove(best)
        else:
            false_positives += 1
    return hits, false_positives, len(unmatched)


def estimate_motion(previous: np.ndarray, current: np.ndarray):
    """Fit a partial affine map using background features in the upper 40%."""
    height, width = current.shape[:2]
    shape = (min(800, width), round(height * min(800, width) / width))
    before, after = (
        cv2.cvtColor(cv2.resize(image, shape, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for image in (previous, current)
    )
    mask = np.zeros_like(before)
    mask[: round(shape[1] * 0.4)] = 255
    points = cv2.goodFeaturesToTrack(before, 200, 0.01, 8, mask=mask)
    if points is None:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    if tracked is None or status is None:
        return None
    valid = status.ravel().astype(bool)
    if np.count_nonzero(valid) < 20:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(
        points[valid], tracked[valid], method=cv2.RANSAC, ransacReprojThreshold=2
    )
    if transform is None or inliers.mean() < 0.65 or inliers.sum() < 20:
        return None
    center = np.array(shape) / 2
    return {
        "center_shift_px": round(float(np.linalg.norm(transform @ [*center, 1] - center)), 2),
        "analysis_width": shape[0],
        "inliers": int(inliers.sum()),
        "inlier_fraction": round(float(inliers.mean()), 3),
    }


def frame_trials(path: Path, annotations: dict, night: bool, model, roi_model, backend_inputs):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != annotations["sha256"]:
            raise ValueError(f"{path} does not match the annotated input")
    variants = (
        ("plain", "gamma", "clahe", "auto", "highlight_shoulder") if night else ("plain", "roi")
    )
    predictions = {variant: {"counts": [], "elapsed": []} for variant in variants}
    conditions = {}
    shoulder = (np.minimum(np.arange(256), 96) + np.maximum(np.arange(256) - 96, 0) * 0.55).astype(
        np.uint8
    )
    labelled = {int(index): boxes for index, boxes in annotations["frames"].items()}
    for index, timestamp, image, previous in samples(path, set(labelled)):
        quality = assess_frame_quality(image)
        sx, sy = (
            image.shape[1] / annotations["canvas"][0],
            image.shape[0] / annotations["canvas"][1],
        )
        scale = np.array([sx, sy, sx, sy])
        window, targets = labelled[index]
        actual_targets = [BoundingBox.from_xyxy(*(scale * target)) for target in targets]
        for variant in variants:
            start = time.perf_counter()
            enhanced = image
            if variant in {"gamma", "clahe", "auto"}:
                enhanced, _ = enhance_frame(image, quality, variant)
            if variant == "highlight_shoulder":
                enhanced = cv2.LUT(image, shoulder)
            packet = FramePacket(
                index,
                path.name,
                timestamp,
                start,
                enhanced,
                index,
                TimestampOrigin.FRAME_INDEX_FALLBACK,
            )
            detector = roi_model if variant == "roi" else model
            detections = [item for item in detector.detect(packet) if item.confidence >= 0.35]
            predictions[variant]["elapsed"].append((time.perf_counter() - start) * 1000)
            predictions[variant]["counts"].append(
                score(detections, scale * window, actual_targets, annotations["min_height"] * sy)
            )
        if not night:
            backend_inputs.append(preprocess(image, model.input_size)[0])
        conditions[index] = {
            "flag": quality.flag.value,
            "saturated_ratio": round(quality.saturated_ratio, 5),
            "motion": estimate_motion(previous, image),
        }
    return {
        "frames": conditions,
        "variants": {
            key: {
                "tp_fp_fn": np.sum(run["counts"], axis=0).tolist(),
                "first_three_tp_fp_fn": np.sum(run["counts"][:3], axis=0).tolist(),
                "median_detector_and_enhancement_ms": round(float(np.median(run["elapsed"])), 2),
            }
            for key, run in predictions.items()
        },
    }


def compare_backends(model: YOLOXOnnxDetector, tensors: list[np.ndarray]):
    import openvino as ov

    compiled = ov.Core().compile_model(
        str(ModelConfig().resolved_path()),
        "CPU",
        {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": 4,
            "INFERENCE_PRECISION_HINT": "f32",
        },
    )
    request = compiled.create_infer_request()
    ort_input = model.session.get_inputs()[0].name
    latencies: dict[str, list[float]] = {"ort": [], "openvino": []}
    errors = []
    for trial in range(6):
        variants = ("ort", "openvino") if trial % 2 == 0 else ("openvino", "ort")
        for tensor in tensors:
            output = {}
            for variant in variants:
                # Give the preceding runtime's worker pool time to go idle.
                time.sleep(0.05)
                started = time.perf_counter()
                if variant == "ort":
                    value = model.session.run(None, {ort_input: tensor})[0]
                else:
                    value = request.infer({0: tensor})[compiled.output(0)]
                if trial:
                    latencies[variant].append((time.perf_counter() - started) * 1000)
                output[variant] = value
            errors.append(float(np.max(np.abs(output["ort"] - output["openvino"]))))
    return {
        "openvino_version": ov.__version__,
        "max_raw_absolute_difference": max(errors),
        "inference": {
            name: {
                "n": len(values),
                "p50_ms": round(float(np.median(values)), 2),
                "p95_ms": round(float(np.percentile(values, 95)), 2),
            }
            for name, values in latencies.items()
        },
    }


def compare_sampling(clip: Path, zones: Path):
    """Compare three policies on the same first 240 source frames."""
    return {
        policy: sampling_trial(clip, zones, policy)
        for policy in ("every_frame", "fixed_skip_one", "adaptive_skip_one")
    }


def sampling_trial(clip: Path, zones: Path, policy: str):
    with tempfile.TemporaryDirectory() as temp:
        config = load_config(
            overrides={
                "pipeline": {
                    "sample_interval": 1 if policy == "every_frame" else 2,
                    "zones_path": str(zones.resolve()),
                    "tracks_output": str(Path(temp) / "tracks.jsonl"),
                },
                "intelligence": {"policy_path": str(PROJECT_ROOT / "configs/demo_policy.yaml")},
            }
        )
        pipeline = VisionPipeline.from_config(config, str(clip.resolve()))
        source = pipeline._source
        engine = pipeline._engine
        read, skip = source.read, source.skip

        def limited_read():
            return read() if source.frame_index < 240 else None

        def choose_skip(count: int) -> int:
            quality = pipeline.last_quality
            if policy == "adaptive_skip_one" and (
                quality is None or quality.flag is not QualityFlag.NORMAL or engine.candidates
            ):
                return 0
            return skip(min(count, 240 - source.frame_index))

        source.read, source.skip = limited_read, choose_skip
        try:
            assert engine is not None
            result = pipeline.run()
            if result.zone_count == 0:
                raise ValueError("zones.yaml source must match the absolute parking clip path")
            events = [
                {"start_s": round(event.start_s, 4), "lifecycle": event.lifecycle_status.value}
                for event in engine.events.values()
            ]
        finally:
            pipeline.close()
        with result.timeline_output.open(encoding="utf-8") as timeline:
            timestamps = [json.loads(line)["video_time_s"] for line in timeline]
        deltas = np.diff(timestamps)
        return {
            "processed": result.frames_processed,
            "skipped": result.metrics.frames_skipped,
            "observations": result.observations_written,
            "events": events,
            "max_video_gap_s": round(float(max(deltas)), 4),
            "strictly_increasing_video_time": bool(np.all(deltas > 0)),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--night", type=Path, required=True)
    parser.add_argument("--day", type=Path, required=True)
    parser.add_argument(
        "--openvino", action="store_true", help="test-only optional OpenVINO import"
    )
    parser.add_argument("--parking", type=Path, help="P5 parking clip for sampling checks")
    parser.add_argument("--zones", type=Path, help="zones.yaml from a P5 parking clip run")
    args = parser.parse_args()
    if bool(args.parking) != bool(args.zones):
        parser.error("--parking and --zones are required together")
    annotations = json.loads(
        Path(__file__).with_name("p51_annotations.json").read_text(encoding="utf-8")
    )
    model = create_detector(ModelConfig(num_threads=4))
    roi_model = create_detector(ModelConfig(num_threads=4, inference_roi=(0.30, 0.27, 0.45, 0.21)))
    model.warmup()
    roi_model.warmup()
    tensors: list[np.ndarray] = []
    output = {
        case: frame_trials(
            getattr(args, case), annotations[case], case == "night", model, roi_model, tensors
        )
        for case in ("night", "day")
    }
    if args.openvino:
        roi_model.close()
        output["backends"] = compare_backends(model, tensors)
    if args.parking:
        output["sampling"] = compare_sampling(args.parking, args.zones)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
