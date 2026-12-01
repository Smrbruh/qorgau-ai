"""Diagnose exposed V1 clips and compare configurations on disjoint development scenes."""

import argparse
import configparser
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from evaluate_v1_svmot import episodes, inside, latency, pairs, ratios, stationary
from fetch_v1_1_svmot import WINDOWS
from fetch_v1_svmot import PROTOCOL, ROOT, private_root
from qorgau.config import load_config
from qorgau.contracts import (
    BoundingBox,
    Detection,
    FramePacket,
    TimestampOrigin,
    Track,
    TrackState,
    iou_matrix,
)
from qorgau.intelligence.context_experiment import ContextIntelligenceEngine
from qorgau.intelligence.engine import FrameObservations, ViolationEngine
from qorgau.intelligence.geometry import Point, PolygonZone
from qorgau.intelligence.policies import load_policy
from qorgau.vision.assignment import linear_sum_assignment
from qorgau.vision.detector import COCO80_CLASSES, DetectorError, create_detector, letterbox
from qorgau.vision.quality import QualityThresholds, assess_frame_quality, enhance_frame
from qorgau.vision.tracker import ByteTracker

ORACLE_CLASSES = ("bus", "car", "bus", "motorcycle", "truck", "truck", "car")
STAGES = ("predicted_bytetrack", "gt_boxes_bytetrack", "gt_boxes_identities")


def read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["member_sha256"].items():
        path = (folder / name).resolve()
        if (
            not path.is_relative_to(folder)
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("private member digest mismatch")
    return manifest


class Scene:
    def __init__(self, root, seq, count, extension=None):
        self.root, self.seq, self.count, self.extension = root, seq, count, extension
        folder = root / "data" / seq
        info = configparser.ConfigParser()
        info.read(folder / "seqinfo.ini", encoding="utf-8")
        meta = info["Sequence"]
        self.width, self.height = meta.getint("imwidth"), meta.getint("imheight")
        self.fps = meta.getint("framerate")
        if self.fps != 30 or meta.getint("seqlength") < count:
            raise ValueError(f"invalid sequence duration: {seq}")
        self.mask = cv2.imread(str(folder / "roi_mask.png"), cv2.IMREAD_GRAYSCALE)
        if self.mask is None or self.mask.shape != (self.height, self.width):
            raise ValueError(f"invalid ROI: {seq}")
        annotations = {
            x["frame_id"]: {o["object_id"]: o for o in x["objects"]}
            for x in json.loads((folder / "occlusion.json").read_text(encoding="utf-8"))
            if x["frame_id"] <= count
        }
        if set(annotations) != set(range(1, count + 1)):
            raise ValueError(f"incomplete annotation frame list: {seq}")
        self.rows, stopped = defaultdict(dict), defaultdict(list)
        self.audit = Counter()
        with (folder / "gt/gt.txt").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                frame, identity = map(int, row[:2])
                if not 1 <= frame <= count or row[6] != "1":
                    continue
                x, y, w, h = map(float, row[2:6])
                label = annotations[frame][identity]
                if label["bbox"] != [x, y, w, h] or type(label["stopped"]) is not bool:
                    raise ValueError(f"annotation join mismatch: {seq} frame {frame}")
                bbox = BoundingBox(x, y, x + w, y + h)
                self.audit["bbox_joins"] += 1
                if not inside(bbox, self.mask):
                    self.audit["gt_outside_roi"] += 1
                    continue
                if identity in self.rows[frame]:
                    raise ValueError("duplicate annotated identity")
                self.rows[frame][identity] = (
                    bbox.clip(self.width, self.height),
                    int(row[7]),
                    float(row[8]),
                    bool(label.get("occlusions")),
                )
                if label["stopped"]:
                    stopped[identity].append(frame)
        self.targets = episodes({i: sorted(ns) for i, ns in stopped.items()}, self.fps, count)

    def timestamp(self, n):
        return (n - 1) / self.fps

    def packets(self):
        for n in range(1, self.count + 1):
            folder = self.extension if self.extension is not None and n > 120 else self.root
            image = cv2.imread(str(folder / f"data/{self.seq}/img/{n:04}.jpg"))
            if image is None or image.shape[:2] != (self.height, self.width):
                raise ValueError(f"invalid frame: {self.seq}/{n}")
            yield FramePacket(
                n,
                self.seq,
                self.timestamp(n),
                time.monotonic(),
                image,
                n,
                TimestampOrigin.FRAME_INDEX_FALLBACK,
                session_id=self.seq,
            )


class Trace:
    def __init__(self, *args, **kwargs):
        self.trace = {}
        super().__init__(*args, **kwargs)

    def _decide_state(self, candidate, evidence, context, quality, gates):
        state = super()._decide_state(candidate, evidence, context, quality, gates)
        self.trace[candidate.track_id, candidate.last_observed_s] = (
            state.value,
            evidence.state.value,
            evidence.reason,
            evidence.features.span_s,
            evidence.observed_duration_s,
            context.state.value,
            context.reason,
            gates.failures,
            gates.passed,
            quality.observation_quality,
            quality.geometry_quality,
        )
        return state


class B4Trace(Trace, ViolationEngine):
    pass


class ExperimentalTrace(Trace, ContextIntelligenceEngine):
    pass


def score_frame(scene, rows, detections, floor, strata):
    truth = list(rows.values())
    boxes = [row[0] for row in truth]
    kept = [d for d in detections if d.confidence >= floor]
    hits = pairs(iou_matrix(boxes, [d.bbox for d in kept]), 0.5)
    matched_gt, matched_pred = map(set, zip(*hits, strict=True)) if hits else (set(), set())
    overlap = iou_matrix(boxes, [d.bbox for d in detections])
    for i, (box, cls, visibility, occluded) in enumerate(truth):
        size = (
            "small_<48"
            if box.height < 48
            else "medium_48_to_95"
            if box.height < 96
            else "large_96_plus"
        )
        horizontal = ("left", "middle", "right")[min(2, int((box.x1 + box.x2) * 1.5 / scene.width))]
        region = ("lower_" if box.y2 >= scene.height / 2 else "upper_") + horizontal
        visibility_bin = (
            "below_.5" if visibility < 0.5 else ".5_to_.89" if visibility < 0.9 else ".9_plus"
        )
        for name, group in (
            ("height", size),
            ("image_region", region),
            ("visibility", visibility_bin),
            ("explicit_occlusion", str(occluded)),
            ("gt_class_index", str(cls)),
        ):
            strata[name][group]["tp" if i in matched_gt else "fn"] += 1
        if i not in matched_gt:
            best = max(
                (d.confidence for j, d in enumerate(detections) if overlap[i, j] >= 0.5),
                default=0.0,
            )
            cause = (
                "no_IoU50_low_floor_post_NMS"
                if best == 0
                else "below_reporting_floor"
                if best < floor
                else "assignment_conflict"
            )
            strata["fn_attribution"][cause]["fn"] += 1
    for i, det in enumerate(kept):
        group = (
            "below_.50"
            if det.confidence < 0.5
            else ".50_to_.59"
            if det.confidence < 0.6
            else ".60_plus"
        )
        for name, value in (("prediction_score", group), ("prediction_class", det.class_name)):
            strata[name][value]["tp" if i in matched_pred else "fp"] += 1
    return (len(hits), len(kept) - len(hits), len(truth) - len(hits)), kept


def frame_records(scene, cfg, detector, oracle):
    strata = defaultdict(lambda: defaultdict(Counter))
    streams = {key: [] for key in STAGES if oracle or key == STAGES[0]}
    trackers = {key: ByteTracker(cfg.tracker, scene.seq) for key in streams if key != STAGES[2]}
    counts, elapsed, cpu = [], [], []
    det_support = defaultdict(dict)
    shifted_counts = np.zeros(3, dtype=int)
    first_seen, hits, quality_counts = {}, Counter(), Counter()
    options = QualityThresholds(
        **{k: getattr(cfg.quality, k) for k in vars(QualityThresholds()) if hasattr(cfg.quality, k)}
    )
    for packet in scene.packets():
        n, t = packet.frame_id, packet.timestamp_s
        rows = scene.rows[n]
        start = time.perf_counter()
        cpu_start = time.process_time()
        packet.quality = assess_frame_quality(packet.image, options)
        if cfg.quality.enhance_low_light:
            image, method = enhance_frame(
                packet.image,
                packet.quality,
                cfg.quality.enhancement_method,
                clip_limit=cfg.quality.clip_limit,
                gamma=cfg.quality.gamma,
            )
            if method:
                quality_counts["enhanced"] += 1
                packet.quality = replace(packet.quality, enhanced=True, enhancement_method=method)
                packet.image = image
        quality_counts[packet.quality.flag.value] += 1
        detections = detector.detect(packet)
        frame_tracks = {STAGES[0]: trackers[STAGES[0]].update(detections, packet)}
        elapsed.append((time.perf_counter() - start) * 1000)
        cpu.append((time.process_time() - cpu_start) * 1000)
        detections = [d for d in detections if inside(d.bbox, scene.mask)]
        score, kept = score_frame(scene, rows, detections, cfg.model.confidence_threshold, strata)
        counts.append(score)
        if oracle:
            ids, boxes = list(rows), [r[0] for r in rows.values()]
            for key, floor in (
                ("low", cfg.model.low_confidence_threshold),
                ("reported", cfg.model.confidence_threshold),
                ("spawn_score", cfg.tracker.new_track_thresh),
            ):
                matched = pairs(
                    iou_matrix(boxes, [d.bbox for d in detections if d.confidence >= floor]), 0.5
                )
                det_support[key][n] = {ids[i] for i, _ in matched}
            shifted = [
                BoundingBox(b.x1 - 1, b.y1 - 1, b.x2 - 1, b.y2 - 1).clip(scene.width, scene.height)
                for b in boxes
            ]
            tp = len(pairs(iou_matrix(shifted, [x.bbox for x in kept]), 0.5))
            shifted_counts += (tp, len(kept) - tp, len(boxes) - tp)
            gt_dets, gt_tracks = [], []
            for identity, (box, cls, _, _) in rows.items():
                name = ORACLE_CLASSES[cls]
                cid = COCO80_CLASSES.index(name)
                first_seen.setdefault(identity, t)
                hits[identity] += 1
                gt_dets.append(Detection(n, scene.seq, t, box, cid, name, 1.0))
                gt_tracks.append(
                    Track(
                        identity,
                        scene.seq,
                        n,
                        t,
                        box,
                        cid,
                        name,
                        1.0,
                        first_seen[identity],
                        t,
                        TrackState.CONFIRMED,
                        hits[identity],
                        hits[identity],
                        scene.seq,
                    )
                )
            frame_tracks[STAGES[1]] = trackers[STAGES[1]].update(gt_dets, packet)
            frame_tracks[STAGES[2]] = gt_tracks
        for key, tracks in frame_tracks.items():
            kept_tracks = tuple(track for track in tracks if inside(track.bbox, scene.mask))
            streams[key].append(
                FrameObservations(
                    scene.seq,
                    scene.seq,
                    n,
                    t,
                    scene.width,
                    scene.height,
                    kept_tracks,
                    packet.quality,
                )
            )
    summary = {
        "detection": ratios(*np.sum(counts, axis=0)),
        "detector_tracker_ms": latency(elapsed),
        "detector_tracker_process_cpu_ms": latency(cpu),
        "mean_process_cpu_ms_per_frame": float(np.mean(cpu)),
        "frame_quality": dict(quality_counts),
    }
    if oracle:
        summary.update(detection_strata=strata, minus_one_pixel=ratios(*shifted_counts))
    return streams, summary, det_support


def identity(scene, frames, direct=False):
    support = Counter()
    gt_count = track_count = 0
    gt_ids, track_ids, matches = set(), set(), {}
    for frame in frames:
        rows = scene.rows[frame.frame_id]
        ids, preds = list(rows), [t.track_id for t in frame.tracks]
        matrix = iou_matrix([r[0] for r in rows.values()], [t.bbox for t in frame.tracks])
        gt_ids.update(ids)
        track_ids.update(preds)
        gt_count += len(ids)
        track_count += len(preds)
        for i, j in zip(*np.where(matrix >= 0.5), strict=True):
            support[ids[i], preds[j]] += 1
        matches[frame.frame_id] = (
            {i: i for i in ids} if direct else {ids[i]: preds[j] for i, j in pairs(matrix, 0.5)}
        )
    a, b = sorted(gt_ids), sorted(track_ids)
    weights = np.array([[support[i, j] for j in b] for i in a])
    ii, jj = linear_sum_assignment(-weights)
    tp = int(weights[ii, jj].sum())
    return (
        ratios(tp, track_count - tp, gt_count - tp),
        matches,
        {i: i for i in gt_ids}
        if direct
        else {b[j]: a[i] for i, j in zip(ii, jj, strict=True) if weights[i, j]},
    )


def replay(scene, cfg, policy, frames):
    w, h = scene.width, scene.height
    zone = PolygonZone(
        "demo_roi",
        "Demonstration ROI",
        scene.seq,
        (Point(0, 0), Point(w, 0), Point(w, h), Point(0, h)),
        resolution=(w, h),
    )
    flags = {
        key: getattr(cfg.intelligence, key)
        for key in (
            "enable_context",
            "enable_quality_gates",
            "enable_occlusion_handling",
            "enable_spatial_hysteresis",
            "enable_robust_motion",
        )
    }
    engines = {
        "B4": B4Trace([zone], policy, **flags),
        "experimental": ExperimentalTrace(
            [zone],
            policy,
            context_mode="collective",
            gaps=flags["enable_occlusion_handling"],
            **flags,
        ),
    }
    for frame in frames:
        for engine in engines.values():
            engine.observe(frame)
    for engine in engines.values():
        engine.finalize("evaluation_window_end")
    return engines


def trace_summary(engine, tracks, span, scene, policy):
    rows = [
        engine.trace.get((track, scene.timestamp(n))) for track, n in zip(tracks, span, strict=True)
    ]
    rows = [r for r in rows if r is not None]
    result = {}
    for name, i in (
        ("decisions", 0),
        ("motion_states", 1),
        ("motion_reasons", 2),
        ("context_states", 5),
        ("context_reasons", 6),
    ):
        result[name] = dict(Counter(r[i] for r in rows))
    return {
        **result,
        "candidate_frames": len(rows),
        "warmup_short_frames": sum(r[3] + 1e-9 < 0.8 * policy.motion_window_s for r in rows),
        "max_observed_dwell_s": max((r[4] for r in rows), default=None),
        "gate_failure_frames": dict(Counter(f for r in rows for f in r[7])),
        "all_gates_passed": sum(r[8] for r in rows),
        "passed_without_event_state": sum(r[8] and r[0] != "POTENTIAL_EVENT" for r in rows),
        "passing_gate_non_event_states": dict(
            Counter(f"{r[0]} / {r[5]}" for r in rows if r[8] and r[0] != "POTENTIAL_EVENT")
        ),
        "lowest_quality": min((r[9] for r in rows), default=None),
        "lowest_geometry": min((r[10] for r in rows), default=None),
    }


def diagnose(scene, cfg, policy, detector):
    streams, metrics, det_support = frame_records(scene, cfg, detector, True)
    labels = ("gt_id", "start_s", "end_s", "left_censored", "right_censored")
    targets = [dict(zip(labels, item, strict=True), stages={}) for item in scene.targets]
    result = {"metrics": metrics, "audit": scene.audit, "stages": {}, "targets": targets}
    for stage, frames in streams.items():
        scores, by_frame, mapping = identity(scene, frames, stage == STAGES[2])
        engines = replay(scene, cfg, policy, frames)
        events = {
            key: stationary(e, scene.targets, mapping, scene.count / scene.fps)
            for key, e in engines.items()
        }
        result["stages"][stage] = {"identity": scores, "events": events}
        for target in targets:
            i, begin, end = (target[key] for key in labels[:3])
            span = range(round(begin * scene.fps) + 1, round(end * scene.fps) + 1)
            ids = [by_frame[n].get(i) for n in span]
            runs = [(item, len(list(run))) for item, run in groupby(ids) if item is not None]
            info = {
                "track_frames": sum(count for _, count in runs),
                "matched_track_ids": sorted({item for item, _ in runs}),
                "longest_same_id_run_frames": max((n for _, n in runs), default=0),
                "track_observation_runs": len(runs),
                "global_matched_track_id": next((p for p, g in mapping.items() if g == i), None),
            }
            if stage == STAGES[0]:
                info["frames_by_detection_floor"] = {
                    key: sum(i in entry[n] for n in span) for key, entry in det_support.items()
                }
            info["arms"] = {}
            for key, engine in engines.items():
                arm = trace_summary(engine, ids, span, scene, policy)
                arm["event_matched"] = not any(
                    x["gt_id"] == i and x["start_s"] == begin for x in events[key]["misses"]
                )
                info["arms"][key] = arm
            target["stages"][stage] = info
    digest = hashlib.sha256()
    for record in streams[STAGES[0]]:
        digest.update(json.dumps(asdict(record), sort_keys=True).encode() + b"\n")
    result["predicted_observations_sha256"] = digest.hexdigest()
    return result


class NormalizedSession:
    """Isolate tagged upstream tensor normalization on development data."""

    def __init__(self, session):
        self.session = session

    def run(self, output, inputs):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
        return self.session.run(
            output, {key: (value / 255 - mean) / std for key, value in inputs.items()}
        )


def development(root, protocol):
    variants = {
        "baseline_416": {},
        "requested_640": {"model": {"input_size": [640, 640]}},
        "confidence_025": {"model": {"confidence_threshold": 0.25}},
        "confidence_050": {"model": {"confidence_threshold": 0.50}},
        "roi_416": {"model": {"inference_roi": [0.15, 0.15, 0.70, 0.75]}},
        "conditional_clahe": {"quality": {"enhance_low_light": True}},
        "release_tag_normalization_only": {},
    }
    output = {}
    for name, options in variants.items():
        cfg = load_config(ROOT / protocol["config"], overrides=options)
        try:
            detector = create_detector(cfg.model)
        except DetectorError as exc:
            if name != "requested_640":
                raise
            output[name] = {"status": "BLOCKED", "reason": str(exc)}
            continue
        try:
            if name == "release_tag_normalization_only":
                detector._session = NormalizedSession(detector._session)
            cases = {}
            for seq, (_, role, _, count) in WINDOWS.items():
                if role == "train":
                    scene = Scene(root, seq, count)
                    frames, metrics, _ = frame_records(scene, cfg, detector, False)
                    metrics["identity"] = identity(scene, frames[STAGES[0]])[0]
                    cases[seq] = metrics
            output[name] = {"options": options, "scenes": cases}
        finally:
            detector.close()
    costs = {}
    for name, result in output.items():
        if "scenes" in result:
            scenes = list(result["scenes"].values())
            total = ratios(*[sum(s["detection"][k] for s in scenes) for k in ("tp", "fp", "fn")])
            costs[name] = (
                total["f1"],
                float(np.mean([s["detector_tracker_ms"]["p50"] for s in scenes])),
                float(np.mean([s["mean_process_cpu_ms_per_frame"] for s in scenes])),
            )
            result["aggregate"] = {
                "detection": total,
                "mean_scene_p50_ms": costs[name][1],
                "mean_process_cpu_ms_per_frame": costs[name][2],
            }
    for name, candidate in costs.items():
        for axis, label in ((1, "pareto_wall"), (2, "pareto_cpu")):
            output[name][label] = not any(
                values[0] >= candidate[0]
                and values[axis] <= candidate[axis]
                and (values[0] > candidate[0] or values[axis] < candidate[axis])
                for other, values in costs.items()
                if name != other
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_data", type=Path)
    parser.add_argument("additional_data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    base, extra = private_root(args.base_data), private_root(args.additional_data)
    manifests = {"v1": read_manifest(base)}
    if not args.base_only:
        manifests["additional"] = read_manifest(extra)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    cfg = load_config(ROOT / protocol["config"])
    policy = load_policy(ROOT / protocol["policy"])
    if (
        hashlib.sha256(cfg.model.resolved_path().read_bytes()).hexdigest()
        != protocol["model_sha256"]
    ):
        raise ValueError("model hash mismatch")
    _, transform = letterbox(np.zeros((1080, 1920, 3), np.uint8), (416, 416))
    original = np.array([[12.0, 33.0, 729.0, 515.0]])
    scaled = original * [transform.scale_x, transform.scale_y, transform.scale_x, transform.scale_y]
    error = float(abs(transform.to_source(scaled) - original).max())
    assert error < 1e-6
    result = {
        "archive_manifests": manifests,
        "round_trip_max_error_px": error,
        "diagnostic": {},
        "development": None,
        "longer_diagnostic": None,
    }
    detector = create_detector(cfg.model)
    try:
        for seq in protocol["evaluation"].values():
            print(f"Diagnosing {seq}", flush=True)
            result["diagnostic"][seq] = diagnose(Scene(base, seq, 120), cfg, policy, detector)
        if not args.base_only:
            print("Diagnosing 240 contiguous frames", flush=True)
            result["longer_diagnostic"] = diagnose(
                Scene(base, "seq_26_evening", 240, extra), cfg, policy, detector
            )
    finally:
        detector.close()
    if not args.base_only:
        print("Scoring development configurations", flush=True)
        result["development"] = development(extra, protocol)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
