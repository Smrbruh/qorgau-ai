"""Run and export the private, diagnostic pilot annotation workflow."""

from __future__ import annotations

import argparse
import hashlib
import platform
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2

from ..vision.metrics import read_process_ram_mb
from .adapters import CLASS_IDS
from .annotation_privacy import PrivacyScreen, redact
from .annotation_rank import consensus, distance, rank_frames
from .annotation_teachers import Teacher, open_teachers
from .annotation_workspace import Workspace
from .data import _dhash
from .io import canonical, fingerprint, publish, read_json


def _write(workspace: Workspace, name: str, payload: object) -> None:
    publish(workspace.document(name), canonical(payload), replace=True)


def _metadata(workspace: Workspace, name: str, evidence: dict) -> dict:
    metadata = workspace.metadata(name)
    for key, value in evidence.get(metadata["source"], {}).items():
        if metadata[key] is not None and metadata[key] != value:
            raise ValueError(f"{name}: manifest {key} conflicts with matched publisher evidence")
        metadata[key] = value
    return metadata


def _predictions(
    workspace: Workspace, teacher: Teacher, image, digest: str
) -> tuple[list[dict], float | None]:
    key = fingerprint([digest, teacher.provenance])
    path = workspace.document(f"cache/{key}.json")
    if path.is_file():
        data = read_json(path)
        if data["key"] != key or data["payload_sha256"] != fingerprint(data["rows"]):
            raise ValueError(f"Invalid prediction cache entry {key}. Remove it and run again")
        return data["rows"], None
    started = perf_counter()
    rows = teacher.predict(image)
    elapsed_ms = (perf_counter() - started) * 1000
    entry = canonical({"key": key, "rows": rows, "payload_sha256": fingerprint(rows)})
    try:
        publish(path, entry)
    except FileExistsError:
        if path.read_bytes() != entry:
            raise ValueError(f"Inconsistent concurrent prediction cache entry {key}") from None
    return rows, elapsed_ms


def batch(workspace: Workspace, teachers: list[Teacher], *, redacted: bool = False) -> dict:
    """Write private candidate reports without changing any human review state."""
    screen = PrivacyScreen()
    started = perf_counter()
    evidence = workspace.source_evidence()
    candidates, privacy_queue = [], []
    measured: dict[str, list[float]] = {t.provenance["name"]: [] for t in teachers}
    cache_hits: Counter = Counter()
    status: Counter = Counter()
    for name, item in workspace.items.items():
        record = workspace.record(name)
        status["human_reviewed" if record["reviewed"] else record["privacy"]] += 1
        if record["privacy"] == "exclude" or record["reviewed"]:
            continue
        image = workspace.image(name)
        regions = screen.regions(image)
        digest = item["sha256"]
        privacy = {
            "file": name,
            "sha256": digest,
            "operator_status_at_run": record["privacy"],
            "regions": regions,
            "requires_human_review": record["privacy"] != "clear" or bool(regions),
        }
        if redacted and regions:
            ok, buffer = cv2.imencode(".png", redact(image, regions))
            if not ok:
                raise ValueError(f"{name}: cannot encode redacted derivative")
            encoded = buffer.tobytes()
            derivative = hashlib.sha256(encoded).hexdigest()
            path = workspace.document(f"redacted/{derivative}.png")
            try:
                publish(path, encoded)
            except FileExistsError:
                if path.read_bytes() != encoded:
                    raise ValueError(f"{name}: corrupt redacted derivative") from None
            privacy["derivative"] = {
                "file": f"redacted/{derivative}.png",
                "sha256": derivative,
                "original_sha256": digest,
                "method": "opaque-mask/padding-20pct/v1",
                "status": "unreviewed",
            }
        privacy_queue.append(privacy)
        predictions = {}
        for teacher in teachers:
            model = teacher.provenance["name"]
            predictions[model], elapsed = _predictions(workspace, teacher, image, digest)
            if elapsed is None:
                cache_hits[model] += 1
            else:
                measured[model].append(elapsed)
        boxes, duplicates = consensus(predictions)
        candidates.append(
            {
                "file": name,
                "sha256": digest,
                "ordinal": item["ordinal"],
                "width": image.shape[1],
                "height": image.shape[0],
                "metadata": _metadata(workspace, name, evidence),
                "role": item["role"],
                "dhash": _dhash(image),
                "predictions": predictions,
                "candidate_boxes": boxes,
                "box_duplicates": duplicates,
            }
        )
    queue, diverse = rank_frames(candidates)
    duplicate_pairs = [
        {
            "files": [a["file"], b["file"]],
            "exact": a["sha256"] == b["sha256"],
            "dhash_distance": distance(a, b),
        }
        for a, b in combinations(candidates, 2)
        if a["sha256"] == b["sha256"] or distance(a, b) <= 4
    ]
    privacy_queue.sort(
        key=lambda row: (not row["requires_human_review"], -len(row["regions"]), row["file"])
    )
    _write(
        workspace,
        "candidates.json",
        {
            "version": 1,
            "label_origin": "teacher_candidate",
            "teachers": [model.provenance for model in teachers],
            "frames": candidates,
        },
    )
    _write(
        workspace, "privacy-queue.json", {"detectors": screen.provenance, "frames": privacy_queue}
    )
    _write(
        workspace,
        "duplicates.json",
        {
            "image_pairs": duplicate_pairs,
            "box_pairs": {
                item["file"]: item["box_duplicates"]
                for item in candidates
                if item["box_duplicates"]
            },
        },
    )
    _write(
        workspace,
        "disagreement.json",
        {
            "uncertainty_order": [frame["file"] for frame in queue],
            "diversity_order": [frame["file"] for frame in diverse],
            "frames": [
                {
                    "file": row["file"],
                    "uncertainty": row["uncertainty"],
                    "unmatched_teacher_boxes": sum(
                        len(box["teachers"]) < len(teachers) for box in row["candidate_boxes"]
                    ),
                    "cross_class_conflicts": sum(
                        len(box["conflicts"]) for box in row["candidate_boxes"]
                    )
                    // 2,
                    "temporal_changes": row["temporal_changes"],
                }
                for row in queue
            ],
        },
    )
    counts = Counter(box["label"] for row in candidates for box in row["candidate_boxes"])
    pending = sum(row["requires_human_review"] for row in privacy_queue)
    report = {
        "eligible_candidates": len(candidates),
        "status_at_run": dict(status),
        "reserved_skipped": workspace.reserved_count,
        "regions_flagged": dict(
            Counter(region["kind"] for row in privacy_queue for region in row["regions"])
        ),
        "privacy_frames_to_review": pending,
        "empty_candidates": sum(not row["candidate_boxes"] for row in candidates),
        "candidate_class_distribution": {label: counts[label] for label in CLASS_IDS},
        "duplicate_pairs": len(duplicate_pairs),
        "workload_scenario": {
            "measured": False,
            "seconds_per_full_image_review": 30,
            "seconds_per_candidate_box": 5,
            "seconds_per_privacy_review": 15,
            "minutes": round((30 * len(candidates) + 5 * counts.total() + 15 * pending) / 60, 2),
        },
        "wall_seconds_after_teacher_load": round(perf_counter() - started, 3),
        "peak_process_working_set_mib": read_process_ram_mb(peak=True),
        "platform": platform.platform(),
        "teacher_latencies": {
            name: {
                "samples": len(samples),
                "cache_hits": cache_hits[name],
                "median_ms": round(statistics.median(samples), 3) if samples else None,
                "p95_ms": round(sorted(samples)[(95 * len(samples) + 99) // 100 - 1], 3)
                if samples
                else None,
            }
            for name, samples in measured.items()
        },
    }
    _write(workspace, "summary.json", report)
    return report


def approved_coco(workspace: Workspace, *, pseudo: bool) -> dict:
    evidence = workspace.source_evidence()
    candidate_path = workspace.document("candidates.json")
    candidates = (
        read_json(candidate_path) if pseudo and candidate_path.is_file() else {"frames": []}
    )
    by_file = {row["file"]: row for row in candidates["frames"]}
    screen_path = workspace.document("privacy-queue.json")
    screened = (
        {row["file"]: row for row in read_json(screen_path)["frames"]}
        if pseudo and screen_path.is_file()
        else {}
    )
    nontrain = {row["sha256"] for row in workspace.items.values() if row["role"] != "train"}
    images, annotations = [], []
    for name, entry in workspace.items.items():
        valid_roles = {"train"} if pseudo else {"validation", "validation-candidate"}
        if entry["role"] not in valid_roles:
            continue
        record = workspace.record(name)
        if record["privacy"] != "clear" or record["reviewed"] == pseudo:
            continue
        digest = entry["sha256"]
        image = workspace.image(name)
        height, width = image.shape[:2]
        if pseudo:
            row, privacy = by_file.get(name), screened.get(name)
            if (
                digest in nontrain
                or not row
                or row["sha256"] != digest
                or row["role"] != "train"
                or not privacy
                or privacy["sha256"] != digest
                or privacy["regions"]
                or record["boxes"]
            ):
                continue
            boxes = [
                {
                    "label": box["label"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": box["score"],
                    "teachers": box["teachers"],
                }
                for box in row["candidate_boxes"]
                if not box["conflicts"]
                for x1, y1, x2, y2 in [box["xyxy"]]
            ]
            if not boxes or len(boxes) != len(row["candidate_boxes"]):
                continue
            workspace.validate(name, {**record, "boxes": boxes})
        else:
            boxes = record["boxes"]
        index = len(images) + 1
        metadata = _metadata(workspace, name, evidence)
        images.append(
            {
                "file_name": name,
                "id": index,
                "sha256": digest,
                "width": width,
                "height": height,
                "privacy_review": "clear",
                "annotation_review": "unreviewed" if pseudo else "human_verified",
                "role": entry["role"],
                **metadata,
            }
        )
        for box in boxes:
            x, y, w, h = box["bbox"]
            w, h = min(w, width - x), min(h, height - y)
            extras = {"score": box["score"], "teachers": box["teachers"]} if pseudo else {}
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": index,
                    "category_id": CLASS_IDS[box["label"]],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                    **extras,
                }
            )
    return {
        "info": {
            "qorgau_annotation_version": 1,
            "label_origin": "training_pseudo" if pseudo else "human_verified",
            "purpose": "train" if pseudo else "development_diagnostic",
            "teachers": candidates.get("teachers", []) if pseudo else [],
        },
        "images": images,
        "annotations": annotations,
        "categories": [{"id": index, "name": label} for label, index in CLASS_IDS.items()],
    }


def export(workspace: Workspace) -> dict:
    summary = {}
    for name, pseudo in (("reviewed-only.coco.json", False), ("training-pseudo.coco.json", True)):
        coco = approved_coco(workspace, pseudo=pseudo)
        _write(workspace, name, coco)
        summary[name] = {"images": len(coco["images"]), "annotations": len(coco["annotations"])}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("batch")
    run.add_argument(
        "--manifest", type=Path, action="append", help="Override the default manifests"
    )
    run.add_argument("--teacher", action="append", required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--score-floor", type=float, help="Override the score floor for all teachers")
    run.add_argument("--nms-iou", type=float, default=0.65)
    run.add_argument("--redact", action="store_true")
    commands.add_parser("export")
    args = parser.parse_args()
    try:
        workspace = Workspace(args.workspace)
        if args.command == "batch":
            teachers = open_teachers(
                args.manifest
                or [Path("models/manifest.json"), Path("models/annotation-teachers.json")],
                args.teacher,
                args.device,
                args.score_floor,
                args.nms_iou,
            )
            result = batch(workspace, teachers, redacted=args.redact)
        else:
            result = export(workspace)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Annotation {args.command} failed: {exc}\n")
    print(canonical(result).decode().strip())


if __name__ == "__main__":
    main()
