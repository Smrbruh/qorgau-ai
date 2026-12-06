"""Prepare frozen COCO partitions with content and provenance checks."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from qorgau.research.adapters import CLASS_IDS, COCO_DATASETS, RawImage, adapt
from qorgau.research.io import (
    canonical,
    fingerprint,
    local_file,
    publish,
    read_json,
    require_digest,
    sha256,
)
from qorgau.training.metrics import size_bucket

ROLES = ("train", "validation", "test")
DATASETS = COCO_DATASETS | {"ua-detrac", "visdrone-det"}
POLICY = "qorgau-v3-data-v2"
ENGINEERING_POLICY = "qorgau-v3-training-only-v1"
READABLE_POLICIES = {"qorgau-v3-data-v1", POLICY}


def pixels(path: Path, digest: str | None = None) -> tuple[np.ndarray, str]:
    content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if digest is not None and digest != actual:
        raise ValueError(f"Image SHA-256 changed: {path}. Restore the frozen bytes.")
    image = cv2.imdecode(
        np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise ValueError(f"Image cannot be decoded: {path}")
    return image, actual


def _dhash(image: np.ndarray) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumbnail = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = thumbnail[:, 1:] > thumbnail[:, :-1]
    return np.packbits(bits).tobytes().hex()


def _annotation(raw: RawImage, width: int, height: int, stats: Counter) -> list[dict]:
    rows = []
    seen = set()
    for box in raw.boxes:
        stats[f"source/{box.label}"] += 1
        if len(box.xywh) != 4:
            raise ValueError(f"{raw.path}: expected four COCO box coordinates")
        x, y, w, h = map(float, box.xywh)
        if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
            stats["invalid_boxes"] += 1
            continue
        geometric = (max(0.0, x), max(0.0, y), min(width, x + w), min(height, y + h))
        left, top, right, bottom = geometric
        if right <= left or bottom <= top:
            stats["invalid_boxes"] += 1
            continue
        if geometric != (x, y, x + w, y + h):
            stats["clipped_boxes"] += 1
        if box.mapped == "exclude":
            stats["excluded_boxes"] += 1
            continue
        key = (geometric, box.mapped, box.track_id)
        if key in seen:
            stats["duplicate_annotations"] += 1
            continue
        seen.add(key)
        ignore = box.mapped == "ignore"
        stats["ignored_boxes" if ignore else f"class/{box.mapped}"] += 1
        if not ignore:
            stats[f"size/{size_bucket(geometric)}"] += 1
        rows.append(
            {
                "bbox": [left, top, right - left, bottom - top],
                "area": (right - left) * (bottom - top),
                "category_id": CLASS_IDS.get(box.mapped),
                "iscrowd": int(ignore),
                "source_label": box.label,
                "occlusion": box.occlusion,
                "track_id": box.track_id,
                "truncation": box.truncation,
            }
        )
    return rows


def _source_rows(
    root: Path, source: dict, synthetic: bool, *, engineering: bool = False
) -> tuple[list[dict], dict]:
    kind = source["dataset"]
    if kind not in DATASETS or synthetic != (kind == "synthetic"):
        raise ValueError("A freeze must use exclusively real or exclusively synthetic inputs")
    rights = source["rights"]
    required = ("reference", "scope", "reviewed_by")
    scope = (
        "synthetic" if synthetic else ("local-acquisition" if engineering else "private-research")
    )
    if rights.get("scope") != scope or any(
        not isinstance(rights.get(key), str)
        or not rights[key].strip()
        or rights[key].startswith("SET_")
        for key in required
    ):
        raise ValueError(
            f"{kind}: rights review reference, reviewer and appropriate scope required"
        )
    recorded_source = kind in {"qorgau-kz", "annotation-pilot"}
    if recorded_source and not source.get("metadata"):
        raise ValueError(f"{kind} requires authorized camera, scene, sequence and time metadata")
    sidecar = read_json(local_file(root, source["metadata"])) if source.get("metadata") else {}
    if engineering and (
        source.get("role") != "train"
        or any(row.get("role", "train") != "train" for row in sidecar.values())
        or (
            not synthetic
            and (
                kind != "uvh26"
                or not source.get("acquisition_lock")
                or rights.get("approved_image_lock_sha256") != source.get("acquisition_lock_sha256")
            )
        )
    ):
        raise ValueError(
            "Engineering freeze requires explicit train roles and acquisition-pinned UVH inputs"
        )
    inputs = local_file(root, source["annotations"])
    files = (
        sorted(inputs.glob("*.xml" if kind == "ua-detrac" else "*.txt"))
        if inputs.is_dir()
        else [inputs]
    )
    assets = None
    acquisition_fields = {"acquisition_lock", "acquisition_lock_sha256", "annotations_sha256"}
    if acquisition_fields.intersection(source):
        if not acquisition_fields.issubset(source) or not inputs.is_file():
            raise ValueError(
                "Pinned acquisition requires a lock, its digest and a COCO subset digest"
            )
        asset_lock = local_file(root, source["acquisition_lock"])
        require_digest(asset_lock, source["acquisition_lock_sha256"])
        require_digest(inputs, source["annotations_sha256"])
        asset_payload = read_json(asset_lock)
        assets = {row["file"]: row for row in asset_payload["assets"]}
        if (
            asset_payload["version"] != 1
            or not assets
            or len(assets) != len(asset_payload["assets"])
        ):
            raise ValueError("Acquisition lock must contain unique version 1 assets")
        files.append(asset_lock)
    payload, annotations_sha256 = None, None
    if kind in COCO_DATASETS:
        annotation_bytes = inputs.read_bytes()
        annotations_sha256 = hashlib.sha256(annotation_bytes).hexdigest()
        if assets is not None and annotations_sha256 != source["annotations_sha256"]:
            raise ValueError("Pinned COCO subset changed during freeze")
        payload = json.loads(annotation_bytes)
        del annotation_bytes
    header = payload.get("info") if payload is not None else None
    pilot_header = isinstance(header, dict) and "qorgau_annotation_version" in header
    annotation_origin = None
    annotation_export = {}
    if pilot_header or kind == "annotation-pilot":
        if (
            not pilot_header
            or kind != "annotation-pilot"
            or header["qorgau_annotation_version"] != 1
            or header.get("label_origin") not in {"training_pseudo", "human_verified"}
        ):
            raise ValueError(
                "Use an annotation-pilot source and its reviewed or training-only COCO export"
            )
        annotation_origin = header["label_origin"]
        images_root = local_file(root, source["images"])
        annotation_export = {
            local_file(images_root, image["file_name"])
            .relative_to(root.resolve())
            .as_posix(): image
            for image in payload["images"]
        }
        if len(annotation_export) != len(payload["images"]):
            raise ValueError("Pilot COCO has duplicate image paths")
    stats: Counter = Counter()
    rows = []
    used_metadata = set()
    for raw in adapt(root, source, coco_payload=payload):
        info = sidecar.get(raw.path, {})
        if raw.path in sidecar:
            used_metadata.add(raw.path)
        path = local_file(root, raw.path)
        expected = None
        pilot = annotation_export.get(raw.path)
        if assets is not None:
            if raw.path not in assets or path.stat().st_size != assets[raw.path]["size_bytes"]:
                raise ValueError(
                    f"Image is missing from its acquisition lock or has changed size: {raw.path}"
                )
            expected = assets[raw.path]["sha256"]
        if annotation_origin:
            if not pilot or not pilot.get("sha256") or (expected and pilot["sha256"] != expected):
                raise ValueError(f"{raw.path}: missing or inconsistent annotation image digest")
            expected = pilot["sha256"]
        image, digest = pixels(path, expected)
        height, width = image.shape[:2]
        if raw.dimensions is not None and raw.dimensions != (width, height):
            raise ValueError(f"{raw.path}: annotation dimensions do not match decoded image")
        role = info.get("role", source.get("role"))
        if role is not None and role not in ROLES:
            raise ValueError(f"{raw.path}: invalid partition role {role!r}")
        if pilot:
            pseudo = annotation_origin == "training_pseudo"
            if (
                role != ("train" if pseudo else "validation")
                or pilot.get("role")
                not in ({"train"} if pseudo else {"validation", "validation-candidate"})
                or pilot.get("annotation_review") != ("unreviewed" if pseudo else "human_verified")
                or pilot.get("privacy_review") != "clear"
                or not isinstance(pilot.get("source_license"), str)
                or not pilot["source_license"].strip()
            ):
                raise ValueError(
                    f"{raw.path}: pilot role, privacy, annotation review or license is ineligible"
                )
            for key in ("scene", "camera", "sequence", "video_time_s", "previously_exposed"):
                if pilot.get(key) is not None and info.get(key) != pilot[key]:
                    raise ValueError(f"{raw.path}: freeze metadata conflicts with pilot {key}")
        if role == "test" and kind == "uvh26":
            raise ValueError("UVH-26 stays in development while historical exposure is unresolved")
        for key in ("scene", "camera", "sequence", "evidence"):
            if key in info and (not isinstance(info[key], str) or not info[key].strip()):
                raise ValueError(f"{raw.path}: {key} must be a nonempty string")
        if (info.get("scene") or info.get("camera") or role == "test") and not info.get("evidence"):
            raise ValueError(f"{raw.path}: scene, camera and test declarations require evidence")
        if role == "test" and (
            info.get("previously_exposed") is not False or not info.get("scene")
        ):
            raise ValueError(f"{raw.path}: test requires an audited unexposed physical scene")
        time_s = info.get("video_time_s", raw.video_time_s)
        if time_s is not None and (not math.isfinite(time_s) or time_s < 0):
            raise ValueError(f"{raw.path}: invalid video_time_s")
        if recorded_source and (
            any(not info.get(key) for key in ("scene", "camera", "sequence")) or time_s is None
        ):
            raise ValueError(f"{raw.path}: incomplete authorized recording metadata")
        rows.append(
            {
                "file_name": raw.path,
                "width": width,
                "height": height,
                "dataset": kind,
                "sha256": digest,
                "dhash": _dhash(image),
                "scene": info.get("scene"),
                "camera": info.get("camera"),
                "sequence": info.get("sequence", raw.sequence),
                "frame": raw.frame,
                "video_time_s": time_s,
                "lighting": info.get("lighting", "night" if raw.weather == "night" else None),
                "weather": info.get("weather", raw.weather),
                "evidence": info.get("evidence"),
                "role": role,
                "previously_exposed": info.get("previously_exposed"),
                "boxes": _annotation(raw, width, height, stats),
                **(
                    {
                        "label_origin": annotation_origin,
                        "source_license": pilot["source_license"],
                        "source_reference": pilot.get("source_reference"),
                        "source_sha256": pilot.get("source_sha256"),
                    }
                    if pilot
                    else {}
                ),
            }
        )
    if not rows or set(sidecar) - used_metadata:
        raise ValueError(f"{kind}: no images or metadata references images absent from this source")
    if assets is not None and set(assets) != {row["file_name"] for row in rows}:
        raise ValueError("Annotation subset and acquisition lock name different images")
    if source.get("metadata"):
        files.append(local_file(root, source["metadata"]))
    return rows, {
        "dataset": kind,
        "rights": rights,
        "images": len(rows),
        "diagnostics": dict(stats),
        "inputs": {
            path.relative_to(root.resolve()).as_posix(): (
                annotations_sha256 if path == inputs and annotations_sha256 else sha256(path)
            )
            for path in files
        },
    }


class HashBands:
    """Bound work per image even when many distinct hashes share one band."""

    limit = 256

    def __init__(self, distance: int) -> None:
        self.distance = distance
        edges = [band * 64 // (distance + 1) for band in range(distance + 2)]
        self.bands = [(a, (1 << (b - a)) - 1) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        self.buckets: dict[tuple, dict[int, int]] = {}
        self.saturated: dict[tuple, int] = {}
        self.comparisons = 0

    def links(
        self, value: int, index: int, namespace: tuple = (), *, conservative: bool
    ) -> set[int]:
        matches: set[int] = set()
        candidates: dict[int, int] = {}
        remaining = []
        for band, (start, mask) in enumerate(self.bands):
            key = (*namespace, band, (value >> start) & mask)
            if key in self.saturated:
                if conservative:
                    matches.add(self.saturated[key])
                continue
            bucket = self.buckets.setdefault(key, {})
            candidates.update(bucket)
            if value not in bucket and len(bucket) == self.limit:
                self.saturated[key] = next(iter(bucket.values()))
                if conservative:
                    matches.update(bucket.values())
                del self.buckets[key]
            else:
                remaining.append(bucket)
        for other, member in candidates.items():
            self.comparisons += 1
            if (value ^ other).bit_count() <= self.distance:
                matches.add(member)
        if conservative or not matches:
            for bucket in remaining:
                bucket.setdefault(value, index)
        return matches


def _components(rows: list[dict], distance: int, diagnostic: dict | None = None) -> list[list[int]]:
    parents = list(range(len(rows)))
    sizes = [1] * len(rows)

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left == right:
            return
        if sizes[left] < sizes[right]:
            left, right = right, left
        parents[right] = left
        sizes[left] += sizes[right]

    keys: dict[tuple, int] = {}
    bands = HashBands(distance)
    unknown = {row["dataset"] for row in rows if not row["scene"]}
    for index, row in enumerate(rows):
        links = [("sha256", row["sha256"])]
        for field in ("scene", "camera", "sequence"):
            if row[field]:
                namespace = row["dataset"] if field == "sequence" else ""
                links.append((field, namespace, row[field]))
        if row["dataset"] in unknown:
            links.append(("unresolved-scenes", row["dataset"]))
        for key in links:
            join(index, keys.setdefault(key, index))
        value = int(row["dhash"], 16)
        for other in bands.links(value, index, conservative=True):
            join(index, other)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    if diagnostic is not None:
        diagnostic.update(hash_comparisons=bands.comparisons, saturated_bands=len(bands.saturated))
    return list(groups.values())


def freeze(root: Path, spec: dict, output: Path, *, engineering: bool = False) -> dict:
    """Custodian operation. Generated partitions and local media stay outside Git."""
    if spec.get("version") != 1 or type(spec.get("synthetic")) is not bool:
        raise ValueError("Use a version 1 dataset specification with explicit synthetic status")
    distance = spec.get("phash_distance", 4)
    ratio = spec.get("validation_fraction", 0.2)
    if type(distance) is not int or not 0 <= distance <= 8 or not 0 < ratio < 1:
        raise ValueError("Use dHash distance 0–8 and a validation fraction between zero and one")
    rows = []
    sources = []
    for source in spec["sources"]:
        examples, provenance = _source_rows(
            root, source, spec["synthetic"], engineering=engineering
        )
        rows.extend(examples)
        sources.append(provenance)
    rows.sort(key=lambda row: (row["dataset"], row["file_name"]))
    if not rows or len({row["file_name"] for row in rows}) != len(rows):
        raise ValueError("Freeze requires nonempty sources with unique paths")
    partitions: dict[str, list[dict]] = {role: [] for role in ROLES}
    seen: set[str] = set()
    duplicates = 0
    perceptual_duplicates = 0
    diagnostics: dict = {}
    groups = _components(rows, distance, diagnostics)
    for indices in groups:
        members = [rows[index] for index in indices]
        roles = {row["role"] for row in members if row["role"] is not None}
        if len(roles) > 1:
            raise ValueError(
                f"Cross-partition leakage near {members[0]['file_name']}: {sorted(roles)}"
            )
        if "test" in roles and any(row["role"] != "test" for row in members):
            raise ValueError(
                "Every image in a reserved component must be explicitly reserved for test"
            )
        group = fingerprint([row["file_name"] for row in members])
        assignment = int(fingerprint([spec["seed"], group])[:8], 16) / 2**32
        unresolved = any(not row["scene"] for row in members)
        role = next(iter(roles), "validation" if assignment < ratio and not unresolved else "train")
        if role != "train" and unresolved:
            raise ValueError("Validation and test require documented scene identifiers")
        if role == "test" and any(row["previously_exposed"] is not False for row in members):
            raise ValueError(
                "Previously exposed images cannot enter the independent test partition"
            )
        boxes_by_hash: dict[str, list[dict]] = {}
        static_hashes = HashBands(distance)
        for row in members:
            digest = row["sha256"]
            # Keep distinct timestamps in exhaustively labelled videos.
            if row["video_time_s"] is None and digest in seen:
                if fingerprint(row["boxes"]) != fingerprint(boxes_by_hash[digest]):
                    raise ValueError(
                        f"Conflicting annotations for exact duplicate {row['file_name']}"
                    )
                duplicates += 1
                continue
            if row["video_time_s"] is None:
                seen.add(digest)
                boxes_by_hash[digest] = row["boxes"]
                key = (row["dataset"], row["width"], row["height"], fingerprint(row["boxes"]))
                perceptual = int(row["dhash"], 16)
                if role == "train" and static_hashes.links(
                    perceptual, len(seen), key, conservative=False
                ):
                    perceptual_duplicates += 1
                    continue
            partitions[role].append({**row, "group": group})
    if not partitions["train"] or (not engineering and not partitions["validation"]):
        raise ValueError("Frozen development requires nonempty train and validation scene groups")
    output.mkdir(parents=True, exist_ok=False)
    receipts = {}
    private = {"sources": sources, "partitions": {}}
    for role, items in partitions.items():
        if not items:
            continue
        payload = _coco(items, role, spec["synthetic"], engineering=engineering)
        path = output / f"{role}.json"
        publish(path, canonical(payload))
        statistics = {"images": len(items), **partition_stats(payload)}
        private["partitions"][role] = statistics
        receipts[role] = {"sha256": sha256(path)}
        if role != "test":
            receipts[role].update(statistics)
    publish(output / "custodian.json", canonical(private))
    lock = {
        "version": 1,
        "policy": ENGINEERING_POLICY if engineering else POLICY,
        "synthetic": spec["synthetic"],
        "spec_sha256": fingerprint(spec),
        "seed": spec["seed"],
        "phash_distance": distance,
        "validation_fraction": None if engineering else ratio,
        "sources": [
            {key: value for key, value in source.items() if key in {"dataset", "inputs", "rights"}}
            for source in sources
        ],
        "partitions": receipts,
        "exact_duplicates_removed": duplicates,
        "perceptual_training_duplicates_removed": perceptual_duplicates,
        "connected_groups": len(groups),
        "grouping_diagnostics": diagnostics,
        "camera_disjoint": not engineering and all(row["camera"] for row in rows),
        "scene_disjoint": not engineering and all(row["scene"] for row in rows),
        "test_reserved": bool(partitions["test"]),
        "independent_scene_claim_supported": bool(partitions["test"])
        and not spec["synthetic"]
        and all(row["scene"] for row in rows),
    }
    publish(output / "lock.json", canonical(lock))
    return lock


def _coco(items: list[dict], role: str, synthetic: bool, *, engineering: bool = False) -> dict:
    images, annotations, ignored = [], [], []
    for index, row in enumerate(items, 1):
        images.append({key: value for key, value in row.items() if key != "boxes"} | {"id": index})
        for box in row["boxes"]:
            if box["iscrowd"]:
                ignored.append({**box, "image_id": index})
            else:
                annotations.append({**box, "image_id": index, "id": len(annotations) + 1})
    return {
        "info": {
            "version": ENGINEERING_POLICY if engineering else POLICY,
            "partition": role,
            "synthetic": synthetic,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "ignored_regions": ignored,
        "categories": [{"id": key, "name": name} for name, key in CLASS_IDS.items()],
    }


def partition_stats(payload: dict) -> dict:
    counts: dict[str, Counter] = {key: Counter() for key in ("classes", "sizes", "occlusion")}
    class_sizes: dict[str, Counter] = {key: Counter() for key in CLASS_IDS}
    small_images = set()
    names = {value: key for key, value in CLASS_IDS.items()}
    for annotation in payload["annotations"]:
        x, y, w, h = annotation["bbox"]
        name, size = names[annotation["category_id"]], size_bucket((x, y, x + w, y + h))
        counts["classes"][name] += 1
        counts["sizes"][size] += 1
        class_sizes[name][size] += 1
        if size == "small":
            small_images.add(annotation["image_id"])
        counts["occlusion"][annotation["occlusion"] or "unknown"] += 1
    return {
        "statistics": {key: dict(values) for key, values in counts.items()},
        "class_size_counts": {
            name: {size: sizes[size] for size in ("small", "medium", "large")}
            for name, sizes in class_sizes.items()
        },
        "images_with_small_objects": len(small_images),
        "ignored_regions": len(payload["ignored_regions"]),
        "images_with_ignored_regions": len({row["image_id"] for row in payload["ignored_regions"]}),
    }


def load_partition(lock_path: Path, expected: str, role: str, *, engineering: bool = False) -> dict:
    if role not in ROLES:
        raise ValueError(f"Unknown partition: {role}")
    require_digest(lock_path, expected)
    lock = read_json(lock_path)
    if engineering and (
        lock["policy"] != ENGINEERING_POLICY
        or set(lock["partitions"]) != {"train"}
        or role != "train"
        or lock["test_reserved"]
        or lock["independent_scene_claim_supported"]
    ):
        raise ValueError(f"{lock_path}: expected an engineering-only train lock")
    policies = {ENGINEERING_POLICY} if engineering else READABLE_POLICIES
    if lock["policy"] not in policies or role not in lock["partitions"]:
        raise ValueError(f"{lock_path}: partition {role} absent or incompatible")
    path = lock_path.with_name(f"{role}.json")
    require_digest(path, lock["partitions"][role]["sha256"])
    payload = read_json(path)
    if payload["info"] != {
        "version": lock["policy"],
        "partition": role,
        "synthetic": lock["synthetic"],
    }:
        raise ValueError(f"{path}: incompatible partition metadata")
    return payload
