"""Hash-bound pilot inputs and human review records."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from .adapters import CLASS_IDS
from .io import canonical, fingerprint, local_file, publish, read_json, sha256

ROLES = {"train", "validation", "validation-candidate", "test"}
STATES = {"pending", "clear", "exclude"}


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


class Workspace:
    """Read the legacy editor format and keep assisted edits in a separate directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.output = local_file(self.root, "annotation-v3")
        raw = json.loads(
            local_file(self.root, "reports/pilot-frames.json").read_text(encoding="utf-8-sig")
        )
        if not isinstance(raw, list) or not raw:
            raise ValueError("Pilot manifest must be a nonempty array")
        if any(not isinstance(row, dict) or row.get("role") not in ROLES for row in raw):
            raise ValueError("Every manifest row must declare a recognized role")
        reserved = [row for row in raw if row["role"] == "test"]
        self.reserved_count = len(reserved)
        protected = {
            key: {row[key].casefold() for row in reserved if _text(row.get(key))}
            for key in ("file", "sha256", "scene", "camera", "sequence", "source", "source_sha256")
        }
        self.items = {}
        for ordinal, entry in enumerate(raw):
            if entry["role"] == "test":
                continue
            name, digest = entry.get("file"), entry.get("sha256")
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]+\.png", name)
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
                or name.lower() in {item.lower() for item in self.items}
            ):
                raise ValueError("Manifest requires unique local PNG basenames and SHA-256 pins")
            if any(
                _text(entry.get(key)) and entry[key].casefold() in values
                for key, values in protected.items()
            ):
                raise ValueError(
                    f"{name}: development input overlaps declared reserved test material"
                )
            for key in ("requested_time_s", "video_time_s"):
                if (
                    key in entry
                    and entry[key] is not None
                    and (
                        type(entry[key]) not in (int, float)
                        or not math.isfinite(entry[key])
                        or entry[key] < 0
                    )
                ):
                    raise ValueError(f"{name}: invalid {key}")
            self.items[name] = {**entry, "sha256": digest.lower(), "ordinal": ordinal}

    def image_bytes(self, name: str) -> bytes:
        raw = local_file(self.root, f"frames/{name}").read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.items[name]["sha256"]:
            raise ValueError(f"{name}: frame SHA-256 mismatch")
        if len(raw) < 24 or raw[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError(f"{name}: expected a PNG frame")
        return raw

    def image(self, name: str) -> np.ndarray:
        image = cv2.imdecode(
            np.frombuffer(self.image_bytes(name), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None:
            raise ValueError(f"{name}: cannot decode PNG")
        return image

    def document(self, relative: str) -> Path:
        return local_file(self.output, relative)

    def _legacy(self, name: str) -> dict:
        path = local_file(self.root, f"annotations/pilot-review/{name}.json")
        item = self.items[name]
        return (
            read_json(path)
            if path.is_file()
            else {
                "privacy": item.get("privacy_review", "pending"),
                "reviewed": False,
                "boxes": [],
                "sha256": item["sha256"],
            }
        )

    def record(self, name: str) -> dict:
        legacy = self._legacy(name)
        draft = self.document(f"reviews/{name}.json")
        # Respect reviews or exclusions added using the original editor.
        if legacy["reviewed"] or legacy["privacy"] == "exclude" or not draft.is_file():
            return self.validate(name, legacy)
        saved = self.validate(name, read_json(draft))
        if saved.get("legacy_revision") != fingerprint(legacy):
            raise ValueError(f"{name}: original review changed after the assisted edit")
        return saved

    def validate(self, name: str, record: dict, *, raw: bytes | None = None) -> dict:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("sha256"), str)
            or record["sha256"].lower() != self.items[name]["sha256"]
            or record.get("privacy") not in STATES
            or type(record.get("reviewed")) is not bool
            or (record["reviewed"] and record["privacy"] != "clear")
            or not isinstance(record.get("boxes"), list)
        ):
            raise ValueError(f"{name}: invalid hash-bound review")
        raw = self.image_bytes(name) if raw is None else raw
        width = int.from_bytes(raw[16:20], "big")
        height = int.from_bytes(raw[20:24], "big")
        for box in record["boxes"]:
            if (
                not isinstance(box, dict)
                or box.get("label") not in CLASS_IDS
                or not isinstance(box.get("bbox"), list)
                or len(box["bbox"]) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box["bbox"])
            ):
                raise ValueError(f"{name}: invalid vehicle label or bounding box")
            x, y, w, h = box["bbox"]
            if not (
                0 <= x < width
                and 0 <= y < height
                and w > 0
                and h > 0
                and x + w <= width + 0.11
                and y + h <= height + 0.11
            ):
                raise ValueError(f"{name}: bounding box exceeds original frame bounds")
        return record

    def save(self, name: str, revision: str, submitted: dict, *, accept: bool) -> dict:
        """Called only by the human editor. Revisions prevent stale browser writes."""
        self.output.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.document("review-writes.sqlite3"))) as lock, lock:
            lock.execute("BEGIN IMMEDIATE")
            return self._save(name, revision, submitted, accept=accept)

    def _save(self, name: str, revision: str, submitted: dict, *, accept: bool) -> dict:
        current = self.record(name)
        if fingerprint(current) != revision:
            raise ValueError(f"{name}: review changed. Reload the frame before saving")
        legacy = self._legacy(name)
        if legacy["reviewed"] or legacy["privacy"] == "exclude":
            raise ValueError(f"{name}: the original human review is read-only")
        if accept and submitted.get("full_image_review") is not True:
            raise ValueError("Confirm the full image was inspected before accepting")
        updated = {
            "sha256": self.items[name]["sha256"],
            "privacy": submitted.get("privacy"),
            "reviewed": accept,
            "boxes": submitted.get("boxes"),
            "legacy_revision": fingerprint(legacy),
        }
        self.validate(name, updated)
        publish(self.document(f"reviews/{name}.json"), canonical(updated), replace=True)
        return updated

    def metadata(self, name: str) -> dict:
        item = self.items[name]
        keys = (
            "scene",
            "camera",
            "sequence",
            "video_time_s",
            "requested_time_s",
            "source",
            "source_license",
            "source_reference",
            "source_sha256",
            "evidence",
            "previously_exposed",
        )
        return {key: item.get(key) for key in keys}

    def source_evidence(self) -> dict[str, dict]:
        """Match local pilot recordings to publisher metadata by the publisher SHA-1."""
        evidence = {}
        directory = local_file(self.root, "provenance")
        if not directory.is_dir():
            return evidence
        records = {}
        for path in directory.glob("*.json"):
            row = read_json(local_file(directory, path.name))
            if _text(row.get("sha1")) and _text(row.get("descriptionurl")):
                records[row["sha1"].lower()] = row
        sources = {item.get("source") for item in self.items.values()}
        for source in sorted(value for value in sources if isinstance(value, str)):
            if not re.fullmatch(r"[A-Za-z0-9_-]+\.webm", source):
                continue
            path = local_file(self.root, f"videos/{source}")
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                publisher = records.get(hashlib.file_digest(stream, "sha1").hexdigest())
            if publisher:
                license_name = (
                    publisher.get("extmetadata", {}).get("LicenseShortName", {}).get("value")
                )
                evidence[source] = {
                    "source_reference": publisher["descriptionurl"],
                    "source_license": license_name,
                    "source_sha256": sha256(path),
                }
        return evidence
