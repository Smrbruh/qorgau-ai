"""Lightweight, local, bounded evidence references for potential events.

What is stored
--------------
For each event, a small JSON metadata file with the event record, source
timestamps, frame ids, zone geometry and — only when explicitly enabled — a JPEG
crop of the vehicle bounding box taken from the **original** frame (never the
enhanced copy). Every written file is hashed with SHA-256 and the hash is recorded
in the metadata.

Privacy and limits
------------------
* Crops are off by default. They may contain people inside the vehicle, so
  enabling them is an explicit operator decision.
* Storage is bounded by ``max_events`` and ``max_bytes``. When the budget is
  exhausted, metadata is still written and the crop is skipped with a flag.
* Nothing is uploaded anywhere. Evidence stays under the configured local
  directory and is never committed to the repository.
* A SHA-256 hash proves that a file did not change *after* it was written. It does
  not establish a legal chain of custody, and this project makes no forensic
  certification claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..contracts import BoundingBox
from .events import PotentialViolationEvent

__all__ = ["EvidenceReference", "EvidenceRecorder"]


@dataclass(frozen=True)
class EvidenceReference:
    kind: str
    reference: str
    sha256: str | None
    frame_id: int | None = None
    timestamp_s: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "reference": self.reference,
            "sha256": self.sha256,
            "frame_id": self.frame_id,
            "timestamp_s": None if self.timestamp_s is None else round(self.timestamp_s, 3),
        }


class EvidenceRecorder:
    """Bounded local evidence writer."""

    def __init__(
        self,
        directory: str | Path,
        *,
        save_frames: bool = False,
        max_events: int = 100,
        max_bytes: int = 25_000_000,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.save_frames = bool(save_frames)
        self.max_events = max(1, int(max_events))
        self.max_bytes = max(0, int(max_bytes))
        self.events_written = 0
        self.bytes_written = 0
        self.crops_written = 0
        self.budget_exhausted = False

    def _write(self, name: str, payload: bytes) -> tuple[Path, str]:
        target = self.directory / name
        target.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        self.bytes_written += len(payload)
        return target, digest

    def record(
        self,
        event: PotentialViolationEvent,
        *,
        image: np.ndarray | None = None,
        bbox: BoundingBox | None = None,
        frame_id: int | None = None,
        timestamp_s: float | None = None,
    ) -> tuple[str, ...]:
        """Write metadata (and optionally a crop) and return reference strings."""
        references: list[EvidenceReference] = []
        can_write_frames = (
            self.save_frames
            and image is not None
            and bbox is not None
            and self.events_written < self.max_events
            and self.bytes_written < self.max_bytes
        )
        if can_write_frames and image is not None and bbox is not None:
            crop, digest, path = self._write_crop(event.event_id, image, bbox, frame_id or 0)
            if crop is not None:
                self.crops_written += 1
                references.append(
                    EvidenceReference(
                        kind="original_frame_crop",
                        reference=str(path),
                        sha256=digest,
                        frame_id=frame_id,
                        timestamp_s=timestamp_s,
                    )
                )
        metadata = {
            "schema_version": event.schema_version,
            "event": event.to_dict(),
            "frame_id": frame_id,
            "timestamp_s": timestamp_s,
            "crop_saved": bool(references),
            "budget_exhausted": self.events_written >= self.max_events
            or self.bytes_written >= self.max_bytes,
            "privacy_note": (
                "Local evidence metadata only. Crops are disabled unless explicitly enabled. "
                "No upload, no face recognition, no plate recognition. SHA-256 is an integrity "
                "check, not a legal chain of custody."
            ),
        }
        payload = json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8")
        path, digest = self._write(f"{event.event_id}.json", payload)
        self.events_written += 1
        references.append(
            EvidenceReference(
                kind="event_metadata",
                reference=str(path),
                sha256=digest,
                frame_id=frame_id,
                timestamp_s=timestamp_s,
            )
        )
        if self.events_written >= self.max_events or self.bytes_written >= self.max_bytes:
            self.budget_exhausted = True
        return tuple(reference.reference for reference in references)

    def _write_crop(
        self, event_id: str, image: np.ndarray, bbox: BoundingBox, frame_id: int
    ) -> tuple[np.ndarray | None, str | None, Path | None]:
        height, width = image.shape[:2]
        pad_x = max(2.0, bbox.width * 0.1)
        pad_y = max(2.0, bbox.height * 0.1)
        x1 = max(0, int(bbox.x1 - pad_x))
        y1 = max(0, int(bbox.y1 - pad_y))
        x2 = min(width, int(bbox.x2 + pad_x))
        y2 = min(height, int(bbox.y2 + pad_y))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None, None, None
        crop = image[y1:y2, x1:x2]
        ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:  # pragma: no cover - encoder failure
            return None, None, None
        path, digest = self._write(f"{event_id}_f{frame_id}.jpg", encoded.tobytes())
        return crop, digest, path
