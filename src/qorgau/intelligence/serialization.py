"""Event serialisation and offline observation replay.

Replay contract
---------------
The P1 tracks JSONL contains only frames that produced observations. A frame with
zero observations leaves no row, which is indistinguishable from a frame the
pipeline never processed. The pipeline therefore writes a **timeline sidecar**
(``<tracks>.timeline.jsonl``) with one record per processed frame. Replay uses it
as the authoritative frame list when present.

Without a timeline sidecar, replay is still possible, but every frame that is
missing from the JSONL is treated as *not processed* (an unknown gap), never as
"observed and empty". This is stated in the output and in ``docs/event-schema.md``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

from ..contracts import BoundingBox, FrameQuality, QualityFlag, Track, TrackState
from .engine import EventUpdate, FrameObservations, ViolationEngine
from .events import PotentialViolationEvent

__all__ = [
    "EventJsonlWriter",
    "write_events_json",
    "load_tracks_by_frame",
    "load_timeline",
    "iter_replay_frames",
    "replay",
]


class EventJsonlWriter:
    """Streaming writer for event updates (one JSON object per line)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(  # noqa: SIM115 - spans the whole run by design
            self.path, "w", encoding="utf-8", newline="\n"
        )
        self.count = 0

    def write(self, update: EventUpdate) -> None:
        self._handle.write(json.dumps(update.to_dict(), separators=(",", ":"), ensure_ascii=False))
        self._handle.write("\n")
        self.count += 1
        self._handle.flush()

    def write_event(self, event: PotentialViolationEvent, transition: str = "snapshot") -> None:
        self.write(
            EventUpdate(
                event=event,
                transition=transition,
                previous_state="",
                current_state=event.lifecycle_status.value,
            )
        )

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> EventJsonlWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def write_events_json(events: Iterable[PotentialViolationEvent], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [event.to_dict() for event in events]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def _parse_track(row: Mapping[str, object]) -> Track:
    bbox = row["bbox"]
    if not isinstance(bbox, list | tuple) or len(bbox) != 4:
        raise ValueError(f"invalid bbox in track row: {bbox!r}")
    return Track(
        track_id=int(row["track_id"]),
        source_id=str(row["source_id"]),
        frame_id=int(row["frame_id"]),
        timestamp_s=float(row["video_time_s"]),
        bbox=BoundingBox(*(float(value) for value in bbox)),
        class_id=int(row["class_id"]),
        class_name=str(row["class_name"]),
        confidence=float(row["confidence"]),
        first_seen_s=float(row.get("first_seen_s", row["video_time_s"])),
        last_seen_s=float(row.get("last_seen_s", row["video_time_s"])),
        state=TrackState(str(row.get("state", "confirmed"))),
        hits=int(row.get("hits", 1)),
        age=int(row.get("age", 0)),
        session_id=str(row.get("session_id", "")),
    )


def load_tracks_by_frame(path: str | Path) -> dict[int, list[Track]]:
    frames: dict[int, list[Track]] = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                track = _parse_track(row)
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"invalid track JSONL at {path}:{line_number}: {exc}") from exc
            frames[track.frame_id].append(track)
    return dict(frames)


def load_timeline(path: str | Path) -> dict[int, dict]:
    timeline: dict[int, dict] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid timeline JSONL at {path}:{line_number}: {exc}") from exc
            timeline[int(row["frame_id"])] = row
    return timeline


def _quality_from_row(row: Mapping[str, object] | None) -> FrameQuality | None:
    if not row:
        return None
    if "quality" in row and isinstance(row["quality"], Mapping):
        payload = dict(row["quality"])
        return FrameQuality(
            flag=QualityFlag(str(payload.get("flag", "normal"))),
            mean_luma=float(payload.get("mean_luma", 0.0)),
            median_luma=float(payload.get("median_luma", 0.0)),
            dark_ratio=float(payload.get("dark_ratio", 0.0)),
            saturated_ratio=float(payload.get("saturated_ratio", 0.0)),
            contrast=float(payload.get("contrast", 0.0)),
            enhanced=bool(payload.get("enhanced", False)),
            enhancement_method=str(payload.get("enhancement_method", "")),
        )
    flag = row.get("quality_flag")
    if flag is None:
        return None
    return FrameQuality(
        flag=QualityFlag(str(flag)),
        mean_luma=float(row.get("mean_luma") or 0.0),
        median_luma=0.0,
        dark_ratio=0.0,
        saturated_ratio=0.0,
        contrast=0.0,
    )


def iter_replay_frames(
    tracks_path: str | Path,
    *,
    timeline_path: str | Path | None = None,
    session_id: str | None = None,
    source_id: str | None = None,
    resolution: tuple[int, int] | None = None,
) -> Iterator[FrameObservations]:
    """Yield frame bundles from a P1 tracks JSONL (plus optional timeline)."""
    by_frame = load_tracks_by_frame(tracks_path)
    timeline = load_timeline(timeline_path) if timeline_path is not None else None
    if timeline is not None:
        frame_ids = sorted(timeline)
    else:
        frame_ids = sorted(by_frame)
    if not frame_ids:
        return
    first_tracks = next((by_frame[fid] for fid in frame_ids if by_frame.get(fid)), [])
    resolved_source = source_id or (first_tracks[0].source_id if first_tracks else "unknown-source")
    resolved_session = session_id or (
        first_tracks[0].session_id if first_tracks and first_tracks[0].session_id else "replay"
    )
    for frame_id in frame_ids:
        rows = by_frame.get(frame_id, [])
        width = height = 0
        quality = None
        if timeline is not None:
            record = timeline[frame_id]
            timestamp = float(record["video_time_s"])
            frame_session = str(record.get("session_id") or resolved_session)
            quality = _quality_from_row(record)
            width = int(record.get("width") or 0)
            height = int(record.get("height") or 0)
        else:
            timestamp = min((track.timestamp_s for track in rows), default=0.0)
            frame_session = resolved_session
        if width <= 0 or height <= 0:
            # Only derive the resolution from boxes when the timeline does not
            # provide it; otherwise clipped boxes would inflate the frame size.
            for track in rows:
                width = max(width, int(round(track.bbox.x2)))
                height = max(height, int(round(track.bbox.y2)))
        if resolution is not None:
            width = max(width, resolution[0])
            height = max(height, resolution[1])
        yield FrameObservations(
            source_id=resolved_source,
            session_id=frame_session,
            frame_id=frame_id,
            timestamp_s=timestamp,
            width=max(1, width),
            height=max(1, height),
            tracks=tuple(rows),
            quality=quality,
            frame_processed=True,
        )


def replay(
    engine: ViolationEngine,
    tracks_path: str | Path,
    *,
    timeline_path: str | Path | None = None,
    session_id: str | None = None,
    source_id: str | None = None,
    resolution: tuple[int, int] | None = None,
) -> list[PotentialViolationEvent]:
    """Replay a track JSONL through the engine and return the final events."""
    updates: list[EventUpdate] = []
    for frame in iter_replay_frames(
        tracks_path,
        timeline_path=timeline_path,
        session_id=session_id,
        source_id=source_id,
        resolution=resolution,
    ):
        updates.extend(engine.observe(frame))
    updates.extend(engine.finalize("replay_ended"))
    seen: dict[str, PotentialViolationEvent] = {}
    for update in updates:
        seen[update.event.event_id] = update.event
    return sorted(seen.values(), key=lambda event: (event.start_s, event.event_id))


def replay_summary(frames: Sequence[FrameObservations]) -> dict[str, object]:
    return {
        "frames": len(frames),
        "empty_frames": sum(1 for frame in frames if not frame.tracks),
        "tracks": sum(len(frame.tracks) for frame in frames),
    }
