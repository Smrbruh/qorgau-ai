"""Observation and coordinate invariants for the offline research adapters."""

from pathlib import Path

import numpy as np

from qorgau.contracts import BoundingBox, Detection, FramePacket, TimestampOrigin


def frame(index):
    return FramePacket(
        index,
        "dev",
        index / 30,
        0.0,
        np.zeros((200, 300, 3), np.uint8),
        index,
        TimestampOrigin.FRAME_INDEX_FALLBACK,
        session_id="one",
    )


def observed(packet, score=0.42):
    return Detection(
        packet.frame_id,
        packet.source_id,
        packet.timestamp_s,
        BoundingBox(10, 10, 30, 30),
        2,
        "car",
        score,
    )


def test_research_iou_emits_only_current_confirmed_observations(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from vision_v1_2 import ObservedIoU

    tracker = ObservedIoU()
    for i in (1, 2):
        packet = frame(i)
        assert tracker.update([observed(packet)], packet) == []
    packet = frame(3)
    (first,) = tracker.update([observed(packet)], packet)
    assert tracker.update([], frame(4)) == []
    packet = frame(5)
    (second,) = tracker.update([observed(packet, 0.28)], packet)
    assert first.track_id == second.track_id
    assert (
        second.frame_id == 5 and second.confidence == 0.28 and second.bbox == observed(packet).bbox
    )


def test_selective_tile_restores_source_coordinates_without_reusing_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from vision_v1_2 import detect

    class MockTileDetector:
        """Deterministic geometry fixture for offsets and provenance."""

        def detect(self, given):
            return [observed(given)]

    packet = frame(1)
    detections, tiled = detect(MockTileDetector(), packet, {"tile": True})
    assert tiled and len(detections) == 2
    assert {(d.bbox.x1, d.bbox.y1) for d in detections} == {(10, 10), (70, 35)}
    assert all(d.frame_id == packet.frame_id for d in detections)
    again, tiled = detect(MockTileDetector(), frame(2), {"tile": True})
    assert not tiled and len(again) == 1 and again[0].frame_id == 2
