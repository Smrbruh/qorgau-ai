"""Unit tests for the shared data contracts (coordinates, timestamps, typing)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qorgau.contracts import (
    BoundingBox,
    Detection,
    FramePacket,
    TimestampOrigin,
    Track,
    TrackState,
    iou_matrix,
)


class TestBoundingBox:
    def test_from_xyxy_normalises_swapped_corners(self):
        box = BoundingBox.from_xyxy(10, 20, 5, 15)
        assert box.as_tuple() == (5.0, 15.0, 10.0, 20.0)

    def test_from_xywh_and_center(self):
        assert BoundingBox.from_xywh(10, 20, 30, 40).as_tuple() == (10.0, 20.0, 40.0, 60.0)
        assert BoundingBox.from_center(50, 50, 20, 10).as_tuple() == (40.0, 45.0, 60.0, 55.0)

    def test_area_size_and_center(self):
        box = BoundingBox(0, 0, 10, 4)
        assert box.width == 10
        assert box.height == 4
        assert box.area == 40
        assert box.center == (5.0, 2.0)

    def test_clip_bounds(self):
        clipped = BoundingBox(-5, -5, 120, 80).clip(100, 60)
        assert clipped.as_tuple() == (0.0, 0.0, 100.0, 60.0)

    def test_clip_requires_valid_frame_size(self):
        with pytest.raises(ValueError):
            BoundingBox(0, 0, 1, 1).clip(0, 10)

    def test_iou_identical_half_and_disjoint(self):
        box = BoundingBox(0, 0, 10, 10)
        assert box.iou(box) == pytest.approx(1.0)
        assert box.iou(BoundingBox(5, 0, 15, 10)) == pytest.approx(1 / 3)
        assert box.iou(BoundingBox(20, 20, 30, 30)) == 0.0

    def test_iou_matrix_shape_and_values(self):
        a = [BoundingBox(0, 0, 10, 10), BoundingBox(20, 20, 30, 30)]
        b = [BoundingBox(0, 0, 10, 10)]
        matrix = iou_matrix(a, b)
        assert matrix.shape == (2, 1)
        assert matrix[0, 0] == pytest.approx(1.0)
        assert matrix[1, 0] == pytest.approx(0.0)

    def test_iou_matrix_with_empty_input(self):
        assert iou_matrix([], [BoundingBox(0, 0, 1, 1)]).shape == (0, 1)

    def test_rejects_non_finite_coordinates(self):
        with pytest.raises(ValueError):
            BoundingBox(0, 0, math.nan, 10)

    def test_is_valid_requires_min_size(self):
        assert BoundingBox(0, 0, 10, 10).is_valid(min_size=2)
        assert not BoundingBox(0, 0, 1.5, 10).is_valid(min_size=2)


class TestRecords:
    def test_detection_rejects_out_of_range_confidence(self):
        with pytest.raises(ValueError):
            Detection(0, "s", 0.0, BoundingBox(0, 0, 1, 1), 2, "car", 1.5)

    def test_detection_rejects_negative_frame_id(self):
        with pytest.raises(ValueError):
            Detection(-1, "s", 0.0, BoundingBox(0, 0, 1, 1), 2, "car", 0.5)

    def test_detection_to_dict_is_json_ready(self):
        payload = Detection(3, "src", 0.1, BoundingBox(1, 2, 3, 4), 2, "car", 0.75).to_dict()
        assert payload["frame_id"] == 3
        assert payload["bbox"] == [1.0, 2.0, 3.0, 4.0]
        assert payload["class_name"] == "car"

    def test_track_to_dict_contains_lifecycle_fields(self):
        track = Track(
            track_id=7,
            source_id="src",
            frame_id=10,
            timestamp_s=0.33,
            bbox=BoundingBox(0, 0, 5, 5),
            class_id=2,
            class_name="car",
            confidence=0.8,
            first_seen_s=0.0,
            last_seen_s=0.33,
            state=TrackState.CONFIRMED,
            hits=4,
            age=10,
        )
        payload = track.to_dict()
        assert payload["track_id"] == 7
        assert payload["state"] == "confirmed"
        assert payload["first_seen_s"] == 0.0

    def test_frame_packet_rejects_bad_channels(self):
        with pytest.raises(ValueError):
            FramePacket(
                0, "s", 0.0, 0.0, np.zeros((10, 10, 4), np.uint8), 0, TimestampOrigin.CONTAINER
            )

    def test_frame_packet_size_properties(self):
        frame = FramePacket(
            0, "s", 1.25, 0.0, np.zeros((48, 64, 3), np.uint8), 0, TimestampOrigin.CONTAINER
        )
        assert (frame.width, frame.height) == (64, 48)
        assert frame.source_timestamp_s == 1.25
