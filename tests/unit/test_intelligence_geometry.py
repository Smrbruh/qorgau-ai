"""Geometry and calibration: polygon validation, membership, homography correctness."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.intelligence.calibration import Calibration, CalibrationError, fit_homography
from qorgau.intelligence.geometry import (
    GeometryError,
    Point,
    PolygonZone,
    ZoneType,
    distance_to_polygon_boundary,
    is_simple_polygon,
    point_in_polygon,
    polygon_area,
)

SQUARE = (Point(0, 0), Point(100, 0), Point(100, 100), Point(0, 100))


class TestPolygon:
    def test_area_and_centroid_helpers(self):
        assert polygon_area(SQUARE) == pytest.approx(10_000.0)
        assert polygon_area((Point(0, 0), Point(10, 10))) == 0.0

    def test_contains_inside_outside_and_boundary(self):
        assert point_in_polygon(Point(50, 50), SQUARE)
        assert not point_in_polygon(Point(150, 50), SQUARE)
        assert point_in_polygon(Point(0, 50), SQUARE)  # boundary counts as inside

    def test_concave_polygon_notch_is_outside(self):
        concave = (
            Point(0, 0),
            Point(100, 0),
            Point(100, 100),
            Point(60, 100),
            Point(60, 40),
            Point(40, 40),
            Point(40, 100),
            Point(0, 100),
        )
        assert point_in_polygon(Point(50, 80), concave) is False
        assert point_in_polygon(Point(50, 20), concave) is True

    def test_detects_self_intersection(self):
        bowtie = (Point(0, 0), Point(100, 100), Point(100, 0), Point(0, 100))
        assert is_simple_polygon(bowtie) is False
        assert is_simple_polygon(SQUARE) is True

    def test_boundary_distance(self):
        assert distance_to_polygon_boundary(Point(50, 50), SQUARE) == pytest.approx(50.0)


class TestPolygonZone:
    def test_valid_zone_properties(self):
        zone = PolygonZone(
            zone_id="z", name="test", source_id="s", points=SQUARE, resolution=(640, 480)
        )
        assert zone.contains(Point(5, 5))
        assert zone.signed_distance(Point(50, 50)) == pytest.approx(50.0)
        assert zone.signed_distance(Point(-10, 50)) == pytest.approx(-10.0)
        assert zone.resolution_matches(640, 480)
        assert not zone.resolution_matches(1280, 720)

    def test_rejects_invalid_polygons(self):
        with pytest.raises(GeometryError, match="at least 3"):
            PolygonZone(zone_id="z", name="t", source_id="s", points=SQUARE[:2])
        with pytest.raises(GeometryError, match="zero area"):
            PolygonZone(
                zone_id="z",
                name="t",
                source_id="s",
                points=(Point(0, 0), Point(10, 0), Point(20, 0)),
            )
        with pytest.raises(GeometryError, match="self-intersecting"):
            PolygonZone(
                zone_id="z",
                name="t",
                source_id="s",
                points=(Point(0, 0), Point(100, 100), Point(100, 0), Point(20, 50)),
            )
        with pytest.raises(GeometryError):
            PolygonZone(zone_id="", name="t", source_id="s", points=SQUARE)

    def test_rejects_bad_flow_direction(self):
        with pytest.raises(GeometryError, match="flow_direction"):
            PolygonZone(
                zone_id="z",
                name="t",
                source_id="s",
                points=SQUARE,
                flow_direction=(0.0, 0.0),
            )

    def test_hysteresis_delays_exit_but_not_entry(self):
        zone = PolygonZone(zone_id="z", name="t", source_id="s", points=SQUARE, hysteresis_px=10.0)
        just_outside = Point(-5, 50)
        assert zone.contains(just_outside) is False
        assert zone.contains_with_hysteresis(just_outside, was_inside=True) is True
        assert zone.contains_with_hysteresis(just_outside, was_inside=False) is False
        far_outside = Point(-20, 50)
        assert zone.contains_with_hysteresis(far_outside, was_inside=True) is False

    def test_zone_type_enum(self):
        zone = PolygonZone(
            zone_id="z",
            name="t",
            source_id="s",
            points=SQUARE,
            zone_type=ZoneType.MONITOR_ONLY,
        )
        assert zone.zone_type is ZoneType.MONITOR_ONLY


class TestCalibration:
    IMAGE = (
        Point(160.0, 450.0),
        Point(560.0, 450.0),
        Point(520.0, 300.0),
        Point(200.0, 300.0),
    )
    WORLD = (Point(0.0, 0.0), Point(24.0, 0.0), Point(24.0, 18.0), Point(0.0, 18.0))

    def make(self, **kwargs) -> Calibration:
        return Calibration.from_correspondences(
            calibration_id="cal",
            source_id="src",
            image_points=kwargs.pop("image_points", self.IMAGE),
            world_points=kwargs.pop("world_points", self.WORLD),
            resolution=kwargs.pop("resolution", (640, 480)),
            **kwargs,
        )

    def test_forward_inverse_round_trip(self):
        calibration = self.make()
        original = Point(300.0, 400.0)
        world = calibration.image_to_world(original)
        restored = calibration.world_to_image(world)
        assert restored.x == pytest.approx(original.x, abs=1e-6)
        assert restored.y == pytest.approx(original.y, abs=1e-6)

    def test_residual_is_near_zero_for_exact_correspondences(self):
        calibration = self.make()
        assert calibration.reprojection_rmse_m < 1e-6
        # Four points cannot be independently validated: reliability is capped.
        assert calibration.held_out_rmse_m is None
        assert calibration.reliability <= 0.6

    def test_held_out_error_with_extra_points(self):
        # A well-conditioned 3x3 grid: leave-one-out becomes meaningful.
        image_points = []
        world_points = []
        for row in range(3):
            for column in range(3):
                image_points.append(Point(160.0 + column * 140.0, 450.0 - row * 60.0))
                world_points.append(Point(column * 10.0, row * 8.0))
        calibration = self.make(image_points=tuple(image_points), world_points=tuple(world_points))
        assert calibration.held_out_rmse_m is not None
        assert calibration.held_out_rmse_m < 2.0
        assert calibration.reliability > 0.6

    def test_rejects_collinear_points(self):
        with pytest.raises(CalibrationError, match="degenerate"):
            fit_homography(
                (Point(0, 0), Point(10, 0), Point(20, 0), Point(30, 0)),
                (Point(0, 0), Point(1, 0), Point(2, 0), Point(3, 0)),
            )

    def test_rejects_too_few_or_mismatched_points(self):
        with pytest.raises(CalibrationError, match="at least 4"):
            fit_homography(self.IMAGE[:3], self.WORLD[:3])
        with pytest.raises(CalibrationError, match="same length"):
            fit_homography(self.IMAGE, self.WORLD[:3])

    def test_rejects_point_on_the_horizon(self):
        # Non-singular homography whose denominator vanishes along x = 100.
        matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -100.0]])
        calibration = Calibration(
            calibration_id="horizon",
            source_id="src",
            image_points=self.IMAGE,
            world_points=self.WORLD,
            homography=matrix,
            resolution=(640, 480),
            reprojection_rmse_m=0.0,
        )
        with pytest.raises(CalibrationError, match="infinity"):
            calibration.image_to_world(Point(100, 10))

    def test_singular_homography_is_rejected(self):
        with pytest.raises(CalibrationError, match="singular"):
            Calibration(
                calibration_id="bad",
                source_id="src",
                image_points=self.IMAGE,
                world_points=self.WORLD,
                homography=np.zeros((3, 3)),
                resolution=(640, 480),
                reprojection_rmse_m=0.0,
            )

    def test_valid_region_restricts_reliability(self):
        region = PolygonZone(
            zone_id="region",
            name="region",
            source_id="src",
            points=(Point(0, 300), Point(640, 300), Point(640, 480), Point(0, 480)),
        )
        calibration = self.make(valid_region=region)
        assert calibration.reliable_at(Point(300, 400))
        assert not calibration.reliable_at(Point(300, 100))

    def test_resolution_binding(self):
        calibration = self.make()
        assert calibration.resolution_matches(640, 480)
        assert not calibration.resolution_matches(1920, 1080)
