"""Ground-plane homography calibration (optional, validated).

Model
-----
A planar homography ``H`` maps image pixels ``(u, v)`` to world coordinates
``(X, Y)`` on the road plane (metres)::

    X = (h11*u + h12*v + h13) / (h31*u + h32*v + h33)
    Y = (h21*u + h22*v + h23) / (h31*u + h32*v + h33)

``H`` is estimated by the normalised Direct Linear Transform (DLT) from at least
four image-to-world correspondences, using an SVD solve.

Validation performed here
-------------------------
* at least four correspondences, all finite;
* rank check on the DLT design matrix (rejects collinear / degenerate layouts);
* reprojection RMSE in metres;
* leave-one-out held-out error when five or more points exist, so a four-point
  fit is never mistaken for an independently verified calibration;
* homogeneous denominator guard (points mapping to the horizon/infinity raise);
* optional valid-ground-region polygon and source resolution binding.

Important: a low residual from exactly four correspondences is a *fitting*
residual, not proof of real-world calibration accuracy. The report and
``docs/calibration-guide.md`` say so explicitly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .geometry import Point, PolygonZone

__all__ = ["CalibrationError", "CalibrationMode", "Calibration", "fit_homography"]


class CalibrationError(ValueError):
    """Raised for invalid or unusable calibration data."""


class CalibrationMode(str, Enum):
    """Whether metric quantities may be reported for a source."""

    CALIBRATED = "calibrated"
    UNCALIBRATED = "uncalibrated"


def _as_array(points: tuple[Point, ...] | list[Point]) -> np.ndarray:
    return np.asarray([[p.x, p.y] for p in points], dtype=np.float64)


def _normalisation(points: np.ndarray) -> np.ndarray:
    centroid = points.mean(axis=0)
    shifted = points - centroid
    mean_distance = float(np.sqrt((shifted**2).sum(axis=1)).mean())
    if mean_distance <= 1e-12:
        raise CalibrationError("correspondences are coincident; cannot normalise")
    scale = float(np.sqrt(2.0) / mean_distance)
    transform = np.array(
        [[scale, 0.0, -scale * centroid[0]], [0.0, scale, -scale * centroid[1]], [0.0, 0.0, 1.0]]
    )
    return transform


def _dlt(image_xy: np.ndarray, world_xy: np.ndarray) -> np.ndarray:
    rows = []
    for (u, v), (X, Y) in zip(image_xy, world_xy, strict=True):
        rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -X * u, -X * v, -X])
        rows.append([0.0, 0.0, 0.0, u, v, 1.0, -Y * u, -Y * v, -Y])
    matrix = np.asarray(rows, dtype=np.float64)
    _, singular, vt = np.linalg.svd(matrix)
    if singular.size < 8 or singular[0] <= 0:
        raise CalibrationError("degenerate correspondence set (insufficient rank)")
    # Rank must be 8 for a unique homography up to scale. With four points the
    # design matrix is 8x9 (eight singular values); with more points the ninth
    # singular value is the null vector, so s[7] is the rank indicator in both cases.
    if singular[7] / singular[0] < 1e-9:
        raise CalibrationError(
            "degenerate correspondence set: points are collinear or otherwise do not "
            "constrain a homography (rank < 8)"
        )
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else h / np.linalg.norm(h)


def fit_homography(
    image_points: tuple[Point, ...] | list[Point],
    world_points: tuple[Point, ...] | list[Point],
) -> np.ndarray:
    """Estimate the image->world homography from correspondences (normalised DLT)."""
    if len(image_points) != len(world_points):
        raise CalibrationError("image_points and world_points must have the same length")
    if len(image_points) < 4:
        raise CalibrationError(f"at least 4 correspondences are required, got {len(image_points)}")
    image_xy = _as_array(image_points)
    world_xy = _as_array(world_points)
    if not (np.isfinite(image_xy).all() and np.isfinite(world_xy).all()):
        raise CalibrationError("correspondences must be finite")
    norm_image = _normalisation(image_xy)
    norm_world = _normalisation(world_xy)
    image_h = (norm_image @ np.column_stack([image_xy, np.ones(len(image_xy))]).T).T[:, :2]
    world_h = (norm_world @ np.column_stack([world_xy, np.ones(len(world_xy))]).T).T[:, :2]
    h_norm = _dlt(image_h, world_h)
    homography = np.linalg.inv(norm_world) @ h_norm @ norm_image
    if not np.isfinite(homography).all():
        raise CalibrationError("homography estimation produced non-finite values")
    return homography / homography[2, 2] if abs(homography[2, 2]) > 1e-12 else homography


@dataclass(frozen=True)
class Calibration:
    """A validated image->world homography bound to one source and resolution."""

    calibration_id: str
    source_id: str
    image_points: tuple[Point, ...]
    world_points: tuple[Point, ...]
    homography: np.ndarray
    resolution: tuple[int, int]
    reprojection_rmse_m: float
    held_out_rmse_m: float | None = None
    valid_region: PolygonZone | None = None
    version: str = "1"

    def __post_init__(self) -> None:
        if not self.calibration_id:
            raise CalibrationError("calibration_id must not be empty")
        if not self.source_id:
            raise CalibrationError("source_id must not be empty")
        if self.homography.shape != (3, 3):
            raise CalibrationError("homography must be 3x3")
        if not np.isfinite(self.homography).all():
            raise CalibrationError("homography contains non-finite values")
        if abs(float(np.linalg.det(self.homography))) < 1e-12:
            raise CalibrationError("homography is singular")
        width, height = self.resolution
        if width <= 0 or height <= 0:
            raise CalibrationError("resolution must be positive")
        if self.reprojection_rmse_m < 0 or (
            self.held_out_rmse_m is not None and self.held_out_rmse_m < 0
        ):
            raise CalibrationError("residuals must be non-negative")
        if self.valid_region is not None and self.valid_region.source_id != self.source_id:
            raise CalibrationError("valid_region belongs to a different source")

    # -- construction ------------------------------------------------------
    @classmethod
    def from_correspondences(
        cls,
        *,
        calibration_id: str,
        source_id: str,
        image_points: tuple[Point, ...] | list[Point],
        world_points: tuple[Point, ...] | list[Point],
        resolution: tuple[int, int],
        valid_region: PolygonZone | None = None,
        version: str = "1",
    ) -> Calibration:
        image_points = tuple(image_points)
        world_points = tuple(world_points)
        homography = fit_homography(image_points, world_points)
        predicted = _project(homography, np.asarray([[p.x, p.y] for p in image_points]))
        targets = np.asarray([[p.x, p.y] for p in world_points])
        residual = predicted - targets
        rmse = float(np.sqrt((residual**2).sum(axis=1).mean()))
        held_out = None
        if len(image_points) >= 5:
            errors = []
            for index in range(len(image_points)):
                subset_image = image_points[:index] + image_points[index + 1 :]
                subset_world = world_points[:index] + world_points[index + 1 :]
                try:
                    partial = fit_homography(subset_image, subset_world)
                except CalibrationError:  # pragma: no cover - degenerate subset
                    continue
                predicted_holdout = _project(
                    partial, np.asarray([[image_points[index].x, image_points[index].y]])
                )[0]
                target = np.asarray([world_points[index].x, world_points[index].y])
                errors.append(float(np.linalg.norm(predicted_holdout - target)))
            if errors:
                held_out = float(np.sqrt(np.mean(np.square(errors))))
        return cls(
            calibration_id=calibration_id,
            source_id=source_id,
            image_points=image_points,
            world_points=world_points,
            homography=homography,
            resolution=resolution,
            reprojection_rmse_m=rmse,
            held_out_rmse_m=held_out,
            valid_region=valid_region,
            version=version,
        )

    # -- transforms --------------------------------------------------------
    @property
    def mode(self) -> CalibrationMode:
        return CalibrationMode.CALIBRATED

    def image_to_world(self, point: Point) -> Point:
        """Map an image point to metres on the road plane."""
        denominator = float(
            self.homography[2, 0] * point.x
            + self.homography[2, 1] * point.y
            + self.homography[2, 2]
        )
        if abs(denominator) < 1e-9:
            raise CalibrationError(
                f"point {point.as_tuple()} maps to infinity (denominator {denominator:.2e}); "
                "it is at or above the horizon of this calibration"
            )
        x = (
            float(
                self.homography[0, 0] * point.x
                + self.homography[0, 1] * point.y
                + self.homography[0, 2]
            )
            / denominator
        )
        y = (
            float(
                self.homography[1, 0] * point.x
                + self.homography[1, 1] * point.y
                + self.homography[1, 2]
            )
            / denominator
        )
        return Point(x, y)

    def world_to_image(self, point: Point) -> Point:
        """Inverse mapping (metres on the road plane -> image pixels)."""
        inverse = np.linalg.inv(self.homography)
        denominator = float(inverse[2, 0] * point.x + inverse[2, 1] * point.y + inverse[2, 2])
        if abs(denominator) < 1e-9:
            raise CalibrationError("world point maps to infinity under the inverse homography")
        x = float(inverse[0, 0] * point.x + inverse[0, 1] * point.y + inverse[0, 2]) / denominator
        y = float(inverse[1, 0] * point.x + inverse[1, 1] * point.y + inverse[1, 2]) / denominator
        return Point(x, y)

    def reliable_at(self, point: Point) -> bool:
        """True when the point is inside the configured valid ground region."""
        if self.valid_region is None:
            width, height = self.resolution
            return 0.0 <= point.x <= width and 0.0 <= point.y <= height
        return self.valid_region.contains(point)

    def resolution_matches(self, width: int, height: int) -> bool:
        return self.resolution == (width, height)

    @property
    def reliability(self) -> float:
        """Coarse 0..1 quality score from residuals (heuristic, not a probability).

        A four-point calibration has no held-out error and is capped at 0.6: the
        fit cannot be independently checked.
        """
        base = 1.0 / (1.0 + 2.0 * self.reprojection_rmse_m)
        if self.held_out_rmse_m is None:
            return float(min(0.6, base))
        held_out = 1.0 / (1.0 + 2.0 * self.held_out_rmse_m)
        return float(max(0.0, min(1.0, 0.5 * base + 0.5 * held_out)))

    @property
    def fingerprint(self) -> str:
        """Stable short hash of the calibration parameters (for evidence records)."""
        digest = hashlib.sha256()
        digest.update(self.calibration_id.encode())
        digest.update(self.homography.astype(np.float64).tobytes())
        digest.update(str(self.resolution).encode())
        return digest.hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "calibration_id": self.calibration_id,
            "source_id": self.source_id,
            "version": self.version,
            "resolution": list(self.resolution),
            "image_points": [list(p.as_tuple()) for p in self.image_points],
            "world_points": [list(p.as_tuple()) for p in self.world_points],
            "homography": self.homography.tolist(),
            "reprojection_rmse_m": round(self.reprojection_rmse_m, 4),
            "held_out_rmse_m": None
            if self.held_out_rmse_m is None
            else round(self.held_out_rmse_m, 4),
            "reliability": round(self.reliability, 3),
            "fingerprint": self.fingerprint,
        }


def _project(homography: np.ndarray, image_xy: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([image_xy, np.ones(len(image_xy))]) @ homography.T
    denominator = homogeneous[:, 2:3]
    if np.any(np.abs(denominator) < 1e-9):
        raise CalibrationError("a correspondence maps to infinity; check the point layout")
    return homogeneous[:, :2] / denominator
