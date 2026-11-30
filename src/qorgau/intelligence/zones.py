"""Zone and calibration configuration loading/validation.

Example ``configs/zones.example.yaml``::

    schema_version: 1
    sources:
      - source_id: "data/raw/clip.mp4"
        resolution: [640, 480]
        calibration:                      # optional
          id: "demo_plane"
          image_points: [[120, 430], [520, 430], [610, 260], [40, 260]]
          world_points: [[0, 0], [18, 0], [18, 12], [0, 12]]
          valid_region: [[0, 240], [640, 240], [640, 480], [0, 480]]
        zones:
          - id: "yellow_line_demo"
            name: "Illustrative no-stopping zone"
            type: NO_STOPPING
            version: "1"
            points: [[200, 420], [520, 420], [560, 300], [160, 300]]
            hysteresis_px: 4
            flow_direction: [0, -1]

Zone types are operator policy categories, not verified legal restrictions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..config import resolve_project_path
from .calibration import Calibration, CalibrationError
from .geometry import GeometryError, Point, PolygonZone, ZoneType

__all__ = ["ZoneConfigError", "SourceZoneConfig", "ZoneConfig", "load_zones"]


class ZoneConfigError(ValueError):
    """Raised when a zone/calibration configuration is invalid."""


@dataclass(frozen=True)
class SourceZoneConfig:
    """Zones (and optional calibration) bound to one source and resolution."""

    source_id: str
    resolution: tuple[int, int]
    zones: tuple[PolygonZone, ...]
    calibration: Calibration | None = None

    def zone(self, zone_id: str) -> PolygonZone:
        for zone in self.zones:
            if zone.zone_id == zone_id:
                return zone
        raise ZoneConfigError(f"unknown zone '{zone_id}' for source '{self.source_id}'")


@dataclass(frozen=True)
class ZoneConfig:
    """All configured sources."""

    path: Path
    sources: Mapping[str, SourceZoneConfig]
    schema_version: int = 1

    @property
    def all_zones(self) -> tuple[PolygonZone, ...]:
        return tuple(zone for entry in self.sources.values() for zone in entry.zones)

    def for_source(self, source_id: str) -> SourceZoneConfig | None:
        return self.sources.get(source_id)


def _points(raw: Any, context: str) -> tuple[Point, ...]:
    if not isinstance(raw, list) or len(raw) < 3:
        raise ZoneConfigError(f"{context} must be a list of at least 3 [x, y] points")
    points = []
    for item in raw:
        if not isinstance(item, list | tuple) or len(item) != 2:
            raise ZoneConfigError(f"{context}: each point must be [x, y], got {item!r}")
        try:
            points.append(Point(float(item[0]), float(item[1])))
        except (TypeError, ValueError) as exc:
            raise ZoneConfigError(f"{context}: invalid point {item!r}") from exc
    return tuple(points)


def _resolution(raw: Any, context: str) -> tuple[int, int]:
    if not isinstance(raw, list | tuple) or len(raw) != 2:
        raise ZoneConfigError(f"{context}.resolution must be [width, height]")
    width, height = int(raw[0]), int(raw[1])
    if width <= 0 or height <= 0:
        raise ZoneConfigError(f"{context}.resolution must be positive")
    return (width, height)


def _parse_calibration(
    raw: Any, source_id: str, resolution: tuple[int, int], context: str
) -> Calibration | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ZoneConfigError(f"{context}.calibration must be a mapping")
    image_points = _points(raw.get("image_points"), f"{context}.calibration.image_points")
    world_points = _points(raw.get("world_points"), f"{context}.calibration.world_points")
    if len(image_points) != len(world_points):
        raise ZoneConfigError("calibration image_points and world_points must have equal length")
    if len(image_points) < 4:
        raise ZoneConfigError("calibration needs at least 4 correspondences")
    valid_region = None
    if raw.get("valid_region") is not None:
        valid_region = PolygonZone(
            zone_id=f"{source_id}:valid_region",
            name="calibration valid region",
            source_id=source_id,
            points=_points(raw["valid_region"], f"{context}.calibration.valid_region"),
            version=str(raw.get("version", "1")),
        )
    try:
        return Calibration.from_correspondences(
            calibration_id=str(raw.get("id") or f"{source_id}:calibration"),
            source_id=source_id,
            image_points=image_points,
            world_points=world_points,
            resolution=resolution,
            valid_region=valid_region,
            version=str(raw.get("version", "1")),
        )
    except CalibrationError as exc:
        raise ZoneConfigError(f"{context}.calibration: {exc}") from exc


def _parse_source(raw: Any, index: int) -> SourceZoneConfig:
    context = f"sources[{index}]"
    if not isinstance(raw, Mapping):
        raise ZoneConfigError(f"{context} must be a mapping")
    source_id = str(raw.get("source_id") or "").strip()
    if not source_id:
        raise ZoneConfigError(f"{context}.source_id is required")
    resolution = _resolution(raw.get("resolution"), context)
    calibration = _parse_calibration(raw.get("calibration"), source_id, resolution, context)

    raw_zones = raw.get("zones")
    if not isinstance(raw_zones, list) or not raw_zones:
        raise ZoneConfigError(f"{context}.zones must be a non-empty list")
    zones: list[PolygonZone] = []
    seen: set[str] = set()
    width, height = resolution
    for zone_index, zone_raw in enumerate(raw_zones):
        zone_context = f"{context}.zones[{zone_index}]"
        if not isinstance(zone_raw, Mapping):
            raise ZoneConfigError(f"{zone_context} must be a mapping")
        zone_id = str(zone_raw.get("id") or "").strip()
        if not zone_id:
            raise ZoneConfigError(f"{zone_context}.id is required")
        if zone_id in seen:
            raise ZoneConfigError(f"duplicate zone id '{zone_id}' for source '{source_id}'")
        seen.add(zone_id)
        zone_type_raw = str(zone_raw.get("type", "NO_STOPPING")).upper()
        try:
            zone_type = ZoneType(zone_type_raw)
        except ValueError as exc:
            raise ZoneConfigError(
                f"{zone_context}.type must be one of "
                f"{[member.value for member in ZoneType]}, got {zone_type_raw!r}"
            ) from exc
        points = _points(zone_raw.get("points"), f"{zone_context}.points")
        for point in points:
            if not (0.0 <= point.x <= width and 0.0 <= point.y <= height):
                raise ZoneConfigError(
                    f"{zone_context}.points contains {point.as_tuple()} outside the "
                    f"configured resolution {width}x{height}"
                )
        flow = zone_raw.get("flow_direction")
        flow_direction = None
        if flow is not None:
            if not isinstance(flow, list | tuple) or len(flow) != 2:
                raise ZoneConfigError(f"{zone_context}.flow_direction must be [dx, dy]")
            flow_direction = (float(flow[0]), float(flow[1]))
        try:
            zones.append(
                PolygonZone(
                    zone_id=zone_id,
                    name=str(zone_raw.get("name") or zone_id),
                    source_id=source_id,
                    points=points,
                    zone_type=zone_type,
                    version=str(zone_raw.get("version", "1")),
                    hysteresis_px=float(zone_raw.get("hysteresis_px", 6.0)),
                    resolution=resolution,
                    flow_direction=flow_direction,
                )
            )
        except GeometryError as exc:
            raise ZoneConfigError(f"{zone_context}: {exc}") from exc
    return SourceZoneConfig(
        source_id=source_id, resolution=resolution, zones=tuple(zones), calibration=calibration
    )


def load_zones(path: str | Path) -> ZoneConfig:
    """Load and validate a zone configuration file."""
    zone_path = Path(path)
    if not zone_path.is_absolute() and not zone_path.exists():
        zone_path = resolve_project_path(zone_path)
    if not zone_path.is_file():
        raise ZoneConfigError(f"zone configuration not found: {zone_path}")
    try:
        data = yaml.safe_load(zone_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ZoneConfigError(f"invalid YAML in {zone_path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ZoneConfigError(f"zone configuration root must be a mapping: {zone_path}")
    unknown = set(data) - {"schema_version", "sources"}
    if unknown:
        raise ZoneConfigError(f"unknown zone configuration key(s): {', '.join(sorted(unknown))}")
    schema_version = int(data.get("schema_version", 1))
    if schema_version != 1:
        raise ZoneConfigError(f"unsupported zone schema_version {schema_version}")
    raw_sources = data.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ZoneConfigError("zone configuration needs a non-empty 'sources' list")
    sources: dict[str, SourceZoneConfig] = {}
    for index, raw in enumerate(raw_sources):
        parsed = _parse_source(raw, index)
        if parsed.source_id in sources:
            raise ZoneConfigError(f"duplicate source entry '{parsed.source_id}'")
        sources[parsed.source_id] = parsed
    return ZoneConfig(path=zone_path, sources=sources, schema_version=schema_version)
