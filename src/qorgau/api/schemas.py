"""Pydantic request/response models with strict validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ZoneTypeLiteral = Literal["NO_STOPPING", "NO_PARKING", "MONITOR_ONLY"]
ReviewLiteral = Literal["ACCEPTED", "REJECTED", "INCONCLUSIVE"]


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SourceCreate(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.:-]+$")
    name: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1, max_length=1024)
    notes: str = Field(default="", max_length=500)
    enabled: bool = True

    @field_validator("path")
    @classmethod
    def no_network_scan(cls, value: str) -> str:
        normalized = value.strip().lower().replace("\\", "/")
        if normalized.startswith(("//", "rtsp://", "rtmp://", "http://", "https://")):
            raise ValueError(
                "network sources must be added through an authorized local config; "
                "the control center does not accept arbitrary stream URLs"
            )
        return value


class ZoneUpsert(BaseModel):
    zone_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    name: str = Field(min_length=1, max_length=120)
    zone_type: ZoneTypeLiteral = "NO_STOPPING"
    version: str = Field(default="1", max_length=32)
    points: list[list[float]]
    hysteresis_px: float = Field(default=6.0, ge=0.0, le=200.0)
    flow_direction: list[float] | None = None

    @field_validator("points")
    @classmethod
    def polygon_points(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) < 3:
            raise ValueError("a zone needs at least 3 points")
        if len(value) > 64:
            raise ValueError("too many points (max 64)")
        for point in value:
            if len(point) != 2:
                raise ValueError("each point must be [x, y]")
            if not all(-100000.0 <= coordinate <= 100000.0 for coordinate in point):
                raise ValueError("coordinate out of range")
        return value


class StartRequest(BaseModel):
    source_id: str
    mode: Literal["pipeline", "synthetic"] = "pipeline"
    max_frames: int | None = Field(default=None, ge=1, le=1_000_000)


class ReviewRequest(BaseModel):
    action: ReviewLiteral
    reason: str = Field(default="", max_length=500)


class PolicyUpdate(BaseModel):
    min_stationary_duration_s: float | None = Field(default=None, ge=0.0, le=3600.0)
    context_settle_s: float | None = Field(default=None, ge=0.0, le=60.0)
