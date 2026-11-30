"""Debug visualization: boxes, track ids, classes, confidence, FPS and timestamp.

Visualization is strictly optional and never feeds back into detection or
tracking, so headless CPU benchmarks stay representative. Every pixel drawn here
comes from the real processed frame; nothing is synthesized or replayed.
"""

from __future__ import annotations

import colorsys
from collections.abc import Sequence

import cv2
import numpy as np

from ..contracts import Track

__all__ = ["color_for_track", "draw_tracks", "draw_hud", "annotate_frame"]

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for_track(track_id: int) -> tuple[int, int, int]:
    """Deterministic, well-separated BGR colour per track id (golden-ratio hue)."""
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def _label(track: Track, show_confidence: bool) -> str:
    if show_confidence:
        return f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
    return f"#{track.track_id} {track.class_name}"


def draw_tracks(
    image: np.ndarray,
    tracks: Sequence[Track],
    *,
    show_labels: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Draw boxes and labels in place; returns the same array for chaining."""
    height, width = image.shape[:2]
    for track in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in track.bbox.as_tuple())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = color_for_track(track.track_id)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        if not show_labels:
            continue
        text = _label(track, show_confidence=True)
        (tw, th), baseline = cv2.getTextSize(text, _FONT, 0.45, 1)
        ty = max(0, y1 - th - baseline - 2)
        cv2.rectangle(image, (x1, ty), (x1 + tw + 4, ty + th + baseline + 2), color, -1)
        cv2.putText(
            image, text, (x1 + 2, ty + th + 1), _FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
    return image


def draw_hud(
    image: np.ndarray,
    *,
    fps: float | None,
    active_tracks: int,
    timestamp_s: float,
    source_label: str,
    frame_id: int,
    extra: Sequence[str] = (),
) -> np.ndarray:
    """Draw a compact heads-up block in the top-left corner, in place."""
    lines = [
        f"QORGAU AI  {fps:.1f} FPS processed" if fps is not None else "QORGAU AI  warming up",
        f"t={timestamp_s:7.2f}s  frame {frame_id}  tracks {active_tracks}",
        f"source {source_label}",
        *extra,
    ]
    pad = 6
    sizes = [cv2.getTextSize(line, _FONT, 0.5, 1) for line in lines]
    block_w = max(w for (w, _), _ in sizes) + pad * 2
    line_h = max(h for (_, h), _ in sizes) + 8
    block_h = line_h * len(lines) + pad
    overlay = image.copy()
    cv2.rectangle(overlay, (6, 6), (6 + block_w, 6 + block_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)
    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (6 + pad, 6 + pad + line_h * (index + 1) - 4),
            _FONT,
            0.5,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return image


def annotate_frame(
    image: np.ndarray,
    tracks: Sequence[Track],
    *,
    fps: float | None = None,
    timestamp_s: float = 0.0,
    frame_id: int = 0,
    source_label: str = "",
    draw_labels: bool = True,
    draw_hud_block: bool = True,
    extra: Sequence[str] = (),
) -> np.ndarray:
    """Return a new annotated copy of ``image`` (input is never mutated)."""
    canvas = image.copy()
    draw_tracks(canvas, tracks, show_labels=draw_labels)
    if draw_hud_block:
        draw_hud(
            canvas,
            fps=fps,
            active_tracks=len(tracks),
            timestamp_s=timestamp_s,
            source_label=source_label,
            frame_id=frame_id,
            extra=extra,
        )
    return canvas
