"""Frame-quality assessment and bounded low-light enhancement (P1.1).

Purpose
-------
Night/glare footage was reported as a P1 failure (zero detections on a 1080p night
clip). This module makes that failure *observable* instead of silent:

* :func:`assess_frame_quality` measures luminance statistics on the original frame
  and returns a coarse :class:`~qorgau.contracts.FrameQuality` flag.
* :func:`enhance_frame` provides two bounded, geometry-preserving enhancements
  (CLAHE and gamma) that can be applied *before detection* when explicitly enabled.
  The original frame is never modified or discarded.

Honesty rules
-------------
* Flags are heuristic categories derived from thresholds, not calibrated
  probabilities and not a claim that the scene is safe or clear.
* Enhancement is not applied unconditionally: the pipeline enables it only via
  configuration and only for frames whose measured quality warrants it.
* Enhancement does not create information. If the detector still finds nothing,
  the frame is reported as degraded/unavailable, never as "empty road".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..contracts import FrameQuality, QualityFlag

__all__ = [
    "QualityThresholds",
    "DEFAULT_THRESHOLDS",
    "assess_frame_quality",
    "enhance_frame",
    "is_degraded",
]


@dataclass(frozen=True)
class QualityThresholds:
    """Thresholds used to classify a frame.

    Defaults were chosen from the measured statistics of the P1.1 clips (see
    ``reports/p1_1-report.md``), not from a published standard. They are
    engineering defaults and are fully configurable.
    """

    low_light_mean_luma: float = 45.0
    low_light_median_luma: float = 38.0
    low_light_dark_ratio: float = 0.55
    glare_mean_luma: float = 175.0
    glare_saturated_ratio: float = 0.08
    low_contrast: float = 22.0
    degraded_contrast: float = 10.0
    unavailable_std: float = 0.5

    def __post_init__(self) -> None:
        if not (0 <= self.low_light_mean_luma <= 255):
            raise ValueError("low_light_mean_luma must be in [0, 255]")
        if not (0 <= self.glare_mean_luma <= 255):
            raise ValueError("glare_mean_luma must be in [0, 255]")
        for name in ("low_light_dark_ratio", "glare_saturated_ratio"):
            value = float(getattr(self, name))
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        if self.low_contrast <= self.degraded_contrast:
            raise ValueError("low_contrast must be greater than degraded_contrast")


DEFAULT_THRESHOLDS = QualityThresholds()


def _luma(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def assess_frame_quality(
    image: np.ndarray,
    thresholds: QualityThresholds | None = None,
    *,
    enhanced: bool = False,
    enhancement_method: str = "",
) -> FrameQuality:
    """Measure luminance statistics of ``image`` and return a coarse quality flag.

    The classification order is deliberate: unavailable -> low light -> glare ->
    degraded contrast -> low contrast -> normal. The first matching condition wins,
    so a very dark frame with glare is reported as low light (the dominating
    problem for detection).
    """
    limits = thresholds or DEFAULT_THRESHOLDS
    if image is None or image.size == 0:
        return FrameQuality(
            flag=QualityFlag.UNAVAILABLE,
            mean_luma=0.0,
            median_luma=0.0,
            dark_ratio=0.0,
            saturated_ratio=0.0,
            contrast=0.0,
            enhanced=enhanced,
            enhancement_method=enhancement_method,
        )

    gray = _luma(image)
    # Statistics are computed on a 4x4-decimated view: the illumination flag does
    # not need every pixel, and full-resolution percentiles cost ~12 ms on the
    # reference CPU, which would be a pointless 15 % throughput tax.
    step = max(1, min(gray.shape[0], gray.shape[1]) // 120)
    pixels = gray[::step, ::step].reshape(-1).astype(np.float32)
    mean = float(pixels.mean())
    median = float(np.median(pixels))
    std = float(pixels.std())
    dark_ratio = float((pixels < 25.0).mean())
    saturated_ratio = float((pixels > 245.0).mean())
    p95, p5 = np.percentile(pixels, [95, 5])
    contrast = float(p95 - p5)

    if std < limits.unavailable_std:
        flag = QualityFlag.UNAVAILABLE
    elif (
        mean < limits.low_light_mean_luma
        or median < limits.low_light_median_luma
        or dark_ratio > limits.low_light_dark_ratio
    ):
        flag = QualityFlag.LOW_LIGHT
    elif mean > limits.glare_mean_luma and saturated_ratio > limits.glare_saturated_ratio:
        flag = QualityFlag.GLARE
    elif contrast < limits.degraded_contrast:
        flag = QualityFlag.DEGRADED
    elif contrast < limits.low_contrast:
        flag = QualityFlag.LOW_CONTRAST
    else:
        flag = QualityFlag.NORMAL

    return FrameQuality(
        flag=flag,
        mean_luma=mean,
        median_luma=median,
        dark_ratio=dark_ratio,
        saturated_ratio=saturated_ratio,
        contrast=contrast,
        enhanced=enhanced,
        enhancement_method=enhancement_method,
    )


def enhance_frame(
    image: np.ndarray,
    quality: FrameQuality,
    method: str = "clahe",
    *,
    clip_limit: float = 2.0,
    gamma: float = 1.4,
) -> tuple[np.ndarray, str]:
    """Return ``(enhanced_copy, method_applied)`` for low-light frames only.

    ``method`` is one of ``clahe``, ``gamma`` or ``auto``. Enhancement is skipped
    (returns the original array and ``""``) unless the frame was classified as
    ``LOW_LIGHT``; glare and normal frames are left untouched on purpose.
    Geometry is preserved exactly (same shape, same pixel grid).
    """
    if quality.flag is not QualityFlag.LOW_LIGHT:
        return image, ""
    chosen = method
    if chosen == "auto":
        chosen = "clahe" if quality.contrast < 40.0 else "gamma"
    if chosen == "clahe":
        limit = float(np.clip(clip_limit, 0.1, 8.0))
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=limit, tileGridSize=(8, 8))
        merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), "clahe"
    if chosen == "gamma":
        safe_gamma = float(np.clip(gamma, 0.2, 5.0))
        table = np.array([((i / 255.0) ** (1.0 / safe_gamma)) * 255 for i in range(256)]).astype(
            np.uint8
        )
        return cv2.LUT(image, table), f"gamma({safe_gamma:.2f})"
    raise ValueError(f"unknown enhancement method '{method}' (expected clahe/gamma/auto)")


def is_degraded(quality: FrameQuality | None) -> bool:
    """True when quality is not NORMAL (including missing quality information)."""
    return quality is None or quality.flag is not QualityFlag.NORMAL
