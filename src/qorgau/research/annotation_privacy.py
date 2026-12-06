"""Local privacy triage. Detector output never clears a frame."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .io import sha256

CASCADES = {
    "face": "haarcascade_frontalface_default.xml",
    "plate": "haarcascade_russian_plate_number.xml",
}


class PrivacyScreen:
    """OpenCV-packaged heuristic cascades; plate formats and recall are limited."""

    def __init__(self):
        self.detectors = {}
        self.provenance = {}
        for label, file in CASCADES.items():
            path = Path(cv2.data.haarcascades) / file
            detector = cv2.CascadeClassifier(str(path))
            if detector.empty():
                raise ValueError(f"Missing OpenCV privacy cascade {file}. Reinstall local OpenCV")
            self.detectors[label] = detector
            self.provenance[label] = {
                "file": file,
                "sha256": sha256(path),
                "opencv": cv2.__version__,
            }

    def regions(self, image: np.ndarray) -> list[dict]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        regions = []
        for label, detector in self.detectors.items():
            for x, y, w, h in detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(20, 20) if label == "face" else (30, 10),
            ):
                regions.append({"kind": label, "xyxy": [int(x), int(y), int(x + w), int(y + h)]})
        return sorted(regions, key=lambda item: (item["kind"], item["xyxy"]))


def redact(image: np.ndarray, regions: list[dict]) -> np.ndarray:
    """Mask padded candidate regions on a copy at original dimensions."""
    result = image.copy()
    height, width = result.shape[:2]
    for region in regions:
        x1, y1, x2, y2 = region["xyxy"]
        pad_x, pad_y = math.ceil((x2 - x1) / 5), math.ceil((y2 - y1) / 5)
        result[
            max(0, y1 - pad_y) : min(height, y2 + pad_y),
            max(0, x1 - pad_x) : min(width, x2 + pad_x),
        ] = 0
    return result
